// RAM homes of the resident expert copy (--vram-elastic): taking, releasing, reclaiming and compacting them after an
// adaptive swap has happened, the refusals while an exchange is in flight, and the RAM reserve.  A synthetic expert
// file and a small GPU expert cache; needs a CUDA device (exits 77 without one).
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using namespace basalt::core;

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

struct TempDirectory {
    fs::path path;
    TempDirectory() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("basalt-homes-test-" + std::to_string(stamp));
        fs::create_directories(path);
    }
    ~TempDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

int run() {
    constexpr int64_t layers = 2, experts = 128, held = 50;   // the GPU cache holds experts [0, held) of each layer
    TempDirectory dir;
    basalt::kernels::cpu::NativeFmt fmt;
    std::string err;
    require(basalt::kernels::cpu::native_fmt(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL, 2560, 640, fmt, err), err);
    const uint64_t blob = (uint64_t) fmt.bytes, layer_bytes = blob * experts;
    std::ostringstream text;
    for (int64_t l = 0; l < layers; ++l)
        text << l << ' ' << GGML_TYPE_IQ3_XXS << ' ' << GGML_TYPE_IQ4_NL << ' ' << (uint64_t) l * layer_bytes << ' '
             << blob << '\n';
    {
        std::ofstream out(dir.path / "experts.bin", std::ios::binary);
        std::vector<char> b((size_t) blob);
        for (int64_t i = 0; i < layers * experts; ++i) {
            for (size_t k = 0; k < b.size(); ++k) b[k] = (char) (i * 31 + (int64_t) k * 7 + 1);
            out.write(b.data(), (std::streamsize) b.size());
        }
        require((bool) out, "could not write the synthetic experts");
    }
    require(basalt::kernels::cpu::expert_layout_load_text(text.str(), layers, experts, err, 2560, 640), err);

    FileExpertSource src;
    require(src.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err), err);
    ExpertCache cache;
    require(cache.open_sized(std::vector<int64_t>((size_t) (layers * held), (int64_t) blob), layers, experts, err), err);
    for (int64_t l = 0; l < layers; ++l)
        for (int64_t e = 0; e < held; ++e) {
            const int32_t slot = cache.admit(l, e);
            require(slot >= 0 && cache.fill_slot_blocking(slot, src.blob(l, e), err, (int64_t) blob), "cache fill " + err);
        }

    // Keep two ranked experts and their swap places. A pin limit halfway through the second must stop at the first.
    const std::vector<std::pair<int32_t, int32_t>> rank = {{0, held}, {0, held + 1}};
    const uint64_t stride = detail::cache_complement_stride(blob, basalt::platform::system_page_size());
    const auto registered = [](const uint8_t* p) {
        cudaPointerAttributes attr{};
        require(cudaPointerGetAttributes(&attr, p) == cudaSuccess, "query host registration");
        return attr.type == cudaMemoryTypeHost;
    };
    constexpr uint64_t unset = ~uint64_t{0};
    bool registration_works = false;
    for (uint64_t limit : {unset, uint64_t{0}, stride - 1, stride + stride / 2}) {
        FileExpertSource copy;
        require(copy.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err), err);
        copy.set_spares(8);
        if (limit != unset) copy.set_pinnable_ram(limit);
        require(copy.pin_cache_complement(cache, err, true, {}, -1, 0, 2 * stride, &rank), err);
        require(copy.spares_free() == 8, "pin limit dropped swap places");
        for (const auto& [l, e] : rank)
            require(copy.equals_file(l, e, copy.resident_blob(l, e)), "pin limit dropped or changed a resident expert");
        if (limit == unset) {
            registration_works = copy.pinned(0, held) && !copy.complement_allocation_pinned();
            continue;
        }
        const bool first = limit >= stride && (registration_works || copy.complement_pinned());
        require(copy.pinned_bytes() == (first ? stride : 0) && copy.locked_bytes() == 0,
                "pin split a slot or locked the tail");
        for (const auto& [l, e] : rank) {
            const bool pinned = first && e == held;
            require(copy.pinned(l, e) == pinned && (copy.device_alias(l, e) != nullptr) == pinned, "wrong pin or alias");
            require(registered(copy.resident_blob(l, e)) == pinned, "driver registration differs from the pinned prefix");
        }
        if (!first) continue;
        std::vector<uint8_t*> home;
        require(copy.homes_take({{0, 0}}, err, home), err);
        require(home.size() == 1 && copy.copy_blob(0, 0, home[0]), "fill the new home");
        copy.homes_commit();
        require(!copy.pinned(0, 0) && !copy.device_alias(0, 0), "a new home exceeded the pin limit");
    }

    // Leave just two experts outside the GPU tiers. A short profile prioritizes the later one without dropping the other.
    std::vector<std::pair<int32_t, int32_t>> other_gpu;
    for (int32_t l = 0; l < layers; ++l)
        for (int32_t e = held; e < experts; ++e)
            if (l || e >= held + 2) other_gpu.emplace_back(l, e);
    const std::vector<std::pair<int32_t, int32_t>> priority = {{0, held + 1}};
    for (uint64_t limit : {stride, 2 * stride}) {
        FileExpertSource copy;
        require(copy.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err), err);
        copy.set_pinnable_ram(limit);
        require(copy.pin_cache_complement(cache, err, true, other_gpu, -1, 0, 0, &priority), err);
        const auto* cold = copy.resident_blob(0, held);
        const auto* hot = copy.resident_blob(0, held + 1);
        require(copy.equals_file(0, held, cold) && copy.equals_file(0, held + 1, hot), "short profile changed the RAM copy");
        if (!registration_works && !copy.complement_pinned()) continue;
        require(copy.pinned_bytes() == limit && copy.pinned(0, held + 1) && copy.pinned(0, held) == (limit == 2 * stride),
                "pin order ignored the profile");
        if (limit == stride || copy.complement_allocation_pinned()) continue;

        // Both experts fit exactly. Even after a wake the allocation's trailing padding must stay unregistered.
        require(ram_padded(limit) > limit, "fixture must include padding");
        const auto* padding = std::min(cold, hot) + limit;
        require(!registered(padding), "registered beyond the cap at load");
        if (copy.device_alias(0, held) != cold || copy.device_alias(0, held + 1) != hot) continue;
        require(copy.unpin_complement(err), err);
        copy.repin_start(1);
        require(copy.repin_finish(err), err);
        require(registered(hot) && registered(cold) && !registered(padding), "wake changed the registration boundary");
    }

    require(src.pin_cache_complement(cache, err, false, {}, -1, 0), err);
    require(src.reserve_exchanges(4, err), err);

    // an adaptive swap lands: from here the exchange table stays allocated (the case a plain emptiness guard misses)
    require(src.has_resident(0, 60) && !src.has_resident(0, 0), "start state");
    std::vector<uint8_t> out_blob(src.blob(0, 0), src.blob(0, 0) + blob);
    std::copy(out_blob.begin(), out_blob.end(), src.exchange_buffer(0));
    require(src.stage_exchange(0, 60, 0, 0), "stage_exchange");
    require(src.exchanges_staged() && src.commit_exchanges() == 1, "commit_exchanges");
    require(src.has_resident(0, 0) && !src.has_resident(0, 60), "the swap moved the place");

    // homes for the cache's experts the copy does not hold (a shrink giving them back)
    std::vector<std::pair<int32_t, int32_t>> give;
    for (int32_t l = 0; l < layers; ++l)
        for (int32_t e = 0; e < held; ++e)
            if (!src.has_resident(l, e)) give.emplace_back(l, e);
    require(give.size() == (size_t) (layers * held - 1), "give list");
    std::vector<uint8_t*> dst;
    require(src.homes_take(give, err, dst), "homes_take: " + err);
    for (size_t k = 0; k < give.size(); ++k) std::copy(src.blob(give[k].first, give[k].second),
                                                      src.blob(give[k].first, give[k].second) + blob, dst[k]);
    // (blob() reads the file for these: no copy exists yet)
    src.homes_commit();
    require(src.has_resident(1, 3) && src.equals_file(1, 3, src.blob(1, 3)), "a homed expert reads its file bytes");
    uint64_t homed = src.homes_bytes();
    require(homed >= (uint64_t) give.size() * blob && homed > (192ull << 20), "several regions were taken");

    // every expert but each 20th goes back into a slot: the regions with a survivor stay, an empty one is returned
    std::vector<std::pair<int32_t, int32_t>> keep;
    for (size_t k = 0; k < give.size(); ++k) {
        if (k % 20 == 0) keep.push_back(give[k]);
        else require(src.home_release(give[k].first, give[k].second), "home_release");
    }
    const uint64_t returned = src.homes_reclaim();
    require(returned > 0 && src.homes_bytes() + returned == homed, "a region with no expert was not returned");
    homed -= returned;
    require(src.homes_bytes() > (96ull << 20), "regions with a survivor were freed");

    // an exchange in flight: no new take, no compaction
    std::copy(out_blob.begin(), out_blob.end(), src.exchange_buffer(1));
    require(src.stage_exchange(0, 61, 60, 1), "second stage_exchange");
    std::vector<uint8_t*> none;
    require(!src.homes_take({{0, 62}}, err, none) && err.find("in flight") != std::string::npos, "take with a swap staged");
    require(src.homes_compact() == 0 && src.homes_bytes() == homed, "compaction with a swap staged");
    require(src.commit_exchanges() == 1, "second commit_exchanges");

    // the exchange table is allocated and stays so: compaction still runs and frees the sparse regions
    const uint64_t freed = src.homes_compact();
    require(freed > 0 && freed + src.homes_bytes() == homed, "compaction did not report the net bytes freed");
    require(src.homes_bytes() == keep.size() * blob, "compaction after an adaptive swap kept more than the survivors");
    for (const auto& [l, e] : keep)
        require(src.has_resident(l, e) && src.equals_file(l, e, src.blob(l, e)), "a survivor lost its bytes");
    for (size_t k = 0; k < give.size(); ++k)
        if (k % 20 != 0) require(!src.has_resident(give[k].first, give[k].second), "a released expert still has a place");
    require(src.homes_compact() == 0, "dense homes reported a second saving");

    // the RAM reserve counts against the budget
    src.set_homes_reserve(~0ull >> 1);
    const uint64_t kept_bytes = src.homes_bytes();
    require(!src.homes_take({{0, 2}}, err, none) && !err.empty() && src.homes_bytes() == kept_bytes,
            "a take that leaves less than the reserve free was accepted");
    src.set_homes_reserve(0);
    const uint64_t before = src.homes_bytes();
    require(src.homes_take({{0, 2}}, err, none), "take after the reserve is lifted: " + err);
    src.homes_abort();
    require(src.homes_bytes() == before && !src.has_resident(0, 2), "an aborted take left a region or a place");
    return 0;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    try {
        const int rc = run();
        if (rc == 0) std::puts("file_expert_homes_test: PASS");
        return rc;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "file_expert_homes_test: %s\n", e.what());
        return 1;
    }
}
