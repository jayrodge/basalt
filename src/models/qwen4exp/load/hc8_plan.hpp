#pragma once
// The main card's HC8 copies in load order, sharing one allocator across the target and MTP layers.
#include "basalt/core/alloc_granule.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"

#include <cstdint>
#include <set>
#include <string>

namespace basalt::models::qwen4exp::generate {

struct Hc8Plan {
    explicit Hc8Plan(const core::ModelGeometry& g) : width(g.hc * g.n_embd), rank(g.hc_lr), streams(g.hc) {}

    uint64_t bytes = 0;

    // weights: the matrices left out of the dense arena, in name order, then the equal-sized injections.
    void target(const std::set<std::string>& names, const std::set<std::string>& matrices) {
        for (const auto& n : matrices) {
            if (n.ends_with("_down.weight")) add(rank, width);
            else add(width, rank);
        }
        for (const auto& n : names)
            if (n.ends_with("_inject.weight") && n.find(".hc_") != std::string::npos) add(streams, width);
    }

    // MtpDrafter::load registers the input mixes in index order and the injection copies last.
    void draft(const std::string& n) {
        if (n.find("hyper_connection") == std::string::npos) return;
        if (n.ends_with(".input_mix_weight_down.weight")) add(rank, width);
        if (n.ends_with(".input_mix_weight_up.weight")) add(width, rank);
        if (n.ends_with(".block_inject_weight.weight")) ++injections;
    }
    void finish_draft() {
        for (int i = 0; i < injections; ++i) add(streams, width);
    }

private:
    const uint64_t width, rank, streams;
    uint64_t left = 0;
    int injections = 0;

    // hc8_register and hc8_alloc in hc_fused_hc8.cuh: scales padded to eight f16s per row,
    // 256-byte starts, and a fresh chunk whenever the next matrix no longer fits.
    void add(uint64_t rows, uint64_t cols) {
        constexpr uint64_t chunk = 32ull << 20;
        const uint64_t scales = (cols / 32 + 7) / 8 * 8;
        const uint64_t size = (rows * (cols + 2 * scales) + 255) / 256 * 256;
        if (size > left) {
            if (size > chunk / 2) {
                bytes += core::cuda_malloc_bytes(size);
                return;
            }
            bytes += chunk;
            left = chunk;
        }
        left -= size;
    }
};

}  // namespace basalt::models::qwen4exp::generate
