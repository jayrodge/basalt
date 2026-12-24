// A tier takes the widest window a model's batch windows hold: the rows of a full batch window times the experts a row uses (peer_experts.hpp).
#include "basalt/core/peer_experts.hpp"

#include <cstdint>
#include <cstdio>

int main() {
    using basalt::core::PeerExperts;
    // A dry run prices a wide window without changing the tier for a later start.
    const int64_t before = PeerExperts::capacity();
    constexpr int64_t entries = 64 * 10;
    const uint64_t initial = PeerExperts::device_overhead_bytes(2560, 640);
    const uint64_t planned = PeerExperts::device_overhead_bytes(2560, 640, entries, 0);
    const uint64_t larger = PeerExperts::device_overhead_bytes(2560, 640, entries, 8 << 20);
    if (planned <= initial || larger <= planned || PeerExperts::capacity() != before ||
        PeerExperts::device_overhead_bytes(2560, 640) != initial) {
        std::printf("peer_capacity_test: planning should honor the requested entries and scratch without changing the tier\n");
        return 1;
    }
    PeerExperts::set_capacity(entries);
    const uint64_t actual = PeerExperts::device_overhead_bytes(2560, 640);
    if (planned != actual) {
        std::printf("peer_capacity_test: planned %llu bytes, the tier takes %llu\n",
                    (unsigned long long) planned, (unsigned long long) actual);
        return 1;
    }
    constexpr int64_t rows = 128, used = 10, want = rows * used;
    PeerExperts::set_capacity(want);
    if (PeerExperts::capacity() != want) {
        std::printf("peer_capacity_test: asked for %lld entries, the tier takes %lld\n", (long long) want, (long long) PeerExperts::capacity());
        return 1;
    }
    PeerExperts::set_capacity(64);   // a later, narrower ask never lowers it
    if (PeerExperts::capacity() != want) {
        std::printf("peer_capacity_test: a narrower ask lowered the capacity to %lld\n", (long long) PeerExperts::capacity());
        return 1;
    }
    std::printf("peer_capacity_test: %lld entries\n", (long long) want);
    return 0;
}
