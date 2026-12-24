#pragma once
// src/models/qwen4exp/load/peer_keep.hpp - the keep a gpu-mode peer card holds for itself before its expert tier is
// dealt: the terms below, summed and rounded up to whole MiB.  The start (resident_plan) measures a peer's free memory
// after its tier loads, so the tier's term is 0 there; the dry run (memory_plan) reads the card idle, so its tier term
// carries the tier's own loads.  Both sides sum through this one sizing: the plan's room and the start's room leave the
// same terms out.
#include "basalt/core/cuda_cc.hpp"
#include "basalt/models/qwen4exp/options.hpp"

#include <cstdint>

namespace basalt::models::qwen4exp::engine_local {

// upload_experts first uploads the dense factors. A dense-only bank goes to the peers only for the prompt
// split, which engine_run disables for all stages if any peer cannot run the prompt kernels.
inline uint64_t peer_adapter_bytes(const Options& o, const basalt::adapter::Cost& cost) {
    if (cost.experts) return cost.dense + cost.experts;
    if (!cost.dense || !o.serve || !o.resident_cpu_experts || o.peer_exclusive) return 0;
    for (size_t i = 1; i < o.gpus.cards.size(); ++i) {
        const auto& c = o.gpus.cards[i].info;
        if (c.cc_major && !core::cuda_cc_is_ours(c.cc_major, c.cc_minor)) return 0;
    }
    return cost.dense;
}

struct PeerKeep {
    uint64_t tier = 0;     ///< the tier's own loads on the card: its buffers and the runtime its streams, events and kernel modules take
    uint64_t pin_map = 0;  ///< the page-locked host mappings charged to every card
    uint64_t split = 0;    ///< the verify head's and the GDN mixer's rows the first peer loads after its tier fills
    uint64_t prompt = 0;   ///< the first peer's prefill buffers
    uint64_t adapters = 0; ///< factors already uploaded when the start measures this peer's free memory
};

inline uint64_t peer_keep_bytes(const PeerKeep& k, bool first) {
    const uint64_t sum = k.tier + k.pin_map + k.adapters + (first ? k.split + k.prompt : 0);
    return (sum + ((uint64_t) 1 << 20) - 1) >> 20 << 20;   // whole MiB
}

}  // namespace basalt::models::qwen4exp::engine_local
