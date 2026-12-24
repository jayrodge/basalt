// Relaxed acceptance is opt-in. Only the verifier knows the probability after all sampling filters.
#pragma once

#include <cstdint>

namespace basalt::spec {

struct RelaxedDrafting {
    float threshold = 0.0f;
    int64_t special_from = 0, call_open = -1, call_close = -1;
    bool in_call = false;

    void observe(int32_t token) {
        if (token == call_open) in_call = true;
        else if (token == call_close) in_call = false;
    }

    // Row i predicts window[i+1]. Once a draft is rejected the remaining rows have the wrong prefix.
    // Only committed picks may change the next window's tool state, so walk this window on a copy.
    template<class Probability>
    void apply(const int32_t* window, int n, int32_t* picks, Probability probability) const {
        if (!(threshold > 0.0f)) return;
        auto state = *this;
        for (int i = 0; i + 1 < n; ++i) {
            const int32_t draft = window[i + 1];
            if (draft != picks[i]) {
                if (state.in_call || draft >= special_from || picks[i] >= special_from ||
                    !(probability(i) >= threshold)) break;
                picks[i] = draft;
            }
            state.observe(draft);
        }
    }
};

}  // namespace basalt::spec
