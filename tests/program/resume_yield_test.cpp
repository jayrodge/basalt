// tests/program/resume_yield_test.cpp - a cold admission can offer one recent conversation to the cache before backing
// its prompt. A preempted slot's resume offer (CPU only): pool_back's force-yield parks no
// idle conversation when the pool already backs the positions, parks eligible idle conversations one at a time until
// the back fits, next_batch_window offers the pool to a younger swapped slot even when an older one cannot fit, and a
// swapped slot that cannot resume ends its request with `room` after its grace instead of spinning silently. A drained
// batch resets that grace so the next swapped batch gets its own and a pending PFREE inside it can still free room.
#include "session_runtime.hpp"

#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

struct Shared {
    int parks = 0;
    int kv_back_calls = 0;
    int room_take_calls = 0;
    int parks_needed = 0;
    int parks_at_back = -1;
    int prompt_offers = 0;
    const basalt::model::ModelSession* prompt_victim = nullptr;
    bool stop_at_back = false;
    int small_limit = 0;   // >0: kv_back fits only up to this many positions
    std::vector<int> restore_calls;
};

struct FakeSession final : basalt::model::ModelSession {
    Shared* sh = nullptr;
    int slot = 0;

    FakeSession(Shared* s, int b) : sh(s), slot(b) {}
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
    basalt::model::Result kv_back(int64_t positions) override {
        ++sh->kv_back_calls;
        sh->parks_at_back = sh->parks;
        if (sh->stop_at_back) return {basalt::model::Status::Error, "test seam: stop at admission"};
        if (sh->small_limit > 0)
            return positions <= sh->small_limit ? basalt::model::Result{}
                                                : basalt::model::Result{basalt::model::Status::Refused, "no room"};
        return sh->parks >= sh->parks_needed ? basalt::model::Result{}
                                            : basalt::model::Result{basalt::model::Status::Refused, "no room"};
    }
    void kv_trim(int64_t positions) override {
        if (positions == 0) ++sh->parks;
    }
    size_t cells_bytes(int64_t positions) const override { return (size_t) positions * 2; }
    bool prompt_park_wanted(int64_t positions, const ModelSession& freed) override {
        ++sh->prompt_offers;
        return positions > 0 && &freed == sh->prompt_victim;
    }
    void kv_room_take() override { ++sh->room_take_calls; }
    basalt::model::Result running_state(int64_t, bool, basalt::core::RunningState& out) override {
        out.head = {(uint8_t) (slot + 1)};   // identify the saved slot without device regions
        return {};
    }
    basalt::model::Result save_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override {
        kv.resize(1);
        kv[0].cells = positions;
        kv[0].heads = kv[0].head_dim = kv[0].page_size = 1;
        kv[0].k.resize((size_t) positions, 3);
        kv[0].v.resize((size_t) positions, 4);
        return {};
    }
    basalt::model::Result restore_cells(const std::vector<basalt::core::ConversationKv>&, int64_t) override {
        sh->restore_calls.push_back(slot);
        return {basalt::model::Status::Error, "test seam: stop before the device copy"};
    }
};

struct FakeModel final : basalt::model::LoadedModel {
    basalt::model::ModelDesc d{};
    FakeModel() { d.n_vocab = 32; }
    const basalt::model::ModelDesc& desc() const override { return d; }
    basalt::model::Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                               std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
    basalt::model::Result attach(const basalt::model::LoadRequest&,
                                 std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
};

struct Harness {
    basalt::program::CommonOptions opts;
    basalt::core::ModelFile model_file;
    std::string err;
    basalt::model::Started started;
    std::unique_ptr<SessionRuntime> rt;
    std::shared_ptr<Shared> sh = std::make_shared<Shared>();

    explicit Harness(int slots) {
        opts.batch = slots;
        opts.max_context = 4096;
        opts.conversation_cache_mib = 0;
        opts.conversation_cache_slots = 0;
        opts.conversation_cache_min_tokens = 1000;   // keep=false: park drops without touching the RAM/disk tier
        opts.conversation_idle_seconds = 1;
        started.model = std::make_unique<FakeModel>();
        for (int b = 0; b < slots; ++b)
            started.sessions.push_back(std::make_unique<FakeSession>(sh.get(), b));
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        rt->bs.resize((size_t) slots);
    }

    void idle(int b) {
        Runtime::BSlot& sl = rt->bs[(size_t) b];
        sl.active = false;
        sl.swapped = false;
        sl.cached = true;
        sl.partial = false;
        sl.ids = {1, 2};
        sl.idle_busy = -20.0;
        sl.idle_wall = Clock::now() - std::chrono::seconds(20);
    }

    void recent(int b) {
        idle(b);
        opts.conversation_idle_seconds = 0;
        opts.conversation_cache_min_tokens = 2;
        opts.conversation_cache_min_free_mib = 0;
        opts.conversation_cache_prefault_mib = 0;
        rt->bs[(size_t) b].idle_busy = rt->busy_now();
        rt->conversations.emplace(1 << 20, 2);
    }

    void swapped(int b, int64_t p) {
        Runtime::BSlot& sl = rt->bs[(size_t) b];
        sl.active = true;
        sl.swapped = true;
        sl.p = p;
        sl.ids.assign((size_t) p, 1);
        sl.t0 = Clock::now() - std::chrono::seconds(30 - b);
    }
};

void test_cold_admission_respects_grace_without_pressure() {
    Harness h(2);
    h.recent(0);
    CHECK(h.rt->pool_admit(1, 100, /*cold=*/true).ok());
    CHECK(h.sh->kv_back_calls == 1 && h.sh->parks == 0);
    CHECK(h.rt->bs[0].cached && h.sh->room_take_calls == 0);
}

void test_cold_admission_parks_before_the_first_successful_back() {
    Harness h(3);
    h.recent(0);
    h.recent(1);
    h.rt->set_active(2);
    h.sh->prompt_victim = &h.rt->slot_session(0);
    CHECK(h.rt->pool_admit(2, 100, /*cold=*/true).ok());
    CHECK(h.rt->active_slot() == 2 && h.rt->bs[1].cached && h.sh->prompt_offers == 1);
    CHECK(h.sh->kv_back_calls == 1 && h.sh->parks_at_back == 1);
    CHECK(!h.rt->bs[0].cached && h.sh->room_take_calls == 1);
    CHECK(h.rt->conversations->slot_size() == 1);
    if (h.rt->conversations->slot_size() == 1) {
        const auto parked = h.rt->conversations->take(0);
        CHECK((parked.live.ids == std::vector<int32_t>{1, 2}));
        CHECK(parked.live.state_a.size() == 1 && parked.live.state_a.data()[0] == 1);
        CHECK(parked.kv.size() == 1 && parked.kv[0].cells == 2);
    }
}

void test_cold_admission_keeps_a_refused_conversation() {
    Harness h(2);
    h.recent(0);
    h.sh->prompt_victim = &h.rt->slot_session(0);
    h.rt->conversations.emplace(1, 1);   // even the token IDs exceed this budget
    CHECK(h.rt->pool_admit(1, 100, /*cold=*/true).ok());
    CHECK(h.rt->park_refused(0));
    CHECK(h.sh->kv_back_calls == 1 && h.sh->parks == 0 && h.sh->room_take_calls == 0);
    CHECK(h.rt->bs[0].cached && (h.rt->bs[0].ids == std::vector<int32_t>{1, 2}));
}

void test_cancelled_cold_admission_keeps_a_recent_conversation() {
    for (bool eof : {false, true}) {
        Harness h(2);
        h.recent(0);
        h.sh->prompt_victim = &h.rt->slot_session(0);
        h.rt->stop_req = !eof;
        h.rt->stdin_lost = eof;
        h.rt->pool_admit(1, 100, /*cold=*/true);
        CHECK(h.rt->bs[0].cached && h.sh->parks == 0);
        CHECK(h.rt->conversations->slot_size() == 0);
    }
}

void test_cold_admission_never_drops_a_recent_short_conversation() {
    Harness h(2);
    h.recent(0);
    h.opts.conversation_cache_min_tokens = 3;
    h.sh->prompt_victim = &h.rt->slot_session(0);
    CHECK(h.rt->pool_admit(1, 100, /*cold=*/true).ok());
    CHECK(h.rt->bs[0].cached && h.sh->parks == 0 && h.sh->kv_back_calls == 1);
    CHECK(h.rt->conversations->slot_size() == 0);
}

void test_cold_admission_preserves_grace_while_another_slot_runs() {
    Harness h(3);
    h.recent(0);
    h.rt->bs[2].active = true;
    h.sh->prompt_victim = &h.rt->slot_session(0);
    CHECK(h.rt->pool_admit(1, 100, /*cold=*/true).ok());
    CHECK(h.rt->bs[0].cached && h.sh->parks == 0 && h.sh->kv_back_calls == 1);
    CHECK(h.rt->bs[2].active && !h.rt->bs[2].swapped);
}

void test_only_cold_deferred_prompts_offer_recent_slots() {
    enum class Source { None, Ram, Checkpoint };
    for (Source source : {Source::None, Source::Ram, Source::Checkpoint}) {
        Harness h(2);
        h.recent(0);
        h.sh->prompt_victim = &h.rt->slot_session(0);
        h.sh->stop_at_back = true;
        h.opts.prompt_cache = 4;
        h.rt->policy.emplace(1, 0.03, false, false);
        h.rt->in_lines.emplace_back(source == Source::Checkpoint ? "BGEN 1 1 1,2,5" : "BGEN 1 1 3,4,5");
        if (source == Source::Checkpoint) h.rt->bs[0].checks.emplace_back().ids = {1, 2};
        if (source == Source::Ram) {
            basalt::core::SavedConversation image;
            image.live.ids = {3, 4};
            h.rt->conversations->put_slot(std::move(image), 2);
        }
        CHECK(h.rt->dispatch() == Flow::error);   // stop at kv_back, before the read
        CHECK(h.sh->kv_back_calls == 1);
        CHECK(h.sh->prompt_offers == (source == Source::None ? 1 : 0));
        CHECK(h.rt->bs[0].cached == (source != Source::None));
        if (source == Source::Checkpoint) CHECK(!h.sh->restore_calls.empty());
    }
}

void test_force_yield_no_idle_when_the_back_already_fits() {
    Harness h(3);
    h.idle(1);
    h.idle(2);
    h.sh->parks_needed = 0;
    const auto r = h.rt->pool_back(0, 100, true, SessionRuntime::Back::Resume);
    CHECK(r.ok());
    CHECK(h.sh->kv_back_calls == 1);
    CHECK(h.sh->parks == 0);
    CHECK(h.sh->room_take_calls == 0);
    CHECK(h.rt->bs[1].cached && h.rt->bs[2].cached);
}

void test_force_yield_parks_one_when_one_is_enough() {
    Harness h(3);
    h.idle(1);
    h.idle(2);
    h.rt->bs[2].idle_busy = -10.0;   // slot 1 is the older idle conversation
    h.sh->parks_needed = 1;
    const auto r = h.rt->pool_back(0, 100, true, SessionRuntime::Back::Resume);
    CHECK(r.ok());
    CHECK(h.sh->parks == 1);
    CHECK(h.sh->kv_back_calls == 2);
    CHECK(h.sh->room_take_calls == 1);
    CHECK(!h.rt->bs[1].cached);
    CHECK(h.rt->bs[2].cached);
}

void test_force_yield_parks_two_when_two_are_needed() {
    Harness h(3);
    h.idle(1);
    h.idle(2);
    h.sh->parks_needed = 2;
    const auto r = h.rt->pool_back(0, 100, true, SessionRuntime::Back::Resume);
    CHECK(r.ok());
    CHECK(h.sh->parks == 2);
    CHECK(h.sh->kv_back_calls == 3);
    CHECK(h.sh->room_take_calls == 1);
    CHECK(!h.rt->bs[1].cached && !h.rt->bs[2].cached);
}

void test_normal_back_does_not_force_idle_when_experts_want_no_room() {
    Harness h(3);
    h.idle(1);
    h.idle(2);
    h.sh->parks_needed = 0;   // kv_back fits; FakeSession::kv_room_wanted stays 0
    const auto r = h.rt->pool_back(0, 100, true);
    CHECK(r.ok());
    CHECK(h.sh->parks == 0);
    CHECK(h.sh->kv_back_calls == 1);
    CHECK(h.rt->bs[1].cached && h.rt->bs[2].cached);
}

void test_younger_swapped_slot_is_offered_after_an_older_one_cannot_fit() {
    Harness h(2);
    h.swapped(0, 1000);   // cannot fit
    h.swapped(1, 100);    // smaller: the pool can back it
    h.sh->small_limit = 500;
    const bool ok = h.rt->next_batch_window();
    CHECK(ok);
    CHECK(h.sh->restore_calls == std::vector<int>{1});   // slot 1 was offered the pool; slot 0 was refused
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped);    // both wait through the bounded grace
    CHECK(h.rt->bs[1].active && h.rt->bs[1].swapped);
    h.rt->swapped_room_since_ = Clock::now() - std::chrono::seconds(10);   // grace over: the escape ends the newest
    CHECK(h.rt->next_batch_window());
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped);    // slot 0 keeps waiting
    CHECK(!h.rt->bs[1].active && !h.rt->bs[1].swapped);  // slot 1 could not restore: its request ended with `room`
}

void test_swapped_slot_that_cannot_resume_ends_instead_of_spinning() {
    Harness h(1);
    h.swapped(0, 1000);
    h.sh->small_limit = 500;
    CHECK(h.rt->next_batch_window());
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped);   // bounded grace first, not an immediate `room`
    CHECK(h.sh->restore_calls.empty());                  // the pool refused before the device copy
    h.rt->swapped_room_since_ = Clock::now() - std::chrono::seconds(10);
    CHECK(h.rt->next_batch_window());
    CHECK(!h.rt->bs[0].active);
    CHECK(!h.rt->bs[0].swapped);
    CHECK(h.rt->pool_waiting() == 0);
}

void test_new_batch_gets_a_fresh_grace_after_the_previous_batch_drains() {
    Harness h(3);
    h.swapped(0, 1000);
    h.swapped(1, 100);
    h.sh->small_limit = 500;
    CHECK(h.rt->next_batch_window());                     // the first batch starts its grace
    CHECK(h.rt->swapped_room_since_.time_since_epoch().count() != 0);
    h.rt->swapped_room_since_ = Clock::now() - std::chrono::seconds(10);
    CHECK(h.rt->next_batch_window());                     // expired grace: newest slot ends with `room` first
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped);
    CHECK(!h.rt->bs[1].active && !h.rt->bs[1].swapped);
    CHECK(h.rt->swapped_room_since_.time_since_epoch().count() != 0);   // same batch keeps the expired timer for the cascade
    CHECK(h.rt->next_batch_window());                     // the remaining slot ends with `room` without another grace
    CHECK(!h.rt->bs[0].active && !h.rt->bs[0].swapped);
    CHECK(h.rt->swapped_room_since_.time_since_epoch().count() == 0);   // the drained batch leaves no stale timer
    // New batch on the same runtime, already swapped, with a fresh partial holder and a transient PFREE inside its grace.
    h.idle(2);
    const uint64_t owner = h.rt->hold_prompt({{1, 2}, false});
    h.rt->bs[2].partial = true;
    h.rt->bs[2].partial_owner = owner;
    h.swapped(0, 1000);
    h.swapped(1, 100);
    h.sh->restore_calls.clear();
    CHECK(h.rt->next_batch_window());                     // fresh grace, not the previous batch's expired timer
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped && h.rt->bs[1].active && h.rt->bs[1].swapped);
    CHECK(h.rt->swapped_room_since_.time_since_epoch().count() != 0);
    h.rt->prompt_command("PFREE " + std::to_string(owner));
    CHECK(!h.rt->bs[2].partial);
    h.sh->small_limit = 5000;
    h.sh->restore_calls.clear();
    CHECK(h.rt->next_batch_window());                     // the release inside the fresh grace re-offers both slots
    CHECK((h.sh->restore_calls == std::vector<int>{0, 1}));
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped && h.rt->bs[1].active && h.rt->bs[1].swapped);
}

void test_release_inside_the_grace_offers_the_swapped_slots_again() {
    Harness h(3);
    h.swapped(0, 1000);
    h.swapped(1, 100);
    h.idle(2);
    const uint64_t owner = h.rt->hold_prompt({{1, 2}, false});
    h.rt->bs[2].partial = true;   // a held partial read the pool cannot offer yet
    h.rt->bs[2].partial_owner = owner;
    h.sh->small_limit = 500;
    CHECK(h.rt->next_batch_window());
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped && h.rt->bs[1].active && h.rt->bs[1].swapped);
    CHECK(h.sh->restore_calls == std::vector<int>{1});
    // The request that held the partial leaves and its cells free enough room inside the grace.
    h.rt->prompt_command("PFREE " + std::to_string(owner));
    CHECK(!h.rt->bs[2].partial);
    h.sh->small_limit = 5000;
    h.sh->restore_calls.clear();
    CHECK(h.rt->next_batch_window());
    CHECK((h.sh->restore_calls == std::vector<int>{0, 1}));   // both were offered the pool again, not ended with `room`
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped && h.rt->bs[1].active && h.rt->bs[1].swapped);
}

}  // namespace

int main() {
    test_cold_admission_respects_grace_without_pressure();
    test_cold_admission_parks_before_the_first_successful_back();
    test_cold_admission_keeps_a_refused_conversation();
    test_cancelled_cold_admission_keeps_a_recent_conversation();
    test_cold_admission_never_drops_a_recent_short_conversation();
    test_cold_admission_preserves_grace_while_another_slot_runs();
    test_only_cold_deferred_prompts_offer_recent_slots();
    test_force_yield_no_idle_when_the_back_already_fits();
    test_force_yield_parks_one_when_one_is_enough();
    test_force_yield_parks_two_when_two_are_needed();
    test_normal_back_does_not_force_idle_when_experts_want_no_room();
    test_younger_swapped_slot_is_offered_after_an_older_one_cannot_fit();
    test_swapped_slot_that_cannot_resume_ends_instead_of_spinning();
    test_new_batch_gets_a_fresh_grace_after_the_previous_batch_drains();
    test_release_inside_the_grace_offers_the_swapped_slots_again();
    if (g_fail) return 1;
    std::printf("resume_yield_test: ok\n");
    return 0;
}
