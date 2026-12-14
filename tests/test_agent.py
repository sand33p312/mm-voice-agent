"""Phase 3 agent tests with fake models: speculation, commit gate, fallbacks, routing."""
import asyncio
import collections
from types import SimpleNamespace

import numpy as np

from saccade.agent import Agent
from saccade.asr import MockASR
from saccade.bus import Bus
from saccade.clock import now_ms
from saccade.events import SpeechPaused, SpeechResumed, SpeechStarted
from saccade.llm import LLMError, RateBudget
from saccade.protocol import decode_out
from saccade.scene import SceneMemory
from saccade.tts import MockTTS
from saccade.vision import Keyframe
from saccade.workers import JobScheduler, LocalWorker

CFG = SimpleNamespace(chat_backend="groq", chat_model="", answer_max_tokens=60, await_description_ms=400,
                      hedge_after_ms=0, keepwarm_interval_s=0, groq_model="vision-m", groq_text_models="")


class FakeLLM:
    def __init__(self, fail_429=0, retry_after=None, text="It is a green mug."):
        self.groq_key = "x"
        self.groq_budget = RateBudget()
        self.fail_429, self.retry_after, self.text = fail_429, retry_after, text
        self.calls = []

    async def groq_stream(self, messages, **kw):
        self.calls.append(("groq", messages))
        if self.fail_429 > 0:
            self.fail_429 -= 1
            raise LLMError("groq HTTP 429", 429, self.retry_after)
        await asyncio.sleep(0.01)
        for w in self.text.split(" "):
            yield w + " "

    async def gemini_stream(self, messages, **kw):
        self.calls.append(("gemini", messages))
        for w in "Fallback answer here.".split(" "):
            yield w + " "


def make_agent(llm, scene=None, describer=None, transcript="What colour is the mug?"):
    out = {"json": [], "bytes": []}
    tts = MockTTS(delay_ms=5)
    a = Agent(Bus(), scene or SceneMemory(), out["json"].append, out["bytes"].append, llm,
              JobScheduler([LocalWorker(MockASR(transcript))], "asr"), JobScheduler([LocalWorker(tts)], "tts"),
              tts.sample_rate, CFG, describer=describer)
    return a, out


def paused(utt=1, end_ago_ms=100):
    return SpeechPaused(utterance_id=utt, end_audio_ms=0, end_t=now_ms() - end_ago_ms, silence_ms=64,
                        audio=np.zeros(16000, np.int16))


async def run_turn(a, ev, wait=0.8):
    a._on_paused(ev)
    await asyncio.sleep(wait)
    return a.turn


def test_turn_produces_audio_after_commit_and_records_trace():
    async def go():
        a, out = make_agent(FakeLLM())
        t = await run_turn(a, paused(end_ago_ms=0))
        assert "first_audio" in t.marks and t.marks["first_audio"] >= t.marks["commit"]
        assert out["bytes"] and decode_out(out["bytes"][0])[2] == t.id
        assert out["bytes"][-1][1] & 1                              # last-chunk flag
        assert a.history[-1]["content"].startswith("It is a green mug")
    asyncio.run(go())


def test_resume_before_commit_cancels_and_plays_nothing():
    async def go():
        a, out = make_agent(FakeLLM(), transcript="Can you see my phone and")   # incomplete: long commit delay
        a._on_paused(paused(end_ago_ms=0))
        await asyncio.sleep(0.3)
        a._on_resumed(SpeechResumed(utterance_id=1, resume_audio_ms=0, paused_for_ms=300))
        await asyncio.sleep(0.3)
        assert a.turn.cancelled and out["bytes"] == [] and a.stats["speculative_cancelled"] == 1
        assert any(m.get("type") == "stop" for m in out["json"])
    asyncio.run(go())


def test_429_short_retry_then_success():
    async def go():
        llm = FakeLLM(fail_429=1, retry_after=0.05)
        a, out = make_agent(llm)
        await run_turn(a, paused())
        assert [c[0] for c in llm.calls] == ["groq", "groq"] and a.stats["llm_retries"] == 1 and out["bytes"]
    asyncio.run(go())


def test_429_long_falls_back_to_gemini():
    async def go():
        llm = FakeLLM(fail_429=2, retry_after=10.0)
        a, out = make_agent(llm)
        t = await run_turn(a, paused())
        assert llm.calls[-1][0] == "gemini" and t.response.startswith("Fallback") and out["bytes"]
    asyncio.run(go())


def _kf(i, desc=None):
    return Keyframe(id=i, t=0.0, decided_t=0.0, reason="settled", jpeg=b"\xff\xd8img", thumb_jpeg=b"", width=640,
                    height=480, sharp=1.0, d_key=5.0, description=desc, described_t=now_ms() if desc else None)


def test_waits_for_in_flight_description_instead_of_sending_image():
    async def go():
        scene = SceneMemory()
        scene.add(_kf(1, "OBJECTS: blue mug"), 1)
        kf2 = _kf(2)
        scene.add(kf2, 2)
        ev = asyncio.Event()
        describer = SimpleNamespace(expected_remaining_ms=lambda kid: 150.0, described_event={2: ev})

        async def finish():
            await asyncio.sleep(0.1)
            kf2.description, kf2.described_t = "OBJECTS: green mug", now_ms()
            ev.set()
        asyncio.create_task(finish())
        llm = FakeLLM()
        a, _ = make_agent(llm, scene, describer)
        t = await run_turn(a, paused())
        assert t.path == "text" and "waited" in t.path_reason
        assert "green mug" in str(llm.calls[0][1][-1]["content"])
    asyncio.run(go())


def test_image_path_skipped_when_free_tier_budget_is_exhausted():
    async def go():
        scene = SceneMemory()
        scene.add(_kf(1, "OBJECTS: blue mug"), 1)
        scene.add(_kf(2), 2)                                      # undescribed -> would be image path
        llm = FakeLLM()
        llm.groq_budget.remaining_tokens, llm.groq_budget.reset_tokens_at = 500, 1e12
        a, _ = make_agent(llm, scene)
        t = await run_turn(a, paused())
        assert t.path == "text" and "budget" in t.path_reason and a.stats["image_skipped_budget"] == 1
        assert isinstance(llm.calls[0][1][-1]["content"], str)     # no image attached
    asyncio.run(go())


def test_scheduler_runs_newest_first_and_drops_stale():
    import time

    class Slow:
        name = "slow"

        def work(self, x):
            time.sleep(0.05)
            return x

    async def go():
        sched = JobScheduler([LocalWorker(Slow())], "t")
        order = []
        cancelled = {"old": False}

        async def job(name, prio, stale=lambda: False):
            try:
                order.append(await sched.submit("work", (name,), prio, stale))
            except Exception as e:  # noqa: BLE001
                order.append(type(e).__name__)
        first = asyncio.create_task(job("busy", (0,)))
        await asyncio.sleep(0.01)                     # worker now busy
        jobs = [asyncio.create_task(job("old", (-1,), lambda: cancelled["old"])),
                asyncio.create_task(job("new", (-2,)))]
        await asyncio.sleep(0)
        cancelled["old"] = True                       # old turn cancelled while queued
        await asyncio.gather(first, *jobs)
        return order, sched.stats
    order, stats = asyncio.run(go())
    assert order == ["busy", "new", "StaleJob"] and stats["dropped_stale"] == 1


def test_hedged_request_wins_when_first_is_slow():
    class SlowFirst(FakeLLM):
        async def groq_stream(self, messages, **kw):
            self.calls.append(("groq", messages))
            slow = len(self.calls) == 1
            await asyncio.sleep(0.5 if slow else 0.01)
            for w in ("slow" if slow else "fast answer").split(" "):
                yield w + " "

    async def go():
        llm = SlowFirst()
        a, out = make_agent(llm)
        a.cfg = SimpleNamespace(**{**vars(CFG), "hedge_after_ms": 100})
        t = await run_turn(a, paused(end_ago_ms=0), wait=1.0)
        return a, t, llm
    a, t, llm = asyncio.run(go())
    assert len(llm.calls) == 2 and t.response.startswith("fast") and a.stats["hedge_won"] == 1
    assert t.marks["llm_first"] - t.marks["llm_request"] < 300


def test_budget_counts_input_tokens_per_minute():
    b = RateBudget(itpm_limit=7000)
    b.record_input(5000)
    assert b.can_afford(1500) and not b.can_afford(1815 + 250)


class ChainLLM(FakeLLM):
    """Per-model budgets and blocking like the real client; `capped` models answer 429 (daily cap)."""
    def __init__(self, capped=(), slow=()):
        super().__init__()
        from saccade.llm import LLMClient
        self.capped, self.slow = set(capped), set(slow)
        self.budgets, self.blocked_until = {}, {}
        self.budget = lambda m: LLMClient.budget(self, m)
        self.available = lambda m: LLMClient.available(self, m)
        self.block = lambda m, s: LLMClient.block(self, m, s)

    async def groq_stream(self, messages, model=None, **kw):
        self.calls.append((model, messages))
        if model in self.capped:
            self.block(model, 900)
            raise LLMError("groq HTTP 429 tokens per day", 429, 900.0)
        await asyncio.sleep(0.5 if model in self.slow else 0.01)
        for w in f"answer from {model}".split(" "):
            yield w + " "


def _chain_cfg(**kw):
    return SimpleNamespace(**{**vars(CFG), "groq_text_models": "m1,m2,m3", **kw})


def test_daily_cap_falls_through_to_next_groq_model_not_gemini():
    async def go():
        llm = ChainLLM(capped={"m1"})
        a, out = make_agent(llm)
        a.cfg = _chain_cfg()
        t1 = await run_turn(a, paused(utt=1))
        a._on_started(SpeechStarted(utterance_id=2, onset_audio_ms=0, onset_t=now_ms()))
        await asyncio.sleep(0.05)
        t2 = await run_turn(a, paused(utt=2))
        return llm, t1, t2
    llm, t1, t2 = asyncio.run(go())
    assert t1.llm_backend == "groq:m2" and t1.response.startswith("answer from m2")
    # the capped model is skipped on the next turn instead of costing another failed request
    assert [c[0] for c in llm.calls] == ["m1", "m2", "m2"] and t2.llm_backend == "groq:m2"


def test_hedge_races_the_next_model():
    async def go():
        llm = ChainLLM(slow={"m1"})
        a, out = make_agent(llm)
        a.cfg = _chain_cfg(hedge_after_ms=100, hedge_model="next")
        return await run_turn(a, paused(end_ago_ms=0), wait=1.0)
    t = asyncio.run(go())
    assert t.llm_backend == "groq:m2" and t.detail.get("hedged") == "m2" and t.detail.get("hedge_won")


def test_hedge_duplicates_on_an_independent_connection():
    class StalledLane(ChainLLM):
        async def groq_stream(self, messages, model=None, lane="turn", info=None, **kw):
            self.calls.append((model, lane))
            await asyncio.sleep(0.6 if lane == "turn" else 0.01)     # the turn connection is stalled
            for w in f"answer via {lane}".split(" "):
                yield w + " "

    async def go():
        llm = StalledLane()
        a, out = make_agent(llm)
        a.cfg = _chain_cfg(hedge_after_ms=100)          # default hedge_model = same
        return llm, await run_turn(a, paused(end_ago_ms=0), wait=1.0)
    llm, t = asyncio.run(go())
    assert llm.calls == [("m1", "turn"), ("m1", "hedge")] and t.response.startswith("answer via hedge")
    assert t.marks["llm_first"] - t.marks["llm_request"] < 300 and "loop_lag_max_ms" in t.detail


def test_all_groq_models_capped_uses_gemini():
    async def go():
        llm = ChainLLM(capped={"m1", "m2", "m3"})
        a, out = make_agent(llm)
        a.cfg = _chain_cfg()
        return await run_turn(a, paused())
    t = asyncio.run(go())
    assert t.llm_backend.startswith("gemini") and t.response.startswith("Fallback")


def test_hedge_timing_adapts_per_model_and_skips_images():
    a, _ = make_agent(ChainLLM())
    a.cfg = _chain_cfg(hedge_after_ms=220)
    text = [{"role": "user", "content": "hi"}]
    img = [{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {}}]}]
    assert a._hedge_after_s("m1", text) == 0.22 and a._hedge_after_s("m1", img) is None
    a._ttft_hist["slow"] = collections.deque([400.0, 380.0, 420.0, 410.0])
    assert abs(a._hedge_after_s("slow", text) - 0.738) < 1e-6


LONG = ("Rainbows form when sunlight enters raindrops. The light bends and splits into colours. "
        "Each colour leaves the drop at a slightly different angle. That is why you see bands.")


def _start(utt):
    return SpeechStarted(utterance_id=utt, onset_audio_ms=0, onset_t=now_ms() - 40)


def test_barge_in_ducks_then_stops_and_logs_timing():
    from saccade.events import SpeechCandidate

    async def go():
        a, out = make_agent(FakeLLM(text=LONG))
        t = await run_turn(a, paused(utt=1))
        a.on_client_playback({"turn_id": t.id, "event": "start"})
        await asyncio.sleep(0.3)
        a._on_candidate(SpeechCandidate(onset_audio_ms=0, onset_t=now_ms() - 30))
        a._on_started(_start(2))
        return a, t, out
    a, t, out = asyncio.run(go())
    kinds = [m["type"] for m in out["json"]]
    duck = [m for m in out["json"] if m["type"] == "duck"]
    assert duck and duck[0]["gain"] < 0.5 and kinds.index("duck") < kinds.index("stop")
    assert t.cancelled and t.detail["barge_in"]["detect_ms"] >= 40 and "duck_ms" in t.detail["barge_in"]
    assert a.history[-1]["content"].endswith("(interrupted)")


def test_rejected_candidate_restores_volume():
    from saccade.events import SpeechCandidate, SpeechCandidateRejected

    async def go():
        a, out = make_agent(FakeLLM(text=LONG))
        t = await run_turn(a, paused(utt=1))
        a.on_client_playback({"turn_id": t.id, "event": "start"})
        a._on_candidate(SpeechCandidate(onset_audio_ms=0, onset_t=now_ms()))
        a._on_candidate_rejected(SpeechCandidateRejected(onset_audio_ms=0))
        return t, out
    t, out = asyncio.run(go())
    assert [m["gain"] for m in out["json"] if m["type"] == "duck"] == [0.15, 1.0] and not t.cancelled


def test_false_barge_in_resumes_the_unheard_rest():
    async def go():
        a, out = make_agent(FakeLLM(text=LONG), transcript="Okay.")
        t = await run_turn(a, paused(utt=1))
        a.on_client_playback({"turn_id": t.id, "event": "start"})
        await asyncio.sleep(0.05)          # interrupted early: most of the answer unheard
        a._on_started(_start(2))
        n_before = len(out["bytes"])
        r = await run_turn(a, paused(utt=2), wait=1.0)
        return a, t, r, out, n_before
    a, t, r, out, n_before = asyncio.run(go())
    assert t.cancelled and r.path == "resume" and a.stats["resumed"] == 1
    assert r.response and LONG.endswith(r.response) and len(out["bytes"]) > n_before
    assert a.history[-1]["content"] == LONG          # full answer restored once resumed


def test_unfinished_sounding_turn_defers_the_llm_request_until_near_the_gate():
    """'and the...' waits ~1 s at the commit gate and usually gets cancelled: its request starts
    ~300 ms before the gate instead of at once, so a cancelled one costs no API request."""
    async def go():
        llm = FakeLLM()
        a, out = make_agent(llm, transcript="So what about the")
        a.cfg = SimpleNamespace(**{**vars(CFG), "llm_lead_ms": 300})
        a._on_paused(paused(end_ago_ms=0))
        await asyncio.sleep(0.4)
        early = len(llm.calls)
        await asyncio.sleep(0.8)
        return early, len(llm.calls), a
    early, later, a = asyncio.run(go())
    assert early == 0 and later == 1 and a.stats["llm_deferred"] == 1


def test_no_hedge_when_daily_requests_are_nearly_used_up():
    async def go():
        llm = ChainLLM(slow={"m1"})
        a, out = make_agent(llm)
        a.cfg = _chain_cfg(hedge_after_ms=100)
        llm.budget("m1").remaining_requests = 12
        return llm, await run_turn(a, paused(end_ago_ms=0), wait=1.0)
    llm, t = asyncio.run(go())
    assert [c[0] for c in llm.calls] == ["m1"] and "hedged" not in t.detail
