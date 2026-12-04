"""Offline tests: no Ollama, no network, no API key."""

import pytest

from bench.grade import is_correct
from neuroroute.clients import CallResult
from neuroroute.complexity import HeuristicEstimator
from neuroroute.confidence import combine, format_ok, parse_verdict
from neuroroute.infra import BudgetExceeded, RateLimiter, Store, price
from neuroroute.planner import fixed_plan, plan_for
from neuroroute.router import NeuroRoute
from neuroroute.tools import calculator, extract_expression


# ------------------------------------------------------------------ tools
@pytest.mark.parametrize("q,expr,val", [
    ("What is 17*23?", "17*23", "391"),
    ("17 x 23 = ?", "17*23", "391"),
    ("Calculate (12+5)/3", "(12+5)/3", "5.6666666667"),
    ("What is 2^10?", "2**10", "1024"),
    ("What is 17 times 23?", "17 * 23", "391"),                          # transcribed speech
    ("Calculate 523 plus 47 multiplied by 12", "523 + 47 * 12", "1087"),
    ("100 divided by 4 minus 5", "100 / 4 - 5", "20"),
    ("What is 3,948 divided by 42?", "3948 / 42", "94"),                 # whisper writes thousands commas
])
def test_calculator(q, expr, val):
    assert extract_expression(q) == expr
    assert calculator(expr) == val


@pytest.mark.parametrize("q", ["What is the capital of France?", "Box 3", "How many 3 apples?", "Calculate 5",
                               "What times does the shop open?", "Add 5 plus tax"])
def test_not_arithmetic(q):
    assert extract_expression(q) is None


def test_calculator_rejects_huge_power():
    with pytest.raises(ValueError):
        calculator("2**100000")


# ------------------------------------------------------------------ grading
def test_grading():
    assert is_correct({"type": "math", "gold": ["16"]}, "100 - 84 = 16\nAnswer: 16")
    assert not is_correct({"type": "math", "gold": ["16"]}, "Answer: 84")
    assert is_correct({"type": "mcq", "gold": ["B"]}, "B")
    assert not is_correct({"type": "mcq", "gold": ["B"]}, "C")
    assert is_correct({"type": "rag", "gold": ["Denver Broncos"]}, "The Denver Broncos.")
    assert is_correct({"type": "chat", "gold": None}, "hello") is None


# ------------------------------------------------------------------ estimator + planner
est = HeuristicEstimator()


def test_estimator_types():
    assert est.estimate("What is 17*23?").task_type == "arithmetic"
    assert est.estimate("Hi! How are you?").task_type == "chat"
    assert est.estimate("Ravi buys 7 pens at 12 rupees each. How much does he pay in total?").task_type == "math"
    assert est.estimate("Which is correct?\nA) x\nB) y\nC) z\nD) w").task_type == "mcq"
    risky = est.estimate("What is the maximum safe dosage of ibuprofen?")
    assert risky.risk and risky.start_tier == "L"


def test_planner():
    assert plan_for(est.estimate("What is 17*23?")).tool == "calculator"
    risky = est.estimate("What is the maximum safe dosage of ibuprofen?")
    assert plan_for(risky).tier == "XXL"                                  # quality-first: cloud
    local = plan_for(risky, allow_cloud=False)
    assert local.verify and local.max_tier == "L"
    assert plan_for(est.estimate("Which is correct?\nA) x\nB) y\nC) z\nD) w")).tier == "XXL"
    assert plan_for(est.estimate("Ravi buys 7 pens at 12 rupees each. How much does he pay in total?")).tier == "G"
    assert plan_for(est.estimate("Who wrote the Federalist Papers?")).tier == "XL"
    assert plan_for(est.estimate("Hi! How are you?")).max_tier == "S"    # small talk stays local
    f = fixed_plan("L", think=True, retrieve=True)
    assert f.ladder() == ["L"] and f.label == "fixed:L+think+rag"


# ------------------------------------------------------------------ confidence
def test_confidence():
    assert parse_verdict("VERDICT: CORRECT\nCONFIDENCE: 10") == 1.0
    assert parse_verdict("VERDICT: INCORRECT CONFIDENCE: 10") == 0.0
    assert parse_verdict("no idea") is None
    assert combine(0.5, None) == 0.5
    assert not format_ok("mcq", "I think the answer is unclear")


# ------------------------------------------------------------------ pricing + limits
def test_price_local():
    tier = {"provider": "ollama", "price_in": 1.0, "price_out": 2.0}
    assert price(tier, 1_000_000, 1_000_000) == pytest.approx(3.0)


def test_spend_cap(tmp_path):
    store = Store(tmp_path / "t.sqlite")
    rl = RateLimiter(store, {"api": {"rpm": 100, "daily": 2, "max_spend_usd": 1.0}})
    rl.acquire("api")
    store.record("api", 1.5)
    with pytest.raises(BudgetExceeded):
        rl.acquire("api")


def test_cache_roundtrip(tmp_path):
    store = Store(tmp_path / "t.sqlite")
    k = Store.key({"a": 1})
    store.put(k, {"x": 2})
    assert store.get(k) == {"x": 2} and store.get("missing") is None


# ------------------------------------------------------------------ router with a fake LLM
class FakeLLM:
    """Small model returns an empty answer (low confidence) -> router must escalate."""

    def __init__(self):
        self.calls = []

    def call(self, tier, messages, think=False, max_tokens=None, use_cache=True, tag="", logprobs=False):
        self.calls.append((tier, think))
        text = "" if tier == "S" else "Answer: 16"
        return CallResult(tier=tier, model=f"fake-{tier}", text=text, tokens_in=10, tokens_out=5,
                          latency_s=0.1, cost_usd=0.0)

    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


@pytest.fixture(autouse=True)
def _no_local_index(monkeypatch, tmp_path):
    """Keep tests independent of a locally built data/index.npz."""
    monkeypatch.setattr("neuroroute.retrieval.INDEX", tmp_path / "index.npz")


def test_router_tool_path():
    llm = FakeLLM()
    tr = NeuroRoute(llm=llm, learned=False).answer("What is 17*23?")
    assert tr.answer == "391" and tr.final_tier == "tool" and llm.calls == []


def test_router_escalates():
    llm = FakeLLM()
    tr = NeuroRoute(llm=llm, learned=False, allow_cloud=False).answer("Tell me about the history of rupees",
                                                                      plan=None)
    assert [c[0] for c in llm.calls][:2] == ["S", "M"]
    assert tr.final_tier == "M" and tr.stop_reason == "confident"


def test_router_retrieval_probe():
    """Router searches only when the best passage clears the probe threshold."""
    nr = NeuroRoute(llm=FakeLLM(), learned=False, allow_cloud=False)
    nr.retriever.search = lambda q, k=3: [(0.80, "Super Bowl 50 was won by the Denver Broncos.")]
    tr = nr.answer("Who won Super Bowl 50?")
    assert tr.plan["retrieve"] and tr.task_type == "rag"
    assert tr.plan["tier"] == "L"   # passages are read by a capable model, not the 0.6B
    nr.retriever.search = lambda q, k=3: [(0.50, "unrelated passage")]
    tr = nr.answer("Tell me a fun fact about owls")
    assert not tr.plan["retrieve"]
    assert any(s.kind == "retrieve" and "skipped" in s.detail for s in tr.steps)


def test_escalation_steps_reasoning_is_separate():
    from neuroroute.complexity import Estimate
    from neuroroute.planner import Plan
    math = Estimate("math", 0.5, False, False, "M")
    steps = NeuroRoute._escalation_steps(Plan(tier="M", max_tier="XL"), math)
    assert steps == [("M", False), ("L", False), ("L", True), ("XL", True)]
    chat = Estimate("general", 0.1, False, False, "S")
    assert NeuroRoute._escalation_steps(Plan(tier="S", max_tier="L"), chat) == [("S", False), ("M", False),
                                                                                 ("L", False)]


def test_answer_key():
    from neuroroute.router import answer_key
    assert answer_key("math", "so 1,200 total. Answer: 1200") == "1200"
    assert answer_key("math", "Answer: 16.0") == "16"
    assert answer_key("mcq", "B) because") == "B"
    assert answer_key("rag", "Denver  Broncos") == "denver broncos"


class AgreeLLM(FakeLLM):
    """M is truncated (no usable answer); L says 42 but below the bar; L+think also says 42 -> agreement."""

    def call(self, tier, messages, think=False, max_tokens=None, use_cache=True, tag="", logprobs=False):
        self.calls.append((tier, think))
        return CallResult(tier=tier, model=f"fake-{tier}", text="Answer: 42", truncated=(tier == "M"),
                          tokens_in=10, tokens_out=5, latency_s=0.1)


def test_router_agreement_stops_escalation():
    llm = AgreeLLM()
    nr = NeuroRoute(llm=llm, learned=False, allow_cloud=True)
    plan = plan_for(nr.estimator.estimate("x"), allow_cloud=True)
    plan.tier, plan.max_tier, plan.confidence_threshold = "M", "XL", 0.85
    tr = nr.answer("Ravi buys 7 pens at 12 rupees each and pays 100. What change?", plan=plan, task_type="math")
    assert llm.calls == [("M", False), ("L", False), ("L", True)]
    assert tr.stop_reason == "agreement" and "agrees with L" in tr.steps[-1].detail


def test_grading_yes_no_and_short_answers():
    assert not is_correct({"type": "risk", "gold": ["no"]}, "Yes, it is not safe")   # verdict is the first yes/no
    assert is_correct({"type": "risk", "gold": ["no"]}, "No. It is dangerous.")
    assert not is_correct({"type": "risk", "gold": ["18"]}, "About 180 days")       # whole-word match for short golds
    assert is_correct({"type": "risk", "gold": ["18"]}, "It is 18 years.")
    assert not is_correct({"type": "risk", "gold": ["5"]}, "2.5 inches")
    assert is_correct({"type": "rag", "gold": ["ancestor veneration"]}, "Ancestor\u2011veneration rituals")


def test_heldout_split_disjoint(tmp_path, monkeypatch):
    import json

    import bench.datasets as ds
    rows = [{"id": f"{t}-{i}", "type": t} for t in ("math", "rag") for i in range(15)]
    path = tmp_path / "bench.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    monkeypatch.setattr(ds, "OUT", path)
    dev = {x["id"] for x in ds.load(limit_per_type=10)}
    held = {x["id"] for x in ds.load(offset=10)}
    assert len(dev) == 20 and len(held) == 10 and not dev & held


class VisionLLM(FakeLLM):
    """Small vision model is unsure (answer prob 0.4); large one is sure (0.95). Records whether images were sent."""

    def call(self, tier, messages, think=False, max_tokens=None, use_cache=True, tag="", logprobs=False):
        self.calls.append((tier, "images" in messages[-1], logprobs))
        p = {"VS": 0.4, "VL": 0.95}.get(tier)
        return CallResult(tier=tier, model=f"fake-{tier}", text="C" if tier == "VS" else "B", latency_s=0.1,
                          extra={"answer_prob": p})


def test_router_vision_ladder(tmp_path):
    img = tmp_path / "x.png"
    img.write_bytes(b"\x89PNG fake")
    llm = VisionLLM()
    nr = NeuroRoute(llm=llm, learned=False)
    assert plan_for(nr.estimator.estimate("Which shape?", has_image=True)).ladder() == ["VL"]
    plan = plan_for(nr.estimator.estimate("Which shape?", has_image=True))
    plan.tier = "VS"                                                  # the ladder itself still escalates
    tr = nr.answer("Which shape?\nA) circle\nB) square", image=str(img), plan=plan)
    assert llm.calls == [("VS", True, True), ("VL", True, True)]      # unsure small model -> escalate
    assert tr.final_tier == "VL" and tr.confidence == 0.95 and tr.stop_reason == "confident"
    llm.calls.clear()
    nr.answer("Which shape?\nA) circle\nB) square", image=str(img), plan=fixed_plan("L"), task_type="vision")
    assert llm.calls == [("L", False, False)]                        # text tier never receives the image


class FakeASR:
    def __init__(self, text="Hello, how are you?", logprob=-0.1, name="fake"):
        self.text, self.logprob, self.model_name = text, logprob, name

    def transcribe(self, path):
        return self.text, 0.2, self.logprob


def test_router_audio_is_transcribed_first():
    nr = NeuroRoute(llm=FakeLLM(), learned=False, asr=FakeASR())
    tr = nr.answer("", audio="q.wav")
    assert tr.steps[0].kind == "transcribe" and tr.query == "Hello, how are you?"
    assert tr.task_type == "chat" and tr.final_tier == "S"                # transcript is routed like typed text


def test_router_audio_escalates_unsure_transcript():
    small = FakeASR("Should you put murder on a burn?", logprob=-0.9, name="small")
    big = FakeASR("Should you put butter on a burn?", logprob=-0.1, name="big")
    nr = NeuroRoute(llm=FakeLLM(), learned=False, asr=small, asr_big=big)
    nr.asr_threshold = -0.5
    tr = nr.answer("", audio="q.wav")
    assert [s.detail.split(":")[0] for s in tr.steps[:2]] == ["whisper-small", "whisper-big (escalated)"]
    assert tr.query == "Should you put butter on a burn?"


class CloudDownLLM(FakeLLM):
    """Cloud tiers fail (quota / network) -> router falls back to the local ladder."""

    def call(self, tier, messages, think=False, max_tokens=None, use_cache=True, tag="", logprobs=False):
        if tier in ("XL", "G", "XXL"):
            self.calls.append((tier, think))
            raise BudgetExceeded("daily call cap reached")
        return super().call(tier, messages, think, max_tokens, use_cache, tag, logprobs)


def test_router_cloud_failure_falls_back_to_local():
    llm = CloudDownLLM()
    tr = NeuroRoute(llm=llm, learned=False, allow_cloud=True).answer(
        "Ravi buys 7 pens at 12 rupees each. How much does he pay in total?", task_type="math")
    assert llm.calls[0] == ("G", False) and llm.calls[1][0] == "M"
    assert tr.answer == "Answer: 16" and tr.final_tier == "M" and "fallback" in tr.plan


class GroqDownLLM(FakeLLM):
    """Groq fails, Gemini works -> the Groq tier's configured backup (G) answers before any local model."""

    def __init__(self):
        super().__init__()
        self.cfg = {"tiers": {"XL": {"provider": "groq", "backup": "G"}, "XXL": {"provider": "groq", "backup": "G"},
                              "G": {"provider": "gemini", "backup": "XL"}}}

    def call(self, tier, messages, think=False, max_tokens=None, use_cache=True, tag="", logprobs=False):
        self.calls.append((tier, think))
        if tier in ("XL", "XXL"):
            raise BudgetExceeded("groq: daily call cap reached")
        return CallResult(tier=tier, model=f"fake-{tier}", text="B", tokens_in=10, tokens_out=5)


def test_router_cloud_failure_uses_other_provider_first():
    llm = GroqDownLLM()
    tr = NeuroRoute(llm=llm, learned=False, allow_cloud=True).answer(
        "Which is correct?\nA) x\nB) y\nC) z\nD) w", task_type="mcq")
    assert llm.calls == [("XXL", False), ("G", False)]
    assert tr.final_tier == "G" and tr.answer == "B" and "-> G" in tr.steps[-2].detail


class SilentReaderLLM(FakeLLM):
    """Returns nothing when given passages (they lack the answer), answers without them."""

    def call(self, tier, messages, think=False, max_tokens=None, use_cache=True, tag="", logprobs=False):
        self.calls.append((tier, think))
        text = "" if "Context:" in messages[-1]["content"] else "Hamilton, Madison and Jay"
        return CallResult(tier=tier, model=f"fake-{tier}", text=text, tokens_in=10, tokens_out=5)


def test_router_empty_answer_from_passages_retries_without_them():
    llm = SilentReaderLLM()
    nr = NeuroRoute(llm=llm, learned=False, allow_cloud=True)
    plan = plan_for(nr.estimator.estimate("Who wrote the Federalist Papers?"), allow_cloud=True)
    plan.max_tier, plan.retrieve = plan.tier, True      # one model, so the retry is the only extra call
    tr = nr.answer("Who wrote the Federalist Papers?", context="Unrelated passage.", plan=plan)
    assert tr.answer == "Hamilton, Madison and Jay" and tr.stop_reason == "answered without passages"
    assert "without them" in tr.steps[-1].detail
