import httpx
import pytest
from fastapi.testclient import TestClient

from neuroroute.clients import CallResult
from neuroroute.router import NeuroRoute
from server import app as api


class FakeLLM:
    def __init__(self, fail_cloud=False):
        self.fail_cloud = fail_cloud

    def call(self, tier, messages, think=False, max_tokens=None, use_cache=True, tag="", logprobs=False):
        if self.fail_cloud and tier in ("XL", "XXL"):
            raise httpx.ConnectError("down")
        if self.fail_cloud:                             # the demo host has no 4B/8B model
            raise httpx.HTTPStatusError("404", request=httpx.Request("POST", "http://x"),
                                        response=httpx.Response(404))
        return CallResult(tier=tier, model=f"fake-{tier}", text="Answer: 84", tokens_in=10, tokens_out=5)

    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr("neuroroute.retrieval.INDEX", tmp_path / "index.npz")
    monkeypatch.setattr(api, "limiter", api.RateLimiter(per_minute=3, per_day=5, global_per_day=100))
    monkeypatch.setattr(api, "_router", NeuroRoute(llm=FakeLLM(), learned=False))
    return TestClient(api.app)


def test_route_returns_trace(client):
    r = client.post("/api/route", json={"query": "What is 17*23?"})
    assert r.status_code == 200
    d = r.json()
    assert d["answer"] == "391" and d["final_tier"] == "tool" and d["estimate"]["task_type"] == "arithmetic"


def test_route_uses_cloud_tier(client):
    d = client.post("/api/route", json={"query": "Ravi buys 7 pens at 12 rupees each. How much does he pay?"}).json()
    assert d["final_tier"] == "XL" and d["steps"][-1]["kind"] == "generate"


def test_rejects_bad_input(client):
    assert client.post("/api/route", json={"query": ""}).status_code == 422
    assert client.post("/api/route", json={"query": "x" * 1001}).status_code == 422


def test_rate_limit_per_minute(client):
    codes = [client.post("/api/route", json={"query": "What is 2+2?"}).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]


def test_rate_limiter_windows():
    rl = api.RateLimiter(per_minute=2, per_day=3, global_per_day=4)
    assert rl.check("a", 0) is None and rl.check("a", 1) is None
    assert "minute" in rl.check("a", 2)
    assert rl.check("a", 70) is None
    assert "day" in rl.check("a", 140)                  # 3 per day used
    assert rl.check("b", 150) is None
    assert "budget" in rl.check("c", 160)               # 4 for everyone used
    assert rl.check("a", 86500) is None                 # a day later


def test_cloud_down_without_local_fallback_is_503(monkeypatch, client):
    monkeypatch.setattr(api, "_router", NeuroRoute(llm=FakeLLM(fail_cloud=True), learned=False))
    r = client.post("/api/route", json={"query": "Ravi buys 7 pens at 12 rupees each. How much does he pay?"})
    assert r.status_code == 503
