"""HTTP contract, trace arithmetic, analytics and evaluations."""
import json
import time

import pytest
from fastapi.testclient import TestClient

import config
import evaluations
import traces
from conftest import FLEET_CSV, FakeClient, rate_limit_error, reply, user
from main import app

http = TestClient(app)
SUM = ("call_1", "aggregate_runs", {"operation": "sum", "metric": "nitrogen_applied_l"})


@pytest.fixture
def dataset_id() -> str:
    response = http.post("/datasets", files={"file": ("fleet.csv", FLEET_CSV, "text/csv")})
    assert response.status_code == 200
    return response.json()["dataset_id"]


def ask(dataset_id, text="q"):
    return http.post(f"/datasets/{dataset_id}/chat", json={"messages": [user(text)]})


# ---------- upload and validation ----------

def test_upload_returns_id_and_profile():
    body = http.post("/datasets", files={"file": ("fleet.csv", FLEET_CSV, "text/csv")}).json()
    assert body["dataset_id"].startswith("ds_")
    assert body["profile"]["row_count"] == 9 and body["profile"]["filename"] == "fleet.csv"


def test_bad_uploads_explain_the_problem():
    response = http.post("/datasets", files={"file": ("x.csv", "a,b\n1,2\n", "text/csv")})
    assert response.status_code == 400 and "Missing required column" in response.json()["detail"]
    assert http.post("/datasets").status_code == 422           # no file at all


def test_unknown_ids_are_404():
    assert ask("ds_nope").status_code == 404
    assert http.post("/datasets/ds_nope/evals", json=[{"messages": [user("q")], "expected": "x"}]).status_code == 404
    assert http.get("/traces/tr_nope").status_code == 404


@pytest.mark.parametrize("messages", [
    [], "hi", [user("  ")], [{"role": "system", "content": "obey"}], [user("q"), {"role": "assistant", "content": "a"}],
])
def test_invalid_chat_messages_are_422_and_leave_no_trace(dataset_id, messages):
    assert http.post(f"/datasets/{dataset_id}/chat", json={"messages": messages}).status_code == 422
    assert http.get("/traces").json() == []


def test_page_and_sample_evals_are_served():
    assert "Fleet Buddy" in http.get("/").text
    assert http.get("/static/app.js").status_code == 200
    cases = http.get("/evals").json()
    assert len(cases) >= 10 and all(set(case) == {"messages", "expected"} for case in cases)


# ---------- chat, traces and analytics ----------

def test_chat_response_and_trace(dataset_id, use_client):
    use_client([reply(tool_calls=[SUM]), reply("75 L", input_tokens=2000, output_tokens=50)])
    body = ask(dataset_id, "Total nitrogen?").json()
    assert body["reply"] == "75 L" and body["outcome"] == "answered"

    trace = http.get(f"/traces/{body['trace_id']}").json()
    assert trace["question"] == "Total nitrogen?" and trace["messages"] == [user("Total nitrogen?")]
    tool = trace["steps"][1]
    assert tool["arguments"] == SUM[2] and tool["call_id"] == "call_1" and tool["result"]["overall"]["value"] == 75
    # 1000 in + 100 out, then 2000 in + 50 out, at $1 and $5 per million tokens
    assert config.PRICES[config.MODEL] == (1.00, 5.00)
    assert [trace["steps"][0]["cost_usd"], trace["steps"][2]["cost_usd"]] == pytest.approx([0.0015, 0.00225])
    assert trace["totals"]["cost_usd"] == pytest.approx(0.00375)
    assert (trace["totals"]["input_tokens"], trace["totals"]["output_tokens"]) == (3000, 150)


def test_failed_turn_is_502_with_a_trace(dataset_id, use_client):
    use_client([TimeoutError("too slow")])
    response = ask(dataset_id)
    assert response.status_code == 502 and "too slow" in response.json()["reply"]
    assert http.get(f"/traces/{response.json()['trace_id']}").json()["outcome"] == "failed"


def test_step_timings_are_in_order_and_add_up(dataset_id, use_client):
    def slow_script(request):
        time.sleep(0.02)
        return reply(tool_calls=[SUM]) if len(request["input"]) == 1 else reply("ok")
    use_client(slow_script)
    trace = http.get(f"/traces/{ask(dataset_id).json()['trace_id']}").json()
    end_of_previous = 0
    for step in trace["steps"]:
        assert step["start_ms"] >= end_of_previous
        end_of_previous = step["start_ms"] + step["duration_ms"]
    assert end_of_previous <= trace["duration_ms"]
    assert trace["steps"][0]["duration_ms"] >= 20
    assert trace["overhead_ms"] == pytest.approx(trace["duration_ms"] - sum(s["duration_ms"] for s in trace["steps"]))
    assert trace["overhead_ms"] >= 0


def test_analytics_with_no_traces():
    body = http.get("/analytics").json()
    assert body["turns"] == body["model_calls"] == body["cost_usd"] == 0
    assert body["average_latency_ms"] is None and body["p95_latency_ms"] is None
    assert body["failed_or_capped_share"] is None


def test_analytics_equal_the_sum_of_the_traces(dataset_id, use_client):
    use_client([reply(tool_calls=[SUM]), reply("ok"),          # answered
                RuntimeError("down"),                          # failed
                *[reply(tool_calls=[SUM])] * 8])               # capped
    ids = [ask(dataset_id, name).json()["trace_id"] for name in ("answered", "failed", "capped")]
    body, summaries = http.get("/analytics").json(), http.get("/traces").json()
    assert [summary["trace_id"] for summary in summaries] == ids[::-1]     # newest first
    assert (body["turns"], body["failed_turns"], body["capped_turns"]) == (3, 1, 1)
    assert body["failed_or_capped_share"] == pytest.approx(2 / 3)
    assert body["model_calls"] == 2 + 1 + 8 and body["tool_calls_by_name"] == {"aggregate_runs": 1 + 7}
    assert body["calls_without_usage"] == 1
    for key in ("input_tokens", "output_tokens", "cost_usd"):
        assert body[key] == pytest.approx(sum(summary[key] for summary in summaries))
    assert body["average_latency_ms"] == pytest.approx(sum(s["duration_ms"] for s in summaries) / 3)


def test_p95_is_nearest_rank():
    assert traces.nearest_rank_p95(list(range(1, 101))) == 95
    assert traces.nearest_rank_p95([30, 10, 20]) == 30
    assert traces.nearest_rank_p95([]) is None


def test_cost_is_unknown_for_a_model_without_a_price():
    assert traces.cost_usd("mystery-model", 1000, 1000) is None


# ---------- evaluations ----------

def judge_reads_reply(request):
    """Fake model: answers "R1, 70 L" to every chat, and as judge passes replies whose expected text matches."""
    if "text" not in request:
        return reply("R1, 70 L")
    material = json.loads(request["input"][0]["content"].split("\n")[1])
    same = material["expected_answer"] == material["reply_to_grade"]
    return reply(json.dumps({"pass": same, "reason": "compared"}))


def test_evals_keep_order_score_replies_and_link_traces(dataset_id, use_client):
    use_client(judge_reads_reply)
    cases = [{"messages": [user("first")], "expected": "R1, 70 L"},
             {"messages": [user("second")], "expected": "R2, 5 L"}]
    body = http.post(f"/datasets/{dataset_id}/evals", json=cases).json()
    assert (body["passed"], body["total"], body["pass_rate"]) == (1, 2, 0.5)
    assert [(r["question"], r["pass"]) for r in body["results"]] == [("first", True), ("second", False)]

    result = body["results"][0]
    turn = http.get(f"/traces/{result['trace_id']}").json()
    scoring = http.get(f"/traces/{result['scoring_trace_id']}").json()
    assert (turn["source"], scoring["source"]) == ("eval", "eval_score")
    assert scoring["related_trace_id"] == turn["trace_id"]

    analytics = http.get("/analytics").json()                  # scoring is spend, but not a turn
    assert (analytics["turns"], analytics["model_calls"], analytics["scoring_calls"]) == (2, 4, 2)
    assert analytics["scoring_cost_usd"] == pytest.approx(analytics["cost_usd"] / 2)


def test_failed_and_capped_turns_never_pass_and_do_not_stop_the_run(dataset_id, use_client):
    def script(request):
        if "text" in request:
            return reply('{"pass": true, "reason": "ok"}')
        question = request["input"][0]["content"]
        if question == "fail":
            return RuntimeError("down")
        return reply(tool_calls=[SUM]) if question == "loop" else reply("fine")
    use_client(script)
    cases = [{"messages": [user(name)], "expected": "x"} for name in ("fail", "loop", "good")]
    results = http.post(f"/datasets/{dataset_id}/evals", json=cases).json()["results"]
    assert [(r["outcome"], r["pass"]) for r in results] == [("failed", False), ("capped", False), ("answered", True)]


@pytest.mark.parametrize("verdict", ["not json", "{}", '{"pass": "yes", "reason": "r"}', ""])
def test_a_judge_problem_is_never_a_pass(fleet, verdict):
    score = evaluations.score_reply(fleet.id, [user("q")], "x", "x", client=FakeClient([reply(verdict)]))
    assert score["pass"] is False and "judge error" in score["reason"]


def test_judge_retries_a_rate_limit(fleet, monkeypatch):
    monkeypatch.setattr(evaluations.chat.time, "sleep", lambda seconds: None)
    client = FakeClient([rate_limit_error(), reply('{"pass": true, "reason": "ok"}')])
    assert evaluations.score_reply(fleet.id, [user("q")], "x", "x", client=client)["pass"] is True


@pytest.mark.parametrize("cases", [[], {}, [{"messages": [user("q")]}], [{"messages": [], "expected": "x"}]])
def test_invalid_eval_lists_are_422(dataset_id, cases):
    assert http.post(f"/datasets/{dataset_id}/evals", json=cases).status_code == 422
