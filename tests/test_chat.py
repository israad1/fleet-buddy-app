"""The model/tool loop, driven by scripted Responses API replies."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

import chat
import config
import tools
import traces
from conftest import FakeClient, rate_limit_error, reply, user

SUM_R1 = ("call_a", "aggregate_runs", {"operation": "sum", "metric": "nitrogen_applied_l", "robot_ids": ["R1"]})
COUNT = ("call_b", "aggregate_runs", {"operation": "count"})


def tool_outputs(request) -> dict:
    """call_id -> decoded output for the function_call_output items in one request."""
    return {item["call_id"]: json.loads(item["output"]) for item in request["input"]
            if isinstance(item, dict) and item.get("type") == "function_call_output"}


def test_immediate_text_answer(fleet):
    trace = chat.run_chat(fleet, [user("hello")], client=FakeClient([reply("Hi.")]))
    assert (trace["outcome"], trace["reply"], trace["totals"]["model_calls"]) == ("answered", "Hi.", 1)


def test_tool_result_goes_back_with_the_matching_call_id(fleet):
    client = FakeClient([reply(tool_calls=[SUM_R1, COUNT]), reply("70 L")])
    trace = chat.run_chat(fleet, [user("How much did R1 apply?")], client=client)

    assert trace["reply"] == "70 L"
    assert [step["kind"] for step in trace["steps"]] == ["model", "tool", "tool", "model"]
    second_request = client.requests[1]
    outputs = tool_outputs(second_request)
    assert outputs["call_a"]["overall"]["value"] == 70 and outputs["call_b"]["overall"]["value"] == 9
    # Every output item of the first response is replayed, including the reasoning item.
    replayed = [getattr(item, "type", None) for item in second_request["input"]]
    assert replayed[1:4] == ["reasoning", "function_call", "function_call"]


def test_instructions_have_the_profile_but_no_rows(fleet):
    client = FakeClient([reply("ok")])
    chat.run_chat(fleet, [user("hi")], client=client)
    request = client.requests[0]
    assert '"robot_ids": ["R1", "R2"]' in request["instructions"]
    assert "2026-03-01T00:05:00Z" not in json.dumps(request["instructions"])    # a ts found only in the rows
    assert "fleet.csv" not in request["instructions"]                           # uploader's free text
    assert request["store"] is False


def test_history_comes_only_from_the_request(fleet):
    history = [user("Who applied most?"), {"role": "assistant", "content": "R1."}, user("And the day before?")]
    client = FakeClient([reply("first"), reply("second")])
    chat.run_chat(fleet, history, client=client)
    chat.run_chat(fleet, [user("fresh start")], client=client)
    assert client.requests[0]["input"] == history
    assert client.requests[1]["input"] == [user("fresh start")]


@pytest.mark.parametrize("bad_call", [
    ("bad", "aggregate_runs", "{not json"),
    ("bad", "no_such_tool", {}),
    ("bad", "aggregate_runs", {"operation": "sum", "metric": "speed"}),
    ("bad", "query_rows", '{"limit": NaN}'),
])
def test_bad_tool_call_is_returned_to_the_model_and_the_turn_recovers(fleet, bad_call):
    client = FakeClient([reply(tool_calls=[bad_call]), reply(tool_calls=[SUM_R1]), reply("70 L")])
    trace = chat.run_chat(fleet, [user("q")], client=client)
    assert "error" in tool_outputs(client.requests[1])["bad"]
    assert trace["steps"][1]["status"] == "error" and trace["steps"][3]["status"] == "ok"
    assert trace["outcome"] == "answered"
    json.dumps(trace, allow_nan=False)


def test_tool_exception_is_returned_to_the_model(fleet, monkeypatch):
    def broken(dataset, **arguments):
        raise ZeroDivisionError("boom")
    monkeypatch.setitem(tools.TOOLS, "aggregate_runs", broken)
    trace = chat.run_chat(fleet, [user("q")], client=FakeClient([reply(tool_calls=[SUM_R1]), reply("sorry")]))
    assert "ZeroDivisionError: boom" in trace["steps"][1]["error"]
    assert trace["outcome"] == "answered"


def test_turn_stops_after_8_model_calls(fleet):
    client = FakeClient(lambda request: reply(tool_calls=[COUNT]))
    trace = chat.run_chat(fleet, [user("q")], client=client)
    assert len(client.requests) == 8 == config.MAX_MODEL_CALLS
    assert (trace["outcome"], trace["totals"]["model_calls"], trace["totals"]["tool_calls"]) == ("capped", 8, 7)
    assert "not run: aggregate_runs" in trace["error"]


def test_text_on_the_8th_call_still_counts_as_an_answer(fleet):
    client = FakeClient([reply(tool_calls=[COUNT])] * 7 + [reply("done")])
    assert chat.run_chat(fleet, [user("q")], client=client)["outcome"] == "answered"


def test_api_failure_is_stored_without_leaking_the_key(fleet):
    client = FakeClient([RuntimeError("Incorrect API key provided: sk-proj-abc123*****xyz")])
    trace = chat.run_chat(fleet, [user("q")], client=client)
    assert trace["outcome"] == "failed" and "this turn failed" in trace["reply"]
    assert traces.get_trace(trace["trace_id"]) == trace
    assert "sk-proj" not in json.dumps(trace)
    assert trace["totals"]["calls_without_usage"] == 1         # unknown, not zero tokens


def test_empty_reply_and_missing_key_are_failures(fleet, monkeypatch):
    assert chat.run_chat(fleet, [user("q")], client=FakeClient([reply("")]))["outcome"] == "failed"
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(chat, "_client", None)
    trace = chat.run_chat(fleet, [user("q")])
    assert trace["outcome"] == "failed" and "OPENAI_API_KEY" in trace["error"]


def test_rate_limit_is_retried_visibly_and_uses_up_model_calls(fleet, monkeypatch):
    monkeypatch.setattr(chat.time, "sleep", lambda seconds: None)
    trace = chat.run_chat(fleet, [user("q")], client=FakeClient([rate_limit_error(), reply("ok")]))
    assert [step["kind"] for step in trace["steps"]] == ["model", "wait", "model"]
    assert trace["totals"]["model_calls"] == 2

    monkeypatch.setattr(config, "RATE_LIMIT_RETRIES", 100)
    client = FakeClient(lambda request: rate_limit_error())
    assert chat.run_chat(fleet, [user("q")], client=client)["outcome"] == "failed"
    assert len(client.requests) == 8                           # retries cannot bypass the cap


def test_no_retry_when_the_account_is_out_of_credit(fleet):
    client = FakeClient([rate_limit_error(code="insufficient_quota")])
    assert chat.run_chat(fleet, [user("q")], client=client)["outcome"] == "failed"
    assert len(client.requests) == 1


def test_concurrent_turns_keep_their_traces_apart(fleet):
    everyone_is_inside = threading.Barrier(6)

    def script(request):
        everyone_is_inside.wait(timeout=5)                     # forces all six turns to overlap
        question = request["input"][0]["content"]
        if len(request["input"]) == 1:
            return reply(tool_calls=[(f"call_{question}", "query_rows", {"limit": int(question)})])
        return reply(f"answer {question}")

    client = FakeClient(script)
    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(lambda n: chat.run_chat(fleet, [user(str(n))], client=client), range(1, 7)))
    for n, trace in enumerate(results, start=1):
        assert trace["question"] == str(n) and trace["reply"] == f"answer {n}"
        assert [step["kind"] for step in trace["steps"]] == ["model", "tool", "model"]
        assert trace["steps"][1]["call_id"] == f"call_{n}" and trace["steps"][1]["result"]["returned_rows"] == n
    assert len({trace["trace_id"] for trace in results}) == 6
