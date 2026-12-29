"""A tiny hand-checkable CSV and a fake OpenAI client. No key, network or official CSV needed."""
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chat  # noqa: E402
import datasets  # noqa: E402
import traces  # noqa: E402

HEADER = "ts,robot_id,field,state,battery_pct,nitrogen_applied_l,distance_m\n"

# Two robots over two days, small enough to add up by hand:
#   R1 on 1 March: 10 + 20 + blank = 30 L, 1000 + 2000 + 0 = 3000 m, so 10 L/km
#   R2 on 1 March: 5 L, 500 m, so 10 L/km; one 10-minute fault, a gap, then one 5-minute fault
#   R1 on 2 March: 40 L, and its distance is blank
FLEET_CSV = HEADER + """\
2026-03-01T00:00:00Z,R1,North,applying,90,10,1000
2026-03-01T00:05:00Z,R1,North,applying,80,20,2000
2026-03-01T00:10:00Z,R1,North,charging,,,0
2026-03-01T00:15:00Z,R1,North,charging,95,0,0
2026-03-01T00:00:00Z,R2,South,applying,50,5,500
2026-03-01T00:05:00Z,R2,South,fault,49,0,0
2026-03-01T00:10:00Z,R2,South,fault,48,0,0
2026-03-01T01:00:00Z,R2,South,fault,47,0,0
2026-03-02T00:00:00Z,R1,South,applying,70,40,
"""


def make_dataset(rows: str, header: str = HEADER) -> datasets.Dataset:
    return datasets.add_dataset((header + rows).encode(), "test.csv")


@pytest.fixture
def fleet() -> datasets.Dataset:
    return datasets.add_dataset(FLEET_CSV.encode(), "fleet.csv")


@pytest.fixture(autouse=True)
def empty_trace_store(monkeypatch):
    monkeypatch.setattr(traces, "_traces", {})


def user(text: str) -> dict:
    return {"role": "user", "content": text}


def reply(text: str = "", tool_calls=(), input_tokens=1000, output_tokens=100):
    """A fake Responses API response. tool_calls is a list of (call_id, name, arguments)."""
    output = [SimpleNamespace(type="reasoning")]
    for call_id, name, arguments in tool_calls:
        text_arguments = arguments if isinstance(arguments, str) else json.dumps(arguments)
        output.append(SimpleNamespace(type="function_call", call_id=call_id, name=name, arguments=text_arguments))
    if text:
        output.append(SimpleNamespace(type="message", content=[SimpleNamespace(text=text)]))
    usage = SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens)
    return SimpleNamespace(output=output, output_text=text, usage=usage)


def rate_limit_error(code=None, retry_after="1"):
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    response = httpx.Response(429, headers={"retry-after": retry_after}, request=request)
    return openai.RateLimitError("slow down", response=response, body={"code": code})


class FakeClient:
    """Stands in for openai.OpenAI. script is a list used in order, or a function of the request."""

    def __init__(self, script):
        self.script = script
        self.requests = []
        self.lock = threading.Lock()
        self.responses = self            # so client.responses.create(...) works

    def create(self, **request):
        with self.lock:
            self.requests.append({**request, "input": list(request["input"])})
            answer = None if callable(self.script) else self.script.pop(0)
        if callable(self.script):
            answer = self.script(request)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def use_client(monkeypatch):
    """Make the app use a FakeClient with the given script."""
    def install(script) -> FakeClient:
        client = FakeClient(script)
        monkeypatch.setattr(chat, "get_client", lambda: client)
        return client
    return install
