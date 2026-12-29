"""HTTP routes. The work happens in datasets, chat, traces and evaluations.

Routes are plain `def`, so FastAPI runs each request in a worker thread and a slow
OpenAI call does not block the others.
"""
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import AfterValidator, BaseModel, Field

import chat
import config
import datasets
import evaluations
import traces

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="Fleet Buddy")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

NonBlank = Annotated[str, Field(pattern=r"\S")]


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: NonBlank


def ends_with_user(messages: list[Message]) -> list[Message]:
    if messages[-1].role != "user":
        raise ValueError("the last message must have role 'user'")
    return messages


Conversation = Annotated[list[Message], Field(min_length=1), AfterValidator(ends_with_user)]


class ChatRequest(BaseModel):
    messages: Conversation


class EvalCase(BaseModel):
    messages: Conversation
    expected: NonBlank


def find_dataset(dataset_id: str) -> datasets.Dataset:
    dataset = datasets.get_dataset(dataset_id)
    if dataset is None:
        raise HTTPException(404, f"Unknown dataset '{dataset_id}'. Upload a CSV with POST /datasets first.")
    return dataset


@app.post("/datasets")
def upload_dataset(file: UploadFile):
    raw = file.file.read(config.MAX_UPLOAD_BYTES + 1)
    if len(raw) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(400, f"The file is larger than {config.MAX_UPLOAD_BYTES // 1024 ** 2} MB.")
    try:
        dataset = datasets.add_dataset(raw, file.filename or "")
    except datasets.DatasetError as error:
        raise HTTPException(400, str(error))
    return {"dataset_id": dataset.id, "profile": dataset.profile}


@app.post("/datasets/{dataset_id}/chat")
def post_chat(dataset_id: str, body: ChatRequest):
    dataset = find_dataset(dataset_id)
    trace = chat.run_chat(dataset, [message.model_dump() for message in body.messages])
    answer = {"reply": trace["reply"], "trace_id": trace["trace_id"], "outcome": trace["outcome"]}
    # Same body either way. 502 tells API clients that no answer was produced.
    return JSONResponse(answer, status_code=502 if trace["outcome"] == "failed" else 200)


@app.post("/datasets/{dataset_id}/evals")
def post_evals(dataset_id: str, cases: Annotated[list[EvalCase], Field(min_length=1)]):
    dataset = find_dataset(dataset_id)
    return evaluations.run_evals(dataset, [case.model_dump() for case in cases])


@app.get("/evals")
def get_sample_evals():
    """The bundled evals.json, so the UI can post it back to the route above."""
    return FileResponse(ROOT / "evals.json", media_type="application/json")


@app.get("/traces")
def get_traces():
    return traces.list_summaries()


@app.get("/traces/{trace_id}")
def get_trace(trace_id: str):
    trace = traces.get_trace(trace_id)
    if trace is None:
        raise HTTPException(404, f"Unknown trace '{trace_id}'.")
    return trace


@app.get("/analytics")
def get_analytics():
    return traces.analytics()


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")
