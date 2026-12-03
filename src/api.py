from typing import Any
from fastapi import FastAPI
from pydantic import BaseModel
from .__main__ import RagCLI

app = FastAPI()


class SearchModel(BaseModel):
    query: str
    k: int


@app.post("/search")
def search(req: SearchModel) -> Any:
    query = req.query
    k = req.k
    rag = RagCLI()
    rag.search(query, k, "bm25")

    return rag.search_result_api


@app.post("/answer")
def answer(req: SearchModel) -> Any:
    query = req.query
    k = req.k

    rag = RagCLI()
    rag.answer(query, k)

    return rag.answer_result_api
