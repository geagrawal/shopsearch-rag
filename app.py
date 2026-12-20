"""FastAPI service for ShopSearch. Run with: uvicorn app:app --port 8000"""
import uuid
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field

import shopsearch as ss

SESSIONS: Dict[str, dict] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ss.init_pipeline(with_models=True)       # load data, indexes, and models once
    app.state.agent = ss.ShopAgent(k=5)
    yield


app = FastAPI(title="ShopSearch", lifespan=lifespan)


class SearchRequest(BaseModel):
    query: str
    k: int = Field(10, ge=1, le=50)
    min_rating: Optional[float] = Field(None, ge=1, le=5)
    min_reviews: Optional[int] = Field(None, ge=1)
    classes: Optional[List[str]] = None


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


@app.get("/health")
def health():
    return {"status": "ok", "products": int(len(ss.products)), "llm_configured": ss.llm_config() is not None}


@app.post("/search")
def search(req: SearchRequest):
    filters = {}
    if req.min_rating is not None:
        filters["min_rating"] = req.min_rating
    if req.min_reviews is not None:
        filters["min_reviews"] = req.min_reviews
    if req.classes:
        filters["classes"] = req.classes
    found = ss.retrieve(req.query, filters, req.k)
    return {"query": req.query, "filters": filters, "products": [ss.product_card(p) for p in found]}


@app.post("/chat")
def chat(req: ChatRequest):
    session_id = req.session_id or str(uuid.uuid4())
    result = app.state.agent.chat(req.message, SESSIONS.get(session_id))
    SESSIONS[session_id] = result.pop("state")
    result["session_id"] = session_id
    return result
