"""사주 분석 AI Agent · FastAPI 백엔드 (/health · /chart · /chat_async · /chat_stream SSE)

실행:
    cd backend && DB_DIR=../chroma_saju_db uvicorn main:api --host 0.0.0.0 --port 8004 --reload
"""
from __future__ import annotations

import json
import os
import time
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

load_dotenv()

from manse_tools import compute_daeun_seun, compute_saju_chart  # noqa: E402
from saju_graph import NODE_LABELS, build_saju_graph, get_reranker, new_saju_state  # noqa: E402

saju_graph = build_saju_graph()
get_reranker()


class ChartRequest(BaseModel):
    birth_date: str = Field(..., examples=["1995-03-15"])
    birth_time: str = Field("12:00", examples=["09:30"])
    gender: str = Field("남", examples=["남"])
    is_lunar: bool = Field(False)
    target_year: int = Field(2026)


class ChatRequest(BaseModel):
    question: str = Field(..., examples=["1995년 3월 15일 오전 9시 30분 남자입니다. 올해 이직 운과 재물운을 알려주세요."])
    birth_date: Optional[str] = None
    birth_time: Optional[str] = "12:00"
    gender: Optional[str] = "남"
    is_lunar: bool = False
    partner_birth_date: Optional[str] = None


class ChatResponse(BaseModel):
    question: str
    answer: str
    route: str
    strategy: str
    saju_chart: dict
    luck_info: dict
    sources: list[str]
    review_status: str
    revision_count: int
    seconds: float


api = FastAPI(
    title="사주 분석 AI Agent (Saju-AI) API",
    description="결정론적 만세력 Tool + 명리학 Advanced RAG + LangGraph Multi-Agent 비동기/SSE API",
    version="1.0.0",
)


def _extract_birth_info(req: ChatRequest) -> dict:
    info = {}
    if req.birth_date:
        info["birth_date"] = req.birth_date
        info["birth_time"] = req.birth_time or "12:00"
        info["gender"] = req.gender or "남"
        info["is_lunar"] = req.is_lunar
    if req.partner_birth_date:
        info["partner_birth_date"] = req.partner_birth_date
    return info


def _build_payload(final: dict, seconds: float) -> dict:
    return {
        "question": final.get("question", ""),
        "answer": final.get("final_answer", ""),
        "route": final.get("route", ""),
        "strategy": final.get("search_strategy", ""),
        "saju_chart": final.get("saju_chart") or {},
        "luck_info": final.get("luck_info") or {},
        "sources": final.get("sources") or [],
        "review_status": final.get("review_status", ""),
        "revision_count": int(final.get("revision_count", 0)),
        "seconds": round(seconds, 1),
    }


def sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@api.get("/health", summary="서버 상태 확인")
def health():
    return {
        "status": "ok",
        "service": "saju-ai-agent",
        "ollama_url": os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"),
        "db_dir": os.environ.get("DB_DIR", "chroma_saju_db"),
    }


@api.post("/chart", summary="만세력 8글자 및 오행 즉시 계산")
def chart_endpoint(req: ChartRequest):
    try:
        chart = compute_saju_chart(req.birth_date, req.birth_time, req.gender, req.is_lunar)
        luck = compute_daeun_seun(req.birth_date, req.gender, req.target_year)
        return {"saju_chart": chart, "luck_info": luck}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"날짜 형식 오류(YYYY-MM-DD): {e}")


@api.post("/chat_async", response_model=ChatResponse, summary="비동기 사주 상담 (JSON)")
async def chat_async(req: ChatRequest):
    q = req.question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="질문이 비어 있습니다.")
    start = time.time()
    final = await saju_graph.ainvoke(new_saju_state(q, _extract_birth_info(req)))
    return ChatResponse(**_build_payload(final, time.time() - start))


async def _event_stream(req: ChatRequest):
    q = req.question.strip()
    start = time.time()
    yield sse_event("start", {"question": q})
    final = None
    try:
        async for mode, chunk in saju_graph.astream(
            new_saju_state(q, _extract_birth_info(req)),
            stream_mode=["updates", "values"],
        ):
            if mode == "updates":
                for node, update in chunk.items():
                    logs = (update or {}).get("logs") or []
                    msg = logs[-1] if logs else ""
                    yield sse_event("node", {
                        "node": node,
                        "label": NODE_LABELS.get(node, node),
                        "message": msg,
                        "seconds": round(time.time() - start, 1),
                    })
            else:
                final = chunk
        yield sse_event("done", _build_payload(final or {}, time.time() - start))
    except Exception as err:
        yield sse_event("error", {"message": f"{type(err).__name__}: {err}"})


@api.post("/chat_stream", summary="비동기 사주 상담 (SSE 실시간 스트리밍)")
async def chat_stream(req: ChatRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="질문이 비어 있습니다.")
    return StreamingResponse(_event_stream(req), media_type="text/event-stream")
