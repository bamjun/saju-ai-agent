"""사주 분석 AI Agent · LangGraph Multi-Agent + Advanced RAG 6대 기법 + Tool Calling + 검수 피드백 루프"""
from __future__ import annotations

import json
import os
import re
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langgraph.graph import END, START, StateGraph

try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma

from manse_tools import (
    TOOL_MAP,
    calc_compatibility,
    calc_daeun_seun,
    calc_saju_chart,
    check_saju_consistency,
    compute_compatibility,
    compute_daeun_seun,
    compute_saju_chart,
)

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
DB_DIR = os.environ.get("DB_DIR", "chroma_saju_db")
COLLECTION_NAME = os.environ.get("COLLECTION_NAME", "saju_knowledge")
MODEL = os.environ.get("OLLAMA_MODEL", "qwen3.5:4b")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "bge-m3")
RERANK_MODEL_NAME = "Dongjin-kr/ko-reranker"
SCORE_THRESHOLD = 0.25
POST_PROCESS_LIMIT = 8
RERANK_TOP_N = 5
MAX_REVISION = 2

ADVANCED_RAG_CATALOG = [
    {
        "no": 1,
        "stage": "Pre-Retrieval (검색 전)",
        "name": "Query Routing",
        "node": "reception_router",
        "description": "질문 의도와 생년월일 유무를 분석해 saju_reading / compatibility / theory_qa / general 및 검색 전략(basic · multi_query · hyde · hybrid)으로 분기",
    },
    {
        "no": 2,
        "stage": "Pre-Retrieval (검색 전)",
        "name": "Multi-Query Expansion",
        "node": "multi_query",
        "description": "일상 고민('올해 이직해도 될까요?')을 명리학 전문 검색 쿼리 3개('관성 직장운', '역마살 이동수', '2026 병오년 세운')로 확장",
    },
    {
        "no": 3,
        "stage": "Pre-Retrieval (검색 전)",
        "name": "HyDE (Hypothetical Document)",
        "node": "hyde",
        "description": "질문에 대한 명리학 해설 문체의 가상 답변 문서(2~3문장)를 생성하여 임베딩 검색 쿼리에 추가",
    },
    {
        "no": 4,
        "stage": "Post-Retrieval (검색 후)",
        "name": "Metadata Filtering & Deduplication",
        "node": "post_processing",
        "description": "page_content 중복 제거 + 유사도 임계치(>=0.25) 필터 + category 메타데이터 필터링 (0건 시 자동 완화 안전장치)",
    },
    {
        "no": 5,
        "stage": "Post-Retrieval (검색 후)",
        "name": "Cross-Encoder Reranking",
        "node": "reranking",
        "description": "Dongjin-kr/ko-reranker(CPU)로 [질문, 문서 조각] 쌍을 동시 인코딩·재채점하여 상위 5개 핵심 근거 선별",
    },
    {
        "no": 6,
        "stage": "Post-Retrieval (검색 후)",
        "name": "Context Compression",
        "node": "context_compression",
        "description": "재순위 통과 문서에서 사용자의 사주팔자·질문과 직접 관련된 문장만 [출처 파일명]과 함께 압축 추출",
    },
]

NODE_LABELS = {
    "reception_router": "1. 질문 분석 및 라우팅 (Query Routing)",
    "manse_tool_agent": "2. 만세력·세운·궁합 Tool Calling",
    "basic_query": "3a. 기본 검색 쿼리 (Basic)",
    "multi_query": "3b. 다중 쿼리 확장 (Multi-Query)",
    "hyde": "3c. 가상 명리 문서 생성 (HyDE)",
    "retrieval": "4. ChromaDB 벡터 검색 (bge-m3)",
    "post_processing": "5. 후처리·메타데이터 필터링",
    "reranking": "6. Cross-Encoder 재순위 (ko-reranker)",
    "context_compression": "7. 핵심 명리 근거 압축 (Compression)",
    "interpretation_agent": "8. 사주 풀이 에이전트",
    "review_agent": "9. 만세력 정합성 검수 에이전트",
    "report_agent": "10. 최종 답변 · 출처 정리",
    "general_answer": "일반 안내 응답",
}

llm = ChatOllama(
    model=MODEL,
    base_url=OLLAMA_URL,
    temperature=0,
    reasoning=False,
    num_predict=1024,
    num_ctx=8192,
    keep_alive="15m",
)
embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_URL)

_reranker = None
_reranker_tried = False


def get_reranker():
    global _reranker, _reranker_tried
    if _reranker is None and not _reranker_tried:
        _reranker_tried = True
        try:
            from sentence_transformers import CrossEncoder
            _reranker = CrossEncoder(RERANK_MODEL_NAME, device="cpu")
        except Exception:
            _reranker = None
    return _reranker


def get_vectorstore():
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=DB_DIR,
    )


class SajuRagState(TypedDict, total=False):
    question: str                  # 사용자 원본 질문
    route: str                     # saju_reading | compatibility | theory_qa | general
    search_strategy: str           # basic | multi_query | hyde | hybrid | none
    categories: list[str]          # 메타데이터 필터링 대상 문서 카테고리
    multi_queries: list[str]       # Multi-Query로 확장된 검색 질문 목록
    hypothetical_document: str     # HyDE로 생성한 가상 명리학 해설 문서
    search_queries: list[str]      # 최종 ChromaDB 검색에 투입할 전체 쿼리 목록
    raw_documents: list[dict]      # 1차 벡터 검색 원본 조각 목록
    processed_documents: list[dict]  # 중복·점수·메타데이터 필터 통과 조각
    reranked_documents: list[dict]   # Cross-Encoder 재순위 상위 5개 조각
    compressed_context: str        # 핵심 문장만 추출된 압축 컨텍스트
    sources: list[str]             # 근거 문서 파일명 목록 (코드가 출처 부착)
    metrics: dict                  # 단계별 문서 수·압축 길이 등 수치 기록
    logs: list[str]                # 노드별 실행 로그 (SSE 및 디버깅용)


class SajuTeamState(SajuRagState, total=False):
    birth_info: dict               # 생년월일시·성별·음양력·상대방 생년월일
    saju_chart: dict               # calc_saju_chart 결과 (8글자, 오행, 일간, 십신)
    luck_info: dict                # calc_daeun_seun / calc_compatibility 결과
    tool_calls_log: list[dict]     # Tool Calling 호출 이름·인자·결과 기록
    draft_answer: str              # Interpretation Agent 사주 풀이 초안
    review_status: str             # pass | revise | stop
    review_feedback: str           # Review Agent가 돌려보낸 보완 지시사항
    revision_count: int            # 피드백 루프 재작성 횟수 (최대 MAX_REVISION=2)
    final_answer: str              # 최종 검증 완료 답변 + 출처


def new_saju_state(question: str, birth_info: dict | None = None) -> SajuTeamState:
    return {
        "question": question,
        "birth_info": birth_info or {},
        "route": "",
        "search_strategy": "basic",
        "categories": [],
        "multi_queries": [],
        "hypothetical_document": "",
        "search_queries": [],
        "raw_documents": [],
        "processed_documents": [],
        "reranked_documents": [],
        "compressed_context": "",
        "sources": [],
        "metrics": {},
        "saju_chart": {},
        "luck_info": {},
        "tool_calls_log": [],
        "draft_answer": "",
        "review_status": "",
        "review_feedback": "",
        "revision_count": 0,
        "final_answer": "",
        "logs": [],
    }


SAJU_KEYWORDS = [
    "사주", "오행", "일주", "일간", "십신", "용신", "신살", "병오년", "세운", "대운",
    "역마", "도화", "화개", "관성", "재성", "식상", "인성", "비겁", "궁합", "개운",
    "갑목", "을목", "병화", "정화", "무토", "기토", "경금", "신금", "임수", "계수",
    "운세", "이직", "재물", "연애", "결혼", "합충", "신강", "신약",
]


def reception_router_node(state: SajuTeamState) -> dict:
    q = state["question"]
    birth_info = dict(state.get("birth_info") or {})

    dates = re.findall(r"(19\d{2}|20\d{2})[-./년\s]+(\d{1,2})[-./월\s]+(\d{1,2})", q)
    if dates and not birth_info.get("birth_date"):
        y, m, d = dates[0]
        birth_info["birth_date"] = f"{int(y):04d}-{int(m):02d}-{int(d):02d}"
    if len(dates) >= 2 and not birth_info.get("partner_birth_date"):
        y, m, d = dates[1]
        birth_info["partner_birth_date"] = f"{int(y):04d}-{int(m):02d}-{int(d):02d}"

    tm = re.search(r"(\d{1,2})\s*시(?:\s*(\d{1,2})\s*분)?", q)
    if tm and not birth_info.get("birth_time"):
        hh = int(tm.group(1))
        mm = int(tm.group(2) or 0)
        if "오후" in q and hh < 12:
            hh += 12
        birth_info["birth_time"] = f"{hh:02d}:{mm:02d}"

    if "여자" in q or "여성" in q:
        birth_info.setdefault("gender", "여")
    elif "남자" in q or "남성" in q:
        birth_info.setdefault("gender", "남")

    if "궁합" in q or birth_info.get("partner_birth_date"):
        route, strategy = "compatibility", "multi_query"
        cats = ["compatibility", "relation", "ohaeng"]
    elif birth_info.get("birth_date"):
        route, strategy = "saju_reading", "hybrid"
        cats = ["cheongan", "sipsin", "ohaeng", "daeun_seun", "career", "ilju", "shinsal"]
    elif any(k in q for k in SAJU_KEYWORDS):
        route = "theory_qa"
        strategy = "hyde" if len(q) <= 22 else "multi_query"
        cats = []
    else:
        route, strategy, cats = "general", "none", []

    log = f"[reception_router] route={route}, strategy={strategy}, birth={birth_info.get('birth_date', '없음')}"
    return {
        "birth_info": birth_info,
        "route": route,
        "search_strategy": strategy,
        "categories": cats,
        "logs": state.get("logs", []) + [log],
    }


def route_after_reception(state: SajuTeamState) -> str:
    route = state.get("route", "theory_qa")
    if route == "general":
        return "general_answer"
    if route in ("saju_reading", "compatibility"):
        return "manse_tool_agent"
    return _route_to_query_node(state)


def _route_to_query_node(state: SajuTeamState) -> str:
    strategy = state.get("search_strategy", "basic")
    if strategy in ("multi_query", "hybrid"):
        return "multi_query"
    if strategy == "hyde":
        return "hyde"
    return "basic_query"


def manse_tool_agent_node(state: SajuTeamState) -> dict:
    """LLM bind_tools 기반 Tool Calling + 결정론적 보강으로 만세력·세운·궁합 도구를 실행."""
    bi = state.get("birth_info") or {}
    q = state["question"]
    calc_tools = [calc_saju_chart, calc_daeun_seun, calc_compatibility]
    llm_with_tools = llm.bind_tools(calc_tools)

    tool_prompt = (
        "사용자의 생년월일시 정보를 바탕으로 필요한 사주 계산 도구를 모두 호출하세요.\n"
        f"- 사용자 정보: {json.dumps(bi, ensure_ascii=False)}\n"
        f"- 질문: {q}\n"
        "개인 사주면 calc_saju_chart와 calc_daeun_seun(target_year=2026)을, "
        "두 사람의 궁합이면 calc_compatibility를 호출하세요."
    )

    tool_logs: list[dict] = []
    chart: dict = {}
    luck: dict = {}

    try:
        ai_msg = llm_with_tools.invoke([HumanMessage(content=tool_prompt)])
        for tc in getattr(ai_msg, "tool_calls", []) or []:
            tname = tc["name"]
            targs = tc["args"]
            if tname in TOOL_MAP:
                out = TOOL_MAP[tname].invoke(targs)
                tool_logs.append({"tool": tname, "args": targs, "source": "llm_tool_call", "output": out})
                if tname == "calc_saju_chart":
                    chart = out
                elif tname == "calc_daeun_seun":
                    luck.update(out)
                elif tname == "calc_compatibility":
                    luck["compatibility"] = out
    except Exception:
        pass

    # LLM이 일부 도구를 생략했을 경우 결정론적으로 보완하여 100% 정확도 보장
    if bi.get("birth_date") and not chart:
        args = {
            "birth_date": bi["birth_date"],
            "birth_time": bi.get("birth_time", "12:00"),
            "gender": bi.get("gender", "남"),
            "is_lunar": bool(bi.get("is_lunar", False)),
        }
        chart = compute_saju_chart(**args)
        tool_logs.append({"tool": "calc_saju_chart", "args": args, "source": "deterministic_guard", "output": chart})

    if bi.get("birth_date") and "seun_kr" not in luck:
        args = {"birth_date": bi["birth_date"], "gender": bi.get("gender", "남"), "target_year": int(bi.get("target_year", 2026))}
        seun = compute_daeun_seun(**args)
        luck.update(seun)
        tool_logs.append({"tool": "calc_daeun_seun", "args": args, "source": "deterministic_guard", "output": seun})

    if bi.get("birth_date") and bi.get("partner_birth_date") and "compatibility" not in luck:
        args = {"person_a_date": bi["birth_date"], "person_b_date": bi["partner_birth_date"]}
        comp = compute_compatibility(bi["birth_date"], bi["partner_birth_date"])
        luck["compatibility"] = comp
        tool_logs.append({"tool": "calc_compatibility", "args": args, "source": "deterministic_guard", "output": comp})

    called_names = [t["tool"] for t in tool_logs]
    log = (
        f"[manse_tool_agent] tools={called_names} → 일주={chart.get('ilju', '-')} "
        f"일간={chart.get('ilgan', '-')} 강약={chart.get('strength', '-')}"
    )
    return {
        "saju_chart": chart,
        "luck_info": luck,
        "tool_calls_log": state.get("tool_calls_log", []) + tool_logs,
        "logs": state.get("logs", []) + [log],
    }


def route_after_manse(state: SajuTeamState) -> str:
    return _route_to_query_node(state)


def basic_query_node(state: SajuTeamState) -> dict:
    q = state["question"]
    return {
        "search_queries": [q],
        "logs": state.get("logs", []) + ["[basic_query] 원본 질문 1개로 검색"],
    }


def multi_query_node(state: SajuTeamState) -> dict:
    q = state["question"]
    chart = state.get("saju_chart") or {}
    hint = ""
    if chart:
        hint = (
            f" (참고 사주: 일주={chart.get('ilju')}, 일간={chart.get('ilgan')}, "
            f"부족오행={chart.get('missing_ohaeng')}, 강약={chart.get('strength')})"
        )
    prompt = (
        "사용자의 사주·명리 상담 질문을 ChromaDB 명리학 문서 검색에 적합한 "
        "서로 다른 한국어 검색 쿼리 3개로 변환하세요. 번호나 설명 없이 한 줄에 하나씩만 출력하세요."
    )
    generated: list[str] = []
    try:
        raw = llm.invoke([SystemMessage(content=prompt), HumanMessage(content=q + hint)]).content.strip()
        generated = [ln.strip("-•0123456789. ").strip() for ln in raw.splitlines() if ln.strip()][:3]
    except Exception:
        pass

    if chart and len(generated) < 3:
        generated.append(f"{chart.get('ilju', '')} 일주 {chart.get('ilgan_ohaeng', '')} 일간 성격 직업")

    existing = state.get("search_queries") or [q]
    merged = existing + [g for g in generated if g not in existing]
    log = f"[multi_query] {len(generated)}개 확장 쿼리 생성 (누적 {len(merged)}개)"
    return {
        "multi_queries": generated,
        "search_queries": merged,
        "logs": state.get("logs", []) + [log],
    }


def route_after_multi_query(state: SajuTeamState) -> str:
    return "hyde" if state.get("search_strategy") == "hybrid" else "retrieval"


def hyde_node(state: SajuTeamState) -> dict:
    q = state["question"]
    chart = state.get("saju_chart") or {}
    chart_note = f" (사주 요약: 일주 {chart.get('ilju')}, 일간 {chart.get('ilgan')}, 부족 오행 {chart.get('missing_ohaeng')})" if chart else ""
    prompt = (
        "다음 질문에 대한 답이 될 법한 가상의 명리학 해설서 문단을 2~3문장으로 작성하세요. "
        "천간·지지·오행·십신·세운 용어를 자연스럽게 포함해 사실적인 해설 문체로 작성하세요."
    )
    hyde_doc = ""
    try:
        hyde_doc = llm.invoke([SystemMessage(content=prompt), HumanMessage(content=q + chart_note)]).content.strip()
    except Exception:
        hyde_doc = q

    existing = state.get("search_queries") or [q]
    merged = existing + ([hyde_doc] if hyde_doc else [])
    log = f"[hyde] 가상 명리 해설 문서 생성 ({len(hyde_doc)}자, 누적 쿼리 {len(merged)}개)"
    return {
        "hypothetical_document": hyde_doc,
        "search_queries": merged,
        "logs": state.get("logs", []) + [log],
    }


def retrieval_node(state: SajuTeamState) -> dict:
    vs = get_vectorstore()
    queries = state.get("search_queries") or [state["question"]]
    raw_docs = []
    for q in queries:
        for doc, score in vs.similarity_search_with_relevance_scores(q, k=3):
            raw_docs.append({
                "content": doc.page_content,
                "source": doc.metadata.get("source", "unknown"),
                "category": doc.metadata.get("category", "general"),
                "score": float(score),
            })
    metrics = dict(state.get("metrics") or {})
    metrics["num_queries"] = len(queries)
    metrics["num_raw_docs"] = len(raw_docs)
    log = f"[retrieval] 쿼리 {len(queries)}개 → 총 {len(raw_docs)}개 조각 검색"
    return {"raw_documents": raw_docs, "metrics": metrics, "logs": state.get("logs", []) + [log]}


def post_processing_node(state: SajuTeamState) -> dict:
    raw = state.get("raw_documents", [])
    seen, deduped = set(), []
    for d in raw:
        if d["content"] not in seen:
            seen.add(d["content"])
            deduped.append(d)

    score_ok = [d for d in deduped if d["score"] >= SCORE_THRESHOLD]
    if not score_ok:
        score_ok = sorted(deduped, key=lambda x: x["score"], reverse=True)[:POST_PROCESS_LIMIT]

    cats = set(state.get("categories") or [])
    cat_ok = [d for d in score_ok if (not cats or d["category"] in cats)]
    if not cat_ok:
        cat_ok = score_ok

    cat_ok.sort(key=lambda d: d["score"], reverse=True)
    processed = cat_ok[:POST_PROCESS_LIMIT]

    metrics = dict(state.get("metrics") or {})
    metrics["num_deduped_docs"] = len(deduped)
    metrics["num_processed_docs"] = len(processed)
    log = (
        f"[post_processing] 원본 {len(raw)}개 → 중복제거 {len(deduped)}개 "
        f"→ 점수·메타필터 {len(cat_ok)}개 → 후보 {len(processed)}개"
    )
    return {"processed_documents": processed, "metrics": metrics, "logs": state.get("logs", []) + [log]}


def reranking_node(state: SajuTeamState) -> dict:
    candidates = state.get("processed_documents", [])
    if not candidates:
        return {"reranked_documents": [], "logs": state.get("logs", []) + ["[reranking] 후보 없음"]}
    model = get_reranker()
    if model is not None:
        scores = model.predict([[state["question"], d["content"]] for d in candidates])
        for d, s in zip(candidates, scores):
            d["rerank_score"] = float(s)
        reranked = sorted(candidates, key=lambda d: d["rerank_score"], reverse=True)[:RERANK_TOP_N]
    else:
        for d in candidates:
            d["rerank_score"] = d["score"]
        reranked = candidates[:RERANK_TOP_N]

    sources = sorted({d["source"] for d in reranked})
    metrics = dict(state.get("metrics") or {})
    metrics["num_reranked_docs"] = len(reranked)
    top_score = reranked[0].get("rerank_score", 0.0) if reranked else 0.0
    log = f"[reranking] Cross-Encoder 후보 {len(candidates)}개 → 상위 {len(reranked)}개 (1위 점수={top_score:.4f})"
    return {"reranked_documents": reranked, "sources": sources, "metrics": metrics, "logs": state.get("logs", []) + [log]}


def context_compression_node(state: SajuTeamState) -> dict:
    docs = state.get("reranked_documents", [])
    docs_text = "\n\n".join(f"[{d['source']}]\n{d['content']}" for d in docs)
    if not docs_text:
        return {"compressed_context": "", "logs": state.get("logs", []) + ["[context_compression] 문서 없음"]}

    chart = state.get("saju_chart") or {}
    chart_hint = f" (사용자 일간: {chart.get('ilgan', '미지정')}, 일주: {chart.get('ilju', '미지정')})" if chart else ""
    prompt = (
        "다음 명리학 문서에서 사용자의 질문과 사주 해석에 꼭 필요한 핵심 문장만 추출하세요.\n"
        "- 문서에 없는 내용을 추가하지 마세요.\n"
        "- 각 문단 앞에 [파일명]을 반드시 유지하세요."
    )
    compressed = llm.invoke([
        SystemMessage(content=prompt),
        HumanMessage(content=f"질문: {state['question']}{chart_hint}\n\n문서:\n{docs_text}"),
    ]).content.strip()

    metrics = dict(state.get("metrics") or {})
    metrics["context_len_before"] = len(docs_text)
    metrics["context_len_after"] = len(compressed)
    log = f"[context_compression] {len(docs_text)}자 → {len(compressed)}자 압축"
    return {"compressed_context": compressed, "metrics": metrics, "logs": state.get("logs", []) + [log]}


def interpretation_agent_node(state: SajuTeamState) -> dict:
    chart = state.get("saju_chart") or {}
    must_mention = f"풀이에 반드시 계산된 일간 '{chart.get('ilgan')}'과 일주 '{chart.get('ilju')}'를 명시하세요. " if chart else ""
    system = (
        "당신은 명리학 전문 사주 상담 AI입니다. [만세력 계산 결과]와 [명리학 참고 근거]만 사용해 "
        "친절하고 구조화된 한국어 풀이를 작성하세요. " + must_mention +
        "단정적 불행 예언은 금지하고 건설적 조언을 제공하세요. 출처 목록은 프로그램이 붙이므로 쓰지 마세요."
    )
    human = (
        f"[만세력 계산 결과]\n{json.dumps(chart, ensure_ascii=False)}\n\n"
        f"[대운·세운/궁합]\n{json.dumps(state.get('luck_info') or {}, ensure_ascii=False)}\n\n"
        f"[명리학 참고 근거]\n{state.get('compressed_context', '')}\n\n"
        f"[사용자 질문]\n{state['question']}"
    )
    if state.get("review_feedback"):
        human += f"\n\n[검수 피드백 - 반드시 반영해 수정]\n{state['review_feedback']}"
    draft = llm.invoke([SystemMessage(content=system), HumanMessage(content=human)]).content.strip()
    log = f"[interpretation_agent] 풀이 생성 ({len(draft)}자, 수정 {state.get('revision_count', 0)}회차)"
    return {"draft_answer": draft, "logs": state.get("logs", []) + [log]}


def review_agent_node(state: SajuTeamState) -> dict:
    chart = state.get("saju_chart") or {}
    args = {
        "ilgan_kr": chart.get("ilgan_kr", ""),
        "ilgan_ohaeng": chart.get("ilgan_ohaeng", ""),
        "draft_answer": state.get("draft_answer", ""),
        "sources": state.get("sources") or [],
    }
    checked = check_saju_consistency.invoke(args)
    tool_entry = {
        "tool": "check_saju_consistency",
        "args": {"ilgan_kr": args["ilgan_kr"], "sources_cnt": len(args["sources"])},
        "source": "review_tool",
        "output": checked,
    }

    if checked["passed"]:
        return {
            "review_status": "pass",
            "review_feedback": "",
            "tool_calls_log": state.get("tool_calls_log", []) + [tool_entry],
            "logs": state.get("logs", []) + ["[review_agent] check_saju_consistency 통과(pass)"],
        }
    rev = state.get("revision_count", 0)
    if rev < MAX_REVISION:
        return {
            "review_status": "revise",
            "review_feedback": checked["feedback"],
            "revision_count": rev + 1,
            "tool_calls_log": state.get("tool_calls_log", []) + [tool_entry],
            "logs": state.get("logs", []) + [f"[review_agent] 보완 필요(revise {rev + 1}/{MAX_REVISION}): {checked['feedback']}"],
        }
    return {
        "review_status": "stop",
        "review_feedback": checked["feedback"],
        "tool_calls_log": state.get("tool_calls_log", []) + [tool_entry],
        "logs": state.get("logs", []) + ["[review_agent] 최대 수정 횟수 도달(stop)"],
    }


def route_after_review(state: SajuTeamState) -> str:
    return "interpretation_agent" if state.get("review_status") == "revise" else "report_agent"


def report_agent_node(state: SajuTeamState) -> dict:
    sources = state.get("sources") or []
    answer = state.get("draft_answer", "")
    if sources:
        answer += "\n\n**출처:** " + ", ".join(sources)
    return {"final_answer": answer, "logs": state.get("logs", []) + ["[report_agent] 최종 답변 및 출처 정리 완료"]}


def general_answer_node(state: SajuTeamState) -> dict:
    ans = llm.invoke([
        SystemMessage(content="당신은 친절한 사주·명리 AI 어시스턴트입니다. 생년월일시를 입력하면 정확한 만세력 사주 풀이가 가능함을 안내하며 질문에 답하세요."),
        HumanMessage(content=state["question"]),
    ]).content.strip()
    return {"final_answer": ans, "logs": state.get("logs", []) + ["[general_answer] 일반 대화 응답"]}


def build_saju_graph():
    g = StateGraph(SajuTeamState)
    g.add_node("reception_router", reception_router_node)
    g.add_node("manse_tool_agent", manse_tool_agent_node)
    g.add_node("basic_query", basic_query_node)
    g.add_node("multi_query", multi_query_node)
    g.add_node("hyde", hyde_node)
    g.add_node("retrieval", retrieval_node)
    g.add_node("post_processing", post_processing_node)
    g.add_node("reranking", reranking_node)
    g.add_node("context_compression", context_compression_node)
    g.add_node("interpretation_agent", interpretation_agent_node)
    g.add_node("review_agent", review_agent_node)
    g.add_node("report_agent", report_agent_node)
    g.add_node("general_answer", general_answer_node)

    g.add_edge(START, "reception_router")
    g.add_conditional_edges(
        "reception_router",
        route_after_reception,
        {
            "general_answer": "general_answer",
            "manse_tool_agent": "manse_tool_agent",
            "basic_query": "basic_query",
            "multi_query": "multi_query",
            "hyde": "hyde",
        },
    )
    g.add_conditional_edges(
        "manse_tool_agent",
        route_after_manse,
        {
            "basic_query": "basic_query",
            "multi_query": "multi_query",
            "hyde": "hyde",
        },
    )
    g.add_conditional_edges(
        "multi_query",
        route_after_multi_query,
        {
            "hyde": "hyde",
            "retrieval": "retrieval",
        },
    )
    g.add_edge("basic_query", "retrieval")
    g.add_edge("hyde", "retrieval")
    g.add_edge("retrieval", "post_processing")
    g.add_edge("post_processing", "reranking")
    g.add_edge("reranking", "context_compression")
    g.add_edge("context_compression", "interpretation_agent")
    g.add_edge("interpretation_agent", "review_agent")
    g.add_conditional_edges(
        "review_agent",
        route_after_review,
        {"interpretation_agent": "interpretation_agent", "report_agent": "report_agent"},
    )
    g.add_edge("report_agent", END)
    g.add_edge("general_answer", END)
    return g.compile()
