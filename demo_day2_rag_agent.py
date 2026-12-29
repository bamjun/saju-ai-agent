"""12/29(화) 캡스톤 점검 · RAG · Agent 확장 및 도구 연동 실증 스크립트 (항목 4 · 5 · 6 · 7)

실행:
    python demo_day2_rag_agent.py        # 4 · 5 · 6 · 7 전체 실행
    python demo_day2_rag_agent.py 4      # [4] State 설계 및 초기 상태만 출력 (캡처용)
    python demo_day2_rag_agent.py 5      # [5] Node & Edge 구조 + 그래프 그림(PNG/SVG/MMD) 생성
    python demo_day2_rag_agent.py 6      # [6] Tool Calling (5종 도구 목록 · LLM 호출 결과)
    python demo_day2_rag_agent.py 7      # [7] 적용한 고급 RAG 6대 기법 목록 · 전체 그래프 실행 결과
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import get_type_hints

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "backend"))

from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402
from manse_tools import SAJU_TOOLS, TOOL_MAP, save_saju_report  # noqa: E402
from saju_graph import (  # noqa: E402
    ADVANCED_RAG_CATALOG,
    NODE_LABELS,
    SajuRagState,
    SajuTeamState,
    build_saju_graph,
    llm,
    new_saju_state,
)

STATE_DESCRIPTIONS = {
    "question": ("SajuRagState", "사용자 원본 상담 질문"),
    "route": ("SajuRagState", "라우팅 경로 (saju_reading | compatibility | theory_qa | general)"),
    "search_strategy": ("SajuRagState", "고급 RAG 검색 전략 (basic | multi_query | hyde | hybrid)"),
    "categories": ("SajuRagState", "ChromaDB 메타데이터 필터링 대상 카테고리 목록"),
    "multi_queries": ("SajuRagState", "Multi-Query 노드가 확장 생성한 명리학 검색 쿼리 3개"),
    "hypothetical_document": ("SajuRagState", "HyDE 노드가 생성한 가상 명리학 해설 문서"),
    "search_queries": ("SajuRagState", "실제 벡터 검색에 투입되는 누적 쿼리 목록"),
    "raw_documents": ("SajuRagState", "1차 ChromaDB(bge-m3) 유사도 검색 원본 조각 목록"),
    "processed_documents": ("SajuRagState", "중복 제거 · 유사도 · 메타데이터 필터 통과 조각 목록"),
    "reranked_documents": ("SajuRagState", "Cross-Encoder(ko-reranker) 재채점 상위 5개 조각"),
    "compressed_context": ("SajuRagState", "질문·사주 관련 핵심 문장만 압축 추출한 참고 근거"),
    "sources": ("SajuRagState", "최종 근거 파일명 목록 (report_agent가 출처로 부착)"),
    "metrics": ("SajuRagState", "쿼리 수 · 단계별 문서 수 · 압축 전/후 글자 수 계측값"),
    "logs": ("SajuRagState", "노드별 실행 요약 기록 (SSE 실시간 스트리밍 연동)"),
    "birth_info": ("SajuTeamState", "생년월일시 · 성별 · 음양력 · 궁합 상대 생년월일"),
    "saju_chart": ("SajuTeamState", "calc_saju_chart 결과 (사주 8글자 · 오행 · 일간 · 신강약 · 십신)"),
    "luck_info": ("SajuTeamState", "calc_daeun_seun(2026 병오년 세운) · calc_compatibility 결과"),
    "tool_calls_log": ("SajuTeamState", "LLM Tool Calling 및 검수 도구 호출 이력(이름·인자·결과)"),
    "draft_answer": ("SajuTeamState", "interpretation_agent가 작성한 사주 풀이 초안"),
    "review_status": ("SajuTeamState", "review_agent 정합성 검수 판정 (pass | revise | stop)"),
    "review_feedback": ("SajuTeamState", "정합성 위반 시 interpretation_agent에 전달할 수정 지시"),
    "revision_count": ("SajuTeamState", "피드백 루프 재작성 횟수 (최대 MAX_REVISION = 2)"),
    "final_answer": ("SajuTeamState", "검수 완료 최종 사주 풀이 + 근거 출처"),
}


def banner(no: str, title: str, subtitle: str) -> None:
    print("\n" + "=" * 78)
    print(f"[{no}] {title}")
    print(f"  · {subtitle}")
    print("=" * 78)


def write_architecture_svg(svg_path: str) -> None:
    """한글 폰트 깨짐 없이 VS Code / 브라우저에서 선명하게 열리는 벡터 그래프 다이어그램 생성."""
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 690" width="1120" height="690"
  font-family="Pretendard, Apple SD Gothic Neo, Noto Sans KR, sans-serif">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
    </marker>
    <marker id="arrLoop" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/>
    </marker>
  </defs>
  <rect width="1120" height="690" fill="#f8fafc"/>
  <text x="36" y="42" font-size="22" font-weight="800" fill="#0f172a">Saju-AI LangGraph Architecture (Node &amp; Edge Diagram)</text>
  <text x="36" y="66" font-size="13" fill="#475569">
    13 Nodes · 4 Conditional Routers · 5 Custom @tools · 6 Advanced RAG Stages · Self-Correction Loop
  </text>

  <!-- Subgraph Frame: Pre-Retrieval & Post-Retrieval RAG -->
  <rect x="330" y="92" width="754" height="330" rx="16" fill="#eff6ff" stroke="#93c5fd" stroke-width="2" stroke-dasharray="7 5"/>
  <text x="348" y="116" font-size="13" font-weight="800" fill="#1d4ed8">Advanced RAG 6-Stage Pipeline (Pre-Retrieval 3 + Post-Retrieval 3)</text>

  <!-- START -->
  <rect x="36" y="210" width="84" height="40" rx="20" fill="#0f172a"/>
  <text x="78" y="235" text-anchor="middle" font-size="13" font-weight="800" fill="#ffffff">START</text>

  <!-- 1. reception_router -->
  <rect x="150" y="192" width="152" height="76" rx="12" fill="#ffffff" stroke="#2563eb" stroke-width="2.5"/>
  <text x="226" y="222" text-anchor="middle" font-size="13" font-weight="800" fill="#0f172a">reception_router</text>
  <text x="226" y="242" text-anchor="middle" font-size="11" fill="#1d4ed8">① Query Routing</text>
  <text x="226" y="258" text-anchor="middle" font-size="10" fill="#64748b">생년월일 파싱 · 전략 결정</text>

  <!-- 2. manse_tool_agent -->
  <rect x="150" y="324" width="152" height="82" rx="12" fill="#f5f3ff" stroke="#7c3aed" stroke-width="2.5"/>
  <text x="226" y="352" text-anchor="middle" font-size="13" font-weight="800" fill="#4c1d95">manse_tool_agent</text>
  <text x="226" y="371" text-anchor="middle" font-size="11" fill="#6d28d9">Tool Calling (bind_tools)</text>
  <text x="226" y="389" text-anchor="middle" font-size="10" fill="#64748b">만세력 · 2026 세운 · 궁합</text>

  <!-- general_answer -->
  <rect x="150" y="488" width="152" height="62" rx="12" fill="#ffffff" stroke="#94a3b8" stroke-width="2"/>
  <text x="226" y="516" text-anchor="middle" font-size="13" font-weight="800" fill="#0f172a">general_answer</text>
  <text x="226" y="535" text-anchor="middle" font-size="10.5" fill="#64748b">일반 대화 · 입력 안내</text>

  <!-- Query Expansion Nodes -->
  <rect x="356" y="138" width="146" height="58" rx="11" fill="#ffffff" stroke="#60a5fa" stroke-width="2"/>
  <text x="429" y="164" text-anchor="middle" font-size="12.5" font-weight="800" fill="#0f172a">basic_query</text>
  <text x="429" y="182" text-anchor="middle" font-size="10.5" fill="#475569">단일 원본 쿼리</text>

  <rect x="356" y="224" width="146" height="64" rx="11" fill="#ffffff" stroke="#2563eb" stroke-width="2.2"/>
  <text x="429" y="250" text-anchor="middle" font-size="12.5" font-weight="800" fill="#0f172a">multi_query</text>
  <text x="429" y="269" text-anchor="middle" font-size="10.5" fill="#1d4ed8">② 명리 쿼리 3개 확장</text>

  <rect x="356" y="324" width="146" height="64" rx="11" fill="#ffffff" stroke="#2563eb" stroke-width="2.2"/>
  <text x="429" y="350" text-anchor="middle" font-size="12.5" font-weight="800" fill="#0f172a">hyde</text>
  <text x="429" y="369" text-anchor="middle" font-size="10.5" fill="#1d4ed8">③ 가상 명리 해설 생성</text>

  <!-- Retrieval & Post-Retrieval -->
  <rect x="556" y="156" width="156" height="68" rx="11" fill="#ffffff" stroke="#0284c7" stroke-width="2.2"/>
  <text x="634" y="183" text-anchor="middle" font-size="13" font-weight="800" fill="#0f172a">retrieval</text>
  <text x="634" y="203" text-anchor="middle" font-size="10.5" fill="#0369a1">ChromaDB · bge-m3 검색</text>

  <rect x="752" y="156" width="166" height="68" rx="11" fill="#ffffff" stroke="#0284c7" stroke-width="2.2"/>
  <text x="835" y="183" text-anchor="middle" font-size="13" font-weight="800" fill="#0f172a">post_processing</text>
  <text x="835" y="203" text-anchor="middle" font-size="10.5" fill="#0369a1">④ 중복제거 · 메타필터링</text>

  <rect x="752" y="286" width="166" height="68" rx="11" fill="#ffffff" stroke="#0284c7" stroke-width="2.2"/>
  <text x="835" y="313" text-anchor="middle" font-size="13" font-weight="800" fill="#0f172a">reranking</text>
  <text x="835" y="333" text-anchor="middle" font-size="10.5" fill="#0369a1">⑤ ko-reranker (CPU)</text>

  <rect x="556" y="286" width="156" height="68" rx="11" fill="#ffffff" stroke="#0284c7" stroke-width="2.2"/>
  <text x="634" y="313" text-anchor="middle" font-size="13" font-weight="800" fill="#0f172a">context_compression</text>
  <text x="634" y="333" text-anchor="middle" font-size="10.5" fill="#0369a1">⑥ 핵심 문장·출처 압축</text>

  <!-- Multi-Agent Interpretation + Review Loop -->
  <rect x="356" y="476" width="184" height="78" rx="12" fill="#f0fdf4" stroke="#16a34a" stroke-width="2.5"/>
  <text x="448" y="506" text-anchor="middle" font-size="13" font-weight="800" fill="#14532d">interpretation_agent</text>
  <text x="448" y="525" text-anchor="middle" font-size="11" fill="#15803d">만세력 + 압축근거 풀이</text>
  <text x="448" y="542" text-anchor="middle" font-size="10" fill="#475569">qwen3.5:4b 생성</text>

  <rect x="604" y="476" width="184" height="78" rx="12" fill="#fffbeb" stroke="#d97706" stroke-width="2.5"/>
  <text x="696" y="506" text-anchor="middle" font-size="13" font-weight="800" fill="#78350f">review_agent</text>
  <text x="696" y="525" text-anchor="middle" font-size="11" fill="#b45309">check_saju_consistency</text>
  <text x="696" y="542" text-anchor="middle" font-size="10" fill="#475569">일간·오행·윤리 규칙 검수</text>

  <rect x="842" y="476" width="144" height="78" rx="12" fill="#ffffff" stroke="#0f766e" stroke-width="2.3"/>
  <text x="914" y="508" text-anchor="middle" font-size="13" font-weight="800" fill="#0f172a">report_agent</text>
  <text x="914" y="528" text-anchor="middle" font-size="10.5" fill="#0f766e">출처 부착 · 최종 응답</text>

  <!-- END -->
  <rect x="1016" y="495" width="74" height="40" rx="20" fill="#0f172a"/>
  <text x="1053" y="520" text-anchor="middle" font-size="13" font-weight="800" fill="#ffffff">END</text>

  <!-- Edges -->
  <line x1="120" y1="230" x2="148" y2="230" stroke="#475569" stroke-width="2.2" marker-end="url(#arr)"/>
  <line x1="226" y1="268" x2="226" y2="322" stroke="#7c3aed" stroke-width="2.2" marker-end="url(#arr)"/>
  <text x="234" y="300" font-size="10" font-weight="700" fill="#6d28d9">saju / 궁합</text>

  <path d="M 180 268 L 180 486" fill="none" stroke="#64748b" stroke-width="2" stroke-dasharray="5 4" marker-end="url(#arr)"/>
  <text x="136" y="454" font-size="10" font-weight="700" fill="#64748b">general</text>

  <path d="M 302 215 L 354 168" fill="none" stroke="#475569" stroke-width="2" marker-end="url(#arr)"/>
  <path d="M 302 232 L 354 252" fill="none" stroke="#475569" stroke-width="2" marker-end="url(#arr)"/>
  <path d="M 302 250 L 354 345" fill="none" stroke="#475569" stroke-width="2" marker-end="url(#arr)"/>
  <path d="M 302 360 L 354 268" fill="none" stroke="#7c3aed" stroke-width="2.2" marker-end="url(#arr)"/>
  <path d="M 302 372 L 354 356" fill="none" stroke="#7c3aed" stroke-width="2" stroke-dasharray="4 3" marker-end="url(#arr)"/>

  <!-- multi -> hyde (hybrid) -->
  <line x1="429" y1="288" x2="429" y2="322" stroke="#2563eb" stroke-width="2.2" marker-end="url(#arr)"/>
  <text x="438" y="310" font-size="10" font-weight="700" fill="#1d4ed8">hybrid</text>

  <!-- query nodes -> retrieval -->
  <path d="M 502 167 L 554 182" fill="none" stroke="#475569" stroke-width="2.2" marker-end="url(#arr)"/>
  <path d="M 502 256 L 554 196" fill="none" stroke="#475569" stroke-width="2.2" marker-end="url(#arr)"/>
  <path d="M 502 356 L 554 206" fill="none" stroke="#475569" stroke-width="2.2" marker-end="url(#arr)"/>

  <!-- RAG internal -->
  <line x1="712" y1="190" x2="750" y2="190" stroke="#0284c7" stroke-width="2.4" marker-end="url(#arr)"/>
  <line x1="835" y1="224" x2="835" y2="284" stroke="#0284c7" stroke-width="2.4" marker-end="url(#arr)"/>
  <line x1="752" y1="320" x2="714" y2="320" stroke="#0284c7" stroke-width="2.4" marker-end="url(#arr)"/>

  <!-- compression -> interpretation -->
  <path d="M 634 354 L 634 405 L 448 405 L 448 474" fill="none" stroke="#16a34a" stroke-width="2.5" marker-end="url(#arr)"/>

  <!-- interpretation -> review -->
  <line x1="540" y1="515" x2="602" y2="515" stroke="#475569" stroke-width="2.4" marker-end="url(#arr)"/>

  <!-- feedback loop: review -> interpretation -->
  <path d="M 696 554 L 696 602 L 448 602 L 448 556" fill="none" stroke="#dc2626" stroke-width="2.5" stroke-dasharray="6 4" marker-end="url(#arrLoop)"/>
  <text x="572" y="622" text-anchor="middle" font-size="11" font-weight="800" fill="#dc2626">revise (피드백 루프 · 최대 MAX_REVISION=2)</text>

  <!-- review -> report -> END -->
  <line x1="788" y1="515" x2="840" y2="515" stroke="#0f766e" stroke-width="2.4" marker-end="url(#arr)"/>
  <text x="814" y="505" text-anchor="middle" font-size="10" font-weight="700" fill="#0f766e">pass</text>
  <line x1="986" y1="515" x2="1014" y2="515" stroke="#475569" stroke-width="2.4" marker-end="url(#arr)"/>

  <!-- general -> END -->
  <path d="M 226 550 L 226 650 L 1053 650 L 1053 537" fill="none" stroke="#94a3b8" stroke-width="2" marker-end="url(#arr)"/>
</svg>
"""
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(svg)


def show_4_state() -> None:
    banner("4", "LangGraph State 설계 (SajuRagState → SajuTeamState 상속)", "RAG 파이프라인 14개 필드 + Multi-Agent·Tool·검수 9개 필드 = 총 23개 필드")
    rag_hints = get_type_hints(SajuRagState)
    team_hints = get_type_hints(SajuTeamState)

    print(f"  {'No':<3} | {'소속 클래스':<14} | {'필드명':<23} | {'타입':<16} | 설명")
    print("  " + "-" * 102)
    for idx, (fname, (cls_name, desc)) in enumerate(STATE_DESCRIPTIONS.items(), 1):
        tp = team_hints.get(fname, rag_hints.get(fname, object))
        tname = getattr(tp, "__name__", str(tp)).replace("typing.", "")
        print(f"  {idx:<3} | {cls_name:<14} | {fname:<23} | {tname:<16} | {desc}")

    sample = new_saju_state(
        "1995-03-15 09:30 남자 2026년 이직 운세",
        {"birth_date": "1995-03-15", "birth_time": "09:30", "gender": "남"},
    )
    print("\n  [초기 State 스냅샷 (new_saju_state)]")
    for k in ["question", "birth_info", "search_strategy", "revision_count", "tool_calls_log", "logs"]:
        print(f"    - {k}: {sample[k]!r}")


def show_5_graph() -> None:
    banner("5", "LangGraph Node & Edge 구조 및 그래프 시각화 파일 생성", "13개 노드 · 4개 조건부 분기(피드백 루프 포함) · Mermaid/SVG/PNG 저장")
    app = build_saju_graph()
    g = app.get_graph()

    print("  [등록된 Node 목록 (13개)]")
    for idx, (nid, label) in enumerate(NODE_LABELS.items(), 1):
        print(f"    {idx:2d}. {nid:<22} : {label}")

    print(f"\n  [연결된 Edge 목록 (총 {len(g.edges)}개)]")
    for e in g.edges:
        kind = "조건부(conditional)" if e.conditional else "고정(direct)     "
        label = f" [{e.data}]" if e.data else ""
        print(f"    - {kind} : {e.source:<22} ──▶ {e.target}{label}")

    docs_dir = os.path.join(ROOT, "docs")
    os.makedirs(docs_dir, exist_ok=True)

    mmd_path = os.path.join(docs_dir, "saju_graph.mmd")
    mmd_text = g.draw_mermaid()
    with open(mmd_path, "w", encoding="utf-8") as f:
        f.write(mmd_text)

    svg_path = os.path.join(docs_dir, "saju_graph.svg")
    write_architecture_svg(svg_path)

    png_path = os.path.join(docs_dir, "saju_graph.png")
    png_status = "미생성"
    try:
        png_bytes = g.draw_mermaid_png()
        with open(png_path, "wb") as f:
            f.write(png_bytes)
        png_status = f"생성 완료 ({len(png_bytes):,} bytes)"
    except Exception as err:
        png_status = f"온라인 렌더링 건너뜀 ({type(err).__name__}) → SVG/MMD로 확인 가능"

    print("\n  [생성된 그래프 시각화 파일]")
    print(f"    1. Mermaid 원본 : {mmd_path}")
    print(f"    2. 고해상도 SVG : {svg_path}")
    print(f"    3. LangGraph PNG: {png_path} ({png_status})")


def show_6_tools() -> None:
    banner("6", "Tool Calling (5종 @tool 도구 목록 · 스키마 · LLM 자동 호출 결과)", "ChatOllama.bind_tools(SAJU_TOOLS) 연동 실증")
    print(f"  [등록된 Custom @tool 목록 ({len(SAJU_TOOLS)}개)]")
    for idx, t in enumerate(SAJU_TOOLS, 1):
        schema_props = list(t.args_schema.model_json_schema().get("properties", {}).keys())
        desc_1st = t.description.splitlines()[0]
        print(f"    {idx}. {t.name:<24} | 인자={schema_props}")
        print(f"       설명: {desc_1st}")

    llm_with_tools = llm.bind_tools(SAJU_TOOLS)
    prompts = [
        "1995-03-15 09:30에 태어난 남자의 사주팔자 만세력과 2026년 세운을 각각 도구로 계산해 주세요.",
        "1995-03-15생과 1996-08-20생 두 사람의 사주 궁합 점수를 도구로 계산해 주세요.",
    ]

    for idx, p in enumerate(prompts, 1):
        print(f"\n  --- [LLM Tool Calling 테스트 {idx}] ---")
        print(f"  질문: {p}")
        t0 = time.time()
        ai_msg = llm_with_tools.invoke([
            SystemMessage(content="질문에 답하기 위해 반드시 제공된 도구를 선택해 tool_calls를 생성하세요."),
            HumanMessage(content=p),
        ])
        elapsed = time.time() - t0
        tcalls = getattr(ai_msg, "tool_calls", []) or []
        print(f"  LLM 선택 도구 수: {len(tcalls)}개 ({elapsed:.2f}초)")
        for tc in tcalls:
            tname, targs = tc["name"], tc["args"]
            result = TOOL_MAP[tname].invoke(targs)
            compact = json.dumps(result, ensure_ascii=False)
            if len(compact) > 160:
                compact = compact[:160] + "..."
            print(f"    ▶ 호출(Action)      : {tname}({json.dumps(targs, ensure_ascii=False)})")
            print(f"    ◀ 결과(Observation) : {compact}")

    rep_path = save_saju_report.invoke({
        "user_name": "김범준",
        "ilju": "경진",
        "answer": "경진 일주 2026년 병오년 관성 운세 요약 리포트 테스트",
        "sources": ["10_대운과_2026_병오년_세운_가이드.txt"],
    })
    print(f"\n  --- [리포트 저장 도구(save_saju_report) 호출 확인] ---\n    ◀ 저장 완료 경로: {rep_path}")


def show_7_advanced_rag() -> None:
    banner("7", "적용한 고급 RAG 6대 기법 목록 및 End-to-End 에이전트 실행 결과", "검색 전 3개 + 검색 후 3개 + 만세력 정합성 피드백 루프 통합 검증")
    print("  [적용한 고급 RAG 6대 기법 요약표]")
    print(f"  {'No':<3} | {'구분':<22} | {'기법명':<34} | {'담당 노드':<20}")
    print("  " + "-" * 88)
    for item in ADVANCED_RAG_CATALOG:
        print(f"  {item['no']:<3} | {item['stage']:<22} | {item['name']:<34} | {item['node']:<20}")
        print(f"      └─ {item['description']}")

    app = build_saju_graph()
    question = "1995년 3월 15일 09시 30분 남자입니다. 2026년 병오년 이직·직장 운세와 부족한 오행 개운법을 알려주세요."
    print("\n  " + "-" * 88)
    print(f"  [End-to-End 통합 실행 질문]\n  Q. {question}")
    t0 = time.time()
    final = app.invoke(new_saju_state(question))
    elapsed = time.time() - t0

    metrics = final.get("metrics") or {}
    chart = final.get("saju_chart") or {}
    print(f"\n  [단계별 고급 RAG · Tool · 검수 실행 로그 ({elapsed:.2f}초)]")
    for line in final.get("logs", []):
        print("    · " + line)

    print("\n  [핵심 파이프라인 수치 요약]")
    print(f"    1) Query Routing       : route={final.get('route')}, strategy={final.get('search_strategy')}")
    print(f"    2) Manse Tool 결과     : 일주={chart.get('ilju')}, 일간={chart.get('ilgan')}, 오행={chart.get('ohaeng_counts')}, 부족={chart.get('missing_ohaeng')}")
    print(f"    3) Multi-Query 생성    : {final.get('multi_queries')}")
    print(f"    4) HyDE 가상 문서(앞)  : {final.get('hypothetical_document', '')[:95]}...")
    print(
        f"    5) 검색 → 필터 → 재순위: 쿼리 {metrics.get('num_queries')}개 → 원본 {metrics.get('num_raw_docs')}개 "
        f"→ 중복제거 {metrics.get('num_deduped_docs')}개 → 필터후보 {metrics.get('num_processed_docs')}개 "
        f"→ Rerank 최종 {metrics.get('num_reranked_docs')}개"
    )
    print(f"    6) Context Compression : {metrics.get('context_len_before')}자 → {metrics.get('context_len_after')}자")
    print(f"    7) 정합성 검수(Review) : status={final.get('review_status')}, revision_count={final.get('revision_count')}")
    print(f"    8) 최종 근거 출처      : {final.get('sources')}")
    print("\n  [최종 사주 풀이 답변 (앞 450자)]")
    preview = final.get("final_answer", "")
    print("  " + preview[:450].replace("\n", "\n  ") + ("..." if len(preview) > 450 else ""))


def main() -> None:
    target = sys.argv[1] if len(sys.argv) > 1 else "all"
    if target in ("all", "4"):
        show_4_state()
    if target in ("all", "5"):
        show_5_graph()
    if target in ("all", "6"):
        show_6_tools()
    if target in ("all", "7"):
        show_7_advanced_rag()


if __name__ == "__main__":
    main()
