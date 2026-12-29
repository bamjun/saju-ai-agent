# 사주 분석 AI Agent (Saju-AI)

> **AI Shift Track 2기 캡스톤 프로젝트 · 김범준**  
> 결정론적 만세력 Tool Calling(5종) + 명리학 Advanced RAG(6대 기법) + LangGraph Multi-Agent 검수 피드백 루프 기반 개인화 사주 상담 시스템

---

## 1. 핵심 아키텍처 (Node & Edge 구조)

![Saju-AI LangGraph Diagram](docs/saju_graph.svg)

```mermaid
flowchart TD
    START([START]) --> REC[reception_router<br/>1. Query Routing]
    REC -->|general| GEN[general_answer]
    REC -->|saju_reading / compatibility| MANSE[manse_tool_agent<br/>Tool Calling 5종]
    REC -->|theory_qa| MQ[multi_query<br/>2. Multi-Query]
    REC -->|theory_qa short| HYDE[hyde<br/>3. HyDE]

    MANSE -->|multi_query / hybrid| MQ
    MANSE -->|hyde| HYDE
    MANSE -->|basic| BQ[basic_query]

    MQ -->|hybrid| HYDE
    MQ -->|multi_query| RET[retrieval<br/>ChromaDB · bge-m3]
    BQ --> RET
    HYDE --> RET

    RET --> POST[post_processing<br/>4. 중복제거 · Metadata Filter]
    POST --> RR[reranking<br/>5. ko-reranker CPU]
    RR --> COMP[context_compression<br/>6. 핵심 문장·출처 압축]

    COMP --> INTERP[interpretation_agent<br/>만세력 + 압축근거 사주 풀이]
    INTERP --> REV[review_agent<br/>check_saju_consistency 검수]
    REV -->|revise · max 2| INTERP
    REV -->|pass / stop| REP[report_agent<br/>출처 코드 부착]

    GEN --> END([END])
    REP --> END
```

---

## 2. LangGraph State 설계 (`SajuRagState` → `SajuTeamState`)

- **`SajuRagState` (RAG 14개 필드)**: `question`, `route`, `search_strategy`, `categories`, `multi_queries`, `hypothetical_document`, `search_queries`, `raw_documents`, `processed_documents`, `reranked_documents`, `compressed_context`, `sources`, `metrics`, `logs`
- **`SajuTeamState` (Agent/Tool/검수 9개 확장 필드)**: `birth_info`, `saju_chart`, `luck_info`, `tool_calls_log`, `draft_answer`, `review_status`, `review_feedback`, `revision_count`, `final_answer`

---

## 3. Custom Tool Calling 목록 (5종 `@tool`)

| 도구명 | 인자 | 기능 |
|---|---|---|
| `calc_saju_chart` | `birth_date`, `birth_time`, `gender`, `is_lunar` | 사주팔자 8글자 · 오행 분포 · 일간 · 신강/신약 · 십신 결정론적 계산 |
| `calc_daeun_seun` | `birth_date`, `gender`, `target_year` | 대상 연도(예: 2026 병오년) 세운 간지 및 일간 기준 십신 산출 |
| `calc_compatibility` | `person_a_date`, `person_b_date` | 두 사람의 일간합 · 일지합충 · 오행 보완도 궁합 점수 계산 |
| `check_saju_consistency` | `ilgan_kr`, `ilgan_ohaeng`, `draft_answer`, `sources` | 풀이와 실제 만세력(일간·오행)·출처·상담 윤리 정합성 규칙 검수 |
| `save_saju_report` | `user_name`, `ilju`, `answer`, `sources` | 완료된 사주 상담 결과를 Markdown 리포트 파일로 저장 |

---

## 4. 적용한 Advanced RAG 6대 기법

1. **Query Routing** (`reception_router`): 질문 의도·생년월일 유무에 따라 경로(`saju_reading` / `compatibility` / `theory_qa` / `general`)와 검색 전략(`basic` / `multi_query` / `hyde` / `hybrid`) 자동 분기
2. **Multi-Query Expansion** (`multi_query`): 일상 고민을 명리학 전문 검색어 3개로 확장
3. **HyDE** (`hyde`): 명리학 해설 문체의 가상 문서를 생성하여 임베딩 검색 쿼리에 결합
4. **Metadata Filtering & Deduplication** (`post_processing`): `page_content` 중복 제거 + 유사도 임계치(`>= 0.25`) + `category` 메타데이터 필터링 (0건 시 자동 완화)
5. **Cross-Encoder Reranking** (`reranking`): `Dongjin-kr/ko-reranker`(CPU)로 `[질문, 문서]` 쌍 정밀 재채점 후 상위 5개 선별
6. **Context Compression** (`context_compression`): 사주·질문 관련 핵심 문장만 `[출처 파일명]`과 함께 압축 추출

---

## 5. 실행 방법

```bash
# 1. ChromaDB 인덱싱 (20개 데이터 → 107개 청크)
python build_db.py

# 2. 4(State) · 5(Node & Edge 그림) · 6(Tool Calling) · 7(고급 RAG) 통합 검증
python demo_day2_rag_agent.py        # 전체 실행 (개별 실행: python demo_day2_rag_agent.py 4 / 5 / 6 / 7)

# 3. FastAPI 백엔드 & Streamlit 프론트엔드
cd backend && DB_DIR=../chroma_saju_db uvicorn main:api --host 0.0.0.0 --port 8004 --reload
BACKEND_URL=http://127.0.0.1:8004 streamlit run frontend/app.py --server.port 8504
```
