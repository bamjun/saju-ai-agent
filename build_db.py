"""사주 분석 AI Agent (Saju-AI) · ChromaDB 벡터 인덱스 빌드 스크립트

실행:
    python build_db.py
    OLLAMA_URL=http://127.0.0.1:11434 python build_db.py

기능:
  1. data/ 폴더의 명리학 TXT · MD · CSV (eval_set.csv 제외) 문서를 읽어 메타데이터(category, source)를 부착
  2. RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)으로 청킹
  3. Ollama bge-m3 임베딩으로 chroma_saju_db (컬렉션: saju_knowledge) 생성 및 영구 저장
  4. 저장 벡터 수 확인 및 샘플 검색 2건 테스트 출력
"""
from __future__ import annotations

import csv
import os
import shutil
import time
from collections import Counter

from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma

DATA_DIR = os.environ.get("DATA_DIR", "data")
DB_DIR = os.environ.get("DB_DIR", "chroma_saju_db")
COLLECTION_NAME = os.environ.get("COLLECTION_NAME", "saju_knowledge")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "bge-m3")
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def infer_category(filename: str) -> str:
    rules = [
        ("천간", "cheongan"),
        ("지지", "jiji"),
        ("십신", "sipsin"),
        ("오행", "ohaeng"),
        ("ohaeng", "ohaeng"),
        ("격국", "yongsin"),
        ("합충", "relation"),
        ("신살", "shinsal"),
        ("대운", "daeun_seun"),
        ("직업", "career"),
        ("career", "career"),
        ("궁합", "compatibility"),
        ("compatibility", "compatibility"),
        ("ilju", "ilju"),
        ("glossary", "glossary"),
        ("guideline", "guideline"),
        ("faq", "faq"),
    ]
    lower = filename.lower()
    for key, cat in rules:
        if key in lower or key in filename:
            return cat
    return "general"


def load_saju_documents(data_dir: str) -> list[Document]:
    docs: list[Document] = []
    for fname in sorted(os.listdir(data_dir)):
        if fname == "eval_set.csv" or fname.startswith("."):
            continue
        path = os.path.join(data_dir, fname)
        if not os.path.isfile(path):
            continue
        category = infer_category(fname)

        if fname.endswith((".txt", ".md")):
            with open(path, encoding="utf-8") as f:
                text = f.read().strip()
            if text:
                docs.append(Document(page_content=text, metadata={"source": fname, "category": category}))
        elif fname.endswith(".csv"):
            with open(path, encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            # CSV는 5행씩 묶어 의미 단위로 문서를 구성해 검색 효율을 높인다
            step = 5
            for i in range(0, len(rows), step):
                batch = rows[i:i + step]
                lines = [f"[{fname} 행 {i + 1}~{i + len(batch)}]"]
                for r in batch:
                    lines.append(" | ".join(f"{k}: {v}" for k, v in r.items()))
                docs.append(
                    Document(
                        page_content="\n".join(lines),
                        metadata={"source": fname, "category": category},
                    )
                )
    return docs


def main() -> None:
    total_start = time.time()
    print("=" * 72)
    print("[Saju-AI DB Build] 명리학 RAG 데이터 → ChromaDB 인덱싱")
    print(f"  DATA_DIR={DATA_DIR} | DB_DIR={DB_DIR} | COLLECTION={COLLECTION_NAME}")
    print(f"  EMBEDDING={EMBEDDING_MODEL} | OLLAMA_URL={OLLAMA_URL}")
    print("=" * 72)

    # 1. 문서 로드
    t0 = time.time()
    raw_docs = load_saju_documents(DATA_DIR)
    unique_files = sorted({d.metadata["source"] for d in raw_docs})
    print(f"\n[1/4] 문서 로드 완료 ({time.time() - t0:.2f}초)")
    print(f"  - 원본 파일 수: {len(unique_files)}개 (eval_set.csv 제외)")
    print(f"  - 로드된 Document 객체: {len(raw_docs)}개")

    # 2. 청킹
    t0 = time.time()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)
    cat_counts = Counter(c.metadata["category"] for c in chunks)
    print(f"\n[2/4] 청킹 완료 ({time.time() - t0:.2f}초)")
    print(f"  - 설정: chunk_size={CHUNK_SIZE}, chunk_overlap={CHUNK_OVERLAP}")
    print(f"  - 생성된 청크 수: {len(chunks)}개")
    print("  - 카테고리 분포: " + ", ".join(f"{k}({v})" for k, v in sorted(cat_counts.items())))

    # 3. 기존 DB 정리 후 임베딩 & 저장
    if os.path.exists(DB_DIR):
        shutil.rmtree(DB_DIR)
        print(f"\n[3/4] 기존 {DB_DIR} 삭제 후 새로 생성합니다.")
    else:
        print(f"\n[3/4] {DB_DIR} 새로 생성합니다.")

    t0 = time.time()
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_URL)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=DB_DIR,
    )
    stored_count = vectorstore._collection.count()
    print(f"  - 임베딩 및 Chroma 저장 완료 ({time.time() - t0:.2f}초)")
    print(f"  - 저장된 벡터 수: {stored_count}개 (청크 수와 일치: {stored_count == len(chunks)})")

    # 4. 샘플 검색 검증
    print("\n[4/4] 샘플 검색 검증")
    sample_queries = [
        "2026년 병오년에 금 일간은 어떤 운세인가요?",
        "사주에 화 오행이 부족할 때 개운법과 행운 색상은?",
    ]
    for q in sample_queries:
        t0 = time.time()
        hits = vectorstore.similarity_search_with_relevance_scores(q, k=3)
        print(f"\n  Q: {q} ({time.time() - t0:.2f}초)")
        for rank, (doc, score) in enumerate(hits, 1):
            preview = doc.page_content.replace("\n", " ")[:55]
            print(f"    {rank}. [{doc.metadata['source']}] ({doc.metadata['category']}) score={score:.3f} | {preview}...")

    print("\n" + "=" * 72)
    print(f"DB 빌드 완료! 총 소요 시간: {time.time() - total_start:.2f}초")
    print("=" * 72)


if __name__ == "__main__":
    main()
