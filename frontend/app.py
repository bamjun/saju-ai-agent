"""사주 분석 AI Agent (Saju-AI) · Streamlit 프론트엔드 (만세력/오행 시각화 + 비동기 SSE 채팅)

실행:
    BACKEND_URL=http://127.0.0.1:8004 streamlit run frontend/app.py --server.port 8504
"""
import asyncio
import json
import os

import httpx
import requests
import streamlit as st

BACKEND_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:8004")

st.set_page_config(page_title="사주 분석 AI Agent (Saju-AI)", page_icon="🔮", layout="wide")
st.title("🔮 사주 분석 AI Agent (Saju-AI)")
st.caption(f"정밀 만세력 Tool + 명리학 Advanced RAG + LangGraph Multi-Agent · 서버 {BACKEND_URL}")


def check_server() -> bool:
    try:
        return requests.get(f"{BACKEND_URL}/health", timeout=3).status_code == 200
    except requests.exceptions.RequestException:
        return False


def read_sse(lines):
    event, data_lines = "message", []
    for line in lines:
        line = line.rstrip("\r")
        if line == "":
            if data_lines:
                yield event, json.loads("\n".join(data_lines))
            event, data_lines = "message", []
        elif line.startswith("event:"):
            event = line[len("event:"):].strip()
        elif line.startswith("data:"):
            data_lines.append(line[len("data:"):].strip())


async def stream_chat(payload: dict, on_event):
    async with httpx.AsyncClient(timeout=600) as client:
        async with client.stream("POST", f"{BACKEND_URL}/chat_stream", json=payload) as resp:
            resp.raise_for_status()
            buf = []
            async for line in resp.aiter_lines():
                buf.append(line)
                if line == "":
                    for ev, data in read_sse(buf):
                        on_event(ev, data)
                    buf = []


def handle_event(event, data, status, result):
    if event == "start":
        status.write("📨 사주 상담 요청을 받았습니다.")
    elif event == "node":
        status.write(f"✅ {data['seconds']}초 · {data['label']} · {data['message']}")
    elif event == "done":
        result.update(data)
        status.update(label=f"분석 완료 · {data['seconds']}초", state="complete", expanded=False)
    elif event == "error":
        result["error"] = data["message"]
        status.update(label="오류가 발생했습니다", state="error")


# --- 사이드바: 생년월일시 입력 + 만세력 즉시 조회 ---
with st.sidebar:
    if check_server():
        st.success(f"서버 연결됨 · {BACKEND_URL}")
    else:
        st.error(f"서버 연결 불가 · {BACKEND_URL}")

    st.subheader("사주 정보 입력 (선택)")
    use_birth = st.checkbox("생년월일시 포함해서 분석하기", value=True)
    birth_date = st.text_input("생년월일 (YYYY-MM-DD)", value="1995-03-15")
    birth_time = st.text_input("태어난 시각 (HH:MM)", value="09:30")
    gender = st.radio("성별", ["남", "여"], horizontal=True)
    partner_date = st.text_input("궁합 상대 생년월일 (선택)", value="")

    if use_birth and st.button("만세력 8글자 미리보기"):
        try:
            r = requests.post(
                f"{BACKEND_URL}/chart",
                json={"birth_date": birth_date, "birth_time": birth_time, "gender": gender},
                timeout=10,
            )
            if r.status_code == 200:
                st.session_state["chart_preview"] = r.json()["saju_chart"]
            else:
                st.warning(r.text)
        except Exception as e:
            st.error(str(e))

    if "chart_preview" in st.session_state:
        c = st.session_state["chart_preview"]
        st.markdown(f"**일주:** `{c['ilju']}` · **일간:** `{c['ilgan']}` · **{c['strength']}**")
        cols = st.columns(4)
        for col, pname in zip(cols, ["시주", "일주", "월주", "년주"]):
            p = c["pillars"][pname]
            col.metric(pname, p["kr"], p["hanja"])
        st.bar_chart(c["ohaeng_counts"])

# --- 메인 채팅 영역 ---
if "history" not in st.session_state:
    st.session_state.history = []

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["text"])

question = st.chat_input("사주·운세·궁합·명리학 질문을 입력하세요")
if question:
    st.session_state.history.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)

    payload = {"question": question}
    if use_birth and birth_date.strip():
        payload.update({"birth_date": birth_date.strip(), "birth_time": birth_time.strip(), "gender": gender})
    if partner_date.strip():
        payload["partner_birth_date"] = partner_date.strip()

    with st.chat_message("assistant"):
        status = st.status("사주 AI 에이전트 분석 중...", expanded=True)
        result = {}
        asyncio.run(stream_chat(payload, lambda ev, dt: handle_event(ev, dt, status, result)))
        if "answer" in result:
            if result.get("saju_chart"):
                st.session_state["chart_preview"] = result["saju_chart"]
            meta = (
                f"`라우트 {result.get('route')} · 전략 {result.get('strategy')} · "
                f"검수 {result.get('review_status') or '-'} · {result.get('seconds')}초`"
            )
            text = result["answer"] + "\n\n" + meta
        else:
            text = "답변을 받지 못했습니다. " + result.get("error", "")
        st.markdown(text)
    st.session_state.history.append({"role": "assistant", "text": text})
