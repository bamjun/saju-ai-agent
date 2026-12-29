"""사주 분석 AI Agent · 결정론적 만세력 계산 · 궁합 · 정합성 검수 도구 (Custom Tools 5종)

LLM이 생년월일시로부터 60갑자·오행·십신을 추측해 틀리는 환각을 막기 위해
모든 만세력 계산과 정합성 검증을 순수 Python 결정론적 함수 및 @tool 5종으로 분리했습니다.
"""
from __future__ import annotations

import datetime
import os
import re
from langchain_core.tools import tool

STEMS = [
    ("갑", "甲", "목", "양"), ("을", "乙", "목", "음"),
    ("병", "丙", "화", "양"), ("정", "丁", "화", "음"),
    ("무", "戊", "토", "양"), ("기", "己", "토", "음"),
    ("경", "庚", "금", "양"), ("신", "辛", "금", "음"),
    ("임", "壬", "수", "양"), ("계", "癸", "수", "음"),
]

BRANCHES = [
    ("자", "子", "수", "양"), ("축", "丑", "토", "음"),
    ("인", "寅", "목", "양"), ("묘", "卯", "목", "음"),
    ("진", "辰", "토", "양"), ("사", "巳", "화", "음"),
    ("오", "午", "화", "양"), ("미", "未", "토", "음"),
    ("신", "申", "금", "양"), ("유", "酉", "금", "음"),
    ("술", "戌", "토", "양"), ("해", "亥", "수", "음"),
]

OHAENG_ORDER = ["목", "화", "토", "금", "수"]

SOLAR_MONTH_STARTS = [
    (2, 4, 2),   # 인월(2)
    (3, 6, 3),   # 묘월(3)
    (4, 5, 4),   # 진월(4)
    (5, 6, 5),   # 사월(5)
    (6, 6, 6),   # 오월(6)
    (7, 7, 7),   # 미월(7)
    (8, 8, 8),   # 신월(8)
    (9, 8, 9),   # 유월(9)
    (10, 8, 10),  # 술월(10)
    (11, 7, 11),  # 해월(11)
    (12, 7, 0),  # 자월(0)
    (1, 6, 1),   # 축월(1)
]

STEM_HARMONIES = {
    frozenset(["갑", "기"]): ("갑기합토", 20),
    frozenset(["을", "경"]): ("을경합금", 20),
    frozenset(["병", "신"]): ("병신합수", 18),
    frozenset(["정", "임"]): ("정임합목", 18),
    frozenset(["무", "계"]): ("무계합화", 18),
}

BRANCH_SIX_HARMONIES = {
    frozenset(["자", "축"]): ("자축육합", 15),
    frozenset(["인", "해"]): ("인해육합", 15),
    frozenset(["묘", "술"]): ("묘술육합", 15),
    frozenset(["진", "유"]): ("진유육합", 15),
    frozenset(["사", "신"]): ("사신육합", 14),
    frozenset(["오", "미"]): ("오미육합", 15),
}

BRANCH_CLASHES = {
    frozenset(["자", "오"]): ("자오충", -10),
    frozenset(["축", "미"]): ("축미충", -8),
    frozenset(["인", "신"]): ("인신충", -10),
    frozenset(["묘", "유"]): ("묘유충", -10),
    frozenset(["진", "술"]): ("진술충", -8),
    frozenset(["사", "해"]): ("사해충", -10),
}


def _sipsin(day_stem_idx: int, target_oh: str, target_pol: str) -> str:
    day_oh = STEMS[day_stem_idx][2]
    day_pol = STEMS[day_stem_idx][3]
    diff = (OHAENG_ORDER.index(target_oh) - OHAENG_ORDER.index(day_oh)) % 5
    table = {
        0: ("비견", "겁재"),
        1: ("식신", "상관"),
        2: ("편재", "정재"),
        3: ("편관", "정관"),
        4: ("편인", "정인"),
    }
    return table[diff][0] if day_pol == target_pol else table[diff][1]


def compute_saju_chart(birth_date: str, birth_time: str = "12:00", gender: str = "남", is_lunar: bool = False) -> dict:
    """순수 파이썬 만세력 계산 함수 (단위 테스트 및 Tool 공용)."""
    dt = datetime.datetime.strptime(birth_date.strip(), "%Y-%m-%d").date()
    hm = birth_time.strip() if birth_time else "12:00"
    m = re.match(r"^(\d{1,2}):(\d{2})$", hm)
    hour, minute = (int(m.group(1)), int(m.group(2))) if m else (12, 0)

    saju_year = dt.year - 1 if (dt.month, dt.day) < (2, 4) else dt.year
    year_stem_idx = (saju_year - 4) % 10
    year_branch_idx = (saju_year - 4) % 12

    month_branch_idx = 1
    md = (dt.month, dt.day)
    if md >= (2, 4):
        for sm, sd, b_idx in SOLAR_MONTH_STARTS[:-1]:
            if md >= (sm, sd):
                month_branch_idx = b_idx
    else:
        month_branch_idx = 1 if md >= (1, 6) else 0

    in_month_stem = ((year_stem_idx % 5) * 2 + 2) % 10
    month_offset = (month_branch_idx - 2) % 12
    month_stem_idx = (in_month_stem + month_offset) % 10

    base_date = datetime.date(1900, 1, 1)
    days_diff = (dt - base_date).days
    day_ganji_idx = (10 + days_diff) % 60
    day_stem_idx = day_ganji_idx % 10
    day_branch_idx = day_ganji_idx % 12

    total_min = hour * 60 + minute
    hour_branch_idx = ((total_min + 30) // 120) % 12
    ja_hour_stem = (day_stem_idx % 5) * 2
    hour_stem_idx = (ja_hour_stem + hour_branch_idx) % 10

    pillars = [
        ("년주", year_stem_idx, year_branch_idx),
        ("월주", month_stem_idx, month_branch_idx),
        ("일주", day_stem_idx, day_branch_idx),
        ("시주", hour_stem_idx, hour_branch_idx),
    ]

    ohaeng_counts = {oh: 0 for oh in OHAENG_ORDER}
    pillar_map = {}
    sipsin_summary = {}

    for pname, s_idx, b_idx in pillars:
        s = STEMS[s_idx]
        b = BRANCHES[b_idx]
        ohaeng_counts[s[2]] += 1
        ohaeng_counts[b[2]] += 1
        s_sipsin = "일간(나)" if pname == "일주" else _sipsin(day_stem_idx, s[2], s[3])
        b_sipsin = _sipsin(day_stem_idx, b[2], b[3])
        pillar_map[pname] = {
            "kr": s[0] + b[0],
            "hanja": s[1] + b[1],
            "stem_ohaeng": s[2],
            "branch_ohaeng": b[2],
            "stem_sipsin": s_sipsin,
            "branch_sipsin": b_sipsin,
        }
        sipsin_summary[pname] = f"{s_sipsin}/{b_sipsin}"

    day_stem = STEMS[day_stem_idx]
    missing_ohaeng = [oh for oh, cnt in ohaeng_counts.items() if cnt == 0]
    strong_ohaeng = [oh for oh, cnt in ohaeng_counts.items() if cnt >= 3]

    day_oh_idx = OHAENG_ORDER.index(day_stem[2])
    support_oh = {OHAENG_ORDER[day_oh_idx], OHAENG_ORDER[(day_oh_idx - 1) % 5]}
    support_cnt = sum(ohaeng_counts[oh] for oh in support_oh)
    strength = "신강" if support_cnt >= 4 else "신약"

    return {
        "birth_date": birth_date,
        "birth_time": hm,
        "gender": gender,
        "is_lunar": is_lunar,
        "pillars": pillar_map,
        "ilgan": f"{day_stem[0]}({day_stem[1]}·{day_stem[2]})",
        "ilgan_kr": day_stem[0],
        "ilgan_ohaeng": day_stem[2],
        "ilju": pillar_map["일주"]["kr"],
        "ohaeng_counts": ohaeng_counts,
        "missing_ohaeng": missing_ohaeng,
        "strong_ohaeng": strong_ohaeng,
        "strength": strength,
        "sipsin": sipsin_summary,
    }


def compute_daeun_seun(birth_date: str, gender: str = "남", target_year: int = 2026) -> dict:
    chart = compute_saju_chart(birth_date, "12:00", gender)
    day_stem_idx = [s[0] for s in STEMS].index(chart["ilgan_kr"])
    seun_s_idx = (target_year - 4) % 10
    seun_b_idx = (target_year - 4) % 12
    s = STEMS[seun_s_idx]
    b = BRANCHES[seun_b_idx]
    return {
        "target_year": target_year,
        "seun_kr": s[0] + b[0],
        "seun_hanja": s[1] + b[1],
        "seun_ohaeng": f"{s[2]}/{b[2]}",
        "seun_sipsin": f"{_sipsin(day_stem_idx, s[2], s[3])}/{_sipsin(day_stem_idx, b[2], b[3])}",
        "ilgan": chart["ilgan"],
    }


def compute_compatibility(date_a: str, date_b: str) -> dict:
    a = compute_saju_chart(date_a)
    b = compute_saju_chart(date_b)
    score = 65
    notes = []

    stem_pair = frozenset([a["ilgan_kr"], b["ilgan_kr"]])
    if stem_pair in STEM_HARMONIES:
        label, delta = STEM_HARMONIES[stem_pair]
        score += delta
        notes.append(f"일간합({label}, +{delta}점)")

    b_a = a["pillars"]["일주"]["kr"][1]
    b_b = b["pillars"]["일주"]["kr"][1]
    br_pair = frozenset([b_a, b_b])
    if br_pair in BRANCH_SIX_HARMONIES:
        label, delta = BRANCH_SIX_HARMONIES[br_pair]
        score += delta
        notes.append(f"일지육합({label}, +{delta}점)")
    elif br_pair in BRANCH_CLASHES:
        label, delta = BRANCH_CLASHES[br_pair]
        score += delta
        notes.append(f"일지충({label}, {delta}점)")

    complements = [oh for oh in a["missing_ohaeng"] if b["ohaeng_counts"].get(oh, 0) >= 2]
    if complements:
        score += 10
        notes.append(f"오행 보완({', '.join(complements)}, +10점)")

    score = max(0, min(100, score))
    return {
        "person_a_ilju": a["ilju"],
        "person_b_ilju": b["ilju"],
        "compatibility_score": score,
        "relations": notes or ["무난한 중립 조화"],
    }


def verify_saju_consistency(chart: dict, draft_answer: str, sources: list[str]) -> dict:
    """풀이가 실제 만세력(일간/일주) 및 근거 출처와 일치하는지 규칙 검증."""
    issues = []
    if not draft_answer or "확인할 수 없습니다" in draft_answer:
        issues.append("답변 내용이 비어 있거나 근거를 찾지 못했습니다.")
    if chart:
        ilgan_kr = chart.get("ilgan_kr", "")
        ilgan_oh = chart.get("ilgan_ohaeng", "")
        if ilgan_kr and (ilgan_kr not in draft_answer and ilgan_oh not in draft_answer):
            issues.append(f"풀이에 실제 일간({chart.get('ilgan')})이 언급되지 않았습니다.")
    for forbidden in ["반드시 실패", "사고가 난다", "무조건 이혼"]:
        if forbidden in draft_answer:
            issues.append(f"상담 윤리 위반 표현('{forbidden}')이 포함되어 있습니다.")
    if not sources:
        issues.append("근거 출처 문서가 비어 있습니다.")
    return {"passed": len(issues) == 0, "feedback": " ".join(issues)}


@tool
def calc_saju_chart(birth_date: str, birth_time: str = "12:00", gender: str = "남", is_lunar: bool = False) -> dict:
    """생년월일(YYYY-MM-DD), 출생시각(HH:MM), 성별('남'/'여')로 정확한 사주팔자 8글자·오행 분포·일간·신강약·십신을 계산할 때 호출합니다."""
    return compute_saju_chart(birth_date, birth_time, gender, is_lunar)


@tool
def calc_daeun_seun(birth_date: str, gender: str = "남", target_year: int = 2026) -> dict:
    """생년월일(YYYY-MM-DD)과 대상 연도(예: 2026)로 해당 연도의 세운 간지(예: 병오)와 일간 기준 십신 관계를 계산할 때 호출합니다."""
    return compute_daeun_seun(birth_date, gender, target_year)


@tool
def calc_compatibility(person_a_date: str, person_b_date: str) -> dict:
    """두 사람의 생년월일(YYYY-MM-DD, YYYY-MM-DD)로 일간합·일지합충·오행 보완도를 분석해 궁합 점수를 계산할 때 호출합니다."""
    return compute_compatibility(person_a_date, person_b_date)


@tool
def check_saju_consistency(ilgan_kr: str, ilgan_ohaeng: str, draft_answer: str, sources: list[str]) -> dict:
    """작성된 사주 풀이 초안이 계산된 일간(예: '경', '금'), 근거 출처, 상담 윤리 규칙과 일치하는지 검수할 때 호출합니다."""
    chart = {"ilgan_kr": ilgan_kr, "ilgan_ohaeng": ilgan_ohaeng, "ilgan": f"{ilgan_kr}({ilgan_ohaeng})"} if ilgan_kr else {}
    return verify_saju_consistency(chart, draft_answer, sources)


@tool
def save_saju_report(user_name: str, ilju: str, answer: str, sources: list[str]) -> str:
    """완료된 사주 상담 결과를 Markdown 리포트 파일로 저장하고 저장된 파일 경로를 반환할 때 호출합니다."""
    os.makedirs("reports", exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"reports/saju_report_{ts}.md"
    with open(fname, "w", encoding="utf-8") as f:
        f.write(f"# 사주 상담 리포트 ({user_name} · {ilju} 일주)\n\n")
        f.write(answer + "\n\n")
        f.write("## 참고 출처\n- " + "\n- ".join(sources) + "\n")
    return fname


SAJU_TOOLS = [
    calc_saju_chart,
    calc_daeun_seun,
    calc_compatibility,
    check_saju_consistency,
    save_saju_report,
]
TOOL_MAP = {t.name: t for t in SAJU_TOOLS}
