"""Saju-AI 단위 테스트 (GitHub Actions ubuntu-latest에서 Ollama 없이 실행 가능)"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))

from manse_tools import (  # noqa: E402
    SAJU_TOOLS,
    TOOL_MAP,
    check_saju_consistency,
    compute_compatibility,
    compute_daeun_seun,
    compute_saju_chart,
    verify_saju_consistency,
)


def test_five_tools_registered():
    expected = {
        "calc_saju_chart",
        "calc_daeun_seun",
        "calc_compatibility",
        "check_saju_consistency",
        "save_saju_report",
    }
    assert len(SAJU_TOOLS) == 5
    assert set(TOOL_MAP.keys()) == expected


def test_compute_saju_chart_basic():
    chart = compute_saju_chart("1995-03-15", "09:30", "남")
    assert len(chart["pillars"]) == 4
    assert sum(chart["ohaeng_counts"].values()) == 8
    assert chart["strength"] in ("신강", "신약")
    assert chart["pillars"]["년주"]["kr"] == "을해"


def test_compute_daeun_seun_2026():
    luck = compute_daeun_seun("1995-03-15", "남", 2026)
    assert luck["target_year"] == 2026
    assert luck["seun_kr"] == "병오"
    assert luck["seun_hanja"] == "丙午"


def test_compute_compatibility_score_range():
    comp = compute_compatibility("1995-03-15", "1996-08-20")
    assert 0 <= comp["compatibility_score"] <= 100
    assert len(comp["relations"]) >= 1


def test_verify_and_tool_consistency():
    chart = compute_saju_chart("1995-03-15", "09:30", "남")
    ok = verify_saju_consistency(chart, f"{chart['ilgan']} 일간 기준 풀이입니다.", ["01_천간_목화_갑을병정.txt"])
    assert ok["passed"] is True

    res = check_saju_consistency.invoke({
        "ilgan_kr": chart["ilgan_kr"],
        "ilgan_ohaeng": chart["ilgan_ohaeng"],
        "draft_answer": "반드시 실패합니다.",
        "sources": [],
    })
    assert res["passed"] is False
