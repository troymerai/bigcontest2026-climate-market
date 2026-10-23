"""경기 배분 자료를 만드는 스크립트들(flow16·card_dong·stage2_build·build_inputs)의 공통 도구: 경기 검증 자료를 만드는 규칙과 결과 폴더.

- 정의값은 모두 settings.md에서 읽는다(code/common.py). 경기 검증 자료의 규칙은 allocation.gyeonggi_validation 절이다
  (2026-10-11 전에는 experiments/model_compare/experiment_settings.md에 있었다).
- 결과는 dataset/results/allocation/ 아래에 쓴다(git에 올리지 않음).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.stdout.reconfigure(encoding="utf-8")

import common  # noqa: E402


def load_exp() -> dict:
    """경기 검증 자료를 만드는 규칙 (settings.md allocation.gyeonggi_validation).
    스크립트들이 쓰던 모양(allocation, flow, store_ksic11, store_snapshot)으로 돌려준다."""
    rules = common.get(common.load(), "allocation.gyeonggi_validation")
    return {"allocation": {key: rules[key] for key in ("cities", "dong_crosswalk", "city_start_month")},
            "flow": rules["flow"], "store_ksic11": rules["store_ksic11"], "store_snapshot": rules["store_snapshot"]}


def out_dir(*parts: str) -> Path:
    """결과 폴더 (dataset/results/allocation/…). 없으면 만든다."""
    p = common.paths()["results_dir"].joinpath("allocation", *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def raw16() -> Path:
    """공식 데이터셋 16번(경기 유동인구) 파일 (settings.md paths.raw.gg_flow)."""
    return common.paths()["raw"]["gg_flow"]


def sgg_to_city(cfg: dict) -> dict:
    """시군구 코드 5자리 → 시 이름 (settings.md gyeonggi.cities.sgg_codes)."""
    return {code: city for city, codes in common.get(cfg, "gyeonggi.cities.sgg_codes").items() for code in codes}


def main_months(cfg: dict) -> set:
    """주 분석 기간의 달 (예: '202207'). settings.md gyeonggi.period."""
    p = common.get(cfg, "gyeonggi.period")
    return {f"{y}{m:02d}" for y in p["main_years"] for m in p["main_months"]}
