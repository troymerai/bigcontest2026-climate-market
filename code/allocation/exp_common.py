"""경기 배분 자료를 만드는 스크립트들(flow16·card_dong·stage2_build·build_inputs)의 공통 도구: 경기 검증 자료를 만드는 규칙과 결과 폴더.

- 정의값은 모두 settings.md에서 읽는다(code/common.py). 경기 검증 자료의 규칙은 allocation.gyeonggi_validation 절이다.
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
    """
    경기 검증 자료를 만드는 규칙을 읽어 스크립트들이 쓰는 모양으로 냄
    입력: 없음 (settings.md allocation.gyeonggi_validation을 읽음)
    출력: dict — allocation{cities, dong_crosswalk, city_start_month}, flow, store_ksic11, store_snapshot
    알고리즘
    1. settings.md를 읽어 allocation.gyeonggi_validation 절을 꺼냄
    2. 시 목록·행정동 코드 대응·시 시작 달은 allocation 아래로, 나머지 셋은 그대로 옮김
    """
    rules = common.get(common.load(), "allocation.gyeonggi_validation")
    return {"allocation": {key: rules[key] for key in ("cities", "dong_crosswalk", "city_start_month")},
            "flow": rules["flow"], "store_ksic11": rules["store_ksic11"], "store_snapshot": rules["store_snapshot"]}


def out_dir(*parts: str) -> Path:
    """
    결과 폴더 경로를 냄 (없으면 만듦)
    입력: parts 하위 폴더 이름들 (예: '경기_학습')
    출력: Path (dataset/results/allocation/…)
    알고리즘
    1. settings.md 경로의 results_dir 아래 allocation과 parts를 이음
    2. 폴더를 만듦 (이미 있으면 그대로)
    """
    p = common.paths()["results_dir"].joinpath("allocation", *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def raw16() -> Path:
    """
    공식 데이터셋 16번(경기 유동인구) 원자료 파일 경로를 냄
    입력: 없음
    출력: Path (settings.md paths.raw.gg_flow, 월별 zip이 든 zip 파일)
    알고리즘
    1. common.paths()의 raw.gg_flow를 돌려줌
    """
    return common.paths()["raw"]["gg_flow"]


def sgg_to_city(cfg: dict) -> dict:
    """
    시군구 코드 5자리 → 시 이름 대응표를 만듦
    입력: cfg 설정(settings.md)
    출력: dict (시군구 코드 5자리 문자 → 시 이름)
    알고리즘
    1. gyeonggi.cities.sgg_codes(시 → 코드 목록)를 뒤집음
    """
    return {code: city for city, codes in common.get(cfg, "gyeonggi.cities.sgg_codes").items() for code in codes}


def main_months(cfg: dict) -> set:
    """
    주 분석 기간의 달 집합을 냄
    입력: cfg 설정(settings.md)
    출력: set (달 문자 'YYYYMM', 예: '202207')
    알고리즘
    1. gyeonggi.period의 main_years × main_months를 모두 짝지어 'YYYYMM'으로 만듦
    """
    p = common.get(cfg, "gyeonggi.period")
    return {f"{y}{m:02d}" for y in p["main_years"] for m in p["main_months"]}
