"""실험(경기 자료로 배분 규칙 검증 + 모형 비교)의 공통 도구.

- 기존 정의값은 settings.md에서 읽는다(code/common.py). 이 실험에서 새로 필요한 값만 experiment_settings.md의 yaml 블록에 둔다.
- 결과는 dataset/results/experiments/model_compare/ 아래에 쓴다(git에 올리지 않음).
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.stdout.reconfigure(encoding="utf-8")

import yaml  # noqa: E402

import common  # noqa: E402

EXP_SETTINGS = HERE / "experiment_settings.md"


def load_exp() -> dict:
    """experiment_settings.md의 yaml 블록(하나)을 읽는다."""
    blocks = re.findall(r"^```yaml[ \t]*\n(.*?)^```", EXP_SETTINGS.read_text(encoding="utf-8"), flags=re.S | re.M)
    assert len(blocks) == 1, "experiment_settings.md에는 yaml 블록이 하나 있어야 한다"
    return yaml.safe_load(blocks[0])


def out_dir(*parts: str) -> Path:
    """결과 폴더 (dataset/results/experiments/model_compare/…). 없으면 만든다."""
    p = common.paths()["results_dir"].joinpath("experiments", "model_compare", *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def raw16() -> Path:
    """공식 데이터셋 16번(경기 유동인구) 파일. settings.md paths.raw에 16번이 없어 실험 설정의 이름으로 찾는다."""
    return common.paths()["dataset_dir"] / load_exp()["raw"]["flow16"]


def sgg_to_city(cfg: dict) -> dict:
    """시군구 코드 5자리 → 시 이름 (settings.md gyeonggi.cities.sgg_codes)."""
    return {code: city for city, codes in common.get(cfg, "gyeonggi.cities.sgg_codes").items() for code in codes}


def main_months(cfg: dict) -> set:
    """주 분석 기간의 달 (예: '202207'). settings.md gyeonggi.period."""
    p = common.get(cfg, "gyeonggi.period")
    return {f"{y}{m:02d}" for y in p["main_years"] for m in p["main_months"]}
