"""allocation_alpha 실험에서 같이 쓰는 것들.

설정은 세 군데서 읽는다: settings.md, model_compare/experiment_settings.md, 이 폴더의 alpha_settings.md.
결과는 dataset/results/experiments/allocation_alpha/ 밑에 (git 제외).
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "model_compare"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import exp_common as model_compare  # noqa: E402
from exp_common import common  # noqa: E402

SETTINGS_FILE = HERE / "alpha_settings.md"
VALIDATION_DIR = "경기_검증"
ALPHA_TABLE_FILE = "알파_업종별.csv"  # validate가 쓰고 apply가 읽는 파일


def load_settings() -> dict:
    text = SETTINGS_FILE.read_text(encoding="utf-8")
    blocks = re.findall(r"^```yaml[ \t]*\n(.*?)^```", text, flags=re.S | re.M)
    assert len(blocks) == 1, "alpha_settings.md에는 yaml 블록이 하나 있어야 한다"
    return yaml.safe_load(blocks[0])


def out_dir(*parts: str) -> Path:
    folder = common.paths()["results_dir"].joinpath("experiments", "allocation_alpha", *parts)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def common_industries() -> tuple[list, pd.Series]:
    """공통 업종 코드 목록(팀이 정한 순서)이랑 코드 -> 이름."""
    table = pd.read_csv(HERE.parent / "team_tables" / "common_industries.csv", dtype=str)
    # order 열이 글자로 읽혀서 숫자로 바꿔 정렬 (안 그러면 1, 10, 11, 2 순서가 됨)
    table = table.sort_values("order", key=lambda order: order.astype(int))
    codes = list(table["ksic_group"])
    code_to_name = table.set_index("ksic_group")["common_name"]
    return codes, code_to_name


def alpha_candidates(settings: dict) -> np.ndarray:
    # 일부러 1 -> 0 순서. argmin이 동률이면 앞의 것을 고르니까 1(점포만) 쪽이 뽑힘
    assert settings["alpha"]["tie"] == "closest_to_1"
    step = settings["alpha"]["grid_step"]
    n_steps = round(1 / step)
    assert abs(n_steps * step - 1) < 1e-9, "alpha.grid_step은 1을 나누어떨어지게 해야 한다"
    counts_down = np.arange(n_steps, -1, -1)  # 20, 19, ..., 0
    alphas = counts_down / n_steps  # 1.0, 0.95, ..., 0.0
    return np.round(alphas, 10)  # 0.15000000000000002 같은 꼬리 정리


def store_and_flow_shares(store_count: np.ndarray, usual_flow: np.ndarray,
                          settings: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """점포 비중 p, 유동인구 비중 q 만들기. 경기는 행정동, 강남·춘천은 상권을 넣는다.

    store_count: (단위, 업종), usual_flow: (단위, 날)
    반환: p (단위, 업종), q (단위, 업종, 날), q를 만들 수 있었는지 (업종, 날)
    """
    rules = settings["flow_share"]
    assert rules["only_units_with_stores"] is True
    assert rules["no_store_in_region"] == {"p": "equal", "q": "all_units"}
    n_units = len(store_count)

    # 그 업종 점포가 지역에 하나도 없으면 p는 그냥 똑같이 나눔
    stores_total = store_count.sum(axis=0)
    industry_has_store = stores_total > 0
    safe_stores_total = np.where(industry_has_store, stores_total, 1)  # 0으로 나누기 방지
    store_share = np.where(industry_has_store, store_count / safe_stores_total, 1.0 / n_units)

    # q는 그 업종 점포가 있는 단위끼리만. 점포 없는 곳은 사람이 많아도 0
    unit_is_counted = np.where(industry_has_store, store_count > 0, True)
    flow_counted = usual_flow[:, None, :] * unit_is_counted[:, :, None]
    flow_total = flow_counted.sum(axis=0, keepdims=True)
    safe_flow_total = np.where(flow_total > 0, flow_total, 1)
    flow_share = np.where(flow_total > 0, flow_counted / safe_flow_total, 0.0)
    flow_ok = flow_total[0] > 0
    return store_share, flow_share, flow_ok


def wape(abs_error, actual) -> float:
    # 2로 나누지 않는다 (10/5 검증은 절반 값을 썼음)
    return float(np.sum(abs_error) / np.sum(actual))
