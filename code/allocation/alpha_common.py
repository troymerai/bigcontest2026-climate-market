"""상권 배분 가중치(α) 검증과 적용에서 같이 쓰는 것들.

설정은 모두 settings.md에서 읽는다 (allocation_alpha 절. 2026-10-11 전에는 alpha_settings.md와 experiment_settings.md에 있었다).
결과는 dataset/results/allocation/ 밑에 (git 제외).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import exp_common as model_compare  # noqa: E402
from exp_common import common  # noqa: E402

VALIDATION_DIR = "경기_검증"
ALPHA_TABLE_FILE = "알파_업종별.csv"  # validate가 쓰고 apply가 읽는 파일


def load_settings() -> dict:
    """α 검증과 적용의 규칙 (settings.md allocation_alpha의 alpha, flow_share, gangnam_chuncheon)."""
    rules = common.get(common.load(), "allocation_alpha")
    return {key: rules[key] for key in ("alpha", "flow_share", "gangnam_chuncheon")}


def out_dir(*parts: str) -> Path:
    folder = common.paths()["results_dir"].joinpath("allocation", *parts)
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
    식은 code/analysis.py에 있다. 13·14 노트북의 상권 배분이 같은 함수를 쓰게 하려는 것이다.
    """
    import analysis
    return analysis.store_and_flow_shares(store_count, usual_flow, settings["flow_share"])


def wape(abs_error, actual) -> float:
    # 2로 나누지 않는다 (10/5 검증은 절반 값을 썼음)
    return float(np.sum(abs_error) / np.sum(actual))
