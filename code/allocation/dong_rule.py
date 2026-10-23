"""시 매출을 행정동에 나누는 규칙: 상원 팀원의 방식(allocation_core.py, 원본 그대로)을 업종마다·지역마다 쓰도록 감싼 것.

경기 학습(learn_weights.py)과 강남·춘천 적용(code/analysis.py의 상권 배분)이 이 파일 하나를 쓴다.
- 블록 = 한 시(또는 구) × 한 달. 블록 안의 행정동끼리 몫을 나눈다.
- 블록의 재료: 행정동 × 세세분류 점포 수, 세세분류 무게, 유동인구(월평균, 시각별, 20~39세, 20~59세), 면적, 날마다의 요일 비(R)
- 계산은 allocation_core.shares가 한다: 점포 비중 S와 유동인구 변환 V를 Q = S × (V/S)^β × R^γ로 잇고 날마다 정규화한다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import allocation_core as core

N_HOURS = 24
PROFILE_COUNT = 10            # allocation_core.pack의 유동인구 종류 수 (0 = 월평균 … 8 = 20~39세, 9 = 20~59세)
MIN_SHARE = 1e-10


def normalize(values: np.ndarray) -> np.ndarray:
    """합이 1이 되게 나눈다 (합이 0이면 똑같이). allocation_core.norm과 같다."""
    return core.norm(values)


def profiles(flow_mean: np.ndarray, hourly: np.ndarray, age_20_39: np.ndarray, age_20_59: np.ndarray) -> np.ndarray:
    """[행정동, 유동인구 종류 10]. allocation_core.pack이 만드는 것과 같은 순서와 식이다."""
    return np.column_stack([
        flow_mean,
        hourly.mean(1),
        hourly[:, 9:21].mean(1),
        hourly[:, 11:15].mean(1),
        hourly[:, 17:22].mean(1),
        hourly[:, 8:19].mean(1),
        hourly.max(1),
        np.quantile(hourly, 0.75, axis=1),
        age_20_39,
        age_20_59,
    ])


def weekday_ratio(weekday_flow: np.ndarray, flow_mean: np.ndarray, day_of_week: np.ndarray) -> np.ndarray:
    """[날, 행정동] R = 그 요일의 행정동 유동인구 비중 ÷ 그 달의 행정동 유동인구 비중. weekday_flow는 [요일 7, 행정동]."""
    month_share = normalize(flow_mean)
    by_weekday = np.array([normalize(row) / np.maximum(month_share, MIN_SHARE) for row in weekday_flow])
    return by_weekday[day_of_week]


def block_static(city: str, month: str, store_counts: np.ndarray, coefficients: np.ndarray, flow_mean: np.ndarray, hourly: np.ndarray,
                 area: np.ndarray, age_20_39: np.ndarray, age_20_59: np.ndarray, dongs: list) -> dict:
    """allocation_core.pack이 블록마다 만드는 정보와 같은 사전 (점포 점수 base, 점포 수 count, 면적, 유동인구 종류, 밤 인구)."""
    return {
        "city": city,
        "month": str(month),
        "base": store_counts @ coefficients + 1e-08,
        "count": store_counts.sum(1),
        "area": np.maximum(area, 1),
        "profiles": profiles(flow_mean, hourly, age_20_39, age_20_59),
        "night": hourly[:, :6].mean(1),
        "dongs": list(map(str, dongs)),
    }


def daily_shares(blocks: list[tuple[dict, np.ndarray]], parameters) -> list[np.ndarray]:
    """블록마다 [날, 행정동] 몫 (날마다 합 1). blocks = [(block_static, R[날, 행정동])].
    allocation_core.shares에 넣는 모양(obs, lr, groups)을 만들어 부르고, 결과를 블록마다 다시 나눈다."""
    static_list, observation, log_ratio, groups = [], [], [], []
    offset, group_offset = 0, 0
    shapes = []
    for static, ratio in blocks:
        n_dongs = len(static["base"])
        n_days = ratio.shape[0]
        static_list.append(dict(static, start=offset, end=offset + n_dongs))
        observation.append(np.tile(np.arange(offset, offset + n_dongs), n_days))
        log_ratio.append(np.log(np.maximum(ratio, MIN_SHARE)).ravel())
        groups.append(np.repeat(np.arange(group_offset, group_offset + n_days), n_dongs))
        shapes.append((n_days, n_dongs))
        offset += n_dongs
        group_offset += n_days
    data = {"static": static_list, "obs": np.concatenate(observation), "lr": np.concatenate(log_ratio),
            "groups": np.concatenate(groups), "total": np.ones(group_offset)}
    shares = core.shares(data, np.asarray(parameters, float))
    out, start = [], 0
    for n_days, n_dongs in shapes:
        out.append(shares[start:start + n_days * n_dongs].reshape(n_days, n_dongs))
        start += n_days * n_dongs
    return out


def train_coefficients(blocks: list[dict], last_day: int, n_subtypes: int) -> np.ndarray:
    """세세분류 무게: 블록들(allocation_core.pack 모양)의 1~last_day일 행정동 매출 몫을 점포 점수로 맞춘다 (allocation_core.train 그대로)."""
    core.K = n_subtypes
    return core.train(blocks, last_day)


def parameter_uses_hourly(parameters) -> bool:
    """후보가 시각별 유동인구를 쓰는가 (유동인구 종류 1~7, 또는 종류 0~7에서 밤 인구를 빼는 설정)."""
    profile = int(parameters[0])
    background = float(parameters[1])
    beta = float(parameters[7])
    if beta == 0:
        return False
    return 1 <= profile <= 7 or (profile < 8 and background > 0)


def counterpart_scope(city: str, dong: str, counterparts: dict) -> str | None:
    """행정동이 어느 대응 지역에 드는가 (settings.md allocation.counterpart_regions). 반환: '강남 대응: 수원시 영통구' 같은 이름 또는 None."""
    for target, parts in counterparts.items():
        for part in parts:
            if city == part["city"] and str(dong).startswith(str(part["dong_prefix"])):
                return f"{target} 대응: {part['city']} {part['name']}" if part["name"] != part["city"] else f"{target} 대응: {part['city']}"
    return None


def wape(absolute_error: pd.Series, actual: pd.Series) -> float:
    """WAPE = Σ|나눈 값 − 실제| ÷ Σ실제 (2로 나누지 않는다)."""
    return float(absolute_error.sum() / actual.sum())
