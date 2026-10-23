"""시 매출을 행정동에 나누는 규칙: 팀원이 만든 배분 방식(allocation_core.py, 원본 그대로)을 업종마다·지역마다 쓰도록 감싼 것.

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
    """
    값 배열을 합 1이 되게 나눔 (allocation_core.norm과 같음)
    입력: values 값 배열 (길이 n, 점포 점수·유동인구 등)
    출력: 배열 (길이 n, 합 1)
    알고리즘
    1. allocation_core.norm을 그대로 부름: 음수는 0, 합으로 나눔, 합이 0이면 모두 1/n
    """
    return core.norm(values)


def profiles(flow_mean: np.ndarray, hourly: np.ndarray, age_20_39: np.ndarray, age_20_59: np.ndarray) -> np.ndarray:
    """
    행정동마다 유동인구 종류 10개를 만듦 (allocation_core.pack과 같은 순서와 식)
    입력: flow_mean 월평균 유동인구 (행정동 수,) / hourly 행정동 × 24시각 그 시각 인구 평균 / age_20_39·age_20_59 연령 유동인구 월평균 (행정동 수,)
      (유동인구 값은 시각마다 인구의 평균, 같은 시 안의 비율로만 씀)
    출력: 배열 (행정동 수, 10)
    알고리즘
    1. 0 월평균, 1 24시각 평균, 2 9~20시 평균, 3 11~14시 평균, 4 17~21시 평균, 5 8~18시 평균
    2. 6 시각 최댓값, 7 시각 75% 분위, 8 20~39세, 9 20~59세
    3. 열로 붙임
    """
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
    """
    날 × 행정동 요일 비 R(그 요일의 행정동 유동인구 비중 ÷ 그 달의 행정동 유동인구 비중)을 냄
    입력: weekday_flow 요일 7 × 행정동 유동인구 (0 = 월요일, 그 달 그 요일의 하루 평균) / flow_mean 그 달 월평균 유동인구 (행정동 수,)
      / day_of_week 날마다 요일 번호 (날 수,)
    출력: 배열 (날 × 행정동), 1이면 그 요일 비중이 달 비중과 같음
    알고리즘
    1. 달 비중 = flow_mean의 비중
    2. 요일마다 그 요일 비중 ÷ max(달 비중, 1e-10) → 요일 7 × 행정동
    3. 날마다 그 요일의 줄을 골라 날 × 행정동으로 만듦
    """
    month_share = normalize(flow_mean)
    by_weekday = np.array([normalize(row) / np.maximum(month_share, MIN_SHARE) for row in weekday_flow])
    return by_weekday[day_of_week]


def block_static(city: str, month: str, store_counts: np.ndarray, coefficients: np.ndarray, flow_mean: np.ndarray, hourly: np.ndarray,
                 area: np.ndarray, age_20_39: np.ndarray, age_20_59: np.ndarray, dongs: list) -> dict:
    """
    한 블록(시 × 달)의 고정 정보 dict를 allocation_core.pack과 같은 모양으로 만듦
    입력: city 시(또는 구) 이름 / month 달 ('202507') / store_counts 행정동 × 세세분류 점포 수 / coefficients 세세분류 무게 (세세분류 수,)
      / flow_mean 월평균 유동인구 (행정동 수,) / hourly 행정동 × 24시각 유동인구 / area 행정동 면적 (m², 행정동 수,)
      / age_20_39·age_20_59 연령 유동인구 (행정동 수,) / dongs 행정동 코드 목록
    출력: dict — city, month(문자), base 점포 점수 (행정동 수,), count 점포 수 (행정동 수,), area (m², 1 아래는 1),
      profiles (행정동 수, 10), night 밤 인구 (행정동 수,), dongs 문자 목록
    알고리즘
    1. 점포 점수 base = 점포 수 @ 무게 + 1e-8, 점포 수 count = 행 합
    2. 면적은 1 m² 아래를 1로
    3. 유동인구 종류 10개는 profiles로, 밤 인구는 0~5시 평균
    """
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
    """
    블록마다 날 × 행정동 몫을 냄 (allocation_core.shares를 블록들에 한 번에 부름)
    입력: blocks (block_static dict, R 날 × 행정동 요일 비) 쌍 목록 (블록 = 시 × 달)
      / parameters 설정 11개 (allocation_core.shares, settings.md allocation.candidates)
    출력: 몫 배열 목록 (블록마다 날 × 행정동, 날마다 합 1)
    알고리즘
    1. 블록마다 행정동 위치(start·end)를 붙이고, 날마다 행정동 순서로 obs, log(max(R, 1e-10))를 lr, 블록 × 날 번호를 groups로 쌓음
    2. total은 블록 × 날 수만큼 1로 두고 allocation_core.shares를 부름 (shares는 total의 길이만 씀)
    3. 긴 몫 배열을 블록마다 잘라 날 × 행정동으로 되돌림
    """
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
    """
    세세분류 무게를 배움 (allocation_core.train 그대로)
    입력: blocks 블록 dict 목록 (시 × 달마다 하나: C 행정동 × 세세분류 점포 수, y 날 × 행정동 매출(원), dates)
      / last_day 배우는 마지막 날(일) / n_subtypes 세세분류 수
    출력: 세세분류 무게 배열 (세세분류 수,), 양수
    알고리즘
    1. allocation_core.K에 세세분류 수를 넣음
    2. allocation_core.train으로 1~last_day일의 행정동 매출 몫을 점포 점수 몫으로 맞춤
    """
    core.K = n_subtypes
    return core.train(blocks, last_day)


def parameter_uses_hourly(parameters) -> bool:
    """
    설정이 시각별 유동인구를 쓰는지 냄
    입력: parameters 설정 11개 (allocation_core.shares: 0번 유동인구 종류, 1번 밤 인구 빼기, 7번 beta)
    출력: bool
    알고리즘
    1. beta = 0이면 유동인구를 쓰지 않으므로 False
    2. 유동인구 종류가 1~7(시각별)이거나, 종류 0~7에서 밤 인구 빼기 > 0이면 True
    """
    profile = int(parameters[0])
    background = float(parameters[1])
    beta = float(parameters[7])
    if beta == 0:
        return False
    return 1 <= profile <= 7 or (profile < 8 and background > 0)


def counterpart_scope(city: str, dong: str, counterparts: dict) -> str | None:
    """
    행정동이 드는 대응 지역 이름을 냄 (settings.md allocation.counterpart_regions)
    입력: city 시 이름 / dong 행정동 코드(8자리) / counterparts 대응 지역 dict (강남·춘천 → {city, name, dong_prefix} 목록)
    출력: '강남 대응: 수원시 영통구' 같은 문자, 어디에도 들지 않으면 None
    알고리즘
    1. 대응 지역의 조각마다 시가 같고 행정동 코드가 dong_prefix로 시작하는지 봄
    2. 처음 맞는 조각의 '대상 대응: 시 조각 이름'을 냄 (조각 이름이 시 이름과 같으면 시만)
    """
    for target, parts in counterparts.items():
        for part in parts:
            if city == part["city"] and str(dong).startswith(str(part["dong_prefix"])):
                return f"{target} 대응: {part['city']} {part['name']}" if part["name"] != part["city"] else f"{target} 대응: {part['city']}"
    return None


def wape(absolute_error: pd.Series, actual: pd.Series) -> float:
    """
    WAPE를 냄 (2로 나누지 않음)
    입력: absolute_error 행마다 |나눈 값 − 실제| (원) / actual 행마다 실제 매출 (원)
    출력: float, WAPE = Σ|나눈 값 − 실제| ÷ Σ실제 (비율, 0 이상)
    알고리즘
    1. 오차 합을 실제 합으로 나눔
    """
    return float(absolute_error.sum() / actual.sum())
