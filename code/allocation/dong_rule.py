"""시 매출을 행정동에 나누는 규칙: 팀원이 만든 배분 방식(allocation_core.py, 원본 그대로)을 업종마다·지역마다 쓰도록 감싼 것.

경기 학습(learn_weights.py)과 강남·춘천 적용(code/analysis.py의 상권 배분)이 이 파일 하나를 쓴다.
- 블록 = 한 시(또는 구) × 한 달. 블록 안의 행정동끼리 몫을 나눈다.
- 블록의 재료: 행정동 × 세세분류 점포 수, 세세분류 무게, 유동인구(월평균, 시각별, 20~39세, 20~59세, 성·연령 8칸), 면적, 날마다의 요일 비(R)
- 몫을 내는 식은 후보의 계열(settings.md allocation.candidates의 family)에 따라 다르다.
  share_transform·hour_shape는 allocation_core.shares·shape_prediction(원본 그대로), sex_age·weekday_strength는 팀원 원본 코드의 식을 이 파일에 옮긴 것이다.
  기본 꼴은 점포 비중 S와 유동인구 활동 비중 V를 Q = S × (V/S)^β × R^γ로 잇고 날마다 정규화하는 것이다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import allocation_core as core

N_HOURS = 24
PROFILE_COUNT = 10            # allocation_core.pack의 유동인구 종류 수 (0 = 월평균 … 8 = 20~39세, 9 = 20~59세)
SHAPE_COUNT = 6               # hourly_shapes의 시간대 모양 수 (allocation_core.shape_prediction의 모양 종류 0~5)
SEX_AGE_COUNT = 8             # sex_age_shares의 성·연령 칸 수 (settings.md allocation.sex_age_groups)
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


def hourly_shapes(hourly: np.ndarray) -> np.ndarray:
    """
    행정동마다 시간대 모양 6개를 만듦 (시간대활동형태 계열의 재료, 팀원 원본 search_temporal_shape_flow의 식)
    입력: hourly 행정동 × 24시각 그 시각 인구 평균 (월평균, 같은 시 안의 비율로만 씀)
    출력: 배열 (행정동 수, 6) — 0 9~20시 평균 ÷ 0~5시 평균, 1 11~14시 ÷ 24시각 평균, 2 17~21시 ÷ 24시각 평균, 3 8~18시 ÷ 24시각 평균,
      4 시간대 균등도(시각 비중의 엔트로피 ÷ log 24), 5 시간대 변동계수(시각 표준편차 ÷ 평균)
    알고리즘
    1. 24시각 평균과 밤(0~5시) 평균을 냄 (0~3번 모양의 나누는 값은 1 아래를 1로)
    2. 시각 비중으로 균등도를, 시각 값의 표준편차 ÷ 평균으로 변동계수를 냄
    3. 열로 붙임
    """
    mean = hourly.mean(1)
    night = hourly[:, :6].mean(1)
    fraction = hourly / np.maximum(hourly.sum(1, keepdims=True), 1e-10)
    evenness = -(fraction * np.log(np.maximum(fraction, 1e-12))).sum(1) / np.log(N_HOURS)
    variation = np.sqrt(np.maximum((hourly ** 2).mean(1) - mean ** 2, 0)) / np.maximum(mean, 1e-10)
    return np.column_stack([
        hourly[:, 9:21].mean(1) / np.maximum(night, 1),
        hourly[:, 11:15].mean(1) / np.maximum(mean, 1),
        hourly[:, 17:22].mean(1) / np.maximum(mean, 1),
        hourly[:, 8:19].mean(1) / np.maximum(mean, 1),
        evenness,
        variation,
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
                 area: np.ndarray, age_20_39: np.ndarray, age_20_59: np.ndarray, sex_age: np.ndarray, dongs: list) -> dict:
    """
    한 블록(시 × 달)의 고정 정보 dict를 allocation_core.pack과 같은 모양으로 만듦 (시간대 모양·성·연령 8칸을 더함)
    입력: city 시(또는 구) 이름 / month 달 ('202507') / store_counts 행정동 × 세세분류 점포 수 / coefficients 세세분류 무게 (세세분류 수,)
      / flow_mean 월평균 유동인구 (행정동 수,) / hourly 행정동 × 24시각 유동인구 / area 행정동 면적 (m², 행정동 수,)
      / age_20_39·age_20_59 연령 유동인구 (행정동 수,) / sex_age 행정동 × 성·연령 8칸 유동인구 (settings.md allocation.sex_age_groups 순서)
      / dongs 행정동 코드 목록
    출력: dict — city, month(문자), base 점포 점수 (행정동 수,), count 점포 수 (행정동 수,), area (m², 1 아래는 1),
      profiles (행정동 수, 10), night 밤 인구 (행정동 수,), shapes 시간대 모양 (행정동 수, 6), sex_age (행정동 수, 8), dongs 문자 목록
    알고리즘
    1. 점포 점수 base = 점포 수 @ 무게 + 1e-8, 점포 수 count = 행 합
    2. 면적은 1 m² 아래를 1로
    3. 유동인구 종류 10개는 profiles로, 밤 인구는 0~5시 평균, 시간대 모양은 hourly_shapes로
    """
    return {
        "city": city,
        "month": str(month),
        "base": store_counts @ coefficients + 1e-08,
        "count": store_counts.sum(1),
        "area": np.maximum(area, 1),
        "profiles": profiles(flow_mean, hourly, age_20_39, age_20_59),
        "night": hourly[:, :6].mean(1),
        "shapes": hourly_shapes(hourly),
        "sex_age": np.asarray(sex_age, float),
        "dongs": list(map(str, dongs)),
    }


def sex_age_shares(data: dict, parameters) -> np.ndarray:
    """
    성·연령 8칸 유동인구에 무게를 주어 활동 비중을 만들고 행정동 몫을 냄 (연령가중 계열, 팀원 원본 search_age_flow_transform의 식)
    입력: data daily_shares의 긴 모양 dict (static 블록 정보 — base 점포 점수, area 면적 m², sex_age 행정동 × 8 / obs 행정동 위치, lr log 요일 비,
      groups 시·날 번호) / parameters 설정 13개 [성·연령 8칸의 log 무게, β, γ, 면적 지수, 포화, 순위 섞기]
    출력: 몫 배열 (행 수,) — data의 행 순서, 시·날(groups)마다 합 1
    알고리즘
    1. 성·연령 무게 = exp(앞 8개)의 비중, 활동 V = 성·연령 유동인구 @ 무게
    2. V ÷ 면적^면적 지수를 양수 V의 중앙값으로 나눔 (양수가 없으면 1)
    3. 포화 > 1e-6이면 V = log(1 + 포화 × V) ÷ 포화
    4. 활동 비중 = (1 − 순위 섞기) × V 비중 + 순위 섞기 × 순위(평균 순위) 비중
    5. log 점수 = log S + β × clip(log(활동 비중 ÷ S), −6, 6) (S = 점포 점수 비중)
    6. 행마다 exp(그 행정동 log 점수 + γ × clip(lr, −3, 3))를 시·날 합으로 나눔
    """
    parameters = np.asarray(parameters, float)
    group_weights = np.exp(parameters[:SEX_AGE_COUNT])
    group_weights = group_weights / group_weights.sum()
    beta, gamma, area_exponent, saturation, rank_mix = parameters[SEX_AGE_COUNT:]
    scores = []
    for static in data["static"]:
        activity = static["sex_age"] @ group_weights / static["area"] ** area_exponent
        scale = np.median(activity[activity > 0]) if (activity > 0).any() else 1.0
        activity = activity / max(scale, 1e-10)
        if saturation > 1e-6:
            activity = np.log1p(activity * saturation) / saturation
        activity_share = (1 - rank_mix) * normalize(activity) + rank_mix * normalize(rankdata(activity))
        store_share = normalize(static["base"])
        log_ratio = np.log(np.maximum(activity_share, 1e-12) / np.maximum(store_share, 1e-12))
        scores.extend(np.log(np.maximum(store_share, 1e-12)) + beta * np.clip(log_ratio, -6, 6))
    raw = np.exp(np.array(scores)[data["obs"]] + gamma * np.clip(data["lr"], -3, 3))
    return raw / np.bincount(data["groups"], weights=raw)[data["groups"]]


def weekday_strength_shares(data: dict, parameters, base_parameters) -> np.ndarray:
    """
    고정한 변환의 몫에 요일마다 다른 세기로 요일 비를 곱해 몫을 냄 (요일맞춤 계열, 팀원 원본 search_weekday_specific_flow의 식)
    입력: data daily_shares의 긴 모양 dict (dow 행마다 요일 번호 0 = 월요일, lr log 요일 비, groups 시·날 번호 포함)
      / parameters 요일 비의 세기 7개 (월~일) / base_parameters 고정한 allocation_core.shares 설정 11개
    출력: 몫 배열 (행 수,) — data의 행 순서, 시·날(groups)마다 합 1
    알고리즘
    1. base_parameters의 γ(8번)를 0으로 바꿔 allocation_core.shares로 요일 비 없는 고정 몫을 냄
    2. 행마다 고정 몫 × exp(그 날 요일의 세기 × clip(lr, −3, 3))
    3. 시·날 합으로 나눔
    """
    frozen = np.asarray(base_parameters, float).copy()
    frozen[8] = 0
    fixed_share = core.shares(data, frozen)
    strengths = np.asarray(parameters, float)[:7]
    raw = fixed_share * np.exp(strengths[data["dow"]] * np.clip(data["lr"], -3, 3))
    return raw / np.bincount(data["groups"], weights=raw)[data["groups"]]


def daily_shares(blocks: list[tuple[dict, np.ndarray, np.ndarray]], spec: dict) -> list[np.ndarray]:
    """
    블록마다 날 × 행정동 몫을 냄 (후보의 계열에 맞는 식을 블록들에 한 번에 부름)
    입력: blocks (block_static dict, R 날 × 행정동 요일 비, 날마다 요일 번호 (날 수,), 0 = 월요일) 묶음 목록 (블록 = 시 × 달)
      / spec 후보 dict (settings.md allocation.candidates: family, parameters, 요일맞춤이면 base_parameters)
    출력: 몫 배열 목록 (블록마다 날 × 행정동, 날마다 합 1)
    알고리즘
    1. 블록마다 행정동 위치(start·end)를 붙이고, 날마다 행정동 순서로 obs, log(max(R, 1e-10))를 lr, 그 날의 요일을 dow, 블록 × 날 번호를 groups로 쌓음
    2. total은 블록 × 날 수만큼 1로 둠 (몫을 냄)
    3. family에 따라 부름: share_transform = allocation_core.shares, hour_shape = 블록의 시간대 모양을 allocation_core.shape_lookup에 넣고 shape_prediction,
       sex_age = sex_age_shares, weekday_strength = weekday_strength_shares
    4. 긴 몫 배열을 블록마다 잘라 날 × 행정동으로 되돌림
    """
    static_list, observation, log_ratio, weekday, groups = [], [], [], [], []
    offset, group_offset = 0, 0
    shapes = []
    for static, ratio, day_of_week in blocks:
        n_dongs = len(static["base"])
        n_days = ratio.shape[0]
        static_list.append(dict(static, start=offset, end=offset + n_dongs))
        observation.append(np.tile(np.arange(offset, offset + n_dongs), n_days))
        log_ratio.append(np.log(np.maximum(ratio, MIN_SHARE)).ravel())
        weekday.append(np.repeat(np.asarray(day_of_week, int), n_dongs))
        groups.append(np.repeat(np.arange(group_offset, group_offset + n_days), n_dongs))
        shapes.append((n_days, n_dongs))
        offset += n_dongs
        group_offset += n_days
    data = {"static": static_list, "obs": np.concatenate(observation), "lr": np.concatenate(log_ratio), "dow": np.concatenate(weekday),
            "groups": np.concatenate(groups), "total": np.ones(group_offset)}
    family = spec["family"]
    parameters = np.asarray(spec["parameters"], float)
    if family == "share_transform":
        shares = core.shares(data, parameters)
    elif family == "hour_shape":
        core.shape_lookup = {(static["city"], static["month"]): static["shapes"] for static in static_list}
        shares = core.shape_prediction(data, parameters)
    elif family == "sex_age":
        shares = sex_age_shares(data, parameters)
    elif family == "weekday_strength":
        shares = weekday_strength_shares(data, parameters, spec["base_parameters"])
    else:
        raise ValueError(f"모르는 후보 계열: {family}")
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
