"""공통 도구: 설정 읽기와 검사, 파일 위치, 전처리 결과 읽기, 분석 결과 저장.

이 프로젝트의 파이썬 파일은 다섯 개입니다.
- common.py     (이 파일) 설정(settings.md)을 읽고 검사하며, 파일을 읽고 저장하는 도구
- preprocess.py 공식 데이터셋(dataset/raw)을 분석 입력(dataset/processed)으로 바꾸는 전처리 전부
- analysis.py   분석 노트북(notebooks/01~15)이 부르는 분석 함수
- modeling.py   팀 모델링(노트북 08·09·10): 업종별 HGAM(팀 모형)과 비교 모델 (팀의 R 코드를 옮긴 것)
- support.py    지원 대상 선정과 대응(노트북 14)·예산 배분(노트북 15): 피해 규모의 구간·순피해·기대피해, 쿠폰·장기 대응, 경기 백테스트, 지역 → 행정동 → 상권 배정
(따로 돌리는 스크립트 폴더: team_tables/ 팀 공유 표, allocation/ 시·구 매출을 행정동·상권으로 나누는 규칙을 경기에서 배우고 시험)

원칙
- 정의값(폭염 기준, 공휴일, 결측 처리 등)은 모두 settings.md 한 곳에 있습니다. 코드에는 정의값을 두지 않습니다.
- settings.md에는 yaml 블록이 두 개 있습니다: 메인 설정 1개, 민감도 목록 1개(메인에서 한 항목만 바꾼 설정들).
- 설정은 읽을 때 검사합니다. 코드가 모르는 키, 빠진 키, 코드에 구현되지 않은 값이 있으면 오류를 냅니다(기본값으로 넘어가지 않음).
"""
from __future__ import annotations

import copy
import json
import re
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]          # 저장소 폴더. 이 파일은 code/에 있다. 절대 경로는 쓰지 않는다
SETTINGS_PATH = REPO / "settings.md"                # 설정 파일: 설명 + yaml 블록 2개 (메인 설정, 민감도 목록)
SENS_KEY = "sensitivity"                            # 민감도 블록의 최상위 키
MAIN = "main"                                      # 메인 분석 설정의 이름
SENS_FIELDS = {"item", "label", "overrides"}        # 민감도 설정 하나의 필드


# ==============================================================================================================
# 설정 검사표 (SCHEMA)
#   코드가 아는 키 목록입니다. 키마다 use = "used"(코드가 읽음) 또는 "reserved"(설명용으로 두고 코드에서 읽지 않음).
#   민감도 설정은 "used" 키만 바꿀 수 있습니다. enum이 있는 키는 그 값만 허용합니다(코드에 구현된 값).
#   "*"는 아무 이름이나 올 수 있는 자리입니다 (예: weather.stations.강남.primary).
# ==============================================================================================================
def _u(enum=None, kind="value", optional=False):
    """
    코드가 읽는 키(use = used)의 검사 규칙 하나를 만듦
    입력: enum 허용 값 목록(None이면 아무 값) / kind 값 종류("value", 또는 "map" = 안쪽 키를 검사하지 않는 사전) / optional 빠져도 되는지(참/거짓)
    출력: 검사 규칙 dict {use, kind, enum, optional}
    알고리즘
    1. use를 "used"로 두고 받은 값을 그대로 담아 돌려줌
    """
    return {"use": "used", "kind": kind, "enum": enum, "optional": optional}


def _r(kind="value", optional=False):
    """
    설명용으로만 두고 코드가 읽지 않는 키(use = reserved)의 검사 규칙 하나를 만듦
    입력: kind 값 종류("value" 또는 "map") / optional 빠져도 되는지(참/거짓)
    출력: 검사 규칙 dict {use, kind, enum = None, optional}
    알고리즘
    1. use를 "reserved", enum을 None으로 두고 받은 값을 담아 돌려줌
    """
    return {"use": "reserved", "kind": kind, "enum": None, "optional": optional}


MAP = "map"                                         # 값이 자유 키를 가진 사전 (안쪽 키는 검사하지 않음)
MODES = ["within_observed_span", "full_span", "keep_nan"]
UNITS = ["slot6h", "day"]
SCHEMA = {
    "meta.status": _r(), "meta.decide_at": _r(),
    "paths.dataset_dir": _u(), "paths.processed_dir": _u(), "paths.results_dir": _u(), "paths.web_dir": _u(), "paths.raw": _u(kind=MAP),
    "period.start": _u(), "period.end": _u(),
    "time_unit.analysis": _u(UNITS), "time_unit.slots": _u(), "time_unit.slot_hour_bins": _u(),
    "time_unit.slot_start_hour": _u(kind=MAP), "time_unit.daily_only_sources": _r(), "time_unit.to_day_aggregation": _r(),
    "region.card_sgg_map": _u(kind=MAP), "region.flow_block_prefix": _u(kind=MAP), "region.boundary_sgg_map": _u(kind=MAP),
    "region.boundary_file": _u(), "region.dong_renames": _u(), "region.card2_local_sido": _u(kind=MAP),
    "region.tour_local_sido": _r(MAP),
    "calendar.holidays": _u(kind=MAP), "calendar.chuseok_break": _u(), "calendar.chuseok_core": _u(kind=MAP),
    "calendar.suppress_rain_event_on_chuseok_core": _u(), "calendar.offday": _u(["weekend_or_holiday"]),
    "calendar.month_end_from_day": _u(), "calendar.control_month_end": _u(), "calendar.holidays_prev_year": _r(),
    "weather.station_registry": _u(kind=MAP),
    "weather.stations.*.primary": _u(), "weather.stations.*.fill_from": _u(), "weather.stations.*.hourly_fill_from": _u(),
    "weather.stations.*.daily_fill_rules": _r(optional=True),
    "weather.station_coords.source": _u(), "weather.station_coords.retrieved": _u(),
    "weather.station_coords.stations": _u(kind=MAP),
    "weather.normal.years": _u(), "weather.normal.station": _u(kind=MAP), "weather.normal.smoothing_window_days": _u(),
    "weather.missing.rain_blank_to_zero": _u(["when_temp_observed"]), "weather.missing.temp_hum_fill": _u(["none"]),
    "weather.missing.no_row_bucket": _u(["not_normal_skip"]),
    "weather.episode.unit": _u(UNITS),
    "weather.episode.events.*.variable": _u(optional=True), "weather.episode.events.*.op": _u([">=", "<=", ">", "<"], optional=True),
    "weather.episode.events.*.value": _u(optional=True), "weather.episode.events.*.all_of": _u(optional=True),
    "weather.episode.events.*.use_in_episodes": _u([True, False]),
    "weather.episode.link.gap": _u(), "weather.episode.link.window": _u(), "weather.episode.link.drop_overlapping_prepost": _u(),
    "weather.continuous.temperature_main": _u(), "weather.continuous.candidates": _r(MAP),
    "weather.continuous.apparent_temp.method": _u(["kma_summer_2022"]), "weather.continuous.apparent_temp.apply_months": _u(),
    "weather.continuous.rain": _r(), "weather.continuous.humidity": _r(),
    "card.corporate": _u(["exclude", "include"]), "card.corporate_code": _u(), "card.excluded_industries": _u(kind=MAP),
    "card.industry_map": _u(kind=MAP), "card.priority_groups": _r(), "card.caution_groups": _r(),
    "card.missing_cell_fill": _u(MODES), "card.missing_cell_flag": _u(["is_filled"]), "card.cell_key_card1": _u(),
    "card.cell_key_card2": _u(), "card.age.strip_space": _u(), "card.age.group_map": _u(kind=MAP), "card.age.teen": _u(["exclude_from_tests"]),
    "card.age.sparse_zero_day_share": _u(), "card.outsider.definition": _r(), "card.outsider.unknown_residence": _u(),
    "baseline.method": _u(["same_dow_same_slot_weeks"]), "baseline.n_week": _u(), "baseline.stat": _u(["median", "mean"]),
    "baseline.min_ref": _u(), "baseline.normal_excludes": _u([["any_event", "holiday"]]),
    "baseline.center_on_normal_median": _u([True, False]),
    "baseline.no_normal_resid": _u(["all_na"]),
    "normalization.event_study": _u(["log1p_ratio_to_baseline"]), "normalization.gam_response": _u(["log_amount_positive"]),
    "normalization.effect_pct": _u(["exp_minus_1"]),
    "screening.levels": _u(kind=MAP), "screening.hit_levels": _u(), "screening.test": _u(["one_sample_t_on_episode_means"]),
    "screening.min_episodes_for_test": _u(), "screening.multiple_testing.method": _u(["BH"]), "screening.multiple_testing.q": _u(),
    "screening.hits.phase": _u(["pre", "during", "post"]), "screening.hits.min_episodes": _u(), "screening.hits.min_avg_baseline_won": _u(),
    "screening.hits.min_abs_pct": _u(),
    "tour.visitor_type_source": _u(["file_list_label"]), "tour.label_map": _u(kind=MAP),
    # 상권: 밀집 중심(greedy_cluster) 하나
    "market_area.min_stores": _u(kind=MAP), "market_area.store_snapshots": _u(), "market_area.crs": _u(["EPSG:5179"]),
    "market_area.method": _u(["greedy_cluster"]), "market_area.greedy": _u(kind=MAP),
    "market_area.gyeonggi_markets": _u(kind=MAP),
    "market_area.count_stores": _u(["analysis_groups"]),
    "market_area.exclude_store_codes": _u(),
    "bizreg.kinds": _u(kind=MAP), "bizreg.sido_pattern": _u(kind=MAP), "bizreg.target_sgg": _u(kind=MAP),
    "bizreg.sgg_region": _u(kind=MAP), "bizreg.coord_crs": _u(), "bizreg.temp_closure_days": _u(),
    "bizreg.temp_closure_inclusive": _u(), "bizreg.name_keywords": _r(), "bizreg.years": _r(), "bizreg.base_years": _r(),
    "bizreg.min_alive": _r(), "bizreg.data_refresh_date": _r(),
    "masking_check.hole_definition": _r(), "masking_check.offday": _u(["sunday_or_holiday", "weekend_or_holiday"]),
    "masking_check.neighbor_min_count": _u(), "masking_check.compare_min_count": _u(), "masking_check.deficit_threshold": _r(),
    "meta.decided_by": _r(), "meta.open_items": _r(),
    "calendar.week_start": _u(["monday"]),
    "weather.episode.events.*.min_run_days": _u(optional=True),
    "weather.episode.events.*.role": _u(["main", "secondary", "control", "hypothesis", "off"], optional=True),
    "weather.derived.weak_rain_mm": _u(), "weather.derived.heavy_rain_mm": _r(), "weather.derived.sunshine_station": _u(kind=MAP),
    "weather.derived.lead_lag_days": _r(), "weather.derived.spell_day_cap": _u(),
    "weather.derived.night_window_hours": _u(), "weather.derived.night_min_hours": _u(),
    "card.cell_keys": _u(kind=MAP), "card.outcome.main": _u(["amount"]), "card.outcome.secondary": _u([["count", "amount_per_count"]]),
    "card.sparse_cells": _u(["exclude_from_tests"]),
    "model.se_single_series": _u(["hac"]), "model.hac_maxlags": _u(), "model.se_pooled": _u(["cluster_week"]),
    "model.pooled_calendar_by": _u(["industry"]),
    "model.heterogeneity_test": _u(kind=MAP), "model.coef_test": _u(kind=MAP), "model.group_effect_weight": _u(["sales_share"]), "model.random_seed": _u(),
    "model.heat_week_fe_check": _u([True]), "model.heat_week_fe_het_p": _u(), "model.gam.smooth_var": _r(), "model.gam.spline_df": _u(), "model.gam.spline_degree": _u(),
    "model.gam.penalty_select": _u(["gcv"]), "model.gam.penalty_optimizer": _u(["nm"]), "model.gam.heat_effect_reference": _u(["non_heat_jul_aug_median", "normal_tmax_day"]),
    "model.gam.heat_effect_ci_draws": _u(),
    "evaluation.cv_block": _u(["week"]), "evaluation.cv_scheme": _u(["leave_one_block_out"]),
    "evaluation.metric_main": _u(["mae_log_amount_event_days"]), "evaluation.metric_secondary": _u(["mae_log_amount_all_days"]),
    "evaluation.event_days": _u(), "evaluation.m0": _u(kind=MAP), "evaluation.cell_key": _u(["industry"]),
    "hypotheses.registry": _r(), "hypotheses.multiple_testing": _u(kind=MAP), "hypotheses.min_active_days": _u(),
    "hypotheses.require_same_sign": _u([True]), "hypotheses.require_cv_improvement": _u([True]), "hypotheses.subsets": _u(kind=MAP), "hypotheses.n11": _u(kind=MAP),
    "hypotheses.continuous.weather": _u([["tmax_day", "rain_log"]]), "hypotheses.continuous.read_at": _u(kind=MAP),
    "hypotheses.continuous.skipped": _u(kind=MAP),
    "subway.stations": _u(kind=MAP), "subway.lines": _u(kind=MAP),
    "warnings.target": _u(kind=MAP), "warnings.types": _u(),
    "market_area.main_snapshot": _u(), "market_area.allocation": _u(["dong_then_market_piece"]),
    "market_area.no_store_card_industries": _u(), "market_area.split_bundles": _u(kind=MAP), "market_area.vulnerability": _u(kind=MAP),
    "market_area.amount_range": _u(kind=MAP), "market_area.scenarios": _u(kind=MAP),
    "flow.table": _u(["flow_age_pop"]), "flow.dedup": _u(["drop_exact_duplicate_rows"]), "flow.overlay": _u(["point_in_market"]), "flow.age_correction": _u(["card_by_bundle_times_flow_ratio"]),
    "ksic.version": _r(), "ksic.source": _r(), "ksic.groups": _u(kind=MAP), "ksic.analysis_groups": _u(), "ksic.v10_to_v11": _u(kind=MAP),
    # 경기 자료 (공식 데이터셋 12·13)
    "gyeonggi.period.main_months": _u(), "gyeonggi.period.main_years": _u(), "gyeonggi.period.supplementary": _r(),
    "gyeonggi.period.holdout": _u(kind=MAP),
    "gyeonggi.cities.main": _u(), "gyeonggi.cities.excluded_main": _r(MAP), "gyeonggi.cities.partial": _r(), "gyeonggi.cities.sgg_codes": _u(kind=MAP),
    "gyeonggi.codes.hour": _u(kind=MAP), "gyeonggi.codes.hour_length": _r(MAP), "gyeonggi.codes.age": _r(MAP), "gyeonggi.codes.day": _r(MAP),
    "gyeonggi.codes.sex": _r(MAP), "gyeonggi.codes.age_groups": _u(kind=MAP), "gyeonggi.codes.age_excluded": _u(),
    "gyeonggi.step5.day_terms": _u(kind=MAP), "gyeonggi.industry.map_to_ksic": _r(), "gyeonggi.industry.exclude": _u(kind=MAP),
    "gyeonggi.stations": _u(kind=MAP), "gyeonggi.calendar.holidays": _u(kind=MAP), "gyeonggi.calendar.chuseok_break": _u(kind=MAP),
    "gyeonggi.calendar.chuseok_core": _u(kind=MAP), "gyeonggi.slots": _u(kind=MAP), "gyeonggi.cases": _u(kind=MAP),
    "gyeonggi.subsets": _u(kind=MAP), "gyeonggi.slots_n4": _u(kind=MAP), "gyeonggi.warnings_until": _u(),
    # 웹페이지 (13 노트북)
    "web.model_id": _u(), "web.performance_id": _u(), "web.preset_order": _u(), "web.record_presets": _u(kind=MAP),
    "web.direct.temp_grid": _u(kind=MAP), "web.direct.base_temp": _u(["model_heat_reference"]), "web.direct.unit": _u(["common_industry"]),
    "web.direct.weights": _u(["preset"]), "web.direct.rain_grid_mmh": _u(), "web.direct.rain_to_terms": _u(kind=MAP),
    "web.direct.rain_rare_mmh": _u(), "web.direct.curve_heat_term": _u(["curve_only"]), "web.direct.curve_grid": _u(kind=MAP),
    "web.date_view.normal": _u(kind=MAP), "web.date_view.color_quantile": _u(), "web.date_view.temp_delta": _u(kind=MAP),
    "web.date_view.play_ms": _u(), "web.date_view.play_speeds": _u(kind=MAP), "web.date_view.play_spans": _u(),
    "web.dong.simplify_m": _u(), "web.response_cards": _u(), "web.dummy": _u(kind=MAP),
    "web.market_names": _u(kind=MAP), "web.stations.merge_same_name_m": _u(),
    # 팀 모델링 (노트북 08·09·10, code/modeling.py)
    "modeling.table": _u(), "modeling.excluded_industries": _u(), "modeling.datasets": _u(),
    "modeling.team_results_dir": _u(), "modeling.team_holdout_reference": _u(),
    "modeling.target": _u(["log1p_amount"]),
    "modeling.trend_origin": _u(kind=MAP), "modeling.inputs.categorical": _u(), "modeling.inputs.binary": _u(),
    "modeling.inputs.binary_with_chuseok_days": _u(), "modeling.inputs.calendar_continuous": _u(),
    "modeling.inputs.weather_continuous": _u(), "modeling.scaling": _u(["zscore_train_only"]),
    "modeling.cv.n_folds": _u(), "modeling.cv.seed": _u(), "modeling.cv.unit": _u(["date"]),
    "modeling.cv.rng": _u(["r_mersenne_twister_runif"]), "modeling.cv.strata": _u(),
    "modeling.xgboost.n_rounds": _u(), "modeling.xgboost.params": _u(kind=MAP),
    "modeling.lightgbm.n_rounds": _u(), "modeling.lightgbm.params": _u(kind=MAP),
    "modeling.n_threads": _u(), "modeling.wape_goal": _u(), "modeling.holdout_dataset": _u(),
    "modeling.hgam": _u(kind=MAP),
    # 시·구 매출을 행정동과 상권으로 나누기 (code/allocation/, 12·13·15 노트북)
    "allocation.gyeonggi_validation": _u(kind=MAP), "allocation.learn": _u(kind=MAP), "allocation.candidates": _u(kind=MAP),
    "allocation.reference_method": _u(), "allocation.counterpart_regions": _u(kind=MAP),
    "allocation.gangnam_chuncheon": _u(kind=MAP),
    # 지원 대상 선정과 대응 (노트북 14, code/support.py). 안쪽 키는 support.py가 이름으로 읽는다
    "support.effects": _u(kind=MAP), "support.net_damage": _u(kind=MAP), "support.climatology": _u(kind=MAP),
    "support.coupon": _u(kind=MAP), "support.closure": _u(kind=MAP),
    "support.priority": _u(kind=MAP), "support.backtest": _u(kind=MAP), "support.heat_scenario_b": _u(kind=MAP), "support.prevention": _u(kind=MAP), "support.budget": _u(kind=MAP),
}
_PATS = [(p.split("."), s) for p, s in SCHEMA.items()]


class ConfigError(ValueError):
    """설정 파일이 코드가 아는 형태와 다르다."""


def _match(pat: list[str], parts: list[str]) -> bool:
    """
    실제 키 경로가 검사표의 패턴 하나와 맞는지 봄
    입력: pat 검사표 패턴 조각 목록("*" = 아무 이름) / parts 실제 키 조각 목록(예: weather, stations, 강남, primary)
    출력: 참/거짓 (bool)
    알고리즘
    1. 길이가 같고, 조각마다 패턴이 "*"이거나 같은 이름이면 참
    """
    return len(pat) == len(parts) and all(a == "*" or a == b for a, b in zip(pat, parts))


def spec(dotted: str) -> dict | None:
    """
    점으로 이은 키 하나의 검사 규칙을 찾음
    입력: dotted 점으로 이은 설정 키(예: "weather.stations.강남.primary")
    출력: 검사 규칙 dict {use, kind, enum, optional}, 코드가 모르는 키면 None
    알고리즘
    1. 키를 점으로 나눔
    2. 검사표 패턴을 순서대로 보며 처음 맞는 패턴의 규칙을 돌려줌
    """
    parts = dotted.split(".")
    return next((s for p, s in _PATS if _match(p, parts)), None)


def _is_prefix(parts: list[str]) -> bool:
    """
    키 경로가 검사표에 있는 더 긴 키의 앞부분인지 봄 (그 안으로 내려가 검사할지 정함)
    입력: parts 실제 키 조각 목록
    출력: 참/거짓 (bool)
    알고리즘
    1. 검사표 패턴 가운데 parts보다 길고 앞부분이 parts와 맞는 것이 하나라도 있으면 참
    """
    return any(len(p) > len(parts) and _match(p[:len(parts)], parts) for p, _ in _PATS)


def validate(cfg: dict, where: str = "settings.md 메인 설정"):
    """
    설정에서 모르는 키, 빠진 키, 허용하지 않는 값을 모두 모아 한 번에 오류를 냄
    입력: cfg 설정(settings.md 메인 블록 또는 덮어쓴 설정, dict) / where 오류 문구에 넣을 설정 이름(글자)
    출력: 없음 (문제가 있으면 ConfigError, 문제마다 한 줄)
    알고리즘
    1. 설정을 위에서부터 훑어 검사표에 없는 키, 사전이어야 하는데 아닌 값, 허용 값(enum) 밖 값을 모음 (최상위의 "_" 내부 표시 키는 건너뜀)
    2. 검사표의 빠지면 안 되는 키마다 설정에 있는지 봄. "*" 자리는 설정에 실제로 있는 이름마다 펼쳐 확인
    3. 이상기상 정의(weather.episode.events)마다 사전인지, variable·op·value 또는 all_of가 있는지 봄
    4. 모은 문제가 있으면 ConfigError 하나로 냄
    """
    errors = []

    def walk(node, parts):
        """
        설정 사전을 재귀로 내려가며 키마다 검사 규칙과 맞춰 문제를 errors에 쌓음
        입력: node 지금 보는 설정 dict / parts 여기까지의 키 조각 목록(최상위는 빈 목록)
        출력: 없음 (바깥 errors 목록에 문제 문구를 덧붙임)
        알고리즘
        1. 최상위에서 "_"로 시작하는 키는 건너뜀
        2. 검사표에 있는 키면 map 종류인데 사전이 아닌지, 허용 값 밖인지 봄
        3. 검사표 키는 아니지만 값이 사전이고 더 긴 키의 앞부분이면 그 안으로 내려감
        4. 둘 다 아니면 "코드가 모르는 키"로 적음
        """
        for k, v in node.items():
            if not parts and str(k).startswith("_"):
                continue
            p = parts + [str(k)]
            s = spec(".".join(p))
            if s is not None:
                if s["kind"] == MAP and not isinstance(v, dict):
                    errors.append(f"{'.'.join(p)}: 사전이어야 한다")
                if s["enum"] is not None and v not in s["enum"]:
                    errors.append(f"{'.'.join(p)} = {v!r}: 허용 값 {s['enum']}")
            elif isinstance(v, dict) and _is_prefix(p):
                walk(v, p)
            else:
                errors.append(f"{'.'.join(p)}: 코드가 모르는 키")

    walk(cfg, [])
    for pat, s in _PATS:                                  # 빠진 키 (와일드카드는 실제 키마다 확인)
        if s["optional"]:
            continue
        paths = [[]]
        for seg in pat:
            nxt = []
            for pre in paths:
                node = _node(cfg, pre)
                if seg == "*":
                    nxt += [pre + [str(k)] for k in (node or {})] if isinstance(node, dict) else []
                else:
                    nxt.append(pre + [seg])
            paths = nxt
        for p in paths:
            if _node(cfg, p, missing=KeyError) is KeyError:
                errors.append(f"{'.'.join(p)}: 설정에 없음")
    for name, ev in (_node(cfg, ["weather", "episode", "events"]) or {}).items():   # 이상기상 정의의 모양
        if not isinstance(ev, dict):
            errors.append(f"weather.episode.events.{name}: 사전이어야 한다 (끄려면 use_in_episodes: false)")
        elif not ({"variable", "op", "value"} <= set(ev) or "all_of" in ev):
            errors.append(f"weather.episode.events.{name}: variable·op·value 또는 all_of가 있어야 한다")
    if errors:
        raise ConfigError(f"{where} 설정 오류 {len(errors)}건:\n  " + "\n  ".join(errors))


def _node(d, parts, missing=None):
    """
    중첩 사전에서 키 경로를 따라 값 하나를 꺼냄 (키는 글자로 바꿔 비교)
    입력: d 설정 dict / parts 키 조각 목록 / missing 경로가 없을 때 돌려줄 값(기본 None)
    출력: 그 경로의 값, 없으면 missing
    알고리즘
    1. 조각마다 지금 값이 사전이 아니면 missing
    2. 사전의 키를 글자로 바꿔 조각을 찾고, 없으면 missing
    3. 끝까지 내려간 값을 돌려줌
    """
    cur = d
    for p in parts:
        if not isinstance(cur, dict):
            return missing
        keys = {str(k): k for k in cur}
        if p not in keys:
            return missing
        cur = cur[keys[p]]
    return cur


# ==============================================================================================================
# 설정 읽기
#   load()            메인 설정 (노트북 첫 셀에서 부른다)
#   sensitivity()     민감도 목록 {이름: {item, label, overrides}}
#   load_sensitivity  민감도 설정 하나 = 메인 설정에 그 설정의 overrides만 적용한 것
#   get(cfg, "a.b.c") 설정 값 하나 (키가 없으면 오류)
# ==============================================================================================================
def _blocks() -> tuple[dict, dict]:
    """
    settings.md의 yaml 블록을 읽어 메인 설정과 민감도 목록으로 나눔
    입력: 없음 (settings.md를 읽음)
    출력: (메인 설정 dict, 민감도 목록 dict {"sensitivity": {...}}) 튜플
    알고리즘
    1. settings.md에서 yaml 코드 블록을 모두 찾아 읽음
    2. 최상위 키가 sensitivity 하나뿐인 블록은 민감도 목록, 나머지는 메인 설정으로 나눔
    3. 블록이 모두 2개이고 메인 1개(사전)·민감도 1개가 아니면 ConfigError
    """
    text = SETTINGS_PATH.read_text(encoding="utf-8")
    docs = [yaml.safe_load(b) for b in re.findall(r"^```yaml[ \t]*\n(.*?)^```", text, flags=re.S | re.M)]
    sens = [d for d in docs if isinstance(d, dict) and set(d) == {SENS_KEY}]
    main = [d for d in docs if not (isinstance(d, dict) and set(d) == {SENS_KEY})]
    if len(docs) != 2 or len(main) != 1 or len(sens) != 1 or not isinstance(main[0], dict):
        raise ConfigError(f"settings.md에는 yaml 블록이 2개(메인 설정 1, 최상위 키가 '{SENS_KEY}'인 민감도 목록 1) 있어야 한다: "
                          f"지금 {len(docs)}개 (메인 {len(main)}, 민감도 {len(sens)})")
    return main[0], sens[0]


def paths() -> dict:
    """
    settings.md 메인 설정의 paths를 저장소 폴더 기준 절대 경로로 바꿈
    입력: 없음 (settings.md를 읽음)
    출력: dict — dataset_dir(원자료 dataset/raw)·processed_dir(전처리 결과)·results_dir(분석 결과)·web_dir(웹페이지) 경로 Path, raw {자료 이름: 원자료 파일 Path}
    알고리즘
    1. 메인 설정을 읽고 검사함
    2. 폴더 경로마다 저장소 폴더를 앞에 붙임 (dataset_dir은 resolve로 절대 경로)
    3. raw의 파일 이름마다 dataset_dir를 앞에 붙임
    """
    base = _blocks()[0]
    validate(base)
    p = get(base, "paths")
    ds = (REPO / p["dataset_dir"]).resolve()                  # 공식 데이터셋 원자료 폴더 (settings.md paths.dataset_dir, 읽기만 한다)
    return {"dataset_dir": ds, "processed_dir": REPO / p["processed_dir"], "results_dir": REPO / p["results_dir"],
            "web_dir": REPO / p["web_dir"], "raw": {k: ds / v for k, v in p["raw"].items()}}


def set_path(d: dict, dotted: str, value):
    """
    설정 사전에서 이미 있는 키의 값만 바꿈 (새 키는 만들지 않음)
    입력: d 설정 dict(제자리에서 바뀜) / dotted 점으로 이은 키 / value 새 값
    출력: 없음 (d를 고침. 마지막 키가 없으면 ConfigError)
    알고리즘
    1. 마지막 조각 앞까지 사전을 따라 내려감
    2. 마지막 키가 없으면 ConfigError
    3. 값의 깊은 복사본을 넣음
    """
    parts = dotted.split(".")
    cur = d
    for p in parts[:-1]:
        cur = cur[p]
    if parts[-1] not in cur:
        raise ConfigError(f"{dotted}: 설정에 없는 키는 바꿀 수 없다")
    cur[parts[-1]] = copy.deepcopy(value)


def get(cfg: dict, dotted: str):
    """
    설정 값 하나를 꺼냄 (키가 없으면 기본값으로 넘어가지 않고 오류)
    입력: cfg 설정(settings.md) / dotted 점으로 이은 키(예: "modeling.table")
    출력: 그 키의 값 (null이면 None)
    알고리즘
    1. 키 경로를 따라 값을 찾음
    2. 없으면 KeyError
    """
    v = _node(cfg, dotted.split("."), missing=KeyError)
    if v is KeyError:
        raise KeyError(f"설정에 {dotted} 가 없다")
    return v


def load(overrides: dict | None = None, name: str | None = None) -> dict:
    """
    메인 분석 설정(settings.md 메인 블록)에 덮어쓰기를 적용한 설정 사전을 만듦 (노트북·스크립트 첫머리에서 부름)
    입력: overrides {점으로 이은 키: 새 값}(없으면 메인 그대로, 코드가 읽는 기존 키만) / name 설정 이름(없으면 "main" 또는 덮어쓴 키를 +로 이은 것)
    출력: cfg 설정 dict (settings.md 메인 블록 + 덮어쓰기, 내부 표시 키 _name·_overrides 추가)
    알고리즘
    1. 메인 블록을 읽고 검사함
    2. 덮어쓸 키마다 검사표에 있는지, 코드가 읽는 키(used)인지, 메인에 있는지 확인하고 복사본의 값을 바꿈
    3. 이름을 정하고 바뀐 설정을 다시 검사함
    4. _name, _overrides를 붙여 돌려줌
    """
    base = _blocks()[0]
    validate(base)
    cfg = copy.deepcopy(base)
    for k, v in (overrides or {}).items():
        s = spec(k)
        if s is None:
            raise ConfigError(f"{k}: 코드가 모르는 키")
        if s["use"] != "used":
            raise ConfigError(f"{k}: 코드가 읽지 않는 키라 바꿔도 결과가 달라지지 않는다")
        get(base, k)
        set_path(cfg, k, v)
    cfg_name = name or (MAIN if not overrides else "+".join(overrides))
    validate(cfg, cfg_name)
    cfg["_name"] = cfg_name
    cfg["_overrides"] = dict(overrides or {})
    return cfg


def sensitivity() -> dict:
    """
    settings.md 민감도 블록의 설정 목록을 읽고 형식을 검사함
    입력: 없음 (settings.md를 읽음)
    출력: dict {민감도 설정 이름: {item, label, overrides}} (settings.md 순서 그대로)
    알고리즘
    1. 민감도 블록의 sensitivity 아래 사전을 꺼냄. 없거나 비었으면 문제로 적음
    2. 설정마다 이름이 "main"이 아닌지, 필드가 item·label·overrides 셋인지, overrides가 비지 않은 사전인지 봄
    3. 문제가 있으면 ConfigError 하나로 냄
    """
    settings = _blocks()[1][SENS_KEY]
    errors = []
    if not isinstance(settings, dict) or not settings:
        errors.append(f"{SENS_KEY}: 설정 목록이 없다")
        settings = {}
    for name, s in settings.items():
        if name == MAIN:
            errors.append(f"{name}: 메인 설정과 같은 이름은 쓸 수 없다")
        if not isinstance(s, dict) or set(s) != SENS_FIELDS:
            errors.append(f"{name}: 필드는 {sorted(SENS_FIELDS)}여야 한다 (지금 {sorted(s) if isinstance(s, dict) else s})")
        elif not isinstance(s["overrides"], dict) or not s["overrides"]:
            errors.append(f"{name}.overrides: 바꿀 키가 없다")
    if errors:
        raise ConfigError("settings.md 민감도 목록 설정 오류:\n  " + "\n  ".join(errors))
    return dict(settings)


def load_sensitivity(name: str) -> dict:
    """
    민감도 분석 설정 하나를 만듦 (메인 설정에 그 설정의 overrides만 적용)
    입력: name 민감도 설정 이름(settings.md 민감도 목록의 키)
    출력: cfg 설정 dict (load 결과 + 내부 표시 키 _item·_label)
    알고리즘
    1. 민감도 목록에서 그 설정을 찾음
    2. 그 overrides와 이름으로 load를 부름
    3. item·label을 _item·_label로 붙임
    """
    s = sensitivity()[name]
    cfg = load(overrides=s["overrides"], name=name)
    cfg["_item"], cfg["_label"] = s["item"], s["label"]
    return cfg


def applied(cfg: dict) -> dict:
    """
    실제 적용된 설정 값만 남김 (내부 표시 키 제외)
    입력: cfg 설정(settings.md, load 결과)
    출력: 설정 dict (최상위의 "_"로 시작하는 키를 뺀 깊은 복사본)
    알고리즘
    1. 최상위 키 가운데 "_"로 시작하지 않는 것만 깊은 복사해 돌려줌
    """
    return {k: copy.deepcopy(v) for k, v in cfg.items() if not str(k).startswith("_")}


def dump_applied(cfg: dict, path: Path):
    """
    실제 적용된 설정을 yaml로 저장함 (어떤 설정으로 계산했는지 남김, 결과 폴더의 applied_config.yaml)
    입력: cfg 설정(settings.md, load 결과) / path 저장할 파일 경로 Path
    출력: 없음 (파일 저장)
    알고리즘
    1. 부모 폴더를 만듦
    2. 맨 위에 설정 이름과 덮어쓴 키를 주석 두 줄로 적음
    3. applied(cfg)를 yaml로 이어 씀 (키 순서 그대로, 한글 그대로)
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    head = f"# 실제 적용된 설정: {cfg['_name']}\n# 덮어쓴 키: {cfg['_overrides'] or '없음 (settings.md 메인 설정 그대로)'}\n"
    path.write_text(head + yaml.safe_dump(applied(cfg), allow_unicode=True, sort_keys=False, width=200), encoding="utf-8")


MODEL_ROLES = ("main", "secondary", "control")   # 모형에 이상기상 항으로 들어가고 '평상시 날'을 정하는 역할 (hypothesis는 가설 검정에만)


def model_events(cfg: dict) -> dict:
    """
    모형의 이상기상 항이자 '평상시 날'을 정하는 이상기상만 골라냄 (폭염, 강수일, 강한 비, 고습도, 한파)
    입력: cfg 설정(settings.md)
    출력: dict {이상기상 이름: 정의 dict} (weather.episode.events 가운데 role이 main·secondary·control인 것, 설정 순서)
    알고리즘
    1. weather.episode.events에서 role이 MODEL_ROLES에 드는 것만 남김
    """
    return {name: ev for name, ev in get(cfg, "weather.episode.events").items() if ev.get("role") in MODEL_ROLES}


def excluded_industries(cfg: dict) -> list[str]:
    """
    분석에서 빼는 강남·춘천 카드 업종 목록을 냄
    입력: cfg 설정(settings.md)
    출력: 카드 업종 이름 list
    알고리즘
    1. card.excluded_industries의 사유별 목록을 순서대로 이어 붙임
    """
    return [x for v in get(cfg, "card.excluded_industries").values() for x in v]


# ==============================================================================================================
# 파일 읽기와 저장
#   processed(name)        전처리 결과 dataset/processed/<name>.parquet (preprocess.py가 만든다)
#   require_processed      노트북 첫 셀에서, 필요한 전처리 결과가 있는지 확인한다
#   result_path, save_result  분석 결과 dataset/results/<노트북 폴더>/<파일>
# ==============================================================================================================
def _missing_message(missing: list[str]) -> str:
    """
    전처리 결과가 없을 때 보여 줄 오류 문구를 만듦
    입력: missing 없는 전처리 결과 이름 목록(확장자 없음)
    출력: 글자 (없는 parquet 파일 이름 + preprocess.py를 먼저 돌리라는 안내)
    알고리즘
    1. 이름마다 .parquet를 붙여 쉼표로 잇고 안내 문장에 넣음
    """
    files = ", ".join(f"{n}.parquet" for n in missing)
    return (f"dataset/processed/에 {files} 가 없습니다. 먼저 전처리를 실행하세요: "
            f"code 폴더에서 `python preprocess.py` (README.md의 실행 순서 참고)")


def require_processed(names: list[str]):
    """
    필요한 전처리 결과가 dataset/processed/에 있는지 확인함 (노트북 첫 셀에서 부름)
    입력: names 전처리 결과 이름 목록(확장자 없음)
    출력: 없음 (확인한 파일 이름을 화면에 출력. 없으면 FileNotFoundError)
    알고리즘
    1. 이름마다 processed_dir 안에 <이름>.parquet가 있는지 봄
    2. 없는 것이 있으면 전처리를 먼저 돌리라는 FileNotFoundError
    3. 모두 있으면 확인한 파일 이름을 출력
    """
    d = paths()["processed_dir"]
    missing = [n for n in names if not (d / f"{n}.parquet").exists()]
    if missing:
        raise FileNotFoundError(_missing_message(missing))
    print("전처리 결과 확인:", ", ".join(f"{n}.parquet" for n in names))


@lru_cache(maxsize=None)
def processed(name: str) -> pd.DataFrame:
    """
    전처리 결과 표 하나를 읽음 (같은 실행 안에서는 한 번만 읽고 기억함)
    입력: name 전처리 결과 이름(확장자 없음)
    출력: 표 DataFrame (dataset/processed/<name>.parquet 그대로, 행 단위는 표마다 다름)
    알고리즘
    1. 파일이 없으면 전처리를 먼저 돌리라는 FileNotFoundError
    2. parquet를 읽어 돌려줌 (lru_cache라 같은 이름은 다시 읽지 않고 같은 표를 돌려줌)
    """
    p = paths()["processed_dir"] / f"{name}.parquet"
    if not p.exists():
        raise FileNotFoundError(_missing_message([name]))
    return pd.read_parquet(p)


def rel(p) -> str:
    """
    경로를 저장소 폴더 기준 상대 경로 글자로 바꿈 (출력용)
    입력: p 경로(Path 또는 글자)
    출력: 글자 (저장소 안이면 "/"로 이은 상대 경로, 밖이면 절대 경로 그대로)
    알고리즘
    1. 절대 경로로 바꿈
    2. 저장소 폴더 아래면 상대 경로, 아니면 그 경로 글자를 돌려줌
    """
    p = Path(p).resolve()
    return p.relative_to(REPO.resolve()).as_posix() if p.is_relative_to(REPO.resolve()) else str(p)


def result_path(rel: str) -> Path:
    """
    분석 결과 파일의 경로를 내고 그 폴더를 만듦
    입력: rel 결과 폴더 기준 상대 경로(글자, "<노트북 폴더>/<파일>")
    출력: 경로 Path (dataset/results/<rel>)
    알고리즘
    1. results_dir 뒤에 rel을 붙임
    2. 부모 폴더가 없으면 만듦
    """
    p = paths()["results_dir"] / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save_result(obj, rel: str) -> Path:
    """
    분석 결과를 결과 폴더에 저장함
    입력: obj 저장할 것(표 DataFrame, 또는 json으로 쓸 dict·list) / rel 결과 폴더 기준 상대 경로(글자, "<노트북 폴더>/<파일>")
    출력: 저장한 파일 경로 Path (dataset/results/<rel>)
    알고리즘
    1. result_path로 경로를 내고 폴더를 만듦
    2. 표면 csv로 씀 (utf-8-sig라 엑셀에서 한글이 깨지지 않음, 행 번호 없이)
    3. 그 밖은 json으로 씀 (한글 그대로, 들여쓰기 1, json으로 못 쓰는 값은 글자로)
    """
    p = result_path(rel)
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(p, index=False, encoding="utf-8-sig")
    else:
        p.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return p


def same_frame(a: pd.DataFrame, b: pd.DataFrame, rtol: float = 0.0) -> dict:
    """
    두 표를 행 순서 그대로 칸 단위로 비교함
    입력: a 앞 표 DataFrame / b 뒤 표 DataFrame(a와 같은 행 단위) / rtol 숫자 열의 상대 오차 허용(0이면 완전히 같아야 함)
    출력: dict — 행([a 행 수, b 행 수]), 열 같음(bool), 다른 칸({열: 다른 칸 수}, 행 수와 열이 같을 때만), 같음(bool)
    알고리즘
    1. 두 표의 행 번호를 0부터 다시 매김
    2. 행 수나 열 이름·순서가 다르면 같음 = 거짓으로 바로 돌려줌
    3. 열마다 비교: 둘 다 숫자이고 rtol > 0이면 상대 오차 rtol까지 같다고 봄 (빈 값끼리 같음)
    4. 그 밖에 숫자·날짜면 값이 같거나 둘 다 빈 값이면 같음, 글자면 둘 다 빈 값이거나 글자로 바꿔 같으면 같음
    5. 다른 칸이 있는 열만 개수를 적고, 그런 열이 없으면 같음 = 참
    """
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    r = {"행": [len(a), len(b)], "열 같음": list(a.columns) == list(b.columns)}
    if len(a) != len(b) or not r["열 같음"]:
        return r | {"같음": False}
    diff = {}
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y) and rtol > 0:
            ok = np.isclose(x.astype(float), y.astype(float), rtol=rtol, atol=0, equal_nan=True)
        elif pd.api.types.is_numeric_dtype(x) or pd.api.types.is_datetime64_any_dtype(x):
            ok = ((x == y) | (x.isna() & y.isna())).to_numpy()
        else:                                    # 글자: 빈 값(NaN·None)끼리는 같다고 본다
            ok = (x.isna() & y.isna()).to_numpy() | (x.astype(str).to_numpy() == y.astype(str).to_numpy())
        if not ok.all():
            diff[c] = int((~ok).sum())
    return r | {"다른 칸": diff, "같음": not diff}


# ==============================================================================================================
# zip 안 파일 읽기와 전처리 결과 저장
#   공식 데이터셋은 zip으로 보관하고 압축을 풀지 않고 안에서 바로 읽습니다.
# ==============================================================================================================
def zip_name(info: zipfile.ZipInfo) -> str:
    """
    zip 안 파일 이름을 한글이 깨지지 않게 돌려줌
    입력: info zip 안 파일 하나의 ZipInfo
    출력: 파일 이름 글자 (zip 안 경로)
    알고리즘
    1. UTF-8 표시(flag 0x800)가 있으면 이름 그대로
    2. 없으면 cp437로 되돌린 바이트를 CP949로 다시 읽음
    3. 그래도 안 읽히면 원래 이름
    """
    if info.flag_bits & 0x800:
        return info.filename
    try:
        return info.filename.encode("cp437").decode("cp949")
    except UnicodeError:
        return info.filename


def zip_files(zf: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    """
    zip 안 파일을 한글 이름으로 찾을 수 있게 모음
    입력: zf 열린 zip 파일(ZipFile)
    출력: dict {한글 파일 이름: ZipInfo} (폴더는 뺌)
    알고리즘
    1. 폴더가 아닌 항목마다 zip_name으로 이름을 읽어 사전에 넣음
    """
    return {zip_name(i): i for i in zf.infolist() if not i.is_dir()}


def save(df: pd.DataFrame, name: str) -> Path:
    """
    전처리 결과 표를 parquet로 저장함
    입력: df 전처리 결과 표 DataFrame(행 단위는 표마다 다름) / name 결과 이름(확장자 없음)
    출력: 저장한 파일 경로 Path (dataset/processed/<name>.parquet)
    알고리즘
    1. processed_dir 폴더를 만듦
    2. 행 번호 없이 parquet로 씀
    """
    out = paths()["processed_dir"]
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.parquet"
    df.to_parquet(p, index=False)
    return p
