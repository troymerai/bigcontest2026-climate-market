"""공통 도구: 설정 읽기와 검사, 파일 위치, 전처리 결과 읽기, 분석 결과 저장.

이 프로젝트의 파이썬 파일은 네 개입니다.
- common.py     (이 파일) 설정(settings.md)을 읽고 검사하며, 파일을 읽고 저장하는 도구
- preprocess.py 공식 데이터셋(dataset/raw)을 분석 입력(dataset/processed)으로 바꾸는 전처리 전부
- analysis.py   분석 노트북(notebooks/01~14, 5단계 판)이 부르는 분석 함수
- modeling.py   팀 모델링(노트북 08·09·11): 팀 공유 표로 모델을 비교하는 함수 (팀의 R 코드를 옮긴 것)
(따로 돌리는 스크립트 폴더: team_tables/ 팀 공유 표, allocation/ 상권 배분 가중치 α, pair_region/ 짝 지역 재학습,
 allocation_retest/ 상권 배분 다시 실험)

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
    return {"use": "used", "kind": kind, "enum": enum, "optional": optional}


def _r(kind="value", optional=False):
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
    # 상권: 2026-10-05 팀 결정으로 밀집 중심(greedy_cluster) 하나. 연결 상권(D)·L1·A·CNN 키는 뺐다 (팀 내부 작업 기록 market_greedy_main_2026-10-05)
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
    "classification.label_ratio": _u(), "classification.label_reference": _u(["m1_normal_days_full_period"]),
    "classification.retransform": _u(["duan_smearing"]), "classification.model": _u(["logistic"]),
    "classification.metric": _u(["average_precision"]), "classification.unit": _u(["industry_age"]), "classification.interactions": _u(),
    "classification.label_alt": _u(kind=MAP),
    "hypotheses.registry": _r(), "hypotheses.multiple_testing": _u(kind=MAP), "hypotheses.min_active_days": _u(),
    "hypotheses.require_same_sign": _u([True]), "hypotheses.require_cv_improvement": _u([True]), "hypotheses.subsets": _u(kind=MAP), "hypotheses.n11": _u(kind=MAP),
    "subway.stations": _u(kind=MAP), "subway.lines": _u(kind=MAP),
    "warnings.target": _u(kind=MAP), "warnings.types": _u(),
    "market_area.main_snapshot": _u(), "market_area.allocation": _u(["store_count_within_bundle", "store_and_flow_alpha"]),
    "market_area.no_store_card_industries": _u(), "market_area.split_bundles": _u(kind=MAP), "market_area.vulnerability": _u(kind=MAP),
    "market_area.amount_range": _u(kind=MAP), "market_area.scenarios": _u(kind=MAP),
    "flow.table": _u(["flow_age_pop"]), "flow.dedup": _u(["drop_exact_duplicate_rows"]), "flow.overlay": _u(["point_in_market"]), "flow.age_correction": _u(["card_by_bundle_times_flow_ratio"]),
    "ksic.version": _r(), "ksic.source": _r(), "ksic.groups": _u(kind=MAP), "ksic.analysis_groups": _u(), "ksic.v10_to_v11": _u(kind=MAP),
    # 경기 자료 (공식 데이터셋 12·13). 5단계 판에서 settings_11_경기.md를 합친 것
    "gyeonggi.period.main_months": _u(), "gyeonggi.period.main_years": _u(), "gyeonggi.period.supplementary": _r(),
    "gyeonggi.period.holdout": _u(kind=MAP),
    "gyeonggi.cities.main": _u(), "gyeonggi.cities.excluded_main": _r(MAP), "gyeonggi.cities.partial": _r(), "gyeonggi.cities.sgg_codes": _u(kind=MAP),
    "gyeonggi.codes.hour": _u(kind=MAP), "gyeonggi.codes.hour_length": _r(MAP), "gyeonggi.codes.age": _r(MAP), "gyeonggi.codes.day": _r(MAP),
    "gyeonggi.codes.sex": _r(MAP), "gyeonggi.codes.age_groups": _u(kind=MAP), "gyeonggi.codes.age_excluded": _u(),
    "gyeonggi.step5.day_terms": _u(kind=MAP), "gyeonggi.industry.map_to_ksic": _r(), "gyeonggi.industry.exclude": _u(kind=MAP),
    "gyeonggi.stations": _u(kind=MAP), "gyeonggi.calendar.holidays": _u(kind=MAP), "gyeonggi.calendar.chuseok_break": _u(kind=MAP),
    "gyeonggi.calendar.chuseok_core": _u(kind=MAP), "gyeonggi.slots": _u(kind=MAP), "gyeonggi.cases": _u(kind=MAP),
    "gyeonggi.subsets": _u(kind=MAP), "gyeonggi.slots_n4": _u(kind=MAP), "gyeonggi.warnings_until": _u(),
    # 웹페이지 (14 노트북). 2026-10-01 웹 페이지 개편에서 추가
    "web.model_id": _u(), "web.classifier_id": _u(), "web.performance_id": _u(), "web.preset_order": _u(), "web.record_presets": _u(kind=MAP),
    "web.direct.temp_grid": _u(kind=MAP), "web.direct.base_temp": _u(["model_heat_reference"]), "web.direct.unit": _u(["industry_age"]),
    "web.direct.weights": _u(["preset"]), "web.direct.rain_grid_mmh": _u(), "web.direct.rain_to_terms": _u(kind=MAP),
    "web.direct.rain_rare_mmh": _u(), "web.direct.curve_heat_term": _u(["curve_only"]), "web.direct.curve_grid": _u(kind=MAP),
    "web.date_view.normal": _u(kind=MAP), "web.date_view.color_quantile": _u(), "web.date_view.temp_delta": _u(kind=MAP),
    "web.date_view.play_ms": _u(), "web.date_view.play_speeds": _u(kind=MAP), "web.date_view.play_spans": _u(),
    "web.dong.simplify_m": _u(), "web.response_cards": _u(), "web.dummy": _u(kind=MAP),
    "web.market_names": _u(kind=MAP), "web.stations.merge_same_name_m": _u(),
    # 팀 모델링 (노트북 08·09·11, code/modeling.py). 2026-10-11 팀의 R 코드를 옮기면서 추가
    "modeling.table": _u(), "modeling.team_results_dir": _u(), "modeling.team_holdout_reference": _u(),
    "modeling.target": _u(["log1p_amount"]),
    "modeling.trend_origin": _u(kind=MAP), "modeling.inputs.categorical": _u(), "modeling.inputs.binary": _u(),
    "modeling.inputs.binary_with_chuseok_days": _u(), "modeling.inputs.calendar_continuous": _u(),
    "modeling.inputs.weather_continuous": _u(), "modeling.scaling": _u(["zscore_train_only"]),
    "modeling.cv.n_folds": _u(), "modeling.cv.seed": _u(), "modeling.cv.unit": _u(["date"]),
    "modeling.cv.rng": _u(["r_mersenne_twister_runif"]), "modeling.cv.strata": _u(kind=MAP),
    "modeling.xgboost.n_rounds": _u(), "modeling.xgboost.params": _u(kind=MAP),
    "modeling.lightgbm.n_rounds": _u(), "modeling.lightgbm.params": _u(kind=MAP),
    "modeling.n_threads": _u(), "modeling.wape_goal": _u(), "modeling.holdout_dataset": _u(), "modeling.scenarios": _u(),
    "modeling.scenario_support.temp_window": _u(), "modeling.scenario_support.rain_log_window": _u(),
    "modeling.scenario_support.min_days": _u(), "modeling.scenario_support.min_weeks": _u(),
    # 상권 배분 가중치 α (code/allocation/, 13·14 노트북). 2026-10-11에 experiments/의 실험 설정을 합침
    "allocation_alpha.gyeonggi_validation": _u(kind=MAP), "allocation_alpha.alpha": _u(kind=MAP),
    "allocation_alpha.flow_share": _u(kind=MAP), "allocation_alpha.gangnam_chuncheon": _u(kind=MAP),
    "allocation_alpha.unit_share": _u(["sales_weighted_period_mean"]),
    "allocation_alpha.bundles_without_alpha": _u(["store_share_only"]),
    # 짝 지역 재학습 (code/pair_region/). 2026-10-11 랩미팅 뒤 추가. 노트북은 읽지 않는다
    "pair_region.targets": _u(), "pair_region.gyeonggi_years": _u(),
    "pair_region.candidates.extra_cities": _u(kind=MAP), "pair_region.candidates.excluded_cities": _r(MAP),
    "pair_region.candidates.max_station_km": _u(), "pair_region.candidates.max_missing_hour_share": _u(),
    "pair_region.candidates.units": _u(), "pair_region.candidates.require_all_industries": _u([True]),
    "pair_region.split.test_share": _u(), "pair_region.split.n_folds": _u(), "pair_region.split.seed": _u(),
    "pair_region.split.strata": _u([["month"]]),
    "pair_region.search.top_singles": _u(), "pair_region.search.max_partners": _u(), "pair_region.search.min_gain_in_se": _u(),
    "pair_region.search.no_overlap": _u([True]), "pair_region.search.recheck_fold_seeds": _u(),
    "pair_region.search.noise_seeds": _u(),
    "pair_region.tuning.n_trials": _u(), "pair_region.tuning.seed": _u(), "pair_region.tuning.n_threads": _u(),
    "pair_region.tuning.n_trees": _u(kind=MAP), "pair_region.tuning.fixed": _u(kind=MAP), "pair_region.tuning.space": _u(kind=MAP),
    "pair_region.industry_sets": _u(kind=MAP),
    # 상권 배분 다시 실험 (code/allocation_retest/). 2026-10-12 추가. 노트북은 읽지 않는다
    "allocation_retest.day_types": _u(kind=MAP), "allocation_retest.age_groups": _u(),
    "allocation_retest.extreme.percentile": _u(), "allocation_retest.extreme.min_days": _u(),
    "allocation_retest.extra_industry_sets": _u(kind=MAP),
    "allocation_retest.pair_regions.extended_top": _u(), "allocation_retest.pair_regions.eval_year": _u(),
    "allocation_retest.store_weights.big_store_names": _u(kind=MAP), "allocation_retest.store_weights.building_size_bins": _u(),
    "allocation_retest.store_weights.min_stores_per_kind": _u(),
    "allocation_retest.store_weights.fit": _u(["nonnegative_least_squares"]), "allocation_retest.store_weights.min_weight_ratio": _u(),
}
_PATS = [(p.split("."), s) for p, s in SCHEMA.items()]


class ConfigError(ValueError):
    """설정 파일이 코드가 아는 형태와 다르다."""


def _match(pat: list[str], parts: list[str]) -> bool:
    return len(pat) == len(parts) and all(a == "*" or a == b for a, b in zip(pat, parts))


def spec(dotted: str) -> dict | None:
    """키의 검사 규칙 (코드가 모르는 키면 None)."""
    parts = dotted.split(".")
    return next((s for p, s in _PATS if _match(p, parts)), None)


def _is_prefix(parts: list[str]) -> bool:
    return any(len(p) > len(parts) and _match(p[:len(parts)], parts) for p, _ in _PATS)


def validate(cfg: dict, where: str = "settings.md 메인 설정"):
    """모르는 키, 빠진 키, 허용하지 않는 값을 모두 모아 ConfigError로 알린다."""
    errors = []

    def walk(node, parts):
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
    """settings.md의 ```yaml 블록을 읽는다: (메인 설정, 민감도 목록). 블록이 정확히 2개(메인 1, 민감도 1)가 아니면 ConfigError."""
    text = SETTINGS_PATH.read_text(encoding="utf-8")
    docs = [yaml.safe_load(b) for b in re.findall(r"^```yaml[ \t]*\n(.*?)^```", text, flags=re.S | re.M)]
    sens = [d for d in docs if isinstance(d, dict) and set(d) == {SENS_KEY}]
    main = [d for d in docs if not (isinstance(d, dict) and set(d) == {SENS_KEY})]
    if len(docs) != 2 or len(main) != 1 or len(sens) != 1 or not isinstance(main[0], dict):
        raise ConfigError(f"settings.md에는 yaml 블록이 2개(메인 설정 1, 최상위 키가 '{SENS_KEY}'인 민감도 목록 1) 있어야 한다: "
                          f"지금 {len(docs)}개 (메인 {len(main)}, 민감도 {len(sens)})")
    return main[0], sens[0]


def paths() -> dict:
    """settings.md 메인 설정의 paths를 프로젝트 폴더 기준 절대 경로로 바꿔 돌려준다.
    dataset_dir = 공식 데이터셋 원자료(dataset/raw), processed_dir = 전처리 결과, results_dir = 분석 결과, web_dir = 웹페이지."""
    base = _blocks()[0]
    validate(base)
    p = get(base, "paths")
    ds = (REPO / p["dataset_dir"]).resolve()                  # 공식 데이터셋 원자료 폴더 (settings.md paths.dataset_dir, 읽기만 한다)
    return {"dataset_dir": ds, "processed_dir": REPO / p["processed_dir"], "results_dir": REPO / p["results_dir"],
            "web_dir": REPO / p["web_dir"], "raw": {k: ds / v for k, v in p["raw"].items()}}


def set_path(d: dict, dotted: str, value):
    """이미 있는 키의 값만 바꾼다 (새 키를 만들지 않는다)."""
    parts = dotted.split(".")
    cur = d
    for p in parts[:-1]:
        cur = cur[p]
    if parts[-1] not in cur:
        raise ConfigError(f"{dotted}: 설정에 없는 키는 바꿀 수 없다")
    cur[parts[-1]] = copy.deepcopy(value)


def get(cfg: dict, dotted: str):
    """설정 값. 키가 없으면 KeyError (기본값으로 넘어가지 않는다). 값이 null이면 None."""
    v = _node(cfg, dotted.split("."), missing=KeyError)
    if v is KeyError:
        raise KeyError(f"설정에 {dotted} 가 없다")
    return v


def load(overrides: dict | None = None, name: str | None = None) -> dict:
    """메인 분석 설정(settings.md 메인 블록)에 덮어쓰기를 적용한 설정 사전. 덮어쓰기는 코드가 읽는 기존 키만 바꿀 수 있다."""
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
    """민감도 분석 목록 {이름: {item, label, overrides}} (settings.md 민감도 블록 순서 그대로). 형식이 다르면 ConfigError."""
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
    """민감도 분석 설정 하나: 메인 설정에 그 설정의 overrides만 적용한다."""
    s = sensitivity()[name]
    cfg = load(overrides=s["overrides"], name=name)
    cfg["_item"], cfg["_label"] = s["item"], s["label"]
    return cfg


def applied(cfg: dict) -> dict:
    """실제 적용된 설정 값 (내부 표시 키 제외)."""
    return {k: copy.deepcopy(v) for k, v in cfg.items() if not str(k).startswith("_")}


def dump_applied(cfg: dict, path: Path):
    """실제 적용된 설정을 yaml로 저장한다 (결과 폴더의 applied_config.yaml). 어떤 설정으로 계산했는지 남기는 기록이다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    head = f"# 실제 적용된 설정: {cfg['_name']}\n# 덮어쓴 키: {cfg['_overrides'] or '없음 (settings.md 메인 설정 그대로)'}\n"
    path.write_text(head + yaml.safe_dump(applied(cfg), allow_unicode=True, sort_keys=False, width=200), encoding="utf-8")


MODEL_ROLES = ("main", "secondary", "control")   # 모형에 이상기상 항으로 들어가고 '평상시 날'을 정하는 역할 (hypothesis는 가설 검정에만)


def model_events(cfg: dict) -> dict:
    """모형의 이상기상 항이자 '평상시 날'을 정하는 이상기상 (role이 main·secondary·control): 폭염, 강수일, 강한 비, 고습도, 한파."""
    return {name: ev for name, ev in get(cfg, "weather.episode.events").items() if ev.get("role") in MODEL_ROLES}


def excluded_industries(cfg: dict) -> list[str]:
    """분석 제외 카드 업종 (사유별 사전을 펼친 목록)."""
    return [x for v in get(cfg, "card.excluded_industries").values() for x in v]


# ==============================================================================================================
# 파일 읽기와 저장
#   processed(name)        전처리 결과 dataset/processed/<name>.parquet (preprocess.py가 만든다)
#   require_processed      노트북 첫 셀에서, 필요한 전처리 결과가 있는지 확인한다
#   result_path, save_result  분석 결과 dataset/results/<노트북 폴더>/<파일>
# ==============================================================================================================
def _missing_message(missing: list[str]) -> str:
    files = ", ".join(f"{n}.parquet" for n in missing)
    return (f"dataset/processed/에 {files} 가 없습니다. 먼저 전처리를 실행하세요: "
            f"code 폴더에서 `python preprocess.py` (README.md의 실행 순서 참고)")


def require_processed(names: list[str]):
    """필요한 전처리 결과가 dataset/processed/에 있는지 확인한다. 없으면 전처리를 먼저 돌리라는 오류."""
    d = paths()["processed_dir"]
    missing = [n for n in names if not (d / f"{n}.parquet").exists()]
    if missing:
        raise FileNotFoundError(_missing_message(missing))
    print("전처리 결과 확인:", ", ".join(f"{n}.parquet" for n in names))


@lru_cache(maxsize=None)
def processed(name: str) -> pd.DataFrame:
    """dataset/processed/<name>.parquet (같은 실행 안에서는 한 번만 읽는다)"""
    p = paths()["processed_dir"] / f"{name}.parquet"
    if not p.exists():
        raise FileNotFoundError(_missing_message([name]))
    return pd.read_parquet(p)


def rel(p) -> str:
    """프로젝트 폴더 기준 상대 경로 (출력용)."""
    p = Path(p).resolve()
    return p.relative_to(REPO.resolve()).as_posix() if p.is_relative_to(REPO.resolve()) else str(p)


def result_path(rel: str) -> Path:
    """분석 결과 파일 경로 dataset/results/<rel> (폴더를 만든다)."""
    p = paths()["results_dir"] / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save_result(obj, rel: str) -> Path:
    """분석 결과 저장: 표는 csv(utf-8-sig, 엑셀에서 한글이 깨지지 않음), 사전은 json."""
    p = result_path(rel)
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(p, index=False, encoding="utf-8-sig")
    else:
        p.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return p


def same_frame(a: pd.DataFrame, b: pd.DataFrame, rtol: float = 0.0) -> dict:
    """두 표를 행 순서 그대로 칸 단위로 비교한다. 숫자는 상대 오차 rtol까지 같다고 보고, 글자는 완전히 같아야 한다.
    반환: 행 수, 열 같음, 열별 다른 칸 수, 같음."""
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
    """zip 안 파일 이름을 한글이 깨지지 않게 돌려준다. UTF-8 표시(0x800)가 없으면 CP949로 다시 읽는다."""
    if info.flag_bits & 0x800:
        return info.filename
    try:
        return info.filename.encode("cp437").decode("cp949")
    except UnicodeError:
        return info.filename


def zip_files(zf: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    """{한글 이름: ZipInfo}. 폴더는 뺀다."""
    return {zip_name(i): i for i in zf.infolist() if not i.is_dir()}


def save(df: pd.DataFrame, name: str) -> Path:
    """전처리 결과를 dataset/processed/<name>.parquet 로 저장한다."""
    out = paths()["processed_dir"]
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.parquet"
    df.to_parquet(p, index=False)
    return p
