"""시 매출을 행정동에 나누는 규칙을 공통 업종마다 배운다: 세세분류 무게와 유동인구 변환 (팀원이 음식점 매출로 만든 배분 틀과 같은 틀).

    conda activate 26bigcontest
    python code/allocation/learn_weights.py     (build_inputs.py 다음에. 업종을 나눠 동시에 돌림)

규칙은 settings.md allocation (learn, candidates, counterpart_regions). 모든 결과는 탐색적이다.

업종마다
  1) 시험 (시 하나 T를 남김): 나머지 7개 시에서 변환 설정을 고른다 — 시 V를 하나씩 더 남겨, 남은 6개 시의 1~14일로 무게를 배우고 V의 15~21일 오차를 잰다.
     오차 합이 가장 작은 후보를 고르고, 7개 시의 1~21일로 무게를 다시 배워 T의 22일~말일을 나눈다 (원래 방식과 같은 날 나누기)
  2) 강남·춘천에 쓸 규칙: 8개 시 모두에서 같은 방법으로 변환을 고르고, 8개 시의 모든 날로 무게를 배운다
  후보는 settings.md allocation.candidates (점포 수만, 점포 무게만, 요일 보정, 유동인구 변환 다섯 계열 × 시 세 벌). 유동인구 변환은 팀원이 음식점 2025년 자료로
  수원·안양·포천을 하나씩 빼고 고른 설정이라, 모든 업종의 시험에서 시험 시를 보고 고른 설정을 후보에서 뺀다 (allowed_candidates).
  시험에서는 고른 방식과 함께, 유동인구 변환 계열만 놓고 고른 방식(팀원의 "다른 시 검증만으로 고른 절차"와 같은 비교)도 낸다.

결과 (dataset/results/allocation/경기_학습/, git에 올리지 않는다)
  무게_세세분류.csv     업종 × 세세분류: 강남·춘천에 쓰는 무게(8개 시 모든 날로 배움), 경기 8개 시 점포 수
  고른_변환.csv         업종: 강남·춘천에 쓰는 변환과 후보마다의 검증 오차
  시험_선택.csv         업종 × 남긴 시: 고른 변환, 유동인구 변환 계열 가운데 고른 변환(flow_chosen)과 후보마다의 검증 오차
  시험_예측.parquet     업종 × 시 × 행정동 × 날(22일~말일): 실제와 방법마다의 나눈 값 (쓸 수 있는 후보, 고른 방식, 변환 계열 가운데 고른 방식)
  시험_WAPE.csv         업종 × 방법 × 범위(경기 8개 시, 강남 대응 지역, 춘천 대응 지역, 대응 지역 합): WAPE
  기간_오차.parquet      업종 × 시 × 행정동: 22일~말일 합계의 실제와 고른 방법의 나눈 값, log 비 (10 노트북의 배분 오차 추출에 씀)
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import exp_common as X  # noqa: E402
from exp_common import common  # noqa: E402
import dong_rule as rule  # noqa: E402

ALL_DAYS = 31
INPUT_DIR = "경기_학습_입력"
OUTPUT_DIR = "경기_학습"
CHOSEN = "고른 방식"
FLOW_CHOSEN = "변환 계열 가운데 고른 방식"


def load_inputs() -> dict:
    """
    경기 학습 재료 표 다섯 개를 읽음
    입력: 없음 (경기_학습_입력/ 폴더의 parquet, build_inputs.py가 만듦)
    출력: dict — sales 시 × 행정동 × 업종 × 날 매출(원), stores 시 × 행정동 × 업종 × 세세분류 점포 수,
      flow_month 시 × 행정동 × 달 월평균·연령 유동인구와 면적(m²), flow_hour 시 × 행정동 × 달 × 시각 유동인구,
      flow_weekday 시 × 행정동 × 달 × 요일 유동인구
    알고리즘
    1. 이름마다 경기_학습_입력/이름.parquet을 읽어 dict에 넣음
    """
    folder = X.out_dir(INPUT_DIR)
    return {name: pd.read_parquet(folder / f"{name}.parquet") for name in ("sales", "stores", "flow_month", "flow_hour", "flow_weekday")}


def make_blocks(inputs: dict, group: str, subtypes: list[str], cities: list[str], months: list[str], sex_age_columns: list[str]) -> dict:
    """
    업종 하나의 블록(시 × 달)을 allocation_core.pack·train이 읽는 모양으로 만듦
    입력: inputs 학습 재료 dict (load_inputs) / group 업종 코드(KSIC 소분류) / subtypes 세세분류 코드 목록 / cities 시 목록
      / months 달 목록 ('202507') / sex_age_columns 성·연령 8칸 열 이름 (settings.md allocation.sex_age_groups 순서)
    출력: dict {(시, 달): 블록} — 블록 = C 행정동 × 세세분류 점포 수, y 날 × 행정동 매출(원, 없으면 0), dates 그 달의 모든 날, dongs,
      st 행정동 표(flow_value 월평균 유동인구, area_m2 면적 m²), H 행정동 × 24시각 유동인구, age20_39·age20_59 (행정동 수,),
      sex_age 행정동 × 성·연령 8칸, ratio 날 × 행정동 요일 비 R
    알고리즘
    1. 시마다 행정동은 flow_month에 있는 그 시의 행정동 전부, 점포 수는 행정동 × 세세분류로 펼침 (없으면 0)
    2. 달마다 그 달 모든 날 × 행정동 매출 행렬을 만듦 (매출이 없는 칸은 0)
    3. 시각별 유동인구(행정동 × 24), 요일별 유동인구(요일 7 × 행정동), 월평균, 성·연령 8칸을 꺼내고 빈 값이 없는지 확인
    4. 요일 비 R은 dong_rule.weekday_ratio로 날마다 만듦
    """
    sales = inputs["sales"][inputs["sales"]["g"].eq(group)]
    stores = inputs["stores"][inputs["stores"]["g"].eq(group)]
    blocks = {}
    for city in cities:
        month_rows = inputs["flow_month"][inputs["flow_month"]["city"].eq(city)]
        dongs = sorted(month_rows["dong"].unique())
        store_counts = (stores[stores["city"].eq(city)].pivot_table(index="dong", columns="subtype", values="n", aggfunc="sum")
                        .reindex(index=dongs, columns=subtypes).fillna(0).to_numpy(float))
        for month in months:
            dates = pd.date_range(f"{month[:4]}-{month[4:]}-01", periods=pd.Period(month, "M").days_in_month, freq="D")
            in_month = sales[sales["city"].eq(city) & sales["date"].dt.strftime("%Y%m").eq(month)]
            actual = in_month.pivot_table(index="date", columns="dong", values="amt", aggfunc="sum").reindex(index=dates, columns=dongs).fillna(0.0)
            this_month = month_rows[month_rows["month"].eq(month)].set_index("dong").reindex(dongs)
            hourly = (inputs["flow_hour"][inputs["flow_hour"]["city"].eq(city) & inputs["flow_hour"]["month"].eq(month)]
                      .pivot(index="dong", columns="hour", values="population").reindex(index=dongs, columns=range(rule.N_HOURS)).to_numpy(float))
            weekday = (inputs["flow_weekday"][inputs["flow_weekday"]["city"].eq(city) & inputs["flow_weekday"]["month"].eq(month)]
                       .pivot(index="weekday", columns="dong", values="population").reindex(index=range(7), columns=dongs).to_numpy(float))
            flow_mean = this_month["flow_mean"].to_numpy(float)
            sex_age = this_month[sex_age_columns].to_numpy(float)
            assert np.isfinite(hourly).all() and np.isfinite(weekday).all() and np.isfinite(flow_mean).all() and np.isfinite(sex_age).all(), (city, month)
            blocks[(city, month)] = {
                "city": city, "month": month, "C": store_counts, "y": actual.to_numpy(float), "dates": actual.index, "dongs": np.array(dongs),
                "st": pd.DataFrame({"flow_value": flow_mean, "area_m2": this_month["area_m2"].to_numpy(float)}, index=dongs),
                "H": hourly, "age20_39": this_month["age_20_39"].to_numpy(float), "age20_59": this_month["age_20_59"].to_numpy(float),
                "sex_age": sex_age, "ratio": rule.weekday_ratio(weekday, flow_mean, actual.index.dayofweek.to_numpy()),
            }
    return blocks


def allowed_candidates(candidates: dict, group: str, target: str | None) -> dict:
    """
    시험 시에서 쓸 수 있는 방법 후보를 고름
    입력: candidates 후보 dict (settings.md allocation.candidates: 이름 → weights, family, parameters, tuned_industry, tuned_without)
      / group 업종 코드 (규칙이 업종에 따라 바뀌지 않아 쓰지 않음) / target 시험 시 이름 (None이면 강남·춘천에 쓸 규칙)
    출력: 후보 dict (같은 모양, 쓸 수 있는 것만)
    알고리즘
    1. target이 None이면 모든 후보
    2. 아니면 경기 자료로 고른 설정은 target을 통째로 빼고 고른 것(tuned_without = target)만 남김. 고른 설정이 아닌 후보(tuned_without 없음)는 모두 남김
       (설정을 고른 업종과 상관없이 모든 업종에 같은 규칙: 다른 업종이라도 시험 시의 유동인구를 본 설정은 쓰지 않음)
    """
    if target is None:
        return dict(candidates)
    return {name: spec for name, spec in candidates.items()
            if spec["tuned_without"] is None or spec["tuned_without"] == target}


def allocate(blocks: list[dict], coefficients: np.ndarray, spec: dict, first_day: int, last_day: int) -> pd.DataFrame:
    """
    블록마다 first_day~last_day일의 시 매출을 행정동에 나눔
    입력: blocks 블록 dict 목록 (시 × 달, make_blocks 모양) / coefficients 세세분류 무게 (세세분류 수,)
      / spec 후보 dict (settings.md allocation.candidates: family, parameters …) / first_day·last_day 나눌 날 범위(일)
    출력: 표 (행 = 시 × 행정동 × 날) — city, dong, date, actual 실제 매출(원), prediction 나눈 매출(원)
    알고리즘
    1. 블록마다 dong_rule.block_static으로 고정 정보를 만들고 그 날들의 요일 비 R과 요일 번호를 붙임
    2. dong_rule.daily_shares로 블록마다 날 × 행정동 몫을 냄
    3. 나눈 매출 = 몫 × 그 날 시 매출 (실제 행정동 매출의 합)
    4. 블록을 긴 표로 펴서 이어 붙임
    """
    pieces, shaped = [], []
    for block in blocks:
        days = (block["dates"].day >= first_day) & (block["dates"].day <= last_day)
        static = rule.block_static(block["city"], block["month"], block["C"], coefficients, block["st"]["flow_value"].to_numpy(),
                                   block["H"], block["st"]["area_m2"].to_numpy(), block["age20_39"], block["age20_59"], block["sex_age"],
                                   list(block["dongs"]))
        pieces.append((static, block["ratio"][days], block["dates"][days].dayofweek.to_numpy()))
        shaped.append((block, days))
    out = []
    for (block, days), shares in zip(shaped, rule.daily_shares(pieces, spec)):
        actual = block["y"][days]
        prediction = shares * actual.sum(axis=1, keepdims=True)
        n_days, n_dongs = actual.shape
        out.append(pd.DataFrame({"city": block["city"], "dong": np.tile(block["dongs"], n_days),
                                 "date": np.repeat(block["dates"][days], n_dongs), "actual": actual.ravel(), "prediction": prediction.ravel()}))
    return pd.concat(out, ignore_index=True)


def learn_industry(job: tuple) -> dict:
    """
    업종 하나의 시험(시 하나씩 남김)과 강남·춘천에 쓸 규칙을 배움
    입력: job (업종 코드 KSIC 소분류, 업종 이름) / settings.md allocation.learn·candidates와 경기_학습_입력/ 표를 직접 읽음
    출력: dict — weights 표(세세분류마다 강남·춘천에 쓸 무게, 경기 8개 시 점포 수), choices 표(남긴 시마다 고른 후보, 변환 계열 가운데 고른 후보, 후보별 검증 WAPE),
      test 표(시험 시 × 행정동 × 날(22일~말일) × 방법: actual·prediction 원), application dict(강남·춘천에 쓸 후보, 후보별 검증 WAPE),
      seconds 걸린 초
    알고리즘
    1. 설정과 재료를 읽고 업종의 세세분류 목록과 시 × 달 블록을 만듦
    2. 시험 시 T마다: T를 뺀 시들에서 choose로 후보를 고르고, T를 뺀 시들의 1~test_fit_last_day일로 무게를 배움
    3. T의 test_first_day일~말일을 쓸 수 있는 후보 모두와 고른 방식으로 나눔.
       쓸 수 있는 유동인구 변환 후보(tuned_without = T)가 있으면 그것들만 놓고 검증 WAPE로 고른 방식(FLOW_CHOSEN)도 나눔
    4. 강남·춘천 규칙: 모든 시에서 choose로 후보를 고르고, 모든 시의 모든 날로 무게를 배움
    5. 무게는 (뺀 시, 마지막 날)마다 한 번만 배워 다시 씀
    """
    group, industry_name = job
    started = time.time()
    cfg = common.load()
    learn = common.get(cfg, "allocation.learn")
    candidates = common.get(cfg, "allocation.candidates")
    sex_age_columns = list(common.get(cfg, "allocation.sex_age_groups"))
    cities = list(learn["cities"])
    months = [f"{learn['year']}{month:02d}" for month in common.get(cfg, "gyeonggi.period.main_months")]
    inputs = load_inputs()
    store_rows = inputs["stores"][inputs["stores"]["g"].eq(group)]
    subtypes = sorted(store_rows["subtype"].unique())
    n_subtypes = len(subtypes)
    blocks = make_blocks(inputs, group, subtypes, cities, months, sex_age_columns)
    trained = {}

    def coefficients_for(excluded: frozenset, last_day: int) -> np.ndarray:
        """
        뺀 시들과 마지막 날에 맞는 세세분류 무게를 냄 (한 번 배운 것은 다시 씀)
        입력: excluded 학습에서 뺄 시 이름 frozenset / last_day 배우는 마지막 날(일)
        출력: 세세분류 무게 배열 (세세분류 수,)
        알고리즘
        1. (excluded, last_day)가 trained에 없으면 excluded 밖 시들의 블록으로 dong_rule.train_coefficients를 부름
        2. trained에 저장하고 돌려줌
        """
        key = (excluded, last_day)
        if key not in trained:
            training = [block for (city, _), block in blocks.items() if city not in excluded]
            trained[key] = rule.train_coefficients(training, last_day, n_subtypes)
        return trained[key]

    def weights_of(spec: dict, learned: np.ndarray) -> np.ndarray:
        """
        후보가 쓰는 세세분류 무게를 냄
        입력: spec 후보 dict (weights = 'learned' 또는 'none') / learned 배운 세세분류 무게 (세세분류 수,)
        출력: 무게 배열 (세세분류 수,)
        알고리즘
        1. weights가 'learned'면 배운 무게, 아니면 모두 1 (점포 수만)
        """
        return learned if spec["weights"] == "learned" else np.ones(n_subtypes)

    def choose(excluded: frozenset, usable: dict) -> tuple[str, dict]:
        """
        excluded를 뺀 시들 안에서 시를 하나씩 남겨 검증 WAPE가 가장 작은 후보를 고름
        입력: excluded 뺄 시 frozenset (시험 시 하나, 또는 빈 것) / usable 쓸 수 있는 후보 dict (이름 → spec)
        출력: (고른 후보 이름, 후보 이름 → 검증 WAPE(비율) dict)
        알고리즘
        1. 남은 시 V마다 excluded와 V를 뺀 시들의 1~choice_fit_last_day일로 무게를 배움
        2. 후보마다 V의 choice_days 날들을 나누고 |나눈 값 − 실제| 합과 실제 합을 쌓음
        3. 후보마다 WAPE = 모든 V를 합친 오차 합 ÷ 실제 합
        4. WAPE가 가장 작은 후보를 고름
        """
        first, last = learn["choice_days"]
        errors = {name: [0.0, 0.0] for name in usable}
        for city in [city for city in cities if city not in excluded]:
            learned = coefficients_for(excluded | {city}, learn["choice_fit_last_day"])
            city_blocks = [block for (block_city, _), block in blocks.items() if block_city == city]
            for name, spec in usable.items():
                rows = allocate(city_blocks, weights_of(spec, learned), spec, first, last)
                errors[name][0] += float((rows["prediction"] - rows["actual"]).abs().sum())
                errors[name][1] += float(rows["actual"].sum())
        wapes = {name: absolute / actual for name, (absolute, actual) in errors.items()}
        return min(wapes, key=wapes.get), wapes

    test_rows, choice_rows = [], []
    for target in cities:
        usable = allowed_candidates(candidates, group, target)
        chosen, wapes = choose(frozenset({target}), usable)
        choice_rows.append({"g": group, "industry": industry_name, "target_city": target, "chosen": chosen,
                            "candidates": " / ".join(usable)} | {f"검증 WAPE: {k}": v for k, v in wapes.items()})
        flow_wapes = {name: value for name, value in wapes.items() if usable[name]["tuned_without"] is not None}
        flow_chosen = min(flow_wapes, key=flow_wapes.get) if flow_wapes else None
        choice_rows[-1]["flow_chosen"] = flow_chosen
        learned = coefficients_for(frozenset({target}), learn["test_fit_last_day"])
        target_blocks = [block for (city, _), block in blocks.items() if city == target]
        methods = usable | {CHOSEN: usable[chosen]} | ({FLOW_CHOSEN: usable[flow_chosen]} if flow_chosen else {})
        for name, spec in methods.items():
            rows = allocate(target_blocks, weights_of(spec, learned), spec, learn["test_first_day"], ALL_DAYS)
            test_rows.append(rows.assign(method=name))
    application_choice, application_wapes = choose(frozenset(), allowed_candidates(candidates, group, None))
    final_coefficients = coefficients_for(frozenset(), ALL_DAYS)
    stores_by_subtype = store_rows.groupby("subtype")["n"].sum().reindex(subtypes).fillna(0)
    weights = pd.DataFrame({"g": group, "industry": industry_name, "subtype": subtypes, "weight": final_coefficients,
                            "stores_gyeonggi": stores_by_subtype.to_numpy()})
    test = pd.concat(test_rows, ignore_index=True).assign(g=group, industry=industry_name)
    return {"weights": weights, "choices": pd.DataFrame(choice_rows), "test": test,
            "application": {"g": group, "industry": industry_name, "chosen": application_choice}
                           | {f"검증 WAPE: {k}": v for k, v in application_wapes.items()},
            "seconds": time.time() - started}


def wape_table(test: pd.DataFrame, counterparts: dict) -> pd.DataFrame:
    """
    업종 × 방법 × 범위의 WAPE 표를 만듦
    입력: test 시험 예측 표 (행 = 업종 × 시 × 행정동 × 날 × 방법: g, industry, method, city, dong, actual·prediction 원)
      / counterparts 대응 지역 dict (settings.md allocation.counterpart_regions)
    출력: 표 (업종 × 방법 × 범위) — g, industry, method, scope, rows(행 수), WAPE(비율)
    알고리즘
    1. 행마다 dong_rule.counterpart_scope로 대응 지역을 붙이고 대상(강남·춘천)을 떼어 냄
    2. 업종 × 방법마다 범위: 경기 8개 시 전체, 대상마다 대응 지역, 대응 지역 합
    3. 범위마다 WAPE = Σ|나눈 값 − 실제| ÷ Σ실제
    """
    test = test.copy()
    test["scope"] = [rule.counterpart_scope(city, dong, counterparts) for city, dong in zip(test["city"], test["dong"])]
    test["target"] = test["scope"].str.split(" 대응").str[0]
    rows = []
    for (group, industry, method), one in test.groupby(["g", "industry", "method"], sort=False):
        error = (one["prediction"] - one["actual"]).abs()
        scopes = {"경기 8개 시": one.index}
        for target, part in one[one["target"].notna()].groupby("target"):
            scopes[f"{target} 대응 지역"] = part.index
        scopes["대응 지역 합"] = one[one["target"].notna()].index
        for scope, index in scopes.items():
            rows.append({"g": group, "industry": industry, "method": method, "scope": scope, "rows": len(index),
                         "WAPE": rule.wape(error.loc[index], one.loc[index, "actual"])})
    return pd.DataFrame(rows)


def main():
    """
    공통 업종마다 배분 규칙을 동시에 배우고 결과 표를 저장함
    입력: 없음 (settings.md, code/team_tables/common_industries.csv, 경기_학습_입력/ 표)
    출력: 없음(파일 저장: 경기_학습/ 의 무게_세세분류.csv, 고른_변환.csv, 시험_선택.csv, 시험_예측.parquet, 시험_WAPE.csv, 기간_오차.parquet)
    알고리즘
    1. 공통 업종 표에서 modeling.downscaling_excluded_industries를 빼고 순서대로 업종 목록을 만듦
    2. 업종마다 learn_industry를 여러 프로세스로 돌림 (CPU 수 − 2개까지)
    3. 시험 예측을 모아 wape_table로 WAPE를 냄
    4. 고른 방식의 시험 예측(시험 기간의 날들)을 업종 × 시 × 행정동으로 더하고 log(실제 ÷ 나눈 값)를 냄 (둘 다 양수인 행만)
    5. 표들을 저장하고 고른 방식·변환 계열 가운데 고른 방식·비교 방법·점포 무게만의 WAPE(%)를 출력함
    """
    started = time.time()
    cfg = common.load()
    industries = pd.read_csv(X.HERE.parent / "team_tables" / "common_industries.csv", dtype=str)
    industries = industries[~industries["common_name"].isin(common.get(cfg, "modeling.downscaling_excluded_industries"))]
    jobs = list(industries.sort_values("order", key=lambda order: order.astype(int))[["ksic_group", "common_name"]].itertuples(index=False, name=None))
    with ProcessPoolExecutor(max_workers=min(len(jobs), max(1, (os.cpu_count() or 2) - 2))) as pool:
        results = list(pool.map(learn_industry, jobs))
    for result in results:
        print(f"  {result['application']['industry']}: {result['seconds']:.0f}초, 강남·춘천에 쓸 변환 = {result['application']['chosen']}")
    out = X.out_dir(OUTPUT_DIR)
    test = pd.concat([result["test"] for result in results], ignore_index=True)
    counterparts = common.get(cfg, "allocation.counterpart_regions")
    wapes = wape_table(test, counterparts)
    chosen = test[test["method"].eq(CHOSEN)]
    period = chosen.groupby(["g", "industry", "city", "dong"], as_index=False)[["actual", "prediction"]].sum()
    period = period[(period["actual"] > 0) & (period["prediction"] > 0)]
    period["log_ratio"] = np.log(period["actual"] / period["prediction"])
    pd.concat([result["weights"] for result in results], ignore_index=True).to_csv(out / "무게_세세분류.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([result["application"] for result in results]).to_csv(out / "고른_변환.csv", index=False, encoding="utf-8-sig")
    pd.concat([result["choices"] for result in results], ignore_index=True).to_csv(out / "시험_선택.csv", index=False, encoding="utf-8-sig")
    test.to_parquet(out / "시험_예측.parquet", index=False)
    wapes.to_csv(out / "시험_WAPE.csv", index=False, encoding="utf-8-sig")
    period.to_parquet(out / "기간_오차.parquet", index=False)
    summary = wapes[wapes["method"].isin([CHOSEN, FLOW_CHOSEN, common.get(cfg, "allocation.reference_method"), "점포 무게만"])]
    print(summary.pivot_table(index=["industry", "scope"], columns="method", values="WAPE").mul(100).round(1).to_string())
    print(f"모두 {time.time() - started:.0f}초 |", common.rel(out))


if __name__ == "__main__":
    main()
