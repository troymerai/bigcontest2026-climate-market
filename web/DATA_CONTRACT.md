# data.js 데이터 계약

웹페이지(`index.html`, `app.js`)가 읽는 데이터 파일 `data/data.js`의 형식입니다. 팀원이 모형이나 상권 경계를 바꿀 때 이 문서의 형식대로 채우면 화면 코드를 고치지 않아도 됩니다.

- 파일: `data/data.js`, 내용은 `window.WEB_DATA = {JSON};` 한 줄입니다(파일을 브라우저로 바로 열어도 읽히도록 스크립트로 씀).
- 만드는 곳: `notebooks/13_웹페이지_데이터_만들기.ipynb`(5단계 판)가 `code/analysis.py`의 `web_extra`(새 계산)와 `web_data`(모으기)를 불러 만듭니다.
  **`data.js`를 손으로 고치지 않습니다.** 코드를 고치고 13 노트북을 다시 돌립니다.
- 정의값: `settings.md`에 있습니다. 웹페이지 값은 `web` 절(모형 이름, 2026년 기록 프리셋 `record_presets`, 직접 조정 `direct`: 기온 격자·강수 격자·강수 격자와 모형 항 대응 규칙·기준 기온·계산 단위·가중·곡선 격자, 날짜로 보기 `date_view`, 행정동 경계 단순화, 대응 카드 파일, 더미 모양)입니다.
- 공통 규칙
  - 빈 값(결측, 추정 불가)은 `null`입니다. `NaN`·`Infinity`는 쓰지 않습니다(13 노트북이 점검).
  - 비율·효과는 %(예: −3.8은 −3.8%), 구간은 95%(`market_area.amount_range.effect_ci`)입니다.
  - 금액은 키 이름에 `_manwon`이 있거나 아래 표에 "만 원"이라고 적은 것만 만 원, 나머지 금액 열은 원입니다.
  - **금액 단위는 아직 확인되지 않았습니다.** 신한카드 데이터 레이아웃 문서(`2026빅콘테스트_신한카드_데이터_레이아웃_안_20260903.xlsx`)의 `TS_AT`(결제금액 합계)에 단위가 적혀 있지 않아, 원으로 가정했습니다.
  - 지역 = `regions`(강남, 춘천). 날 = `days`(2025-07-01 ~ 2025-12-31, 184일).
  - 업종 묶음(`groups`의 id) = KSIC 11차 소분류 코드(예: `561`), 종합 소매업만 `471-편의점`·`471-슈퍼·할인점`·`471-기타`, 상권 추정에서 뺀 7개 업종은 `상권 추정 제외 업종` 한 묶음. 직접 조정 표·곡선에는 분석 업종 모두를 뜻하는 `전체`도 있습니다.
  - 단위 id: 상권 = `지역_시점_번호`(예: `강남_202510_094`), 행정동 = `지역_dong_행정동코드8자리`(예: `강남_dong_11680510`).

## 모형 이름 (model_id)

- 화면 필드마다 `meta.fields`에 model_id가 있습니다. 화면 위쪽에 보이고, 탭 5의 "모형 이름과 더미 사용 현황" 표에 모입니다.
- 지금 값: 효과를 내는 팀 모형(업종별 HGAM, 12 노트북 5-1절)의 결과 = `settings.md web.model_id`(`team_hgam_v1`. 2026-10-13~10-22는 `team_linear_v1`, 그전에는 M3의 `m3_v1`),
  예측 성능 비교 표(09·10 노트북의 팀 모델링) = `web.performance_id`(`team_modeling_v1`).
- 값을 얻지 못해 더미로 채운 필드는 `"dummy"`입니다(`analysis.make_dummy_direct`, `make_dummy_curves`). 그 필드를 쓰는 화면에 "더미 데이터 — 실제 결과 아님" 배너가 뜨고, 배너에 마우스를 올리면 더미 필드 이름이 보입니다.
- 다른 모형 결과로 표를 채우면 `web.model_id`(또는 해당 필드의 model_id)를 그 모형 이름으로 바꿉니다.
- **95% 구간** (2026-10-23부터): 프리셋(`filter_effects`, 상권·행정동 `vulnerability`·`amounts`·`bundle_rates`, `region_box`)과 곡선 표(`curves.band`, `curves.summ`)의 `lo`·`hi`는 08 노트북의 주 단위 블록 부트스트랩 추출값에서 냅니다. 직접 조정(`direct`)에는 구간이 없습니다.
- **팀 모형에 없는 값은 키가 없습니다**: 고습도일(`humid`) 효과는 줄이 없고, 팀 모형의 분석 업종 13개에 없는 업종 묶음 10개(452·453·473·475·551·752·861·902·952·969)와 `상권 추정 제외 업종`은
  효과가 없어 `filter_effects`·`direct`·`curves`에 키가 없습니다. 모든 연령대의 효과는 같은 값입니다.
  화면은 구간이 `null`이면 구간을 보여 주지 않고(`app.js`의 `HAS_CI`), 키가 없는 묶음은 "추정 불가"로 둡니다.

## 최상위 키

| 키 | 뜻 | 형식·단위 | 만드는 코드 | model_id |
|---|---|---|---|---|
| `meta` | 기간, 시점, 단위, 이벤트 이름, 시나리오 순서, 금액 폭, 기준값, 제외 업종 비중, 필드별 model_id 등 | 사전. 아래 "meta" 절 | `analysis.web_data` | 필드마다 `meta.fields` |
| `days` | 분석 날짜 | 문자열 184개 `YYYY-MM-DD` | `web_data` (달력) | — |
| `regions` | 지역 | `["강남", "춘천"]` | `web_data` (`weather.stations`) | — |
| `bounds` | 지역 경계 상자 | `{지역: [서, 남, 동, 북]}` 경위도 | `web_data` (08 행정동 경계 합침) | — |
| `ages` | 연령대 | `["20대", …, "60대 이상"]` | `web_data` | — |
| `groups` | 웹 업종 묶음 | `[{id, name, market}]`, market = 상권 배분 묶음인지 | `web_group_names` | — |
| `weather` | 날마다 날씨 | `{지역: {tmax[℃], rain_mm[mm, 일강수량], rain1h[mm/h, 1시간 최대 강수량], heat, rain, rain_strong, humid, normal, is_offday}}`, 각 184개(0/1 또는 수) | `web_data` ← 02 노트북 `weather_daily.csv` | — |
| `region_daily` | 지역 날마다 실제 매출 | `{지역: {"묶음|연령": [184개 만 원 정수]}}`, 묶음·연령에 `전체` 포함 | `web_data` ← 카드 데이터1 | 실제 값 |
| `region_lines` | 지역 매출선 | `{지역: {amount, fit, cf}}` 각 184개 만 원. fit = 팀 모형 적합값 합(분석 업종 13개. 그 밖 업종은 실제 매출을 더함), cf = 이상기상이 없었다면(폭염일의 기온 → 기준 기온, 강수일의 일강수량 → 0mm) | 12 노트북 `region_daily.csv` | `meta.fields` region_fit |
| `filter_effects` | 지역 효과 | `[{region, group, age, event, effect, lo, hi}]` %. group의 `전체` = 효과가 있는 묶음을 지역 매출로 가중 평균. `lo`·`hi` = 95% 구간(부트스트랩) | 12 노트북 `filter_effects.csv` | filter_effects |
| `region_geo` | 지역 경계선 | GeoJSON FeatureCollection (EPSG:4326), properties.region | `web_data` | — |
| `region_box` | 지역 전체 시나리오 | `{지역: {시나리오: {daily_manwon, covered_share_pct, effect, lo, hi, change_day_manwon, change_day_lo_manwon, change_day_hi_manwon, n_event_days}}}`. daily_manwon = 효과가 있는 묶음의 하루 평균 실제 매출, covered_share_pct = 그 매출 ÷ 지역 분석 업종 매출(%) | `web_data` | presets |
| `stores` | 점포 좌표 (확인용 점) | `{지역: {lon, lat}}` 경위도 × 100000 정수 | `web_data` ← 상가정보 main_snapshot | — |
| `stations` | 지하철·철도역 (모든 지도, 2026-10-03) | `{지역: [{name, lon, lat, n}]}`. 이름이 같고 `web.stations.merge_same_name_m` 안인 점을 합친 평균 위치, n = 합친 점 수. 강남·춘천만 | `web_stations` ← 공식 데이터셋 15 (OpenStreetMap 2025-12-31) | — |
| `market_sets` | 상권 묶음 | `{"main": 상권 묶음}` (2026-10-05부터 밀집 중심 하나. 키 모양은 정의가 여럿이던 때와 같음). 아래 "상권 묶음" 절 | `_web_market_set`, `unit_bundle_rates` | presets |
| `default_set` | 화면에 쓰는 정의 | `"main"` (= settings.md `market_area.method` = `greedy_cluster`) | `web_data` | — |
| `dong_set` | 행정동 층 | 상권 묶음과 같은 모양(아래), 단 `stores_t`·`store_counts` 없음, properties에 `name` | `dong_units` → 11 노트북과 같은 함수 → `_web_market_set` | presets |
| `direct` | 직접 조정 표 (탭 1·2) | 아래 "직접 조정 표" 절 | `web_direct_refs`, `team_curve_log_ratios`, `team_direct_tables` → `_web_direct` | direct |
| `curves` | 지역 × 업종 묶음의 기온 반응과 강수 단계의 값 (탭 3·4) | 아래 "곡선 표" 절 | `team_curve_tables` → `_web_direct` | curves |
| `response_cards` | 대응 카드 문구 | `[{industry_group, title, text, status}]`, status = `placeholder`면 화면에 "문구 작성 전". `draft_14` = 14 노트북 결과로 만든 초안(text는 HTML, 줄바꿈 `<br>`) | `read_response_cards` ← `response_cards.csv` | — |
| `tests` | 가설 검정: 효과 크기와 95% 구간 (탭 5의 4절) | `[{자료, 경기 검정, 검정, 지역, 가설 항, 넣은 방법, 읽는 기준, 종류, 방향(요구), 효과(%), 효과 95% 하한(%), 효과 95% 상한(%), p, 공통 효과(%)}]`. 자료 = 대회·경기. 이질성 검정은 효과가 `null`이고 공통 효과가 있음. 판정 열은 없음(2026-10-13) | `web_data` ← 05·06 노트북 `tests.csv` | — |
| `model_scores` | 예측 성능: 다섯 모델 비교 (탭 3·5) | `[{data, model, is_baseline, source, from_team_r, wape, log_mae, r2_log, wape_event}]`. 한 줄 = 자료(강남·춘천, 경기) × 모델. wape·wape_event는 %. HGAM은 팀원이 R로 돌린 값(`from_team_r` = true) | `modeling.web_tables` ← 09 노트북 `model_summary.csv` | cv |
| `weather_contribution` | 날씨를 빼고 다시 학습한 비교 (탭 5) | `[{data, model, is_baseline, source, from_team_r, wape, wape_without, contribution_pp, contribution_event_pp}]`. 날씨 기여(%p) = 날씨 뺀 WAPE − 넣은 WAPE | `modeling.web_tables` ← 10 노트북 `weather_contribution.csv` | cv |
| `holdout_scores` | 경기 떼어 둔 해 성능 (탭 3·5) | `[{data, model, is_baseline, wape_cv, wape_holdout, change_pp, log_mae_cv, log_mae_holdout, bias_holdout}]`. 한 줄 = 모델. wape·bias는 %, cv = 09 노트북의 교차검증(보간) | `modeling.web_tables` ← 10 노트북 `holdout_vs_cv.csv` | cv |
| `modeling_meta` | 위 세 표의 설명에 쓰는 설정값 | `{datasets, n_folds, wape_goal(%), holdout_dataset, holdout_train_years, holdout_test_years}` | `modeling.web_tables` (`settings.md` `modeling`, `gyeonggi.period.holdout`) | — |

2026-10-11 전에는 `metrics`·`n11`(09 노트북의 M0~M3 블록 교차검증)과 `sens_tests`·`sens_effects`·`sens_metrics`(10 노트북의 정의값 민감도)가 있었습니다. 09·10 노트북을 팀 모델링으로 바꾸면서 위 네 키로 바꿨습니다.

### meta

- `period`, `snapshot`(상가정보 시점 `YYYYMM`), `n_days`, `unit`("만 원"), `amount_unit_note`(금액 단위 미확인 문구)
- `event_kr`: 이벤트·시나리오 한글 이름. `scenarios`: 시나리오 이름 목록, `preset_order`: 화면 순서(`web.preset_order`)
- `vulnerability_events`, `grades`(5): 등급은 지역 안 5분위
- `per_store_band`: 점포당 매출 변동 폭 [하한 배, 상한 배], `t_ref`: 프리셋 폭염 효과의 기준 기온(7~8월 폭염이 아닌 날 중앙값)
- `excluded_share_pct`: 짝이 되는 점포가 없는 7개 업종의 지역 매출 비중(%), `dong_alloc_pct`: 행정동 추정 매출 합 ÷ 지역 분석 업종 매출(%),
  `dong_nostore_share_pct`: 지역에 점포가 없는 묶음의 매출 비중(%)
- `min_stores`, `market_method`, `greedy`: 상권 정의(밀집 중심)의 설정값 (`settings.md market_area`)
- `market_note`: 탭 5의 상권 정의 설명 카드 `{name, idea, steps, pros, cons, repro, data}` (`analysis.market_algorithm_note`, 값은 settings.md)
- `model_id`, `fields`(아래), `dummy_fields`(더미로 채운 필드 key 목록), `generator`, `direct_missing_cells`(직접 조정·곡선 값이 없는 칸: 분석 업종 밖 묶음과 상권 추정 제외 업종), `effect_ci`
- `date_view`: 날짜로 보기(탭 4) 설정(`settings.md web.date_view` 그대로): `normal`(평상시 정의), `color_quantile`, `temp_delta`, `play_ms`(하루를 넘기는 시간, 처음 값), `play_speeds`(속도 버튼 `{이름: 밀리초}`), `play_spans`
- `fields`: `[{key, label, model_id, tabs, source}]`. key = `presets`·`direct`·`curves`·`region_fit`·`filter_effects`·`cv`. tabs = 그 필드를 쓰는 탭

### 상권 묶음 (`market_sets[정의]`, `dong_set`)

| 키 | 형식 |
|---|---|
| `label`, `desc` | 정의 이름과 설명 |
| `summary` | `{지역: {n_market, counted_inside_pct, area_km2}}` (행정동은 `n_market`, `area_km2`) |
| `markets_geo` | GeoJSON (EPSG:4326). properties: `market_id, region, n_store`(생활밀착 점포 수), `area_m2, est_daily_manwon`(7~12월 하루 평균 추정 매출, 만 원), `label, lon, lat`(대표점), 행정동은 `name` |
| `market_comp` | `{단위: {묶음: {n, share, est, k}}}`. n = 단위 묶음 점포 수, share = 지역 묶음 매출 가운데 이 단위에 가는 몫(지역 → 행정동은 세세분류 점포 무게와 유동인구 변환, 행정동 → 상권 조각은 점포 무게. 날마다의 몫을 184일 매출로 평균한 값. 12 노트북 2-1절. 2026-10-11~10-22는 업종별 α, 그전에는 단위 묶음 점포 수 ÷ 지역 묶음 점포 수), est = 7~12월 추정 매출(만 원), k = `{연령: 연령 보정 계수}` |
| `market_age` | `{단위: {연령: 비중}}` 유동인구로 보정한 매출 연령 비중(20대 이상, 합 1) |
| `vulnerability` | `[{market_id, region, event, rate, lo, hi, covered, grade, rank}]`. event = 폭염일·강수일, rate·lo·hi % |
| `amounts` | `[{market_id, region, event, rate, lo, hi, covered, grade, rank, est_daily, n_event_days, change_day, change_day_lo, change_day_hi, change_period…}]`. event = 시나리오 3개, 금액은 원 |
| `contrib` | `[{market_id, event, bundle, w, contrib}]`, contrib = 단위 변화율에 대한 묶음 기여(%p) |
| `bundle_rates` | `{단위: {묶음: {시나리오: [변화율 %, 하한, 상한, 하루 변화 만 원, 하한, 상한]}}}` (탭 2의 묶음별 프리셋) |
| `stores_t`, `store_counts` | 점포 점의 종류(2 = 상권 안 생활밀착, 1 = 상권 밖 생활밀착, 0 = 세지 않는 점포)와 개수 (상권만) |
| `market_cover_pct` | `{지역: %}` 상권 추정 매출 합 ÷ 지역 배분 가능 매출 |

### 직접 조정 표 (`direct`)

탭 1·2의 직접 조정 모드가 이 표만 읽습니다. 기준 기온·계산 단위·가중을 프리셋과 맞췄습니다(2026-10-01 2차 개편).

- **축**
  - `grid`: 기온 격자(℃) `[20, 21, …, 42, 42.5, 43]` (`web.direct.temp_grid`: min 20, max 43, step 1, extra [42.5]). 42.5 = 2026년 양산 최고기온
  - `rain_grid`: 1시간 최대 강수량 격자(mm/h) `[0, 10, 15, 30, 50, 80, 124.5]` (`web.direct.rain_grid_mmh`). 124.5 = 2026년 거제 시간당 강수
  - `rain_level`: 강수 격자 원소마다의 모형 강수 단계 `none`·`rain`·`rain_with_strong`
  - **강수 격자와 모형 항 대응 규칙** (`web.direct.rain_to_terms`, `analysis.rain_level`): 시간당 15mm 이상 → `rain_with_strong`(강수일 + 강한 비 항), 10mm 이상 → `rain`(강수일 항), 그 밖(0) → `none`.
    화면의 강수 축은 이 세 단계로만 읽으므로 15mm 이상은 값이 모두 같습니다. 단계의 값 = 그 단계의 날들(강수일, 강한 비가 함께 온 강수일)에서 낸 팀 모형의 강수 효과 평균입니다(프리셋과 같은 날, 같은 평균. `analysis._team_rain_level_parts`). 화면은 15 이상에서 "모형은 시간당 15mm 이상 비의 세기를 구분하지 못함",
    `rain_rare_mmh`(30) 이상에서 "2025년 데이터에 이 세기의 비가 거의 없음"과 `rain_days_ge`를 보여 줍니다.
  - `rain_days_ge[지역]`: 강수 격자 값마다 2025년 7~12월 중 1시간 최대 강수량이 그 값 이상인 날 수
- **기준값**
  - `base_temp[지역]`: 기준 기온 = 프리셋 폭염 효과의 기준(`model.gam.heat_effect_reference` = 7~8월 폭염이 아닌 날 일최고기온의 중앙값, `analysis.heat_reference`)
  - `obs_max[지역]`, `obs_min[지역]`: 2025년 관측 일최고기온의 최고·최저. 기온이 `obs_max`를 넘으면 값이 끝값에서 멈춥니다(지역의 관측 범위로 자름, `team_curve_log_ratios`)
  - `rules`: 위 값을 정한 규칙(settings.md 그대로: `base_temp`, `heat_effect_reference`, `unit`, `weights`, `rain_to_terms`, `rain_rare_mmh`, `curve_heat_term`)
  - `records`: 2026년 기록 프리셋(`web.record_presets`): `{key: {label, temp(℃ 또는 "base" = 기준 기온), rain_mmh, date, source, url}}`
- **효과 표**
  - `ba[지역][묶음][연령]` = 강수 격자 길이의 목록. 원소 = 기온 격자 길이 + 1의 배열(마지막 원소 = 기준 기온), 값 = 효과(%) = exp(기온 부분 + 강수 부분) − 1. 기온 부분 = 예측(기온 t, 0mm) − 예측(기준 기온, 0mm), 강수 부분 = 위 단계의 값. 모든 연령대에 같은 값.
    그 강수 단계의 날이 없으면 그 원소는 `null`. 묶음 = 상권 배분 묶음, 연령 = `ages`
  - `grp[지역][묶음]` = 같은 모양. 묶음에 `전체`(효과가 있는 묶음을 지역 매출로 가중 평균) 포함. 효과가 없는 묶음과 `상권 추정 제외 업종`은 키가 없음 (지역 전체 값과 탭 2의 지역 값)
  - `cshare[지역][묶음][연령]`: 지역 카드 고객 연령 비중(묶음 안 합 1). 단위의 연령 가중 = `market_comp[단위][묶음].k[연령]` × cshare (묶음 안에서 합 1로 나눔)
  - `model_id`
- **만드는 방법** (`analysis.web_extra` 4단계): 08 노트북이 저장한 팀 모형을 12 노트북(5-1절)과 같은 호출로 읽고(`team_effect_model`), 칸(지역 × 분석 업종)마다 기온 부분과 강수 부분을 더합니다
  (`team_curve_log_ratios`. HGAM은 기온 곡선과 강수 곡선을 더하는 꼴이라 둘을 따로 낼 수 있음). 묶음은 KSIC 소분류가 같은 분석 업종의 값을 쓰고, 지역의 `전체`는 `filter_effects`의 "전체"와 같은 가중(묶음의 지역 매출)입니다(`team_direct_tables`).
  기준 기온에서의 강수 단계 값이 프리셋(12 노트북 `bundle_age_effects`)과 같은지 13 노트북 4절에서 점검합니다.
- **화면 계산** (`app.js directUnit`): 단위 변화율 = Σ_묶음,연령 (묶음 추정 매출 비중 × 연령 가중 × 효과) ÷ Σ (가중, 효과가 있는 칸만),
  하루 변화 = 7~12월 하루 평균 추정 매출 × 변화율. 프리셋의 `market_rates`·`market_amounts`와 같은 식입니다. 그래서 기준 기온에서 강수 10 = 프리셋 "강수일", 15 이상 = "강수일 + 강한 비"와 같습니다.
  프리셋 "폭염일"은 폭염일마다 기온 효과의 평균(log 단위)이라 한 기온의 직접 조정 값과 조금 다릅니다.
- 저장 파일 (`dataset/results/13_웹페이지_데이터_만들기/`): `direct_table.csv`(긴 표: kind, region, group, age, rain_level, temp(기준 기온은 "기준"), effect_pct), `direct_summary.csv`(칸별 요약)

### 곡선 표 (`curves`)

탭 3의 기온 반응 곡선·강수 막대와 탭 4의 시나리오 비율이 읽습니다.

- `grid`: 곡선 격자(℃) `[-5, -4, …, 43]` (`web.direct.curve_grid`), `base_temp`·`obs_max`: 위와 같음
- `lr[지역][묶음]`: 곡선 격자에서 log 비율 f(t) − f(기준 기온) (강수 없음). 지역의 관측 기온 범위 밖은 끝값에서 멈춤. 범위 안에서는 HGAM의 기온 곡선
- `band[지역][묶음]`: 곡선 격자에서 `[비율, 하한, 상한]`. 하한·상한 = 95% 구간(부트스트랩 추출값마다 같은 계산, `team_curve_log_ratios(all_draws=True)`)
- `beta[지역][묶음]`: 강수 단계의 log 값 `{rain, rain_strong}`. rain = 강수일 단계, rain_strong = 강한 비 단계에서 더해지는 몫 (그 단계의 날이 없으면 `null`)
- `summ[지역][묶음]`: `{rain, rain_strong, rain_with_strong: [%, 하한, 상한], fit_range: [최소℃, 최대℃], n}`
- 추정할 수 없는 칸(팀 모형의 분석 업종에 없는 묶음 10개와 상권 추정 제외 업종, `meta.direct_missing_cells`)은 키를 두지 않고 화면은 "추정 불가"로 둡니다.
- 만드는 방법: 곡선 격자에서 `team_curve_log_ratios` → `team_direct_tables` → `team_curve_tables`. 저장 파일 `curve_table.csv`(region, group, temp, is_base, rain_level, ratio, lo, hi, beyond_fit, model_id), `curve_summary.csv`

### 날짜로 보기 (탭 4) 화면 계산

새 키 없이 `days`, `weather`, `region_daily`, `market_sets`·`dong_set`의 `market_comp`, `curves`, `meta.date_view`로 브라우저에서 계산합니다(`app.js dvNormals`·`dvUnits`·`dvRatios`).

- 단위 그날 추정 매출 = Σ_묶음 지역 묶음 일별 매출(`region_daily[지역]["묶음|전체"][날]`) × 단위의 몫(`share`). 연령 전체라 연령 보정 계수는 1
- 평상시 = 같은 달·같은 날 유형(`is_offday`) 가운데 `date_view.normal.exclude_events`(폭염일·강수일)가 아닌 날의 평균(묶음마다)
- 위 지도 = 그날 ÷ 평상시 − 1 (모형 아닌 실제 비교). 색 범위 = 모든 날짜·단위 |변화율|의 `color_quantile` 분위
- 아래 지도 = 그날 추정 매출 × 비율 ÷ 평상시 − 1, 비율(묶음마다) = exp(lr(시나리오 기온) − lr(실제 기온) + β(시나리오 강수 단계) − β(실제 강수 단계)).
  lr은 곡선 격자 사이를 선형 보간, 시나리오 기온 = 실제 + `temp_delta`(직접 조정 기온 격자 끝 43℃에서 멈춤) 또는 양산 42.5℃. 실제 강수 단계 = `weather.rain`·`rain_strong`
- 곡선이 없는 묶음(`curves.lr`에 키가 없음)은 비율 1(그대로)로 둡니다.
- `market_daily`(상권 날마다 추정 매출)는 이 탭이 `region_daily × share`로 같은 값을 계산하므로 data.js에서 뺐습니다(2026-10-01).

### 강수 축과 외삽 방식을 바꿀 때 고칠 곳

지금 팀 모형의 강수 입력은 연속값(log(1 + 일강수량))이지만, 화면의 강수 축은 2026-10-13 전과 같이 1시간 강수량 격자를 세 단계로 읽습니다(태윤 결정: 화면 구성과 읽는 법은 그대로 둠). 아래는 이 축을 바꿀 때의 절차입니다.

- **연속 강수 항**(예: 1시간 강수량 mm의 곡선)이 생기면
  1. `direct.ba`·`grp`의 강수 축은 이미 `rain_grid`(mm/h)입니다. 강수 격자 원소마다 그 강수량의 효과를 계산해 같은 자리에 넣으면 화면 코드는 그대로 씁니다
     (`analysis._web_direct`의 `ex` 함수가 지금은 `rain_level`로 단계 값을 복사하므로, 그 자리에 강수량별 값을 넣도록 바꿉니다).
  2. 이벤트형 항과 연속 항이 함께 있으면(예: 강한 비 0/1 + 강수량 곡선) 강수 격자 원소마다 켜지는 이벤트를 `web.direct.rain_to_terms`에 적습니다.
  3. 탭 4는 `curves.beta`(단계별 log 계수)를 씁니다. 연속 강수 항이면 `curves`에 강수 격자별 log 비율(`lr_rain[지역][묶음]` = rain_grid 길이)을 더하고 `app.js dvRatios`의 `betaOf`를 그 값의 보간으로 바꿉니다.
     실제 강수 단계 대신 `weather.rain1h`(또는 `rain_mm`)를 넣게 됩니다.
  4. 화면의 "모형은 시간당 15mm 이상 비의 세기를 구분하지 못함" 문구는 `app.js rainFlags`에 있습니다. 연속 항이면 그 문구를 빼고 `rain_rare_mmh` 문구만 둡니다.
- **연속 기온 항의 외삽 방식**(지금은 학습 범위 끝값에서 멈춤)을 바꾸면
  1. 계산 쪽: `analysis.team_curve_log_ratios`의 `np.clip(temps[position], refs["obs_min"][region], refs["obs_max"][region])`이 끝값 멈춤입니다. 선형 외삽 등으로 바꾸면 `direct`와 `curves`가 함께 바뀝니다.
  2. 화면 쪽: `app.js`의 `tempFlag`(문구 "모형 관측 범위 밖 — 값이 {끝값}℃에서 멈춤"), 탭 3의 점선 구간(`update3`), 탭 5 9절 문구를 외삽 방식에 맞게 고칩니다.
  3. 기온 격자를 넓히려면 `web.direct.temp_grid`(직접 조정)와 `curve_grid`(탭 3·4)만 바꾸고 13 노트북을 다시 돌립니다.
- **다른 모형 결과를 표로 넘길 때**: 13 노트북에서 `analysis.web_extra(cfg, direct_tables={...})`로 넘기면 팀 모형으로 계산하는 대신 그 값을 씁니다.
  - `direct_ba`: `{(지역, 묶음, 연령): {강수 단계: 효과 % 배열(기온 격자 + 기준 기온)}}`, `direct_grp`: `{(지역, 묶음): 같은 모양}`
  - `curves`, `curve_summary`: 위 `curve_table.csv`, `curve_summary.csv`와 같은 열의 표
  - `settings.md web.model_id`(또는 `web_data`의 `fields` 목록에서 그 필드의 model_id)를 자기 모형 이름으로 바꿉니다.

## 상권 정의 (2026-10-05)

- 상권 정의는 팀 결정(2026-10-05)으로 **밀집 중심(B)** 하나입니다(`settings.md market_area.method = greedy_cluster`). data.js에는 `market_sets.main` 하나만 있습니다.
- 그전에 있던 비교용 정의 버튼(머리말 "상권 정의", 주소 `?def=`)과 탭 6(상권 정의 비교, `data/compare/`, 주소 `?compare=`·`#t6`)은 뺐습니다.
  예전 주소로 열면 기본 화면(탭 1, 밀집 중심)으로 열고 머리말 아래에 안내를 띄웁니다(`app.js renderDefNote`). 뺀 데이터와 코드는 팀 내부 작업 기록 `market_greedy_main_2026-10-05`에 있습니다.
- 경기 9개 시의 밀집 중심 상권은 전처리 결과(`gg_markets`, `gg_market_stores`)와 11 노트북 결과로만 남기고 웹페이지에는 넣지 않습니다.
- 지도마다 오른쪽 아래에 축척 막대(MapLibre ScaleControl, m·km)가 있고 확대·축소에 따라 저절로 바뀝니다 (2026-10-04).
- 정의를 다시 바꾸려면: `code/preprocess.py`의 `build_markets_method`에 방법을 더하고(같은 열의 `markets`·`market_stores`), `code/common.py` SCHEMA의 `market_area.method` 허용 값,
  `code/analysis.py`의 `METHOD_KR`·`market_definitions`·`market_algorithm_note`를 고친 뒤 `settings.md`를 바꾸고 전처리 → 노트북 11 → 12 → 13 순서로 다시 돌립니다.

## 모형을 바꾸는 절차 (다른 모형 결과로 화면 채우기)

2026-10-13에 이 절차로 M3를 팀 모형으로 바꿨고, 2026-10-23에 팀 모형을 업종별 HGAM으로 바꿨습니다(`code/analysis.py` 13-2절의 `team_*` 함수). 다른 모델로 바꿀 때도 같은 자리를 채웁니다.

1. 프리셋(탭 1·2): 12 노트북의 `bundle_age_effects`(지역 × 묶음 × 연령 × 시나리오 효과 %)를 그 모형으로 만들고, 95% 구간이 있으면 추출값(`(지역, 묶음, 연령, 시나리오) → 추출값 배열`)도 만들어 `market_rates`의 `draws`에 넘깁니다(없으면 `None`: 구간은 빈 값). 그러면 상권·행정동 취약도·금액·묶음별 프리셋이 같은 함수(`market_rates`, `market_amounts`, `unit_bundle_rates`)로 다시 계산됩니다.
2. 직접 조정(탭 1·2)과 곡선(탭 3·4): 위 "팀원 모형 결과를 표로 넘길 때"의 네 값(`direct_ba`, `direct_grp`, `curves`, `curve_summary`)을 자기 모형으로 만들어 `web_extra`에 넘깁니다.
3. `settings.md web.model_id`를 자기 모형 이름으로 바꾸고 13 노트북을 돌립니다. 일부만 바꿨다면 `analysis.web_data`의 `fields` 목록에서 그 필드의 model_id만 바꿉니다.
4. 값이 없는 필드는 지어내지 말고 더미 함수(`make_dummy_*`)로 채워 model_id를 `"dummy"`로 둡니다. 화면에 배너가 뜹니다.
