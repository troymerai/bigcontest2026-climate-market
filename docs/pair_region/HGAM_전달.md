# HGAM을 R로 돌릴 때 쓰는 자료와 방법

짝 지역 재학습의 트리 모델은 파이썬으로 돌렸습니다. HGAM은 R의 `mgcv`에만 있어서, 같은 자료와 같은 날짜로 팀원이 R에서 돌려야 트리 모델과 나란히 볼 수 있습니다.
이 글은 그때 필요한 것을 모은 것입니다. 이 PC에는 R이 없어 아래 R 코드는 **돌려 보지 못했습니다.**

## 전달하는 것

- HGAM에는 Optuna로 찾은 값이 들어가지 않습니다. Optuna가 찾은 것은 트리 모델의 값(학습률, 나무 깊이 등)이고, HGAM은 곡선의 매끄러움을 학습하면서 스스로 정합니다.
- 대신 **같은 조건**을 전달합니다: 학습에 넣는 지역, 업종, 날짜를 나누는 방법.

| 전달하는 것 | 파일 | 올리는 곳 |
|---|---|---|
| 강남 모델의 학습·시험 자료 | `강남_모델_자료.csv` | 팀 드라이브 (카드 값이 있어 GitHub에 올리지 않습니다) |
| 춘천 모델의 학습·시험 자료 | `춘천_모델_자료.csv` | 팀 드라이브 |
| 날짜 나누기 표 (날짜와 번호뿐) | `날짜_분할.csv` | 이 폴더 (`docs/pair_region/`) |

두 자료 파일은 `python code/pair_region/final_report.py`를 돌리면 `dataset/results/pair_region/최종/HGAM_전달/`에 생깁니다.

## 자료 파일의 열

한 행은 지역 × 공통 업종 × 날입니다. 강남 파일에는 강남과 강남의 짝 지역이, 춘천 파일에는 춘천과 춘천의 짝 지역이 들어 있습니다.

| 열 | 뜻 |
|---|---|
| `date`, `region`, `industry` | 날짜, 지역(강남 또는 춘천, 그리고 짝 지역), 공통 업종 17개 |
| `is_target` | 1이면 맞히려는 지역(강남 또는 춘천), 0이면 짝 지역 |
| `amount` | 그날 그 지역 그 업종의 결제 금액(원). 출력은 `log(1 + amount)` |
| `year`, `month`, `dow` | 연도, 월, 요일(0 = 월요일 … 6 = 일요일) |
| `is_holiday`, `is_chuseok_break`, `is_month_end` | 공휴일, 추석 연휴, 월말 (1/0) |
| `trend` | 그해 7월 1일부터 며칠째 |
| `tmax_day`, `rain_sum_day` | 일최고기온(℃), 일강수량(mm). 입력에는 `log(1 + rain_sum_day)`를 씁니다 |
| `role` | `시험`이면 떼어 둔 시험 날짜의 행, 나머지는 `학습` |
| `fold` | 검증 겹 번호(1\~5). 0은 시험 날짜, 빈칸은 강남·춘천 기간(2025년 7\~12월) 밖의 날짜 |

## 날짜를 쓰는 규칙

같은 날짜의 모든 지역·업종은 같은 쪽에 둡니다. 짝 지역의 행도 그 날짜가 시험이나 검증이면 학습에서 뺍니다.

- **검증** (k = 1\~5): 학습 = `role`이 `학습`이고 `fold`가 k가 아닌 행(빈칸 포함). 평가 = `is_target`이 1이고 `fold`가 k인 행. 다섯 겹의 예측을 모아 log-MAE를 잽니다.
- **시험** (마지막에 한 번): 학습 = `role`이 `학습`인 모든 행. 평가 = `is_target`이 1이고 `role`이 `시험`인 행.
- 스케일링(z-점수)의 평균과 표준편차는 그때그때의 학습 행으로만 구합니다.
- 업종 집합 세 가지(17개, 15개, 13개)는 `settings.md`의 `pair_region.industry_sets`에 있습니다. 15개와 13개는 그 업종의 행을 빼고 다시 학습합니다.

## R 코드 (돌려 보지 못함)

`docs/team_modeling/기본_모델링_1.2/modeling.R`의 HGAM 부분을 이 자료에 맞게 옮긴 것입니다.

```r
library(data.table); library(mgcv)

d <- fread('강남_모델_자료.csv', encoding = 'UTF-8', integer64 = 'double')
d[, `:=`(y = log1p(amount), region = factor(region), industry = factor(industry),
         dow = factor(dow), month = factor(month),
         yearN = as.numeric(year), rain_log = log1p(rain_sum_day))]
d[, cell := factor(paste(region, industry, sep = '_'))]
CONT <- c('trend', 'yearN', 'tmax_day', 'rain_log')
z <- function(v) paste0(v, '_z')

fit_predict <- function(tr, te) {
  tr <- copy(tr); te <- copy(te)
  for (v in CONT) {                       # 학습 행으로만 평균·표준편차를 구해 둘 다에 적용
    m <- mean(tr[[v]]); s <- sd(tr[[v]]); if (is.na(s) || s == 0) s <- 1
    set(tr, j = z(v), value = (tr[[v]] - m) / s)
    set(te, j = z(v), value = (te[[v]] - m) / s)
  }
  f <- y ~ cell + cell:dow + cell:month + cell:trend_z +
    cell:is_holiday + cell:is_chuseok_break + cell:is_month_end + cell:yearN_z +
    s(tmax_day_z, k = 5) + s(tmax_day_z, industry, bs = 'sz', k = 5) + s(tmax_day_z, region, bs = 'sz', k = 5) +
    s(rain_log_z, k = 5) + s(rain_log_z, industry, bs = 'sz', k = 5) + s(rain_log_z, region, bs = 'sz', k = 5)
  o <- bam(f, data = tr, method = 'fREML', discrete = TRUE, nthreads = 2)
  as.numeric(predict(o, newdata = te))
}

# 검증: 다섯 겹의 예측을 모은다
oof <- rbindlist(lapply(1:5, function(k) {
  tr <- d[role == '학습' & (is.na(fold) | fold != k)]
  te <- d[is_target == 1 & fold == k]
  te[, pred := fit_predict(tr, te)]
  te
}))
cat('검증 log-MAE:', oof[, mean(abs(y - pred))], '\n')

# 시험: 마지막에 한 번만
tr <- d[role == '학습']; te <- d[is_target == 1 & role == '시험']
te[, pred := fit_predict(tr, te)]
cat('시험 log-MAE:', te[, mean(abs(y - pred))], ' WAPE:', te[, sum(abs(amount - pmax(expm1(pred), 0))) / sum(amount)], '\n')
```

돌릴 때 확인할 것

- 강남·춘천은 2025년 한 해뿐이라, 그 칸의 연도 항(`cell:yearN_z`)이 칸 기본값과 겹칩니다. `mgcv`가 겹치는 항을 알아서 빼는지, 경고가 나는지 봐 주세요 [확인 못 함].
  문제가 되면 연도 항을 `cell:yearN_z` 대신 짝 지역 칸에만 넣는 방법이 있습니다.
- 지역이 2\~3개뿐이라 지역별 날씨 곡선 항(`bs = 'sz'`의 `region`)이 잘 맞춰지는지도 봐 주세요.

## 돌려받고 싶은 것

지역(강남, 춘천) × 업종 집합(17개, 15개, 13개)마다 검증 log-MAE, 시험 log-MAE, 시험 WAPE 한 줄씩입니다. 그러면 `docs/pair_region/결과_요약.md`의 모델 비교 표에 HGAM 줄을 더할 수 있습니다.
