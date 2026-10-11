# =====================================================================
# 2026 빅콘테스트 — 깔끔한 기본 모델링 (X → Y 하나만)
#
#   데이터 : team_table(종합병원 제외) 지역_업종_날.csv  (17업종, 170칸, 106,352행)
#   목표   : 같은 입력(X), 같은 CV, 같은 스케일링으로 4개 모델을 비교
#   모델   : 기준(Naive) / 다중선형회귀 / HGAM / XGBoost / LightGBM
#   자료   : 강남·춘천(GC)과 경기(GG)는 집계 기준이 달라 따로 학습·평가
#
#   출력 : OUT_DIR/
#     model_summary.csv   ← 한눈에 보는 결과 표 (모델, X, Y, 성능, 날씨 기여)
#     io_spec.csv         ← 입력·출력 변수 명세
#     fold_check.csv      ← CV 겹(fold)별 날짜 수 · 월 분포 확인
#     scaler_example.csv  ← 1번 겹의 스케일링 값(학습 데이터로만 계산)
#     perf_by_region.csv  ← 지역별 성능
#     oof_predictions.csv ← 겹 밖(OOF) 예측값
# =====================================================================

suppressPackageStartupMessages({
  library(data.table); library(mgcv); library(xgboost); library(lightgbm)
})

# ---- 0. 설정 ---------------------------------------------------------
DATA_PATH <- Sys.getenv('DATA_PATH', '지역_업종_날.csv')   # 데이터 경로 (바꿔서 쓰세요)
OUT_DIR   <- Sys.getenv('OUT_DIR', 'Modeling_simple_out')
N_THREADS <- as.integer(Sys.getenv('N_THREADS', '2'))
K_FOLD    <- 5
SEED      <- 2026
dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)
set.seed(SEED)
msg <- function(...) cat(format(Sys.time(), '%H:%M:%S'), '|', ..., '\n')

# ---- 1. 데이터 읽기 ----------------------------------------------------
d <- fread(DATA_PATH, encoding = 'UTF-8', colClasses = list(character = 'ksic_group'),
           integer64 = 'double')   # 매출이 커서 64비트 정수로 읽히면 log 계산이 깨지므로 실수로 읽음
d <- d[cell_used == 1]
d[, date := as.IDate(date)]
d[, ds := fifelse(data == '강남·춘천', 'GC', 'GG')]

# ---- 2. 출력 Y와 입력 X 만들기 ----------------------------------------
# Y : log1p(amount)  — 업종마다 매출 규모가 수백 배 달라 비율(%) 척도로 바꿈
d[, y := log1p(amount)]

# X (모든 모델이 똑같은 정보를 받음)
d[, `:=`(
  region   = factor(region),                      # 범주형: 지역
  industry = factor(industry),                    # 범주형: 업종(17)
  dow      = factor(dow),                         # 범주형: 요일(0=월 … 6=일)
  month    = factor(month),                       # 범주형: 월(7~12)
  trend    = as.numeric(date - as.IDate(paste0(year, '-07-01'))),   # 연속형: 그해 7/1부터 며칠째(0~183)
  yearN    = as.numeric(year),                    # 연속형: 연도(경기만 변동)
  rain_log = log1p(rain_sum_day)                  # 연속형: log(1 + 일강수량mm)
)]
d[, cell := factor(paste(region, industry, sep = '_'))]
BIN  <- c('is_holiday', 'is_chuseok_break', 'is_month_end')   # 이진형(0/1)
CONT_CAL <- c('trend', 'yearN')                               # 연속형 달력
WX   <- c('tmax_day', 'rain_log')                             # 연속형 날씨

io_spec <- data.table(
  역할 = c('Y', rep('X', 11)),
  변수 = c('y = log1p(amount)', 'region', 'industry', 'dow', 'month',
           'is_holiday', 'is_chuseok_break', 'is_month_end', 'trend', 'yearN', 'tmax_day', 'rain_log'),
  유형 = c('연속형', '범주형', '범주형', '범주형', '범주형', '이진형', '이진형', '이진형',
           '연속형', '연속형', '연속형', '연속형'),
  뜻 = c('그날 그 지역 그 업종 결제금액(원)의 log(1+x)', '지역(강남·춘천 2 / 경기 8)', '공통 업종 17개',
         '요일', '월(7~12)', '공휴일', '추석 연휴', '월말(25일~)', '그해 7/1부터 경과일',
         '연도(경기만 2022~2025)', '일최고기온(℃)', 'log(1+일강수량mm)'),
  스케일링 = c('없음', '-', '-', '-', '-', '-', '-', '-',
              'z-점수(학습 겹 평균·표준편차)', 'z-점수(학습 겹)', 'z-점수(학습 겹)', 'z-점수(학습 겹)'))
fwrite(io_spec, file.path(OUT_DIR, 'io_spec.csv'), bom = TRUE)
# 쓰지 않는 열: amount_age*, amount_female/male, amount_slot*/hour*, cnt
#   → 합치면 Y가 되거나 같은 날 함께 정해지는 값이라 넣으면 정답을 미리 알려주는 셈(누수)
#   습도·최저기온·1시간 최대강수·이상기상 더미 → 이번 분석에서는 쓰지 않음(기온·강수와 중복, 관측소 문제)

# ---- 3. CV: 월 층화 · 날짜 단위 5겹 -----------------------------------
# - 같은 날짜의 모든 행(모든 지역·업종)은 같은 겹에 들어감
# - 층(stratum): 강남·춘천 = 월, 경기 = 연도×월  → 겹마다 각 월이 같은 비율로 뽑힘
# - 관측 기간 안의 '보간' 성능을 보는 검증(미래 예측 검증 아님)
make_folds <- function(dates_dt, by) {
  u <- unique(dates_dt[, c('date', by), with = FALSE])
  setorderv(u, c(by, 'date'))
  u[, r := runif(.N)]
  setorderv(u, c(by, 'r'))
  u[, fold := ((seq_len(.N) - 1L) %% K_FOLD) + 1L]   # 층을 이어가며 1,2,3,4,5 순환 → 전체·층별로 고르게
  u[, .(date, fold)]
}
folds <- rbind(
  merge(unique(d[ds == 'GC', .(date, month)]), make_folds(d[ds == 'GC'], 'month'), by = 'date')[, ds := 'GC'],
  merge(unique(d[ds == 'GG', .(date, month, year)]), make_folds(d[ds == 'GG'], c('year', 'month')), by = 'date')[, ds := 'GG'],
  fill = TRUE)
d <- merge(d, folds[, .(ds, date, fold)], by = c('ds', 'date'))
fwrite(dcast(folds, ds + fold ~ month, value.var = 'date', fun.aggregate = length),
       file.path(OUT_DIR, 'fold_check.csv'), bom = TRUE)

# ---- 4. 스케일링: 학습 겹으로만 계산해서 학습·시험에 똑같이 적용 ------------
fit_scaler <- function(tr, cols) {
  data.table(var = cols,
             mean = vapply(cols, function(v) mean(tr[[v]]), 0),
             sd   = vapply(cols, function(v) { s <- sd(tr[[v]]); if (is.na(s) || s == 0) 1 else s }, 0))
}
apply_scaler <- function(dt, sc) {
  for (i in seq_len(nrow(sc))) set(dt, j = paste0(sc$var[i], '_z'), value = (dt[[sc$var[i]]] - sc$mean[i]) / sc$sd[i])
  dt
}

# ---- 5. 모델 정의 (fit = 학습, pred = 예측) ------------------------------
# 각 모델은 weather = FALSE 버전도 만들어 '날씨를 빼면 얼마나 나빠지나'를 잰다
z <- function(v) paste0(v, '_z')

## M0 기준: 칸 × 요일 평균
m_naive <- list(
  fit  = function(tr, wx, ds) tr[, .(m = mean(y)), by = .(cell, dow)],
  pred = function(o, te) o[te, on = .(cell, dow), x.m])

## M1 다중선형회귀: 칸(지역×업종)마다 따로 회귀
##   y ~ 요일 + 월 + 공휴일 + 추석 + 월말 + 추세 (+ 연도) (+ 기온 + 강수)
m_linear <- list(
  fit = function(tr, wx, ds) {
    xs <- c('dow', 'month', BIN, z('trend'), if (ds == 'GG') z('yearN'), if (wx) z(WX))
    lapply(split(tr, by = 'cell', keep.by = TRUE), function(dc) {
      keep <- xs[vapply(xs, function(v) uniqueN(dc[[v]]) > 1, TRUE)]   # 학습에서 변동 없는 변수는 제외
      lm(reformulate(keep, 'y'), data = dc)
    })
  },
  pred = function(o, te) {
    out <- numeric(nrow(te)); cc <- as.character(te$cell)
    for (c0 in unique(cc)) { i <- which(cc == c0); out[i] <- predict(o[[c0]], newdata = te[i]) }
    out
  })

## M2 HGAM: 한 모델로 전체 학습
##   달력: 칸 × (요일, 월, 추세, 공휴일, 추석, 월말 (, 연도))  ← 다중선형회귀와 똑같음
##   날씨: 공통 곡선 s(x) + 업종별 편차 곡선 s(x, 업종) + 지역별 편차 곡선 s(x, 지역)
##   → 다중선형회귀와의 차이는 '날씨를 어떻게 넣었나'에서만 생김
m_hgam <- list(
  fit = function(tr, wx, ds) {
    par <- paste(c('cell', 'cell:dow', 'cell:month', paste0('cell:', c(z('trend'), BIN)),
                   if (ds == 'GG') paste0('cell:', z('yearN'))), collapse = ' + ')
    sm  <- if (wx) unlist(lapply(z(WX), function(v) c(
      sprintf('s(%s, k = 5)', v),
      sprintf("s(%s, industry, bs = 'sz', k = 5)", v),
      sprintf("s(%s, region, bs = 'sz', k = 5)", v)))) else character(0)
    f <- as.formula(paste('y ~', par, if (length(sm)) paste('+', paste(sm, collapse = ' + ')) else ''))
    bam(f, data = tr, method = 'fREML', discrete = TRUE, nthreads = N_THREADS)
  },
  pred = function(o, te) as.numeric(predict(o, newdata = te)))

## 트리 모델 공통 입력: 지역·업종·요일·월(범주) + 이진 3개 + 추세·연도 + (기온·강수)
tree_X <- function(dt, wx, ds) {
  cont <- c(z('trend'), if (ds == 'GG') z('yearN'), if (wx) z(WX))
  as.data.frame(dt[, c('region', 'industry', 'dow', 'month', BIN, cont), with = FALSE])
}

## M3 XGBoost (원-핫 인코딩)
XGB_PAR <- list(objective = 'reg:squarederror', eta = 0.05, max_depth = 8, min_child_weight = 5,
                subsample = 0.8, colsample_bytree = 0.8, nthread = N_THREADS)
m_xgb <- list(
  fit = function(tr, wx, ds) {
    X <- tree_X(tr, wx, ds); f <- ~ . - 1
    M <- model.matrix(f, X); attr(M, 'f') <- f
    list(b = xgb.train(XGB_PAR, xgb.DMatrix(M, label = tr$y), nrounds = 1000, verbose = 0),
         cols = colnames(M), wx = wx, ds = ds)
  },
  pred = function(o, te) {
    M <- model.matrix(~ . - 1, tree_X(te, o$wx, o$ds))[, o$cols, drop = FALSE]
    predict(o$b, xgb.DMatrix(M))
  })

## M4 LightGBM (범주형을 그대로 사용)
LGB_PAR <- list(objective = 'regression', learning_rate = 0.05, num_leaves = 63, min_data_in_leaf = 20,
                feature_fraction = 0.9, bagging_fraction = 0.8, bagging_freq = 1,
                num_threads = N_THREADS, verbose = -1)
lgb_mat <- function(X) { for (v in names(X)) if (is.factor(X[[v]])) X[[v]] <- as.integer(X[[v]]); as.matrix(X) }
m_lgb <- list(
  fit = function(tr, wx, ds) {
    X <- tree_X(tr, wx, ds)
    cat_cols <- c('region', 'industry', 'dow', 'month')
    list(b = lgb.train(LGB_PAR, lgb.Dataset(lgb_mat(X), label = tr$y, categorical_feature = cat_cols),
                       nrounds = 1000, verbose = -1), wx = wx, ds = ds)
  },
  pred = function(o, te) predict(o$b, lgb_mat(tree_X(te, o$wx, o$ds))))

MODELS <- list(`0_기준(칸×요일 평균)` = m_naive, `1_다중선형회귀(칸별)` = m_linear,
               `2_HGAM` = m_hgam, `3_XGBoost` = m_xgb, `4_LightGBM` = m_lgb)
ONLY <- Sys.getenv('ONLY_MODELS', '')                   # 예: ONLY_MODELS=1,2 로 일부만 실행
if (nzchar(ONLY)) MODELS <- MODELS[as.integer(strsplit(ONLY, ',')[[1]]) + 1]

# ---- 6. 교차검증 실행 -------------------------------------------------
oof <- list(); times <- list(); scaler_log <- list()
for (k_ds in strsplit(Sys.getenv('ONLY_DS', 'GC,GG'), ',')[[1]]) {
  D <- d[ds == k_ds]
  D[, `:=`(region = droplevels(region), industry = droplevels(industry), cell = droplevels(cell))]
  for (k in seq_len(K_FOLD)) {
    tr <- copy(D[fold != k]); te <- copy(D[fold == k])
    sc <- fit_scaler(tr, c(CONT_CAL, WX))              # ← 학습 겹으로만 평균·표준편차 계산
    tr <- apply_scaler(tr, sc); te <- apply_scaler(te, sc)   # ← 같은 값을 학습·시험에 적용
    if (k == 1) scaler_log[[k_ds]] <- sc[, ds := k_ds]
    for (nm in names(MODELS)) for (wx in c(TRUE, FALSE)) {
      if (nm == '0_기준(칸×요일 평균)' && !wx) next
      t0 <- Sys.time()
      o  <- MODELS[[nm]]$fit(tr, wx, k_ds)
      p  <- MODELS[[nm]]$pred(o, te)
      sec <- as.numeric(difftime(Sys.time(), t0, units = 'secs'))
      oof[[length(oof) + 1]] <- data.table(ds = k_ds, model = nm, weather = wx, fold = k,
                                           te[, .(date, region, industry, amount, y, heat, rain)], pred = p)
      times[[length(times) + 1]] <- data.table(ds = k_ds, model = nm, weather = wx, sec = sec)
      msg(k_ds, 'fold', k, nm, if (wx) '날씨O' else '날씨X', sprintf('%.1f초', sec))
    }
  }
}
oof <- rbindlist(oof); times <- rbindlist(times)
fwrite(rbindlist(scaler_log), file.path(OUT_DIR, 'scaler_example.csv'), bom = TRUE)
fwrite(oof[weather == TRUE], file.path(OUT_DIR, 'oof_predictions.csv'), bom = TRUE)

# ---- 7. 평가 ----------------------------------------------------------
# WAPE  : Σ|실제 − 예측| / Σ실제 (원 단위, 큰 업종에 무게) → "총매출을 몇 % 틀리나"
# log-MAE: mean|log 실제 − log 예측| (작은 업종도 같은 무게)
# R²(log): log 매출 변동 중 모델이 설명한 비율
metrics <- function(x) {
  P <- pmax(expm1(x$pred), 0)
  list(WAPE = sum(abs(x$amount - P)) / sum(x$amount),
       log_MAE = mean(abs(x$y - x$pred)),
       R2_log = 1 - sum((x$y - x$pred)^2) / sum((x$y - mean(x$y))^2))
}
perf <- oof[, metrics(.SD), by = .(ds, model, weather)]
perf_ev <- oof[heat == 1 | rain == 1, .(WAPE_이상기상일 = metrics(.SD)$WAPE), by = .(ds, model, weather)]
perf <- merge(perf, perf_ev, by = c('ds', 'model', 'weather'))
fwrite(oof[weather == TRUE, metrics(.SD), by = .(ds, model, region)], file.path(OUT_DIR, 'perf_by_region.csv'), bom = TRUE)

w  <- perf[weather == TRUE]
wo <- perf[weather == FALSE, .(ds, model, WAPE_날씨제외 = WAPE, ev_wo = WAPE_이상기상일)]
summ <- merge(w, wo, by = c('ds', 'model'), all.x = TRUE)
summ[, `:=`(날씨기여_WAPE_pp = round((WAPE_날씨제외 - WAPE) * 100, 2),
            날씨기여_이상기상일_pp = round((ev_wo - WAPE_이상기상일) * 100, 2))]
summ <- merge(summ, times[weather == TRUE, .(학습시간_초_겹당 = round(mean(sec), 1)), by = .(ds, model)],
              by = c('ds', 'model'))

desc <- data.table(
  model = c('0_기준(칸×요일 평균)', '1_다중선형회귀(칸별)', '2_HGAM', '3_XGBoost', '4_LightGBM'),
  구조 = c('칸×요일 학습 평균(아무 모델도 없을 때의 기준선)',
           '칸마다 따로 회귀, 모든 효과가 직선',
           '한 모델: 칸별 달력 + 날씨 공통 곡선 + 업종·지역별 곡선 차이',
           '나무 1000개를 쌓아 오차를 줄임(원-핫)',
           '나무 1000개를 쌓아 오차를 줄임(범주형 그대로)'),
  날씨_해석 = c('없음', '계수 = 기온·강수 1표준편차당 log 매출 변화(칸별)',
              '곡선 그림으로 바로 해석, 업종·지역별 차이 검정 가능',
              '간접(SHAP·부분의존도)', '간접(SHAP·부분의존도)'))
summ <- merge(summ, desc, by = 'model')
summ[, `:=`(자료 = fifelse(ds == 'GC', '강남·춘천 (2025.7~12)', '경기 8개 시 (2022~2025 7~12월)'),
            입력X = fifelse(model == '0_기준(칸×요일 평균)', '지역·업종(칸), 요일',
                          paste0('지역·업종, 요일·월, 공휴일·추석·월말, 추세', fifelse(ds == 'GG', '·연도', ''), ', 기온·강수')),
            출력Y = 'log(1 + 일 매출)')]
out <- summ[, .(자료, 모델 = model, 구조, 입력X, 출력Y,
                WAPE = round(WAPE * 100, 1), `log-MAE` = round(log_MAE, 3), `R²(log)` = round(R2_log, 3),
                `WAPE 이상기상일` = round(WAPE_이상기상일 * 100, 1),
                `WAPE 날씨 제외` = round(WAPE_날씨제외 * 100, 1),
                `날씨 기여(%p)` = 날씨기여_WAPE_pp, `날씨 기여 이상기상일(%p)` = 날씨기여_이상기상일_pp,
                날씨_해석, 학습시간_초_겹당)][order(자료, 모델)]
fwrite(out, file.path(OUT_DIR, 'model_summary.csv'), bom = TRUE)
print(out[, .(자료, 모델, WAPE, `log-MAE`, `R²(log)`, `WAPE 이상기상일`, `날씨 기여(%p)`, `날씨 기여 이상기상일(%p)`)])
msg('완료 →', OUT_DIR)
