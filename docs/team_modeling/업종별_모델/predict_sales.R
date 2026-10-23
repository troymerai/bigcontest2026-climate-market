# 2026 빅콘테스트 - 업종별 모델로 매출 예측하기
#
# 1) 전체 데이터로 업종별 최종 모델을 학습해 저장 (XGBoost + HGAM, 업종 17개)
# 2) predict_sales(): 지역 · 날짜 · 최고기온 · 강수량을 넣으면 업종별 예측 매출(원)을 돌려줌
#
#  - XGBoost : 예측 정확도 최고 (CV WAPE 경기 8.1%, 강남·춘천 9.6%). 학습 기간 밖 연도도 넣을 수는 있지만
#              트리는 외삽을 못 해서 마지막 연도 수준으로 예측됨. 관측 범위 밖 날씨(예: 45℃)도 경계값에서 멈춤.
#  - HGAM    : 효과 해석용 모델 (CV WAPE 경기 9.1%). 지역×연도×월 항이 있어서 학습에 있던 연도·월(2022~2025년 7~12월)만 예측 가능.
#  - 앙상블  : 둘의 log 예측 평균. method = 'ensemble'
#
# 카드 매출 원자료가 들어가므로 GitHub에 올리지 말 것.

suppressPackageStartupMessages({ library(data.table); library(mgcv); library(xgboost) })

DATA_PATH <- Sys.getenv('DATA_PATH', '지역_업종_날.csv')
MODEL_DIR <- Sys.getenv('MODEL_DIR', 'models')
N_THREADS <- as.integer(Sys.getenv('N_THREADS', '2'))
SEED <- 2026

# 0. 공통: 입력을 모델이 쓰는 형태로 바꾸기 ---------------------------------------------------
REGIONS <- c('강남', '춘천', '광명시', '수원시', '시흥시', '안산시', '안양시', '포천시', '하남시', '화성시')
DOWS    <- as.character(0:6)                     # 데이터의 요일 코드: 0 = 월요일 … 6 = 일요일
DOW_KR  <- c('월', '화', '수', '목', '금', '토', '일')
MONTHS  <- as.character(7:12)
TREE_VARS <- c('region', 'dow', 'month_f', 'is_holiday', 'is_chuseok_break', 'is_month_end', 'trend', 'year', 'tmax_day', 'rain_log')
XGB_PAR <- list(objective = 'reg:squarederror', eta = 0.05, max_depth = 8, min_child_weight = 5,
                subsample = 0.8, colsample_bytree = 0.8, nthread = N_THREADS)
FORM <- y ~ rym + rdow + region:is_holiday + region:is_chuseok_break + region:is_month_end +
  s(tmax_day, k = 6) + s(rain_log, k = 5) + s(tmax_day, region, bs = 'sz', k = 5) + s(rain_log, region, bs = 'sz', k = 5)

prep <- function(x) {
  x <- as.data.table(copy(x))
  x[, date := as.IDate(date)]
  x[, `:=`(year = as.integer(format(date, '%Y')), month = as.integer(format(date, '%m')))]
  if (!'dow' %in% names(x)) x[, dow := as.integer(format(date, '%u')) - 1L]          # 날짜로 요일 계산
  if (is.character(x$dow) && any(x$dow %in% DOW_KR)) x[, dow := match(dow, DOW_KR) - 1L] # '토' 같은 한글도 허용
  for (v in c('is_holiday', 'is_chuseok_break')) if (!v %in% names(x)) set(x, j = v, value = 0L)
  if (!'is_month_end' %in% names(x))
    x[, is_month_end := as.integer(as.integer(format(date + 1L, '%m')) != month)]
  if (!'rain_log' %in% names(x)) x[, rain_log := log1p(rain_sum_day)]
  x[, `:=`(trend    = as.numeric(date - as.IDate(paste0(year, '-07-01'))),
           region   = factor(region, levels = REGIONS),
           dow      = factor(dow, levels = DOWS),
           month_f  = factor(as.character(month), levels = MONTHS))]
  x[, `:=`(rym = paste(region, year, month), rdow = paste(region, dow))]
  if (any(x[, is.na(region) | is.na(dow)])) stop('지역 또는 요일을 읽지 못했어요. 지역: ', paste(REGIONS, collapse = ', '))
  x
}
xgb_mat <- function(x) {
  mf <- model.frame(as.formula(paste('~', paste(TREE_VARS, collapse = '+'))), x, na.action = na.pass)
  model.matrix(as.formula(paste('~', paste(TREE_VARS, collapse = '+'), '- 1')), mf)
}

# 1. 학습 + 저장 (처음 한 번만, models/ 폴더가 있으면 건너뜀) -------------------------------------
train_models <- function() {
  d <- fread(DATA_PATH, encoding = 'UTF-8', colClasses = list(character = 'ksic_group'), integer64 = 'double')[cell_used == 1]
  d <- prep(d); d[, y := log1p(amount)]
  dir.create(MODEL_DIR, showWarnings = FALSE, recursive = TRUE)
  inds <- sort(unique(d$industry))
  for (ind in inds) {
    t0 <- Sys.time(); dd <- d[industry == ind]
    set.seed(SEED)
    mx <- xgb.train(params = XGB_PAR, data = xgb.DMatrix(xgb_mat(dd), label = dd$y), nrounds = 1000, verbose = 0)
    xgb.save(mx, file.path(MODEL_DIR, paste0('xgb_', ind, '.ubj')))
    dh <- copy(dd)[, `:=`(rym = factor(rym), rdow = factor(rdow))]
    mh <- bam(FORM, data = dh, method = 'fREML', discrete = TRUE, nthreads = N_THREADS)
    saveRDS(list(model = mh, rym_levels = levels(dh$rym)), file.path(MODEL_DIR, paste0('hgam_', ind, '.rds')))
    cat(sprintf('  %-16s 학습 %.0f초\n', ind, as.numeric(difftime(Sys.time(), t0, units = 'secs'))))
  }
  saveRDS(inds, file.path(MODEL_DIR, 'industries.rds'))
  # 기본 입력용: 날짜 × 지역의 실제 날씨·달력 (시나리오의 출발점)
  fwrite(unique(d[, .(date, region, dow, is_holiday, is_chuseok_break, is_month_end, tmax_day, rain_sum_day)]),
         file.path(MODEL_DIR, 'calendar_weather.csv'), bom = TRUE)
}

# 2. 예측 함수 -----------------------------------------------------------------------------
.cache <- new.env()
load_models <- function() {
  if (!is.null(.cache$inds)) return(invisible())
  .cache$inds <- readRDS(file.path(MODEL_DIR, 'industries.rds'))
  .cache$xgb  <- setNames(lapply(.cache$inds, function(i) xgb.load(file.path(MODEL_DIR, paste0('xgb_', i, '.ubj')))), .cache$inds)
  .cache$hgam <- setNames(lapply(.cache$inds, function(i) readRDS(file.path(MODEL_DIR, paste0('hgam_', i, '.rds')))), .cache$inds)
}

# newdata: date, region, tmax_day, rain_sum_day (필수) + dow / is_holiday / is_chuseok_break / is_month_end (선택)
# industries: 예측할 업종 (기본: 17개 전부)
# method: 'xgboost' / 'hgam' / 'ensemble'
predict_sales <- function(newdata, industries = NULL, method = c('xgboost', 'hgam', 'ensemble')) {
  method <- match.arg(method); load_models()
  x <- prep(newdata)
  if (any(is.na(x$month_f))) warning('7~12월이 아닌 날짜가 있어요. 학습 범위 밖이라 XGBoost도 믿기 어려워요.')
  inds <- if (is.null(industries)) .cache$inds else industries
  rbindlist(lapply(inds, function(ind) {
    out <- copy(x)[, industry := ind]
    p_x <- if (method != 'hgam') predict(.cache$xgb[[ind]], xgb.DMatrix(xgb_mat(x))) else NA_real_
    p_h <- NA_real_
    if (method != 'xgboost') {
      h <- .cache$hgam[[ind]]; ok <- x$rym %in% h$rym_levels
      if (!all(ok)) warning(ind, ': HGAM은 학습에 없던 연도·월을 예측 못 해요 (', sum(!ok), '행 NA)')
      p_h <- rep(NA_real_, nrow(x))
      if (any(ok)) p_h[ok] <- as.numeric(predict(h$model, x[ok]))
    }
    p <- switch(method, xgboost = p_x, hgam = p_h, ensemble = (p_x + p_h) / 2)
    out[, `:=`(pred_log = p, pred_amount = pmax(expm1(p), 0))]
    out[, .(date, region, industry, tmax_day, rain_sum_day = if ('rain_sum_day' %in% names(out)) rain_sum_day else expm1(rain_log),
            pred_log, pred_amount)]
  }))
}

# 3. 실행 예시 ------------------------------------------------------------------------------
if (sys.nframe() == 0L) {
  if (!file.exists(file.path(MODEL_DIR, 'industries.rds'))) { cat('업종별 모델 학습 중...\n'); train_models() }
  cw <- fread(file.path(MODEL_DIR, 'calendar_weather.csv'), colClasses = list(character = 'dow'))
  OUT <- Sys.getenv('OUT_DIR', 'predict_out'); dir.create(OUT, showWarnings = FALSE)

  # 예시 1: 2025-08-13 강남 (실제 77mm 비) — 실제 날씨 vs 비 안 옴 vs 30mm
  base <- cw[date == as.IDate('2025-08-13') & region == '강남']
  sc <- rbindlist(list(copy(base)[, 시나리오 := '실제 날씨(77mm)'],
                       copy(base)[, `:=`(rain_sum_day = 0,  시나리오 = '비 0mm')],
                       copy(base)[, `:=`(rain_sum_day = 30, 시나리오 = '비 30mm')]))
  p1 <- rbindlist(lapply(split(sc, sc$시나리오), function(s) predict_sales(s, method = 'hgam')[, 시나리오 := s$시나리오[1]]))
  t1 <- dcast(p1, industry ~ 시나리오, value.var = 'pred_amount')
  t1[, `:=`(`77mm 감소(%)` = round(100 * (`실제 날씨(77mm)` / `비 0mm` - 1), 1),
            `30mm 감소(%)` = round(100 * (`비 30mm` / `비 0mm` - 1), 1))]
  for (v in c('비 0mm', '비 30mm', '실제 날씨(77mm)')) set(t1, j = v, value = round(t1[[v]] / 1e6))   # 백만 원
  fwrite(t1[order(`77mm 감소(%)`)], file.path(OUT, 'example_gangnam_20250813.csv'), bom = TRUE)
  cat('\n[예시 1] 2025-08-13 강남, 날씨 시나리오별 업종 예측 매출 (백만 원, HGAM)\n'); print(t1[order(`77mm 감소(%)`)])

  # 예시 2: 직접 만든 입력 — 포천시, 2025년 8월 둘째 주 토요일, 34℃
  new <- data.table(date = '2025-08-09', region = '포천시', tmax_day = 34, rain_sum_day = c(0, 10, 30, 80))
  p2 <- predict_sales(new, industries = c('스포츠시설', '음식점', '숙박'), method = 'ensemble')
  p2 <- dcast(p2, industry ~ rain_sum_day, value.var = 'pred_amount')
  setnames(p2, -1, paste0('비 ', names(p2)[-1], 'mm'))
  for (v in names(p2)[-1]) set(p2, j = v, value = round(p2[[v]] / 1e6))
  fwrite(p2, file.path(OUT, 'example_pocheon_custom.csv'), bom = TRUE)
  cat('\n[예시 2] 포천시 2025-08-09(토), 34℃, 강수별 예측 매출 (백만 원, 앙상블)\n'); print(p2)

  # 예시 3: 모든 지역 × 업종, 2025-08-13 실제 날씨로 예측 vs 실제
  act <- fread(DATA_PATH, encoding = 'UTF-8', integer64 = 'double', colClasses = list(character = 'ksic_group'))[
    cell_used == 1 & as.IDate(date) == as.IDate('2025-08-13'), .(region, industry, amount)]
  nd <- cw[date == as.IDate('2025-08-13')]
  p3 <- merge(merge(predict_sales(nd, method = 'xgboost')[, .(region, industry, tmax_day, rain_sum_day, XGBoost = pred_amount)],
                    predict_sales(nd, method = 'hgam')[, .(region, industry, HGAM = pred_amount)], by = c('region', 'industry')),
              act, by = c('region', 'industry'))
  cat(sprintf('\n[예시 3] 2025-08-13 전 지역 x 업종 (학습에 포함된 날이라 참고용): WAPE XGBoost %.1f%%, HGAM %.1f%%\n',
              100 * p3[, sum(abs(amount - XGBoost)) / sum(amount)], 100 * p3[, sum(abs(amount - HGAM)) / sum(amount)]))
  fwrite(p3[, .(region, industry, tmax_day, rain_sum_day, XGBoost = round(XGBoost), HGAM = round(HGAM), 실제 = amount)],
         file.path(OUT, 'example_all_20250813.csv'), bom = TRUE)
}
