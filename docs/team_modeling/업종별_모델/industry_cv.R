# 2026 빅콘테스트 - 업종별 예측 성능 비교 (HGAM vs XGBoost vs LightGBM)
#
# 업종마다 모델을 따로 적합 (17개 업종 x 3개 모델), 각 모델에 10개 지역이 다 들어감.
#   Y : log1p(그날 그 지역 그 업종 결제금액)
#   CV: 월 층화 · 날짜 단위 5겹 (seed 2026). 같은 날짜의 모든 지역은 같은 겹.
#       (연도×월마다 날짜를 섞어 5겹에 고르게 배정 -> 겹마다 모든 연도·월이 같은 비율)
#   모델:
#     기준     지역×요일 평균
#     HGAM     지역×연도×월 + 지역×요일 + 지역별 휴일·추석·월말 + s(기온) + s(강수) + 지역별 곡선 차이
#              (날씨 제외 버전 = 같은 식에서 곡선만 뺀 다중선형회귀)
#     XGBoost  지역·요일·월(원-핫) + 휴일·추석·월말 + 추세 + 연도 + 기온 + 강수
#     LightGBM 같은 X (지역·요일·월은 범주형으로)
#   트리 모델은 값의 순서만 쓰므로 스케일링이 결과에 영향이 없어 하지 않음.
#   하이퍼파라미터는 고정 (튜닝 없음): simple_modeling.R과 같음.
#
# 카드 매출 원자료가 들어가므로 GitHub에 올리지 말 것.

suppressPackageStartupMessages({ library(data.table); library(mgcv); library(xgboost); library(lightgbm); library(parallel) })

DATA_PATH <- Sys.getenv('DATA_PATH', '지역_업종_날.csv')
OUT_DIR   <- Sys.getenv('OUT_DIR', 'Industry_cv_out')
N_CORES   <- as.integer(Sys.getenv('N_CORES', '2'))   # Windows는 1
K_FOLD <- 5; SEED <- 2026
dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

# 1. 데이터 ----------------------------------------------------------------------------
d <- fread(DATA_PATH, encoding = 'UTF-8', colClasses = list(character = 'ksic_group'), integer64 = 'double')
d <- d[cell_used == 1]
d[, date := as.IDate(date)]
d[, `:=`(y        = log1p(amount),
         rain_log = log1p(rain_sum_day),
         trend    = as.numeric(date - as.IDate(paste0(year, '-07-01'))),
         ds       = fifelse(data == '강남·춘천', '강남·춘천', '경기'),
         region   = factor(region), dow = factor(dow), month_f = factor(month))]
d[, `:=`(rym = factor(paste(region, year, month)), rdow = factor(paste(region, dow)))]

# 2. 겹 나누기: 연도×월마다 날짜를 섞어 1~5겹에 돌아가며 배정 ---------------------------------
set.seed(SEED)
u <- unique(d[, .(date, year, month)])
u[, r := runif(.N)]; setorder(u, year, month, r)
u[, fold := ((seq_len(.N) - 1L) %% K_FOLD) + 1L, by = .(year, month)]
d <- merge(d, u[, .(date, fold)], by = 'date')
fwrite(dcast(u, year + month ~ fold, fun.aggregate = length, value.var = 'date'),
       file.path(OUT_DIR, 'fold_check.csv'), bom = TRUE)

# 3. 모델 ------------------------------------------------------------------------------
CAL <- 'rym + rdow + region:is_holiday + region:is_chuseok_break + region:is_month_end'
WXS <- 's(tmax_day, k = 6) + s(rain_log, k = 5) + s(tmax_day, region, bs = "sz", k = 5) + s(rain_log, region, bs = "sz", k = 5)'
F_HGAM <- as.formula(paste('y ~', CAL, '+', WXS))
F_LIN  <- as.formula(paste('y ~', CAL))

TREE_BASE <- c('region', 'dow', 'month_f', 'is_holiday', 'is_chuseok_break', 'is_month_end', 'trend', 'year')
WX <- c('tmax_day', 'rain_log')
XGB_PAR <- list(objective = 'reg:squarederror', eta = 0.05, max_depth = 8, min_child_weight = 5,
                subsample = 0.8, colsample_bytree = 0.8, nthread = 1)
LGB_PAR <- list(objective = 'regression', learning_rate = 0.05, num_leaves = 63, min_data_in_leaf = 20,
                feature_fraction = 0.9, bagging_fraction = 0.8, bagging_freq = 1, num_threads = 1, verbose = -1)
NROUNDS <- 1000

xgb_mat <- function(dt, vars) model.matrix(as.formula(paste('~', paste(vars, collapse = '+'), '- 1')), dt)
lgb_mat <- function(dt, vars) { m <- dt[, ..vars]
  for (v in intersect(c('region', 'dow', 'month_f'), vars)) set(m, j = v, value = as.integer(m[[v]]))
  as.matrix(m) }

fit_fold <- function(ind, k) {
  dd <- d[industry == ind]; tr <- dd[fold != k]; te <- dd[fold == k]
  out <- te[, .(industry, ds, region, date, fold, amount, y, heat, rain)]
  # 기준
  nv <- tr[, .(p = mean(y)), by = .(region, dow)]
  out[, 기준 := nv[te, on = .(region, dow)]$p]
  # HGAM / 다중선형(날씨 제외)
  t0 <- Sys.time()
  m <- bam(F_HGAM, data = tr, method = 'fREML', discrete = TRUE, nthreads = 1)
  out[, HGAM := as.numeric(predict(m, te))]
  out[, HGAM_noWX := as.numeric(predict(lm(F_LIN, data = tr), te))]
  tm <- c(HGAM = as.numeric(difftime(Sys.time(), t0, units = 'secs')))
  # 트리 (날씨 포함 / 제외)
  for (wx in c(TRUE, FALSE)) {
    vars <- c(TREE_BASE, if (wx) WX); sfx <- if (wx) '' else '_noWX'
    t0 <- Sys.time()
    mx <- xgb.train(params = XGB_PAR, data = xgb.DMatrix(xgb_mat(tr, vars), label = tr$y), nrounds = NROUNDS, verbose = 0)
    set(out, j = paste0('XGBoost', sfx), value = predict(mx, xgb.DMatrix(xgb_mat(te, vars))))
    t1 <- Sys.time()
    ml <- lgb.train(params = LGB_PAR, nrounds = NROUNDS,
                    data = lgb.Dataset(lgb_mat(tr, vars), label = tr$y,
                                       categorical_feature = intersect(c('region', 'dow', 'month_f'), vars)))
    set(out, j = paste0('LightGBM', sfx), value = predict(ml, lgb_mat(te, vars)))
    if (wx) tm <- c(tm, XGBoost = as.numeric(difftime(t1, t0, units = 'secs')),
                    LightGBM = as.numeric(difftime(Sys.time(), t1, units = 'secs')))
  }
  list(pred = out, time = data.table(industry = ind, fold = k, model = names(tm), sec = tm))
}

jobs <- CJ(ind = sort(unique(d$industry)), k = seq_len(K_FOLD))
cat(sprintf('%d개 업종 x %d겹 = %d개 작업\n', uniqueN(jobs$ind), K_FOLD, nrow(jobs)))
t_all <- Sys.time()
res <- mclapply(seq_len(nrow(jobs)), function(i) fit_fold(jobs$ind[i], jobs$k[i]), mc.cores = N_CORES)
cat('걸린 시간:', format(Sys.time() - t_all), '\n')
oof  <- rbindlist(lapply(res, `[[`, 'pred'))
tims <- rbindlist(lapply(res, `[[`, 'time'))
fwrite(oof, file.path(OUT_DIR, 'oof_predictions.csv'), bom = TRUE)

# 4. 평가 ------------------------------------------------------------------------------
MODELS <- c('기준', 'HGAM', 'XGBoost', 'LightGBM')
wape <- function(a, p) 100 * sum(abs(a - pmax(expm1(p), 0))) / sum(a)
long <- melt(oof, id.vars = c('industry', 'ds', 'region', 'date', 'fold', 'amount', 'y', 'heat', 'rain'),
             variable.name = 'col', value.name = 'pred')
long[, `:=`(model = sub('_noWX$', '', col), weather = !grepl('_noWX$', col))]
ev <- function(by) {
  a <- long[weather == TRUE, .(WAPE = wape(amount, pred), logMAE = mean(abs(y - pred)),
                               R2 = 1 - sum((y - pred)^2) / sum((y - mean(y))^2),
                               WAPE_이상기상일 = wape(amount[heat == 1 | rain == 1], pred[heat == 1 | rain == 1])), by = c(by, 'model')]
  b <- long[weather == FALSE, .(WAPE_날씨제외 = wape(amount, pred)), by = c(by, 'model')]
  r <- merge(a, b, by = c(by, 'model'), all.x = TRUE)
  r[, 날씨기여 := WAPE_날씨제외 - WAPE]
  r[, model := factor(model, levels = MODELS)]
  setorderv(r, c(by, 'model')); r
}
rnd <- function(x) { for (v in names(x)) if (is.numeric(x[[v]])) set(x, j = v, value = round(x[[v]], 3)); x }

by_ind <- ev('industry'); by_ds <- ev('ds'); by_all <- ev(character(0))
fwrite(rnd(by_ind), file.path(OUT_DIR, 'perf_by_industry_long.csv'), bom = TRUE)
fwrite(rnd(rbind(cbind(ds = '전체', by_all), by_ds)), file.path(OUT_DIR, 'perf_overall.csv'), bom = TRUE)

# 지역별: 행 단위 지표 + 지역 총매출 오차 + 지역·날짜 합계(업종 합친 그 지역 하루 매출)의 WAPE
by_reg <- ev(c('ds', 'region'))
tot_reg <- long[weather == TRUE, .(실제매출_억 = sum(amount) / 1e8, 예측매출_억 = sum(pmax(expm1(pred), 0)) / 1e8),
                by = .(ds, region, model)][, 총액오차_pct := 100 * (예측매출_억 / 실제매출_억 - 1)]
day_reg <- long[weather == TRUE, .(a = sum(amount), p = sum(pmax(expm1(pred), 0))), by = .(region, date, model)][
  , .(WAPE_지역일합계 = 100 * sum(abs(a - p)) / sum(a)), by = .(region, model)]
by_reg <- merge(merge(by_reg, tot_reg, by = c('ds', 'region', 'model')), day_reg, by = c('region', 'model'))
by_reg[, model := factor(model, levels = MODELS)]; setorder(by_reg, ds, region, model)
setcolorder(by_reg, c('ds', 'region', 'model'))
fwrite(rnd(by_reg), file.path(OUT_DIR, 'perf_by_region.csv'), bom = TRUE)

# 한눈에 보는 표: 업종 x 모델 WAPE, 가장 좋은 모델
wide <- dcast(by_ind, industry ~ model, value.var = 'WAPE')
wide[, 최고모델 := MODELS[-1][apply(as.matrix(.SD), 1, which.min)], .SDcols = MODELS[-1]]
wide <- merge(wide, dcast(by_ind[model != '기준'], industry ~ model, value.var = '날씨기여'),
              by = 'industry', suffixes = c('', '_날씨기여'))
setnames(wide, c('HGAM_날씨기여', 'XGBoost_날씨기여', 'LightGBM_날씨기여'),
         c('날씨기여_HGAM', '날씨기여_XGBoost', '날씨기여_LightGBM'), skip_absent = TRUE)
setnames(wide, 'industry', '업종')
fwrite(rnd(wide[order(HGAM)]), file.path(OUT_DIR, 'perf_by_industry.csv'), bom = TRUE)
fwrite(tims[, .(평균초 = round(mean(sec), 2)), by = model], file.path(OUT_DIR, 'fit_time.csv'), bom = TRUE)

# 지역별 성능
#  (1) 행 단위: 그 지역의 업종×날짜 예측 오차
#  (2) 지역 합: 그날 17개 업종 예측을 더한 "지역 총매출"의 오차
lw <- long[weather == TRUE]
lw[, amt_hat := pmax(expm1(pred), 0)]
reg_row <- lw[, .(WAPE = wape(amount, pred), logMAE = mean(abs(y - pred))), by = .(ds, region, model)]
tot <- lw[, .(amount = sum(amount), amt_hat = sum(amt_hat)), by = .(ds, region, date, model)]
reg_tot <- tot[, .(WAPE_지역합 = 100 * sum(abs(amount - amt_hat)) / sum(amount),
                   logMAE_지역합 = mean(abs(log1p(amount) - log1p(amt_hat)))), by = .(ds, region, model)]
reg <- merge(reg_row, reg_tot, by = c('ds', 'region', 'model'))
reg[, model := factor(model, levels = MODELS)]; setorder(reg, ds, region, model)
fwrite(rnd(reg), file.path(OUT_DIR, 'perf_by_region.csv'), bom = TRUE)
fwrite(tot[, .(ds, region, date, model, 실제_지역합 = amount, 예측_지역합 = round(amt_hat))],
       file.path(OUT_DIR, 'region_total_predictions.csv'), bom = TRUE)

print(rnd(rbind(cbind(ds = '전체', by_all), by_ds)))
print(rnd(wide[order(HGAM)]))
cat('완료:', OUT_DIR, '\n')
