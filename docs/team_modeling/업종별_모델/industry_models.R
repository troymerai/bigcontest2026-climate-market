# 2026 빅콘테스트 - 업종별 날씨 효과 모델 (취약 업종 찾기)
#
# 업종마다 모델 1개 (17개). 각 모델에는 그 업종의 10개 지역(강남·춘천 2025, 경기 8개 시 2022~2025)이 다 들어감.
#   Y : log1p(그날 그 지역 그 업종 결제금액)
#   통제: 지역×연도×월, 지역×요일, 지역별 공휴일·추석 연휴·월말
#   날씨: s(최고기온) + s(log 강수)            -> 업종 공통 곡선
#        + s(최고기온, 지역, 'sz') + s(log 강수, 지역, 'sz') -> 지역별 차이
# 날씨는 원래 단위(℃, mm) 그대로. 지역 규모 차이는 log + 지역×연도×월 항이 흡수.
# 신뢰구간: 주 단위(같은 주 모든 지역을 한 묶음) 블록 부트스트랩, 스무딩 정도는 원 적합값으로 고정.
#
# 카드 매출 원자료가 들어가므로 GitHub에 올리지 말 것.

suppressPackageStartupMessages({ library(data.table); library(mgcv); library(ggplot2); library(parallel) })

DATA_PATH <- Sys.getenv('DATA_PATH', '지역_업종_날.csv')
OUT_DIR   <- Sys.getenv('OUT_DIR', 'Industry_out')
B         <- as.integer(Sys.getenv('B', '200'))       # 부트스트랩 횟수
N_CORES   <- as.integer(Sys.getenv('N_CORES', '2'))   # Windows는 1
FONT      <- Sys.getenv('FONT', if (Sys.info()[['sysname']] == 'Darwin') 'AppleGothic' else 'Noto Sans CJK KR')
SEED      <- 2026
dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

# 비교할 날씨 시나리오 (원래 단위) ----------------------------------------------------
SCEN <- data.table(
  sc    = c('heat33', 'heat35', 'rain10', 'rain30', 'cold0'),
  label = c('폭염: 최고기온 33℃ vs 25℃', '극한 폭염: 35℃ vs 25℃',
            '비: 10mm vs 0mm', '강한 비: 30mm vs 0mm', '추위: 최고기온 0℃ vs 10℃'),
  var   = c('tmax_day', 'tmax_day', 'rain_log', 'rain_log', 'tmax_day'),
  to    = c(33, 35, log1p(10), log1p(30), 0),
  from  = c(25, 25, 0, 0, 10))
MAIN <- c('heat33', 'rain30')   # 순위에 쓰는 대표 시나리오

# 1. 데이터 ----------------------------------------------------------------------------
d <- fread(DATA_PATH, encoding = 'UTF-8', colClasses = list(character = 'ksic_group'),
           integer64 = 'double')        # 매출을 64비트 정수로 읽으면 log 계산이 깨짐
d <- d[cell_used == 1]
d[, date := as.IDate(date)]
d[, `:=`(y        = log1p(amount),
         rain_log = log1p(rain_sum_day),
         ds       = fifelse(data == '강남·춘천', '강남·춘천', '경기'),
         region   = factor(region),
         rym      = factor(paste(region, year, month)),   # 지역×연도×월
         rdow     = factor(paste(region, dow)))]          # 지역×요일
# 부트스트랩 묶음: 그해 7/1부터 몇째 주 (두 자료의 week 번호 체계가 달라 새로 만듦)
d[, block := paste(year, as.integer(date - as.IDate(paste0(year, '-07-01'))) %/% 7)]
INDS <- sort(unique(d$industry)); REGS <- levels(d$region)

FORM <- y ~ rym + rdow + region:is_holiday + region:is_chuseok_break + region:is_month_end +
  s(tmax_day, k = 6) + s(rain_log, k = 5) +
  s(tmax_day, region, bs = 'sz', k = 5) + s(rain_log, region, bs = 'sz', k = 5)

# 2. 효과 계산: 한 지역의 같은 날 행에서 날씨만 바꿔 예측 차이를 봄 -------------------------
#    (다른 항은 같으므로 차이 = 날씨 곡선의 차이)
region_template <- function(dd) {
  tp <- dd[, .SD[1], by = region]
  tp[, `:=`(tmax_day = 25, rain_log = 0)]   # 기본값: 25℃, 비 없음
  tp
}
effects <- function(m, tp) {
  out <- vector('list', nrow(SCEN))
  for (i in seq_len(nrow(SCEN))) {
    s <- SCEN[i]; a <- copy(tp); b <- copy(tp)
    set(a, j = s$var, value = s$to); set(b, j = s$var, value = s$from)
    delta <- predict(m, a) - predict(m, b)
    out[[i]] <- data.table(sc = s$sc, region = as.character(tp$region), delta = as.numeric(delta))
  }
  r <- rbindlist(out)
  rbind(r[, .(region = '전체(10개 지역 평균)', delta = mean(delta)), by = sc],
        r[, .(sc, region = ifelse(region %in% c('강남', '춘천'), '강남·춘천 평균', '경기 평균'), delta)][
          , .(delta = mean(delta)), by = .(sc, region)],
        r)
}
pct <- function(x) 100 * (exp(x) - 1)

# 3. 업종별 적합 + 부트스트랩 -------------------------------------------------------------
boot_one <- function(dd, sp, b) {
  set.seed(SEED + b)
  bl <- unique(dd$block)
  pick <- sample(bl, length(bl), replace = TRUE)
  idx <- split(seq_len(nrow(dd)), dd$block)[pick]
  db <- dd[unlist(idx, use.names = FALSE)]
  db[, `:=`(rym = droplevels(rym), rdow = droplevels(rdow))]
  m <- tryCatch(bam(FORM, data = db, sp = sp, discrete = TRUE, nthreads = 1), error = function(e) NULL)
  if (is.null(m)) return(NULL)
  e <- effects(m, region_template(db)); e[, b := b]; e
}

fit_industry <- function(ind, data, B) {
  dd <- data[industry == ind]
  dd[, `:=`(rym = droplevels(rym), rdow = droplevels(rdow))]
  m <- bam(FORM, data = dd, method = 'fREML', discrete = TRUE, nthreads = N_CORES)
  est <- effects(m, region_template(dd))
  bt <- if (B > 0) rbindlist(mclapply(seq_len(B), function(b) boot_one(dd, m$sp, b), mc.cores = N_CORES)) else NULL
  # 곡선 (그림용): 10개 지역 평균 곡선, 기준 25℃ / 0mm
  tp <- region_template(dd)
  grid_t <- seq(quantile(dd$tmax_day, .01), quantile(dd$tmax_day, .99), length.out = 40)
  grid_r <- seq(0, quantile(dd$rain_log, .995), length.out = 30)
  curve <- rbind(
    rbindlist(lapply(grid_t, function(v) { a <- copy(tp); a[, tmax_day := v]
      data.table(var = '최고기온(℃)', x = v, delta = mean(predict(m, a) - predict(m, tp))) })),
    rbindlist(lapply(grid_r, function(v) { a <- copy(tp); a[, rain_log := v]
      data.table(var = '일강수량(mm)', x = expm1(v), delta = mean(predict(m, a) - predict(m, tp))) })))
  list(est = est[, industry := ind], boot = if (!is.null(bt)) bt[, industry := ind],
       curve = curve[, industry := ind],
       fit = data.table(industry = ind, n = nrow(dd), n_date = uniqueN(dd$date),
                        R2 = summary(m)$r.sq, dev_expl = summary(m)$dev.expl,
                        resid_sd = sd(residuals(m))))
}

summarise_boot <- function(est, boot) {
  if (is.null(boot) || nrow(boot) == 0) return(est[, `:=`(pct = pct(delta))])
  s <- boot[, .(lo = quantile(delta, .025), hi = quantile(delta, .975),
                p = min(1, 2 * min((sum(delta <= 0) + 1) / (.N + 1), (sum(delta >= 0) + 1) / (.N + 1))),
                B_ok = .N), by = .(industry, sc, region)]
  r <- merge(est, s, by = c('industry', 'sc', 'region'))
  r[, `:=`(pct = pct(delta), pct_lo = pct(lo), pct_hi = pct(hi))]
  r
}

run_all <- function(data, B, tag) {
  cat(sprintf('[%s] %d개 업종, 부트스트랩 %d회\n', tag, length(INDS), B))
  res <- lapply(INDS, function(ind) { t0 <- Sys.time(); r <- fit_industry(ind, data, B)
    cat(sprintf('  %-16s %5.1f초\n', ind, as.numeric(difftime(Sys.time(), t0, units = 'secs')))); r })
  list(eff   = summarise_boot(rbindlist(lapply(res, `[[`, 'est')), rbindlist(lapply(res, `[[`, 'boot'))),
       curve = rbindlist(lapply(res, `[[`, 'curve')),
       fit   = rbindlist(lapply(res, `[[`, 'fit')))
}

main <- run_all(d, B, '전체 (경기 2022~2025 + 강남·춘천 2025)')
sens <- run_all(d[year == 2025], 0, '민감도: 2025년만')

# 4. 결과 표 ---------------------------------------------------------------------------
eff <- merge(main$eff, SCEN[, .(sc = sc, label)], by = 'sc')
# 다중비교 보정: 시나리오별로 17개 업종에 BH
eff[region == '전체(10개 지역 평균)', q := p.adjust(p, 'BH'), by = sc]
fwrite(eff[, .(업종 = industry, 시나리오 = label, 지역 = region, `변화(%)` = round(pct, 1),
              `95%CI_하한` = round(pct_lo, 1), `95%CI_상한` = round(pct_hi, 1),
              p = signif(p, 2), q = signif(q, 2))][order(시나리오, 지역, `변화(%)`)],
       file.path(OUT_DIR, 'effects_all.csv'), bom = TRUE)

tot <- eff[region == '전체(10개 지역 평균)']
wide <- dcast(tot, industry ~ sc, value.var = c('pct', 'pct_lo', 'pct_hi', 'q'))
fmt <- function(k) sprintf('%+.1f [%+.1f, %+.1f]%s', wide[[paste0('pct_', k)]], wide[[paste0('pct_lo_', k)]],
                           wide[[paste0('pct_hi_', k)]], ifelse(wide[[paste0('q_', k)]] < .10, ' *', ''))
s25 <- dcast(sens$eff[region == '전체(10개 지역 평균)'], industry ~ sc, value.var = 'pct')
gcgg <- dcast(eff[region %in% c('강남·춘천 평균', '경기 평균') & sc %in% MAIN],
              industry ~ sc + region, value.var = 'pct')
tab <- data.table(업종 = wide$industry,
                  `폭염 33℃ vs 25℃ (%)` = fmt('heat33'),
                  `극한 폭염 35℃ vs 25℃ (%)` = fmt('heat35'),
                  `비 10mm vs 0 (%)` = fmt('rain10'),
                  `강한 비 30mm vs 0 (%)` = fmt('rain30'),
                  `추위 0℃ vs 10℃ (%)` = fmt('cold0'))
tab <- merge(tab, s25[, .(업종 = industry, `[2025만] 폭염 33℃` = round(heat33, 1), `[2025만] 비 30mm` = round(rain30, 1))], by = '업종')
tab <- merge(tab, gcgg[, .(업종 = industry,
                          `[강남·춘천] 폭염` = round(`heat33_강남·춘천 평균`, 1), `[경기] 폭염` = round(`heat33_경기 평균`, 1),
                          `[강남·춘천] 비 30mm` = round(`rain30_강남·춘천 평균`, 1), `[경기] 비 30mm` = round(`rain30_경기 평균`, 1))], by = '업종')
tab <- merge(tab, main$fit[, .(업종 = industry, 행수 = n, R2 = round(R2, 3))], by = '업종')
ord <- tot[sc == 'rain30'][order(pct)]$industry
tab <- tab[match(ord, 업종)]
fwrite(tab, file.path(OUT_DIR, 'industry_summary.csv'), bom = TRUE)

# 취약 순위: 대표 시나리오(폭염 33℃, 비 30mm)에서 매출이 많이 줄어드는 순
rank <- dcast(tot[sc %in% MAIN], industry ~ sc, value.var = c('pct', 'q'))
rank[, `:=`(폭염_순위 = frank(pct_heat33), 비_순위 = frank(pct_rain30))]
rank[, 종합_순위 := frank(폭염_순위 + 비_순위, ties.method = 'min')]
fwrite(rank[order(종합_순위), .(업종 = industry, `폭염 33℃ (%)` = round(pct_heat33, 1), 폭염_q = signif(q_heat33, 2),
                             `비 30mm (%)` = round(pct_rain30, 1), 비_q = signif(q_rain30, 2), 폭염_순위, 비_순위, 종합_순위)],
       file.path(OUT_DIR, 'vulnerability_rank.csv'), bom = TRUE)

# 지역별 효과 (업종 × 지역, 대표 시나리오)
fwrite(dcast(eff[sc %in% MAIN & !grepl('평균', region)], industry + region ~ sc,
             value.var = 'pct')[, .(업종 = industry, 지역 = region, `폭염 33℃ (%)` = round(heat33, 1), `비 30mm (%)` = round(rain30, 1))],
       file.path(OUT_DIR, 'region_effects.csv'), bom = TRUE)
fwrite(main$fit, file.path(OUT_DIR, 'model_fit.csv'), bom = TRUE)
fwrite(main$curve, file.path(OUT_DIR, 'curves.csv'), bom = TRUE)
# 극단값 관측 지원: 시나리오 값 이상인 날이 지역별로 며칠 있었나
supp <- unique(d[, .(region, date, tmax_day, rain_sum_day)])[, .(`33℃ 이상` = sum(tmax_day >= 33), `35℃ 이상` = sum(tmax_day >= 35),
                     `10mm 이상` = sum(rain_sum_day >= 10), `30mm 이상` = sum(rain_sum_day >= 30), `0℃ 이하` = sum(tmax_day <= 0)), by = region]
fwrite(supp, file.path(OUT_DIR, 'weather_support_days.csv'), bom = TRUE)

# 5. 그림 ------------------------------------------------------------------------------
th <- theme_minimal(base_family = FONT, base_size = 11) + theme(panel.grid.minor = element_blank())
pf <- tot[sc %in% MAIN]
pf[, industry := factor(industry, levels = rev(ord))]
pf[, sig := ifelse(q < .10, 'FDR 10% 통과', '통과 못함')]
g1 <- ggplot(pf, aes(pct, industry, colour = sig)) +
  geom_vline(xintercept = 0, colour = 'grey50') +
  geom_pointrange(aes(xmin = pct_lo, xmax = pct_hi), size = .3) +
  facet_wrap(~ label, scales = 'free_x') +
  scale_colour_manual(values = c('FDR 10% 통과' = '#c0392b', '통과 못함' = 'grey55'), name = NULL) +
  labs(x = '매출 변화 (%), 95% 신뢰구간 (주 단위 블록 부트스트랩)', y = NULL,
       title = '업종별 날씨 효과 (10개 지역 평균)',
       subtitle = '같은 지역·같은 달·같은 요일 기준으로 날씨만 다를 때') + th + theme(legend.position = 'bottom')
ggsave(file.path(OUT_DIR, 'fig_industry_effects.png'), g1, width = 10, height = 6.5, dpi = 150, bg = 'white')

cv <- copy(main$curve)[, `:=`(pct = pct(delta), industry = factor(industry, levels = ord))]
for (v in unique(cv$var)) {
  g <- ggplot(cv[var == v], aes(x, pct)) + geom_hline(yintercept = 0, colour = 'grey60') +
    geom_line(colour = '#2c3e50', linewidth = .7) + facet_wrap(~ industry, ncol = 6) +
    labs(x = v, y = '매출 변화 (%)', title = paste0('업종별 ', v, ' 반응 곡선'),
         subtitle = if (grepl('기온', v)) '기준 25℃, 10개 지역 평균' else '기준 0mm, 10개 지역 평균') + th
  ggsave(file.path(OUT_DIR, paste0('fig_curve_', ifelse(grepl('기온', v), 'tmax', 'rain'), '.png')),
         g, width = 12, height = 6.5, dpi = 150, bg = 'white')
}
cat('완료:', OUT_DIR, '\n')
