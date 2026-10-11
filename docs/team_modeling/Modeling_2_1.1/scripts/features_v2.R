# Calendar and true-date lag features. Full source index contains no target values.
make_feature_base_v2 <- function(p) {
 d<-as.data.frame(p); d$row_id<-seq_len(nrow(d))
 d$day_month<-as.integer(format(d$date,'%d'))
 next_month<-as.Date(format(d$date+32L,'%Y-%m-01'))
 # Correct next month for every day, including July 1 + 32 days.
 next_month<-as.Date(format(as.Date(format(d$date,'%Y-%m-01'))+32L,'%Y-%m-01'))
 d$month_start3<-as.integer(d$day_month<=3L)
 d$month_end3<-as.integer(as.integer(next_month-d$date)<=3L)
 d$pay_window25<-as.integer(abs(d$day_month-25L)<=2L)
 cal<-unique(d[c('ds','date','is_holiday')]); stopifnot(!anyDuplicated(paste(cal$ds,cal$date)))
 ck<-paste(cal$ds,as.integer(cal$date))
 d$holiday_before1<-cal$is_holiday[match(paste(d$ds,as.integer(d$date)+1L),ck)]
 d$holiday_after1<-cal$is_holiday[match(paste(d$ds,as.integer(d$date)-1L),ck)]
 cal<-cal[order(cal$ds,cal$date),]; cal$holiday_run_len<-0L
 for(ds in unique(cal$ds)){
  ii<-which(cal$ds==ds); z<-cal[ii,]; groups<-cumsum(c(TRUE,diff(as.integer(z$date))!=1L | z$is_holiday[-1L]!=z$is_holiday[-nrow(z)]))
  sizes<-table(groups); cal$holiday_run_len[ii]<-ifelse(z$is_holiday==1L,as.integer(sizes[as.character(groups)]),0L)
 }
 d$holiday_run_len<-cal$holiday_run_len[match(paste(d$ds,d$date),paste(cal$ds,cal$date))]
 d
}
lag_days_v2 <- sort(unique(c(7:14,21L,28L)))
make_lag_index_v2 <- function(p) {
 keys<-paste(p$ds,p$cell,as.integer(p$date)); stopifnot(!anyDuplicated(keys))
 ix<-vapply(lag_days_v2,function(k)match(paste(p$ds,p$cell,as.integer(p$date)-k),keys),integer(nrow(p)))
 colnames(ix)<-paste0('d',lag_days_v2); ix
}
lag_names_v2 <- c('lag7_y','lag14_y','lag21_y','lag28_y','same_dow4_mean_y','same_dow4_median_y','t7_t13_mean_y')
calendar_names_v2 <- c('day_month','month_start3','month_end3','pay_window25','holiday_before1','holiday_after1','holiday_run_len')
feature_names_v2 <- function(feature='F0',weather=TRUE) {
 cats<-c('region','industry','cell','dow','month')
 nums<-c('trend','yearN',if(weather)c('tmax_day','rain_log'))
 bins<-c('is_holiday','is_chuseok_break','cd1','cd2','cd3','is_month_end')
 if(feature %in% c('F1','F2')){nums<-c(nums,'day_month','holiday_run_len');bins<-c(bins,'month_start3','month_end3','pay_window25','holiday_before1','holiday_after1')}
 if(feature=='F2'){nums<-c(nums,lag_names_v2); bins<-c(bins,paste0(lag_names_v2,'_available'))}
 list(categorical=cats,continuous=nums,binary=bins,all=c(cats,nums,bins))
}
build_features_v2 <- function(base,lag_index,query_ids,available_ids,feature='F0',protocol='strict') {
 stopifnot(feature %in% c('F0','F1','F2'),protocol %in% c('strict','operational'))
 d<-base[query_ids,,drop=FALSE]
 if(feature!='F2')return(d)
 allowed<-rep(FALSE,nrow(base)); allowed[available_ids]<-TRUE
 src<-lag_index[query_ids,,drop=FALSE]
 keep<-matrix(FALSE,nrow(src),ncol(src)); known<-!is.na(src); keep[known]<-allowed[src[known]]
 src[!keep]<-NA_integer_
 vals<-matrix(NA_real_,nrow(src),ncol(src),dimnames=list(NULL,colnames(src))); ok<-!is.na(src);vals[ok]<-base$amount[src[ok]]
 for(k in c(7,14,21,28))d[[paste0('lag',k,'_y')]]<-log1p(vals[,paste0('d',k)])
 same<-vals[,paste0('d',c(7,14,21,28)),drop=FALSE]
 means<-rowMeans(same,na.rm=TRUE);means[!is.finite(means)]<-NA_real_
 meds<-apply(same,1L,function(x)if(all(is.na(x)))NA_real_ else median(x,na.rm=TRUE))
 week<-rowMeans(vals[,paste0('d',7:13),drop=FALSE],na.rm=TRUE);week[!is.finite(week)]<-NA_real_
 d$same_dow4_mean_y<-log1p(means);d$same_dow4_median_y<-log1p(meds);d$t7_t13_mean_y<-log1p(week)
 for(v in lag_names_v2)d[[paste0(v,'_available')]]<-as.integer(is.finite(d[[v]]))
 attr(d,'lag_protocol')<-protocol; d
}
feature_test_v2 <- function(base,ix,split) {
 tests<-list(); add<-function(n,p,detail='')tests[[length(tests)+1L]]<<-data.frame(test=n,passed=isTRUE(p),detail=detail)
 for(j in seq_along(lag_days_v2)){
  k<-lag_days_v2[j]; q<-which(!is.na(ix[,j])); src<-ix[q,j]
  add(paste0('lag',k,'_exact_dates_and_same_cell'),all(as.integer(base$date[q]-base$date[src])==k & base$cell[q]==base$cell[src] & base$ds[q]==base$ds[src]))
  add(paste0('lag',k,'_no_future_sources'),all(base$date[src]<base$date[q]))
 }
 add('annual_gap_not_linked_by_row_lag',all(is.na(ix[base$ds=='GG' & as.integer(format(base$date,'%d'))<=7 & format(base$date,'%m')=='07','d7'])))
 for(ds in c('GC','GG')){
  ii<-outer_indices_v2(split,ds,1L)
  a<-build_features_v2(base,ix,ii$validation,ii$train,'F2')
  bad<-base; bad$amount[ii$validation]<-1e25;bad$amount[holdout_indices_v2(split)]<-1e30
  b<-build_features_v2(bad,ix,ii$validation,ii$train,'F2')
  add(paste0(ds,'_strict_lags_ignore_validation_and_holdout_y'),identical(a[lag_names_v2],b[lag_names_v2]))
  for(k in c(7,14,21,28)){
   src<-ix[ii$validation,paste0('d',k)]; src[!src %in% ii$train]<-NA_integer_
   expected<-log1p(base$amount[src]);add(paste0(ds,'_lag',k,'_manual_match'),isTRUE(all.equal(a[[paste0('lag',k,'_y')]],expected)))
  }
 }
 do.call(rbind,tests)
}
