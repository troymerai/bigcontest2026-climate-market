# No fitting. Pure functions for reproducible, date-grouped interpolation CV.
make_split_v2 <- function(d, K=5L, seed=2026L) {
 stopifnot(K>=2L, !anyDuplicated(paste(d$data,d$region,d$industry,d$date)))
 required<-c('data','date','region','industry','year','month','cv_fold','holdout')
 stopifnot(all(required %in% names(d)))
 ds<-ifelse(d$data=='경기','GG',ifelse(d$data=='강남·춘천','GC',NA_character_))
 stopifnot(!anyNA(ds),all(d$year==as.integer(format(as.Date(d$date),'%Y'))),all(d$month==as.integer(format(as.Date(d$date),'%m'))))
 role<-ifelse(ds=='GG' & d$year==2025L,'final_holdout','development')
 stopifnot(all(d$holdout[ds=='GG' & d$year==2025L]=='시험'),all(d$holdout[ds=='GG' & d$year!=2025L]=='학습'))
 eligible<-unique(data.frame(ds=ds[role=='development'],date=as.character(d$date[role=='development']),year=d$year[role=='development'],month=d$month[role=='development']))
 eligible<-eligible[order(eligible$ds,eligible$year,eligible$month,eligible$date),]
 eligible$stratum<-ifelse(eligible$ds=='GC',sprintf('GC_month_%02d',eligible$month),sprintf('GG_%04d_%02d',eligible$year,eligible$month))
 # One date must never be assigned in two independent eligible strata.
 # Currently GC is 2025, GG development is 2022:2024, hence no shared eligible dates.
 if(anyDuplicated(eligible$date))stop('Eligible domains share dates: global date grouping must be redesigned before splitting')
 hadseed<-exists('.Random.seed',envir=.GlobalEnv,inherits=FALSE)
 if(hadseed) oldseed<-get('.Random.seed',envir=.GlobalEnv)
 oldkind<-RNGkind(); on.exit({do.call(RNGkind,as.list(oldkind)); if(hadseed)assign('.Random.seed',oldseed,envir=.GlobalEnv)else if(exists('.Random.seed',envir=.GlobalEnv,inherits=FALSE))rm('.Random.seed',envir=.GlobalEnv)})
 RNGkind('Mersenne-Twister','Inversion','Rejection'); set.seed(seed)
 eligible$fold<-NA_integer_
 for(domain in sort(unique(eligible$ds))){
  offset<-0L
  for(stratum in sort(unique(eligible$stratum[eligible$ds==domain]))){
   ii<-which(eligible$ds==domain & eligible$stratum==stratum)
   shuffled<-ii[sample.int(length(ii))]
   eligible$fold[shuffled]<-(seq_along(ii)-1L+offset)%%K+1L
   offset<-(offset+length(ii))%%K
  }
 }
 pos<-match(paste(ds,d$date),paste(eligible$ds,eligible$date))
 ans<-data.frame(row_id=seq_len(nrow(d)),data=d$data,ds=ds,region=d$region,industry=d$industry,date=as.character(d$date),year=d$year,month=d$month,role=role,stratum=eligible$stratum[pos],fold=eligible$fold[pos],old_cv_fold=d$cv_fold,old_holdout=d$holdout)
 ans$stratum[role=='final_holdout']<-'GG_2025_holdout'
 attr(ans,'seed')<-seed; attr(ans,'K')<-K
 ans
}
outer_indices_v2 <- function(split, ds, fold, K=5L) {
 if(!ds %in% c('GC','GG') || length(fold)!=1L || is.na(fold) || !fold %in% seq_len(K))stop('Invalid domain/fold')
 eligible<-split$ds==ds & split$role=='development' & !is.na(split$fold)
 tr<-which(eligible & split$fold!=fold); va<-which(eligible & split$fold==fold)
 if(!length(tr)||!length(va))stop('Empty training/validation set')
 stopifnot(!length(intersect(split$date[tr],split$date[va])),!any(split$ds[tr]=='GG' & split$year[tr]==2025L),!any(split$ds[va]=='GG' & split$year[va]==2025L))
 list(train=tr,validation=va)
}
final_train_indices_v2 <- function(split,ds) {
 if(!ds %in% c('GC','GG'))stop('Invalid domain')
 which(split$ds==ds & split$role=='development')
}
holdout_indices_v2 <- function(split) which(split$ds=='GG' & split$role=='final_holdout')
inner_indices_v2 <- function(split,ds,outer_fold,inner_fold,K_inner=3L,seed=2026L) {
 if(!inner_fold %in% seq_len(K_inner))stop('Invalid inner fold')
 oi<-outer_indices_v2(split,ds,outer_fold)
 tr<-split[oi$train,]
 d<-data.frame(data=tr$data,date=tr$date,region=tr$region,industry=tr$industry,year=tr$year,month=tr$month,cv_fold=tr$old_cv_fold,holdout=tr$old_holdout)
 local<-make_split_v2(d,K=K_inner,seed=seed+as.integer(outer_fold))
 ii<-outer_indices_v2(local,ds,inner_fold,K=K_inner)
 result<-list(train=oi$train[ii$train],validation=oi$train[ii$validation],seed=seed+as.integer(outer_fold),K_inner=K_inner)
 stopifnot(!any(c(result$train,result$validation) %in% oi$validation),all(split$role[c(result$train,result$validation)]=='development'))
 result
}
