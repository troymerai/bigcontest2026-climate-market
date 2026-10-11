fit_recipe_v2 <- function(tr,feature,scale='none',weather=TRUE) {
 spec<-feature_names_v2(feature,weather);x<-tr[spec$all]
 stopifnot(!any(grepl('^amount|^y$|^cnt$|^fold$',names(x))))
 stats1<-function(z){good<-is.finite(z);if(!any(good))return(list(median=0,mean=0,sd=1,all_missing=TRUE));med<-median(z[good]);z[!good]<-med;ss<-sd(z);list(median=med,mean=mean(z),sd=if(!is.finite(ss)||ss<1e-12)1 else ss,all_missing=FALSE)}
 global<-lapply(x[spec$continuous],stats1); regional<-list()
 if(scale=='S1')for(r in unique(as.character(tr$region))){
  ids<-which(tr$region==r); regional[[r]]<-lapply(spec$continuous,function(v){z<-tr[[v]][ids];if(sum(is.finite(z))<30L || sd(z,na.rm=TRUE)<1e-12 || !is.finite(sd(z,na.rm=TRUE)))return(global[[v]]);stats1(z)});names(regional[[r]])<-spec$continuous
 }
 cats<-lapply(x[spec$categorical],function(z)sort(unique(as.character(z))))
 bins<-lapply(x[spec$binary],function(z){good<-!is.na(z);stopifnot(all(z[good] %in% 0:1));if(!any(good))0L else as.integer(mean(z[good])>0.5)})
 list(spec=spec,scale=scale,global=global,regional=regional,categories=cats,binary_fill=bins)
}
bake_recipe_v2 <- function(o,d) {
 x<-d[o$spec$all]
 for(v in o$spec$continuous){
  z<-as.numeric(x[[v]])
  if(o$scale=='S1')for(r in unique(as.character(d$region))){ii<-which(d$region==r);st<-o$regional[[r]][[v]];if(is.null(st))st<-o$global[[v]];a<-z[ii];a[!is.finite(a)]<-st$median;z[ii]<-(a-st$mean)/st$sd}
  else {st<-o$global[[v]];z[!is.finite(z)]<-st$median;if(o$scale=='S0')z<-(z-st$mean)/st$sd}
  x[[v]]<-z
 }
 for(v in o$spec$binary){z<-x[[v]];z[is.na(z)]<-o$binary_fill[[v]];stopifnot(all(z %in% 0:1));x[[v]]<-as.integer(z)}
 for(v in o$spec$categorical){z<-as.character(x[[v]]);z[!z %in% o$categories[[v]]]<-o$categories[[v]][1L];x[[v]]<-factor(z,levels=o$categories[[v]])}
 x
}
calendar_terms_v2 <- function(x,pooled=FALSE,feature='F0') {
 bins<-c('is_holiday','is_chuseok_break','cd1','cd2','cd3','is_month_end')
 bins<-bins[vapply(x[bins],function(z)length(unique(z))>1,logical(1))]
 terms<-if(pooled)c('cell','cell:dow','cell:month','cell:trend',intersect(bins,c('cd1','cd2','cd3','is_month_end')),paste0('industry:',intersect(bins,c('is_holiday','is_chuseok_break'))))else c('dow','month','trend',bins)
 if(length(unique(x$yearN))>1)terms<-c(terms,if(pooled)'cell:yearN'else'yearN')
 if(feature %in% c('F1','F2'))terms<-c(terms,calendar_names_v2)
 if(feature=='F2')terms<-c(terms,lag_names_v2,paste0(lag_names_v2,'_available'))
 terms
}
fit_model_v2 <- function(tr,cfg,params=list(),weather=TRUE,seed=2026L) {
 model<-cfg$model;feature<-cfg$feature;scale<-cfg$scale
 if(model %in% c('naive_mean','naive_median','recent4')){
  groups<-split(seq_len(nrow(tr)),paste(tr$cell,tr$dow)); fun<-if(model=='naive_median')median else mean
  means<-vapply(groups,function(ii)fun(tr$y[ii]),0)
  cells<-vapply(split(tr$y,tr$cell),fun,0)
  return(list(kind=model,means=means,cells=cells,global=fun(tr$y),feature=feature))
 }
 rec<-fit_recipe_v2(tr,feature,scale,weather);x<-bake_recipe_v2(rec,tr)
 if(model=='linear'){
  fits<-list()
  for(cell in unique(as.character(tr$cell))){
   ii<-which(tr$cell==cell);z<-x[ii,,drop=FALSE]
   terms<-calendar_terms_v2(z,FALSE,feature)
   terms<-c(terms,if(weather)c('tmax_day','rain_log'))
   terms<-terms[vapply(terms,function(v)length(unique(z[[v]]))>1,logical(1))]
   z<-droplevels(z);f<-reformulate(terms); mm<-model.matrix(f,z)
   q<-qr(mm);cols<-sort(q$pivot[seq_len(q$rank)]);fit<-lm.fit(mm[,cols,drop=FALSE],tr$y[ii])
   fits[[cell]]<-list(formula=f,levels=lapply(z[vapply(z,is.factor,logical(1))],levels),columns=colnames(mm)[cols],coef=fit$coefficients)
  }
  o<-list(kind=model,recipe=rec,fits=fits,feature=feature)
 }else if(model=='enet'){
  terms<-calendar_terms_v2(x,TRUE,feature)
  if(weather)terms<-c(terms,'tmax_day','rain_log','industry:tmax_day','industry:rain_log',if(nlevels(x$region)>1)c('region:tmax_day','region:rain_log'))
  f<-reformulate(terms); mm<-Matrix::sparse.model.matrix(f,x)[,-1L,drop=FALSE]
  pf<-as.numeric(!grepl('^cell[^:]*$',colnames(mm)))
  alpha<-if(is.null(params$alpha))0.5 else params$alpha;lambda<-if(is.null(params$lambda))0.001 else params$lambda
  fit<-glmnet::glmnet(mm,tr$y,alpha=alpha,lambda=lambda,standardize=FALSE,penalty.factor=pf,thresh=1e-7,maxit=100000)
  o<-list(kind=model,recipe=rec,fit=fit,formula=f,columns=colnames(mm),lambda=lambda,feature=feature)
 }else if(model %in% c('gam','hgamC')){
  terms<-calendar_terms_v2(x,TRUE,feature); wx<-character()
  if(weather){wx<-c('s(tmax_day,k=5)','s(rain_log,k=4)');if(model=='hgamC'){
   wx<-c(wx,"s(tmax_day,industry,bs='sz',k=5)","s(rain_log,industry,bs='sz',k=4)")
   if(nlevels(x$region)>1)wx<-c(wx,"s(tmax_day,region,bs='sz',k=5)","s(rain_log,region,bs='sz',k=4)")
   wx<-c(wx,"s(tmax_day,cell,bs='re')","s(rain_log,cell,bs='re')")
  }}
  f<-as.formula(paste('y~',paste(c(terms,wx),collapse='+')));x$y<-tr$y
  fit<-mgcv::bam(f,data=x,method='fREML',discrete=TRUE,nthreads=2L,gc.level=1)
  o<-list(kind=model,recipe=rec,fit=fit,feature=feature)
 }else{
  # Tree adapters exclude redundant cell, use native categorical identifiers.
  x$cell<-NULL
  if(length(unique(tr$yearN))==1L)x$yearN<-NULL
  rounds<-if(is.null(params$iterations))250L else as.integer(params$iterations)
  if(model=='xgb'){
   catcols<-names(x)[vapply(x,is.factor,logical(1))]
   for(v in catcols)x[[v]]<-as.integer(x[[v]])-1L
   mat<-as.matrix(x);dm<-xgboost::xgb.DMatrix(mat,label=tr$y,feature_types=ifelse(colnames(mat) %in% catcols,'c','q'),nthread=4L)
   fit<-xgboost::xgb.train(params=list(objective='reg:squarederror',tree_method='hist',max_depth=if(is.null(params$depth))4L else params$depth,eta=0.05,subsample=0.8,colsample_bytree=0.9,nthread=4L,seed=seed),data=dm,nrounds=rounds,verbose=0)
   o<-list(kind=model,recipe=rec,fit=fit,columns=colnames(mat),catcols=catcols,feature=feature)
  }else if(model=='lgb'){
   catcols<-names(x)[vapply(x,is.factor,logical(1))];for(v in catcols)x[[v]]<-as.integer(x[[v]])-1L
   mat<-as.matrix(x);dat<-lightgbm::lgb.Dataset(mat,label=tr$y,categorical_feature=catcols)
   fit<-lightgbm::lgb.train(params=list(objective='regression',metric='l1',learning_rate=0.05,num_leaves=if(is.null(params$leaves))15L else params$leaves,min_data_in_leaf=if(is.null(params$minleaf))20L else params$minleaf,feature_fraction=0.9,bagging_fraction=0.8,bagging_freq=1L,num_threads=4L,verbosity=-1L,seed=seed,deterministic=TRUE,force_col_wise=TRUE),data=dat,nrounds=rounds,verbose=-1L)
   o<-list(kind=model,recipe=rec,fit=fit,columns=colnames(mat),catcols=catcols,feature=feature)
  }else if(model=='cat'){
   pool<-catboost::catboost.load_pool(x,label=tr$y)
   fit<-catboost::catboost.train(pool,NULL,list(loss_function='RMSE',iterations=rounds,depth=if(is.null(params$depth))4L else params$depth,learning_rate=0.05,l2_leaf_reg=3,random_seed=seed,thread_count=4L,logging_level='Silent',allow_writing_files=FALSE))
   o<-list(kind=model,recipe=rec,fit=fit,columns=names(x),feature=feature)
  }else stop('Unknown model')
 }
 o
}
predict_model_v2 <- function(o,nd) {
 if(o$kind %in% c('naive_mean','naive_median','recent4')){
  y<-unname(o$means[paste(nd$cell,nd$dow)]);bad<-!is.finite(y);y[bad]<-o$cells[nd$cell[bad]];y[!is.finite(y)]<-o$global
  if(o$kind=='recent4'){q<-nd$same_dow4_mean_y;ok<-is.finite(q);y[ok]<-q[ok]};return(as.numeric(y))
 }
 x<-bake_recipe_v2(o$recipe,nd)
 if(o$kind=='linear'){
  y<-rep(NA_real_,nrow(nd))
  for(cell in unique(as.character(nd$cell))){ii<-which(nd$cell==cell);f<-o$fits[[cell]];if(is.null(f))next;z<-x[ii,,drop=FALSE];for(v in names(f$levels))z[[v]]<-factor(as.character(z[[v]]),levels=f$levels[[v]]);mm<-model.matrix(f$formula,z);y[ii]<-as.numeric(mm[,f$columns,drop=FALSE]%*%f$coef)}
  return(y)
 }
 if(o$kind=='enet'){mm<-Matrix::sparse.model.matrix(o$formula,x)[,-1L,drop=FALSE];stopifnot(identical(colnames(mm),o$columns));return(as.numeric(predict(o$fit,newx=mm,s=o$lambda)))}
 if(o$kind %in% c('gam','hgamC'))return(as.numeric(predict(o$fit,newdata=x)))
 x$cell<-NULL;if(!'yearN' %in% o$columns)x$yearN<-NULL;x<-x[o$columns]
 if(o$kind %in% c('xgb','lgb')){for(v in o$catcols)x[[v]]<-as.integer(x[[v]])-1L;mat<-as.matrix(x);if(o$kind=='xgb')return(as.numeric(predict(o$fit,xgboost::xgb.DMatrix(mat,feature_types=ifelse(colnames(mat) %in% o$catcols,'c','q'),nthread=4L))));return(as.numeric(predict(o$fit,mat)))}
 as.numeric(catboost::catboost.predict(o$fit,catboost::catboost.load_pool(x)))
}
save_model_v2 <- function(o,path) {
 obj<-o; native<-paste0(path,'.native')
 if(o$kind=='xgb'){obj$fit<-xgboost::xgb.save.raw(o$fit);obj$packed<-TRUE}
 if(o$kind=='lgb'){obj$fit<-o$fit$save_model_to_string();obj$packed<-TRUE}
 if(o$kind=='cat'){native<-paste0(path,'.cbm');catboost::catboost.save_model(o$fit,native);obj$fit<-native;obj$packed<-TRUE}
 saveRDS(obj,path)
}
load_model_v2 <- function(path){o<-readRDS(path);if(isTRUE(o$packed)){if(o$kind=='xgb')o$fit<-xgboost::xgb.load.raw(o$fit);if(o$kind=='lgb')o$fit<-lightgbm::lgb.load(model_str=o$fit);if(o$kind=='cat')o$fit<-catboost::catboost.load_model(o$fit)};o}
