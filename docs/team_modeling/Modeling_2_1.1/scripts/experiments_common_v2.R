source('C:/2026 빅콘테스트/Modeling_2/scripts/setup_v2.R',encoding='UTF-8')
for(n in c('io_v2.R','cv_v2.R','features_v2.R','model_adapters_v2.R'))source(file.path(v2_root,'scripts',n),encoding='UTF-8')
suppressPackageStartupMessages(library(mgcv))
options(warn=1)
for(p in c('cache/phase3','cache/phase4','cache/phase5','figures','models','reports','tables','logs'))dir.create(file.path(v2_root,p),recursive=TRUE,showWarnings=FALSE)
state_v2<-readRDS(file.path(v2_root,'cache','phase2_checkpoint.rds'))
base_v2<-make_feature_base_v2(state_v2$panel); split_v2<-state_v2$split
lag_index_v2<-make_lag_index_v2(base_v2)
code_signature_v2<-unname(tools::md5sum(file.path(v2_root,'scripts',c('features_v2.R','model_adapters_v2.R','experiments_common_v2.R'))))
write_table_v2<-function(d,n)write.csv(d,file.path(v2_root,'tables',n),row.names=FALSE,fileEncoding='UTF-8',na='')
metric_v2<-function(y,amount,pred_y,pred_amount=pmax(expm1(pred_y),0)){
 valid<-is.finite(y)&is.finite(amount)&is.finite(pred_y)&is.finite(pred_amount)&amount>=0
 n<-length(y); zero<-sum(valid & amount==0); pos<-valid&amount>0
 e<-pred_y[valid]-y[valid]; ea<-pred_amount[valid]-amount[valid]; den<-sum(amount[valid]); ape<-abs(pred_amount[pos]-amount[pos])/amount[pos];sst<-sum((y[valid]-mean(y[valid]))^2)
 data.frame(n_total=n,n_valid=sum(valid),n_invalid=sum(!valid),n_zero=zero,n_mape=sum(pos),WAPE=if(den>0)sum(abs(ea))/den else NA_real_,log_MAE=mean(abs(e)),log_RMSE=sqrt(mean(e^2)),MAPE=if(length(ape))mean(ape)else NA_real_,MdAPE=if(length(ape))median(ape)else NA_real_,R2_log=if(sst>0)1-sum(e^2)/sst else NA_real_,bias_log=mean(e),signed_error_ratio=if(den>0)sum(ea)/den else NA_real_,under_rate=mean(ea<0),amount_sum=den,absolute_error_sum=sum(abs(ea)))
}
aggregate_metrics_v2<-function(d,vars){
 if(!nrow(d))return(NULL)
 z<-split(seq_len(nrow(d)),interaction(d[vars],drop=TRUE,lex.order=TRUE))
 do.call(rbind,lapply(z,function(ii)cbind(d[ii[1L],vars,drop=FALSE],metric_v2(d$y[ii],d$amount[ii],d$pred_y[ii],d$pred_amount[ii]))))
}
prediction_frame_v2<-function(ids,pred,cfg,ds,fold,stage,protocol='strict',variant='raw',smear=1){
 d<-base_v2[ids,c('row_id','ds','region','industry','cell','date','year','amount','y','heat','rain','rain_strong','cold','humid','normal_day')]
 d$ev<-as.integer(d$heat==1|d$rain==1|d$rain_strong==1|d$cold==1)
 d$config_id<-cfg$config_id;d$model<-cfg$model;d$feature<-cfg$feature;d$scale<-cfg$scale;d$fold<-fold;d$stage<-stage;d$protocol<-protocol;d$variant<-variant;d$pred_y_base<-pred;d$smear_factor<-smear;d$pred_y<-pred+log(smear);d$pred_amount<-pmax(expm1(d$pred_y),0)
 stopifnot(all(is.finite(d$pred_y)),all(is.finite(d$pred_amount)));d
}
param_grid_v2<-function(model,small=FALSE){
 if(model=='enet')return(list(list(alpha=0.1,lambda=0.001),list(alpha=0.5,lambda=0.01)))
 if(model=='lgb')return(if(small)list(list(iterations=250L,leaves=15L,minleaf=20L))else list(list(iterations=400L,leaves=15L,minleaf=40L),list(iterations=800L,leaves=31L,minleaf=40L)))
 if(model %in% c('xgb','cat'))return(if(small)list(list(iterations=250L,depth=4L))else list(list(iterations=400L,depth=4L),list(iterations=800L,depth=6L)))
 list(list())
}
generic_inner_v2<-function(train_ids,ds,K=3L,seed=2026L){
 z<-split_v2[train_ids,];raw<-data.frame(data=z$data,date=z$date,region=z$region,industry=z$industry,year=z$year,month=z$month,cv_fold=z$old_cv_fold,holdout=z$old_holdout)
 local<-make_split_v2(raw,K,seed)
 lapply(seq_len(K),function(k){q<-outer_indices_v2(local,ds,k,K);list(train=train_ids[q$train],validation=train_ids[q$validation])})
}
tune_train_v2<-function(train_ids,cfg,ds,small=FALSE,seed=2026L,smearing=TRUE){
 stopifnot(all(split_v2$role[train_ids]=='development'),all(split_v2$ds[train_ids]==ds))
 grid<-param_grid_v2(cfg$model,small)
 # Screening: only Elastic Net uses two settings on one inner fold.
 # Final: 3 inner folds, all tunable settings, and train-only OOF smearing.
 needinner<-if(small)cfg$model=='enet' else cfg$model %in% c('enet','lgb','xgb','cat')
 inner<-if(needinner)generic_inner_v2(train_ids,ds,3L,seed)else list()
 if(small && length(inner))inner<-inner[1L]
 scores<-list();chosenpred<-list();fits<-0L
 if(needinner)for(g in seq_along(grid)){
  ip<-list()
  for(k in seq_along(inner)){
   trids<-inner[[k]]$train;vids<-inner[[k]]$validation
   tr<-build_features_v2(base_v2,lag_index_v2,trids,trids,cfg$feature)
   va<-build_features_v2(base_v2,lag_index_v2,vids,trids,cfg$feature)
   obj<-fit_model_v2(tr,cfg,grid[[g]],seed=seed+k);fits<-fits+1L
   pp<-predict_model_v2(obj,va);stopifnot(all(is.finite(pp)))
   ip[[k]]<-data.frame(row_id=vids,pred=pp,y=va$y,amount=va$amount)
   rm(obj);gc(FALSE)
  }
  ip<-do.call(rbind,ip);m<-metric_v2(ip$y,ip$amount,ip$pred)
  scores[[g]]<-data.frame(setting=g,WAPE=m$WAPE,log_MAE=m$log_MAE,parameters=paste(names(grid[[g]]),unlist(grid[[g]]),sep='=',collapse=';'))
  chosenpred[[g]]<-ip
 }
 if(length(scores)){scores<-do.call(rbind,scores);best<-which.min(scores$WAPE);ip<-chosenpred[[best]]}else{scores<-data.frame(setting=1L,WAPE=NA_real_,log_MAE=NA_real_,parameters='fixed_screening');best<-1L;ip<-NULL}
 tr<-build_features_v2(base_v2,lag_index_v2,train_ids,train_ids,cfg$feature)
 obj<-fit_model_v2(tr,cfg,grid[[best]],seed=seed);fits<-fits+1L
 smear<-if(small||!smearing)1 else if(!is.null(ip))mean(exp(ip$y-ip$pred)) else mean(exp(tr$y-predict_model_v2(obj,tr)))
 stopifnot(is.finite(smear),smear>0)
 list(object=obj,params=grid[[best]],tuning=scores,smear=smear,smearing_source=if(!is.null(ip))'inner_oof'else'training_residuals',n_fits=fits,inner_predictions=ip)
}
screening_configs_v2<-function(){
 rows<-list();add<-function(m,f,s){rows[[length(rows)+1L]]<<-data.frame(config_id=paste(m,f,s,sep='_'),model=m,feature=f,scale=s)}
 add('naive_mean','F0','none');add('naive_median','F0','none');add('recent4','F2','none')
 for(f in c('F0','F1','F2'))for(sc in c('S0','S1'))add('linear',f,sc)
 for(f in c('F0','F1','F2'))add('enet',f,'S0');add('enet','F2','S1')
 for(m in c('lgb','xgb','cat'))for(f in c('F0','F2'))add(m,f,'none')
 add('lgb','F1','none');add('gam','F0','none');add('hgamC','F0','none')
 do.call(rbind,rows)
}
