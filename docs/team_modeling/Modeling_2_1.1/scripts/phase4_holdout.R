source('C:/2026 빅콘테스트/Modeling_2/scripts/experiments_common_v2.R',encoding='UTF-8')
freeze<-readRDS(file.path(v2_root,'cache','phase4_selection_frozen.rds'))
stopifnot(identical(freeze$selection_hash,tools::md5sum(file.path(v2_root,'tables','model_selection_v2.csv'))))
cat('PHASE 4 FINAL FITS; HOLDOUT SELECTION ALREADY FROZEN\n')
short<-freeze$shortlist;finalfits<-list();hpred<-list();tunes<-list();status<-list()
for(i in seq_len(nrow(short))){
 cfg<-as.list(short[i,]);ds<-cfg$ds;job<-paste(ds,'final',cfg$config_id,sep='_')
 cache<-file.path(v2_root,'cache','phase4',paste0(job,'.rds'));mp<-file.path(v2_root,'models',paste0(job,'.rds'))
 if(file.exists(cache)){r<-readRDS(cache);if(!identical(r$signature,code_signature_v2))r<-NULL}else r<-NULL
 if(is.null(r)){
  cat('FINAL_FIT',job,as.character(Sys.time()),'\n');start<-proc.time()[3L]
  r<-tryCatch({
   trids<-final_train_indices_v2(split_v2,ds);a<-tune_train_v2(trids,cfg,ds,small=FALSE,seed=2036L)
   save_model_v2(a$object,mp);pr<-NULL
   if(ds=='GG'){
    vids<-holdout_indices_v2(split_v2);nd<-build_features_v2(base_v2,lag_index_v2,vids,trids,cfg$feature)
    raw<-predict_model_v2(a$object,nd)
    pr<-rbind(prediction_frame_v2(vids,raw,cfg,ds,NA_integer_,'holdout'),prediction_frame_v2(vids,raw,cfg,ds,NA_integer_,'holdout',variant='smearing',smear=a$smear))
    if(cfg$feature=='F2'){
     op<-build_features_v2(base_v2,lag_index_v2,vids,which(base_v2$ds=='GG'),cfg$feature,'operational')
     po<-predict_model_v2(a$object,op)
     pr<-rbind(pr,prediction_frame_v2(vids,po,cfg,ds,NA_integer_,'holdout','operational'),prediction_frame_v2(vids,po,cfg,ds,NA_integer_,'holdout','operational','smearing',a$smear))
    }
   }
   list(status='ok',modelpath=mp,params=a$params,smear=a$smear,smearing_source=a$smearing_source,tuning=a$tuning,predictions=pr,n_fits=a$n_fits,error='',seconds=proc.time()[3L]-start)
  },error=function(e)list(status='failed',modelpath=mp,params=NULL,smear=NA_real_,smearing_source='',tuning=NULL,predictions=NULL,n_fits=NA_integer_,error=conditionMessage(e),seconds=proc.time()[3L]-start))
  r$signature<-code_signature_v2;saveRDS(r,cache)
 }
 status[[length(status)+1L]]<-data.frame(job=job,ds=ds,config_id=cfg$config_id,status=r$status,seconds=r$seconds,n_fits=r$n_fits,error=r$error)
 if(r$status=='ok'){
  finalfits[[paste(ds,cfg$config_id,sep='_')]]<-r
  if(!is.null(r$predictions))hpred[[length(hpred)+1L]]<-r$predictions
  z<-r$tuning;z$ds<-ds;z$config_id<-cfg$config_id;tunes[[length(tunes)+1L]]<-z
 }
 write_table_v2(do.call(rbind,status),'phase4_final_fit_status.csv');gc(FALSE)
}
hold<-do.call(rbind,hpred);write_table_v2(hold,'holdout_predictions_v2.csv');saveRDS(hold,file.path(v2_root,'cache','phase4_holdout_predictions.rds'))
hp<-aggregate_metrics_v2(hold,c('ds','config_id','model','feature','scale','stage','protocol','variant'));hp$scope<-'GG_2025_final_holdout'
write_table_v2(rbind(freeze$performance,hp),'performance_v2_all.csv');write_table_v2(do.call(rbind,tunes),'final_fit_tuning_v2.csv')
oof<-readRDS(file.path(v2_root,'cache','phase4_oof_predictions.rds'));allpred<-rbind(oof,hold)
for(g in c('region','industry','cell'))write_table_v2(aggregate_metrics_v2(allpred,c('ds','config_id','stage','protocol','variant',g)),paste0('performance_v2_by_',g,'.csv'))
ev<-list();for(e in c('ev','heat','rain','rain_strong','cold','humid','normal_day')){z<-aggregate_metrics_v2(allpred[allpred[[e]]==1L,],c('ds','config_id','stage','protocol','variant'));z$event<-e;ev[[e]]<-z}
write_table_v2(do.call(rbind,ev),'performance_v2_by_event.csv')
old<-read.csv(file.path(v2_root,'tables','old_performance_recomputed.csv'),fileEncoding='UTF-8');effects<-list()
oldmap<-c(linear='M2_linear',enet='M3_enet',lgb='M8_lgb',xgb='M7_xgb',cat='M9_cat',gam='M4_gam',hgamC='M5_hgamC',naive_mean='M0_naive')
for(i in seq_len(nrow(freeze$selection))){
 sel<-freeze$selection[i,];ds<-sel$ds
 for(stage in c('cv',if(ds=='GG')'holdout')){
  oldmodel<-unname(oldmap[sel$model]);if(length(oldmodel)!=1L||is.na(oldmodel))oldmodel<-'M0_naive'
  b<-old[old$ds==ds & old$split==stage & old$model==oldmodel & old$scope=='all_old',]
  a<-old[old$ds==ds & old$split==stage & old$model==oldmodel & old$scope=='exclude_hospital',]
  v<-if(stage=='cv')freeze$performance else hp
  n<-v[v$ds==ds & v$config_id==sel$config_id & v$variant==sel$variant & v$protocol=='strict' & v$scope==if(stage=='cv')'old_cv_common_rows'else'GG_2025_final_holdout',]
  if(nrow(b)&&nrow(a)&&nrow(n))effects[[length(effects)+1L]]<-data.frame(ds=ds,stage=stage,old_model=oldmodel,new_config=sel$config_id,variant=sel$variant,old_all_WAPE=b$WAPE,old_no_hospital_WAPE=a$WAPE,new_common_WAPE=n$WAPE,hospital_composition_delta=a$WAPE-b$WAPE,combined_model_feature_scaling_cv_delta=n$WAPE-a$WAPE,interpretation='second_delta_is_combined_not_pure_model_effect')
 }
}
write_table_v2(do.call(rbind,effects),'improvement_decomposition.csv')
stopifnot(identical(freeze$selection_hash,tools::md5sum(file.path(v2_root,'tables','model_selection_v2.csv'))))
saveRDS(list(freeze=freeze,finalfits=finalfits,holdout_performance=hp,performance=rbind(freeze$performance,hp)),file.path(v2_root,'cache','phase4_checkpoint.rds'))
cat('HOLDOUT PERFORMANCE\n');print(hp[,c('config_id','protocol','variant','WAPE','log_MAE')]);cat('PHASE 4 COMPLETE; NO RESELECTION AFTER HOLDOUT\n')
