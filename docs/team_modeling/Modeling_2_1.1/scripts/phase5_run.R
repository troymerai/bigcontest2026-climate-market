source('C:/2026 빅콘테스트/Modeling_2/scripts/experiments_common_v2.R',encoding='UTF-8')
state<-readRDS(file.path(v2_root,'cache','phase4_checkpoint.rds'));sel<-state$freeze$selection
stopifnot(identical(state$freeze$selection_hash,tools::md5sum(file.path(v2_root,'tables','model_selection_v2.csv'))))
cat('PHASE 5 START',as.character(Sys.time()),'\nFixed selected parameters; no holdout-based tuning\n')
weather_configs<-list()
for(ds in c('GC','GG')){
 z<-state$freeze$shortlist[state$freeze$shortlist$ds==ds & state$freeze$shortlist$config_id %in% unique(c(sel$config_id[sel$ds==ds],'linear_F0_S0')),]
 z$role<-ifelse(z$config_id %in% sel$config_id[sel$ds==ds],'selected_predictor','F0_linear_reference');weather_configs[[ds]]<-z
}
weather_configs<-do.call(rbind,weather_configs);write_table_v2(weather_configs,'weather_analysis_models_v2.csv')
abl<-list();ablruns<-list()
oof<-readRDS(file.path(v2_root,'cache','phase4_oof_predictions.rds'))
for(i in seq_len(nrow(weather_configs))){
 cfg<-as.list(weather_configs[i,]);ds<-cfg$ds
 for(f in 1:5){
  job<-paste(ds,f,cfg$config_id,sep='_');cv<-readRDS(file.path(v2_root,'cache','phase4',paste0(job,'.rds')))
  cache<-file.path(v2_root,'cache','phase5',paste0(job,'_nowx.rds'))
  if(file.exists(cache)){r<-readRDS(cache);if(!identical(r$signature,code_signature_v2))r<-NULL}else r<-NULL
  if(is.null(r)){
   cat('ABLATION',job,as.character(Sys.time()),'\n');start<-proc.time()[3L]
   r<-tryCatch({
    ii<-outer_indices_v2(split_v2,ds,f);tr<-build_features_v2(base_v2,lag_index_v2,ii$train,ii$train,cfg$feature);va<-build_features_v2(base_v2,lag_index_v2,ii$validation,ii$train,cfg$feature)
    obj<-fit_model_v2(tr,cfg,cv$params,weather=FALSE,seed=2026L+f);pp<-predict_model_v2(obj,va)
    pr<-prediction_frame_v2(ii$validation,pp,cfg,ds,f,'cv_nowx');list(status='ok',predictions=pr,error='',seconds=proc.time()[3L]-start)
   },error=function(e)list(status='failed',predictions=NULL,error=conditionMessage(e),seconds=proc.time()[3L]-start))
   r$signature<-code_signature_v2;saveRDS(r,cache)
  }
  ablruns[[length(ablruns)+1L]]<-data.frame(job=job,status=r$status,seconds=r$seconds,error=r$error)
  if(r$status=='ok')abl[[length(abl)+1L]]<-r$predictions
  write_table_v2(do.call(rbind,ablruns),'weather_ablation_run_status.csv');gc(FALSE)
 }
}
abl<-do.call(rbind,abl);saveRDS(abl,file.path(v2_root,'cache','phase5_ablation_predictions.rds'))
with<-oof[oof$protocol=='strict' & oof$variant=='raw' & paste(oof$ds,oof$config_id) %in% paste(weather_configs$ds,weather_configs$config_id),]
with$weather<-'with';abl$weather<-'without'
both<-rbind(with,abl)
abt<-aggregate_metrics_v2(both,c('ds','config_id','weather'));write_table_v2(abt,'weather_ablation_v2.csv')
abe<-list();for(e in c('ev','heat','rain','rain_strong','cold','normal_day')){z<-aggregate_metrics_v2(both[both[[e]]==1L,],c('ds','config_id','weather'));z$event<-e;abe[[e]]<-z};write_table_v2(do.call(rbind,abe),'weather_ablation_by_event_v2.csv')
scenarios<-data.frame(scenario=c('기온 25→30℃','기온 30→33℃','기온 30→35℃','기온 33→34℃','기온 34→35℃','강수 0→5mm','강수 0→10mm','강수 0→30mm','강수 0→50mm','한파 대리: 최고기온 5→0℃'),variable=c(rep('tmax_day',5),rep('rain_sum_day',4),'tmax_day'),from=c(25,30,30,33,34,0,0,0,0,5),to=c(30,33,35,34,35,5,10,30,50,0),months=c(rep('7,8',5),rep('7,8,9',4),'12'),scenario_type=c(rep('heat',5),'rain','rain','heavy_rain_proxy','heavy_rain_proxy','cold_tmax_proxy'))
write_table_v2(scenarios,'weather_scenario_spec_v2.csv')
bootstrap_bg_v2<-function(pct,amount0,amount1,dates,B=300L){
 blocks<-floor((as.integer(as.Date(dates))-as.integer(as.Date('1970-01-05')))/7L)
 u<-sort(unique(blocks));b<-match(blocks,u)
 n<-as.numeric(table(factor(b,levels=seq_along(u))));es<-as.numeric(rowsum(pct,b,reorder=FALSE)[as.character(seq_along(u)),1L]);a0<-as.numeric(rowsum(amount0,b,reorder=FALSE)[as.character(seq_along(u)),1L]);a1<-as.numeric(rowsum(amount1,b,reorder=FALSE)[as.character(seq_along(u)),1L])
 if(length(u)<2L)return(c(lo=NA_real_,hi=NA_real_,lo_amount=NA_real_,hi_amount=NA_real_,n_blocks=length(u)))
 draws<-replicate(B,{ii<-sample.int(length(u),length(u),replace=TRUE);c(mean=sum(es[ii])/sum(n[ii]),amount=if(sum(a0[ii])>0)100*(sum(a1[ii])/sum(a0[ii])-1)else NA_real_)})
 c(lo=unname(quantile(draws[1,],.025)),hi=unname(quantile(draws[1,],.975)),lo_amount=unname(quantile(draws[2,],.025,na.rm=TRUE)),hi_amount=unname(quantile(draws[2,],.975,na.rm=TRUE)),n_blocks=length(u))
}
effects<-list();supportrows<-list();set.seed(2026L)
for(i in seq_len(nrow(weather_configs))){
 cfg<-as.list(weather_configs[i,]);ds<-cfg$ds;key<-paste(ds,cfg$config_id,sep='_');final<-state$finalfits[[key]];stopifnot(!is.null(final))
 obj<-load_model_v2(final$modelpath);trids<-final_train_indices_v2(split_v2,ds)
 bg<-build_features_v2(base_v2,lag_index_v2,trids,trids,cfg$feature)
 smear<-if(sel$ds[sel$config_id==cfg$config_id & sel$ds==ds][1L] %in% ds && sel$variant[sel$config_id==cfg$config_id & sel$ds==ds][1L]=='smearing')final$smear else 1
 if(!is.finite(smear))smear<-1
 for(j in seq_len(nrow(scenarios))){
  sc<-scenarios[j,];mons<-as.integer(strsplit(sc$months,',',fixed=TRUE)[[1L]]);q<-bg[as.integer(bg$month) %in% mons,]
  a<-q;b<-q
  if(sc$variable=='rain_sum_day'){a$rain_log<-log1p(sc$from);b$rain_log<-log1p(sc$to)}else{a$tmax_day<-sc$from;b$tmax_day<-sc$to}
  if(cfg$feature=='F2')stopifnot(identical(a[lag_names_v2],b[lag_names_v2]))
  pa<-predict_model_v2(obj,a);pb<-predict_model_v2(obj,b)
  amt0<-pmax(expm1(pa+log(smear)),0);amt1<-pmax(expm1(pb+log(smear)),0)
  pct<-100*expm1(pb-pa)
  exact_pct<-ifelse(amt0>0,100*(amt1/amt0-1),NA_real_)
  stopifnot(all(is.finite(pct)))
  for(r in unique(q$region)){
   wx<-q[q$region==r,];wx<-wx[!duplicated(wx$date),]
   if(sc$variable=='rain_sum_day'){nf<-sum(abs(wx$rain_log-log1p(sc$from))<=0.3);nt<-sum(abs(wx$rain_log-log1p(sc$to))<=0.3);rangeok<-log1p(sc$from)>=min(wx$rain_log)&&log1p(sc$to)<=max(wx$rain_log)}else{nf<-sum(abs(wx$tmax_day-sc$from)<=1);nt<-sum(abs(wx$tmax_day-sc$to)<=1);rangeok<-min(sc$from,sc$to)>=min(wx$tmax_day)&&max(sc$from,sc$to)<=max(wx$tmax_day)}
   supportrows[[length(supportrows)+1L]]<-data.frame(ds=ds,role=cfg$role,config_id=cfg$config_id,scenario=sc$scenario,region=r,n_from=nf,n_to=nt,in_range=rangeok,support_ok=nf>=5L&&nt>=5L&&rangeok)
  }
  groups<-split(seq_len(nrow(q)),q$cell)
  for(ii in groups){
   ci<-bootstrap_bg_v2(pct[ii],amt0[ii],amt1[ii],q$date[ii]);r<-q$region[ii[1L]]
   sp<-supportrows[[length(supportrows)-length(unique(q$region))+match(r,unique(q$region))]]
   effects[[length(effects)+1L]]<-data.frame(ds=ds,role=cfg$role,config_id=cfg$config_id,model=cfg$model,feature=cfg$feature,scenario=sc$scenario,scenario_type=sc$scenario_type,region=r,industry=q$industry[ii[1L]],cell=q$cell[ii[1L]],eff_pct_log_ratio=mean(pct[ii]),eff_pct_exact_amount=mean(exact_pct[ii],na.rm=TRUE),eff_pct_amount_weighted=if(sum(amt0[ii])>0)100*(sum(amt1[ii])/sum(amt0[ii])-1)else NA_real_,lo=ci['lo'],hi=ci['hi'],lo_amount=ci['lo_amount'],hi_amount=ci['hi_amount'],n_rows=length(ii),n_dates=length(unique(q$date[ii])),n_blocks=ci['n_blocks'],support_ok=sp$support_ok,n_from=sp$n_from,n_to=sp$n_to,bootstrap_B=300L,ci_scope='background_week_blocks_fixed_model_not_fit_uncertainty')
  }
  cat('SCENARIO',ds,cfg$config_id,sc$scenario,'\n')
 }
 rm(obj);gc(FALSE)
}
effects<-do.call(rbind,effects);rownames(effects)<-NULL;support<-do.call(rbind,supportrows)
write_table_v2(effects,'weather_effect_v2.csv');write_table_v2(support,'weather_scenario_support_v2.csv')
old<-read.csv(file.path(dirname(v2_root),'Modeling_1','tables','scenario_effects_by_model.csv'),fileEncoding='UTF-8')
map<-c(linear='M2_linear',enet='M3_enet',lgb='M8_lgb',xgb='M7_xgb',cat='M9_cat',gam='M4_gam',hgamC='M5_hgamC',naive_mean='M0_naive',recent4='M0_naive')
effects$old_model<-unname(map[effects$model])
comparison<-merge(effects,old[,c('ds','scenario','region','industry','model','eff_pct','support_ok')],by.x=c('ds','scenario','region','industry','old_model'),by.y=c('ds','scenario','region','industry','model'),all.x=TRUE,suffixes=c('_v2','_old'))
comparison$delta_pp<-comparison$eff_pct_log_ratio-comparison$eff_pct
comparison$comparison_limit<-ifelse(comparison$ds=='GG','old_weather_fit_and_background_include_2025_new_fit_2022_2024;not_pure_model_change','same_2025_period;different_feature_or_model_estimand_if_F2')
write_table_v2(comparison,'weather_effect_comparison.csv')
comp<-list()
for(g in split(seq_len(nrow(old)),interaction(old[c('ds','region','scenario','model')],drop=TRUE))){
 q<-old[g,];kept<-q[q$industry!='종합병원',]
 comp[[length(comp)+1L]]<-data.frame(ds=q$ds[1L],region=q$region[1L],scenario=q$scenario[1L],model=q$model[1L],old_all_mean_industry_effect=mean(q$eff_pct),old_no_hospital_mean_industry_effect=mean(kept$eff_pct),n_industry_before=nrow(q),n_industry_after=nrow(kept),hospital_only_delta_pp=mean(kept$eff_pct)-mean(q$eff_pct),weighting='equal_industry_weight_not_regional_sales_weight',interpretation='fixed_old_fits_composition_only;retained_cell_effects_unchanged')
}
write_table_v2(do.call(rbind,comp),'weather_hospital_composition_only.csv')
trusted<-effects[effects$support_ok & effects$n_blocks>=8L,];trusted<-trusted[order(trusted$role,trusted$scenario,trusted$eff_pct_log_ratio),]
write_table_v2(trusted,'weather_vulnerability_supported_v2.csv')
saveRDS(list(effects=effects,comparison=comparison,support=support,ablation=abt),file.path(v2_root,'cache','phase5_checkpoint.rds'))
cat('PHASE 5 COMPUTATIONS COMPLETE\n')
