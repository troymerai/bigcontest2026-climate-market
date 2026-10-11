f0_categories_v2 <- c('region','industry','cell','dow','month')
f0_continuous_v2 <- c('trend','yearN','tmax_day','rain_log')
f0_binary_v2 <- c('is_holiday','is_chuseok_break','cd1','cd2','cd3','is_month_end')
f0_inputs_v2 <- c(f0_categories_v2,f0_continuous_v2,f0_binary_v2)
f0_tree_inputs_v2 <- c('region','industry','dow','month','is_holiday','is_chuseok_break','chuseok_day','is_month_end','trend','yearN','tmax_day','rain_log')
build_io_panel_v2 <- function(d) {
 stopifnot(is.character(d$ksic_group),all(is.finite(d$amount)),all(d$amount>=0))
 p<-d[c('date','data','region','industry','ksic_group','amount','year','month','dow','is_holiday','is_chuseok_break','chuseok_day','is_month_end','tmax_day','rain_sum_day','heat','rain','rain_strong','cold','humid','any_ev','normal_day','cell_used','is_filled')]
 p$date<-as.Date(p$date); p$ds<-ifelse(p$data=='경기','GG','GC')
 p$cell<-paste(p$region,p$industry,sep='_')
 p$y<-log1p(p$amount); p$rain_log<-log1p(p$rain_sum_day)
 p$trend<-as.numeric(p$date-as.Date(paste0(p$year,'-07-01')))
 p$yearN<-p$year-2022L
 for(i in 1:3)p[[paste0('cd',i)]]<-as.integer(p$chuseok_day==i)
 for(v in f0_categories_v2)p[[v]]<-as.character(p[[v]])
 p
}
select_f0_inputs_v2 <- function(p) {
 stopifnot(all(f0_inputs_v2 %in% names(p)))
 p[f0_inputs_v2]
}
make_variable_manifest_v2 <- function(d) {
 m<-data.frame(variable=names(d),storage_type=vapply(d,function(x)class(x)[1],''),semantic_type=NA_character_,role='auxiliary_excluded',reason='F0에서 사용하지 않음; 확장 후보는 PHASE 3에서 검토')
 m$semantic_type<-ifelse(vapply(d,is.numeric,logical(1)),'continuous_or_count','categorical')
 binary<-c('is_filled','is_weekend','is_holiday','is_offday','is_chuseok_break','is_month_end','heat','rain','rain_strong','humid','cold','any_ev','normal_day','cell_used')
 m$semantic_type[m$variable %in% binary]<-'binary'
 m$semantic_type[m$variable %in% c('year','month','dow','chuseok_day')]<-'categorical_or_ordinal_calendar'
 m$semantic_type[m$variable %in% c('cnt','day_idx','week')]<-'count_or_index'
 m$semantic_type[m$variable=='date']<-'date'
 set<-function(v,role,reason){ii<-m$variable %in% v; m$role[ii]<<-role; m$reason[ii]<<-reason}
 set('amount','target_raw','y=log1p(amount); 입력 금지')
 set(c('date','data'),'key_metadata','분할/도메인 식별; 직접 예측 입력 아님')
 set(c('region','industry','dow','month'),'F0_categorical','모델별 범주 효과; 수준은 학습에서만 추정')
 set(c('tmax_day','is_holiday','is_chuseok_break','is_month_end'),'F0_input','기존 입력과 비교 가능')
 set('rain_sum_day','F0_transform_source','rain_log=log1p(mm); 원 변수와 중복 입력 금지')
 set('year','F0_transform_source','GG는 yearN=year-2022; GC는 상수로 제외')
 set('chuseok_day','F0_transform_source','통계모델 cd1/cd2/cd3, 트리는 기존 번호 사용')
 set('ksic_group','redundant_identifier','문자형 유지; industry와 중복되어 F0에서 제외')
 set('cnt','target_leakage_excluded','같은 날 거래 건수는 매출과 동시 결정')
 set(grep('^amount_',names(d),value=TRUE),'target_leakage_excluded','같은 날 목표 매출의 연령/성별/시간대 분해; 정답 누수')
 set(c('is_filled','cell_used'),'selection_metadata','현재 고정 대상 정의; 타깃 기반 표시이므로 X 제외')
 set(c('cv_fold','holdout'),'split_metadata','검증 역할 표시; X 제외')
 set(c('heat','rain','rain_strong','cold'),'event_evaluation','기본은 평가 subset; 기존 M1_dummy만 기상 입력으로 별도 허용')
 set(c('humid','any_ev','normal_day'),'event_evaluation','평가 전용; 습도 결측 관련 대표성 유의')
 set('temp_main','duplicate_weather_excluded','tmax_day와 중복')
 set(c('is_weekend','is_offday'),'redundant_calendar_excluded','dow/is_holiday와 중복')
 set(c('day_idx','week'),'index_metadata','연도별 공백과 인덱스 의미가 달라 직접 입력 제외; 날짜에서 trend 재생성')
 m
}
