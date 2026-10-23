"""Food-only weekday-flow workflow and deployable Gangnam/Chuncheon allocation.
Observed target-dong sales are NEVER predictors. GG sales are supervision only.
"""
import os,sys,json,zipfile,time
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize
sys.stdout.reconfigure(encoding='utf-8')
R=Path(__file__).resolve().parent;O=R/'상권배분_유동필수_최종탐색_20261012'/'음식점_검증분리_실행';O.mkdir(parents=True,exist_ok=True);start=time.monotonic()
def log(*a):print(round(time.monotonic()-start,1),*a,flush=True)
def norm(v):
    v=np.maximum(np.asarray(v,float),0);return v/v.sum() if v.sum()>0 else np.ones(len(v))/len(v)
allp=pd.read_parquet(R/'common_dong_sales_flow/공통_행정동_날짜_업종.parquet')
p=allp[~allp.region.isin(['강남','춘천'])&allp.evaluation_eligible&allp.g.eq('561')].copy();p['y']=p.sales_observed.fillna(0);cities=sorted(p.region.unique());stock=[];definitions=[]
with zipfile.ZipFile(next((R.parent/'tmp/dataset_1005_inspection').glob('14_*.zip'))) as z:
    for city in cities:
        f=pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith(city+'_202510.csv'))),dtype=str).fillna('').drop_duplicates('상가업소번호')
        f['subtype']=f['표준산업분류코드'].str.replace(r'^[A-Z]','',regex=True);f=f[f.subtype.str.startswith('561')].copy();f['city']=city;f['dong_code']=f['행정동코드'];definitions.append(f[['subtype','표준산업분류명']].drop_duplicates());stock.append(f.groupby(['city','dong_code','subtype']).size().rename('n').reset_index())
stock=pd.concat(stock);codes=sorted(stock.subtype.unique());K=len(codes);fl=pd.read_parquet(R/'flow_allocation_pilot/gg_dong_monthly_weekday.parquet');fl.dong_code=fl.dong_code.astype(str);fl.month=fl.month.astype(str)
blocks=[]
for (city,month),q in p.groupby(['region','month']):
    mat=q.pivot(index='date',columns='dong_code',values='y').sort_index();st=q.drop_duplicates('dong_code').set_index('dong_code').reindex(mat.columns)
    C=stock[stock.city.eq(city)].pivot_table(index='dong_code',columns='subtype',values='n',aggfunc='sum').reindex(index=mat.columns,columns=codes).fillna(0).to_numpy(float)
    wf=fl[fl.region.eq(city)&fl.month.eq(month)].pivot(index='weekday',columns='dong_code',values='mean_hourly_population').reindex(index=range(7),columns=mat.columns).to_numpy(float);assert np.isfinite(wf).all()
    monthshare=norm(st.flow_value.to_numpy());ratio=np.array([norm(v)/np.maximum(monthshare,1e-10) for v in wf])[mat.index.dayofweek]
    blocks.append({'city':city,'month':month,'C':C,'ratio':ratio,'y':mat.to_numpy(),'dates':mat.index,'dongs':mat.columns,'st':st})
def train(bs,end):
    data=[];den=0
    for b in bs:
        y=b['y'][b['dates'].day<=end].sum(0);total=y.sum();data.append((b['C'],y/max(total,1),total));den+=total
    def objective(theta):
        co=np.exp(theta);value=0.;gradient=np.zeros(K)
        for C,y,total in data:
            w=C*co;raw=w.sum(1)+1e-8;prob=raw/raw.sum();r=prob-y;mag=np.sqrt(r*r+1e-8);value+=total/max(den,1)*mag.sum()
            jac=(w-prob[:,None]*w.sum(0))/raw.sum();gradient+=total/max(den,1)*(r/mag)@jac
        return value+.001*np.mean(theta**2),gradient+.002*theta/K
    result=minimize(objective,np.zeros(K),jac=True,method='L-BFGS-B',bounds=[(-5,5)]*K,options={'maxiter':400,'ftol':1e-10})
    assert result.success,result.message;return np.exp(result.x)
def weights(b,co,gamma):return np.array([norm(row) for row in (b['C']@co+1e-8)[None,:]*b['ratio']**gamma])
def measure(b,w,part):
    take=(b['dates'].day>=15)&(b['dates'].day<=21) if part=='validation' else b['dates'].day>=22
    yy=b['y'][take];yh=yy.sum(1)[:,None]*w[take];assert np.allclose(yh.sum(1),yy.sum(1),atol=.01);return abs(yh-yy).sum(),yy.sum(),yh,take
rows=[];dayrows=[];params=[];ablation=[];example=[];parent=pd.read_csv(R/'상권배분_추가실험_20261012/소분류학습_계수.csv',dtype={'g':str,'subtype':str});parent=parent[parent.g.eq('561')]
oldgamma=pd.read_csv(R/'상권배분_유동필수_최종탐색_20261012/기존혼합_요일평균/요일평균유동_선택설정.csv',dtype={'g':str});oldgamma=oldgamma[oldgamma.g.eq('561')].set_index('city').gamma
for city in cities:
    source=[b for b in blocks if b['city']!=city];target=[b for b in blocks if b['city']==city];fit=train(source,14);choices=[]
    for gamma in [.25,.5,1.,2.]:
        outcomes=[measure(b,weights(b,fit,gamma),'validation')[:2] for b in source];choices.append((sum(a for a,s in outcomes)/sum(s for a,s in outcomes),gamma))
    v,gamma=min(choices);co=train(source,21);params.append({'city':city,'g':'561','gamma':gamma,'source_validation_WAPE':v,'lambda':.001,'history_input':False})
    for b in target:
        for part in ['validation','test']:
            w=weights(b,co,gamma);e,s,yh,take=measure(b,w,part);rows.append({'method':'food_weekday_clean_validation','city':city,'g':'561','month':b['month'],'split':part,'absolute_error':e,'sales':s})
        eco=parent[parent.target_city.eq(city)].set_index('subtype').relative_weight.reindex(codes).to_numpy();assert np.isfinite(eco).all()
        for label,ga,coef in [('old_weekday_flow',float(oldgamma.loc[city]),eco),('old_subtype_no_flow',0.,eco),('clean_weekday_flow',gamma,co),('clean_subtype_no_flow',0.,co)]:
            e,s,_,_=measure(b,weights(b,coef,ga),'test');ablation.append({'method':label,'city':city,'g':'561','month':b['month'],'absolute_error':e,'sales':s})
        if city=='수원시' and b['month']=='202510':
            day=pd.Timestamp('2025-10-27');di=list(b['dates']).index(day);idx=[i for i,name in enumerate(b['st'].dong_name) if name.endswith(' 인계동')]
            if len(idx)==1:
                i=idx[0];base=b['C']@eco+1e-8;factor=b['ratio'][di]**float(oldgamma.loc[city]);score=base*factor;w=norm(score);total=b['y'][di].sum()
                example=[{'city':city,'dong_code':str(b['dongs'][i]),'dong_name':b['st'].iloc[i].dong_name,'date':str(day.date()),'industry':'음식점','weighted_store_score':float(base[i]),'weekday_ratio':float(b['ratio'][di,i]),'gamma':float(oldgamma.loc[city]),'flow_correction':float(factor[i]),'corrected_score':float(score[i]),'city_score_sum':float(score.sum()),'allocation_share':float(w[i]),'city_sales':float(total),'estimated_dong_sales':float(total*w[i]),'actual_dong_sales_for_evaluation_only':float(b['y'][di,i])}]
    log('CLEAN_FOLD',city,gamma)
pd.DataFrame(rows).to_parquet(O/'음식점_분리검증_평가.parquet',index=False);pd.DataFrame(params).to_csv(O/'음식점_분리검증_유동계수.csv',index=False,encoding='utf-8-sig');pd.DataFrame(ablation).to_parquet(O/'음식점_유동제거_비교.parquet',index=False);pd.DataFrame(example).to_csv(O/'수원_인계동_실제계산예시.csv',index=False,encoding='utf-8-sig')
# Shared deployment model. Fit14 selects gamma on source validation, refit21.
fit=train(blocks,14);choices=[]
for gamma in [.25,.5,1.,2.]:
    vals=[measure(b,weights(b,fit,gamma),'validation')[:2] for b in blocks];choices.append((sum(e for e,s in vals)/sum(s for e,s in vals),gamma))
v,gamma=min(choices);co=train(blocks,21)
model={'industry':'561','industry_name':'음식점','training_cities':cities,'subtype_coefficients':dict(zip(codes,co.tolist())),'gamma':gamma,'beta_monthly':0,'regularization':.001,'source_validation_WAPE':v,'history_input':False,'parameters_selected_on':'GG days1-14 fit,15-21 validation, refit1-21; no target-city/dong history predictors','flow_definition':'monthly weekday share divided by monthly overall share; weekday means not adverse-weather-day observations','formula':'score = sum(subtype_count * coefficient) * (weekday_population_share / monthly_population_share)^gamma; normalize by city score sum; multiply supplied city/industry/day amount'}
(O/'강남춘천_음식점_공통가중치모형.json').write_text(json.dumps(model,ensure_ascii=False,indent=2),encoding='utf-8')
# Clean target feature frame has no observed/estimated dong sales columns.
target=allp[allp.region.isin(['강남','춘천'])&allp.g.eq('561')][['region','dong_code','dong_name','month','flow_value']].drop_duplicates()
assert not target.duplicated(['region','dong_code','month']).any()
targetstock=[];unmatched=[]
with zipfile.ZipFile(next((R.parent/'tmp/dataset_1005_inspection').glob('06_*.zip'))) as z:
    for city,filename in [('강남','강남구_202510.csv'),('춘천','춘천시_202510.csv')]:
        f=pd.read_csv(z.open(filename),dtype=str).fillna('').drop_duplicates('상가업소번호');f['subtype']=f['표준산업분류코드'].str.replace(r'^[A-Z]','',regex=True);f=f[f.subtype.str.startswith('561')];f=f.assign(region=city,dong_code=f['행정동코드']);valid=set(target[target.region.eq(city)].dong_code)
        unmatched.append({'city':city,'food_store_rows':len(f),'store_rows_admin_code_not_in_target':int((~f.dong_code.isin(valid)).sum())});targetstock.append(f.groupby(['region','dong_code','subtype']).size().rename('n').reset_index())
targetstock=pd.concat(targetstock)
rawweek=pd.read_parquet(R/'flow_allocation_pilot/grid_benchmark_dimensions.parquet');rawweek=rawweek[rawweek.dimension.eq('wkdy')]
colmap={'FLOW_POP_CNT_MON':0,'FLOW_POP_CNT_TUS':1,'FLOW_POP_CNT_WED':2,'FLOW_POP_CNT_THU':3,'FLOW_POP_CNT_FRI':4,'FLOW_POP_CNT_SAT':5,'FLOW_POP_CNT_SUN':6}
week=rawweek.groupby(['region','dong_code','month','category'],as_index=False).dong_population.first();week['weekday']=week.category.map(colmap);assert week.weekday.notna().all()
card=pd.read_parquet(R/'team_table(종합병원_제외)/지역_업종_날.parquet');card=card[card.region.isin(['강남','춘천'])&card.ksic_group.eq('561')][['region','date','amount']].copy();card['date']=pd.to_datetime(card.date,errors='raise');assert not card.duplicated(['region','date']).any()
weightsout=[];staticinputs=[]
for (city,month),st in target.groupby(['region','month']):
    st=st.set_index('dong_code').sort_index();C=targetstock[targetstock.region.eq(city)].pivot_table(index='dong_code',columns='subtype',values='n',aggfunc='sum').reindex(index=st.index,columns=codes).fillna(0)
    monthly=norm(st.flow_value.to_numpy());wk=week[week.region.eq(city)&week.month.eq(month)].pivot(index='weekday',columns='dong_code',values='dong_population').reindex(index=range(7),columns=st.index).to_numpy(float);assert np.isfinite(wk).all() and (wk>=0).all()
    score=C.to_numpy()@co+1e-8
    for day in range(7):
        weekday=norm(wk[day]);ratio=weekday/np.maximum(monthly,1e-10);correction=ratio**gamma;final=norm(score*correction)
        for i,dong in enumerate(st.index):weightsout.append({'region':city,'dong_code':dong,'dong_name':st.iloc[i].dong_name,'month':month,'weekday':day,'g':'561','weighted_store_score':float(score[i]),'monthly_flow_share':float(monthly[i]),'weekday_flow_share':float(weekday[i]),'flow_ratio':float(ratio[i]),'flow_gamma':gamma,'allocation_share':float(final[i]),'target_dong_history_input':False})
    for i,dong in enumerate(st.index):staticinputs.append({'region':city,'dong_code':dong,'month':month,**{c:int(C.iloc[i][c]) for c in codes},'flow_value':float(st.iloc[i].flow_value)})
weight=pd.DataFrame(weightsout);assert np.allclose(weight.groupby(['region','month','weekday']).allocation_share.sum(),1)
card['month']=card.date.dt.strftime('%Y%m');card['weekday']=card.date.dt.dayofweek;assert not weight.duplicated(['region','month','weekday','dong_code']).any();pred=card.merge(weight,on=['region','month','weekday'],validate='many_to_many');assert not pred.duplicated(['region','date','dong_code']).any();pred['estimated_dong_sales']=pred.amount*pred.allocation_share
check=pred.groupby(['region','date']).estimated_dong_sales.sum().sort_index();truth=card.set_index(['region','date']).amount.sort_index();assert np.allclose(check,truth,rtol=1e-12,atol=.01)
weight.to_csv(O/'강남춘천_월별요일별_음식점_배분가중치.csv',index=False,encoding='utf-8-sig');pred.to_parquet(O/'강남춘천_음식점_행정동추정매출.parquet',index=False);pd.DataFrame(staticinputs).to_csv(O/'강남춘천_예측입력_점포유동만.csv',index=False,encoding='utf-8-sig')
audit={'target_dong_sales_columns_used_as_features':[],'target_input_columns':list(target.columns),'target_store_snapshot':'202510','target_flow_source':'provided 50m grid month/weekday values aggregated spatially to administrative dongs; no invented daily population','target_pop_dong_source':'grid_benchmark_dimensions.dong_population first per category, no pilot area/store population allocation used','target_city_amount_source':'team_table supplied city/industry/day amount; amount is coarse total being split, not past dong sales','target_rows':len(pred),'target_city_dates':len(card),'max_city_total_conservation_difference':float(abs(check-truth).max()),'unmatched_store_admin_codes':unmatched,'gg_evaluation_scope':'held-out-city card amounts are labels only; clean validation fits subtype weights on source1-14 before choosing weekday gamma on15-21','warning':'GG cross-city evaluation does not establish accuracy in Gangnam/Chuncheon; same-month averages permit retrospective allocation, not actual adverse-weather-day flow.'}
(O/'강남춘천_적용_검증기록.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(audit,ensure_ascii=False));log('FINISHED_SHARED_MODEL',gamma)
