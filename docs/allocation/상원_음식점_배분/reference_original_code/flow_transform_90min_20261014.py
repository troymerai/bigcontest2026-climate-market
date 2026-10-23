"""Time-bounded flow-transform study. Target-city sales never select transformations.
UTC deadline is explicit. Only source-city spatial CV is evaluated during search.
All reported target tests are produced once after the search deadline.
"""
from pathlib import Path
from datetime import datetime,timezone
import json,time,os,itertools
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=Path(__file__).resolve().parent
src=ROOT/'food_flow_transfer_final_20261012.py'
exec(compile(src.read_text(encoding='utf-8').split('rows=[];dayrows=[];params=[];ablation=[];example=[];')[0],str(src),'exec'),globals())
from scipy.optimize import differential_evolution
from scipy.stats import rankdata
OUT=ROOT/'유동인구변환_90분집중실험_20261014';OUT.mkdir(exist_ok=True)
DEADLINE=datetime(2026,10,14,12,48,0,tzinfo=timezone.utc).timestamp()
if 'FLOW_SEARCH_SECONDS' in os.environ:DEADLINE=time.time()+float(os.environ['FLOW_SEARCH_SECONDS'])
elif DEADLINE<=time.time():DEADLINE=time.time()+4800
started=time.time();rng=np.random.default_rng(20261014)
mapping=pd.read_parquet(ROOT/'상권배분_고정지역_추가탐색_20261014/점포행정동코드_공간대조.parquet')
mapping['dong_code']=np.where(mapping.original_in_panel,mapping.old_code,mapping.spatial_code)
fixed=mapping[mapping.dong_code!=''].groupby(['city','dong_code','subtype']).size().rename('n').reset_index()
hour=pd.read_parquet(ROOT/'flow_allocation_pilot/gg_dong_monthly_hour.parquet')
age=pd.read_parquet(ROOT/'flow_allocation_pilot/gg_dong_monthly_sex_age.parquet')
for f in [hour,age]:f.dong_code=f.dong_code.astype(str);f.month=f.month.astype(str)
for b in blocks:
    b['C']=fixed[fixed.city.eq(b['city'])].pivot_table(index='dong_code',columns='subtype',values='n',aggfunc='sum').reindex(index=b['dongs'],columns=codes).fillna(0).to_numpy(float)
    b['H']=hour[(hour.region==b['city'])&(hour.month==b['month'])].pivot(index='dong_code',columns='hour',values='mean_hourly_population').reindex(index=b['dongs'],columns=range(24)).to_numpy(float)
    assert np.isfinite(b['H']).all() and (b['H']>=0).all()
    aa=age[(age.region==b['city'])&(age.month==b['month'])].pivot(index='dong_code',columns='sex_age',values='mean_hourly_population').reindex(b['dongs']).fillna(0)
    young=[c for c in aa.columns if ('20_29' in c or '30_39' in c)]
    adult=[c for c in aa.columns if any(s in c for s in ['20_29','30_39','40_49','50_59'])]
    assert len(young)==4 and len(adult)==8
    b['age20_39']=aa[young].sum(axis=1).to_numpy(float);b['age20_59']=aa[adult].sum(axis=1).to_numpy(float)

coefcache={}
def cofit(names,end):
    key=(tuple(sorted(names)),end)
    if key not in coefcache:coefcache[key]=train([b for b in blocks if b['city'] in names],end)
    return coefcache[key]

def pack(entries,validation):
    # Static features have one row per city-month-dong; observations refer to these rows.
    ss=[];obs=[];ys=[];gids=[];totals=[];labels=[];stat_offset=0;gid_offset=0;lr=[]
    for b,co in entries:
        n=len(b['dongs']);base=b['C']@co+1e-8;F=np.maximum(b['st'].flow_value.to_numpy(float),0)
        H=b['H'];area=np.maximum(b['st'].area_m2.to_numpy(float),1);count=b['C'].sum(1)
        # All temporal profiles are monthly averages, not actual particular-day counts.
        profiles=np.column_stack([F,H.mean(1),H[:,9:21].mean(1),H[:,11:15].mean(1),H[:,17:22].mean(1),H[:,8:19].mean(1),H.max(1),np.quantile(H,.75,axis=1),b['age20_39'],b['age20_59']])
        night=H[:,:6].mean(1)
        meta={'city':b['city'],'month':b['month'],'start':stat_offset,'end':stat_offset+n,
              'base':base,'count':count,'area':area,'profiles':profiles,'night':night,
              'dongs':list(map(str,b['dongs']))}
        ss.append(meta)
        take=((b['dates'].day>=15)&(b['dates'].day<=21)) if validation else b['dates'].day>=22
        yy=b['y'][take];ts=yy.sum(1);nd=len(ts)
        obs.extend(np.tile(np.arange(stat_offset,stat_offset+n),nd));ys.extend(yy.ravel());lr.extend(np.log(np.maximum(b['ratio'][take],1e-10)).ravel())
        gids.extend(np.repeat(np.arange(gid_offset,gid_offset+nd),n));totals.extend(ts)
        for ti,date in enumerate(b['dates'][take]):
            labels.extend((b['city'],str(date.date()),str(dc)) for dc in b['dongs'])
        stat_offset+=n;gid_offset+=nd
    return {'static':ss,'obs':np.array(obs,int),'y':np.array(ys,float),'lr':np.array(lr,float),
            'groups':np.array(gids,int),'total':np.array(totals,float),'labels':labels,'den':sum(totals)}

# Parameters: profile, background subtraction, power, log saturation,
# rank mixing, area normalization, per-store normalization, blend exponent,
# weekday strength, log weekday clip, population floor.
DEFAULT=np.array([0.,0.,1.,0.,0.,0.,0.,0.,.5,10.,0.])
BOUNDS=[(0,9.99),(0,1.25),(.2,2.),(0,4.),(0,1.),(0,1.),(0,1.),(-.5,1.),(0,2.),(.1,3.),(0,.2)]
FAMILIES={
 '시간대선택': [0,7,8],
 '야간기초활동차감': [0,1,7,8],
 '거듭제곱완화': [0,2,7,8],
 '로그포화': [0,3,7,8],
 '순위완화': [0,4,7,8],
 '면적당활동': [0,5,7,8],
 '점포당활동': [0,6,7,8],
 '요일극단값완화': [8,9,10],
 '통합변환': list(range(11)),
}
PROFILE_NAMES=['제공월평균','24시간평균','09~20시','11~14시','17~21시','08~18시','시간대최댓값','시간대75백분위','20~39세','20~59세']
def shares(data,param,noise=0):
    profile=int(param[0]);bg,power,sat,rankmix,areaexp,storeexp,beta,gamma,clip,floor=param[1:]
    scores=[]
    for s in data['static']:
        base=s['base'];v=s['profiles'][:,profile].copy()
        # Age-group profiles are separate marginals; no fabricated age-by-time cross-tab.
        if profile<8:v=np.maximum(v-bg*s['night'],0)
        elif bg>0:v=v/(1+bg)
        if noise:
            # Fixed deterministic shape perturbation, not a re-randomized objective.
            v=v*np.exp(noise*np.sin(np.arange(len(v))*1.618+int(s['month'][-2:])))
        v=v/np.maximum(s['area'],1)**areaexp/np.maximum(s['count'],1)**storeexp
        scale=np.median(v[v>0]) if (v>0).any() else 1.
        v=v/max(scale,1e-10)
        if sat>1e-4:v=np.log1p(sat*v)/sat
        v=np.maximum(v,1e-10)**power
        ranked=rankdata(v,method='average')/len(v)
        v=(1-rankmix)*norm(v)+rankmix*norm(ranked)
        v=(1-floor)*v+floor/len(v)
        bp=norm(base)
        # Geometric interpolation of store share and transformed flow share.
        logscore=np.log(np.maximum(bp,1e-12))+beta*np.clip(np.log(np.maximum(v,1e-12)/np.maximum(bp,1e-12)),-6,6)
        scores.extend(logscore)
    logits=np.array(scores)[data['obs']]+gamma*np.clip(data['lr'],-clip,clip)
    raw=np.exp(np.clip(logits,-40,40));den=np.bincount(data['groups'],weights=raw,minlength=len(data['total']))
    return raw/den[data['groups']]
def evaluate(data,param,noise=0):
    pred=shares(data,param,noise)*data['total'][data['groups']]
    return float(abs(pred-data['y']).sum()/data['den'])

targets=['수원시','안양시','포천시'];datasets={};baselines={};best={};records=[];calls=0;lastprogress=0;cycle=0
protocol={'started_utc':datetime.fromtimestamp(started,timezone.utc).isoformat(),
 'search_deadline_utc':datetime.fromtimestamp(DEADLINE,timezone.utc).isoformat(),
 'fixed_evaluation':['수원 영통구','수원 인계동','안양 만안구','포천시'],
 'industry':'561 음식점','test':'2025-07~12 매월22일~말일',
 'selection':'Each target city excluded completely. Within remaining 7 cities hold out each city, fit subtype coefficients on other 6 cities days1-14, validate held city days15-21. Target test not evaluated until search ends.',
 'baseline':'Absent store admin codes repaired spatially; valid codes preserved. Coefficient regularization .001.',
 'profiles':PROFILE_NAMES,'families':FAMILIES,
 'selection_penalty':'Primary source WAPE plus .0005*mean squared standardized parameter displacement. Robust candidates additionally tested under deterministic 10% and 20% flow perturbations.',
 'limitations':['Same 2025 dataset used in prior explorations; not pristine confirmatory test','Same-month marginal averages, not adverse-weather-day observations','No target-city sales are used for feature transformation or coefficient selection','No temporal demographic joint distribution is invented']}
(OUT/'실험사전설정.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
for target in targets:
    pool=[c for c in cities if c!=target];entries=[]
    for held in pool:
        co=cofit([c for c in pool if c!=held],14)
        entries.extend((b,co) for b in blocks if b['city']==held)
    data=pack(entries,True);datasets[target]=data;baselines[target]=evaluate(data,DEFAULT)
    best[target]={'objective':baselines[target],'source_WAPE':baselines[target],'param':DEFAULT.tolist(),'family':'기존요일보정','cycle':0}
    log('SOURCE_READY',target,baselines[target])

def progress(force=False):
    global lastprogress
    if force or time.time()-lastprogress>40:
        state={'utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.time()-started,'calls':calls,'cycle':cycle,'remaining_seconds':max(0,DEADLINE-time.time()),'baseline_source_WAPE':baselines,'best':best,'target_test_evaluated':False}
        (OUT/'진행상황.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({'status':'SEARCHING_SOURCE_ONLY','elapsed_min':round((time.time()-started)/60,1),'calls':calls,'cycle':cycle,'best_source_WAPE':{c:round(v['source_WAPE'],5) for c,v in best.items()}},ensure_ascii=False),flush=True)
        lastprogress=time.time()

class Deadline(Exception):pass
def objective(x,target,family,active,robust):
    global calls
    if time.time()>=DEADLINE:raise Deadline()
    param=DEFAULT.copy();param[active]=x
    data=datasets[target];err=evaluate(data,param)
    if robust:err=max(err,evaluate(data,param,.1),evaluate(data,param,-.1))
    scale=np.array([10,1.25,2,4,1,1,1,1.5,2,10,.2])
    penalty=.0005*np.mean(((param-DEFAULT)/scale)**2)
    score=err+penalty;calls+=1
    # Compare all accepted models under the same unperturbed criterion; robustness retained separately.
    clean=evaluate(data,param) if robust else err
    cleanobjective=clean+penalty
    if cleanobjective<best[target]['objective']:
        best[target]={'objective':cleanobjective,'source_WAPE':clean,'param':param.tolist(),'family':family,'cycle':cycle,'noise_robust_run':robust}
    progress()
    return score

# Fixed-grid reference candidates before stochastic optimization.
for target in targets:
    for profile,beta,gamma in itertools.product(range(10),[-.25,0,.1,.25,.5,.75,1.],[0,.25,.5,1.]):
        objective([profile,beta,gamma],target,'시간대기본그리드',[0,7,8],False)
progress(True)
try:
    while time.time()<DEADLINE:
        cycle+=1
        for family,active in FAMILIES.items():
            for target in targets:
                robust=cycle%2==0
                res=differential_evolution(lambda x:objective(x,target,family,active,robust),
                    [BOUNDS[i] for i in active],maxiter=35,popsize=8,tol=.0002,
                    polish=False,seed=20261014+cycle*101+targets.index(target),workers=1,updating='immediate')
                p0=DEFAULT.copy();p0[active]=res.x
                records.append({'target':target,'family':family,'cycle':cycle,'robust':robust,'objective':float(res.fun),'param':p0.tolist(),
                                'source_WAPE':evaluate(datasets[target],p0),
                                'noise_minus20_WAPE':evaluate(datasets[target],p0,-.2),'noise_plus20_WAPE':evaluate(datasets[target],p0,.2)})
                (OUT/'변환별_탐색기록.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
                progress(True)
except Deadline:log('SEARCH_DEADLINE_REACHED')

# Selection ends here. No tuning uses the following target-city measurements.
selected=json.loads(json.dumps(best));(OUT/'선택된변환_평가전고정.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2),encoding='utf-8')
details=[];results=[]
for target in targets:
    pool=[c for c in cities if c!=target];co=cofit(pool,21)
    test=pack([(b,co) for b in blocks if b['city']==target],False)
    pars=np.array(selected[target]['param'])
    candidates={'선택된유동변환':pars,'기존요일보정':DEFAULT.copy(),'유동완전제외':np.array([0,0,1,0,0,0,0,0,0,10,0],float)}
    for method,param in candidates.items():
        prediction=shares(test,param)*test['total'][test['groups']]
        assert np.allclose(np.bincount(test['groups'],weights=prediction),test['total'],atol=.01)
        for (city,date,dc),actual,pred in zip(test['labels'],test['y'],prediction):
            scope=None
            if city=='수원시':
                if dc.startswith('41117'):scope='수원 영통구'
                elif dc=='41115730':scope='수원 인계동'
            elif city=='안양시' and dc.startswith('41171'):scope='안양 만안구'
            elif city=='포천시':scope='포천시'
            if scope:details.append({'method':method,'scope':scope,'city':city,'dong_code':dc,'date':date,'actual':float(actual),'prediction':float(pred),'absolute_error':float(abs(pred-actual))})
d=pd.DataFrame(details);d.to_parquet(OUT/'최종평가_행정동상세.parquet',index=False)
for method,f in d.groupby('method'):
    for scope in list(f.scope.unique())+['강남 대응지역','춘천 대응지역','전체']:
        q=f if scope=='전체' else (f[f.city.eq('수원시')] if scope=='강남 대응지역' else (f[~f.city.eq('수원시')] if scope=='춘천 대응지역' else f[f.scope.eq(scope)]))
        results.append({'method':method,'scope':scope,'WAPE':float(q.absolute_error.sum()/q.actual.sum()),'sales':float(q.actual.sum()),'absolute_error':float(q.absolute_error.sum())})
final={'started_utc':protocol['started_utc'],'finished_utc':datetime.now(timezone.utc).isoformat(),'calls':calls,'cycles':cycle,'selected':selected,'results':results,'warning':protocol['limitations']}
(OUT/'최종결과.json').write_text(json.dumps(final,ensure_ascii=False,indent=2),encoding='utf-8')
print('FINISHED',json.dumps(final,ensure_ascii=False),flush=True)
