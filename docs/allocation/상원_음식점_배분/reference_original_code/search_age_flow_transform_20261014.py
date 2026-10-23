"""Parallel source-only exploration of common 20-59 sex/age flow weights.
No target test is evaluated here. Final evaluation is deferred to the 90-minute run.
"""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
src=ROOT/'flow_transform_90min_20261014.py'
exec(compile(src.read_text(encoding='utf-8').split("\ntargets=['수원시','안양시','포천시'];")[0],str(src),'exec'),globals())
AGE_DEADLINE=datetime(2026,10,14,12,20,0,tzinfo=timezone.utc).timestamp()
if 'AGE_SEARCH_SECONDS' in os.environ:AGE_DEADLINE=time.time()+float(os.environ['AGE_SEARCH_SECONDS'])
elif AGE_DEADLINE<=time.time():AGE_DEADLINE=time.time()+2400
agekeys=[f'{sex}_{lo}_{lo+9}' for sex in ['M','F'] for lo in [20,30,40,50]]
lookup={}
for b in blocks:
    a=age[(age.region==b['city'])&(age.month==b['month'])].pivot(index='dong_code',columns='sex_age',values='mean_hourly_population').reindex(index=b['dongs'],columns=agekeys).to_numpy(float)
    assert np.isfinite(a).all();lookup[(b['city'],b['month'])]=a
targets=['수원시','안양시','포천시'];data={};best={};records=[];calls=0;lastlog=0;cycle=0
for target in targets:
    pool=[c for c in cities if c!=target];entries=[]
    for held in pool:
        co=cofit([c for c in pool if c!=held],14);entries.extend((b,co) for b in blocks if b['city']==held)
    data[target]=pack(entries,True)
    best[target]={'objective':float('inf')}

def age_prediction(d,z,noise=0):
    ageweights=np.exp(z[:8]);ageweights/=ageweights.sum();beta,gamma,areaexp,saturation,rankmix=z[8:]
    static=[]
    for s in d['static']:
        A=lookup[(s['city'],s['month'])];v=A@ageweights
        if noise:v*=np.exp(noise*np.sin(np.arange(len(v))*1.618+int(s['month'][-2:])))
        v/=s['area']**areaexp
        med=np.median(v[v>0]) if (v>0).any() else 1.;v/=max(med,1e-10)
        if saturation>1e-6:v=np.log1p(v*saturation)/saturation
        share=(1-rankmix)*norm(v)+rankmix*norm(rankdata(v))
        base=norm(s['base']);static.extend(np.log(np.maximum(base,1e-12))+beta*np.clip(np.log(np.maximum(share,1e-12)/np.maximum(base,1e-12)),-6,6))
    raw=np.exp(np.array(static)[d['obs']]+gamma*np.clip(d['lr'],-3,3));den=np.bincount(d['groups'],weights=raw)
    return raw/den[d['groups']]*d['total'][d['groups']]
def objective(z,target,reg):
    global calls,lastlog
    if time.time()>=AGE_DEADLINE:raise TimeoutError()
    d=data[target];err=float(abs(age_prediction(d,z)-d['y']).sum()/d['den']);penalty=reg*np.mean((z[:8]-z[:8].mean())**2)
    score=err+penalty;calls+=1
    # Keep candidates per regularization; a fixed light regularizer selects the primary.
    if score<best[target]['objective']:best[target]={'objective':score,'source_WAPE':err,'parameters':list(map(float,z)),'regularization':reg,'cycle':cycle}
    if time.time()-lastlog>45:
        (OUT/'연령가중_진행상황.json').write_text(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),'calls':calls,'cycle':cycle,'best':best,'test_evaluated':False,'age_categories':agekeys},ensure_ascii=False,indent=2),encoding='utf-8')
        print('AGE_SOURCE_SEARCH',calls,cycle,{c:round(v.get('source_WAPE',1),5) for c,v in best.items()},flush=True);lastlog=time.time()
    return score
try:
    while time.time()<AGE_DEADLINE:
        cycle+=1
        for reg in [.001,.01]:
            for target in targets:
                res=differential_evolution(lambda z:objective(z,target,reg),[(-2,2)]*8+[(0,1),(0,2),(0,.5),(0,3),(0,.5)],maxiter=50,popsize=8,tol=.0002,polish=False,seed=20261014+cycle*71+targets.index(target),workers=1)
                z=res.x;d=data[target]
                records.append({'target':target,'regularization':reg,'cycle':cycle,'parameters':z.tolist(),'source_WAPE':float(abs(age_prediction(d,z)-d['y']).sum()/d['den']),
                                'noise_minus20_WAPE':float(abs(age_prediction(d,z,-.2)-d['y']).sum()/d['den']),
                                'noise_plus20_WAPE':float(abs(age_prediction(d,z,.2)-d['y']).sum()/d['den'])})
                (OUT/'연령가중_탐색기록.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
except TimeoutError:pass
(OUT/'연령가중_선택설정.json').write_text(json.dumps({'age_categories':agekeys,'selected':best,'calls':calls,'test_evaluated':False},ensure_ascii=False,indent=2),encoding='utf-8')
print('AGE_SEARCH_FINISHED_NO_TARGET_TEST',flush=True)
