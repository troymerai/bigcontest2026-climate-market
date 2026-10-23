"""Separate weekday/weekend flow sensitivity. Source-only, fixed input transform."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
src=ROOT/'flow_transform_90min_20261014.py'
exec(compile(src.read_text(encoding='utf-8').split("\ntargets=['수원시','안양시','포천시'];")[0],str(src),'exec'),globals())
END=datetime(2026,10,14,12,40,0,tzinfo=timezone.utc).timestamp()
if 'WEEKDAY_SEARCH_SECONDS' in os.environ:END=time.time()+float(os.environ['WEEKDAY_SEARCH_SECONDS'])
elif END<=time.time():END=time.time()+1800
frozen=json.loads((OUT/'진행상황.json').read_text(encoding='utf-8'))['best']
(OUT/'요일맞춤_입력변환고정.json').write_text(json.dumps(frozen,ensure_ascii=False,indent=2),encoding='utf-8')
targets=['수원시','안양시','포천시'];datasets={};best={};records=[];calls=0;lastlog=0;cycle=0
for target in targets:
    pool=[c for c in cities if c!=target];entries=[]
    for held in pool:
        co=cofit([c for c in pool if c!=held],14);entries.extend((b,co) for b in blocks if b['city']==held)
    d=pack(entries,True);d['dow']=np.array([pd.Timestamp(date).dayofweek for city,date,dc in d['labels']])
    # Base transformation is frozen before this search starts.
    par=np.array(frozen[target]['param']);par[8]=0
    d['frozen_share']=shares(d,par);datasets[target]=d;best[target]={'objective':float('inf')}

def weekday_prediction(d,z):
    # z = seven weekday strengths; static transformed shares remain fixed.
    raw=d['frozen_share']*np.exp(np.array(z[:7])[d['dow']]*np.clip(d['lr'],-3,3))
    den=np.bincount(d['groups'],weights=raw)
    return raw/den[d['groups']]*d['total'][d['groups']]

def objective(z,target,mode):
    global calls,lastlog
    if time.time()>=END:raise TimeoutError()
    if mode=='평일주말':z=np.array([z[0]]*5+[z[1]]*2)
    d=datasets[target];err=float(abs(weekday_prediction(d,z)-d['y']).sum()/d['den'])
    score=err+.002*np.mean((z-z.mean())**2);calls+=1
    if score<best[target]['objective']:best[target]={'objective':score,'source_WAPE':err,'parameters':list(map(float,z)),'mode':mode,'cycle':cycle}
    if time.time()-lastlog>45:
        (OUT/'요일맞춤_진행상황.json').write_text(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),'calls':calls,'cycle':cycle,'best':best,'target_test_evaluated':False},ensure_ascii=False,indent=2),encoding='utf-8');lastlog=time.time()
        print('WEEKDAY_SOURCE_ONLY',calls,cycle,flush=True)
    return score
try:
    while time.time()<END:
        cycle+=1
        for mode,n in [('평일주말',2),('요일7종',7)]:
            for target in targets:
                res=differential_evolution(lambda z:objective(z,target,mode),[(0,2)]*n,maxiter=45,popsize=8,tol=.0001,polish=False,seed=20261014+cycle*157+targets.index(target),workers=1)
                records.append({'target':target,'mode':mode,'parameters':res.x.tolist(),'objective':float(res.fun),'cycle':cycle})
                (OUT/'요일맞춤_탐색기록.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
except TimeoutError:pass
(OUT/'요일맞춤_선택설정.json').write_text(json.dumps({'selected':best,'calls':calls,'target_test_evaluated':False},ensure_ascii=False,indent=2),encoding='utf-8')
print('WEEKDAY_FINISHED_NO_TARGET_TEST',flush=True)
