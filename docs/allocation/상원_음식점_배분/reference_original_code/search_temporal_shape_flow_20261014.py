"""Source-city-only temporal-shape transformations; target test stays closed."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
src=ROOT/'flow_transform_90min_20261014.py'
exec(compile(src.read_text(encoding='utf-8').split("\ntargets=['수원시','안양시','포천시'];")[0],str(src),'exec'),globals())
END=datetime(2026,10,14,12,36,0,tzinfo=timezone.utc).timestamp()
if 'SHAPE_SEARCH_SECONDS' in os.environ:END=time.time()+float(os.environ['SHAPE_SEARCH_SECONDS'])
elif END<=time.time():END=time.time()+1800
shape_lookup={}
for b in blocks:
    H=b['H'];mean=H.mean(1);night=H[:,:6].mean(1)
    # All ratios refer to monthly hour averages, never particular-day visits.
    frac=H/np.maximum(H.sum(1,keepdims=True),1e-10)
    entropy=-(frac*np.log(np.maximum(frac,1e-12))).sum(1)/np.log(24)
    regular=np.sqrt(np.maximum((H**2).mean(1)-mean**2,0))/np.maximum(mean,1e-10)
    shapes=np.column_stack([H[:,9:21].mean(1)/np.maximum(night,1),
        H[:,11:15].mean(1)/np.maximum(mean,1),H[:,17:22].mean(1)/np.maximum(mean,1),
        H[:,8:19].mean(1)/np.maximum(mean,1),entropy,regular])
    shape_lookup[(b['city'],b['month'])]=shapes
shape_names=['09~20시/00~05시','11~14시/24시간','17~21시/24시간','08~18시/24시간','시간대균등도','시간대변동계수']
targets=['수원시','안양시','포천시'];datasets={};best={};records=[];calls=0;lastlog=0;cycle=0
for target in targets:
    pool=[c for c in cities if c!=target];entries=[]
    for held in pool:
        co=cofit([c for c in pool if c!=held],14)
        entries.extend((b,co) for b in blocks if b['city']==held)
    datasets[target]=pack(entries,True)
    best[target]={'objective':float('inf')}

def shape_prediction(d,z):
    profile,shape,power,beta,eta,gamma,areaexp=z
    logits=[]
    for s in d['static']:
        v=s['profiles'][:,int(profile)]/s['area']**areaexp
        v=np.maximum(v,1e-10)**power;vp=norm(v);bp=norm(s['base'])
        r=shape_lookup[(s['city'],s['month'])][:,int(shape)]
        # Median-standardization makes the modifier dimensionless.
        r=r/max(np.median(r[r>0]) if (r>0).any() else 1,1e-10)
        logits.extend(np.log(np.maximum(bp,1e-12))+beta*np.clip(np.log(np.maximum(vp,1e-12)/np.maximum(bp,1e-12)),-6,6)+eta*np.clip(np.log(np.maximum(r,1e-10)),-2,2))
    raw=np.exp(np.clip(np.array(logits)[d['obs']]+gamma*np.clip(d['lr'],-3,3),-40,40))
    den=np.bincount(d['groups'],weights=raw)
    return raw/den[d['groups']]*d['total'][d['groups']]

def objective(z,target):
    global calls,lastlog
    if time.time()>=END:raise TimeoutError()
    d=datasets[target];err=float(abs(shape_prediction(d,z)-d['y']).sum()/d['den'])
    penalty=.0005*((z[4]/2)**2+(z[3])**2);score=err+penalty;calls+=1
    if score<best[target]['objective']:best[target]={'objective':score,'source_WAPE':err,'parameters':list(map(float,z)),'cycle':cycle}
    if time.time()-lastlog>45:
        (OUT/'시간대활동형태_진행상황.json').write_text(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),'calls':calls,'cycle':cycle,'best':best,'target_test_evaluated':False},ensure_ascii=False,indent=2),encoding='utf-8')
        print('SHAPE_SOURCE_ONLY',calls,cycle,flush=True);lastlog=time.time()
    return score
try:
    while time.time()<END:
        cycle+=1
        for target in targets:
            res=differential_evolution(lambda z:objective(z,target),[(0,9.99),(0,5.99),(.3,2),(0,1),(-2,2),(0,2),(0,.5)],maxiter=55,popsize=10,tol=.0001,polish=False,seed=20261014+cycle*113+targets.index(target),workers=1)
            records.append({'target':target,'parameters':res.x.tolist(),'objective':float(res.fun),'cycle':cycle})
            (OUT/'시간대활동형태_탐색기록.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
except TimeoutError:pass
(OUT/'시간대활동형태_선택설정.json').write_text(json.dumps({'selected':best,'calls':calls,'shape_names':shape_names,'target_test_evaluated':False},ensure_ascii=False,indent=2),encoding='utf-8')
print('SHAPE_SEARCH_FINISHED_NO_TARGET_TEST',flush=True)
