"""Check whether power=2 was an artificial search boundary; source cities only."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
src=ROOT/'flow_transform_90min_20261014.py'
exec(compile(src.read_text(encoding='utf-8').split("\ntargets=['수원시','안양시','포천시'];")[0],str(src),'exec'),globals())
END=datetime(2026,10,14,12,42,0,tzinfo=timezone.utc).timestamp()
if 'POWER_SEARCH_SECONDS' in os.environ:END=time.time()+float(os.environ['POWER_SEARCH_SECONDS'])
elif END<=time.time():END=time.time()+1800
targets=['수원시','안양시','포천시'];datasets={};best={};calls=0;cycle=0;lastlog=0
active=[0,2,3,4,5,6,7,8,10];bounds=[BOUNDS[i] for i in active];bounds[1]=(.2,5)
for target in targets:
    pool=[c for c in cities if c!=target];entries=[]
    for held in pool:
        co=cofit([c for c in pool if c!=held],14);entries.extend((b,co) for b in blocks if b['city']==held)
    datasets[target]=pack(entries,True);best[target]={'objective':float('inf')}
def objective(x,target):
    global calls,lastlog
    if time.time()>=END:raise TimeoutError()
    p=DEFAULT.copy();p[active]=x;p[9]=3
    d=datasets[target];err=evaluate(d,p)
    penalty=.0005*((p[2]-1)/4)**2+.0005*(p[7]**2)
    score=err+penalty;calls+=1
    if score<best[target]['objective']:best[target]={'objective':score,'source_WAPE':err,'param':p.tolist(),'cycle':cycle}
    if time.time()-lastlog>45:
        (OUT/'지수범위확장_진행상황.json').write_text(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),'calls':calls,'cycle':cycle,'best':best,'target_test_evaluated':False},ensure_ascii=False,indent=2),encoding='utf-8');lastlog=time.time()
        print('EXTENDED_POWER_SOURCE_ONLY',calls,cycle,flush=True)
    return score
try:
    while time.time()<END:
        cycle+=1
        for target in targets:
            differential_evolution(lambda x:objective(x,target),bounds,maxiter=55,popsize=9,tol=.0001,polish=False,seed=20261014+cycle*191+targets.index(target),workers=1)
except TimeoutError:pass
(OUT/'지수범위확장_선택설정.json').write_text(json.dumps({'selected':best,'calls':calls,'target_test_evaluated':False},ensure_ascii=False,indent=2),encoding='utf-8')
print('EXTENDED_POWER_FINISHED_NO_TARGET_TEST',flush=True)
