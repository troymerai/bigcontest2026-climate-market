"""Run only AFTER search completion. Policies select on source validation, not target results."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
path=ROOT/'flow_transform_90min_20261014.py'
code=path.read_text(encoding='utf-8')
exec(compile(code.split("\ntargets=['수원시','안양시','포천시'];")[0],str(path),'exec'),globals())
assert (OUT/'최종결과.json').exists(),'Search must finish before target policy evaluation.'
records=json.loads((OUT/'변환별_탐색기록.json').read_text(encoding='utf-8'))
selected=json.loads((OUT/'선택된변환_평가전고정.json').read_text(encoding='utf-8'))
powerfile=OUT/'지수범위확장_선택설정.json'
assert powerfile.exists(),'Extended-power source search must finish before the comparison.'
power_selection=json.loads(powerfile.read_text(encoding='utf-8'))['selected'] if powerfile.exists() else {}
choices={}
for target in ['수원시','안양시','포천시']:
    rr=[r for r in records if r['target']==target]
    stable=min(rr,key=lambda r:max(r['source_WAPE'],r['noise_minus20_WAPE'],r['noise_plus20_WAPE']))
    simple=min([r for r in rr if r['family']!='통합변환'],key=lambda r:r['source_WAPE'])
    choices[target]={'최저검증오차':selected[target], '단순변환':simple,'변동안정성':stable}
(OUT/'보조선택규칙_평가전고정.json').write_text(json.dumps(choices,ensure_ascii=False,indent=2),encoding='utf-8')
details=[];sens=[];shuffle_controls=[]
for target,policies in choices.items():
    co=cofit([c for c in cities if c!=target],21)
    test=pack([(b,co) for b in blocks if b['city']==target],False)
    keep=np.array([(city=='수원시' and (dc.startswith('41117') or dc=='41115730')) or (city=='안양시' and dc.startswith('41171')) or city=='포천시' for city,date,dc in test['labels']])
    for policy,row in policies.items():
        param=np.array(row['param']);pred=shares(test,param)*test['total'][test['groups']]
        for noise in [-.2,-.1,0.,.1,.2]:
            pp=shares(test,param,noise)*test['total'][test['groups']]
            sens.append({'target':target,'policy':policy,'noise':noise,'whole_city_WAPE':float(abs(pp-test['y']).sum()/test['den']),'fixed_scope_WAPE':float(abs(pp[keep]-test['y'][keep]).sum()/test['y'][keep].sum())})
        for (city,date,dc),actual,estimate in zip(test['labels'],test['y'],pred):
            scope=None
            if city=='수원시':
                if dc.startswith('41117'):scope='수원 영통구'
                elif dc=='41115730':scope='수원 인계동'
            elif city=='안양시' and dc.startswith('41171'):scope='안양 만안구'
            elif city=='포천시':scope='포천시'
            if scope:details.append({'method':policy,'scope':scope,'city':city,'dong_code':dc,'date':date,'actual':float(actual),'prediction':float(estimate),'absolute_error':float(abs(estimate-actual))})
    primary=np.array(policies['최저검증오차']['param'])
    keep=np.array([(city=='수원시' and (dc.startswith('41117') or dc=='41115730')) or (city=='안양시' and dc.startswith('41171')) or city=='포천시' for city,date,dc in test['labels']])
    control_rng=np.random.default_rng(20261014)
    shuffled_errors=[]
    for rep in range(100):
        altered=dict(test);altered['static']=[]
        for s in test['static']:
            perm=control_rng.permutation(len(s['base']));v=dict(s)
            v['profiles']=s['profiles'][perm];v['night']=s['night'][perm];altered['static'].append(v)
        estimate=shares(altered,primary)*test['total'][test['groups']]
        shuffled_errors.append(float(abs(estimate[keep]-test['y'][keep]).sum()/test['y'][keep].sum()))
    shuffle_controls.append({'target':target,'replicates':100,'shuffled_transformed_flow_WAPE_p10_p50_p90':np.quantile(shuffled_errors,[.1,.5,.9]).tolist(),'interpretation':'Descriptive negative control: shuffle population profiles across dongs, retain stores, areas and weekday correction. Not a confirmatory p-value.'})
    extra_params={}
    for label,index in [('선택변환제거_요일보정유지',7),('요일보정제거_선택변환유지',8)]:
        ab=primary.copy();ab[index]=0.;extra_params[label]=ab
    if target in power_selection:extra_params['지수범위확장변환']=np.array(power_selection[target]['param'])
    for label,ab in extra_params.items():
        prediction=shares(test,ab)*test['total'][test['groups']]
        if label=='지수범위확장변환':
            for noise in [-.2,-.1,0.,.1,.2]:
                pp=shares(test,ab,noise)*test['total'][test['groups']]
                sens.append({'target':target,'policy':label,'noise':noise,'whole_city_WAPE':float(abs(pp-test['y']).sum()/test['den']),'fixed_scope_WAPE':float(abs(pp[keep]-test['y'][keep]).sum()/test['y'][keep].sum())})
        for (city,date,dc),actual,estimate in zip(test['labels'],test['y'],prediction):
            scope=None
            if city=='수원시':
                if dc.startswith('41117'):scope='수원 영통구'
                elif dc=='41115730':scope='수원 인계동'
            elif city=='안양시' and dc.startswith('41171'):scope='안양 만안구'
            elif city=='포천시':scope='포천시'
            if scope:details.append({'method':label,'scope':scope,'city':city,'dong_code':dc,'date':date,'actual':float(actual),'prediction':float(estimate),'absolute_error':float(abs(estimate-actual))})
d=pd.DataFrame(details);d.to_parquet(OUT/'보조선택규칙_평가상세.parquet',index=False)
(OUT/'유동변동_민감도.json').write_text(json.dumps(sens,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'유동공간정렬_음성대조.json').write_text(json.dumps(shuffle_controls,ensure_ascii=False,indent=2),encoding='utf-8')
base=pd.read_parquet(OUT/'최종평가_행정동상세.parquet')
base=base[base.method.isin(['기존요일보정','유동완전제외'])]
d=pd.concat([d,base],ignore_index=True)
agefile=OUT/'연령가중변환_최종평가.parquet'
if agefile.exists():d=pd.concat([d,pd.read_parquet(agefile)],ignore_index=True)
shapefile=OUT/'시간대활동형태_최종평가.parquet'
if shapefile.exists():d=pd.concat([d,pd.read_parquet(shapefile)],ignore_index=True)
weekdayfile=OUT/'요일맞춤_최종평가.parquet'
if weekdayfile.exists():d=pd.concat([d,pd.read_parquet(weekdayfile)],ignore_index=True)
crosschoices={};crossrows=[]
age_selection=json.loads((OUT/'연령가중_선택설정.json').read_text(encoding='utf-8'))['selected'] if agefile.exists() else {}
shape_selection=json.loads((OUT/'시간대활동형태_선택설정.json').read_text(encoding='utf-8'))['selected'] if shapefile.exists() else {}
weekday_selection=json.loads((OUT/'요일맞춤_선택설정.json').read_text(encoding='utf-8'))['selected'] if weekdayfile.exists() else {}
for target in ['수원시','안양시','포천시']:
    candidates={'최저검증오차':selected[target]['source_WAPE']}
    if target in age_selection:candidates['연령가중변환']=age_selection[target]['source_WAPE']
    if target in shape_selection:candidates['시간대활동형태변환']=shape_selection[target]['source_WAPE']
    if target in weekday_selection:candidates['요일맞춤변환']=weekday_selection[target]['source_WAPE']
    if target in power_selection:candidates['지수범위확장변환']=power_selection[target]['source_WAPE']
    chosen=min(candidates,key=candidates.get)
    crosschoices[target]={'method':chosen,'source_WAPE':candidates[chosen],'all_source_candidates':candidates}
    q=d[d.city.eq(target)&d.method.eq(chosen)].copy();q['method']='유동변환통합선택';crossrows.append(q)
(OUT/'변환계열통합_소스검증선택.json').write_text(json.dumps(crosschoices,ensure_ascii=False,indent=2),encoding='utf-8')
d=pd.concat([d,*crossrows],ignore_index=True)
d.to_parquet(OUT/'모든방법_동일평가상세.parquet',index=False)
key=['city','dong_code','date'];ref=base[base.method.eq('기존요일보정')].set_index(key).sort_index()
summary=[];monthly=[]
for method,q in d.groupby('method'):
    chk=q.set_index(key).sort_index();assert chk.index.equals(ref.index) and np.allclose(chk.actual,ref.actual)
    for scope in list(q.scope.unique())+['강남 대응지역','춘천 대응지역','전체']:
        z=q if scope=='전체' else (q[q.city.eq('수원시')] if scope=='강남 대응지역' else (q[~q.city.eq('수원시')] if scope=='춘천 대응지역' else q[q.scope.eq(scope)]))
        summary.append({'method':method,'scope':scope,'WAPE':float(z.absolute_error.sum()/z.actual.sum()),'sales':float(z.actual.sum()),'error':float(z.absolute_error.sum())})
    for month,z in q.groupby(q.date.str[:7]):monthly.append({'method':method,'month':month,'WAPE':float(z.absolute_error.sum()/z.actual.sum()),'sales':float(z.actual.sum()),'error':float(z.absolute_error.sum())})
final={'choices':choices,'summary':summary,'monthly':monthly,'same_evaluation_keys':True,'warning':'Auxiliary policies were selected solely using source-city validation and perturbation. Comparing multiple policies on already-used target test remains exploratory.'}
(OUT/'종합평가.json').write_text(json.dumps(final,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
