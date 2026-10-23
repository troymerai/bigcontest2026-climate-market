"""Replay fixed allocation rules; no hyperparameter search or target-history fitting."""
from pathlib import Path
import os,sys,json,argparse
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import pandas as pd
import allocation_core as core

ROOT=Path(__file__).resolve().parent
def load_blocks():
    p=pd.read_parquet(ROOT/'inputs/panel_food.parquet');p['y']=p.sales_observed.fillna(0)
    counts=pd.read_parquet(ROOT/'inputs/corrected_store_counts.parquet')
    codes=json.loads((ROOT/'inputs/schema.json').read_text(encoding='utf-8'))['subtype_codes']
    core.K=len(codes)
    week=pd.read_parquet(ROOT/'inputs/weekday.parquet')
    hour=pd.read_parquet(ROOT/'inputs/hour.parquet')
    age=pd.read_parquet(ROOT/'inputs/sex_age.parquet')
    for f in [week,hour,age]:f.dong_code=f.dong_code.astype(str);f.month=f.month.astype(str)
    blocks=[]
    for (city,month),q in p.groupby(['region','month']):
        mat=q.pivot(index='date',columns='dong_code',values='y').sort_index()
        st=q.drop_duplicates('dong_code').set_index('dong_code').reindex(mat.columns)
        C=counts[counts.city.eq(city)].pivot_table(index='dong_code',columns='subtype',values='n',aggfunc='sum').reindex(index=mat.columns,columns=codes).fillna(0).to_numpy(float)
        wf=week[week.region.eq(city)&week.month.eq(month)].pivot(index='weekday',columns='dong_code',values='mean_hourly_population').reindex(index=range(7),columns=mat.columns).to_numpy(float)
        monthshare=core.norm(st.flow_value.to_numpy())
        ratio=np.array([core.norm(v)/np.maximum(monthshare,1e-10) for v in wf])[mat.index.dayofweek]
        H=hour[hour.region.eq(city)&hour.month.eq(month)].pivot(index='dong_code',columns='hour',values='mean_hourly_population').reindex(index=mat.columns,columns=range(24)).to_numpy(float)
        aa=age[age.region.eq(city)&age.month.eq(month)].pivot(index='dong_code',columns='sex_age',values='mean_hourly_population').reindex(mat.columns).fillna(0)
        young=[c for c in aa if '20_29' in c or '30_39' in c]
        adult=[c for c in aa if any(s in c for s in ['20_29','30_39','40_49','50_59'])]
        assert len(young)==4 and len(adult)==8 and np.isfinite(H).all() and np.isfinite(wf).all()
        blocks.append({'city':city,'month':month,'C':C,'ratio':ratio,'y':mat.to_numpy(),'dates':mat.index,'dongs':mat.columns,'st':st,'H':H,'age20_39':aa[young].sum(axis=1).to_numpy(float),'age20_59':aa[adult].sum(axis=1).to_numpy(float)})
    return blocks,codes

def scope(city,dc):
    if city=='수원시' and dc.startswith('41117'):return '수원 영통구'
    if city=='수원시' and dc=='41115730':return '수원 인계동'
    if city=='안양시' and dc.startswith('41171'):return '안양 만안구'
    if city=='포천시':return '포천시'
    return None

def run():
    ap=argparse.ArgumentParser();ap.add_argument('--refit',action='store_true',help='Refit store coefficients using other cities days1-21 only; never retune transformations.')
    ap.add_argument('--output',default='replay_output');args=ap.parse_args()
    out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True)
    blocks,codes=load_blocks();cities=sorted({b['city'] for b in blocks})
    power=json.loads((ROOT/'parameters/power.json').read_text(encoding='utf-8'))['selected']
    shape=json.loads((ROOT/'parameters/shape.json').read_text(encoding='utf-8'))['selected']
    choices=json.loads((ROOT/'parameters/source_only_choice.json').read_text(encoding='utf-8'))
    saved={} if args.refit else json.loads((ROOT/'parameters/store_coefficients.json').read_text(encoding='utf-8'))
    core.shape_lookup={}
    for b in blocks:
        H=b['H'];mean=H.mean(1);night=H[:,:6].mean(1);frac=H/np.maximum(H.sum(1,keepdims=True),1e-10)
        entropy=-(frac*np.log(np.maximum(frac,1e-12))).sum(1)/np.log(24)
        regular=np.sqrt(np.maximum((H**2).mean(1)-mean**2,0))/np.maximum(mean,1e-10)
        core.shape_lookup[(b['city'],b['month'])]=np.column_stack([H[:,9:21].mean(1)/np.maximum(night,1),H[:,11:15].mean(1)/np.maximum(mean,1),H[:,17:22].mean(1)/np.maximum(mean,1),H[:,8:19].mean(1)/np.maximum(mean,1),entropy,regular])
    detail=[];coefficients={};checks=[]
    for target in ['수원시','안양시','포천시']:
        train_cities=[c for c in cities if c!=target]
        co=core.train([b for b in blocks if b['city'] in train_cities],21) if args.refit else np.array(saved[target]['coefficients'])
        coefficients[target]={'training_cities':train_cities,'training_days':'1-21','subtype_codes':codes,'coefficients':co.tolist(),'target_city_sales_used_for_fit':False}
        d=core.pack([(b,co) for b in blocks if b['city']==target],False)
        base=np.array([0,0,1,0,0,0,0,0,.5,10,0],float);noflow=base.copy();noflow[8]=0
        pars=np.array(power[target]['param'])
        estimates={name:core.shares(d,p)*d['total'][d['groups']] for name,p in [('기존요일보정',base),('유동완전제외',noflow),('지수범위확장변환',pars)]}
        selected=choices[target]['method']
        if selected=='지수범위확장변환':estimates['유동변환통합선택']=estimates['지수범위확장변환'].copy()
        elif selected=='시간대활동형태변환':estimates['유동변환통합선택']=core.shape_prediction(d,np.array(shape[target]['parameters']))
        else:raise ValueError('This frozen handoff does not implement another selected family: '+selected)
        for method,pred in estimates.items():
            conservation=float(np.max(abs(np.bincount(d['groups'],weights=pred)-d['total'])))
            assert conservation<.01 and np.isfinite(pred).all() and (pred>=0).all()
            checks.append({'city':target,'method':method,'max_city_total_difference_won':conservation})
            for (city,date,dc),actual,value in zip(d['labels'],d['y'],pred):
                s=scope(city,dc)
                if s:detail.append({'method':method,'scope':s,'city':city,'dong_code':dc,'date':date,'actual':float(actual),'prediction':float(value),'absolute_error':float(abs(value-actual))})
    df=pd.DataFrame(detail);df.to_parquet(out/'predictions.parquet',index=False)
    summary=[]
    for method,q in df.groupby('method'):
        assert len(q)==2378
        for s in list(q.scope.unique())+['전체']:
            z=q if s=='전체' else q[q.scope.eq(s)]
            summary.append({'method':method,'scope':s,'WAPE':float(z.absolute_error.sum()/z.actual.sum()),'rows':len(z),'actual_sum':float(z.actual.sum())})
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'coefficients_used.json').write_text(json.dumps(coefficients,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'conservation_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps([r for r in summary if r['scope']=='전체'],ensure_ascii=False,indent=2))

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    run()
