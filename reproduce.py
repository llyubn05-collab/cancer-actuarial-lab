"""Reproduce baseline portfolio tables without Streamlit."""
from pathlib import Path
import numpy as np
import pandas as pd
import engine as e

out=Path(__file__).parent/'results';out.mkdir(exist_ok=True)
def save(df,name):
    df.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig');print(name);print(df.round(3).to_string(index=False))
df=e.load_data();rates=e.series_table(df);val,score,sel,test=e.selected_models(rates)
save(score,'validation');save(e.evaluate(test),'holdout');save(e.interval_table(val,sel,test),'intervals')
q=e.base_q(df);d,l=e.assumptions();w,a,_=e.actuarial(q,d,l);b=w@e.BASE
rows=[]
for retain in [0,.9,.95,1]:
    x,z=e.optimize(w,e.H_DEFAULT,b,retain=[0,retain,0,0,0,0]);rows.append({'유방암 유지율':retain,'최소충족률':z,**dict(zip(e.CANCERS,x))})
save(pd.DataFrame(rows),'retention');x,z=e.optimize(w,e.H_DEFAULT,b)
C,A=e.simulate(q,d,l,n_outer=20000);Ct,At=e.simulate(q,d,l,n_outer=20000,seed=43)
prices=[e.safe_price(C,A,b) for b in [e.BASE,x]];common=max(prices)
save(pd.DataFrame([{'상품':name,'순보험료':w@b/a,'필요보험료':p,'공통보험료':common,**e.metrics(Ct@b-common*At)} for name,b,p in zip(['기존','최적'],[e.BASE,x],prices)]),'products')
q=q[:,[0]];w,a,_=e.actuarial(q,d,l);x=e.BASE[[0]];p=w@x/a
rows=[]
for sigma in [0,.05,.1,.15]:
    C,A=e.simulate(q,d,l,sigma=sigma,n_outer=20000);Ct,At=e.simulate(q,d,l,sigma=sigma,n_outer=20000,seed=43)
    rows.append({'sigma':sigma,'기준순보험료':p,'필요보험료':e.safe_price(C,A,x),**e.metrics(Ct@x-p*At)})
save(pd.DataFrame(rows),'single_cancer_sensitivity')
