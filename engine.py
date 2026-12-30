"""Educational actuarial model. Money in KRW, probabilities in [0,1]."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog

CANCERS = ['갑상선','유방','위','대장','폐','췌장']
AGES = ['40-44세','45-49세']
BASE = np.array([6,30,30,30,30,30],float)*1e6
H_DEFAULT = np.array([10,35,40,40,55,70],float)*1e6
DATA = Path(__file__).parent/'data'/'cancer_incidence_korea.csv'
MODELS = ['직전 연도','최근 5년 평균','전체 회귀']+[f'최근 {k}년 회귀' for k in [3,5,7,10]]

def load_data(path=DATA):
    df=pd.read_csv(path,encoding='utf-8-sig')
    df=df[df['발생연도'].astype(str).str.fullmatch(r'\d{4}')].copy()
    df['발생연도']=df['발생연도'].astype(int)
    return df

def series_table(df, age=AGES[0]):
    r=df[(df['성별']=='여자') & (df['연령군']==age) & df['암종'].isin(CANCERS)]
    result=r.pivot(index='발생연도',columns='암종',values='조발생률').reindex(columns=CANCERS).sort_index()
    if result.isna().any().any() or not np.all(np.diff(result.index)==1):
        raise ValueError('연도 누락 또는 결측값 확인 필요')
    return result

def forecast(train,year,model):
    if model==MODELS[0]: return float(train.iloc[-1])
    if model==MODELS[1]: return float(train.tail(5).mean())
    if model!=MODELS[2]: train=train.tail(int(model.split()[1].replace('년','')))
    x=train.index.to_numpy()-year
    return max(0.,float(np.polyfit(x,train.values,1)[1]))

def backtest(rates,start,end):
    rows=[]
    for cancer in rates.columns:
        for year in range(start,end+1):
            train=rates.loc[:year-1,cancer]
            if len(train)<10: raise ValueError('학습 자료 10년 이상 필요')
            for model in MODELS:
                actual=float(rates.loc[year,cancer]); pred=forecast(train,year,model)
                rows.append((cancer,year,model,actual,pred,pred-actual))
    return pd.DataFrame(rows,columns=['암종','연도','모형','실제값','예측값','오차'])

def evaluate(df,weight=2):
    e=df.assign(MAE=df['오차'].abs(),sq=df['오차']**2,Under=(-df['오차']).clip(lower=0),Over=df['오차'].clip(lower=0),UnderRate=df['오차']<0)
    s=e.groupby(['암종','모형'],as_index=False).agg(MAE=('MAE','mean'),MSE=('sq','mean'),Bias=('오차','mean'),Under=('Under','mean'),Over=('Over','mean'),UnderRate=('UnderRate','mean'))
    s['RMSE']=np.sqrt(s.pop('MSE'));s['Loss']=weight*s.Under+s.Over
    return s

def selected_models(rates,weight=2):
    val=backtest(rates,2009,2018); score=evaluate(val,weight)
    selected=score.loc[score.groupby('암종').Loss.idxmin(),['암종','모형']]
    test=backtest(rates,2019,2023).merge(selected,on=['암종','모형'])
    return val,score,selected,test

def monitor(s,window=5,threshold=3):
    g=s.pct_change(fill_method=None)*100
    prior=g.shift(1).rolling(window)
    z=(g-prior.mean())/prior.std().replace(0,np.nan)
    return pd.DataFrame({'발생률':s,'변화율':g,'Z-score':z,'경보':z.abs()>=threshold})

def interval_table(val,selected,test,coverage=.8):
    cal=val.merge(selected,on=['암종','모형'])
    def width(e):
        a=np.sort(np.abs(e)); k=int(np.ceil((len(a)+1)*coverage))
        if k>len(a): raise ValueError('보정 자료 부족')
        return a[k-1]
    widths=cal.groupby('암종')['오차'].apply(width)
    out=test.copy();out['반폭']=out['암종'].map(widths)
    out['하한']=(out['예측값']-out['반폭']).clip(lower=0);out['상한']=out['예측값']+out['반폭']
    out['포함']=(out['실제값']>=out['하한'])&(out['실제값']<=out['상한'])
    return out

def base_q(df,year=2023):
    rates=np.array([series_table(df,a).loc[year,CANCERS].values for a in AGES])
    return np.repeat(rates,5,axis=0)/100000

def assumptions(lapse=.03,mort=1):
    return np.array([.001]*5+[.0015]*5)*mort,np.full(10,lapse)

def validate(q,d,l,interest):
    q=np.asarray(q,float);d=np.asarray(d,float);l=np.asarray(l,float)
    if q.ndim!=2 or d.shape!=(q.shape[0],) or l.shape!=d.shape or not np.isfinite(interest) or interest<=-1: raise ValueError('입력 형태 또는 할인율 오류')
    if not all(np.isfinite(a).all() and (a>=0).all() for a in [q,d,l]) or np.any(q.sum(1)+d+l>=1): raise ValueError('탈퇴확률 오류: 합은 1 미만이어야 함')
    return q,d,l

def actuarial(q,d,l,interest=.025):
    q,d,l=validate(q,d,l,interest);v=1/(1+interest); t=np.arange(len(q))
    stay=1-q.sum(1)-d-l; s=np.r_[1,np.cumprod(stay)[:-1]]
    w=np.sum(s[:,None]*q*v**(t[:,None]+1),axis=0)
    a=np.sum(s*v**t)
    return w,a,s

def risk_paths(q,d,l,sigma,n,seed):
    rng=np.random.default_rng(seed);T=len(q)
    m=np.exp(np.cumsum(-.5*sigma**2+sigma*rng.standard_normal((n,T)),axis=1))
    p=q[None,:,:]*m[:,:,None]
    # keep denominator positive even in extreme scenarios
    cap=np.maximum(0,1-d-l-1e-12)
    total=p.sum(2)
    factor=np.minimum(1,np.divide(cap[None,:],total,out=np.ones_like(total),where=total>0))
    return p*factor[:,:,None]

def simulate(q,d,l,interest=.025,N=100000,sigma=.1,n_outer=10000,n_inner=1,seed=42):
    q,d,l=validate(q,d,l,interest)
    if N<1 or n_outer<1 or n_inner<1 or sigma<0: raise ValueError('시뮬레이션 입력 오류')
    paths=risk_paths(q,d,l,sigma,n_outer,seed)
    paths=np.repeat(paths,n_inner,axis=0)
    rng=np.random.default_rng(seed+10000); n,T,k=paths.shape;v=1/(1+interest)
    active=np.full(n,N,dtype=np.int64);C=np.zeros((n,k)); A=np.zeros(n)
    for t in range(T):
        A+=active*v**t; remaining=active.copy(); left=np.ones(n)
        for i in range(k):
            p=paths[:,t,i];claims=rng.binomial(remaining,np.clip(p/left,0,1))
            C[:,i]+=claims*v**(t+1);remaining-=claims;left-=p
        deaths=rng.binomial(remaining,np.clip(d[t]/left,0,1));remaining-=deaths;left-=d[t]
        lapses=rng.binomial(remaining,np.clip(l[t]/left,0,1));active=remaining-lapses
    return C,A

def metrics(loss,alpha=.99):
    a=np.sort(np.asarray(loss,float));n=len(a)
    if n==0 or not 0<alpha<1: raise ValueError('alpha 또는 표본 오류')
    k=int(np.ceil(alpha*n-1e-10));var=a[k-1]
    # exact empirical quantile integral, including fractional boundary mass
    mass=(1-alpha)*n;full=int(np.floor(mass+1e-10));frac=max(0,mass-full)
    tail=a[n-full:].sum() if full else 0.
    if frac>1e-10: tail+=frac*a[n-full-1]
    return {'mean':a.mean(),'sd':a.std(),'shortage':(a>0).mean(),'VaR':var,'TVaR':tail/mass}

def safe_price(C,A,x,alpha=.99,expense=0):
    return int(np.ceil(np.quantile((C@x)/A+expense,alpha,method='inverted_cdf')))

def optimize(w,H,budget,base=BASE,retain=0,max_benefit=60e6):
    H=np.asarray(H,float);base=np.asarray(base,float);w=np.asarray(w,float)
    if H.shape!=w.shape or (H<=0).any() or not np.isfinite(H).all(): raise ValueError('경제적 부담은 양수여야 함')
    # use millions of won for numerical conditioning
    h=H/1e6;low=np.maximum(6,np.asarray(retain)*base/1e6);high=np.minimum(max_benefit/1e6,h)
    if np.any(low>high) or w@low>budget/1e6+1e-9: raise ValueError('최소 보장 조건과 예산/상한이 충돌합니다.')
    n=len(w);res=linprog(np.r_[np.zeros(n),-1],A_ub=np.vstack([np.column_stack([-np.eye(n),h]),np.r_[w,0]]),b_ub=np.r_[np.zeros(n),budget/1e6],bounds=list(zip(low,high))+[(0,1)],method='highs')
    if not res.success: raise ValueError(res.message)
    return res.x[:-1]*1e6,res.x[-1]
