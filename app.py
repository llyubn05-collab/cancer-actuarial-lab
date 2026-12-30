"""Streamlit UI for the cancer actuarial portfolio."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import engine as e

st.set_page_config(page_title='Cancer Actuarial Lab',page_icon='📊',layout='wide')
st.title('Cancer Actuarial Lab')
st.caption('공공 암 발생률 기반 보험계리 · 리스크관리 · 상품개발 실험실')
st.info('교육용 가상 상품입니다. 실제 보험사의 위험률, 의료비 및 영업보험료를 산출하는 시스템이 아닙니다. 금액은 계약 시점 현재가치이며, 규제상 자본과 구분합니다.')
@st.cache_data
def data(): return e.load_data()
@st.cache_data
def history(age,weight):
    rates=e.series_table(data(),age)
    val,score,sel,test=e.selected_models(rates,weight)
    return rates,score,sel,test,e.interval_table(val,sel,test)
@st.cache_data(show_spinner='계약 경로 및 청구 건수 계산 중...')
def sim(q,d,l,interest,N,sigma,n,inner,seed):
    return e.simulate(q,d,l,interest,N,sigma,n,inner,seed)

def won(x): return f'{x:,.0f}원'
def eok(x): return f'{x/1e8:,.2f}억 원'
def export(df,key): st.download_button('결과 CSV 저장',df.to_csv(index=False).encode('utf-8-sig'),file_name=key+'.csv',key=key)

df=data()
with st.sidebar:
    st.header('보험계약 공통 가정')
    st.caption('40세 여성 · 10년 만기 · 최초 1회 진단 · 연초 납입 / 연말 지급')
    N=st.select_slider('가입자 수',options=[1000,10000,50000,100000,500000,1000000],value=100000)
    interest=st.slider('할인율 (%)',0.,6.,2.5,.5)/100
    lapse=st.slider('연간 해지탈퇴율 (%)',0.,15.,3.,.5)/100
    mort=st.slider('사망탈퇴율 배수 (가정)',0.,3.,1.,.25)
    sigma=st.slider('공통 로그 위험률 변동성 (%)',0,25,10)/100
    alpha=st.selectbox('목표 재원 충족 수준',[.9,.95,.99,.995],index=2,format_func=lambda x:f'{x:.1%}')
    n=st.selectbox('독립 외부 경로 수',[2000,5000,10000,20000],index=2)
    inner=st.selectbox('경로당 내부 반복 수',[1,2,5,10],index=0)
    expense=st.number_input('연간 계약 유지 중 사업비 가정 (원/인)',min_value=0,max_value=100000,value=0,step=1000)
    st.caption('사업비는 연초 보험료와 동일 시점의 정액비용만 반영. 그 외 비용 및 자본수익 제외.')
    year=st.selectbox('기준 발생률 연도',list(range(2014,2024)),index=9)
    scale=st.slider('기준 발생률 공통 배수',.5,2.,1.,.05)
q=e.base_q(df,year)*scale;d,l=e.assumptions(lapse,mort);w,a,s=e.actuarial(q,d,l,interest)
budget=float(w@e.BASE);p0=budget/a
with st.container():
    k1,k2,k3,k4=st.columns(4)
    k1.metric('원본 관측 연도','1999–2023')
    k2.metric('기준 순보험료',won(p0))
    k3.metric('1인 기대보험금 현가',won(budget))
    k4.metric('분석 대상','6개 암종')

t1,t2,t3,t4=st.tabs(['01 위험률 모니터링','02 보험수리 및 가격','03 손실 위험','04 상품 최적화'])
with t1:
    st.subheader('발생률 추세와 예측 검증')
    c1,c2,c3=st.columns(3)
    age=c1.selectbox('연령군',e.AGES)
    cancer=c2.selectbox('암종',e.CANCERS)
    weight=c3.slider('과소예측 패널티',1.,10.,2.,.5)
    rates,score,sel,test,interval=history(age,weight)
    st.plotly_chart(px.line(rates.reset_index(),x='발생연도',y=e.CANCERS,markers=True,labels={'value':'10만 명당 발생률','variable':'암종'}),use_container_width=True)
    c1,c2=st.columns(2)
    window=c1.slider('경보 기준 기간',3,10,5);threshold=c2.slider('Z-score 경보 기준',2.,4.,3.,.5)
    monitor=e.monitor(rates[cancer],window,threshold)
    fig=px.line(monitor.reset_index(),x='발생연도',y='Z-score',markers=True)
    fig.add_hline(y=threshold,line_dash='dash',line_color='red');fig.add_hline(y=-threshold,line_dash='dash',line_color='red')
    st.plotly_chart(fig,use_container_width=True)
    st.dataframe(monitor[monitor['경보']].round(3),use_container_width=True)
    st.caption('경보는 비정상 변화의 후보이며, 구조적 변화나 원인을 확정하지 않습니다.')
    st.write('2009–2018년 검증 결과 (모형 선택)')
    st.dataframe(score[score['암종']==cancer].sort_values('Loss').round(3),hide_index=True,use_container_width=True)
    st.write('2019–2023년 후향적 최종 평가')
    st.dataframe(e.evaluate(test,weight).round(3),hide_index=True,use_container_width=True)
    st.write('80% 목표 경험적 예측구간')
    sub=interval[interval['암종']==cancer].sort_values('연도');fig=go.Figure()
    fig.add_scatter(x=sub['연도'],y=sub['하한'],mode='lines',line=dict(width=0),showlegend=False)
    fig.add_scatter(x=sub['연도'],y=sub['상한'],mode='lines',line=dict(width=0),fill='tonexty',name='경험적 구간')
    for k in ['예측값','실제값']: fig.add_scatter(x=sub['연도'],y=sub[k],mode='lines+markers',name=k)
    st.plotly_chart(fig,use_container_width=True);st.metric('평가 구간 포함률',f'{sub["포함"].mean():.0%}')
    st.caption('모형 선택과 구간 보정에 같은 검증 자료를 사용한 실습. 엄밀한 포함률 보장은 없으며 통계 공표 시차 미반영.')
    export(test,'forecast_test')
with t2:
    st.subheader('10년 계약의 보험료 및 현금흐름')
    qtable=pd.DataFrame(q*1e5,columns=e.CANCERS,index=np.arange(1,11));qtable.index.name='보험연도'
    st.dataframe(qtable.round(2),use_container_width=True)
    st.caption('국민 발생률을 최초 진단 확률의 대리값으로 사용. 연령군 기준률은 5년마다 변경.')
    st.line_chart(pd.DataFrame({'정상 계약 유지확률':np.r_[s,np.prod(1-q.sum(1)-d-l)]},index=np.arange(11)))
    st.dataframe(pd.DataFrame({'암종':e.CANCERS,'기준 진단금(원)':e.BASE,'현가계수':w,'기대보험금(원)':w*e.BASE}).round(6),hide_index=True,use_container_width=True)
    st.metric('사업비 포함 기대균형 보험료',won(p0+expense))
    st.latex(r'P_0=\frac{\sum_i w_i x_i}{A_0},\qquad w_i=\sum_t v^{t+1} S_t q_{t,i}')
    st.caption('확률적 모형의 경로 평균은 생존 확률과 위험률의 상관 때문에 이 기준 보험료와 정확히 일치하지 않을 수 있습니다.')
with t3:
    st.subheader('미래 공통 위험과 개별 청구 변동')
    # independence at the outer level; comparison on separate random samples
    C,A=sim(q,d,l,interest,N,sigma,n,inner,42)
    Ct,At=sim(q,d,l,interest,N,sigma,n,inner,43)
    p_safe=e.safe_price(C,A,e.BASE,alpha,expense)
    p=st.number_input('직접 비교할 연간 보험료 (원)',min_value=0,max_value=10000000,value=int(p_safe),step=1000,key='risk_price')
    st.caption('현재 조건의 개발 표본 기준 최소 보험료: '+won(p_safe)+' · 입력 보험료는 직접 수정할 수 있습니다.')
    loss=Ct@e.BASE-(p-expense)*At
    m=e.metrics(loss,alpha)
    k1,k2,k3,k4=st.columns(4);k1.metric('재원 부족 비율',f'{m["shortage"]:.2%}');k2.metric('VaR',eok(m['VaR']));k3.metric('TVaR',eok(m['TVaR']));k4.metric('평균 재원 잉여',eok(-m['mean']))
    fig=px.histogram(x=loss/1e8,nbins=60,labels={'x':'순손실 현가 (억 원)'})
    fig.add_vline(x=0,line_dash='dash');fig.add_vline(x=m['VaR']/1e8,line_color='red');st.plotly_chart(fig,use_container_width=True)
    path=e.risk_paths(q,d,l,sigma,min(n,5000),42)[:,:,e.CANCERS.index('갑상선')]*1e5
    lo,mid,hi=np.quantile(path,[.05,.5,.95],axis=0);st.line_chart(pd.DataFrame({'5%':lo,'중앙값':mid,'95%':hi},index=np.arange(1,11)))
    st.caption('시나리오별 공통 충격은 여섯 암종에 동일하게 적용. 변동성은 추정값이 아닌 가정. 장기 기준 경로는 모형 선택 결과를 연장한 것이 아닙니다.')
    cfix,afix=sim(q,d,l,interest,N,0.,n,inner,43)
    compare=pd.DataFrame([{'모형':'고정 위험률',**e.metrics(cfix@e.BASE-(p0)*afix,alpha)},{'모형':'확률적 위험률',**e.metrics(Ct@e.BASE-p0*At,alpha)}]);st.write('기준 순보험료에서의 모형 비교 (사업비 제외)');st.dataframe(compare,hide_index=True,use_container_width=True)
    st.caption(f'개발/평가 각각 {n:,}개 외부 경로 × {inner}회 내부 반복. 목표 충족 수준은 모형의 경험적 분위수이며 실제 위험률 보장이 아닙니다.')
    export(pd.DataFrame({'순손실_원':loss}),'risk_loss')
with t4:
    st.subheader('고객 보장 효과와 보험사의 위험 비교')
    st.warning('기본 경제적 부담 H는 실습용 가상 수치입니다. 실제 의료비와 환자 경제적 부담 원자료로 교체해야 합니다.')
    edited=st.data_editor(pd.DataFrame({'암종':e.CANCERS,'경제적부담_만원':e.H_DEFAULT/1e4}),disabled=['암종'],hide_index=True,num_rows='fixed',key='burden',use_container_width=True)
    H=edited['경제적부담_만원'].to_numpy(float)*1e4
    bp=st.slider('기존 기대보험금 대비 예산 (%)',60,130,100)/100
    retain=st.slider('유방암 기존 보장 유지율 (%)',0,100,0)/100
    cap=st.number_input('시장 연간 가격 상한 (가정, 원)',min_value=0,max_value=1000000,value=150000,step=1000)
    try:
        keep=np.zeros(6);keep[1]=retain
        x,z=e.optimize(w,H,budget*bp,retain=keep)
        # round down except floors; revalidate exact implementation if needed, so show continuous solution only
        result=pd.DataFrame({'암종':e.CANCERS,'기존 진단금(만원)':e.BASE/1e4,'최적 진단금(만원)':x/1e4,'기존 충족률(%)':np.minimum(e.BASE/H,1)*100,'최적 충족률(%)':np.minimum(x/H,1)*100})
        k1,k2,k3=st.columns(3);k1.metric('기존 최소 충족률',f'{min(1,np.min(e.BASE/H)):.2%}');k2.metric('최적 최소 충족률',f'{z:.2%}');k3.metric('최적 기준 순보험료',won(w@x/a))
        st.dataframe(result.round(2),hide_index=True,use_container_width=True)
        st.plotly_chart(px.bar(result,x='암종',y=['기존 충족률(%)','최적 충족률(%)'],barmode='group'),use_container_width=True)
        prices=[e.safe_price(C,A,b,alpha,expense) for b in [e.BASE,x]];common=max(prices)
        rows=[]
        for name,b,price in zip(['기존','최적'],[e.BASE,x],prices):
            mm=e.metrics(Ct@b-(common-expense)*At,alpha)
            rows.append({'상품':name,'개발 표본 필요보험료':price,'동일 평가 보험료':common,'재원부족확률(%)':mm['shortage']*100,'VaR(억원)':mm['VaR']/1e8,'TVaR(억원)':mm['TVaR']/1e8,'평균재원잉여(억원)':-mm['mean']/1e8})
        st.dataframe(pd.DataFrame(rows).round(3),hide_index=True,use_container_width=True)
        if prices[1]<=cap: st.success('개발 표본 기준 최적 상품의 필요 보험료가 가정한 가격 상한 이내입니다.')
        else: st.error('개발 표본 기준 필요 보험료가 가격 상한을 초과합니다. 예산·보장·재보험 가정 재검토가 필요합니다.')
        st.caption('연속형 최적해를 표시합니다. 실제 상품의 보장 단위 반올림, 수요 변화, 비용 및 독립 표본 위험 검증은 별도 필요합니다. 현재는 보장 최적화 후 가격을 검증하는 순차 방식입니다.')
        export(result,'product_design')
    except ValueError as err:
        st.error(str(err))
