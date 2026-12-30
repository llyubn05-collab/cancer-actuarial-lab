import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import engine as e
import numpy as np
import pytest

D=e.load_data(); Q=e.base_q(D); d,l=e.assumptions()

def test_data_and_forecast():
    assert Q.shape==(10,6)
    assert Q[0,0]==.001916
    r=e.series_table(D); val,score,sel,test=e.selected_models(r)
    assert len(val)==420 and len(test)==30
    assert sel.set_index('암종').loc['갑상선','모형']=='직전 연도'
    assert e.monitor(r['갑상선']).query('경보').index.tolist()==[2014,2021]

def test_actuarial_optimization():
    w,a,s=e.actuarial(Q,d,l);B=w@e.BASE
    assert np.isclose(B/a,95438.0616946)
    x,z=e.optimize(w,e.H_DEFAULT,B)
    assert np.isclose(z,.7724980899569758)
    assert w@x<=B+.001
    assert np.min(x/e.H_DEFAULT)>=z-1e-9
    x,z=e.optimize(w,e.H_DEFAULT,B,retain=[0,1,0,0,0,0]);assert x[1]>=e.BASE[1]-.001
    with pytest.raises(ValueError):e.optimize(w,e.H_DEFAULT,1)

def test_sim_and_price():
    C,A=e.simulate(Q,d,l,N=1000,n_outer=200,n_inner=2)
    assert C.shape==(400,6) and (A>=1000).all() and (C>=0).all()
    p=e.safe_price(C,A,e.BASE,.95)
    assert (C@e.BASE-p*A>0).mean()<=.05
    assert np.allclose(C,e.simulate(Q,d,l,N=1000,n_outer=200,n_inner=2)[0])

def test_tail():
    assert e.metrics([0,1,2,3],.75)['TVaR']==3
    assert np.isclose(e.metrics([0,1,2,3],.625)['TVaR'],(3+1)/1.5)
    assert e.metrics([0,1,2,3],.999)['TVaR']==pytest.approx(3)

def test_invalid():
    with pytest.raises(ValueError):e.actuarial(Q,d,np.ones(10))
