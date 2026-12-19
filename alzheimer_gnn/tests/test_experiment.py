import numpy as np
import pandas as pd
import pytest
from alzheimer_gnn.config import RESULTS_DIR,MODELS
from alzheimer_gnn.data import load_pairs
from alzheimer_gnn.experiment import split_patients,fit_scales,raw_inputs,transform,predict_saved

pytestmark = pytest.mark.private

def test_split():
    p=load_pairs();tr,va,te=split_patients(p);assert list(map(len,[tr,va,te]))==[404,87,87]
    assert set(tr).isdisjoint(va) and set(tr).isdisjoint(te) and set(va).isdisjoint(te)
    assert set(tr)|set(va)|set(te)==set(p.rid)

def test_scaling_train_only():
    p=load_pairs();tr,va,te=split_patients(p);a=p[p.rid.isin(tr)];b=p[p.rid.isin(te)]
    s=fit_scales(a);r,_=raw_inputs(a);np.testing.assert_allclose(s['features'].mean_,r.reshape(len(a),-1).mean(0,dtype=np.float64))
    tab,x,dt=transform(b,s);assert tab.shape==(len(b),49) and x.shape==(len(b),16,19) and dt.shape==(len(b),1)

def test_saved_inference():
    p=load_pairs();r=pd.read_csv(RESULTS_DIR/'predictions_test.csv').iloc[0];q=p[(p.rid==r.rid)&(p.date_t0==r.date_t0)&(p.date_t1==r.date_t1)]
    for name in MODELS:
        y=predict_saved(q,name)[0];np.testing.assert_allclose(y,[r[f'{name}_gauche'],r[f'{name}_droit']],atol=.02,rtol=.0001)
