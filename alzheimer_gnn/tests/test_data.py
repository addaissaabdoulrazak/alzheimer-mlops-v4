import pytest
import pandas as pd
from alzheimer_gnn.data import load_pairs,verifier_paires

pytestmark = pytest.mark.private

def test_real_data():
    p=load_pairs();assert len(p)==1867 and p.rid.nunique()==578

def test_invalid_delta():
    p=load_pairs().head(4).copy();p.loc[p.index[0],'delta_gauche_mm3']+=10
    with pytest.raises(ValueError): verifier_paires(p)

def test_duplicate():
    p=load_pairs().head(4);p=pd.concat([p,p.iloc[:1]])
    with pytest.raises(ValueError): verifier_paires(p)
