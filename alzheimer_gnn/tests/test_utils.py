import pytest
from alzheimer_gnn import variations_hippocampiques
from alzheimer_gnn.custom_funcs import variations_hippocampiques as public_fn

def test_import_and_calculation():
    assert public_fn is variations_hippocampiques
    d,p=variations_hippocampiques(3162,3125);assert d==-37 and round(p,2)==-1.17

@pytest.mark.parametrize('a,b',[(0,3100),(3100,0),(-1,3100)])
def test_invalid(a,b):
    with pytest.raises(ValueError): variations_hippocampiques(a,b)
