import torch
from alzheimer_gnn.models import adjacency,make_neural

def test_graph():
    a=adjacency();assert a.shape==(16,16) and torch.allclose(a,a.T) and (a.diag()>0).all()
    assert torch.count_nonzero(a-torch.diag(a.diag()))>0

def test_shapes():
    for name in ['GNN','Sans_aretes','MLP']:
        assert make_neural(name)(torch.zeros(4,16,19),torch.zeros(4,1)).shape==(4,2)
