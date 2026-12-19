import numpy as np
import pytest
import torch
from zipfile import ZipFile
from alzheimer_gnn.irm3d.phantom import generate,SPACING
from alzheimer_gnn.irm3d.volumes import volume,normalize,shift_phantom,apply_shift,dice,graph_features
from alzheimer_gnn.irm3d.learning import SpatialGNN,fit
from alzheimer_gnn.irm3d.archives import inventory


def test_volume_physical():
    a=np.array([[[1,1],[0,0]],[[0,0],[0,0]]]); assert volume(a,1,(1,2,3))==12


def test_normalize():
    a=np.arange(8).reshape(2,2,2); x=normalize(a,a>0); assert abs(x[a>0].mean())<1e-6; assert np.isclose(x[a>0].std(),1)


def test_registration():
    a,m,b,n,s=generate(2026); recovered=shift_phantom(a>0,b>0); assert np.array_equal(recovered,-s); assert dice(a>0,apply_shift(b,recovered)>0)>=dice(a>0,b>0)


def test_graph_shape_and_symmetry():
    a,m,b,n,_=generate(2026); x,g,y,c=graph_features(a,m,b,n,SPACING); assert x.shape==(16,6) and g.shape==(16,16) and y.shape==(2,) and c.shape==(16,3); assert np.allclose(g,g.T); assert np.all(np.diag(g)>0)


def test_hippocampus_exclusion():
    a,m,b,n,_=generate(2026); x,g,y,c=graph_features(a,m,b,n,SPACING); n2=n.copy(); point=np.argwhere(n==17)[0]; n2[tuple(point)]=0; b2=b.copy(); b2[n==17]=999; x2,g2,y2,c2=graph_features(a,m,b2,n2,SPACING); assert np.array_equal(x,x2) and np.array_equal(g,g2); assert y2[0]==y[0]-1 and y2[1]==y[1]


def test_missing_region_rejected():
    a,m,b,n,_=generate(2026); m[m==1]=0
    with pytest.raises(ValueError): graph_features(a,m,b,n,SPACING)


def test_model_shape():
    model=SpatialGNN(); assert model(torch.zeros(3,16,6),torch.eye(16).expand(3,-1,-1)).shape==(3,2)


def test_split_guard():
    with pytest.raises(ValueError): fit(np.zeros((3,16,6)),np.zeros((3,16,16)),np.zeros((3,2)),[0],[0],[2])


def test_archive_inventory(tmp_path):
    with ZipFile(tmp_path/'a.zip','w') as z: z.writestr('ADNI/x/I1234/a.dcm','a'); z.writestr('other.txt','b')
    (tmp_path/'bad.zip').write_bytes(b'bad'); reports,seen=inventory(tmp_path); assert seen=={1234:1}; assert any(r['statut']=='illisible' for r in reports)
