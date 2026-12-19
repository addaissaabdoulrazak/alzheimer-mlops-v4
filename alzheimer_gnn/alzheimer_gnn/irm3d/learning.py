"""Regression GNN sur descripteurs issus des voxels; test de plomberie sur fantomes."""
import numpy as np
import torch
from torch import nn

class SpatialGNN(nn.Module):
    def __init__(self,n_nodes=16,n_features=6):
        super().__init__()
        self.conv1=nn.Linear(n_features+n_nodes,24)
        self.conv2=nn.Linear(24,16)
        self.head=nn.Sequential(nn.Linear(n_nodes*16,32),nn.ReLU(),nn.Linear(32,2))
    def forward(self,x,a):
        eye=torch.eye(x.shape[1],device=x.device,dtype=x.dtype).expand(x.shape[0],-1,-1)
        h=torch.relu(self.conv1(a@torch.cat([x,eye],dim=-1)))
        h=torch.relu(self.conv2(a@h))
        return self.head(h.flatten(1))


def fit(x,a,y,train,val,test,with_edges=True,epochs=40,seed=42):
    train,val,test=map(np.asarray,(train,val,test))
    if set(train)&set(val) or set(train)&set(test) or set(val)&set(test): raise ValueError('Fuite entre participants')
    torch.manual_seed(seed)
    xm=x[train].mean((0,1)); xs=x[train].std((0,1)); xs=np.maximum(xs,1e-6)
    ym=y[train].mean(0); ys=np.maximum(y[train].std(0),1e-6)
    xx=torch.tensor((x-xm)/xs,dtype=torch.float32); yy=torch.tensor((y-ym)/ys,dtype=torch.float32)
    aa=torch.tensor(a,dtype=torch.float32) if with_edges else torch.eye(x.shape[1]).expand(len(x),-1,-1)
    model=SpatialGNN(); opt=torch.optim.Adam(model.parameters(),lr=.003); loss=nn.MSELoss()
    best=float('inf'); state=None; epoch_best=0; history=[]
    for e in range(epochs):
        model.train(); opt.zero_grad(); l=loss(model(xx[train],aa[train]),yy[train]); l.backward(); opt.step()
        model.eval()
        with torch.no_grad(): v=float(loss(model(xx[val],aa[val]),yy[val]))
        history.append([e+1,float(l.detach()),v])
        if v<best:
            best=v; state={k:t.detach().clone() for k,t in model.state_dict().items()}; epoch_best=e+1
    model.load_state_dict(state); model.eval()
    with torch.no_grad(): pred=model(xx[test],aa[test]).numpy()*ys+ym
    return pred,{'state_dict':state,'x_mean':torch.tensor(xm),'x_std':torch.tensor(xs),'y_mean':torch.tensor(ym),'y_std':torch.tensor(ys),'with_edges':with_edges,'mode':'synthetic_only'},epoch_best,history
