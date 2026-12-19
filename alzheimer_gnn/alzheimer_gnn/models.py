"""Modeles neuronaux : graphe heuristique, ablation et MLP."""
import numpy as np
import torch
from torch import nn
from .config import COLS


def adjacency():
    n = len(COLS)
    a = np.eye(n, dtype=np.float32)
    for i in range(0,n,2):
        a[i,i+1] = a[i+1,i] = 1
        if i+2 < n:
            for s in [0,1]: a[i+s,i+s+2] = a[i+s+2,i+s] = 1
    deg = a.sum(1)**-.5
    return torch.tensor(deg[:,None]*a*deg[None,:])


class RegionGNN(nn.Module):
    def __init__(self,a):
        super().__init__()
        self.register_buffer('a',a)
        n = a.shape[0]
        self.fc1 = nn.Linear(3+n,32)
        self.fc2 = nn.Linear(32,24)
        self.head = nn.Sequential(nn.Linear(n*24+1,64),nn.ReLU(),nn.Dropout(.15),nn.Linear(64,2))
    def forward(self,x,dt):
        h = torch.relu(self.fc1(self.a@x))
        h = torch.relu(self.fc2(self.a@h))
        return self.head(torch.cat([h.flatten(1),dt],dim=1))


class RegionMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(len(COLS)*3+1,128),nn.ReLU(),nn.Dropout(.15),nn.Linear(128,64),nn.ReLU(),nn.Dropout(.15),nn.Linear(64,2))
    def forward(self,x,dt):
        return self.net(torch.cat([x[:,:,:3].flatten(1),dt],dim=1))


def make_neural(name):
    if name == 'MLP': return RegionMLP()
    if name == 'GNN': return RegionGNN(adjacency())
    if name == 'Sans_aretes': return RegionGNN(torch.eye(len(COLS)))
    raise ValueError(name)
