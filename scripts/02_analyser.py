import _bootstrap
from alzheimer_gnn.data import load_pairs
from alzheimer_gnn.config import TARGETS
if __name__=='__main__':
    p=load_pairs();print('Patients:',p.rid.nunique(),'Paires:',len(p),'Valeurs manquantes:',p.isna().sum().sum());print(p[['jours_entre_visites']+TARGETS].describe().round(2).to_string())
