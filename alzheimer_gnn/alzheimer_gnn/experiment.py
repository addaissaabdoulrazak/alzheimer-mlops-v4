"""Benchmark retrospectif sur mesures FreeSurfer, sans voxels."""
import copy,json,platform,importlib.metadata as md
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import joblib
from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from xgboost import XGBRegressor, __version__ as XGBOOST_VERSION
from .config import RESULTS_DIR,COLS,FEATURES,TARGETS,MODELS,SEED
from .data import load_pairs,verifier_paires
from .models import adjacency,RegionGNN,make_neural
NEURAL=['MLP','GNN','Sans_aretes']
TABULAR_PARAMS = {
    'Ridge': {'alpha': 10},
    'RandomForest': {'n_estimators': 200, 'min_samples_leaf': 3, 'max_features': .8, 'n_jobs': 2},
    'XGBoost': {'n_estimators': 180, 'max_depth': 3, 'learning_rate': .04, 'subsample': .85,
                'colsample_bytree': .85, 'n_jobs': 2, 'tree_method': 'hist'},
}
NEURAL_PARAMS = {'lr': .001, 'weight_decay': .0001, 'batch_size': 64, 'patience': 12, 'min_delta': 1e-5}


def scientific_versions():
    return {**{package: md.version(package)
               for package in ('numpy','pandas','scikit-learn','torch','matplotlib','joblib')},
            'xgboost': XGBOOST_VERSION}

def split_patients(p,seed=SEED):
    tr,tmp=train_test_split(np.sort(p.rid.unique()),test_size=.30,random_state=seed)
    va,te=train_test_split(tmp,test_size=.50,random_state=seed)
    assert not (set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
    return tr,va,te

def raw_inputs(p):
    x=p[FEATURES].to_numpy(np.float32).reshape(-1,len(COLS),2)
    return np.concatenate([x,x[:,:,1:2]-x[:,:,0:1]],axis=2),p[['jours_entre_visites']].to_numpy(np.float32)

def fit_scales(p):
    x,d=raw_inputs(p)
    return {'features':StandardScaler().fit(x.reshape(len(p),-1)), 'days':StandardScaler().fit(d),'targets':StandardScaler().fit(p[TARGETS].to_numpy(np.float32))}

def transform(p,s):
    raw,d=raw_inputs(p); z=s['features'].transform(raw.reshape(len(p),-1)).reshape(raw.shape).astype(np.float32); dt=s['days'].transform(d).astype(np.float32)
    tab=np.concatenate([z.reshape(len(p),-1),dt],axis=1); identity=np.broadcast_to(np.eye(len(COLS),dtype=np.float32),(len(p),len(COLS),len(COLS)))
    return tab,torch.from_numpy(np.concatenate([z,identity],axis=2)),torch.from_numpy(dt)

def fit_neural(name,x,dt,y,vx,vdt,vy,epochs,seed):
    torch.manual_seed(seed); model=make_neural(name); opt=torch.optim.Adam(model.parameters(),lr=NEURAL_PARAMS['lr'],weight_decay=NEURAL_PARAMS['weight_decay']); loss_fn=nn.MSELoss()
    loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x,dt,y),batch_size=NEURAL_PARAMS['batch_size'],shuffle=True,generator=torch.Generator().manual_seed(seed))
    best,stale,state,hist=float('inf'),0,None,[]
    for epoch in range(1,epochs+1):
        model.train(); total=0.
        for xb,db,yb in loader:
            opt.zero_grad(); loss=loss_fn(model(xb,db),yb);loss.backward();opt.step();total+=loss.item()*len(xb)
        model.eval()
        with torch.no_grad(): vl=loss_fn(model(vx,vdt),vy).item()
        hist.append(dict(epoch=epoch,train_mse_standardisee=total/len(x),validation_mse_standardisee=vl))
        if vl<best-NEURAL_PARAMS['min_delta']: best,stale,state,best_epoch=vl,0,copy.deepcopy(model.state_dict()),epoch
        else: stale+=1
        if stale>=NEURAL_PARAMS['patience']: break
    if state is None: raise RuntimeError('Entrainement non fini')
    model.load_state_dict(state); model.eval()
    return model,pd.DataFrame(hist),best_epoch

def fit_models(train,val,evaluate,epochs=60,seed=SEED,out=None,names=MODELS):
    assert set(train.rid).isdisjoint(val.rid)
    s=fit_scales(train)
    if evaluate is not None:
        assert set(train.rid).isdisjoint(evaluate.rid) and set(val.rid).isdisjoint(evaluate.rid)
        et,ex,edt = transform(evaluate, s)
    elif out is None:
        raise ValueError('Un dossier de sortie est requis pour entraîner sans évaluation.')
    tab,x,dt=transform(train,s); _,vx,vdt=transform(val,s)
    y=train[TARGETS].to_numpy(np.float32); yz=s['targets'].transform(y).astype(np.float32); vy=s['targets'].transform(val[TARGETS].to_numpy(np.float32)).astype(np.float32)
    preds={}
    if out: out.mkdir(parents=True,exist_ok=True); joblib.dump(s,out/'normalisation.joblib')
    for name in names:
        if name=='Mediane':
            m=np.median(y,axis=0)
            if evaluate is not None: pred=np.broadcast_to(m,(len(evaluate),2)).copy()
            if out: joblib.dump(m,out/'Mediane.joblib')
        elif name in NEURAL:
            m,h,best=fit_neural(name,x,dt,torch.from_numpy(yz),vx,vdt,torch.from_numpy(vy),epochs,seed)
            if evaluate is not None:
                with torch.no_grad(): pred=s['targets'].inverse_transform(m(ex,edt).numpy())
            if out: h.to_csv(out/f'historique_{name}.csv',index=False); torch.save(dict(state_dict=m.state_dict(),best_epoch=best),out/f'{name}.pt'); print(f'{name}: meilleure epoque {best}',flush=True)
        else:
            if name=='Ridge': m=Ridge(**TABULAR_PARAMS[name])
            elif name=='RandomForest': m=RandomForestRegressor(**TABULAR_PARAMS[name],random_state=seed)
            elif name=='XGBoost': m=MultiOutputRegressor(XGBRegressor(**TABULAR_PARAMS[name],random_state=seed))
            else: raise ValueError(name)
            m.fit(tab,yz)
            if evaluate is not None: pred=s['targets'].inverse_transform(m.predict(et))
            if out: joblib.dump(m,out/f'{name}.joblib')
        if evaluate is not None:
            if not np.isfinite(pred).all(): raise ValueError(name+' prediction non finie')
            preds[name]=pred
    return preds

def metrics_table(p,preds):
    y=p[TARGETS].to_numpy(float); rows=[]
    for name,pr in preds.items():
        for i,side in enumerate(['gauche','droit']):
            rows.append(dict(modele=name,cote=side,MAE_mm3=mean_absolute_error(y[:,i],pr[:,i]),RMSE_mm3=np.sqrt(mean_squared_error(y[:,i],pr[:,i])),R2=r2_score(y[:,i],pr[:,i])))
    return pd.DataFrame(rows)

def cross_validate(dev,folds=5,epochs=60):
    rows=[]; info=[]
    for k,(ti,vi) in enumerate(GroupKFold(n_splits=folds).split(dev,groups=dev.rid),1):
        pool,ev=dev.iloc[ti],dev.iloc[vi]; tr,va=train_test_split(np.sort(pool.rid.unique()),test_size=.15,random_state=SEED+k)
        a,b=pool[pool.rid.isin(tr)],pool[pool.rid.isin(va)]
        print(f'CV {k}/{folds}: {a.rid.nunique()} train, {b.rid.nunique()} validation interne, {ev.rid.nunique()} evaluation',flush=True)
        m=metrics_table(ev,fit_models(a,b,ev,epochs,SEED+k));m.insert(0,'fold',k);rows.append(m)
        info.append(dict(fold=k,train_patients=a.rid.nunique(),validation_interne_patients=b.rid.nunique(),evaluation_patients=ev.rid.nunique(),evaluation_paires=len(ev)))
    return pd.concat(rows,ignore_index=True),pd.DataFrame(info)

def run(epochs=60,folds=5,out=RESULTS_DIR,p=None):
    if epochs<1 or folds not in [0,3,5]: raise ValueError('epochs >=1; folds 0, 3 ou 5')
    torch.set_num_threads(2);p=load_pairs() if p is None else verifier_paires(p);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    tr,va,te=split_patients(p);groups=[p[p.rid.isin(g)] for g in [tr,va,te]]
    stats={n:{'patients':int(g.rid.nunique()),'paires':len(g)} for n,g in zip(['train','validation','test'],groups)}
    print(json.dumps(stats,indent=2),flush=True);(out/'effectifs_split.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    pd.DataFrame({'rid':np.concatenate([tr,va,te]),'ensemble':np.repeat(['train','validation','test'],[len(tr),len(va),len(te)])}).to_csv(out/'split_patients.csv',index=False)
    if folds:
        cv,info=cross_validate(p[~p.rid.isin(te)],folds,epochs);cv.to_csv(out/'validation_croisee_detail.csv',index=False);info.to_csv(out/'validation_croisee_effectifs.csv',index=False)
        summary=cv.groupby(['modele','cote'],sort=False)[['MAE_mm3','RMSE_mm3','R2']].agg(['mean','std']);summary.columns=['_'.join(c) for c in summary.columns];summary.reset_index().to_csv(out/'validation_croisee_resume.csv',index=False)
    preds=fit_models(*groups,epochs,SEED,out); metrics=metrics_table(groups[2],preds);metrics.to_csv(out/'metriques_test.csv',index=False);print(metrics.round(3).to_string(index=False),flush=True)
    t=groups[2].reset_index(drop=True);pf=pd.DataFrame({'cas':np.arange(1,len(t)+1),'rid':t.rid,'date_t0':t.date_t0,'date_t1':t.date_t1,'jours':t.jours_entre_visites,'reference_gauche':t[TARGETS[0]],'reference_droit':t[TARGETS[1]]})
    for name,pr in preds.items():
        for i,side in enumerate(['gauche','droit']): pf[f'{name}_{side}']=pr[:,i];pf[f'{name}_erreur_{side}']=np.abs(pr[:,i]-t[TARGETS[i]])
    pf.to_csv(out/'predictions_test.csv',index=False);pf.assign(erreur_moyenne=(pf.GNN_erreur_gauche+pf.GNN_erreur_droit)/2).sort_values('erreur_moyenne',ascending=False).head(20).to_csv(out/'erreurs_gnn_top20.csv',index=False)
    cfg=dict(python=platform.python_version(),plateforme=platform.platform(),seed=SEED,epochs_max=epochs,folds=folds,mode='retrospectif_T0_T1',test_deja_utilise_v2=True,hyperparametres='fixes a priori pour V3; pas de recherche sur test',versions=scientific_versions())
    (out/'experience.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    from .report import figures,make_report
    figures(p,out);make_report(out);return metrics

def model_filename(name):
    if name not in MODELS:
        raise ValueError('Modèle inconnu')
    return f"{name}.pt" if name in NEURAL else f"{name}.joblib"


class SavedPredictor:
    """Inférence CPU partagée par la démonstration V3 et le service V4."""

    def __init__(self, name, out=RESULTS_DIR, scales=None):
        self.name = name
        out = Path(out)
        artifact = out/model_filename(name)
        self.scales = joblib.load(out/'normalisation.joblib') if scales is None else scales
        if name in NEURAL:
            self.model = make_neural(name)
            checkpoint = torch.load(artifact, map_location='cpu', weights_only=True)
            self.model.load_state_dict(checkpoint['state_dict'])
            self.model.eval()
        else:
            self.model = joblib.load(artifact)

    def predict(self, pairs):
        tab, x, days = transform(pairs, self.scales)
        if self.name == 'Mediane':
            return np.broadcast_to(self.model, (len(pairs), 2)).copy()
        if self.name in NEURAL:
            with torch.inference_mode():
                standardized = self.model(x, days).numpy()
        else:
            standardized = self.model.predict(tab)
        return self.scales['targets'].inverse_transform(standardized)


def predict_saved(p,name,out=RESULTS_DIR):
    return SavedPredictor(name, out).predict(p)
