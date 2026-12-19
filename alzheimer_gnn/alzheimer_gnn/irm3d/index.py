"""Rapprochement local des paires tabulaires et des acquisitions ADNI."""
from pathlib import Path
from zipfile import ZipFile
import json
import pandas as pd


def build_index(root, output):
    root, output = Path(root), Path(output)
    pairs = pd.read_csv(root / 'data/cleaned/paires_ml.csv', dtype={'ptid':str})
    split = pd.read_csv(root / 'results/split_patients.csv')
    if split.rid.duplicated().any():
        raise ValueError('Partition patient non unique')
    with ZipFile(root / 'data/processed/ADNI_correspondance_20261203.zip') as z:
        names = [n for n in z.namelist() if n.endswith('/correspondances_exactes.csv') or n == 'correspondances_exactes.csv']
        if len(names)!=1:
            raise ValueError('Catalogue exact introuvable ou ambigu')
        with z.open(names[0]) as f:
            cat = pd.read_csv(f, dtype={'ptid':str,'subject_id':str})
    keys = ['rid','ptid','date','loni_uid']
    if cat.duplicated(keys).any() or cat.image_id.duplicated().any():
        raise ValueError('Correspondances non uniques')
    if not ((cat.ptid==cat.subject_id)&(pd.to_datetime(cat.date)==pd.to_datetime(cat.image_date))&(cat.loni_uid==cat.loni_series)).all():
        raise ValueError('Catalogue incoherent')
    cols = ['rid','ptid','date_t0','date_t1','loni_uid_t0','loni_uid_t1','jours_entre_visites','delta_gauche_mm3','delta_droit_mm3']
    out = pairs[cols].merge(split,on='rid',how='left',validate='many_to_one')
    if out.ensemble.isna().any():
        raise ValueError('Partition manquante')
    for t in ('t0','t1'):
        c = cat[keys+['image_id','series_instance_uid']].rename(columns={k:f'{k}_{t}' for k in ('date','loni_uid','image_id','series_instance_uid')})
        out = out.merge(c,on=['rid','ptid',f'date_{t}',f'loni_uid_{t}'],how='left',validate='many_to_one')
        out[f'image_id_{t}'] = out[f'image_id_{t}'].astype('Int64')
    out['catalogue_complet'] = out.image_id_t0.notna() & out.image_id_t1.notna()
    out['statut_images'] = 'non_verifiees_localement'
    full = out[out.catalogue_complet].copy()
    summary = {'paires_total':len(out),'paires_catalogue_complet':len(full),'patients_catalogue_complet':int(full.rid.nunique()),'images_catalogue':int(cat.image_id.nunique()),'patients_catalogue':int(cat.rid.nunique()),'partition_paires_completes':{str(k):{'paires':len(g),'patients':int(g.rid.nunique())} for k,g in full.groupby('ensemble')},'images_locales_verifiees':None,'note':'Correspondance catalogue uniquement; aucune preuve de reception ni de QC.'}
    output.mkdir(parents=True,exist_ok=True)
    out.to_csv(output/'index_paires_axe2_prive.csv',index=False)
    (output/'resume_index.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    return summary
