"""Construction de la cohorte ML stricte depuis les tables autorisees ADNI."""
import json
import numpy as np
import pandas as pd
from .config import RAW_DIR, CLEAN_DIR, ROOT, REGIONS, COLS, FEATURES, TARGETS


def construire_paires(visites):
    rows = []
    for rid, g in visites.groupby('RID', sort=True):
        g = g.sort_values('EXAMDATE')
        for (_, a), (_, b) in zip(g.iloc[:-1].iterrows(), g.iloc[1:].iterrows()):
            row = {'rid': int(rid), 'ptid': a.PTID, 'date_t0': a.EXAMDATE.date().isoformat(),
                   'date_t1': b.EXAMDATE.date().isoformat(), 'loni_uid_t0': int(a.LONIUID),
                   'loni_uid_t1': int(b.LONIUID), 'jours_entre_visites': (b.EXAMDATE-a.EXAMDATE).days}
            for c in COLS:
                row[f'{c}_t0'], row[f'{c}_t1'] = float(a[c]), float(b[c])
            for c, side in [('ST29SV','gauche'), ('ST88SV','droit')]:
                row[f'volume_{side}_t0_mm3'] = float(a[c])
                row[f'volume_{side}_t1_mm3'] = float(b[c])
                row[f'delta_{side}_mm3'] = float(b[c]-a[c])
            rows.append(row)
    return pd.DataFrame(rows)


def verifier_paires(p):
    required = ['rid','ptid','date_t0','date_t1','loni_uid_t0','loni_uid_t1','jours_entre_visites'] + FEATURES + TARGETS
    absent = set(required)-set(p.columns)
    if absent: raise ValueError(f'Colonnes manquantes: {sorted(absent)}')
    if p.empty or p[required].isna().any().any(): raise ValueError('Paires vides ou valeurs manquantes')
    if p.duplicated(['rid','date_t0','date_t1']).any(): raise ValueError('Paires dupliquees')
    dt = (pd.to_datetime(p.date_t1)-pd.to_datetime(p.date_t0)).dt.days
    if not (dt.eq(p.jours_entre_visites) & dt.gt(0)).all(): raise ValueError('Dates ou intervalle invalides')
    if not np.isfinite(p[FEATURES+TARGETS].to_numpy(float)).all(): raise ValueError('Valeurs non finies')
    if not p[FEATURES].gt(0).all().all(): raise ValueError('Volumes non positifs')
    for side in ['gauche','droit']:
        if not np.allclose(p[f'delta_{side}_mm3'], p[f'volume_{side}_t1_mm3']-p[f'volume_{side}_t0_mm3']):
            raise ValueError('Cible incoherente')
    return p


def prepare(raw_dir=RAW_DIR, output_dir=ROOT/'data'):
    clean_dir, processed_dir = output_dir/'cleaned', output_dir/'processed'
    for folder in [clean_dir, processed_dir]: folder.mkdir(parents=True, exist_ok=True)
    fs = pd.read_csv(raw_dir/'UCSFFSL_02_01_16_29Oct2026.csv', low_memory=False)
    roster = pd.read_csv(raw_dir/'ROSTER_29Oct2026.csv')[['RID','PTID']].drop_duplicates()
    df = fs.merge(roster, on='RID', how='inner', validate='many_to_one')
    df['EXAMDATE'] = pd.to_datetime(df.EXAMDATE, errors='coerce')
    numeric = COLS+['ST29SV','ST88SV','FLDSTRENG']
    df[numeric] = df[numeric].apply(pd.to_numeric, errors='coerce')
    mask = (df.STATUS.eq('complete') & df.OVERALLQC.eq('Pass') & df.EXAMDATE.notna()
            & df.LONIUID.notna() & df.FLDSTRENG.eq(1.5) & df[numeric].gt(0).all(axis=1)
            & np.isfinite(df[numeric]).all(axis=1))
    v = df.loc[mask].copy()
    n_qc = len(v)
    subset = ['RID','PTID','EXAMDATE','LONIUID','IMAGEUID','FLDSTRENG','OVERALLQC','STATUS'] + COLS + ['ST29SV','ST88SV']
    v[subset].to_csv(processed_dir/'visites_eligibles_avant_dedoublonnage.csv', index=False)
    v = v.loc[~v.duplicated(['RID','EXAMDATE'], keep=False)].sort_values(['RID','EXAMDATE'])
    v[subset].to_csv(clean_dir/'visites_ml.csv', index=False)
    p = verifier_paires(construire_paires(v))
    p.to_csv(clean_dir/'paires_ml.csv', index=False)
    pd.DataFrame(REGIONS, columns=['code','region']).to_csv(clean_dir/'regions_ml.csv', index=False)
    stats = {'lignes_freesurfer':len(fs),'patients_freesurfer':int(fs.RID.nunique()),'visites_qc':n_qc,
             'visites_ambigues_exclues':n_qc-len(v),'visites_retenues':len(v),
             'patients_paires':int(p.rid.nunique()),'paires_ml':len(p),'regions':len(COLS)}
    (output_dir/'statistiques_ml.json').write_text(json.dumps(stats,indent=2), encoding='utf-8')
    print(json.dumps(stats, indent=2), flush=True)
    return p


def load_pairs():
    return verifier_paires(pd.read_csv(CLEAN_DIR/'paires_ml.csv'))
