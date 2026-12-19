"""Figures et demonstration HTML autonome."""
import base64,html,json,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .config import FIGURES_DIR,RESULTS_DIR,TARGETS,MODELS

def save(fig,path):
    fig.tight_layout();fig.savefig(path,dpi=140,bbox_inches='tight');plt.close(fig)

def figures(p,out):
    dest=out/'figures';dest.mkdir(exist_ok=True);m=pd.read_csv(out/'metriques_test.csv');pr=pd.read_csv(out/'predictions_test.csv')
    fig,ax=plt.subplots(figsize=(8,4));ax.hist(p.jours_entre_visites,bins=30);ax.set(title='Intervalles entre visites',xlabel='Jours',ylabel='Paires');save(fig,dest/'01_intervalles.png')
    fig,ax=plt.subplots(figsize=(8,4));ax.hist(p[TARGETS[0]],bins=45,alpha=.65,label='Gauche');ax.hist(p[TARGETS[1]],bins=45,alpha=.65,label='Droit');ax.set(title='Variations hippocampiques de reference',xlabel='T1 - T0 (mm3)',ylabel='Paires');ax.legend();save(fig,dest/'02_cibles.png')
    fig,ax=plt.subplots(figsize=(10,4));m.pivot(index='modele',columns='cote',values='MAE_mm3').reindex(MODELS).plot.bar(ax=ax,rot=20);ax.set(title='Erreur absolue moyenne - test',ylabel='MAE (mm3)',xlabel='');save(fig,dest/'03_mae.png')
    fig,ax=plt.subplots(figsize=(8,4));h=pd.read_csv(out/'historique_GNN.csv');ax.plot(h.epoch,h.train_mse_standardisee,label='Train');ax.plot(h.epoch,h.validation_mse_standardisee,label='Validation');ax.set(title='Apprentissage GNN',xlabel='Epoque',ylabel='MSE standardisee');ax.legend();save(fig,dest/'04_apprentissage.png')
    fig,ax=plt.subplots(figsize=(7,5));ax.scatter(pr.reference_gauche,pr.GNN_gauche,s=13,alpha=.55,label='Gauche');ax.scatter(pr.reference_droit,pr.GNN_droit,s=13,alpha=.55,label='Droit');v=pr[['reference_gauche','reference_droit','GNN_gauche','GNN_droit']].to_numpy();ax.plot([v.min(),v.max()],[v.min(),v.max()],'--');ax.set(title='GNN : reference vs estimation (test)',xlabel='Reference FreeSurfer (mm3)',ylabel='Estimation (mm3)');ax.legend();save(fig,dest/'05_predictions.png')
    fig,ax=plt.subplots(figsize=(8,4));ax.hist(pr.GNN_erreur_gauche,bins=30,alpha=.65,label='Gauche');ax.hist(pr.GNN_erreur_droit,bins=30,alpha=.65,label='Droit');ax.set(title='Distribution des erreurs GNN',xlabel='Erreur absolue (mm3)',ylabel='Paires');ax.legend();save(fig,dest/'06_erreurs.png')
    if (out/'validation_croisee_resume.csv').exists():
        cv=pd.read_csv(out/'validation_croisee_resume.csv');fig,ax=plt.subplots(figsize=(10,4));x=np.arange(len(MODELS));w=.36
        for i,side in enumerate(['gauche','droit']):
            a=cv[cv.cote.eq(side)].set_index('modele').reindex(MODELS);ax.bar(x+(i-.5)*w,a.MAE_mm3_mean,w,yerr=a.MAE_mm3_std,capsize=3,label=side)
        ax.set_xticks(x,MODELS,rotation=20);ax.set(ylabel='MAE (mm3)',title='Validation croisee par patient : moyenne +/- ecart type');ax.legend();save(fig,dest/'07_cv.png')
    if out.resolve()==RESULTS_DIR.resolve():
        FIGURES_DIR.mkdir(parents=True,exist_ok=True)
        for f in dest.glob('*.png'): shutil.copy2(f,FIGURES_DIR/f.name)

def make_report(out):
    m=pd.read_csv(out/'metriques_test.csv');pr=pd.read_csv(out/'predictions_test.csv');stats=json.loads((out/'effectifs_split.json').read_text());cfg=json.loads((out/'experience.json').read_text())
    cases=json.dumps(pr.drop(columns=['rid','date_t0','date_t1']).to_dict(orient='records'),allow_nan=False)
    table=m.round(3).to_html(index=False,border=0);cv=out/'validation_croisee_resume.csv';cvtable=pd.read_csv(cv).round(3).to_html(index=False,border=0) if cv.exists() else '<p>Non lancee pour cette execution.</p>'
    images=''.join(f'<figure><img alt="{html.escape(f.stem)}" src="data:image/png;base64,{base64.b64encode(f.read_bytes()).decode()}"><figcaption>{html.escape(f.stem)}</figcaption></figure>' for f in sorted((out/'figures').glob('*.png')))
    options=''.join(f'<option>{n}</option>' for n in MODELS)
    statcards=''.join(f'<div class="stat"><b>{n}</b><div class="num">{s["patients"]} patients</div>{s["paires"]} paires</div>' for n,s in stats.items())
    s=f'''<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Alzheimer | Axe 1</title><style>
*{{box-sizing:border-box}}body{{font:16px/1.55 system-ui,sans-serif;background:#f2f5f6;color:#21333d;margin:0}}main{{max-width:1120px;margin:auto;padding:26px}}header{{background:#173f4d;color:white;padding:28px;border-radius:12px}}h1{{font-size:30px;margin:0}}h2{{font-size:22px;margin:0 0 15px}}section{{background:white;margin:20px 0;padding:24px;border-radius:12px;box-shadow:0 1px 4px #ced5d9}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px}}.stat{{background:#edf4f4;padding:15px;border-radius:8px}}.num{{font-size:27px;font-weight:700;color:#146878}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:9px 11px;border-bottom:1px solid #dbe2e5;text-align:right;white-space:nowrap}}th{{background:#e5eeee}}th:first-child,td:first-child{{text-align:left}}figure{{margin:0;padding:8px;border:1px solid #dbe2e5;border-radius:8px}}img{{width:100%;height:auto}}figcaption{{font-size:13px;color:#566}}select,input,button{{font:inherit;padding:7px;border:1px solid #aabbbf;border-radius:5px}}.cases{{display:flex;gap:14px;flex-wrap:wrap;align-items:center}}footer{{font-size:13px;color:#566}}
</style></head><body><main><header><p>PROJET DATA SCIENCE | AXE 1</p><h1>Analyse longitudinale Alzheimer</h1><p>Benchmark reel de regression a partir des volumes FreeSurfer. Demonstration privee, hors ligne.</p></header>
<section><h2>Donnees et protocole</h2><div class="grid">{statcards}</div><p>Deux visites par paire, 16 regions, volumes T0/T1 et differences, intervalle en jours. Cibles : deltas hippocampiques gauche/droit. Les hippocampes ne sont pas des entrees. Decoupage par patient, normalisation ajustee uniquement au train. Test historique deja utilise en V2.</p></section>
<section><h2>Metriques du jeu de test</h2><p>MAE et RMSE en mm3 (plus bas = mieux), R2 (plus haut = mieux). Hyperparametres fixes.</p><div class="scroll">{table}</div></section>
<section><h2>Demonstration : cas du jeu de test</h2><p>Predictions enregistrees lors de l'execution reelle, pas de nouveau calcul dans le navigateur. Le script 04 permet l'inference en direct.</p><div class="cases"><label>Cas <input id="case" type="number" min="1" max="{len(pr)}" value="1"></label><label>Modele <select id="model">{options}</select></label><button onclick="show()">Afficher</button></div><p id="days"></p><div class="scroll"><table><thead><tr><th>Hippocampe</th><th>Reference</th><th>Estimation</th><th>Erreur absolue</th></tr></thead><tbody id="output"></tbody></table></div></section>
<section><h2>Validation croisee sur developpement</h2><p>{cfg['folds']} plis; les patients du test sont exclus; validation interne pour l'arret anticipe.</p><div class="scroll">{cvtable}</div></section><section><h2>Figures de l'experience</h2><div class="grid">{images}</div></section><section><h2>Limites et suite</h2><p>Estimation retrospective car T1 est une entree. Pas de diagnostic, pas de segmentation ni d'apprentissage sur voxels. Les mesures FreeSurfer longitudinales peuvent exploiter plusieurs visites. Graphe heuristique, pas de connectome. Le test V2 ayant ete consulte, une future cohorte independante est souhaitable. Les IRM brutes sont en cours d'acquisition.</p></section><footer>Python {cfg['python']} | PyTorch {cfg['versions']['torch']} | seed {cfg['seed']} | usage prive ADNI</footer></main>
<script>const data={cases};const input=document.getElementById('case');const select=document.getElementById('model');select.value='GNN';function show(){{const i=Number(input.value);if(!Number.isInteger(i)||i<1||i>data.length){{document.getElementById('output').textContent='Choisir un cas valide.';return;}}const c=data[i-1],m=select.value;document.getElementById('days').textContent='Intervalle : '+c.jours+' jours. Unites : mm3.';document.getElementById('output').innerHTML=['gauche','droit'].map(s=>'<tr><td>'+s+'</td><td>'+c['reference_'+s].toFixed(2)+'</td><td>'+c[m+'_'+s].toFixed(2)+'</td><td>'+c[m+'_erreur_'+s].toFixed(2)+'</td></tr>').join('');}}input.addEventListener('change',show);select.addEventListener('change',show);show();</script></body></html>'''
    (out/'DEMO.html').write_text(s,encoding='utf-8')
