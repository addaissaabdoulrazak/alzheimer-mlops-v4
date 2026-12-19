"""Exécuter sur CPU. Aucun accès ADNI. Ne jamais comparer les scores aux scores cliniques."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from alzheimer_gnn.irm3d.phantom import generate,SPACING
from alzheimer_gnn.irm3d.volumes import graph_features,shift_phantom,apply_shift,dice
from alzheimer_gnn.irm3d.learning import fit
ROOT=Path(__file__).resolve().parents[1]


def run(out):
    out.mkdir(parents=True,exist_ok=True); torch.set_num_threads(1)
    feats=[]; graphs=[]; targets=[]; dices=[]; errors=[]
    n=60
    for j in range(n):
        i0,m0,i1,m1,known=generate(2026+j)
        s=shift_phantom(i0>0,i1>0); reg=apply_shift(i1,s,order=1); mreg=apply_shift(m1,s)
        dices.append([dice(i0>0,i1>0),dice(i0>0,reg>0)]); errors.append(int(np.max(np.abs(s+known))))
        # Native volumes preserved; alignment only for visualization.
        x,a,y,coords=graph_features(i0,m0,i1,m1,SPACING)
        feats.append(x); graphs.append(a); targets.append(y)
        if j==0:
            np.savez_compressed(out/'fantome_exemple.npz',image_t0=i0,labels_t0=m0,image_t1=i1,labels_t1=m1,aligned_t1=reg,aligned_labels_t1=mreg,spacing=SPACING)
            fig,ax=plt.subplots(1,4,figsize=(12,3.5),layout='constrained')
            z=19
            for k,img,title in [(0,i0,'T0'),(1,i1,'T1 decale'),(2,reg,'T1 aligne')]:
                ax[k].imshow(img[:,:,z].T,cmap='gray',origin='lower',vmin=0,vmax=140); ax[k].set_title(title); ax[k].axis('off')
            ax[3].imshow(i0[:,:,z].T,cmap='gray',origin='lower'); mask=np.ma.masked_where(m0[:,:,z].T==0,m0[:,:,z].T); ax[3].imshow(mask,cmap='tab20',origin='lower',alpha=.65,vmin=1,vmax=18); ax[3].set_title('Masques connus T0'); ax[3].axis('off')
            fig.suptitle('FANTOME SYNTHETIQUE - pas une IRM de patient'); fig.savefig(out/'fantome_recalage.png',dpi=160); plt.close(fig)
            fig=plt.figure(figsize=(7,5),layout='constrained'); ax=fig.add_subplot(projection='3d')
            for u,v in zip(*np.where(np.triu(a,1)>0)):
                ax.plot(*coords[[u,v]].T,color='#719aa3',alpha=.65)
            ax.scatter(*coords.T,c='#176f80',s=35)
            for k,p in enumerate(coords): ax.text(*p,str(k+1),fontsize=8)
            ax.set(xlabel='x (mm)',ylabel='y (mm)',zlabel='z (mm)',title='Graphe spatial du fantome (16 regions)'); fig.savefig(out/'graphe_spatial.png',dpi=160); plt.close(fig)
    x,a,y=map(np.asarray,(feats,graphs,targets)); order=np.random.default_rng(42).permutation(n); tr,va,te=order[:42],order[42:51],order[51:]
    models={}; pred=np.broadcast_to(np.median(y[tr],axis=0),(len(te),2))
    models['Mediane']={'mae_mm3':np.abs(pred-y[te]).mean(0).round(3).tolist()}
    for name,edges in [('GNN_spatial',True),('Sans_aretes',False)]:
        pred,state,best,hist=fit(x,a,y,tr,va,te,with_edges=edges)
        torch.save(state,out/f'{name}_SYNTHETIQUE.pt')
        models[name]={'mae_mm3':np.abs(pred-y[te]).mean(0).round(3).tolist(),'meilleure_epoque':best}
    result={'mode':'SYNTHETIQUE_UNIQUEMENT','fantomes':n,'split':{'train':len(tr),'validation':len(va),'test':len(te)},'translation_exacte':sum(e==0 for e in errors),'dice_support_avant_moyen':round(float(np.mean(dices,axis=0)[0]),4),'dice_support_apres_moyen':round(float(np.mean(dices,axis=0)[1]),4),'models':models,'note':'Test technique de volumes et graphe; aucune validation ADNI, aucun score clinique.'}
    (out/'rapport_prototype.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    # Demonstration offline, pas d'identifiants ni d'images ADNI.
    rows=''.join(f'<tr><td>{k}</td><td>{v["mae_mm3"][0]:.3f}</td><td>{v["mae_mm3"][1]:.3f}</td></tr>' for k,v in models.items())
    (out/'DEMO_AXE2.html').write_text(f'''<!doctype html><html lang="fr"><meta charset="utf-8"><title>Prototype 3D - Axe 2</title><style>body{{font:16px system-ui;background:#f1f5f5;color:#173943;max-width:1000px;margin:32px auto;padding:0 22px}}header,section{{background:white;padding:24px;margin:15px 0;border-radius:12px}}header{{background:#153e4c;color:white}}img{{max-width:100%}}td,th{{text-align:left;border-bottom:1px solid #ccc;padding:10px}}table{{border-collapse:collapse;width:100%}}</style><header><h1>Axe 2 — Prototype spatial 3D</h1><p>FANTOMES SYNTHETIQUES • aucune IRM ADNI • aucune performance clinique</p></header><section><h2>Contrôle technique</h2><p>60 fantômes, 42 entraînement / 9 validation / 9 test. Translation retrouvée exactement : {result['translation_exacte']}/60. Dice du support : {result['dice_support_avant_moyen']} → {result['dice_support_apres_moyen']}.</p><img src="fantome_recalage.png"><p>Masques générés, non segmentés par un algorithme clinique. La translation connue teste uniquement la mécanique du recalage.</p></section><section><h2>Graphe de proximité spatiale</h2><img src="graphe_spatial.png"><p>16 régions géométriques ; les deux cibles hippocampiques factices ne sont pas des nœuds.</p></section><section><h2>Apprentissage sur simulations uniquement</h2><table><tr><th>Modèle</th><th>MAE gauche (mm³)</th><th>MAE droite (mm³)</th></tr>{rows}</table><p>Les scores simulés ne peuvent pas être comparés à ceux de l'axe 1. Les poids ne doivent pas être utilisés sur des patients.</p></section><section><h2>Étapes à venir</h2><p>Réception des images ADNI, conversion et contrôle qualité, segmentation validée, adaptation des caractéristiques aux grilles physiques, puis nouvel entraînement et évaluation par participant.</p></section></html>''',encoding='utf-8')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,default=ROOT/'results/axe2_prototype'); args=p.parse_args(); print(json.dumps(run(args.out),ensure_ascii=False,indent=2))
