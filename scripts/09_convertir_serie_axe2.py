"""Adaptateur ADNI en attente d'essai réel. Refuse une série non identifiée."""
from pathlib import Path
import argparse,json,subprocess,tempfile,shutil
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(); p.add_argument('--image-id',type=int,required=True); p.add_argument('--dicom-dir',type=Path,required=True); p.add_argument('--dcm2niix',default='dcm2niix'); args=p.parse_args()
    try:
        import pydicom
        import nibabel as nib
        import numpy as np
    except ImportError as e: raise SystemExit('Installer requirements-axe2-images.txt avant cette etape') from e
    exe=shutil.which(args.dcm2niix)
    if not exe: raise SystemExit('dcm2niix introuvable : installer le programme ou fournir son chemin')
    index=pd.read_csv(ROOT/'data/processed/axe2/index_paires_axe2_prive.csv',dtype={'series_instance_uid_t0':str,'series_instance_uid_t1':str})
    uids=set()
    for t in ('t0','t1'):
        uids.update(index.loc[index[f'image_id_{t}']==args.image_id,f'series_instance_uid_{t}'].dropna())
    if len(uids)!=1: raise SystemExit('Image ID absent ou SeriesInstanceUID ambigu')
    expected=uids.pop(); found=[]; sop=set(); ignored=0
    if not args.dicom_dir.is_dir(): raise SystemExit('Dossier DICOM inexistant')
    for f in args.dicom_dir.rglob('*'):
        if not f.is_file(): continue
        try: ds=pydicom.dcmread(str(f),stop_before_pixels=True)
        except pydicom.errors.InvalidDicomError: ignored+=1; continue
        if str(getattr(ds,'Modality',''))!='MR' or str(getattr(ds,'SeriesInstanceUID',''))!=expected:
            raise SystemExit('Une autre serie ou modalite est presente : isoler les fichiers attendus')
        uid=str(getattr(ds,'SOPInstanceUID',''))
        if not uid or uid in sop: raise SystemExit('SOPInstanceUID manquant ou duplique')
        sop.add(uid); found.append(f)
    if not found: raise SystemExit('Aucun DICOM conforme. Verifier le format et les UID avec le manifest.')
    dest=ROOT/'data/processed/axe2/nifti'/f'I{args.image_id}'
    if dest.exists(): raise SystemExit('Sortie deja presente : aucune ecriture effectuee')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        tmp=Path(temp); source=tmp/'src'; output=tmp/'out'; source.mkdir(); output.mkdir()
        for j,f in enumerate(found): shutil.copy2(f,source/f'{j:06d}.dcm')
        subprocess.run([exe,'-b','y','-ba','y','-z','y','-f',f'I{args.image_id}','-o',str(output),str(source)],check=True)
        nifti=list(output.glob('*.nii.gz'))+list(output.glob('*.nii'))
        if len(nifti)!=1: raise SystemExit('Conversion ambigue : inspection manuelle requise')
        img=nib.load(str(nifti[0])); spacing=img.header.get_zooms()[:3]
        if len(img.shape)!=3 or any(s<=0 or not np.isfinite(s) for s in spacing) or not np.isfinite(img.affine).all() or not np.isfinite(img.get_fdata(dtype=np.float32)).all():
            raise SystemExit('NIfTI invalide ou non 3D')
        (output/'qc_technique.json').write_text(json.dumps({'image_id':args.image_id,'dicom_files':len(found),'ignored_non_dicom':ignored,'shape':img.shape,'spacing_mm':spacing,'status':'conversion_technique_seulement_QC_visuel_a_faire'},default=float,indent=2),encoding='utf-8')
        shutil.move(str(output),str(dest))
    print('Conversion technique terminee. Controle visuel, orientation et QC encore requis.')

if __name__=='__main__': main()
