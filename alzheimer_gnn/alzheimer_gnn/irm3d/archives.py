"""Inventaire sans extraction. La présence d'un dossier I... ne valide pas un DICOM."""
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, BadZipFile
from collections import defaultdict
import re


def inventory(folder):
    report=[]; seen=defaultdict(int)
    for p in sorted(Path(folder).glob('*.zip')):
        counts=defaultdict(int); unidentified=0
        try:
            with ZipFile(p) as z:
                for entry in z.infolist():
                    if entry.is_dir(): continue
                    parts=PurePosixPath(entry.filename.replace('\\','/')).parts
                    ids={int(q[1:]) for q in parts[:-1] if re.fullmatch(r'I[0-9]+',q,re.I)}
                    if len(ids)==1: counts[ids.pop()]+=1
                    else: unidentified+=1
            for i,n in counts.items(): seen[i]+=n
            report.append({'archive':p.name,'statut':'central_directory_readable','ids_candidates':len(counts),'fichiers_non_attribues':unidentified})
        except (BadZipFile,OSError) as e:
            report.append({'archive':p.name,'statut':'illisible','erreur':type(e).__name__})
    return report,dict(seen)
