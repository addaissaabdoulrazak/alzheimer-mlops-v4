"""Fantomes geometriques simulés. Aucun pixel ADNI ni anatomie valide."""
import numpy as np
from .volumes import apply_shift

SHAPE=(40,40,40)
SPACING=(1.,1.,1.)
GRID=np.indices(SHAPE,dtype=np.float32)
CENTERS=[(x,y,z) for y in (12,20,28,34) for z in (12,26) for x in (12,27)]
# Les deux hippocampes factices sont a l'ecart des autres regions.
HIP_CENTERS=[(12,20,19),(27,20,19)]


def sphere(center,r):
    return sum(((GRID[i]-center[i])/r)**2 for i in range(3))<=1


def generate(seed):
    rng=np.random.default_rng(seed)
    severity=rng.uniform(.02,.27); base=rng.uniform(2.25,3.15,18)
    base[-2:]=rng.uniform(3.05,3.4,2)
    centers=CENTERS+HIP_CENTERS
    # Signal artificiel partagé, sans signification médicale.
    change=np.clip(severity+rng.normal(0,.035,18),0,.4)
    image=[]; labels=[]
    head=sum(((GRID[i]-19.5)/[17,18,17][i])**2 for i in range(3))<=1
    for t in (0,1):
        lab=np.zeros(SHAPE,np.int16)
        img=np.where(head,80+2*rng.normal(size=SHAPE),0).astype(np.float32)
        for i,c in enumerate(centers):
            radius=base[i]*(1-t*change[i]); mask=sphere(c,radius)&(lab==0)
            lab[mask]=i+1; img[mask]=110+3*(i%5)+rng.normal(0,1,mask.sum())
        # masque support exact distinct des labels; englobe toutes les spheres.
        support=head|(lab>0); img=np.where(support,np.maximum(img,1),0).astype(np.float32)
        image.append(img); labels.append(lab)
    # Décalage simulé des acquisitions, entier, faible et sans clipping des ROI.
    shift=rng.integers(-1,2,3)
    return image[0],labels[0],apply_shift(image[1],shift),apply_shift(labels[1],shift),shift
