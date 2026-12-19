"""Operations sur volumes 3D; les masques doivent etre fournis, jamais inventes."""
import numpy as np
from scipy import ndimage

# 16 labels de prototype (ne sont PAS les codes FreeSurfer).
NODES = tuple(range(1,17))
HIP = (17,18)


def validate(image, labels, spacing):
    image, labels = np.asarray(image), np.asarray(labels)
    spacing = np.asarray(spacing,float)
    if image.ndim!=3 or image.shape!=labels.shape or not np.isfinite(image).all():
        raise ValueError('Volumes 3D finis et masques de meme grille requis')
    if spacing.shape!=(3,) or not np.isfinite(spacing).all() or (spacing<=0).any():
        raise ValueError('Espacement voxel invalide')
    if not np.isfinite(labels).all() or not np.equal(labels,np.floor(labels)).all():
        raise ValueError('Labels entiers requis')
    if any(not np.any(labels==k) for k in NODES+HIP):
        raise ValueError('Region absente : paire non exploitable sans QC')


def normalize(image, foreground):
    a=np.asarray(image,np.float32); fg=np.asarray(foreground,bool)
    if a.shape!=fg.shape or not np.any(fg) or not np.isfinite(a).all():
        raise ValueError('Foreground invalide')
    s=float(a[fg].std())
    if s<1e-6: raise ValueError('Contraste nul')
    return np.where(fg,(a-float(a[fg].mean()))/s,0).astype(np.float32)


def volume(labels,k,spacing):
    return float(np.count_nonzero(labels==k)*np.prod(spacing))


def shift_phantom(fixed,moving):
    """Translation entiere sur fantome : pas un recalage clinique."""
    a,b=np.asarray(fixed,bool),np.asarray(moving,bool)
    if a.shape!=b.shape or not a.any() or not b.any(): raise ValueError('Masques de support invalides')
    return np.rint(np.asarray(ndimage.center_of_mass(a))-np.asarray(ndimage.center_of_mass(b))).astype(int)


def apply_shift(a,shift,order=0):
    return ndimage.shift(a,shift,order=order,mode='constant',cval=0,prefilter=False)


def dice(a,b):
    a,b=np.asarray(a,bool),np.asarray(b,bool)
    denom=a.sum()+b.sum()
    if not denom: raise ValueError('Deux masques vides')
    return float(2*np.count_nonzero(a&b)/denom)


def graph_features(i0,m0,i1,m1,spacing,k_neighbors=3):
    """Caracteristiques natives + arêtes de proximité des centres T0.
    Les hippocampes servent uniquement à la cible, pas aux nœuds.
    Les intensités sont normalisées sur les 16 régions explicatives uniquement.
    Pour les images réelles, une segmentation contrôlée et une grille physique seront requises.
    """
    validate(i0,m0,spacing); validate(i1,m1,spacing)
    a0=normalize(i0,np.isin(m0,NODES)); a1=normalize(i1,np.isin(m1,NODES))
    coords=[]; features=[]
    for n in NODES:
        q0=m0==n; q1=m1==n
        v0,v1=volume(m0,n,spacing),volume(m1,n,spacing)
        u0,u1=float(a0[q0].mean()),float(a1[q1].mean())
        c=np.asarray(ndimage.center_of_mass(q0))*np.asarray(spacing)
        coords.append(c); features.append([v0,v1,v1-v0,u0,u1,u1-u0])
    coords=np.array(coords); dist=np.linalg.norm(coords[:,None,:]-coords[None,:,:],axis=-1)
    np.fill_diagonal(dist,np.inf)
    if not 1<=k_neighbors<len(NODES): raise ValueError('Nombre de voisins invalide')
    a=np.eye(len(NODES),dtype=np.float32)
    for i in range(len(NODES)):
        a[i,np.argsort(dist[i],kind='stable')[:k_neighbors]]=1
    a=np.maximum(a,a.T); d=a.sum(1)**-.5; a=d[:,None]*a*d[None,:]
    y=np.array([volume(m1,k,spacing)-volume(m0,k,spacing) for k in HIP],np.float32)
    return np.asarray(features,np.float32),a.astype(np.float32),y,coords
