import numpy as np

import hashlib

from .common import training,design

def geometry(lib):
    # Geometry uses only A visible keys. No whitening or outcome selection.
    a=lib['keys'][lib['A']].reshape(-1,76)
    center=a.mean(0); _,sv,vt=np.linalg.svd(a-center,full_matrices=False)
    k=len(lib['A'])-1; axes=vt[:k].T.copy()
    for j in range(k):
        pivot=np.argmax(np.abs(axes[:,j]))
        if axes[pivot,j]<0:axes[:,j]*=-1
    return {'center':center,'axes':axes,'singular_values':sv,'feature_count':k+1}

def features(keys,g):
    return np.concatenate((np.ones(keys.shape[:-1]+(1,)),(keys-g['center'])@g['axes']),axis=-1)

def infer(theta,raw,relation,basis,f,lo,hi):
    ops=theta.reshape(f.shape[-1],8,2)
    return np.clip(raw+np.einsum('ta,nck,kab,ncb->ntc',basis,f,ops,relation),lo,hi)
