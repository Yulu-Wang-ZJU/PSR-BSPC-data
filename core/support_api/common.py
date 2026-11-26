import numpy as np

import hashlib,math

from scipy.optimize import minimize

from .objective import evaluate

def metrics(pred,y,mask,scalar=False):
 if not scalar:
  e=np.where(mask,pred-y,0.);n=np.maximum(mask.sum(1),1);return np.stack((np.abs(e).sum(1)/n,(e*e).sum(1)/n),-1)
 out=np.zeros((len(pred),pred.shape[-1],2))
 for i in range(len(pred)):
  for c in range(pred.shape[-1]):
   e=[float(pred[i,t,c])-float(y[i,t,c]) for t in np.flatnonzero(mask[i,:,c])]
   if e:out[i,c]=[math.fsum(abs(a) for a in e)/len(e),math.fsum(a*a for a in e)/len(e)]
 return out

def record_metrics(cm,valid):return (cm*valid[:,:,None]).sum(1)/valid.sum(1)[:,None]

def score(cm,valid,den):return (.5*(cm/den).sum(-1)*valid).sum(1)/valid.sum(1)

def design(basis,r,w):return np.einsum('ta,ncb,ncl->ntclab',basis,r,w).reshape(len(r),len(basis),r.shape[1],-1)

def partition(b,lib,inner):
 groups=lib['groups'][b['T']].astype(str);order=sorted(set(groups),key=lambda s:hashlib.sha256(s.encode('utf-8')).hexdigest());held=set(order[inner::2]);q=np.flatnonzero(np.isin(groups,list(held)));s=np.flatnonzero(~np.isin(groups,list(held)));assert len(q) and len(s);assert set(groups[q]).isdisjoint(groups[s]);return s,q

def training(b,lib,basis,w,actx,inner):
 s,q=partition(b,lib,inner);acm=metrics(actx['hla'][actx['A']],actx['truth_A'],actx['mask_A']);arm=record_metrics(acm,actx['mask_A'].any(1));baseline=metrics(np.clip(b['raw'][s],b['lo'],b['hi']),b['y'][s],b['mask'][s]);srm=record_metrics(baseline,b['mask'][s].any(1));reference=np.concatenate((arm,srm));den=np.maximum(reference.mean(0),1e-12);threshold=float(np.median((reference/den).mean(1)));good=(srm/den).mean(1)<=threshold
 z={k:b[k] for k in ('lo','hi','den')};z.update(raw=b['raw'][s],y=b['y'][s],mask=b['mask'][s],baseline_metrics=baseline,good=good,design=design(basis,lib['relation'][b['T'][s]],w[s]),regularizer_denominator=4*len(lib['A']))
 return z,s,q,den,threshold

def project(v0,J,upper):
 norms=np.linalg.norm(J,axis=1);use=norms>1e-14;assert np.all(upper[~use]>=0)
 if not use.any():return v0.copy(),{'success':True,'nit':0}
 j=J[use]/norms[use,None];u=upper[use]/norms[use]
 if np.all(j@v0<=u):return v0.copy(),{'success':True,'nit':0}
 r=minimize(lambda v:.5*np.sum((v-v0)**2),np.zeros_like(v0),jac=lambda v:v-v0,method='SLSQP',constraints=[{'type':'ineq','fun':lambda v:u-j@v,'jac':lambda v:-j}],options={'maxiter':200,'ftol':1e-12})
 info={'success':bool(r.success),'nit':int(r.nit),'message':str(r.message)};return (r.x if r.success else np.zeros_like(v0)),info
