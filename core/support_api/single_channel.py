import numpy as np

def stats(h,bank,centroid=False):
 floor=max(float(np.sqrt(np.mean(bank**2))),1e-6);sd=bank.std(0);s=np.where(sd<=1e-6*floor,floor,sd)
 if centroid:m=bank.mean(0)
 else:
  d=np.mean(((bank-h)/s)**2,1);v=-d;w=np.exp(v-v.max());w/=w.sum();m=w@bank
 return (h-m)/s,s

def condition(hidden,indices,reference,centroid):
 u=[];s=[]
 for j in indices:
  bank=[k for k in reference if k!=j];assert bank
  a,b=stats(hidden[j].astype(float),hidden[bank].astype(float),centroid);u.append(a);s.append(b)
 return np.array(u,np.float32),np.array(s,np.float32)

def weights(mask):
 valid=mask.any(1);return mask/np.maximum(mask.sum(1),1)[:,None,:]/np.maximum(valid.sum(1),1)[:,None,None]/len(mask)

def np_tail(h,t):
 x=h[:,:,None];grid=t['grid'][None];B=((x>=grid[:,:,:-1])&(x<grid[:,:,1:])).astype(float)
 for k in range(1,int(t['order'])+1):
  B=(x-grid[:,:,:-(k+1)])/(grid[:,:,k:-1]-grid[:,:,:-(k+1)])*B[:,:,:-1]+(grid[:,:,k+1:]-x)/(grid[:,:,k+1:]-grid[:,:,1:-k])*B[:,:,1:]
 spline=np.einsum('nik,iko->nio',B,t['spline']);silu=h/(1+np.exp(-np.clip(h,-700,700)))
 kan=((spline+silu[:,:,None])*t['factor'][None]).sum(1)+t['bias']
 return (kan@t['kernel']+t['head_bias']).reshape(len(h),-1,8)

def metrics(p,y,m):
 e=np.asarray(p,float)-y;assert np.isfinite(e[m]).all()
 e=np.where(m,e,0);valid=m.any(1);n=np.maximum(m.sum(1),1)
 ch=np.stack([np.abs(e).sum(1)/n,(e*e).sum(1)/n],-1)
 return (ch*valid[:,:,None]).sum(1)/np.maximum(valid.sum(1),1)[:,None],ch

def scalar_metrics(p,y,m):
 import math
 values=[]
 for n in range(len(y)):
  channels=[]
  for c in range(y.shape[2]):
   errs=[float(p[n,k,c])-float(y[n,k,c]) for k in range(y.shape[1]) if m[n,k,c]]
   if errs:channels.append([math.fsum(abs(e) for e in errs)/len(errs),math.fsum(e*e for e in errs)/len(errs)])
  assert channels
  values.append([math.fsum(v[k] for v in channels)/len(channels) for k in range(2)])
 return np.array(values)

def predict_np(gb,z,h,s,basis,anchor,t,sc):
 ht=h.astype(float)+np.asarray(z).reshape(-1,1)*(gb[:64]*h+gb[64:]*s)
 return np.clip(np.einsum('nck,nkh->nhc',np_tail(ht,t),basis)+anchor[:,None],sc['lo'],sc['hi'])

def label(c,gb,h,s,basis,anchor,tail,sc,y,m,den):
 from scipy.optimize import minimize_scalar
 def ev(z):
  pp=predict_np(gb,[z],h,s,basis,anchor,tail,sc)[:,:,c:c+1];mt=metrics(pp,y,m)[0][0]
  return float(.5*np.sum(mt/den)),mt
 base,bm=ev(0);zs=[-1.,0.,1.];solvers=[]
 for bounds in [(-1.,0.),(0.,1.)]:
  res=minimize_scalar(lambda z:ev(z)[0],bounds=bounds,method='bounded',options={'xatol':1e-5,'maxiter':64});assert res.success
  zs.append(float(res.x));solvers.append(dict(bounds=bounds,z=float(res.x),nfev=int(res.nfev),success=bool(res.success)))
 table=[]
 for z in zs:
  ob,mt=ev(z);assert np.isfinite(ob);table.append(dict(z=z,objective=ob,metrics=mt,eligible=bool(np.all(mt<=bm+1e-8))))
 sel=choose(table)
 return dict(label=sel['z'],zero_objective=base,selected_objective=sel['objective'],table=table,solvers=solvers)

def choose(table):
 best=min(v['objective'] for v in table if v['eligible']);sel=min([v for v in table if v['eligible'] and v['objective']<=best+1e-8],key=lambda v:(abs(v['z']),v['z']))
 zero=next(v for v in table if v['z']==0)
 return zero if zero['objective']-sel['objective']<=1e-4 else sel
