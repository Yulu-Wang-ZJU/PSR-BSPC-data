import numpy as np
import hashlib
from .objective import evaluate
from . import conditioning as ref

def subset(z,idx):
    return {k:(v[idx] if k in ('raw','y','mask','baseline_metrics','good','design') else v) for k,v in z.items()}

def folds(groups):
    unique=sorted(set(groups.astype(str)),key=lambda a:hashlib.sha256(a.encode()).hexdigest())
    assert len(unique)>=3
    return [np.flatnonzero(np.isin(groups,unique[j::3])) for j in range(3)]

def support_direction(z):
    gradient=evaluate(np.zeros(z['design'].shape[-1]),z)['gradient']
    # Same norm-1 gradient clipping as RS029; fixed zero initialization, no Hessian omitted.
    return -gradient/max(1.,float(np.linalg.norm(gradient)))

def build_episode(z,groups):
    queries=folds(groups); n=len(groups); directions=[]; members=[]
    xe=np.zeros_like(z['design'])
    for query in queries:
        support=np.setdiff1d(np.arange(n),query)
        assert set(groups[support]).isdisjoint(groups[query])
        v=support_direction(subset(z,support));directions.append(v)
        xe[query]=z['design'][query]*v
        members.append({'support':support,'query':query})
    full=support_direction(z)
    return {'base':z,'episode':dict(z,design=xe),'deploy':dict(z,design=z['design']*full),
            'directions':np.stack(directions),'full_direction':full,'members':members}

def objective(a,pack,pooled=False):
    ep=evaluate(a,pack['episode']);dep=evaluate(a,pack['deploy'])
    chosen=dep if pooled else ep
    # Both matched methods have exactly the same constraints, including full-S deployment.
    constraints=np.concatenate((ep['constraints'],dep['constraints']))
    jac=np.concatenate((ep['jacobian'],dep['jacobian']))
    return dict(loss=chosen['loss'],gradient=chosen['gradient'],constraints=constraints,jacobian=jac,
                feasible=bool(np.all(constraints<=0)),episode_loss=ep['loss'],deploy_loss=dep['loss'])

def predict(a,direction,raw,relation,basis,f,lo,hi):
    return ref.infer(a*direction,raw,relation,basis,f,lo,hi)
