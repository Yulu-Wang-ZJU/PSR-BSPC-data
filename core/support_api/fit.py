"""Explicit array-only fitting; never discovers records or runs at import time."""
import numpy as np
from .rule import objective
from .common import project

def fit_rule(pack,pooled=False,steps=100):
    a=np.zeros(pack['base']['design'].shape[-1]);m=a.copy();v=a.copy()
    current=objective(a,pack,pooled);states=[a.copy()];losses=[current['loss']];accepted=[]
    if not current['feasible']:raise ValueError('Initial state violates training constraints')
    for step in range(steps):
        g=current['gradient'];g=g/max(1.,float(np.linalg.norm(g)))
        m=.9*m+.1*g;v=.999*v+.001*g*g
        delta=-.01*(m/(1-.9**(step+1)))/(np.sqrt(v/(1-.999**(step+1)))+1e-8)
        delta,_=project(delta,current['jacobian'],-current['constraints'])
        proposal=a+delta;trial=objective(proposal,pack,pooled)
        ok=trial['feasible']and trial['loss']<current['loss']
        if ok:a=proposal;current=trial
        accepted.append(bool(ok));states.append(a.copy());losses.append(current['loss'])
    best=int(np.argmin(losses))
    return dict(weights=states[best],states=np.asarray(states),losses=np.asarray(losses),accepted=np.asarray(accepted),full_direction=pack['full_direction'])

def fit_single_readout(u,labels,penalty=.001):
    u=np.asarray(u,dtype=float);labels=np.asarray(labels,dtype=float)
    if u.ndim!=2 or u.shape[1]!=64 or labels.shape!=(len(u),)or not len(u):raise ValueError('Expected (N,64) conditions and (N,) support labels')
    if not(np.isfinite(u).all()and np.isfinite(labels).all()):raise ValueError('Nonfinite input')
    x=np.c_[u,np.ones(len(u))];rho=len(u)*penalty/65
    return x.T@np.linalg.solve(x@x.T+rho*np.eye(len(u)),labels)
