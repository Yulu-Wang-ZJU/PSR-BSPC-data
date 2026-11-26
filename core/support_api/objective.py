import numpy as np

def evaluate(theta, data):
    """Training-only data supplied explicitly; returns F, dF, g<=0, dg, row IDs.

    F is original A-normalized data objective + .001 mean(theta^2).
    Constraints use original fixed good-T membership, per valid channel/metric.
    The old averaged good-harm penalty is removed, not assigned a larger weight.
    """
    X=data['design']; mask=data['mask']; y=data['y']; den=data['den']
    raw=data['raw']+np.einsum('ntcp,p->ntc',X,theta)
    pred=np.clip(raw,data['lo'],data['hi'])
    e=np.where(mask,pred-y,0.); count=np.maximum(mask.sum(1),1)
    valid=mask.any(1); channels=valid.sum(1)
    if np.any(channels==0):raise ValueError('empty training record')
    metric=np.stack((np.abs(e).sum(1)/count,(e*e).sum(1)/count),-1)
    inside=(raw>data['lo'])&(raw<data['hi'])
    gx=X*inside[:,:,:,None]*mask[:,:,:,None]
    dmae=np.einsum('ntc,ntcp->ncp',np.sign(e),gx)/count[:,:,None]
    dmse=2*np.einsum('ntc,ntcp->ncp',e,gx)/count[:,:,None]
    metric_grad=np.stack((dmae,dmse),2)
    loss=float(np.mean((.5*(metric/den).sum(-1)*valid).sum(1)/channels)+.001*np.sum(theta*theta)/data.get('regularizer_denominator',len(theta)))
    grad=np.mean((.5*(metric_grad/den[None,:,:,None]).sum(2)*valid[:,:,None]).sum(1)/channels[:,None],0)+.002*theta/data.get('regularizer_denominator',len(theta))
    entries=np.argwhere(data['good'][:,None]&valid)
    constraints=[]; jac=[]; identities=[]
    for i,c in entries:
        for k in range(2):
            constraints.append((metric[i,c,k]-data['baseline_metrics'][i,c,k]*1.005-1e-8)/den[c,k])
            jac.append(metric_grad[i,c,k]/den[c,k]);identities.append((int(i),int(c),k))
    g=np.asarray(constraints);J=np.asarray(jac).reshape(-1,len(theta))
    if not all(np.isfinite(z).all() for z in (theta,metric,grad,g,J)) or not np.isfinite(loss):raise ValueError('nonfinite')
    return {'loss':loss,'gradient':grad,'constraints':g,'jacobian':J,'constraint_ids':identities,'metrics':metric,'feasible':bool(np.all(g<=0))}
