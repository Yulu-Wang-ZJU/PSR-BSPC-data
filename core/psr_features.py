"""MDFE and basis routines, extracted without historical data discovery."""
import numpy as np
PARAMS=dict(anchor=64,fractions=[.25,.35,.45,.50,.55])

def features(prefix,mask,total_length):
    """No target values or full-record container are accepted by this API."""
    assert prefix.shape==mask.shape and 50<=len(prefix)<total_length
    n,c=prefix.shape
    valid=mask[-PARAMS['anchor']:];tail=prefix[-PARAMS['anchor']:]
    anchor=np.where(valid,tail,0).sum(0)/np.maximum(valid.sum(0),1)
    visible=prefix[-50:]-anchor
    spectrum=np.fft.fft(visible,axis=0)
    multiplier=(1j*2*np.pi*np.fft.fftfreq(50))[:,None]
    extra=np.concatenate([(spectrum*multiplier**j).real for j in range(4)],axis=1)
    clock=np.arange(n-50,n,dtype=np.float32)
    x=np.column_stack([clock/max(total_length-1,1)*2-1,visible,np.sin(2*np.pi*clock/60),
        np.cos(2*np.pi*clock/60),extra,np.full(50,n/total_length),np.full(50,np.log(total_length)/7)])
    desc=[]
    for width in [16,32,64,128]:
        a=prefix[-width:];m=mask[-width:];count=np.maximum(m.sum(0),1)
        mean=np.where(m,a,0).sum(0)/count
        std=np.sqrt(np.where(m,(a-mean)**2,0).sum(0)/count)
        h=max(len(a)//2,1)
        first=np.where(m[:h],a[:h],0).sum(0)/np.maximum(m[:h].sum(0),1)
        last=np.where(m[-h:],a[-h:],0).sum(0)/np.maximum(m[-h:].sum(0),1)
        desc.extend([mean,last-first,std])
    description=np.r_[np.concatenate(desc),n/total_length,np.log(total_length)/7]
    assert x.shape==(50,5+5*c) and description.shape==(12*c+2,)
    return x.astype(np.float32),anchor.astype(np.float32),description.astype(np.float32)

def basis(h,centers=False):
    locations=(np.arange(8)+.5)/8 if centers else np.linspace(0,1,8)
    return np.stack([np.interp(np.linspace(0,1,h),locations,np.eye(8)[j]) for j in range(8)]).astype(np.float32)

def batch(records,mean,scale,training=False):
    entries=[]
    for r in records:
        total=len(r['values'])
        z=((np.where(r['mask'],r['values'],mean)-mean)/scale).astype(np.float32)
        cuts=sorted({max(50,int(total*q)) for q in PARAMS['fractions']}) if training else [r['cut']]
        for cut in cuts:
            assert cut<total
            x,anchor,description=features(z[:cut].copy(),r['mask'][:cut].copy(),total)
            y=z[cut:]-anchor;valid=r['mask'][cut:]
            knots=[];knots_valid=[]
            for ii in np.array_split(np.arange(len(y)),8):
                count=valid[ii].sum(0)
                knots.append(np.where(valid[ii],y[ii],0).sum(0)/np.maximum(count,1))
                knots_valid.append(count>0)
            entries.append(dict(x=x,anchor=anchor,description=description,y=y,valid=valid,
                knots=np.asarray(knots,np.float32),complete=np.asarray(knots_valid).all(),
                id=r['id'],group=r['group'],cut=cut,h=total-cut))
    maxh=max(e['h'] for e in entries);c=len(mean);count=len(entries)
    out={k:np.asarray([e[k] for e in entries]) for k in ['x','anchor','description','knots','complete','id','group','cut','h']}
    out['y']=np.zeros((count,maxh,c),np.float32);out['mask']=np.zeros((count,maxh,c),np.float32)
    out['basis']=np.zeros((count,8,maxh),np.float32);out['memory_basis']=np.zeros_like(out['basis'])
    for i,e in enumerate(entries):
        h=e['h'];out['y'][i,:h]=e['y'];out['mask'][i,:h]=e['valid']
        out['basis'][i,:,:h]=basis(h);out['memory_basis'][i,:,:h]=basis(h,True)
    return out
