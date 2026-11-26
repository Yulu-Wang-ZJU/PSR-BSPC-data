"""PSR-P prefix-only routines; function bodies retained from the benchmark."""
import numpy as np
from . import psr_features as shared
PARAMS=dict(adaptation_fit_fraction=.8,adaptation_steps=5,adaptation_lr=1e-3,gradient_clip=1.)

def batch(records,mean,scale,training=False):
    a=shared.batch(records,mean,scale,training)
    state=a['description'][:,:-2]
    a['x']=np.concatenate([a['x'],np.broadcast_to(state[:,None,:],(len(state),50,state.shape[-1]))],axis=-1).astype(np.float32)
    assert a['x'].shape[-1]==5+17*len(mean)
    return a

def neural(forward,arrays,lo,hi,tf):
    knots=np.concatenate([forward(tf.convert_to_tensor(arrays['x'][i:i+128]),False).numpy()
                          for i in range(0,len(arrays['x']),128)])
    residual=np.einsum('nck,nkh->nhc',knots,arrays['basis'])
    return np.clip(arrays['anchor'][:,None,:]+residual,lo[None,None,:],hi[None,None,:])

def point_loss(error,mask,loss_scale,tf):
    point=.5*tf.sqrt(error*error+1e-6)/loss_scale[0]+.5*error*error/loss_scale[1]
    count=tf.reduce_sum(mask,1);available=tf.cast(count>0,tf.float32)
    channel=tf.reduce_sum(point*mask,1)/tf.maximum(count,1.)
    return tf.reduce_mean(tf.reduce_sum(channel*available,1)/tf.maximum(tf.reduce_sum(available,1),1.))

def prefix_arrays(prefix,mask,total,sc):
    visible=((np.where(mask,prefix,sc['mean'])-sc['mean'])/sc['scale']).astype(np.float32)
    x,anchor,description=shared.features(visible,mask,total)
    state=description[:-2]
    x=np.concatenate([x,np.broadcast_to(state,(50,len(state)))],axis=-1).astype(np.float32)
    return dict(x=((x-sc['feature_mean'])/sc['feature_scale'])[None],anchor=anchor[None],
                basis=shared.basis(total-len(prefix))[None])

def adapt_predict(prefix,mask,total,sc,tf,head,forward,encode):
    """Only observed values accepted. Per-record updates are restored in finally."""
    assert prefix.shape==mask.shape and 50<=len(prefix)<total
    initial=[w.copy() for w in head.get_weights()]
    final_inputs=prefix_arrays(prefix,mask,total,sc)
    frozen=neural(forward,final_inputs,sc['lo'],sc['hi'],tf)[0]
    n=len(prefix);boundary=int(n*PARAMS['adaptation_fit_fraction'])
    info=dict(visible_points=n,fit_end=boundary,guard_end=n,steps_attempted=0,selected_step=0,
              uses_unobserved_targets=False,updates='KAN_output_head_only')
    if boundary<=50 or not mask[boundary:].any():return frozen,frozen,info
    cuts=sorted({50,max(50,int(boundary*.65)),max(50,int(boundary*.8))})
    windows=[]
    for cut in cuts:
        if cut>=boundary or not mask[cut:boundary].any():continue
        a=prefix_arrays(prefix[:cut],mask[:cut],boundary,sc)
        target=((np.where(mask[cut:boundary],prefix[cut:boundary],sc['mean'])-sc['mean'])/sc['scale']).astype(np.float32)
        windows.append((a,target,mask[cut:boundary].astype(np.float32)))
    if not windows:return frozen,frozen,info
    guard=prefix_arrays(prefix[:boundary],mask[:boundary],n,sc)
    gy=((np.where(mask[boundary:],prefix[boundary:],sc['mean'])-sc['mean'])/sc['scale']).astype(np.float32)
    gm=mask[boundary:].astype(np.float32)
    c=len(sc['mean'])
    fit=[]
    for a,y,m in windows:
        fit.append((tf.stop_gradient(encode(tf.convert_to_tensor(a['x']))),a,y,m))
    latent_guard=tf.stop_gradient(encode(tf.convert_to_tensor(guard['x'])))
    def head_prediction(latent,a):
        knots=tf.reshape(head(latent),[-1,c,8])
        return tf.einsum('nck,nkh->nhc',knots,a['basis'])+a['anchor'][:,None,:]
    def guard_loss():
        p=tf.clip_by_value(head_prediction(latent_guard,guard),sc['lo'],sc['hi'])
        return float(point_loss(p-gy[None],gm[None],sc['loss_scale'],tf).numpy())
    best=guard_loss();info['guard_loss_before']=best;chosen=initial
    try:
        for step in range(1,PARAMS['adaptation_steps']+1):
            with tf.GradientTape() as tape:
                loss=tf.add_n([point_loss(head_prediction(latent,a)-y[None],m[None],sc['loss_scale'],tf)
                               for latent,a,y,m in fit])/len(fit)
            grads=tape.gradient(loss,head.trainable_variables)
            pairs=[(g,v) for g,v in zip(grads,head.trainable_variables) if g is not None]
            clipped,_=tf.clip_by_global_norm([g for g,v in pairs],PARAMS['gradient_clip'])
            for g,(_,v) in zip(clipped,pairs):v.assign_sub(PARAMS['adaptation_lr']*g)
            score=guard_loss();info['steps_attempted']=step
            if np.isfinite(score) and score<best:
                best=score;chosen=[w.copy() for w in head.get_weights()];info['selected_step']=step
        head.set_weights(chosen)
        pred=neural(forward,final_inputs,sc['lo'],sc['hi'],tf)[0]
        info['guard_loss_after']=best
        info['head_change_l2']=float(np.sqrt(sum(np.sum((a-b)**2) for a,b in zip(chosen,initial))))
    finally:head.set_weights(initial)
    for a,b in zip(head.get_weights(),initial):np.testing.assert_array_equal(a,b)
    return pred,frozen,info
