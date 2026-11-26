"""Exact benchmark trainer excerpt; no launcher, data discovery or import-time fit."""
import numpy as np

def trainer(adapter,method,learning_rate,loss_scale):
    lib=adapter['lib'];variables=adapter['variables']
    if adapter['backend']=='torch':
        optimizer=lib.optim.Adam(variables,lr=learning_rate)
        def step(arr,ix):
            x,y,m=[lib.from_numpy(arr[k][ix]) for k in ['x','y','mask']]
            optimizer.zero_grad();pred=adapter['forward'](x,True);error=pred-y
            point=.5*lib.sqrt(error*error+1e-6)/loss_scale[0]+.5*error*error/loss_scale[1]
            count=m.sum(1);valid=(count>0).float()
            loss=(((point*m).sum(1)/count.clamp(min=1))*valid).sum(1)/valid.sum(1).clamp(min=1)
            loss=loss.mean();assert lib.isfinite(loss)
            loss.backward();lib.nn.utils.clip_grad_norm_(variables,1.);optimizer.step()
            return float(loss.detach())
    else:
        optimizer=lib.keras.optimizers.Adam(learning_rate,global_clipnorm=1.)
        @lib.function(reduce_retracing=True)
        def tfstep(x,y,m,anchor,basis):
            with lib.GradientTape() as tape:
                pred=adapter['forward'](x,True)
                if method=='PSR':pred=lib.einsum('nck,nkh->nhc',pred,basis)+anchor[:,None,:]
                error=pred-y
                point=.5*lib.sqrt(error*error+1e-6)/loss_scale[0]+.5*error*error/loss_scale[1]
                count=lib.reduce_sum(m,1);valid=lib.cast(count>0,lib.float32)
                channel=lib.reduce_sum(point*m,1)/lib.maximum(count,1.)
                loss=lib.reduce_mean(lib.reduce_sum(channel*valid,1)/lib.maximum(lib.reduce_sum(valid,1),1.))
            gradients=tape.gradient(loss,variables)
            optimizer.apply_gradients([(g,v) for g,v in zip(gradients,variables) if g is not None])
            return loss
        def step(arr,ix):
            anchor=arr['anchor'][ix] if method=='PSR' else np.zeros((len(ix),1),np.float32)
            basis=arr['basis'][ix] if method=='PSR' else np.zeros((len(ix),8,1),np.float32)
            loss=float(tfstep(arr['x'][ix],arr['y'][ix],arr['mask'][ix],anchor,basis).numpy())
            assert np.isfinite(loss);return loss
    return step
