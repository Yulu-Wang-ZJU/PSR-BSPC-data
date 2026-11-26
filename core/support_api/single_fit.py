"""Single-channel affine template optimization (80 Adam steps)."""
import numpy as np

def fit(tf,objective,size):
 v=tf.Variable(np.zeros(size,np.float32));opt=tf.keras.optimizers.Adam(.001,beta_1=.9,beta_2=.999,epsilon=1e-7)
 states=[v.numpy().copy()];losses=[float(objective(v).numpy())]
 for step in range(80):
  with tf.GradientTape(watch_accessed_variables=False) as tape:tape.watch(v);loss=objective(v)
  grad=tape.gradient(loss,v);assert bool(tf.reduce_all(tf.math.is_finite(grad)))
  clipped,_=tf.clip_by_global_norm([grad],1.);opt.apply_gradients([(clipped[0],v)])
  states.append(v.numpy().copy());losses.append(float(objective(v).numpy()))
 assert np.isfinite(losses).all();best=int(np.argmin(losses))
 return dict(weights=states[best],states=np.array(states),losses=np.array(losses),best=np.array(best))
