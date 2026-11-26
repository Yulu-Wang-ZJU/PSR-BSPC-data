"""Main PSR assembly; retained adapter functions with a package-local definition loader."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
c = SimpleNamespace(V4=Path(__file__).resolve().parent)

def tf_runtime(seed):
    import tensorflow as tf
    from . import psr_core
    from .hla import KANCNNContinuousPrediction
    from .tfkan.layers import DenseKAN
    tf.keras.utils.set_random_seed(seed)
    return psr_core, tf, dict(KANCNNContinuousPrediction=KANCNNContinuousPrediction, DenseKAN=DenseKAN)

class Bundle:
    def __init__(self,layers):self.layers=layers
    def arrays(self):return [w for layer in self.layers for w in layer.get_weights()]
    def save(self,path):np.savez_compressed(path,**{f'w{i}':a for i,a in enumerate(self.arrays())})
    def load(self,path):
        with np.load(path) as f:weights=[f[f'w{i}'].copy() for i in range(len(f.files))]
        offset=0
        for layer in self.layers:
            n=len(layer.get_weights());layer.set_weights(weights[offset:offset+n]);offset+=n
        assert offset==len(weights)

def psr_model(channels,seed,variant='full'):
    p,tf,ns=tf_runtime(seed)
    predictor=ns['KANCNNContinuousPrediction']('unused',time_steps=50)
    predictor.build_kan_cnn_model(input_dim=5+17*channels)
    base=predictor.model;base(np.zeros((1,50,5+17*channels),np.float32))
    hla=tf.keras.layers.Dense(64,activation='swish') if variant=='mlp_hla' else base.dense_kan1
    hla(tf.zeros((1,64)))
    if variant=='mlp_head':
        head=tf.keras.layers.Dense(8*channels,kernel_initializer='zeros',bias_initializer='zeros');head(tf.zeros((1,64)))
    else:
        head=ns['DenseKAN'](8*channels);head(tf.zeros((1,64)))
        head.scale_factor.assign(tf.zeros_like(head.scale_factor));head.bias.assign(tf.zeros_like(head.bias))
    use_lstm=variant not in ['cnn_only','cnn_attention'];use_attention=variant not in ['cnn_only','cnn_lstm']
    layers=[base.conv1,base.conv2,base.residual_conv]
    if use_lstm:layers.append(base.lstm)
    if use_attention:layers.append(base.attention)
    layers += [hla,head]
    def encode(x,training=False):
        a=base.conv2(base.conv1(x))+base.residual_conv(x)
        if use_lstm:a=base.lstm(a,training=training)
        if use_attention:a=base.attention(query=a,key=a,value=a,training=training)
        return hla(base.global_pool(a))
    def knots(x,training=False):return tf.reshape(head(encode(x,training)),[-1,channels,8])
    return dict(backend='tf',lib=tf,model=Bundle(layers),forward=knots,encode=lambda x:encode(x,False),head=head,
        variables=[v for layer in layers for v in layer.trainable_variables],psr=p,
        metadata=dict(source='core/architecture.py',variant=variant,input_dim=5+17*channels,output_knots=8*channels,
            same_hidden_layers_as_v4=variant not in ['mlp_hla','mlp_head','cnn_only','cnn_attention','cnn_lstm']))
