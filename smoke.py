import numpy as np
import torch
from train import fit,config
from paired import predict
from policy import select

torch.set_num_threads(4)
x=np.random.default_rng(42).normal(0,850,(6,2,3,6000)).astype('f')
y=np.arange(6,dtype=np.int64)%3
p,k=predict(x)
q,h=predict(x[:,::-1].copy())
np.testing.assert_allclose(p,q,atol=1e-6)
np.testing.assert_array_equal(k,h)
np.testing.assert_allclose(p.sum(1),1)
state,t,v=fit(x[:3],y[:3],x[3:],y[3:],config(x[:3],y[:3]),17,'cpu',1)
assert np.isfinite(v).all() and .2<=t<=5
labels=np.arange(300)%3
test=np.eye(3)[labels]*np.linspace(.4,.9,300)[:,None]
test+=(1-test.sum(1,keepdims=True))/3
assert select(labels,test).shape==(3,)
print('PASS: three checkpoints, record permutation, training, calibration and selection')
