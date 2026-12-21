"""Fit on private, pre-split data. Test inputs are never used here."""
import argparse
import copy
import random
from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize_scalar
import torch
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler
from paired import MeanMIL, normalize, raw, calibrate
from policy import select, metrics

def fit(x,y,v,z,c,seed,device,epochs=35):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    model=MeanMIL().to(device)
    ds=TensorDataset(torch.from_numpy(normalize(x,c)),torch.from_numpy(y))
    sampler=WeightedRandomSampler(torch.ones(len(ds)),len(ds),replacement=True,
                                   generator=torch.Generator().manual_seed(seed))
    batches=DataLoader(ds,batch_size=16,sampler=sampler)
    opt=torch.optim.AdamW(model.parameters(),lr=.0006,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    amp=device=='cuda'
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    prior=torch.tensor(c['prior_log'],device=device)
    best=-1
    for epoch in range(epochs):
        model.train()
        for a,b in batches:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device,enabled=amp):
                logp=(model(a.to(device))+prior).log_softmax(1)
                target=torch.nn.functional.one_hot(b.to(device),3)*.98+.02/3
                pt=(logp.exp()*target).sum(1)
                loss=(-(1-pt)**2*(logp*target).sum(1)).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(opt)
            scaler.update()
        sched.step()
        p=raw(model,v,c,device)
        score=metrics(z,p.argmax(1))[1]
        if score>best:
            best=score
            state=copy.deepcopy(model.state_dict())
            val=p
    t=minimize_scalar(lambda t:-np.log(calibrate(val,t)[np.arange(len(z)),z]).mean(),
                      bounds=(.2,5),method='bounded').x
    return {k:w.cpu().numpy() for k,w in state.items()},float(t),calibrate(val,t)

def config(x,y):
    return dict(mu_c=x.mean((0,1,3)).tolist(),sd_c=(x.std((0,1,3))+1e-8).tolist(),
                prior_log=np.log(np.bincount(y)/len(y)).astype('f').tolist(),temperatures={})

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('data')
    args.add_argument('output',type=Path)
    a=args.parse_args()
    with np.load(a.data,allow_pickle=False) as d:
        x,y,v,z=[d[k] for k in ('train_x','train_y','val_x','val_y')]
    for data,labels in ((x,y),(v,z)):
        if (data.shape!=(len(labels),2,3,6000) or data.dtype!=np.float32 or
            not np.isfinite(data).all() or labels.dtype!=np.int64 or
            labels.ndim!=1 or set(labels)!={0,1,2}):
            raise ValueError('Check shapes, types and label coverage')
    a.output.mkdir(exist_ok=False,parents=True)
    c=config(x,y)
    probs=[]
    for seed in (17,42,73):
        weights,t,p=fit(x,y,v,z,c,seed,'cuda' if torch.cuda.is_available() else 'cpu')
        np.savez(a.output/f'{seed}.npz',**weights)
        c['temperatures'][str(seed)]=t
        probs.append(p)
    c['thresholds']=select(z,np.mean(probs,0)).tolist()
    (a.output/'config.json').write_text(json.dumps(c,indent=2,allow_nan=False))
