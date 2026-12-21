from itertools import product
import numpy as np

def metrics(y,pred):
    cm=np.bincount(3*y+pred,minlength=9).reshape(3,3)
    f=2*cm.diagonal()/np.maximum(1,cm.sum(0)+cm.sum(1))
    return float((y==pred).mean()),float(f.mean()),float(f.min())

def select(y,p):
    pred=p.argmax(1)
    score=p.max(1)
    targets=np.arange(.45,.8001,.05)
    grid=np.round(np.arange(.30,1.0001,.05),2)
    cuts=[]
    for c in range(3):
        s=np.sort(score[pred==c])[::-1]
        if not len(s):
            raise ValueError('Validation predictions must cover all classes')
        cuts.append(s[np.maximum(1,np.rint(grid*len(s)).astype(int))-1])
    best={}
    for ix in product(range(len(grid)),repeat=3):
        t=np.array([cuts[c][i] for c,i in enumerate(ix)])
        k=score>=t[pred]
        cov=k.mean()
        for target in targets[abs(targets-cov)<=.02]:
            acc,f,low=metrics(y[k],pred[k])
            rank=((acc+f)/2,low,-abs(cov-target),-np.std(grid[list(ix)]))
            if target not in best or rank>best[target][0]:
                best[target]=(rank,(cov,acc,f),t)
    valid=[v for v in best.values() if v[1][1]>=.96 and v[1][2]>=.95]
    if not valid:
        raise ValueError('Validation quality floors not met; no policy exported')
    return max(valid,key=lambda v:v[1])[2]
