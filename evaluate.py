"""Aggregate decisions without publishing event-level data."""
import numpy as np
from policy import metrics

def report(y,p,k):
    pred=p.argmax(1)
    acc,f,_=metrics(y[k],pred[k])
    return dict(n=int(k.sum()),errors=int((pred[k]!=y[k]).sum()),accuracy=acc,macro_f1=f)

def ranked(y,p,count=401):
    order=np.argsort(-p.max(1),kind='stable')
    k=np.zeros(len(y),bool)
    k[order[:count]]=True
    err=(p.argmax(1)!=y)[order]
    return dict(**report(y,p,k),aurc=float(np.mean(err.cumsum()/np.arange(1,len(y)+1)))),k

def primary(y,p,k):
    pred=p.argmax(1)
    routes=np.where(k,pred,3)
    table=np.bincount(4*y+routes,minlength=12).reshape(3,4)
    top,mask=ranked(y,p,int(k.sum()))
    def random_expected(c):
        return sum(float(k[c==i].sum()*(pred[c==i]!=y[c==i]).mean()) for i in np.unique(c))
    return dict(fixed=report(y,p,k),coverage=float(k.mean()),routing=table.tolist(),
                forced=report(y,p,np.ones(len(y),bool)),ranked=top,overlap=int((k&mask).sum()),
                expected_random_errors=dict(uniform=float(k.sum()*(pred!=y).mean()),
                    predicted=random_expected(pred),catalogue=random_expected(y)))

if __name__=='__main__':
    import sys,json
    from paired import predict
    x=np.load(sys.argv[1],allow_pickle=False)
    y=np.load(sys.argv[2],allow_pickle=False)
    if y.shape!=(len(x),) or not np.issubdtype(y.dtype,np.integer) or not np.isin(y,[0,1,2]).all():
        raise ValueError('Expected one integer class per event')
    print(json.dumps(primary(y,*predict(x)),indent=2))
