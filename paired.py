import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class InceptionBlock1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.b1 = nn.Conv1d(in_channels, out_channels, 1)
        self.b3 = nn.Conv1d(in_channels, out_channels, 3, padding=1)
        self.b5 = nn.Conv1d(in_channels, out_channels, 5, padding=2)
        self.pool = nn.Sequential(
            nn.MaxPool1d(3, stride=1, padding=1),
            nn.Conv1d(in_channels, out_channels, 1),
        )
        self.bn = nn.BatchNorm1d(out_channels * 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = torch.cat(
            [self.b1(x), self.b3(x), self.b5(x), self.pool(x)], dim=1
        )
        return F.relu(self.bn(output), inplace=True)


class InceptionEncoder1D(nn.Module):
    def __init__(self, in_channels: int = 3, embedding_dim: int = 256) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 64, 9, stride=2, padding=4),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )
        self.inc1 = InceptionBlock1D(64, 64)
        self.down1 = nn.MaxPool1d(2)
        self.inc2 = InceptionBlock1D(256, 64)
        self.down2 = nn.MaxPool1d(2)
        self.inc3 = InceptionBlock1D(256, 64)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(256, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.down1(self.inc1(x))
        x = self.down2(self.inc2(x))
        x = self.inc3(x)
        return self.proj(self.gap(x).squeeze(-1))


class MeanMIL(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = InceptionEncoder1D()
        self.fuse = nn.Sequential(nn.Linear(258,512), nn.ReLU(), nn.Dropout(.25),
                                  nn.Linear(512,256), nn.ReLU(), nn.Dropout(.25))
        self.cls_head = nn.Linear(256,3)

    def forward(self,x):
        z = self.encoder(x.flatten(0,1)).reshape(len(x),2,256).mean(1)
        # Preserve the original checkpoint layout: two constant zeros, no features.
        return self.cls_head(self.fuse(F.pad(z,(0,2))))

def calibrate(p,t):
    a = np.log(np.clip(p,1e-12,1.))/t
    a = np.exp(a-a.max(1,keepdims=True))
    return a/a.sum(1,keepdims=True)

def normalize(x,c):
    return (x-np.float32(c['mu_c'])[:,None])/np.float32(c['sd_c'])[:,None]

@torch.no_grad()
def raw(model,x,c,device):
    model.eval()
    prior = torch.tensor(c['prior_log'],device=device)
    chunks = []
    for i in range(0,len(x),16):
        b = torch.as_tensor(normalize(x[i:i+16],c),device=device)
        chunks.append((model(b)+prior).softmax(1).cpu().numpy())
    return np.concatenate(chunks).astype(float)

def predict(x,folder=Path(__file__).parent/'models',device='cpu'):
    if x.ndim!=4 or x.shape[1:]!=(2,3,6000) or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected finite [N,2,3,6000] preprocessed waveforms')
    c=json.loads((folder/'config.json').read_text())
    model=MeanMIL().to(device)
    probs=[]
    for seed,t in c['temperatures'].items():
        with np.load(folder/f'{int(seed)}.npz',allow_pickle=False) as f:
            model.load_state_dict({k:torch.from_numpy(f[k]) for k in f},strict=True)
        probs.append(calibrate(raw(model,np.asarray(x,np.float32),c,device),t))
    p=np.mean(probs,0)
    return p,p.max(1)>=np.array(c['thresholds'])[p.argmax(1)]

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('input')
    parser.add_argument('--models',type=Path,default=Path(__file__).parent/'models')
    p,accept=predict(np.load(parser.parse_args().input,allow_pickle=False),parser.parse_args().models)
    print('p_A,p_B,p_T,decision')
    for row,ok in zip(p,accept):
        print(*row,'ABT'[row.argmax()] if ok else 'review',sep=',')
