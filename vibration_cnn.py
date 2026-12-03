import sys
from pathlib import Path
from copy import deepcopy

# This laptop has CUDA PyTorch in the base Python and sklearn in the venv.
if sys.prefix != sys.base_prefix:
    sys.path.append(str(Path(sys.base_prefix) / 'Lib' / 'site-packages'))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import f1_score, confusion_matrix
from knocks import training_data
from improve import ROOT


def inputs(meta, features):
    x = torch.tensor(np.load(ROOT/'train_vibration.npy'), device='cuda', dtype=torch.float32)
    x -= x.mean(1, keepdim=True)
    x /= x.std(1, keepdim=True).clamp_min(1e-8)
    speed = torch.tensor(meta.rpm.to_numpy(), device='cuda')[:, None]/60
    # Eight centered rotations at 64 samples per turn, low-pass before resampling.
    bins = torch.arange(1025, device='cuda')
    low = torch.fft.irfft(torch.fft.rfft(x)*(bins < 30*speed))
    pos = 1024 + (torch.arange(512, device='cuda')-256)*32/speed
    assert pos.min() >= 0 and pos.max() < 2047
    idx = pos.long()
    aligned = torch.lerp(low.gather(1,idx), low.gather(1,idx+1), pos-idx)
    # Original vibration scale is retained in the tabular RMS feature.
    tab = torch.tensor(features,device='cuda',dtype=torch.float32)
    assert torch.isfinite(tab).all()
    return x[:,None], aligned[:,None], torch.asinh(tab)


def encoder():
    layers = []
    for a,b,k,stride in [(1,24,17,4),(24,48,9,4),(48,64,7,2)]:
        layers.extend([nn.Conv1d(a,b,k,stride,padding=k//2,bias=False),
                       nn.BatchNorm1d(b),nn.SiLU()])
    return nn.Sequential(*layers)


class Network(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.raw = encoder()
        self.turn = encoder()
        self.head = nn.Sequential(nn.BatchNorm1d(width+256),
            nn.Linear(width+256,192),nn.BatchNorm1d(192),nn.SiLU(),
            nn.Dropout(.25),nn.Linear(192,5))

    def forward(self,x,turn,tab):
        parts = [tab]
        for h in (self.raw(x),self.turn(turn)):
            parts.extend([h.mean(2),h.amax(2)])
        return self.head(torch.cat(parts,dim=1))


def run_fold(data, y, train, valid, fold):
    torch.manual_seed(71+fold)
    fit,stop = train_test_split(train,test_size=.10,stratify=y[train],random_state=71+fold)
    fit,stop,valid = [torch.as_tensor(i,device='cuda') for i in (fit,stop,valid)]
    target = torch.tensor(y,device='cuda',dtype=torch.long)
    x,turn,tab = data
    tab = ((tab-tab[fit].mean(0))/tab[fit].std(0).clamp_min(1e-6)).clamp(-6,6)
    model = Network(tab.shape[1]).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,30)

    shift = '--shift' in sys.argv

    def logits(i, offset=0):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return model(x[i].roll(offset,2),turn[i].roll(offset,2),tab[i]).float()

    @torch.no_grad()
    def predict(rows):
        model.eval()
        offsets = (0,37,83,139) if shift else (0,)
        return torch.cat([sum(logits(i,k) for k in offsets)/len(offsets)
                          for i in rows.split(256)])

    best = float('inf')
    for epoch in range(1,31):
        model.train()
        order = fit[torch.randperm(len(fit),device='cuda')]
        for i in order.split(256):
            opt.zero_grad(set_to_none=True)
            offset = torch.randint(512,()).item() if shift else 0
            loss = F.cross_entropy(logits(i,offset),target[i])
            loss.backward()
            opt.step()
        schedule.step()
        loss = F.cross_entropy(predict(stop),target[stop]).item()
        if not np.isfinite(loss):
            raise ValueError('Non-finite training loss')
        if loss < best:
            best,chosen,state = loss,epoch,deepcopy(model.state_dict())
        if epoch-chosen >= 7:
            break
    model.load_state_dict(state)
    print('Fold',fold,'selected epoch',chosen)
    return predict(valid).argmax(1).cpu().numpy()


def main():
    print(torch.cuda.get_device_name())
    meta,_,features = training_data()
    data = inputs(meta,features)
    labels,y = np.unique(meta.label,return_inverse=True)
    pred = np.empty_like(y)
    folds = StratifiedKFold(5,shuffle=True,random_state=71)
    for fold,(a,b) in enumerate(folds.split(features,y),1):
        pred[b] = run_fold(data,y,a,b,fold)
        print('F1',f1_score(y[b],pred[b],average='macro'),'accuracy',(pred[b]==y[b]).mean())
    print('Overall',f1_score(y,pred,average='macro'),(pred==y).mean())
    print(labels,confusion_matrix(y,pred))


if __name__ == '__main__':
    main()
