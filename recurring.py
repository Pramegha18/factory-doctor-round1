import numpy as np
import pandas as pd
from calibrated import ROOT, data
from threadpoolctl import threadpool_limits


def audit(meta,X):
    predictions, confidence = [], []
    for name in ('base','bands','cat'):
        for seed in (71,117):
            with np.load(ROOT/f'heldout_{name}_{seed}.npz') as d:
                assert np.array_equal(d['id'],meta.id)
                labels,y,p = d['classes'],d['truth'],d['prediction']
                assert np.array_equal(labels[y],meta.label)
                predictions.append(p)
                q = d['main_probabilities']
                binary = d['imbalance_probability']
                score = np.where(labels[p]=='imbalance',binary,1-binary)
                confidence.append(np.where(d['specialist_used'],score,q.max(1)))
    agreed = np.all(np.array(predictions)==p,axis=0)
    wrong = agreed & (y!=p)
    correct = agreed & (y==p)
    assert wrong.sum()==520
    signals = dict(shaft=X[:,-17],second=X[:,-16],bearing=X[:,53],
                   harmonics=X[:,9:16].sum(1)/X[:,5])
    rows = []
    for j in np.flatnonzero(wrong):
        m = meta.iloc[j]
        result = dict(id=m.id,label=labels[y[j]],guess=labels[p[j]],
                      min_score=min(c[j] for c in confidence))
        similar = correct & (meta.machine_type==m.machine_type) & (meta.sensor_mount==m.sensor_mount)
        distance = ((meta.rpm-m.rpm)/200)**2+((meta.load_pct-m.load_pct)/10)**2
        for side,k in [('label',y[j]),('guess',p[j])]:
            peers = distance[similar & (y==k)].nsmallest(15).index
            for key,v in signals.items():
                result[key] = v[j]
                result[key+'_'+side] = np.median(v[peers])
        rows.append(result)
    report = pd.DataFrame(rows)
    report.to_csv(ROOT/'recurring_errors.csv',index=False)
    print('High score',sum(report.min_score>=.95))
    for (a,b),g in report.groupby(['label','guess']):
        key = ('bearing' if 'bearing_fault' in (a,b) else 'harmonics' if 'looseness' in (a,b)
               else 'second' if 'misalignment' in (a,b) else 'shaft')
        print(a,b,len(g),key,g[[key,key+'_label',key+'_guess']].median().round(2).tolist())


if __name__=='__main__':
    with threadpool_limits(limits=4):
        meta,X,_ = data('train')
        audit(meta,X)
