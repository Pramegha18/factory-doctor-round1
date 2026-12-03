import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from refine import original, fit
from improve import ROOT, spectrum


def relative_tones(meta, X, split):
    waves = np.load(ROOT/f"{split}_vibration.npy", mmap_mode="r")
    blocks = []
    for start in range(0,len(meta),128):
        rows = slice(start,start+128)
        m = meta.iloc[rows]
        speed = m.rpm.to_numpy()[:,None]/60
        s = spectrum(waves[rows].astype("float32"))[:,::4]
        freq = np.arange(s.shape[1])
        order = np.rint(freq/speed)
        exclude = (order<=12)&(abs(freq-order*speed)<3+.006*freq)
        exclude |= (abs(freq-50)<3)|(abs(freq-100)<3)
        background = np.where(exclude,np.nan,s)
        first,second = X[rows,6:8].T
        cols = []
        for low,high in ((8,150),(150,450),(450,1000),(30,1000)):
            band = background[:,low:high]
            floor = np.nanmedian(band,axis=1)+1e-8
            cols.extend([first/floor,second/floor,floor])
        # Combine several independent proxies for overall signal strength.
        other = X[rows,8:16].max(axis=1)
        reference = np.sqrt(second*floor)+1e-8
        cols.extend([first/reference,first/(other*reference**2+1e-8)**(1/3)])
        blocks.append(np.column_stack(cols))
    return np.column_stack([X,np.vstack(blocks)])


def evaluate(meta, X, seed=42):
    y = meta.label.to_numpy()
    pred = np.empty_like(y)
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    model = HistGradientBoostingClassifier(max_iter=130, max_leaf_nodes=15,
        l2_regularization=3, early_stopping=False, random_state=0)
    for i, (a,b) in enumerate(folds.split(X,y),1):
        pred[b] = fit(model,X[a],y[a],True).predict(X[b])
        print(i,f1_score(y[b],pred[b],average="macro"),(pred[b]==y[b]).mean())
    print("Overall",f1_score(y,pred,average="macro"),(pred==y).mean())
    print(pd.crosstab(y,pred).to_string())
    pair = ["healthy","imbalance"]
    d = meta.assign(miss=(pred!=y)&np.isin(pred,pair), guess=pred,
                    rpm_band=meta.rpm//600*600, noise=X[:,5], tone=X[:,6],
                    ratio=X[:,6]/X[:,5], hum=abs(meta.rpm-3000)<=90)
    d = d[d.label.isin(pair)]
    for key in ("machine_type","rpm_band","sensor_mount","hum",["machine_type","sensor_mount"]):
        print(d.groupby(key).miss.agg(["sum","size","mean"]))
    print(d[d.guess.isin(pair)].groupby(["machine_type","label","miss"])[
        ["tone","noise","ratio","load_pct","power_kw"]].median().round(2))
    print(d.groupby("label").miss.sum())


if __name__ == "__main__":
    with threadpool_limits(limits=6):
        meta,X,_ = original("train")
        if "relative" in sys.argv:
            X = relative_tones(meta,X,"train")
        evaluate(meta,X)
