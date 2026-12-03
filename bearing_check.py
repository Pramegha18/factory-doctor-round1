import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from calibrated import data, fit, ROOT


def run(X,y):
    model = HistGradientBoostingClassifier(max_iter=130,max_leaf_nodes=15,
        l2_regularization=3,early_stopping=False,random_state=0,
        min_samples_leaf=60,max_features=.65)
    pred = np.empty_like(y)
    for a,b in StratifiedKFold(5,shuffle=True,random_state=71).split(X,y):
        pred[b] = fit(model,X[a],y[a],True).predict(X[b])
        print("Fold",f1_score(y[b],pred[b],average="macro"))
    print("Overall",f1_score(y,pred,average="macro"),(y==pred).mean())
    print(confusion_matrix(y,pred))
    return pred


def main():
    meta,X,_ = data("train")
    y = meta.label.to_numpy()
    baseline = run(X,y)
    fault = y=="bearing_fault"
    missed = fault & (baseline=="healthy")
    # Column 53 is the maximum normalized envelope peak at a fault order.
    d = meta.assign(missed=missed,peak=X[:,53],ring=X[:,42]/X[:,5],
                    rpm_band=meta.rpm//1000,guess=baseline)
    for key in ("sensor_mount","machine_type","rpm_band","bearing_model"):
        print(d[fault].groupby(key).missed.agg(["sum","size","mean"]))
    print(d[d.label.isin(["healthy","bearing_fault"])].groupby(
        ["label","guess"])[["peak","ring","temperature_c","load_pct"]].median())
    from weak_bearing import features
    pred = run(np.column_stack([X,features(meta)]),y)
    print("Original misses now",pd.Series(pred[missed]).value_counts())
    print("New misses",np.sum(fault & ~missed & (pred=="healthy")))


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
