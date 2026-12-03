import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from calibrated import ROOT, data, fit
from weak_bearing import features


def choose(p, h, i, weight):
    pred = p.argmax(1)
    pair = np.isin(p.argsort(1)[:,-2:],[h,i]).all(1)
    pred[pair] = np.where(p[pair,i]*weight>p[pair,h],i,h)
    return pred


def main():
    meta,base,columns = data("train")
    X = np.column_stack([base,features(meta)])
    labels,y = np.unique(meta.label,return_inverse=True)
    h,i = [labels.tolist().index(k) for k in ("healthy","imbalance")]
    assert np.isfinite(X).all()
    print("Features",X.shape,labels)
    model = HistGradientBoostingClassifier(max_iter=130,max_leaf_nodes=15,
        l2_regularization=3,early_stopping=False,random_state=0,
        min_samples_leaf=60,max_features=.65)
    if "--predict" in sys.argv:
        test,base_test,_ = data("test",columns)
        Xt = np.column_stack([base_test,features(test,"test")])
        assert np.isfinite(Xt).all()
        p = fit(model,X,y,True).predict_proba(Xt)
        pred = choose(p,h,i,np.sum(y==h)/np.sum(y==i))
        result = pd.DataFrame(dict(id=test.id,label=labels[pred]))
        assert len(test)==10000 and test.id.is_unique
        path = ROOT/"submission_pair.csv"
        result.to_csv(path,index=False)
        pd.testing.assert_frame_equal(result,pd.read_csv(path))
        print("Verified",path.name)
        return
    results = {name:np.empty_like(y) for name in
               ("baseline","half correction","full correction","higher precision")}
    folds = StratifiedKFold(5,shuffle=True,random_state=71)
    for a,b in folds.split(X,y):
        p = fit(model,X[a],y[a],True).predict_proba(X[b])
        ratio = np.sum(y[a]==h)/np.sum(y[a]==i)
        for pred,weight in zip(results.values(),(1,np.sqrt(ratio),ratio,1/ratio)):
            pred[b] = choose(p,h,i,weight)
        print("Fold",[round(f1_score(y[b],v[b],average="macro"),6)
                      for v in results.values()])
    for name,pred in results.items():
        print(name,classification_report(y,pred,target_names=labels,digits=6))
        print(confusion_matrix(y,pred))


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
