import sys
import numpy as np
import pandas as pd
import cage
from improve import ROOT
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from pair_check import choose, data, features, fit


def predict(X,y,Z,h,i,width,model=None,diagnostics=False):
    if model is None:
        model = HistGradientBoostingClassifier(max_iter=130,max_leaf_nodes=15,
        l2_regularization=3,early_stopping=False,random_state=0,
        min_samples_leaf=60,max_features=.65)
    p = fit(model,X[:,:width],y,True).predict_proba(Z[:,:width])
    ratio = np.sum(y==h)/np.sum(y==i)
    base = choose(p,h,i,ratio)
    pair = np.isin(y,[h,i])
    specialist = HistGradientBoostingClassifier(max_iter=95,max_leaf_nodes=7,
        l2_regularization=6,early_stopping=False,random_state=0,min_samples_leaf=50)
    specialist.fit(X[pair],(y[pair]==i).astype(int))
    gate = np.isin(p.argsort(1)[:,-2:],[h,i]).all(1)
    odds = specialist.decision_function(Z[gate])
    results = [base]
    for adjustment in (0,np.log(ratio)):
        pred = base.copy()
        pred[gate] = np.where(odds+adjustment>0,i,h)
        results.append(pred)
    if diagnostics:
        return results[1], p, specialist.predict_proba(Z)[:,1], gate
    return results


def main():
    meta,base,columns = data("train")
    X = np.column_stack([base,features(meta)])
    width = X.shape[1]
    if "--cage" in sys.argv:
        X = np.column_stack([X,cage.features(meta)])
    if "--protected" not in sys.argv:
        width = X.shape[1]
    labels,y = np.unique(meta.label,return_inverse=True)
    h,i = [labels.tolist().index(k) for k in ("healthy","imbalance")]
    def save(variant):
        test,base_test,_ = data("test",columns)
        Z = np.column_stack([base_test,features(test,"test")])
        if "--cage" in sys.argv:
            Z = np.column_stack([Z,cage.features(test,"test")])
        pred = predict(X,y,Z,h,i,width)[variant]
        result = pd.DataFrame(dict(id=test.id,label=labels[pred]))
        assert len(test)==10000 and test.id.is_unique
        path = ROOT/"submission_specialist.csv"
        result.to_csv(path,index=False)
        pd.testing.assert_frame_equal(result,pd.read_csv(path))
        print("Verified",path.name)
    if "--predict" in sys.argv:
        save(int(sys.argv[sys.argv.index("--predict")+1]))
        return
    results = np.empty((3,len(y)),dtype=int)
    folds = StratifiedKFold(5,shuffle=True,random_state=71)
    for a,b in folds.split(X,y):
        results[:,b] = predict(X[a],y[a],X[b],h,i,width)
        print("Fold",[round(f1_score(y[b],v[b],average="macro"),6) for v in results])
    for pred in results:
        print("Overall",f1_score(y,pred,average="macro"),(y==pred).mean())
        print(confusion_matrix(y,pred))


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
