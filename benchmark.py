import sys
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from specialist import ROOT, data, features, cage, predict


def run(meta, X, width, name, seed):
    labels,y = np.unique(meta.label,return_inverse=True)
    h,i = [labels.tolist().index(k) for k in ("healthy","imbalance")]
    pred = np.empty_like(y)
    prob = np.empty((len(y),len(labels)))
    binary = np.empty(len(y))
    gate = np.empty(len(y),bool)
    fold = np.empty_like(y)
    splits = StratifiedKFold(5,shuffle=True,random_state=seed)
    for j,(a,b) in enumerate(splits.split(X,y),1):
        model = None
        if name=="cat":
            from catboost import CatBoostClassifier
            model = CatBoostClassifier(iterations=300,depth=5,learning_rate=.12,
                l2_leaf_reg=5,thread_count=5,verbose=False,random_seed=0,
                allow_writing_files=False)
        fold[b] = j
        pred[b],prob[b],binary[b],gate[b] = predict(
            X[a],y[a],X[b],h,i,width,model=model,diagnostics=True)
        print(name,seed,j,f1_score(y[b],pred[b],average="macro"))
    np.savez_compressed(ROOT/f"heldout_{name}_{seed}.npz",id=meta.id.to_numpy(dtype=str),
        classes=labels.astype(str),truth=y,prediction=pred,fold=fold,
        main_probabilities=prob,imbalance_probability=binary,specialist_used=gate)
    print("Overall",f1_score(y,pred,average="macro"),(pred==y).mean(),confusion_matrix(y,pred))
    pair = np.isin(y,[h,i])
    errors = pair & np.isin(pred,[h,i]) & (pred!=y)
    near = np.zeros(len(y),bool)
    for k in range(1,5):
        for hum in (50,100):
            overlap = abs(k*meta.rpm.to_numpy()/60-hum)<=1.5
            near |= overlap
            print(k,hum,(errors&overlap).sum(),(pair&overlap).sum())
    for mask in (near,~near):
        print("group",(errors&mask).sum(),(pair&mask).sum())


def main():
    meta,base,_ = data("train")
    base = np.column_stack([base,features(meta)])
    extra = cage.features(meta)
    for arg in sys.argv[1:]:
        name,seed = arg.split(":")
        main_features = base
        if name=="bands":
            from narrow import bands
            main_features = np.column_stack([base,bands(meta)])
        run(meta,np.column_stack([main_features,extra]),main_features.shape[1],name,int(seed))


if __name__=="__main__":
    with threadpool_limits(limits=4):
        main()
