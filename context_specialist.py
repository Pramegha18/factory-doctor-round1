import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.model_selection import KFold, StratifiedKFold
from threadpoolctl import threadpool_limits
from calibrated import ROOT, data
from weak_bearing import features
import cage


def relative(context, target, train, valid, healthy):
    # Cross-fit even on training rows so their own label cannot affect the reference.
    expected = np.zeros(len(target))
    folds = KFold(4,shuffle=True,random_state=27)
    for a,b in folds.split(train):
        ref = train[a]
        ref = ref[healthy[ref]]
        reg = HistGradientBoostingRegressor(loss="absolute_error",max_iter=65,
            max_leaf_nodes=7,min_samples_leaf=60,random_state=0)
        reg.fit(context[ref],target[ref])
        expected[train[b]] = reg.predict(context[train[b]])
        expected[valid] += reg.predict(context[valid])/4
    return target-expected


def run(seed,meta,X,context,target,compact):
    d = np.load(ROOT/f'heldout_base_{seed}.npz')
    y,labels,old = d['truth'],d['classes'],d['prediction']
    assert np.array_equal(meta.id,d['id']) and np.array_equal(meta.label,labels[y])
    h,i = [labels.tolist().index(k) for k in ('healthy','imbalance')]
    predictions = np.tile(old,(2,1))
    folds = StratifiedKFold(5,shuffle=True,random_state=seed)
    for j,(a,b) in enumerate(folds.split(X,y),1):
        assert np.array_equal(b,np.flatnonzero(d['fold']==j))
        train = a[np.isin(y[a],[h,i])]
        valid = b[d['specialist_used'][b]]
        deviation = relative(context,target,train,valid,y==h)
        for pred,inputs in zip(predictions,(X,compact)):
            design = np.column_stack([inputs,deviation])
            model = HistGradientBoostingClassifier(max_iter=95,max_leaf_nodes=7,
                l2_regularization=6,early_stopping=False,random_state=0,min_samples_leaf=50)
            model.fit(design[train],y[train])
            pred[valid] = model.predict(design[valid])
        print(seed,j,[round(f1_score(y[b],v[b],average='macro'),6) for v in (old,*predictions)])
    recurring = meta.id.isin(pd.read_csv(ROOT/'recurring_errors.csv').id).to_numpy()
    for pred in predictions:
        print('Overall',f1_score(y,pred,average='macro'),(pred==y).mean(),
              'recurring fixed',sum(recurring & (pred==y)),
              'fixed/new',sum((old!=y)&(pred==y)),sum((old==y)&(pred!=y)))
        print(confusion_matrix(y,pred))
    np.savez_compressed(ROOT/f'context_{seed}.npz',id=d['id'],classes=labels,
                        full=predictions[0],compact=predictions[1])


def main():
    meta,base,columns = data('train')
    details = base[:,-22-len(columns):-22]
    context = np.column_stack([details,base[:,5],base[:,7:16],
                               base[:,-16:-13],base[:,42]])
    target = np.log(base[:,-17]+1e-8)
    compact = np.column_stack([context,base[:,6],base[:,-21:-10],base[:,53]])
    X = np.column_stack([base,features(meta),cage.features(meta)])
    for seed in (71,117):
        run(seed,meta,X,context,target,compact)


if __name__=='__main__':
    with threadpool_limits(limits=4):
        main()
