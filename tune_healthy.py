import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from knocks import training_data
from refine import fit


def main():
    meta, _, X = training_data()
    labels, y = np.unique(meta.label, return_inverse=True)
    healthy = labels.tolist().index("healthy")
    model = HistGradientBoostingClassifier(max_iter=130, max_leaf_nodes=15,
        l2_regularization=3, early_stopping=False, random_state=0)

    def probabilities(train, valid):
        return fit(model, X[train], y[train], True).predict_proba(X[valid])

    def choose(p, factor):
        adjusted = p.copy()
        adjusted[:, healthy] *= factor
        return adjusted.argmax(axis=1)

    # Start at one so ties favor the smallest adjustment.
    factors = 2.0 ** np.arange(0, -2.01, -.125)
    predictions = np.empty((2, len(y)), dtype=int)
    outer = StratifiedKFold(5, shuffle=True, random_state=71)
    for fold, (train, valid) in enumerate(outer.split(X, y), 1):
        inner = StratifiedKFold(3, shuffle=True, random_state=100+fold)
        p = np.empty((len(train), len(labels)))
        for a, b in inner.split(train, y[train]):
            p[b] = probabilities(train[a], train[b])
        factor = max(factors, key=lambda w: f1_score(
            y[train], choose(p, w), average="macro"))
        held = probabilities(train, valid)
        predictions[0, valid] = held.argmax(axis=1)
        predictions[1, valid] = choose(held, factor)
        print(fold, factor, [f1_score(y[valid], pred[valid], average="macro")
                             for pred in predictions])
    print(labels)
    for pred in predictions:
        print(f1_score(y, pred, average="macro"), (pred == y).mean())
        print(confusion_matrix(y, pred))


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
