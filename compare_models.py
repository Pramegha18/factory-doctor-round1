import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from improve import load


def scores(labels, predictions):
    return [f1_score(labels, p, average="macro") for p in predictions]


def main():
    meta, features, details = load("train")
    X = np.column_stack([features, details])
    y = meta.label.to_numpy()
    current = HistGradientBoostingClassifier(
        max_iter=130, max_leaf_nodes=15, l2_regularization=3,
        early_stopping=False, random_state=0)
    trees = ExtraTreesClassifier(n_estimators=400, max_features="sqrt",
                                 min_samples_leaf=2, random_state=0, n_jobs=6)
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    held_out = np.empty((3, len(y)), dtype=object)
    results = []
    print("Current / Extra Trees / equal blend")
    for fold, (train, valid) in enumerate(folds.split(X, y), 1):
        first = current.fit(X[train], y[train]).predict_proba(X[valid])
        second = trees.fit(X[train], y[train]).predict_proba(X[valid])
        assert np.array_equal(current.classes_, trees.classes_)
        for i, probs in enumerate((first, second, (first + second) / 2)):
            held_out[i, valid] = current.classes_[probs.argmax(axis=1)]
        results.append(scores(y[valid], held_out[:, valid]))
        print("Fold", fold, np.round(results[-1], 6))
    print("Mean", np.mean(results, axis=0))
    print("Pooled", scores(y, held_out))
    print("Errors", (held_out != y).sum(axis=1))


if __name__ == "__main__":
    with threadpool_limits(limits=6):
        main()
