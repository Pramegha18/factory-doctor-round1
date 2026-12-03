import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold, train_test_split
from threadpoolctl import threadpool_limits
from improve import load


def main():
    meta, features, details = load("train")
    y = meta.label.to_numpy()
    X = np.column_stack([features, details])
    # Column 6 is the once-per-turn peak. Other tones and noise
    # help estimate how strongly the sensor picks up normal vibration.
    target = np.log(features[:, 6] + 1e-8)
    context = np.column_stack([details, features[:, 5], features[:, 7:16]])
    model = HistGradientBoostingClassifier(max_iter=130, max_leaf_nodes=15,
        l2_regularization=3, early_stopping=False, random_state=0)

    for seed in (42, 43, 44):
        train, valid = train_test_split(np.arange(len(y)), stratify=y,
                                         test_size=.2, random_state=seed)
        expected = np.zeros(len(y))
        folds = KFold(4, shuffle=True, random_state=seed)
        for fit, hold in folds.split(train):
            reference = train[fit]
            reference = reference[y[reference] == "healthy"]
            normal = HistGradientBoostingRegressor(loss="absolute_error",
                max_leaf_nodes=9, max_iter=80, random_state=0)
            normal.fit(context[reference], target[reference])
            expected[train[hold]] = normal.predict(context[train[hold]])
            expected[valid] += normal.predict(context[valid]) / folds.n_splits

        augmented = np.column_stack([X, target - expected])
        for name, data in [("current", X), ("healthy reference", augmented)]:
            pred = model.fit(data[train], y[train]).predict(data[valid])
            pair = ["healthy", "imbalance"]
            errors = (pred != y[valid]) & np.isin(pred, pair) & np.isin(y[valid], pair)
            print(seed, name, round(f1_score(y[valid], pred, average="macro"), 5),
                  "healthy/imbalance errors:", errors.sum())


if __name__ == "__main__":
    with threadpool_limits(limits=6):
        main()
