import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

import cage
from diagnose import load_wave_inputs
from ensemble import ROOT, bands, data, features, predict, predict_labels


def load_focus(split, columns=None):
    meta, base, columns = data(split, columns)
    wave_meta, wave = load_wave_inputs(split)
    np.testing.assert_array_equal(meta.id, wave_meta.id)
    common = np.column_stack([base, features(meta, split)])
    return meta, columns, common, cage.features(meta, split), wave


def classifier(iterations, leaves):
    return HistGradientBoostingClassifier(
        max_iter=iterations, max_leaf_nodes=leaves, min_samples_leaf=45, l2_regularization=5,
        max_features=.75, early_stopping=False, random_state=0,
    )


def fit_pair(train, truth, test):
    pilot = np.empty(len(truth))
    for fit, holdout in StratifiedKFold(3, shuffle=True, random_state=122).split(train, truth):
        pilot[holdout] = classifier(35, 7).fit(train[fit], truth[fit]).predict_proba(train[holdout])[:, 1]
    ambiguity = np.sqrt(4 * pilot * (1 - pilot))
    assigned_probability = np.where(truth, pilot, 1 - pilot)
    plausible = np.clip(assigned_probability / .10, .15, 1)
    for sample_weight in (plausible, (.15 + .85 * ambiguity) * plausible):
        model = classifier(105, 9)
        yield model.fit(train, truth, sample_weight=sample_weight).predict_proba(test)[:, 1]


def validate(meta, design):
    for seed in (71, 117):
        with (
            np.load(ROOT / f'heldout_base_{seed}.npz') as base,
            np.load(ROOT / f'heldout_bands_{seed}.npz') as band,
        ):
            y, labels, folds = (base[key] for key in ('truth', 'classes', 'fold'))
            np.testing.assert_array_equal(meta.id, base['id'])
            np.testing.assert_array_equal(meta.label, labels[y])
            health, imbalance = np.searchsorted(labels, ['healthy', 'imbalance'])
            in_pair = np.isin(y, [health, imbalance])
            main = (base['main_probabilities'] + band['main_probabilities']) / 2
            pair = (base['imbalance_probability'] + band['imbalance_probability']) / 2
            candidates = ('baseline', 'robust', 'focused', 'focused blend')
            guesses = np.empty((len(candidates), len(y)), dtype=int)
            for fold in np.unique(folds):
                valid = folds == fold
                train = (~valid) & in_pair
                robust, focused = fit_pair(design[train], y[train] == imbalance, design[valid])
                prior = np.bincount(y[~valid]) / (~valid).sum()
                variants = (pair[valid], robust, focused, .5 * (pair[valid] + focused))
                for row, probability in zip(guesses, variants):
                    row[valid] = predict_labels([main[valid]], [probability], prior, health, imbalance)
                print(seed, fold, [round(f1_score(y[valid], values[valid], average='macro'), 6)
                                   for values in guesses], flush=True)
            for name, pred in zip(candidates, guesses):
                print(seed, name, f1_score(y, pred, average='macro'), (y == pred).mean(), flush=True)
                print(confusion_matrix(y, pred), flush=True)


def submit():
    meta, columns, common, cage_design, wave = load_focus('train')
    test, _, test_common, test_cage, test_wave = load_focus('test', columns)
    labels, truth = np.unique(meta.label, return_inverse=True)
    health, imbalance = np.searchsorted(labels, ['healthy', 'imbalance'])
    in_pair = np.isin(truth, [health, imbalance])
    design = np.column_stack([common, cage_design, wave])
    test_design = np.column_stack([test_common, test_cage, test_wave])
    _, focused = fit_pair(design[in_pair], truth[in_pair] == imbalance, test_design)
    main = []
    for train, valid in (
        (common, test_common),
        (np.column_stack([common, bands(meta)]), np.column_stack([test_common, bands(test, 'test')])),
    ):
        _, probability, _, _ = predict(
            np.column_stack([train, cage_design]), truth, np.column_stack([valid, test_cage]),
            health, imbalance, train.shape[1], diagnostics=True,
        )
        main.append(probability)
    pred = predict_labels(main, [focused], np.bincount(truth) / len(truth), health, imbalance)
    submission = pd.DataFrame({'id': test.id, 'label': labels[pred]})
    sample = pd.read_csv(ROOT / 'sample_submission.csv')
    pd.testing.assert_index_equal(submission.columns, sample.columns)
    pd.testing.assert_series_equal(submission.id, sample.id)
    if not submission.id.is_unique or not submission.label.isin(labels).all():
        raise ValueError('Invalid submission IDs or labels')
    output = ROOT / 'submission_focus.csv'
    submission.to_csv(output, index=False)
    pd.testing.assert_frame_equal(submission, pd.read_csv(output))
    print(f'Verified {len(submission):,} predictions in {output.name}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Validate or generate predictions for the focused model')
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        if args.submit:
            submit()
        else:
            meta, _, common, cage_design, wave = load_focus('train')
            validate(meta, np.column_stack([common, cage_design, wave]))
