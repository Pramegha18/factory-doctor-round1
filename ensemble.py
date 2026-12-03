import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from threadpoolctl import threadpool_limits

import cage
from narrow import bands
from specialist import ROOT, data, features, predict


def predict_labels(main, pair, prior, healthy, imbalance):
    probabilities = np.mean(main, axis=0)
    pair_probability = np.mean(pair, axis=0)
    gate = np.isin(probabilities.argsort(1)[:, -2:], [healthy, imbalance]).all(1)
    pair_mass = probabilities[gate, healthy] + probabilities[gate, imbalance]
    probabilities[gate, healthy] = pair_mass * (1 - pair_probability[gate])
    probabilities[gate, imbalance] = pair_mass * pair_probability[gate] * 1.08
    # A tempered class-frequency adjustment targets macro F1 near close calls.
    return ((probabilities - .24) / np.sqrt(prior)).argmax(1)


def validate():
    train = pd.read_csv(ROOT / 'train_machines.csv', usecols=['id', 'label'])
    for seed in (71, 117):
        with (
            np.load(ROOT / f'heldout_base_{seed}.npz') as base,
            np.load(ROOT / f'heldout_bands_{seed}.npz') as band,
        ):
            for field in ('id', 'classes', 'truth', 'fold'):
                np.testing.assert_array_equal(base[field], band[field])
            labels, truth = base['classes'], base['truth']
            np.testing.assert_array_equal(train.id, base['id'])
            np.testing.assert_array_equal(train.label, labels[truth])
            healthy, imbalance = np.searchsorted(labels, ['healthy', 'imbalance'])
            predictions = np.empty_like(truth)
            for fold in np.unique(base['fold']):
                mask = base['fold'] == fold
                prior = np.bincount(truth[~mask]) / (~mask).sum()
                predictions[mask] = predict_labels(
                    [model['main_probabilities'][mask] for model in (base, band)],
                    [model['imbalance_probability'][mask] for model in (base, band)],
                    prior, healthy, imbalance,
                )
            for name, pred in [('baseline', base['prediction']), ('ensemble', predictions)]:
                print(f'Seed {seed} {name} | macro F1 {f1_score(truth, pred, average="macro"):.6f}'
                      f' | accuracy {accuracy_score(truth, pred):.6f}', flush=True)


def load_inputs(split, columns=None):
    meta, base, columns = data(split, columns)
    common = np.column_stack([base, features(meta, split)])
    return meta, columns, common, bands(meta, split), cage.features(meta, split)


def submit():
    train, columns, base, band, cage_design = load_inputs('train')
    test, _, test_base, test_band, test_cage = load_inputs('test', columns)
    classes, truth = np.unique(train.label, return_inverse=True)
    healthy, imbalance = np.searchsorted(classes, ['healthy', 'imbalance'])
    main, pair = [], []
    variants = (
        (base, test_base),
        (np.column_stack([base, band]), np.column_stack([test_base, test_band])),
    )
    for design, test_design in variants:
        _, probability, binary, _ = predict(
            np.column_stack([design, cage_design]), truth,
            np.column_stack([test_design, test_cage]), healthy, imbalance,
            design.shape[1], diagnostics=True,
        )
        main.append(probability)
        pair.append(binary)
    pred = predict_labels(main, pair, np.bincount(truth) / len(truth), healthy, imbalance)
    result = pd.DataFrame({'id': test.id, 'label': classes[pred]})
    sample = pd.read_csv(ROOT / 'sample_submission.csv')
    pd.testing.assert_index_equal(result.columns, sample.columns)
    pd.testing.assert_series_equal(result.id, sample.id)
    if not result.id.is_unique or not result.label.isin(classes).all():
        raise ValueError('Invalid submission IDs or labels')
    path = ROOT / 'submission_ensemble.csv'
    result.to_csv(path, index=False)
    pd.testing.assert_frame_equal(result, pd.read_csv(path))
    print(f'Verified {len(result):,} predictions in {path.name}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Validate or generate ensemble predictions')
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        if args.submit:
            submit()
        else:
            validate()
