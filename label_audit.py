import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits

import cage
from ensemble import ROOT, data, features, predict, predict_labels


CLASSES = np.array(['bearing_fault', 'healthy', 'imbalance', 'looseness', 'misalignment'])
BEARING, HEALTHY, IMBALANCE, LOOSE, MISALIGNMENT = range(len(CLASSES))
NEIGHBORS = 25
MARKER_NAMES = np.array(['bearing envelope peak', 'no positive fault marker', '1X shaft amplitude',
                         'higher shaft harmonics', '2X shaft amplitude'])


def physics(meta, calibrated, weak):
    one, two, three = calibrated[:, -17:-14].T
    high_orders = np.sort(calibrated[:, 19:26], axis=1)
    high_harmonics = high_orders[:, :-1].sum(1)
    half_orders = calibrated[:, 33:36].max(1)
    envelope = calibrated[:, 53]
    amplitude = np.column_stack([
        one, two, three, one / (two + three + 1), two / (three + 1),
        high_harmonics, half_orders, envelope, calibrated[:, 43],
        calibrated[:, 58], weak[:, -1],
    ])
    compact = np.column_stack([
        np.log(np.maximum(amplitude, 0) + .1),
        np.log1p(meta.load_pct) * .6,
    ])
    marker = np.column_stack([envelope, np.zeros(len(meta)), one, high_harmonics, two])
    return compact, marker


def load_design():
    meta, calibrated, _ = data('train')
    weak = features(meta)
    common = np.column_stack([calibrated, weak])
    compact, marker = physics(meta, calibrated, weak)
    main = np.column_stack([common, cage.features(meta)])
    return meta, common, main, compact, marker


def signal_thresholds(markers, groups, labels, train):
    """Reference each fault marker to healthy machines of the same type and mount."""
    healthy = train[labels[train] == HEALTHY]
    limits = np.empty_like(markers)
    for group in np.unique(groups):
        peers = healthy[groups[healthy] == group]
        if len(peers) < 50:
            peers = healthy
        limits[groups == group] = np.quantile(markers[peers], .97, axis=0)
    return limits


def audit(main, compact, markers, groups, labels, seed):
    """Flag a row only when both classifiers held it out and a fault signal is present."""
    prediction = np.empty_like(labels)
    confidence = np.empty(len(labels))
    given = np.empty(len(labels))
    votes = np.empty_like(labels)
    signal = np.empty(len(labels))
    limit = np.empty(len(labels))
    inner = StratifiedKFold(3, shuffle=True, random_state=seed)
    for train, valid in inner.split(main, labels):
        model = HistGradientBoostingClassifier(
            max_iter=110, max_leaf_nodes=11, min_samples_leaf=55, l2_regularization=5,
            early_stopping=False, max_features=.75, random_state=0,
        )
        probability = model.fit(main[train], labels[train]).predict_proba(main[valid])
        alt = probability.argmax(1)
        prediction[valid] = alt
        confidence[valid] = probability.max(1)
        given[valid] = probability[np.arange(len(valid)), labels[valid]]

        scaler = RobustScaler().fit(compact[train])
        knn = KNeighborsClassifier(n_neighbors=NEIGHBORS, algorithm='brute', n_jobs=1)
        knn.fit(scaler.transform(compact[train]), labels[train])
        nearest = knn.kneighbors(scaler.transform(compact[valid]), return_distance=False)
        votes[valid] = np.sum(labels[train][nearest] == alt[:, None], axis=1)

        limits = signal_thresholds(markers, groups, labels, train)
        signal[valid] = markers[valid, alt]
        limit[valid] = limits[valid, alt]
    different = prediction != labels
    supported = (prediction != HEALTHY) & (signal >= limit)
    flagged = different & supported & (confidence >= .97) & (given <= .015) & (votes >= 23)
    return pd.DataFrame({
        'recorded_label': CLASSES[labels], 'model_alternative': CLASSES[prediction],
        'model_alternative_probability': confidence, 'recorded_label_probability': given,
        'supporting_neighbors_of_25': votes, 'fault_marker_type': MARKER_NAMES[prediction],
        'fault_marker_value': signal,
        'healthy_reference_97th_percentile': limit, 'flagged': flagged,
    })


def synthetic_check(main, compact, markers, groups, labels):
    rng = np.random.default_rng(481)
    sampled = rng.choice(len(labels), size=len(labels) // 100, replace=False)
    replacements = ([HEALTHY, LOOSE], [BEARING, IMBALANCE, MISALIGNMENT],
                    [HEALTHY, MISALIGNMENT], [BEARING, MISALIGNMENT], [IMBALANCE, LOOSE])
    changed = labels.copy()
    changed[sampled] = [rng.choice(replacements[labels[row]]) for row in sampled]
    report = audit(main, compact, markers, groups, changed, seed=835)
    recovered = report.flagged.to_numpy()[sampled] & (report.model_alternative.to_numpy()[sampled] == CLASSES[labels[sampled]])
    originally_healthy = labels[sampled] == HEALTHY
    print('Injected label changes recovered', recovered.sum(), '/', len(sampled),
          '| original fault labels', recovered[~originally_healthy].sum(), '/', (~originally_healthy).sum(),
          '| flags outside injected rows', report.flagged.sum() - report.flagged.iloc[sampled].sum(), flush=True)


def metrics(name, truth, pred):
    print(name, 'macro F1', round(f1_score(truth, pred, average='macro'), 6),
          'accuracy', round(accuracy_score(truth, pred), 6), flush=True)


def validate(meta, common, main, compact, markers, groups, labels, seeds):
    for seed in seeds:
        with (
            np.load(ROOT / f'heldout_base_{seed}.npz') as base,
            np.load(ROOT / f'heldout_bands_{seed}.npz') as band,
        ):
            np.testing.assert_array_equal(base['classes'], CLASSES)
            np.testing.assert_array_equal(base['id'], meta.id)
            np.testing.assert_array_equal(base['truth'], labels)
            for field in ('classes', 'id', 'truth', 'fold'):
                np.testing.assert_array_equal(band[field], base[field])
            folds = base['fold']
            clean_base = np.empty_like(labels)
            clean_ensemble = np.empty_like(labels)
            old_ensemble = np.empty_like(labels)
            for fold in np.unique(folds):
                train = np.flatnonzero(folds != fold)
                valid = np.flatnonzero(folds == fold)
                report = audit(main[train], compact[train], markers[train], groups[train], labels[train], seed=835)
                keep = train[~report.flagged.to_numpy()]
                clean_base[valid], probability, binary, _ = predict(
                    main[keep], labels[keep], main[valid], HEALTHY, IMBALANCE, common.shape[1], diagnostics=True,
                )
                prior = np.bincount(labels[train]) / len(train)
                old_ensemble[valid] = predict_labels(
                    [base['main_probabilities'][valid], band['main_probabilities'][valid]],
                    [base['imbalance_probability'][valid], band['imbalance_probability'][valid]],
                    prior, HEALTHY, IMBALANCE,
                )
                clean_ensemble[valid] = predict_labels(
                    [probability, band['main_probabilities'][valid]], [binary, band['imbalance_probability'][valid]],
                    prior, HEALTHY, IMBALANCE,
                )
                print(seed, fold, 'removed', len(train) - len(keep), flush=True)
                metrics('original ensemble', labels[valid], old_ensemble[valid])
                metrics('audited ensemble', labels[valid], clean_ensemble[valid])
            for name, pred in (('original base', base['prediction']), ('audited base', clean_base),
                               ('original ensemble', old_ensemble), ('audited ensemble', clean_ensemble)):
                metrics(f'{seed} {name}', labels, pred)


def write_audit(meta, main, compact, markers, groups, labels):
    report = audit(main, compact, markers, groups, labels, seed=835)
    report.insert(0, 'id', meta.id)
    flagged = report.loc[report.flagged].drop(columns='flagged')
    flagged = flagged.sort_values(['model_alternative_probability', 'id'], ascending=[False, True])
    path = ROOT / 'label_review_candidates.csv'
    flagged.to_csv(path, index=False)
    reread = pd.read_csv(path)
    np.testing.assert_array_equal(reread.id, flagged.id)
    print(f'Wrote {len(flagged)} suspected labels to {path.name}', flush=True)
    print(flagged.groupby(['recorded_label', 'model_alternative']).size().to_string(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Audit suspicious training labels and test excluding them')
    parser.add_argument('--seeds', type=int, nargs='*', choices=(71, 117), default=[71, 117])
    args = parser.parse_args()
    with threadpool_limits(limits=5):
        meta, common, main, compact, markers = load_design()
        labels = np.searchsorted(CLASSES, meta.label)
        np.testing.assert_array_equal(CLASSES[labels], meta.label)
        groups = (meta.machine_type + '/' + meta.sensor_mount).to_numpy()
        write_audit(meta, main, compact, markers, groups, labels)
        if args.seeds:
            synthetic_check(main, compact, markers, groups, labels)
            validate(meta, common, main, compact, markers, groups, labels, args.seeds)
