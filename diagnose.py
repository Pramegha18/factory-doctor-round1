import argparse

import numpy as np
import pandas as pd
from scipy import fft
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ensemble import ROOT, predict_labels


WINDOW = np.hanning(2048)
TIME = (np.arange(2048) - 1023.5) / 2048
HUM_PHASE = 2 * np.pi * TIME[:, None] * [50, 100]
HUM = np.column_stack([np.cos(HUM_PHASE), np.sin(HUM_PHASE)])


def measurements(x, speed):
    spectrum = abs(fft.rfft(x * WINDOW, n=8192))
    # Estimate the shaft frequency while accounting for fixed-frequency hum.
    grid = speed[:, None] * (1 + np.linspace(-.006, .006, 25))
    center = np.rint(speed * 4).astype(int)
    rows = np.arange(len(x))
    peaks = center[:, None] + np.arange(-5, 6)
    selected = peaks[rows, spectrum[rows[:, None], peaks].argmax(1)]
    a, b, c = (spectrum[rows, selected + shift] for shift in (-1, 0, 1))
    peak = (selected + np.clip(.5 * (c - a) / np.maximum(2 * b - a - c, 1e-9), -.5, .5)) / 4
    rate = np.clip(peak, grid[:, 0], grid[:, -1])
    near_hum = abs(speed - 50) < 2
    # When 1X lands on mains hum, estimate the speed from 3X if measurable.
    third = np.rint(12 * grid[near_hum]).astype(int)
    local = spectrum[rows[near_hum, None], third]
    rate[near_hum] = grid[near_hum, local.argmax(1)]

    orders = np.arange(1, 8)
    phase = 2 * np.pi * TIME[None, :, None] * rate[:, None, None] * orders
    basis = np.concatenate([np.cos(phase), np.sin(phase), np.broadcast_to(HUM, (*phase.shape[:2], 4))], axis=2)
    weighted = basis.transpose(0, 2, 1) * WINDOW
    gram = weighted @ basis
    diagonal = np.arange(gram.shape[1])
    gram[:, diagonal, diagonal] += .002 * WINDOW.sum()
    coef = np.linalg.solve(gram, weighted @ x[:, :, None]).squeeze(2)
    complex_tones = coef[:, :7] + 1j * coef[:, 7:14]
    tones = abs(complex_tones)
    hum = np.hypot(coef[:, 14:16], coef[:, 16:18])
    residual = x - (basis @ coef[:, :, None]).squeeze(2)
    residual_spec = abs(fft.rfft(residual * WINDOW))
    floors = np.column_stack([
        np.median(residual_spec[:, lo:hi], axis=1) / np.sqrt(np.dot(WINDOW, WINDOW))
        for lo, hi in ((10, 180), (180, 400), (400, 780), (780, 1010))
    ])
    relative_phase = np.angle(complex_tones[:, 1:4]) - np.angle(complex_tones[:, :1]) * [2, 3, 4]
    # Compare the residual on either side of the shaft tone to detect modulation.
    rate_bin = np.rint(rate * 4).astype(int)
    sidebands = np.column_stack([
        spectrum[rows, rate_bin - lag] + spectrum[rows, rate_bin + lag]
        for lag in (8, 12, 20, 32)
    ]) / (tones[:, :1] * WINDOW.sum() / 2 + 1e-8)
    return np.column_stack([tones, hum, floors, np.sin(relative_phase), np.cos(relative_phase), sidebands, rate - speed])


def load_wave_inputs(split):
    meta = pd.read_csv(ROOT / f'{split}_machines.csv')
    waves = np.load(ROOT / f'{split}_vibration.npy', mmap_mode='r')
    speeds = meta.rpm.to_numpy() / 60
    blocks = []
    for start in range(0, len(meta), 96):
        rows = slice(start, start + 96)
        blocks.append(measurements(waves[rows].astype(float), speeds[rows]))
    return meta, np.vstack(blocks)


def design(meta, waveform):
    detail = pd.get_dummies(meta[['machine_type', 'sensor_mount']], dtype=float)
    rpm = meta.rpm.to_numpy() / 60
    context = np.column_stack([
        np.log1p(meta.load_pct), np.log1p(meta.rpm), detail,
        np.log(waveform[:, [1, 2, 3, 7, 8, 9, 10, 11, 12]] + .0005),
        abs(rpm - 50), abs(2 * rpm - 50), abs(2 * rpm - 100), abs(3 * rpm - 100),
    ])
    observation = np.log(waveform[:, 0] + .0005)
    return context, observation


def reference_features(context, observation, ref_context, ref_observation, ref_healthy):
    scaler = StandardScaler().fit(ref_context[ref_healthy])
    train = scaler.transform(ref_context)
    target = scaler.transform(context)
    signatures = []
    for selected in (ref_healthy, ~ref_healthy):
        model = HuberRegressor(max_iter=250, epsilon=1.5).fit(train[selected], ref_observation[selected])
        deviation = observation - model.predict(target)
        signatures.append(deviation / model.scale_)
    return np.column_stack(signatures)


def pair_fit(meta, waveform, y, train, valid, healthy):
    context, observation = design(meta, waveform)
    reference = reference_features(context, observation, context[train], observation[train], y[train] == healthy)
    design_matrix = np.column_stack([
        context, observation, reference, np.log(waveform[:, :9] + .0005), waveform[:, 13:],
        np.log((waveform[:, 0] + .0005) / (waveform[:, 9:13].mean(1) + .0005)),
    ])
    model = HistGradientBoostingClassifier(
        max_iter=110, max_leaf_nodes=9, min_samples_leaf=45, l2_regularization=6,
        max_features=.8, early_stopping=False, random_state=100,
    )
    return model.fit(design_matrix[train], y[train] != healthy).predict_proba(design_matrix[valid])[:, 1]


def validate(meta, waveform):
    for seed in (71, 117):
        with (
            np.load(ROOT / f'heldout_base_{seed}.npz') as base,
            np.load(ROOT / f'heldout_bands_{seed}.npz') as band,
        ):
            y, labels, folds = (base[name] for name in ('truth', 'classes', 'fold'))
            np.testing.assert_array_equal(meta.id, base['id'])
            np.testing.assert_array_equal(meta.label, labels[y])
            health, imbalance = np.searchsorted(labels, ['healthy', 'imbalance'])
            in_pair = np.isin(y, [health, imbalance])
            p = (base['main_probabilities'] + band['main_probabilities']) / 2
            pair = (base['imbalance_probability'] + band['imbalance_probability']) / 2
            guesses = np.empty((4, len(y)), dtype=int)
            for fold in np.unique(folds):
                train = (folds != fold) & in_pair
                valid = folds == fold
                model = pair_fit(meta, waveform, y, train, valid, health)
                prior = np.bincount(y[~valid]) / (~valid).sum()
                for row, weight in zip(guesses, (0, .25, .5, 1)):
                    row[valid] = predict_labels([p[valid]], [pair[valid] * (1 - weight) + model * weight], prior, health, imbalance)
            for weight, pred in zip((0, .25, .5, 1), guesses):
                print(seed, weight, f1_score(y, pred, average='macro'), (y == pred).mean(), flush=True)
                print(confusion_matrix(y, pred), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        parser = argparse.ArgumentParser(description='Test a machine-specific shaft reference')
        parser.parse_args()
        validate(*load_wave_inputs('train'))
