import numpy as np
import pandas as pd
from scipy import fft, ndimage, signal
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from ensemble import ROOT, predict_labels


RATE = 2048
PADDING = 64
WINDOW = np.hanning(RATE)
FILTER = signal.butter(5, [365, 1000], btype='bandpass', fs=RATE, output='sos')
LENGTH = 48
TIME = np.arange(LENGTH)


def templates():
    # Complex templates are insensitive to the unknown ringing phase.
    for decay in (5, 12, 24):
        for center in range(510, 931, 60):
            wave = np.exp(-TIME / decay + 2j * np.pi * center * TIME / RATE)
            wave = wave / np.linalg.norm(wave)
            yield wave.conj()[::-1]


FREQUENCY_WINDOWS = fft.fft(np.stack(list(templates())), n=2304)


def periodic_features(envelope, frequencies):
    centered = (envelope - envelope.mean(1, keepdims=True)) * WINDOW
    power = abs(fft.rfft(centered, n=4 * RATE)) ** 2
    floor = ndimage.uniform_filter1d(power, 121, axis=1)
    strength = np.log1p(power / np.maximum(floor, 1e-12))
    grid = frequencies[:, :, None] * np.linspace(.955, 1.045, 49)
    rows = np.arange(len(envelope))[:, None, None]
    evidence = np.zeros(grid.shape)
    for harmonic in range(1, 5):
        indices = np.rint(4 * harmonic * grid).astype(int).clip(0, 4 * RATE // 2)
        evidence += strength[rows, indices] * (harmonic * grid < 500) / np.sqrt(harmonic)

    # Repeated attacks increase correlation at one and two impact periods.
    acf = fft.irfft(power)[:, :RATE]
    acf = acf / (acf[:, :1] + 1e-12)
    lag = np.rint(RATE / grid).astype(int)
    recurrent = acf[rows, lag] + acf[rows, 2 * lag] / 2
    return np.column_stack([evidence.max(2), recurrent.max(2), evidence.max(axis=(1, 2)), recurrent.max(axis=(1, 2))])


def measurements(x, frequencies):
    noise = signal.sosfiltfilt(FILTER, x, axis=1)
    rms = noise.std(1, keepdims=True)
    high = noise / (rms + 1e-10)
    padded = np.pad(high, ((0, 0), (PADDING, PADDING)), mode='reflect')
    spectrum = fft.fft(padded, n=2304)
    response = fft.ifft(spectrum[:, None, :] * FREQUENCY_WINDOWS[None, :, :])
    power = abs(response[:, :, PADDING + LENGTH - 1:PADDING + LENGTH - 1 + RATE]) ** 2
    floor = np.median(power[:, :, PADDING:-PADDING], axis=2, keepdims=True) + 1e-10
    normalized = power / floor
    peak = np.max(normalized, axis=1)
    band_peak = normalized.reshape(len(x), 3, 8, RATE).max(2)
    peak[:, :LENGTH] = peak[:, LENGTH:LENGTH + 1]
    peak[:, -LENGTH:] = peak[:, -LENGTH - 1:-LENGTH]
    local = ndimage.uniform_filter1d(peak, size=5, axis=1)
    envelope = abs(signal.hilbert(high, axis=1)) ** 2
    central = slice(PADDING, -PADDING)
    columns = [rms[:, 0], (high[:, central] ** 3).mean(1), (high[:, central] ** 4).mean(1)]
    for width in (4, 8, 16, 32):
        smooth = ndimage.uniform_filter1d(envelope, size=width, axis=1)
        cols = smooth[:, central]
        columns.extend([np.quantile(cols, q, axis=1) for q in (.5, .9, .99)])
    for pulse in (peak, local, *band_peak.transpose(1, 0, 2)):
        cols = pulse[:, central]
        columns.extend([np.quantile(cols, q, axis=1) for q in (.90, .98, .998)])
    for pulse in (local, np.maximum(local - 4, 0), envelope):
        columns.append(periodic_features(pulse, frequencies))
    # Broadband rings have a down-going and up-going asymmetry around the onset.
    for lag in (2, 4, 8, 16):
        left, right = high[:, PADDING:-PADDING-lag], high[:, PADDING+lag:-PADDING]
        columns.extend([np.mean(left ** 2 * right, axis=1), np.mean(right ** 2 * left, axis=1)])
    return np.column_stack(columns)


def load_impact(split):
    meta = pd.read_csv(ROOT / f'{split}_machines.csv')
    waves = np.load(ROOT / f'{split}_vibration.npy', mmap_mode='r')
    b = pd.read_csv(ROOT / 'bearings.csv', index_col='bearing_model').loc[meta.bearing_model]
    frequency = np.column_stack([b.bpfo_order, b.bpfi_order, 2 * b.bsf_order]) * meta.rpm.to_numpy()[:, None] / 60
    metadata = pd.get_dummies(meta.drop(columns=['id', 'label'], errors='ignore'), dtype=float)
    blocks = []
    for start in range(0, len(meta), 64):
        rows = slice(start, start + 64)
        blocks.append(measurements(waves[rows].astype(float), frequency[rows]))
    return meta, np.column_stack([metadata, np.vstack(blocks)])


def impact_fit(train, truth, valid):
    model = HistGradientBoostingClassifier(
        max_iter=130, max_leaf_nodes=13, min_samples_leaf=55, l2_regularization=5,
        max_features=.8, early_stopping=False, random_state=0,
    )
    return model.fit(train, truth).predict_proba(valid)[:, 1]


def bearing_adjustment(probabilities, bearing, index, weight):
    p = probabilities.copy()
    old = p[:, index].clip(1e-5, 1 - 1e-5)
    new = expit((1 - weight) * logit(old) + weight * logit(bearing.clip(1e-5, 1 - 1e-5)))
    p *= ((1 - new) / (1 - old))[:, None]
    p[:, index] = new
    return p


def validate(meta, design):
    for seed in (71, 117):
        with (
            np.load(ROOT / f'heldout_base_{seed}.npz') as base,
            np.load(ROOT / f'heldout_bands_{seed}.npz') as band,
        ):
            y, labels, folds = (base[name] for name in ('truth', 'classes', 'fold'))
            np.testing.assert_array_equal(meta.id, base['id'])
            np.testing.assert_array_equal(meta.label, labels[y])
            bearing, health, imbalance = np.searchsorted(labels, ['bearing_fault', 'healthy', 'imbalance'])
            p = (base['main_probabilities'] + band['main_probabilities']) / 2
            pair = (base['imbalance_probability'] + band['imbalance_probability']) / 2
            weights = (0, .2, .4, .6, 1)
            guesses = np.empty((len(weights), len(y)), dtype=int)
            for fold in np.unique(folds):
                valid = folds == fold
                model = impact_fit(design[~valid], y[~valid] == bearing, design[valid])
                prior = np.bincount(y[~valid]) / (~valid).sum()
                for row, weight in zip(guesses, weights):
                    probabilities = bearing_adjustment(p[valid], model, bearing, weight)
                    row[valid] = predict_labels([probabilities], [pair[valid]], prior, health, imbalance)
            for weight, pred in zip(weights, guesses):
                score = f1_score(y, pred, average='macro')
                print(seed, weight, score, (y == pred).mean(), flush=True)
                print(confusion_matrix(y, pred), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        validate(*load_impact('train'))
