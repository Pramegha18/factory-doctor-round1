import numpy as np
from scipy import fft
from threadpoolctl import threadpool_limits
from groups import evaluate
from improve import ROOT
from knocks import training_data


def consistency(wave, rpm):
    speed = rpm / 60
    x = wave.astype(float)
    x -= x.mean()
    # Keep the shaft harmonics and suppress aliasing before interpolation.
    spec = fft.rfft(x)
    spec[np.arange(len(spec)) > 12 * speed] = 0
    smooth = fft.irfft(spec)
    # Refine the tachometer estimate within its stated tolerance using
    # the strongest once-per-turn peak and quadratic interpolation.
    peaks = abs(fft.rfft(x * np.hanning(len(x)), n=16384))
    center = round(8 * speed)
    radius = int(np.ceil(.005 * 8 * speed))
    start = center - radius
    k = start + peaks[start:center + radius + 1].argmax()
    left, mid, right = peaks[k-1:k+2]
    shift = .5 * (right-left) / max(2*mid-left-right, 1e-10)
    rate = np.clip((k + np.clip(shift, -.5, .5))/8, .995*speed, 1.005*speed)
    count = int(rate * (len(x)-1)/2048)
    positions = np.arange(count*64) * 32/rate
    positions += (len(x)-1-positions[-1])/2
    turns = np.interp(positions, np.arange(len(x)), smooth).reshape(count,64)
    turns -= turns.mean(axis=1, keepdims=True)
    template = turns.mean(axis=0)
    scale = turns.std() + 1e-10
    features = [template.std()/scale, (turns-template).std()/scale,
                np.diff(turns,axis=0).std()/scale,
                turns.std(axis=1).std()/scale]
    # Separate changes in amplitude from changes in phase.
    tones = fft.rfft(turns,axis=1)/32
    for tone in tones[:,1:4].T:
        amplitude = abs(tone)
        level = amplitude.mean()+1e-10
        phase = tone/(amplitude+1e-10)
        features.extend([abs(tone.mean()), amplitude.std()/level,
                         abs(phase.mean()), abs(np.diff(phase)).mean(),
                         abs(np.diff(tone)).mean()/level])
    return features


def main():
    meta, _, base = training_data()
    waves = np.load(ROOT/'train_vibration.npy',mmap_mode='r')
    extra = np.array([consistency(x,rpm) for x,rpm in zip(waves,meta.rpm,strict=True)])
    assert np.isfinite(extra).all()
    for name, features in [('baseline',base),('turns',np.column_stack([base,extra]))]:
        print(name)
        evaluate(meta,features,seed=71)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
