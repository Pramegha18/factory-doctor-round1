import numpy as np
from scipy import fft
from threadpoolctl import threadpool_limits
from groups import evaluate
from improve import ROOT
from knocks import training_data
from turns import consistency


def offsets(x, speed, noise):
    # Tapering suppresses bias from incomplete rotations at the endpoints.
    w = np.hanning(2048)
    dc = x @ w / w.sum()
    cols = [dc, dc/noise, dc/x.std(1), x.mean(1)/noise]
    for size in (512,1024):
        windows = np.lib.stride_tricks.sliding_window_view(x,size,axis=1)[:,::128]
        w = np.hanning(size)
        levels = (windows @ w)/w.sum()/noise[:,None]
        cols.extend([levels.mean(1),levels.std(1),levels.max(1),levels.min(1)])

    # Resolve slowly varying amplitudes and phases over overlapping windows.
    time = np.arange(2048)/2048
    carrier = np.exp(-2j*np.pi*speed[:,None]*time)
    tones = []
    for k in (1,2,3):
        windows = np.lib.stride_tricks.sliding_window_view(x*carrier**k,512,axis=1)
        z = windows[:,::128] @ np.hanning(512)
        tones.append(z)
        cols.extend([abs(z).std(1)/noise,abs(z).mean(1)/noise])
    for k,z in enumerate(tones[1:],2):
        phase = np.angle(z)-k*np.angle(tones[0])
        cols.append(abs(np.exp(1j*phase).mean(1)))
        ratio = abs(z)/(abs(tones[0])+1e-8)
        cols.extend([ratio.mean(1),ratio.std(1)])
    return np.column_stack(cols)


def main():
    meta,_,base = training_data()
    waves = np.load(ROOT/'train_vibration.npy',mmap_mode='r')
    turns = np.array([consistency(x,rpm) for x,rpm in zip(waves,meta.rpm,strict=True)])
    blocks = []
    for start in range(0,len(meta),128):
        rows = slice(start,start+128)
        blocks.append(offsets(waves[rows].astype(float),meta.rpm.to_numpy()[rows]/60,
                              base[rows,5]))
    X = np.column_stack([base,turns,np.vstack(blocks)])
    evaluate(meta,X,seed=71)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
