import numpy as np
import pandas as pd
from scipy import fft, ndimage
from improve import ROOT


def measure(x, hz):
    raw = fft.rfft(x)
    row = np.arange(len(x))[:,None,None]
    grid = hz[:,:,None]*np.linspace(.97,1.03,41)
    idx = np.rint(grid).astype(int)
    evidence = []
    for low,high in [(350,650),(475,775),(600,900),(715,1015),(400,900)]:
        # Positive frequencies alone produce a complex analytic signal.
        band = np.zeros_like(raw)
        band[:,low:high] = raw[:,low:high]
        power = abs(fft.ifft(band,n=2048))**2
        halves = []
        for segment in np.split(power,2,axis=1):
            centered = segment-segment.mean(1,keepdims=True)
            s = abs(fft.rfft(centered*np.hanning(1024),n=2048))
            floor = ndimage.uniform_filter1d(s,61,axis=1)
            halves.append((s/(floor+1e-12))[row,idx])
        # Require the same rhythm in both halves and enough bandwidth
        # for modulation at that frequency.
        shared = np.minimum(*halves)
        shared[grid > high-low-25] = 0
        evidence.append(shared)
    scores = np.stack(evidence)
    strongest = scores.max(axis=(0,3))
    consensus = scores.mean(axis=0).max(axis=2)
    return np.column_stack([strongest,consensus,strongest.max(1),consensus.max(1)])


def bands(meta,split="train"):
    waves = np.load(ROOT/f"{split}_vibration.npy",mmap_mode="r")
    b = pd.read_csv(ROOT/"bearings.csv",index_col="bearing_model").loc[meta.bearing_model]
    hz = np.column_stack([b.bpfo_order,b.bpfi_order,2*b.bsf_order])*meta.rpm.to_numpy()[:,None]/60
    return np.vstack([measure(waves[j:j+128].astype(float),hz[j:j+128])
                      for j in range(0,len(meta),128)])
