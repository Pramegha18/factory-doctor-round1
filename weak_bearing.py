import numpy as np
import pandas as pd
from scipy import fft, ndimage
from improve import ROOT


def measure(x, speed, bearing):
    # Suppress isolated strong tones before looking for broad ringing.
    raw = fft.rfft(x*np.hanning(2048))
    power = abs(raw[:,400:1000])**2
    power /= np.median(power,axis=1,keepdims=True)+1e-12
    power = np.minimum(power,9)
    cols = []
    for width in (40,100,200):
        smooth = ndimage.uniform_filter1d(power,width,axis=1)[:,width//2:-width//2]
        cols.extend([smooth.max(1),smooth.std(1)])

    # Combine several weak peaks at a common repetition rate. A small
    # frequency search allows bearing slip and tachometer error.
    raw = fft.rfft(x)
    raw[:,:350] = 0
    raw[:,1001:] = 0
    envelope = abs(fft.ifft(raw,n=2048))**2
    envelope -= envelope.mean(1,keepdims=True)
    spec = abs(fft.rfft(envelope*np.hanning(2048),n=4096))
    floor = ndimage.uniform_filter1d(spec,101,axis=1)
    strength = np.log1p((spec/(floor+1e-12))**2)
    row = np.arange(len(x))[:,None]
    scores = []
    for order in (bearing.bpfo_order,bearing.bpfi_order,2*bearing.bsf_order):
        hz = speed*order.to_numpy()
        grid = hz[:,None]*np.linspace(.97,1.03,61)
        total = np.zeros_like(grid)
        for k in range(1,7):
            idx = np.rint(2*k*grid).astype(int).clip(0,2048)
            total += np.where(k*grid<570,strength[row,idx]-.75,0)/np.sqrt(k)
        scores.append(total.max(1))
    cols.extend(scores)
    cols.append(np.max(scores,axis=0))
    return np.column_stack(cols)


def features(meta, split="train"):
    waves = np.load(ROOT/f'{split}_vibration.npy',mmap_mode='r')
    bearings = pd.read_csv(ROOT/'bearings.csv',index_col='bearing_model')
    blocks = []
    for start in range(0,len(meta),128):
        rows = slice(start,start+128)
        batch = meta.iloc[rows]
        blocks.append(measure(waves[rows].astype(float),batch.rpm.to_numpy()/60,
                              bearings.loc[batch.bearing_model]))
    return np.vstack(blocks)
