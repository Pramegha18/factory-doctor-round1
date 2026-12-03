import numpy as np
import pandas as pd
from scipy import fft, ndimage
from improve import ROOT


def measure(x, speed, b):
    raw = fft.rfft(x)
    raw[:,:380] = 0
    raw[:,1001:] = 0
    env = abs(fft.ifft(raw,n=2048))**2
    env -= env.mean(1,keepdims=True)
    s = abs(fft.rfft(env*np.hanning(2048),n=4096))
    s /= ndimage.uniform_filter1d(s,101,axis=1)+1e-12
    s = ndimage.maximum_filter1d(s,3,axis=1)
    row = np.arange(len(x))[:,None]

    def strength(hz):
        bins = np.rint(hz*2).astype(int).clip(0,2048)
        return np.log1p(s[row,bins]**2)

    cage = speed*b.ftf_order.to_numpy()
    cols = [strength(cage[:,None])[:,0]]
    # Ball impacts are modulated by cage speed; inner-race impacts by shaft speed.
    for order,spacing in [(2*b.bsf_order,cage),(b.bpfi_order,speed)]:
        center = (speed*order.to_numpy())[:,None]*np.linspace(.97,1.03,49)
        side = strength(center-spacing[:,None])+strength(center+spacing[:,None])
        cols.extend([side.max(1),(side+strength(center)).max(1)])
    # Estimate broadband ringing after removing narrow tonal outliers.
    power = abs(raw[:,400:1000])**2
    power /= np.median(power,axis=1,keepdims=True)+1e-12
    for cap in (4,20):
        bands = np.minimum(power,cap).reshape(len(x),12,50).mean(2)
        cols.extend([bands.std(1),bands.max(1),np.diff(bands,axis=1).std(1)])
    return np.column_stack(cols)


def features(meta,split="train"):
    waves = np.load(ROOT/f"{split}_vibration.npy",mmap_mode="r")
    bearings = pd.read_csv(ROOT/"bearings.csv",index_col="bearing_model")
    blocks = []
    for start in range(0,len(meta),128):
        rows = slice(start,start+128)
        batch = meta.iloc[rows]
        blocks.append(measure(waves[rows].astype(float),batch.rpm.to_numpy()/60,
                              bearings.loc[batch.bearing_model]))
    return np.vstack(blocks)
