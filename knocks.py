import numpy as np
import pandas as pd
from scipy import fft, ndimage
from threadpoolctl import threadpool_limits
from groups import ROOT, original, relative_tones, evaluate


def knocks(x, speed, bearing):
    # Look for a series of regularly spaced peaks around bearing resonance.
    s = abs(fft.rfft(x*np.hanning(2048), n=4096))
    floor = np.median(s[:,900:1900], axis=1, keepdims=True)
    strength = np.log1p((s/(floor+1e-9))**2)
    strength[:, :700] = 0
    strength[:, 2000:] = 0
    strength = ndimage.maximum_filter1d(strength,5,axis=1)
    row = np.arange(len(x))[:,None]
    features = []
    for order in (bearing.bpfo_order,bearing.bpfi_order,2*bearing.bsf_order):
        hz = order.to_numpy()*speed
        # Allow for speed error and bearing slip, keeping all peaks aligned.
        fundamental = hz[:,None]*np.linspace(.96,1.04,81)
        total = np.zeros_like(fundamental)
        maximum = np.zeros_like(total)
        for k in range(1,int(1000/fundamental.min())+1):
            bins = np.rint(2*k*fundamental).astype(int).clip(0,2048)
            value = strength[row,bins]
            total += value
            maximum = np.maximum(maximum,value)
        total -= maximum  # A single isolated machine tone is weak evidence.
        features.append((total.max(1)-np.median(total,axis=1))*np.sqrt(hz))

    # Persistent high-frequency energy across windows separates repeated
    # knocks from a single transient. Compare resonance with adjacent bands.
    windows = x.reshape(-1,8,256)*np.hanning(256)
    power = abs(fft.rfft(windows))[:,:,48:128]**2
    for width in (5,10,20):
        bands = power.reshape(len(x),8,-1,width).mean(3)
        bands /= np.median(bands,axis=(1,2),keepdims=True)+1e-12
        for q in (.2,.5,.9):
            level = np.quantile(bands,q,axis=1)
            features.extend([level.max(1),level.std(1)])
    return np.column_stack(features)


def training_data():
    meta,X,_ = original("train")
    X = relative_tones(meta,X,"train")
    waves = np.load(ROOT/"train_vibration.npy",mmap_mode="r")
    bearings = pd.read_csv(ROOT/"bearings.csv",index_col="bearing_model")
    blocks = []
    for start in range(0,len(meta),128):
        rows = slice(start,start+128)
        batch = meta.iloc[rows]
        blocks.append(knocks(waves[rows].astype("float32"),batch.rpm.to_numpy()/60,
                             bearings.loc[batch.bearing_model]))
    return meta, X, np.column_stack([X,np.vstack(blocks)])


def main():
    meta, X, augmented = training_data()
    for name,data in [("current",X),("knocks",augmented)]:
        print(name)
        evaluate(meta,data,seed=71)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
