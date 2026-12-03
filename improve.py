from pathlib import Path
import numpy as np
import pandas as pd
from scipy import fft, signal, stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent


def spectrum(x):
    return abs(fft.rfft((x-x.mean(1, keepdims=True))*np.hanning(2048), n=8192))


def peak(s, hz, tolerance=.006):
    centers = np.rint(hz*4).astype(int)
    radius = np.ceil(4*(.5+tolerance*hz)).astype(int)
    offsets = np.arange(-radius.max(), radius.max()+1)
    bins = centers[:, None]+offsets
    values = np.take_along_axis(s, bins.clip(0,4096), axis=1)
    values[abs(offsets)>radius[:, None]] = 0
    return values.max(1)


def measurements(x, meta, bearings):
    speed = meta.rpm.to_numpy()/60
    s = spectrum(x)
    noise = np.median(s[:, 200:1600:4], axis=1)+1e-8
    rms = x.std(1)
    cols = [rms, stats.skew(x,axis=1), stats.kurtosis(x,axis=1),
            x.max(1)/rms, x.min(1)/rms, noise]
    harmonics = np.stack([peak(s,k*speed) for k in range(1,11)])
    cols.extend(harmonics)
    cols.extend(harmonics/noise)
    cols.extend(harmonics[1:4]/(harmonics[0]+1e-8))
    cols.extend(np.sort(harmonics[3:],axis=0)[-4:]/noise)
    for k in (.5,1.5,2.5):
        cols.append(peak(s,k*speed)/noise)
    for hum in (50,100):
        cols.extend([s[:,4*hum]/noise, abs(speed-hum), abs(2*speed-hum)])

    # The high-frequency envelope reveals repeating bearing impacts.
    raw = fft.rfft(x)
    raw[:, :400] = 0
    raw[:, 1001:] = 0
    high = fft.irfft(raw)
    env = abs(signal.hilbert(high,axis=1))
    e = spectrum(env)
    e /= np.median(e[:,40:1400:4],axis=1,keepdims=True)+1e-8
    cols.extend([high.std(1), stats.kurtosis(high,axis=1), env.max(1)/env.mean(1),
                 e[:,40:1400].max(1), peak(e,speed)])
    b = bearings.loc[meta.bearing_model]
    faults = []
    for order in (b.bpfo_order,b.bpfi_order,2*b.bsf_order):
        hz = order.to_numpy()*speed
        faults.append(peak(e,hz,.025))
        cols.append(peak(e,2*hz,.025))
    cols.extend(faults)
    cols.append(np.max(faults,axis=0))
    # Compare the once-per-turn tone across four short windows.
    t = np.arange(2048)/2048
    tone = x*np.exp(-2j*np.pi*speed[:,None]*t)
    z = (tone.reshape(-1,4,512)*np.hanning(512)).sum(2)
    phase_steps = np.angle(z[:,1:]*z[:,:-1].conj())
    cols.extend([abs(z).std(1)/noise, phase_steps.std(1),
                 abs(z).mean(1)/noise, harmonics[0]/meta.load_pct.to_numpy()])
    # Localized ringing creates a hump or repeated peaks above the noise.
    bands = s[:,1600:4000:4].reshape(-1,12,50)
    floor = np.median(bands,axis=2)
    cols.extend([floor.max(1)/floor.min(1), floor.std(1)/floor.mean(1),
                 floor.mean(1)/noise, harmonics[0]/floor.mean(1)])
    strongest = np.sort(bands.reshape(len(x),-1),axis=1)
    for rank in (1,5,15,40):
        cols.append(strongest[:,-rank]/floor.mean(1))
    # Repeated impacts also produce correlations at the knock period.
    ac = fft.irfft(abs(raw)**2)
    ac /= ac[:, :1].copy()+1e-12
    cols.extend([abs(ac[:,5:100]).max(1),ac[:,5:100].std(1)])
    for order in (b.bpfo_order,b.bpfi_order,2*b.bsf_order):
        lag = np.rint(2048/(order.to_numpy()*speed)).astype(int)
        cols.append(abs(np.take_along_axis(ac,lag[:,None]+np.arange(-2,3),axis=1)).max(1))
    return np.column_stack(cols)


def load(split):
    print('Extracting',split)
    meta = pd.read_csv(ROOT/f'{split}_machines.csv')
    bearings = pd.read_csv(ROOT/'bearings.csv',index_col='bearing_model')
    waves = np.load(ROOT/f'{split}_vibration.npy',mmap_mode='r')
    blocks = []
    for start in range(0,len(meta),256):
        rows = slice(start,start+256)
        blocks.append(measurements(waves[rows].astype('float32'),meta.iloc[rows],bearings))
    details = pd.get_dummies(meta.drop(columns=['id','label'],errors='ignore'),dtype=float)
    return meta,np.vstack(blocks),details


def main():
    train, features, details = load('train')
    X = np.column_stack([features,details])
    y = train.label.to_numpy()
    model = HistGradientBoostingClassifier(max_iter=130,max_leaf_nodes=15,
                l2_regularization=3,early_stopping=False,random_state=0)
    for seed in (42,43):
        a,b = train_test_split(np.arange(len(y)),stratify=y,test_size=.2,random_state=seed)
        pred = model.fit(X[a],y[a]).predict(X[b])
        print(seed,classification_report(y[b],pred,digits=4))
        print(confusion_matrix(y[b],pred,labels=model.classes_))
    test, features, other = load('test')
    Xt = np.column_stack([features,other.reindex(columns=details.columns,fill_value=0)])
    pred = model.fit(X,y).predict(Xt)
    assert test.id.is_unique and len(pred)==10000 and set(pred)<=set(y)
    pd.DataFrame(dict(id=test.id,label=pred)).to_csv(ROOT/'submission_improved.csv',index=False)


if __name__ == '__main__':
    with threadpool_limits(limits=6):
        main()
