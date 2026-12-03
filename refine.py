import numpy as np
import pandas as pd
from scipy import fft
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from improve import ROOT, load, peak, spectrum


def extra(x, speed, bearing):
    # Center phase at mid-record so frequency rounding has little effect.
    z = fft.rfft(x*np.hanning(2048), n=8192)
    row = np.arange(len(x))
    cols = []
    tones = []
    for k in range(1, 9):
        center = np.rint(4*k*speed).astype(int)
        bins = center[:, None] + np.arange(-12, 13)
        strength = abs(z[row[:, None], bins])
        strength[abs(bins-center[:, None]) > (3+.006*center[:, None])] = 0
        idx = bins[row, strength.argmax(1)]
        tone = z[row, idx]*np.exp(1j*np.pi*idx/4)
        tones.append(tone)
        if k <= 3:
            # Measure peak width and nearby sidebands.
            for offset in (4, 9, 16):
                wings = abs(z[row, idx-offset])+abs(z[row, idx+offset])
                cols.append(wings/(abs(tone)+1e-8))
        if k > 1:
            phase = np.angle(tone)-k*np.angle(tones[0])
            cols.extend([np.sin(phase), np.cos(phase)])
    amps = abs(np.array(tones))
    cols.extend([amps[0]/(amps[2:].max(0)+1e-8),
                 amps[0]/(amps[1:].sum(0)+1e-8)])

    # Search several ringing bands for periodic modulation of signal power.
    raw = fft.rfft(x)
    orders = [bearing.bpfo_order, bearing.bpfi_order, 2*bearing.bsf_order]
    evidence = []
    for low, high in ((350,750),(550,950),(650,1024),(350,1024)):
        band = np.zeros_like(raw)
        band[:,low:high] = raw[:,low:high]
        power = abs(fft.ifft(band,n=2048))**2
        e = spectrum(power)
        scores = []
        for order in orders:
            hz = speed*order.to_numpy()
            bins = np.rint(4*hz).astype(int)[:,None]+np.arange(-120,121,4)
            background = np.median(e[row[:,None],bins.clip(4,4096)],axis=1)
            scores.append(peak(e,hz,.02)/(background+1e-10))
        evidence.append(scores)
        cols.extend([np.max(scores,axis=0),power.std(1)/power.mean(1)])
    cols.extend(np.max(evidence,axis=0))
    return np.column_stack(cols)


def data(split, columns=None):
    meta, base, details = load(split)
    if columns is not None:
        details = details.reindex(columns=columns,fill_value=0)
    bearings = pd.read_csv(ROOT/'bearings.csv',index_col='bearing_model')
    waves = np.load(ROOT/f'{split}_vibration.npy',mmap_mode='r')
    blocks = []
    for start in range(0,len(meta),128):
        rows = slice(start,start+128)
        batch = meta.iloc[rows]
        blocks.append(extra(waves[rows].astype('float32'),batch.rpm.to_numpy()/60,
                            bearings.loc[batch.bearing_model]))
    return meta,np.column_stack([base,details,np.vstack(blocks)]),details.columns


def fit(model, X, y, robust):
    if not robust:
        return model.fit(X,y)
    pilot = HistGradientBoostingClassifier(max_iter=35,max_leaf_nodes=9,
        l2_regularization=3,early_stopping=False,random_state=0)
    p = pilot.fit(X,y).predict_proba(X)
    given = p[np.arange(len(y)),np.searchsorted(pilot.classes_,y)]
    weights = np.clip(given/.08,.05,1)
    return model.fit(X,y,sample_weight=weights)


def original(split, columns=None):
    meta,base,details = load(split)
    if columns is not None:
        details = details.reindex(columns=columns,fill_value=0)
    return meta,np.column_stack([base,details]),details.columns


def main(robust=True):
    extract = original if robust else data
    meta,X,columns = extract('train')
    y = meta.label.to_numpy()
    folds = StratifiedKFold(5,shuffle=True,random_state=42)
    best = 0.969687806796
    winner = None
    for leaves,iterations,penalty in [(15,130,3),(7,100,8)]:
        model = HistGradientBoostingClassifier(max_iter=iterations,max_leaf_nodes=leaves,
            l2_regularization=penalty,early_stopping=False,random_state=0)
        pred = np.empty_like(y)
        for i,(a,b) in enumerate(folds.split(X,y),1):
            pred[b] = fit(model,X[a],y[a],robust).predict(X[b])
            print(leaves,i,f1_score(y[b],pred[b],average='macro'))
        score = f1_score(y,pred,average='macro')
        print('Pooled',score,accuracy_score(y,pred),confusion_matrix(y,pred))
        if score > best:
            best,winner = score,model
    if winner is not None:
        test,Xt,_ = extract('test',columns)
        pred = fit(winner,X,y,robust).predict(Xt)
        assert len(test)==10000 and test.id.is_unique and set(pred)<=set(y)
        pd.DataFrame(dict(id=test.id,label=pred)).to_csv(ROOT/'submission_refined.csv',index=False)
        print('Saved submission_refined.csv')


if __name__ == '__main__':
    with threadpool_limits(limits=6):
        main()
