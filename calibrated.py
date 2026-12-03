import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from scipy import fft
from threadpoolctl import threadpool_limits
from improve import ROOT
from refine import original, fit


def measurements(x, meta):
    speed = meta.rpm.to_numpy()/60
    w = np.hanning(2048)
    z = fft.rfft(x*w,n=8192)
    row = np.arange(len(x))
    bins = np.rint(speed*4).astype(int)[:,None]+np.arange(-2,3)
    k = bins[row,abs(z[row[:,None],bins]).argmax(1)]
    a,b,c = [abs(z[row,k+j]) for j in (-1,0,1)]
    delta = .5*(c-a)/np.maximum(2*b-a-c,1e-9)
    rate = np.clip((k+delta)/4,.995*speed,1.005*speed)
    t = (np.arange(2048)-1023.5)/2048
    carrier = np.exp(-2j*np.pi*rate[:,None]*t)
    noise = np.median(abs(z[:,1600:4000:4]),axis=1)+1e-8
    gain = noise/np.where(meta.sensor_mount=='motor_base',1.5,1.)
    cols = [x@w/noise]
    tones = []
    for order in range(1,5):
        basis = carrier**order
        tone = (x*basis)@w
        cols.append(abs(tone)/gain)
        # Solve coupled projections onto the shaft and nearby mains tone.
        # Regularize nearly coincident frequencies.
        for hum in (50,100):
            near = abs(order*rate-hum)<3
            mains = np.exp(-2j*np.pi*hum*t)
            overlap = (basis[near]*mains.conj())@w/w.sum()
            nuisance = x[near]@(w*mains)
            tone[near] = (1.02*tone[near]-overlap*nuisance)/(1.02-abs(overlap)**2)
        tones.append(abs(tone)/gain)
    cols.extend(tones)
    cols.extend([tones[0]/(tones[1]+1)**.35,tones[1]*tones[2],
                 tones[0]/((tones[1]+1)*(tones[2]+1))**.2])

    # Dampened impacts can be asymmetric in time even at low amplitude.
    high = fft.rfft(x)
    high[:,:350] = 0
    h = fft.irfft(high)[:,32:-32]
    h /= h.std(1,keepdims=True)
    for lag in (1,2,3,4,6):
        left,right = h[:,:-lag],h[:,lag:]
        cols.extend([(left**2*right).mean(1),(right**2*left).mean(1)])
    return np.column_stack(cols)


def data(split, columns=None):
    meta,base,columns = original(split,columns)
    waves = np.load(ROOT/f'{split}_vibration.npy',mmap_mode='r')
    blocks = []
    for start in range(0,len(meta),128):
        rows = slice(start,start+128)
        blocks.append(measurements(waves[rows].astype(float),meta.iloc[rows]))
    return meta,np.column_stack([base,np.vstack(blocks)]),columns


def main():
    meta,X,columns = data('train')
    y = meta.label.to_numpy()
    folds = StratifiedKFold(5,shuffle=True,random_state=71)
    best = -1
    for name,settings in [('standard',{}),('regularized',dict(min_samples_leaf=60,max_features=.65))]:
        model = HistGradientBoostingClassifier(max_iter=130,max_leaf_nodes=15,
            l2_regularization=3,early_stopping=False,random_state=0,**settings)
        pred = np.empty_like(y)
        for a,b in folds.split(X,y):
            pred[b] = fit(model,X[a],y[a],True).predict(X[b])
            print(name,f1_score(y[b],pred[b],average='macro'))
        score = f1_score(y,pred,average='macro')
        print(name,'overall',score,(y==pred).mean(),confusion_matrix(y,pred))
        if score > best:
            best,winner = score,model
    test,Xt,_ = data('test',columns)
    labels = fit(winner,X,y,True).predict(Xt)
    result = pd.DataFrame(dict(id=test.id,label=labels))
    assert len(result)==10000 and test.id.is_unique and set(labels)<=set(y)
    path = ROOT/'submission_calibrated.csv'
    result.to_csv(path,index=False)
    pd.testing.assert_frame_equal(pd.read_csv(path),result)
    print('Verified',path.name)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
