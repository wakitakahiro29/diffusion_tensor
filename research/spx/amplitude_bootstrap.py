"""Descriptive 20-session circular block bootstrap, fixed directions and baseline."""
import numpy as np,pandas as pd,json
from scipy.optimize import brentq
from pathlib import Path
P=Path(__file__).resolve().parent
d=pd.read_csv(P/'amplitude_daily.csv');q=d.market_mode1_increment_sq.to_numpy();a0=d['Heston static'].to_numpy();power=d['Static × state power'].to_numpy()/a0;z=np.log(d.atm60_pct.to_numpy()/20)
train=np.flatnonzero(d.train.to_numpy());rng=np.random.default_rng(20270101);block=20;n=len(train)
starts=rng.integers(0,n,(1000,int(np.ceil(n/block))));idx=((starts[:,:,None]+np.arange(block)[None,None,:])%n).reshape(1000,-1)[:,:n]
zz=z[train];rr=q[train]/a0[train];out=[]
for i in idx:
    u=zz[i];v=rr[i]
    def grad(b):
        w=v*np.exp(-b*u);return u.mean()-w@u/w.sum()
    b=brentq(grad,-6,8) if grad(-6)*grad(8)<0 else (-6 if grad(-6)>0 else 8)
    out.append([np.mean(v*np.exp(-b*u)),b])
results={'power_scale_at_atm20_and_beta_quantiles':np.quantile(out,[.025,.5,.975],axis=0).tolist()}
for label,ii in [('2019',np.flatnonzero((d.date>='2019-01-01')&(d.date<'2019-12-31'))),('2020',np.flatnonzero(d.date>='2020-01-01'))]:
    n=len(ii);starts=rng.integers(0,n,(2000,int(np.ceil(n/block))));ids=((starts[:,:,None]+np.arange(block)[None,None,:])%n).reshape(2000,-1)[:,:n]
    diff=np.log(power[ii])+q[ii]/a0[ii]*(1/power[ii]-1)
    results[label+'_power_qlike_delta_quantiles']=np.quantile(diff[ids].mean(1),[.025,.5,.975]).tolist()
json.dump(results,open(P/'amplitude_bootstrap.json','w'),indent=2);print(results)
