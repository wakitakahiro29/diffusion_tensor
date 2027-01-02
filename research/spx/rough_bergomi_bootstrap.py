"""Paired static-model QLIKE difference with descriptive circular-block intervals."""
import research as r, pandas as pd, numpy as np, json
a=pd.read_csv(r.P/'bergomi_daily.csv');b=pd.read_csv(r.P/'rough_bergomi_daily.csv')
assert (a.date==b.date).all() and np.allclose(a.q,b.q)
rng=np.random.default_rng(20270102);out={}
for year,ix in [('2019',np.flatnonzero((b.date>='2019-01-01')&(b.date<'2019-12-31'))),('2020',np.flatnonzero(b.date>='2020-01-01')),('2019–20',np.flatnonzero(b.date>='2019-01-01'))]:
    n=len(ix);ids=((rng.integers(0,n,(2000,int(np.ceil(n/20))))[:,:,None]+np.arange(20)[None,None,:])%n).reshape(2000,-1)[:,:n]
    q=b.q.to_numpy()[ix];p=b.rough_bergomi_static.to_numpy()[ix];p0=a.bergomi_static.to_numpy()[ix]
    diff=np.log(p/p0)+q*(1/p-1/p0)
    out[year]={'n':n,'mean_qlike_delta_rough_minus_bergomi':float(diff.mean()),'20_session_circular_block_bootstrap_descriptive_quantiles':np.quantile(diff[ids].mean(1),[.025,.5,.975]).tolist()}
print(json.dumps(out,indent=2));json.dump(out,open(r.P/'rough_bergomi_bootstrap.json','w'),indent=2)
