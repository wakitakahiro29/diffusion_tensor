"""Out-of-sample local rank-1 and rank-2 empirical covariance directions."""
import research as r
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
Y,date=r.Y,r.date
idx=np.arange(len(Y)-1)
train=idx[date[idx+1]<np.datetime64('2019-01-01')]
test=idx[date[idx]>=np.datetime64('2019-01-01')]
inc=Y[1:]-Y[:-1]
D=cdist(Y[test],Y[train],'sqeuclidean')
order=np.argsort(D,axis=1)[:,:200]
rows=[]
for N in [25,50,100,200]:
    q=order[:,:N];d=np.take_along_axis(D,q,1);w=np.exp(-.5*d/np.maximum(d[:,[-1]]*.65**2,1e-14))
    for j,i in enumerate(test):
        ids=train[q[j]]
        # OOS: conditional covariance eigenvectors only trained on 2012–2018.
        cov=(inc[ids].T*w[j])@inc[ids]
        ev,V=np.linalg.eigh(cov)
        vec=inc[i];norm=vec@vec;score=V[:,-2:].T@vec
        rows.append({'date':str(date[i]),'n':N,'atm60':r.IV[i,4],'rms_distance':np.sqrt((w[j]@d[j])/w[j].sum()),'trace':norm,'rank1_resid':max(0,norm-score[1]**2),'rank2_resid':max(0,norm-(score**2).sum())})
df=pd.DataFrame(rows);df.to_csv(r.P/'oos_empirical_field.csv',index=False)
for N in [25,50,100,200]:
    f=df[df.n==N];d=pd.to_datetime(f.date)
    for label,mask in [('2019',f.date<'2019-12-31'),('2019–20',d.dt.year>=2019),('distance ≤ 2 pp',f.rms_distance<=2)]:
        a=f[mask];n=a.trace.sum()
        print(N,label,len(a),'meddist',a.rms_distance.median(),'r1',100*a.rank1_resid.sum()/n,'r2',100*a.rank2_resid.sum()/n)
