"""Rough Bergomi snapshot-profiling amplitude comparison."""
import rough_bergomi as b, research as r, numpy as np,pandas as pd,time,json
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
P=r.P;X=r.Y;dates=r.date;D=X[1:]-X[:-1];dt=(dates[1:]-dates[:-1]).astype(float)/365;n=len(D)
train=np.flatnonzero(dates[1:]<np.datetime64('2019-01-01'));train_sample=np.flatnonzero(dates<np.datetime64('2019-01-01'))[::5];E=np.zeros_like(D);q=np.zeros(n)
DS=cdist(X[:-1],X[train],'sqeuclidean')
for i in range(n):
    DS[i,np.abs(train-i)<=10]=np.inf
    j=np.argsort(DS[i])[:100];d=DS[i,j];ix=train[j];w=np.exp(-d/np.maximum(2*.65**2*d[-1],1e-14));C=(D[ix].T*w)@D[ix]/(w@dt[ix]);ev,V=np.linalg.eigh(C);E[i]=V[:,-1];q[i]=(D[i]@E[i])**2
a=pd.read_csv(P/'amplitude_daily.csv');a0=a['Heston static'].to_numpy()
assert np.allclose(q,a.market_mode1_increment_sq)
def ql(a,ix):return np.mean(np.log(a[ix])+q[ix]/a[ix])
def mse(pred,ix):return np.mean(((pred[ix]-X[ix])**2).sum(1))
# Heston reference for scaling same train objective.
pH=np.array(json.load(open(P/'parameters.json'))['static']);pHpred,_,_=r.project(X,r.model_curve(pH));mse0=mse(pHpred,train_sample);ql0=ql(a0,train)
bounds=[(.035,.45),(.09,.44),(.30,4.5),(-.97,-.20),(np.log(.001),np.log(1.0))]
# Common-random-number coarse MC optimization then higher fidelity re-evaluation.
coarse=b.Engine(power=8,stepdays=5,nstate=45,seed=74211)
def eval_(eng,p):
 pred,B,vs=b.project(eng,np.array(p));av=np.maximum((B[:-1]*E).sum(1)**2*dt,1e-10);return pred,B,vs,av
def goal(p,eng,weight):
 try:
  pred,B,vs,av=eval_(eng,p)
  return mse(pred,train_sample)/mse0+weight*(ql(av,train)-ql0)
 except (ValueError,FloatingPointError,OverflowError):return 1e8
p0=np.array([.10,.23,1.9,-.75,np.log(.04)])
out={}
for nm,weight,start,nfev in [('static',0,p0,190),('joint',2,None,220)]:
 if start is None:start=out['static']
 t=time.time();it=minimize(goal,start,args=(coarse,weight),method='Powell',bounds=bounds,options={'maxfev':nfev,'xtol':.015,'ftol':.003})
 out[nm]=it.x
 print(nm,'coarse',it.x,it.fun,'nfev',it.nfev,'s',time.time()-t,flush=True)
# Refinement at finer discretization and 2x path count, using bounded local coordinate search.
fine=b.Engine(power=9,stepdays=2.5,nstate=61,seed=74211)
for nm,weight in [('static',0),('joint',2)]:
 start=out[nm];t=time.time()
 # Coordinate-search around coarse result, compare candidate objectives with same QMC paths.
 step=np.array([.04,.015,.25,.06,.40]);x0=start.copy();best=goal(x0,fine,weight)
 for j in range(2):
  for k in range(5):
   opts=[]
   for sign in [-1,1]:
    z=x0.copy();z[k]=np.clip(z[k]+sign*step[k],*bounds[k]);opts.append((goal(z,fine,weight),z))
   val,z=min(opts,key=lambda x:x[0])
   if val<best:x0=z;best=val
  step*=.5
 out[nm]=x0;print(nm,'refined',x0,best,'s',time.time()-t,flush=True)
json.dump({k:v.tolist() for k,v in out.items()},open(P/'rough_bergomi_params.json','w'),indent=2)
# Higher-resolution, independent scramble/pricing validation incl finer time steps.
eng=b.Engine(power=11,stepdays=1.25,nstate=101,seed=7365)
periods={'train':train,'2019':np.flatnonzero((dates[:-1]>=np.datetime64('2019-01-01'))&(dates[1:]<np.datetime64('2020-01-01'))),'2020':np.flatnonzero(dates[:-1]>=np.datetime64('2020-01-01')),'2019–20':np.flatnonzero(dates[:-1]>=np.datetime64('2019-01-01'))}
models={};rows=[]
for name,p in out.items():
 t=time.time();pred,B,vs,av=eval_(eng,p);models[name]=(pred,B,vs,av);print(name,'high res seconds',time.time()-t,'v states',np.quantile(vs,[0,.5,1]),flush=True)
 for label,ix in periods.items():
  O=D[ix].T@D[ix]/dt[ix].sum();M=(B[ix].T*dt[ix])@B[ix]/dt[ix].sum()
  e,V=np.linalg.eigh(O);f,W=np.linalg.eigh(M)
  proj=np.sqrt(av[ix].sum()/q[ix].sum())
  rate=(av[ix].sum()/dt[ix].sum())**.5
  rms=np.sqrt(mse(pred,ix))
  rows.append(dict(model='Rough Bergomi '+name,period=label,n=len(ix),proj_ratio=proj,exact_ratio=np.sqrt(f[-1]/e[-1]),cos=abs(V[:,-1]@W[:,-1]),obs_mode2_share=e[-2]/e.sum(),model_mode2_share=max(0,f[-2])/f.sum(),qlike_delta=ql(av,ix)-ql(a0,ix),static_rmse=rms,obs_load=np.sqrt(q[ix].sum()/dt[ix].sum()),pred_load=rate))
df=pd.DataFrame(rows);df.to_csv(P/'rough_bergomi_holdout.csv',index=False);print(df.round(5).to_string(index=False),flush=True)
# Recheck numerical stability for both model choices with different scramble and time step.
check=b.Engine(power=11,stepdays=2.5,nstate=101,seed=8472)
for nm,p in out.items():
 pred,B,vs,av=eval_(check,p)
 print('numerical check',nm,[(label,round(np.sqrt(av[ix].sum()/q[ix].sum()),4),round(np.sqrt(mse(pred,ix)),4)) for label,ix in periods.items()],flush=True)
# Training/test observed and model annualized projected loading by ATM regime.
bins=[0,12,15,20,25,30,50,100];atm=r.IV[:-1,4];rows=[]
for label,ix0 in periods.items():
 for lo,hi in zip(bins[:-1],bins[1:]):
  ix=ix0[(atm[ix0]>=lo)&(atm[ix0]<hi)]
  if not len(ix):continue
  outrow=dict(period=label,lo=lo,hi=hi,n=len(ix),atm_mean=atm[ix].mean(),observed=np.sqrt(q[ix].sum()/dt[ix].sum()),heston=np.sqrt(a0[ix].sum()/dt[ix].sum()))
  for nm,(_,_,_,av) in models.items():outrow['rough_bergomi_'+nm]=np.sqrt(av[ix].sum()/dt[ix].sum())
  rows.append(outrow)
bins=pd.DataFrame(rows);bins.to_csv(P/'rough_bergomi_state_bins.csv',index=False);print('BINS',bins.round(3).to_string(index=False),flush=True)
# Save full predictions for paired analysis.
daily=pd.DataFrame({'date':dates[:-1].astype(str),'atm60_pct':atm,'dt':dt,'q':q,'heston':a0})
for nm,(_,_,vs,av) in models.items():daily['rough_bergomi_'+nm]=av;daily['spotvar_'+nm]=vs[:-1]
daily.to_csv(P/'rough_bergomi_daily.csv',index=False)
