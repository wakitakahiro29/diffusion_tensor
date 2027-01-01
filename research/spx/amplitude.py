"""Train-only local market Mode 1 + amplitude calibration, holdout 2019/20."""
import research as r
import numpy as np, pandas as pd, json, time
from scipy.spatial.distance import cdist
from scipy.optimize import minimize, minimize_scalar
P=r.P
X=r.Y;dates=r.date; n=len(dates)-1
D=X[1:]-X[:-1];dt=(dates[1:]-dates[:-1]).astype(float)/365
atm=r.IV[:-1,4]
train=np.flatnonzero(dates[1:]<np.datetime64('2019-01-01'))
idx=np.arange(n);train_mask=np.isin(idx,train);test=~train_mask
# Explicitly exclude cross-year interval from holdout / train.
test=dates[:-1]>=np.datetime64('2019-01-01')
train_sample=np.flatnonzero(dates<np.datetime64('2019-01-01'))[::5]
q=np.empty(n);E=np.empty_like(D);radius=np.empty(n);local_lam=np.empty(n);local_obs=np.empty(n)
dist=cdist(X[:-1],X[train],'sqeuclidean')
for i in range(n):
    # Leave ±10 sessions out from reference direction estimation.
    dist[i,np.abs(train-i)<=10]=np.inf
    j=np.argsort(dist[i])[:100];d=dist[i,j];ix=train[j]
    w=np.exp(-d/np.maximum(2*(.65**2)*d[-1],1e-14))
    C=(D[ix].T*w)@D[ix]/(w@dt[ix]);e,V=np.linalg.eigh(C)
    E[i]=V[:,-1];q[i]=(D[i]@E[i])**2
    radius[i]=np.sqrt(w@d/w.sum());local_lam[i]=e[-1]
    local_obs[i]=e[-1]/e.sum()
z=np.log(atm/20.)
def model(p):
    v,F,g=r.model_curve(p)
    pred,_,vs=r.project(X,(v,F,g));j=np.clip(np.searchsorted(v,vs)-1,0,len(v)-2);a=(vs-v[j])/(v[j+1]-v[j]);gr=g[j]+a[:,None]*(g[j+1]-g[j])
    B=(gr*r.ROOT*p[2]*np.sqrt(vs[:,None]))[:-1]
    a1=(B*E).sum(1)**2
    return pred,B,np.maximum(a1*dt,1e-10)
def ql(a,ix):
    return np.mean(np.log(a[ix])+q[ix]/a[ix])
def rmse(pred,ix):
    return np.sqrt(np.mean(np.sum((pred[ix]-X[ix])**2,1)))
pr=json.load(open(P/'parameters.json'));p0=np.array(pr['static']);pred0,B0,a0=model(p0)
base_ql=ql(a0,train);base_mse=rmse(pred0,train_sample)**2
# Constant scaler, and power-law scalar correction, not literal Heston pricing models.
def power_fit(beta):
    log_s=np.log(np.mean(q[train]/a0[train]*np.exp(-beta*z[train])))
    sc=np.exp(log_s+beta*z)
    return ql(a0*sc,train),float(np.exp(log_s)),sc
_,sconst,const=power_fit(0)
bf=minimize_scalar(lambda beta:power_fit(beta)[0],bounds=(-6,8),method='bounded')
_,s0,power=power_fit(bf.x)
print('correction constant s',sconst,'power s0,beta',s0,bf.x,flush=True)
# True Heston fit: xi only, all other static params held fixed.
def xi_obj(xi):
    p=p0.copy();p[2]=xi
    try:return ql(model(p)[2],train)
    except (ValueError,FloatingPointError):return 1e10
fit_x=minimize_scalar(xi_obj,bounds=(.04,1.10),method='bounded',options={'xatol':.001})
p_x=p0.copy();p_x[2]=fit_x.x
print('xi-only parameters',p_x, 'dynamicQLdelta',fit_x.fun-base_ql,flush=True)
# True Heston joint calibration. Fixed weights chosen ex ante, based on TRAIN objective only.
# Division by static fit MSE makes the fitting terms dimensionless.
bounds=[(.15,8),(.07,.45),(.04,1.1),(-.98,.3)]
def obj(p,weight):
    try:
        pred,b,a=model(p)
        return rmse(pred,train_sample)**2/base_mse + weight*(ql(a,train)-base_ql)
    except (ValueError,FloatingPointError):return 1e10
params={'Heston original default':np.array(pr['default']),'Heston static':p0,'Heston xi-only':p_x}
for weight in [2.,8.]:
    t=time.time()
    out=[]
    # Two starts; report local numerical opt only.
    for start in [p0,p_x]:
        res=minimize(obj,start,args=(weight,),method='Powell',bounds=bounds,options={'maxiter':22,'xtol':.004,'ftol':.0007})
        out.append(res);print('joint fit',weight,'params',res.x,'loss',res.fun,'seconds',round(time.time()-t,1),flush=True)
    params['Heston joint '+str(int(weight))]=min(out,key=lambda x:x.fun).x
# Model-independent power-law direct fit (simple nonparametric benchmark) of projected instantaneous variance.
def simple_fit(beta):
    zz=np.exp(beta*z)*dt
    s=np.mean(q[train]/zz[train])
    a=s*zz
    return ql(a,train),s,a
sf=minimize_scalar(lambda b:simple_fit(b)[0],bounds=(-6,10),method='bounded')
_,svcoef,a_simple=simple_fit(sf.x)
print('empirical direct annual variance @20',svcoef,'beta',sf.x,flush=True)
models={}
for name,p in params.items():models[name]=model(p)
models['Static × constant']=(pred0,B0*np.sqrt(const[:,None]),a0*const)
models['Static × state power']=(pred0,B0*np.sqrt(power[:,None]),a0*power)
models['Direct empirical power']=(None,None,a_simple)
# Evaluation with common train-projected target: ratio of annualized variance is sum pred / sum observed.
periods={'Train 2012–18':train,'2019':np.flatnonzero((dates[:-1]>=np.datetime64('2019-01-01'))&(dates[1:]<np.datetime64('2020-01-01'))),'2020':np.flatnonzero(dates[:-1]>=np.datetime64('2020-01-01')),'2019–20':np.flatnonzero(test)}
rows=[]
for period,ix in periods.items():
    C=D[ix].T@D[ix]/dt[ix].sum();e,V=np.linalg.eigh(C)
    for name,(pred,B,a) in models.items():
        exact_ratio=None;cos=None
        if B is not None:
            M=(B[ix].T*dt[ix])@B[ix]/dt[ix].sum()
            ev,W=np.linalg.eigh(M)
            exact_ratio=np.sqrt(ev[-1]/e[-1]);cos=abs(V[:,-1]@W[:,-1])
        rows.append(dict(period=period,model=name,n=len(ix),obs_ann_proj_var=q[ix].sum()/dt[ix].sum(),pred_ann_proj_var=a[ix].sum()/dt[ix].sum(),proj_loading_ratio=np.sqrt(a[ix].sum()/q[ix].sum()),exact_mode1_loading_ratio=exact_ratio,exact_mode1_cosine=cos,qlike_delta_vs_static=ql(a,ix)-ql(a0,ix),iv_fit_rmse=rmse(pred,ix) if pred is not None else None))
df=pd.DataFrame(rows);df.to_csv(P/'amplitude_holdout.csv',index=False)
print(df.round(3).to_string(index=False),flush=True)
bins=[0,12,15,20,25,30,50,100]
brows=[]
for label,ix0 in periods.items():
 for lo,hi in zip(bins[:-1],bins[1:]):
    ix=ix0[(atm[ix0]>=lo)&(atm[ix0]<hi)]
    if not len(ix):continue
    for name,(pred,B,a) in models.items():
        brows.append(dict(period=label,bin_lo=lo,bin_hi=hi,atm_mean=atm[ix].mean(),n=len(ix),distance_rms_median=np.median(radius[ix]),model=name,observed_loading=np.sqrt(q[ix].sum()/dt[ix].sum()),pred_loading=np.sqrt(a[ix].sum()/dt[ix].sum()),loading_ratio=np.sqrt(a[ix].sum()/q[ix].sum()),qlike_delta_vs_static=ql(a,ix)-ql(a0,ix)))
bfdf=pd.DataFrame(brows);bfdf.to_csv(P/'amplitude_state_bins.csv',index=False)
print('BINS',bfdf[(bfdf.period.isin(['Train 2012–18','2019–20'])) & (bfdf.model.isin(['Heston static','Static × state power','Heston joint 2','Heston joint 8']))].round(3).to_string(index=False),flush=True)
# Save daily predictions and common targets for full reproducibility.
daily=pd.DataFrame({'date':dates[:-1].astype(str),'dt_year':dt,'atm60_pct':atm,'market_mode1_increment_sq':q,'training_neighbors_rms_pp':radius,'train':train_mask,'test':test,'local_train_mode1_lambda_annual':local_lam})
for name,(pred,B,a) in models.items():daily[name]=a
daily.to_csv(P/'amplitude_daily.csv',index=False)
json.dump({'parameter_order':['kappa','sqrt_theta','xi','rho'],'parameters':{k:v.tolist() for k,v in params.items()},'constant_variance_scale':float(sconst),'state_power_scale_at_atm20':float(s0),'state_power_exponent':float(bf.x),'direct_empirical_variance_at_atm20':float(svcoef),'direct_empirical_power_exponent':float(sf.x),'train_atm_range':[float(atm[train].min()),float(atm[train].max())]},open(P/'amplitude_params.json','w'),indent=2)
