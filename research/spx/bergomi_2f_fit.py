"""Matched 1F/2F × exponential/rough holdout study; all tuning uses 2012–18."""
import research as r, bergomi as b, rough_bergomi as rb, bergomi_2f as two
import numpy as np,pandas as pd,json,time
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
P=r.P; X=r.Y; dates=r.date; D=np.diff(X,axis=0);dt=np.diff(dates).astype(float)/365
train=np.flatnonzero(dates[1:]<np.datetime64('2019-01-01'));sample=np.flatnonzero(dates<np.datetime64('2019-01-01'))[::5]
periods={'train':train,'2019':np.flatnonzero((dates[:-1]>=np.datetime64('2019-01-01'))&(dates[1:]<np.datetime64('2020-01-01'))),'2020':np.flatnonzero(dates[:-1]>=np.datetime64('2020-01-01')),'2019–20':np.flatnonzero(dates[:-1]>=np.datetime64('2019-01-01'))}
# Market local reference axes estimated only from train; chronological exclusion +/-10.
E=np.zeros((len(D),45,2));L=np.zeros((len(D),2));ds=cdist(X[:-1],X[train],'sqeuclidean')
for i in range(len(D)):
 ds[i,np.abs(train-i)<=10]=np.inf;j=np.argsort(ds[i])[:100];dist=ds[i,j];ix=train[j];w=np.exp(-dist/np.maximum(2*.65**2*dist[-1],1e-14))
 ev,V=np.linalg.eigh((D[ix].T*w)@D[ix]/(w@dt[ix]));E[i]=V[:,-1:-3:-1];L[i]=ev[-1:-3:-1]
z=np.einsum('ni,nia->na',D,E);q=z*z
old=pd.read_csv(P/'amplitude_daily.csv')
assert np.allclose(q[:,0],old.market_mode1_increment_sq)
# Fixed train-local covariance floor, identical for every candidate; prevents rank-1 score divergence.
floor=.03*L*dt[:,None]
mse0=np.mean(((r.project(X,r.model_curve(json.load(open(P/'parameters.json'))['static']))[0][sample]-X[sample])**2).sum(1))
def measure(B):
 if B.ndim==2:B=B[:,:,None]
 v=np.einsum('nia,nib->nab',E,B[:-1])
 C=np.einsum('nac,nbc->nab',v,v)*dt[:,None,None]
 a=C[:,0,0]+floor[:,0];d=C[:,1,1]+floor[:,1];c=C[:,0,1];det=np.maximum(a*d-c*c,1e-18)
 score=np.log(det)+(d*q[:,0]+a*q[:,1]-2*c*z[:,0]*z[:,1])/det
 return C,score
def mse(pred,ix):return np.mean(((pred[ix]-X[ix])**2).sum(1))
# Build prior one-factor references at the previously published resolution.
p1=json.load(open(P/'bergomi_params.json'));pr=json.load(open(P/'rough_bergomi_params.json'))
refs={}
for nm,engine,mod,pp in [('Bergomi 1F',b.Engine(power=11,stepdays=2.5,nstate=91,seed=7365),b,p1),('Rough 1F',rb.Engine(power=11,stepdays=1.25,nstate=101,seed=7365),rb,pr)]:
 for fit,p in pp.items():
  pred,B,vs=mod.project(engine,p);refs[nm+' '+fit]=(pred,B[:,:,None],vs)
S0=measure(refs['Bergomi 1F static'][1])[1][train].mean()
bounds={'exp':[(1.25,15),(.09,.44),(.15,5.5),(-.97,-.10),(.06,1.25),(0,3.5),(-.6,1.4),(.0,1.)],
        'rough':[(.035,.45),(.09,.44),(.15,4.5),(-.97,-.10),(.06,3),(0,3.5),(-.6,1.4),(.0,1.),(np.log(.001),np.log(1.))]}
start={'exp':[p1['static'][0],p1['static'][1],p1['static'][2]*.85,p1['static'][3],.45,1.0,.25,.85],
       'rough':[pr['static'][0],pr['static'][1],pr['static'][2]*.85,pr['static'][3],.45,1.0,.25,.85,pr['static'][4]]}
coarse=two.Engine(power=8,stepdays=5,nstate=49,seed=8123)
fine=two.Engine(power=9,stepdays=2.5,nstate=65,seed=8123)
out={}
# A joint objective using both leading directions (rather than v3/v4 mode-1-only joint fit).
def goal(p,eng,kind,weight):
 try:
  pred,B,vs=two.project(eng,p,kind);v=mse(pred,sample)/mse0
  if weight:v+=weight*(measure(B)[1][train].mean()-S0)
  return v if np.isfinite(v) else 1e8
 except (ValueError,FloatingPointError,OverflowError):return 1e8
if __name__=='__main__':
 for kind in ['exp','rough']:
  out[kind]={}
  for label,weight in [('static',0),('joint2',.7)]:
   start0=np.array(start[kind] if label=='static' else out[kind]['static'])
   alt=start0.copy();alt[4]=.15;alt[5]=1.7;alt[6]=.45;alt[7]=.5
   x=min([start0,alt],key=lambda p:goal(p,coarse,kind,weight))
   t=time.time();res=minimize(goal,x,args=(coarse,kind,weight),method='Powell',bounds=bounds[kind],options={'maxfev':180,'xtol':.025,'ftol':.006})
   x=min([res.x,x],key=lambda p:goal(p,coarse,kind,weight));print(kind,label,'coarse',x,goal(x,coarse,kind,weight),'seconds',time.time()-t,flush=True)
   step=np.array(([.6,.012,.25,.06,.15,.25,.15,.12] if kind=='exp' else [.04,.012,.25,.06,.15,.25,.15,.12,.4]));best=goal(x,fine,kind,weight)
   for sweep in range(2):
    for k in range(len(x)):
     options=[]
     for sign in [-1,1]:
      y=x.copy();y[k]=np.clip(y[k]+sign*step[k],*bounds[kind][k]);options.append((goal(y,fine,kind,weight),y))
     val,y=min(options,key=lambda v:v[0])
     if val<best:x=y;best=val
    step*=.5
   out[kind][label]=x.tolist();print(kind,label,'refined',x,best,'total seconds',time.time()-t,flush=True)
   json.dump(out,open(P/'bergomi_2f_params.json','w'),indent=2)
 # Independent scrambles for evaluation. Use same fine discretization for both two-factor families.
 high=two.Engine(power=11,stepdays=1.25,nstate=101,seed=7365)
 check=two.Engine(power=11,stepdays=2.5,nstate=101,seed=8472)
 for kind,fit in out.items():
  for label,p in fit.items():
   name=('Bergomi 2F' if kind=='exp' else 'Rough+exp 2F')+' '+label
   refs[name]=two.project(high,p,kind)
   pred,B,_=refs[name];pred2,B2,_=two.project(check,p,kind)
   C,_=measure(B);C2,_=measure(B2)
   print('numerical check',name,[(k,*np.round(np.sqrt(C[ix].sum(0).diagonal()/q[ix].sum(0)),4),*np.round(np.sqrt(C2[ix].sum(0).diagonal()/q[ix].sum(0)),4)) for k,ix in periods.items()],flush=True)
 rows=[];daily=[];modes=[]
 for name,(pred,B,vs) in refs.items():
  C,score=measure(B);vv=np.maximum(C[:,0,0],1e-10);ql1=np.log(vv)+q[:,0]/vv
  daily.append(pd.DataFrame({'date':dates[:-1].astype(str),'model':name,'dt':dt,'q1':q[:,0],'q2':q[:,1],'pred1':C[:,0,0],'pred2':C[:,1,1],'pred12':C[:,0,1],'score2':score,'qlike1':ql1}))
  for period,ix in periods.items():
   A=D[ix].T@D[ix]/dt[ix].sum();M=np.einsum('nia,nja,n->ij',B[ix],B[ix],dt[ix])/dt[ix].sum()
   ev,V=np.linalg.eigh(A);e,W=np.linalg.eigh(M);cos1=abs(V[:,-1]@W[:,-1]);cos2=abs(V[:,-2]@W[:,-2])
   # Instantaneous mode2 share versus aggregate share (rotating rank-1 directions can produce mode2).
   sv=np.linalg.svd(B[ix],compute_uv=False)**2
   localshare=sv[:,1]/sv.sum(1) if sv.shape[1]>1 else np.zeros(len(ix))
   # Projection onto market local E2 is not the same as model eigenvalue 2.
   ratios=np.sqrt(np.sum(C[ix],axis=0).diagonal()/q[ix].sum(0))
   rows.append(dict(model=name,period=period,n=len(ix),mode1_ratio=ratios[0],mode2_projected_ratio=ratios[1],agg_mode2_share_pct=100*e[-2]/e.sum(),market_mode2_share_pct=100*ev[-2]/ev.sum(),instant_mode2_share_med_pct=100*np.median(localshare),mode1_cos=cos1,mode2_cos=cos2,static_rmse=np.sqrt(mse(pred,ix)),qlike1=ql1[ix].mean(),score2=score[ix].mean(),scope='snapshot 1D'))
   for k in [1,2]:
    u=V[:,-k];w=W[:,-k];u*=np.sign(u@r.ROOT) if k==1 else np.sign(u[0]-u[-1]);w*=np.sign(u@w);models=[(name,np.sqrt(max(e[-k],0))*w/r.ROOT)]
    if name=='Bergomi 1F static':models.append(('Market',np.sqrt(max(ev[-k],0))*u/r.ROOT))
    for model,vals in models:
     for d,m,val in zip(np.repeat(r.D,len(r.K)),np.tile(r.K,len(r.D)),vals):modes.append(dict(period=period,model=model,mode=k,maturity_days=d,log_moneyness=m,loading=val))
 df=pd.DataFrame(rows);df.to_csv(P/'bergomi_2f_holdout.csv',index=False);pd.concat(daily).to_csv(P/'bergomi_2f_daily.csv',index=False);pd.DataFrame(modes).to_csv(P/'bergomi_2f_modes.csv',index=False)
 print(df.round(4).to_string(index=False),flush=True)
