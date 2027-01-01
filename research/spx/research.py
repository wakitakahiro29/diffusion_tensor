"""Reproducible SPX SSVI neighborhood diffusion diagnostics, 2012–2020.
Python 3, NumPy, SciPy, Pandas; set BLAS threads before importing.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np, pandas as pd, json, time
from pathlib import Path
from scipy.special import ndtr, roots_legendre
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
P=Path(__file__).resolve().parent
D=np.array([60,120,240,365,540]); K=np.linspace(-.1,.1,9); T=D/365
WD=np.gradient(D.astype(float)); WD[[0,-1]]/=2
WK=np.ones(len(K)); WK[[0,-1]]=.5
G=WD[:,None]*WK[None,:]*np.exp(-.5*(K[None,:]/.05)**2-(D[:,None]-60)/120)
G=G.ravel(); G/=G.sum(); ROOT=np.sqrt(G)
doc=json.load(open(P/'ssvi-data.json'))
date=np.array([r[0] for r in doc['rows']],dtype='datetime64[D]')
raw=np.array([r[1:6] for r in doc['rows']]);a,b,rho,eta,gamma=raw.T
theta=np.exp(a[:,None])*T[None,:]**b[:,None]
x=eta[:,None,None]*theta[:,:,None]**(-gamma[:,None,None])*K[None,None,:]
IV=100*np.sqrt(theta[:,:,None]*(1+rho[:,None,None]*x+np.sqrt((x+rho[:,None,None])**2+1-rho[:,None,None]**2))/(2*T[None,:,None])).reshape(len(date),-1)
Y=IV*ROOT
date_strings=date.astype(str)
VGRID=np.geomspace(.0005,1,181)
# Gauss-Legendre quadrature; cross-checked against the app's Simpson rule.
z,w=roots_legendre(384)
Us=np.maximum(180,np.ceil(480*np.sqrt(30/D)))
QUAD=[]
for t,u_max in zip(T,Us):
    u=(z+1)*u_max/2; wt=w*u_max/2/np.pi/(u*u+.25)
    QUAD.append((u,wt,np.exp(-1j*u[:,None]*K[None,:])))
def model_curve(p):
    ka,theta_vol,xi,r=p; th=theta_vol**2; ivs=[]; grads=[]
    for t,(u,w,phase) in zip(T,QUAD):
        b=ka-r*xi*(.5+1j*u)
        d=np.sqrt(b*b+xi*xi*(u*u+.25))
        h=b-d; gg=h/(b+d); e=np.exp(-d*t); den=1-gg*e
        DD=h/xi**2*(1-e)/den
        CC=ka*th/xi**2*(h*t-2*np.log(den/(1-gg)))
        phi=np.exp(CC[None,:]+VGRID[:,None]*DD[None,:])*w
        scale=np.exp(K/2)[None,:]; strike=np.exp(K)[None,:]
        call=1-scale*np.real(phi@phase)
        price=call-np.maximum(0,1-strike)
        # OTM price implied vol from bisection, exact scipy normal cdf.
        lo=np.full(price.shape,1e-4); hi=np.full(price.shape,4.)
        for _ in range(34):
            mid=(lo+hi)/2; sd=mid*np.sqrt(t); d1=-K[None,:]/sd+.5*sd; d2=d1-sd
            bs=np.where(K[None,:]>=0,ndtr(d1)-strike*ndtr(d2),strike*ndtr(-d2)-ndtr(-d1))
            lower=bs<price;lo=np.where(lower,mid,lo);hi=np.where(lower,hi,mid)
        vol=(lo+hi)/2
        d1=-K[None,:]/(vol*np.sqrt(t))+.5*vol*np.sqrt(t)
        vega=np.sqrt(t)*np.exp(-.5*d1*d1)/np.sqrt(2*np.pi)
        dp=-scale*np.real((phi*DD)@phase)
        valid=(price>1e-10)&(vega>1e-7)&np.isfinite(vol)&np.isfinite(dp)
        ivs.append(np.where(valid,vol,np.nan)*100)
        grads.append(np.divide(dp,vega,out=np.full_like(dp,np.nan),where=valid)*100)
    F=np.concatenate(ivs,axis=1); B=np.concatenate(grads,axis=1)
    valid=np.isfinite(F).all(1)&np.isfinite(B).all(1)
    if valid.sum()<20: raise ValueError('valid curve insufficient')
    return VGRID[valid],F[valid],B[valid]
def project(y,curve):
    v,F,gr=curve; f=F*ROOT; diff=np.diff(f,axis=0); den=(diff*diff).sum(1); base=f[:-1]
    dot=y@diff.T-(base*diff).sum(1)
    alpha=np.clip(dot/np.maximum(den,1e-16),0,1)
    y2=(y*y).sum(1)[:,None]; base2=(base*base).sum(1)[None,:]
    err=y2+base2-2*y@base.T-2*alpha*dot+alpha**2*den
    j=err.argmin(1); aa=alpha[np.arange(len(y)),j]
    pred=base[j]+aa[:,None]*diff[j]
    state=v[j]+aa*(v[j+1]-v[j])
    b=(gr[j]+aa[:,None]*(gr[j+1]-gr[j]))*ROOT
    b=b/np.linalg.norm(b,axis=1)[:,None]
    return pred,b,state
def energy(delta,b):
    total=np.einsum('ij,ij->i',delta,delta)
    residual=np.maximum(0,total-np.einsum('ij,ij->i',delta,b)**2)
    return total,residual
def fit_models():
    train=np.flatnonzero(date<np.datetime64('2019-01-01'))
    # A 5-session subsample for static calibration (surface observations only).
    idx=train[::5]; x_static=Y[idx]
    # All training intervals for tangent calibration with same geometry.
    ii=train[:-1]; delta=Y[ii+1]-Y[ii]; total=(delta**2).sum()
    bounds=[(.15,8),(.07,.45),(.04,1.1),(-.98,.3)]
    def obj(p,method):
        try:
            curve=model_curve(p)
            if method=='static':
                a,_,_=project(x_static,curve); return np.mean(((a-x_static)**2).sum(1))
            a,b,_=project(Y[ii],curve)
            _,r=energy(delta,b)
            return r.sum()/total
        except (ValueError,FloatingPointError):return 1e6
    default=np.array([2.,.20,.45,-.7]); static_results=[]
    for x0 in [default,[.6,.16,.7,-.85]]:
        t=time.time(); res=minimize(obj,x0,args=('static',),method='Powell',bounds=bounds,options={'maxiter':30,'xtol':.004,'ftol':.0005})
        print('static fit',res.x,res.fun,'s',time.time()-t,flush=True);static_results.append(res)
    static=min(static_results,key=lambda r:r.fun).x
    # Directly train one-factor tangent alignment: no variance risk premium/physical drift used.
    tangent_results=[]
    for x0 in [static,default]:
        t=time.time(); res=minimize(obj,x0,args=('tangent',),method='Powell',bounds=bounds,options={'maxiter':25,'xtol':.005,'ftol':.0005})
        print('tangent fit',res.x,res.fun,'s',time.time()-t,flush=True);tangent_results.append(res)
    tangent=min(tangent_results,key=lambda r:r.fun).x
    return {'default':default,'static':static,'tangent':tangent}
def block_ci(num,den,seed=425,block=20,B=2000):
    # Circular block resampling of chronological, held-out transition records.
    rng=np.random.default_rng(seed);n=len(num)
    start=rng.integers(0,n,(B,int(np.ceil(n/block))))
    idx=(start[:,:,None]+np.arange(block)[None,None,:])%n
    idx=idx.reshape(B,-1)[:,:n]
    values=num[idx].sum(1)/den[idx].sum(1)
    return np.quantile(values,[.025,.975]).tolist()
def analyze(params):
    projs={}
    for name,p in params.items():
        F=model_curve(p);pred,b,st=project(Y,F);projs[name]=(pred,b,st)
        print(name,'weighted RMSE train, test',*[np.sqrt(np.mean(((pred[m]-Y[m])**2).sum(1))) for m in [date<np.datetime64('2019-01-01'),date>=np.datetime64('2019-01-01')]],flush=True)
    hold=[]
    for horizon in [1,2,5,10]:
        ii=np.arange(len(Y)-horizon);delta=Y[ii+horizon]-Y[ii]
        for label,mask in [('2019', (date[ii]>=np.datetime64('2019-01-01'))&(date[ii+horizon]<np.datetime64('2020-01-01'))),('2019–2020',date[ii]>=np.datetime64('2019-01-01'))]:
            j=ii[mask];d=delta[mask]
            for name,(pred,b,st) in projs.items():
                tot,res=energy(d,b[j]);totm,resm=energy(pred[j+horizon]-pred[j],b[j])
                ratio=res.sum()/tot.sum(); secant=resm.sum()/totm.sum()
                ci=block_ci(res,tot,block=20)
                hold.append({'period':label,'h':horizon,'model':name,'n':len(j),'orth_pct':100*ratio,'secant_pct':100*secant,'ci_low':100*ci[0],'ci_high':100*ci[1]})
    hdf=pd.DataFrame(hold);hdf.to_csv(P/'holdout_tangent.csv',index=False)
    print(hdf.to_string(index=False,float_format=lambda x:f'{x:.3f}'),flush=True)
    # Similarity in observable geometry. Leave reference out. Robustness to a chronological
    # exclusion halo (±10 sessions) and number of neighbors. Weighted-coordinate PCA.
    ds=cdist(Y,Y[:-1],'sqeuclidean'); dist0=ds.copy(); rows=[]
    for embargo in [0,10]:
        dist=dist0.copy()
        for i in range(len(Y)):dist[i,max(0,i-embargo):min(len(Y)-1,i+embargo+1)]=np.inf
        order=np.argsort(dist,axis=1)[:,:200]
        for n in [25,50,100,200]:
            ids=order[:,:n];d2=np.take_along_axis(dist,ids,1);w=np.exp(-.5*d2/np.maximum(1e-14,d2[:,[-1]]*.65**2))
            # All references, including train & test; daily retrospective diagnostics.
            inc=Y[1:]-Y[:-1];du=IV[1:]-IV[:-1]
            for i in range(len(Y)):
                ix=ids[i];ww=w[i];pca=(inc[ix].T*ww)@inc[ix]
                eig=np.linalg.eigvalsh(pca); l2=100*eig[-2]/eig.sum(); ltail=100*(eig.sum()-eig[-1])/eig.sum()
                pca0=(du[ix].T*ww)@du[ix];e0=np.linalg.eigvalsh(pca0)
                data={'date':date_strings[i],'atm60':IV[i,4],'n':n,'embargo':embargo,'rms_distance':np.sqrt((ww*d2[i]).sum()/ww.sum()),'radius':np.sqrt(d2[i,-1]),'ess':ww.sum()**2/(ww*ww).sum(),'mode2_weighted_pct':l2,'tail_weighted_pct':ltail,'mode2_unweighted_pct':100*e0[-2]/e0.sum()}
                for name,(pred,b,st) in projs.items():
                    tot,res=energy(inc[ix],b[ix]); tm,rm=energy(pred[ix+1]-pred[ix],b[ix])
                    data[name+'_orth_pct']=100*(ww@res)/(ww@tot)
                    data[name+'_secant_pct']=100*(ww@rm)/(ww@tm) if ww@tm>0 else np.nan
                    # Heston local tensor in the weighted coordinate system; normalized λ₂ share.
                    pp=params[name]; curve=model_curve_cache[name]
                    _,grad,vs=raw_model_cache[name]; B=grad[ix]
                    dt=(date[ix+1]-date[ix]).astype(float)/365
                    cm=(B.T*(ww*dt))@B; ev=np.linalg.eigvalsh(cm)
                    data[name+'_model_mode2_pct']=100*ev[-2]/ev.sum()
                rows.append(data)
    ndf=pd.DataFrame(rows);ndf.to_csv(P/'neighborhood_sensitivity.csv',index=False)
    part=ndf[(ndf.embargo==10)&(ndf.n==100)].copy()
    part['regime']=pd.cut(part.atm60,[0,15,25,np.inf],labels=['<15','15–25','>25'])
    print('MEDIAN by regime, all reference days, embargo10 n100',flush=True)
    cols=['rms_distance','mode2_weighted_pct','mode2_unweighted_pct','static_model_mode2_pct','static_orth_pct','static_secant_pct','tangent_orth_pct']
    print(part.groupby('regime',observed=True)[cols].median().to_string(),flush=True)
    print('ANCHORS',ndf[(ndf.embargo==10)&ndf.date.isin(['2017-12-29','2020-03-23','2020-12-31'])][['date','n']+cols].to_string(index=False),flush=True)
    return hdf,ndf
if __name__=='__main__':
    model_file=P/'parameters.json'
    if model_file.exists():params={k:np.array(v) for k,v in json.load(open(model_file)).items()}
    else:
        params=fit_models();json.dump({k:v.tolist() for k,v in params.items()},open(model_file,'w'),indent=2)
    model_curve_cache={k:model_curve(p) for k,p in params.items()}
    raw_model_cache={}
    for name,p in params.items():
        v,F,gr=model_curve_cache[name]
        pred,b,vs=project(Y,model_curve_cache[name]); j=np.minimum(np.maximum(np.searchsorted(v,vs)-1,0),len(v)-2); aa=(vs-v[j])/(v[j+1]-v[j]);g=gr[j]+aa[:,None]*(gr[j+1]-gr[j]);B=g*ROOT*p[2]*np.sqrt(vs[:,None])
        raw_model_cache[name]=(pred,B,vs)
    analyze(params)
