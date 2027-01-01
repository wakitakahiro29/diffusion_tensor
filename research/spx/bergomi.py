"""One-factor exponential Bergomi (stationary-OU flat long-run variance subclass).
Price by conditional Monte Carlo with Sobol common random numbers; fit observable surfaces.
"""
import research as r
import numpy as np, pandas as pd, json,time
from scipy.special import ndtr, ndtri
from scipy.stats import qmc
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from pathlib import Path
P=r.P; T=r.T; K=r.K; D=r.D; x=r.Y; dates=r.date; dt_obs=(dates[1:]-dates[:-1]).astype(float)/365
class Engine:
    def __init__(self,power=10,stepdays=5,nstate=61,seed=74211):
        self.step=stepdays/365;self.N=int(D[-1]/stepdays)
        assert all(D%stepdays==0)
        self.bounds=(D/stepdays).astype(int)
        raw=qmc.Sobol(d=2*self.N,scramble=True,seed=seed).random_base2(power)
        raw=ndtri(np.clip(raw,1e-12,1-1e-12))
        self.z1=raw[:,:self.N];self.z2=raw[:,self.N:]
        self.vgrid=np.geomspace(.0005,1,nstate)
    def curve(self,p):
        k,sig,om,rho=p;th=sig**2;h=self.step;N=self.N
        decay=np.exp(-k*h);c=-np.expm1(-k*h)/(k*np.sqrt(h));sd=np.sqrt(max(0,-np.expm1(-2*k*h)/(2*k)-c*c))
        Z=self.z1*np.sqrt(h);Y=np.zeros_like(Z);y=np.zeros(len(Z))
        for j in range(N):
            Y[:,j]=y
            y=decay*y+om*(c*self.z1[:,j]+sd*self.z2[:,j])
        # x0=log(v0/theta)+stationary lognormal correction; spot variance v0.
        c0=om*om/(4*k);state0=np.log(self.vgrid/th)+c0
        weight=np.exp(-k*h*np.arange(N));base=th*np.exp(Y-c0)
        expo=np.exp(weight[:,None]*state0)
        V=np.zeros((len(Z),len(self.vgrid)));J=V.copy();dV=V.copy();dJ=V.copy()
        F_all=[];G_all=[];last=0
        for end,t in zip(self.bounds,T):
            m=slice(last,end);a=base[:,m];e=expo[m];b=np.sqrt(a)*Z[:,m];f=np.sqrt(e);ww=weight[m,None]
            V+=h*(a@e);J+=b@f
            dV+=h*(a@(e*ww));dJ+=.5*(b@(f*ww))
            # Conditional forward normalized to mean 1 (martingale correction for MC error).
            logF=rho*J-.5*rho*rho*V;Fc=np.exp(np.clip(logF,-700,50));mean=Fc.mean(0);Fc/=mean
            dd=rho*dJ-.5*rho*rho*dV;dd-=np.mean(Fc*dd,axis=0)
            s=np.sqrt(np.maximum((1-rho*rho)*V,1e-16));ds=.5*(1-rho*rho)*dV/s
            fv=Fc[:,:,None];sdv=s[:,:,None]
            a1=(np.log(np.maximum(fv,1e-100))-K[None,None,:])/sdv+.5*sdv; a2=a1-sdv;Kexp=np.exp(K)[None,None,:]
            sign=np.where(K>=0,1.,-1.);n1=ndtr(sign*a1);n2=ndtr(sign*a2)
            cp=sign*(fv*n1-Kexp*n2)
            delta=sign*n1*fv
            vg=fv*np.exp(-.5*a1*a1)/np.sqrt(2*np.pi)
            price=cp.mean(0);dp=(delta*dd[:,:,None]+vg*ds[:,:,None]).mean(0)
            lo=np.full(price.shape,.00001);hi=np.full(price.shape,4.)
            for _ in range(32):
                mid=(lo+hi)/2;st=mid*np.sqrt(t);z1=-K[None,:]/st+.5*st;z2=z1-st
                bs=np.where(K>=0,ndtr(z1)-np.exp(K)*ndtr(z2),np.exp(K)*ndtr(-z2)-ndtr(-z1))
                lower=bs<price;lo=np.where(lower,mid,lo);hi=np.where(lower,hi,mid)
            iv=(lo+hi)/2;z1=-K[None,:]/(iv*np.sqrt(t))+.5*iv*np.sqrt(t)
            vega=np.sqrt(t)*np.exp(-.5*z1*z1)/np.sqrt(2*np.pi)
            valid=(price>1e-10)&(vega>1e-7)&(iv<3.99)&np.isfinite(iv)
            grad=np.divide(dp,vega,out=np.full_like(dp,np.nan),where=valid)
            F_all.append(np.where(valid,iv,np.nan)*100);G_all.append(100*grad)
            last=end
        F=np.concatenate(F_all,axis=1);G=np.concatenate(G_all,axis=1)
        valid=np.isfinite(F).all(1)&np.isfinite(G).all(1)
        if valid.sum()<15:raise ValueError('insufficient IV curve')
        return self.vgrid[valid],F[valid],G[valid]
def project(eng,p,y=x):
    v,F,g=eng.curve(p);pred,unit,vs=r.project(y,(v,F,g));j=np.clip(np.searchsorted(v,vs)-1,0,len(v)-2);a=(vs-v[j])/(v[j+1]-v[j]);gr=g[j]+a[:,None]*(g[j+1]-g[j]);B=gr*r.ROOT*p[2]
    return pred,B,vs
if __name__=='__main__':
    t=time.time();e=Engine();p=np.array([1.5,.20,2.,-.7]);v,F,g=e.curve(p);print('time',time.time()-t,'n',len(v),'atm',F[len(v)//2,4::9],flush=True)
    pred,b,vs=project(e,p);print('rmse',np.sqrt(np.mean(((pred-x)**2).sum(1))), 'v quantile',np.quantile(vs,[0,.5,1]),flush=True)
