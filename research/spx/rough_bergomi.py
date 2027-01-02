"""Rough Bergomi with full power-law Volterra kernel and one-dimensional forward-curve snapshot profiling.
Price by conditional Monte Carlo with Sobol common random numbers; fit observable surfaces.
"""
import research as r
import numpy as np, pandas as pd, json,time
from scipy.special import ndtr, ndtri
from scipy.stats import qmc
from scipy.fft import rfft, irfft, next_fast_len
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
        self.vgrid=np.geomspace(.00005,3,nstate)
        self.fftlen=next_fast_len(2*self.N)
        self.zfft=rfft(self.z1,n=self.fftlen,axis=1)
    def curve(self,p,shock=0.):
        H,sig,eta,rho,logdelta=p;th=sig**2;h=self.step;N=self.N
        delta=np.exp(logdelta);alpha=H+.5
        # Conditional variance at times j*h: exact one-cell stochastic integral,
        # older cells use conditional projection on their Brownian increments.
        t=h*np.arange(N+1);z=np.sqrt(2*H)*np.diff(t**alpha)/(alpha*np.sqrt(h))
        # Lag one is exact (jointly Gaussian with the Brownian increment).
        # Variance-normalize the approximating Gaussian to keep E[V_s]=xi_t(s).
        sigdiag=np.sqrt(max(0,h**(2*H)-z[0]**2))
        kernel=np.r_[0,z[:-1]]
        Y=irfft(self.zfft*rfft(kernel,n=self.fftlen)[None,:],n=self.fftlen,axis=1)[:,:N]
        Y[:,1:]+=sigdiag*self.z2[:,:N-1]
        var=np.r_[0,np.cumsum(z[:-1]**2)+sigdiag**2]
        Z=self.z1*np.sqrt(h)
        # Profile current forward variance via one observable snapshot parameter.
        # This is NOT a restriction of the subsequent rough model dynamics.
        weight=(1+t[:-1]/delta)**(H-.5);state0=np.log(self.vgrid/th)
        base=th*np.exp(eta*Y-.5*eta**2*var[None,:]);expo=np.exp(weight[:,None]*state0)
        # True rough diffusion direction: perturb log xi_t(t+u) by
        # eta sqrt(2H) u^(H-.5) dW_t; cell average integrates the singularity.
        loading=eta*z/np.sqrt(h)
        expo*=np.exp(shock*loading[:,None])
        V=np.zeros((len(Z),len(self.vgrid)));J=V.copy();dV=V.copy();dJ=V.copy()
        F_all=[];G_all=[];last=0
        for end,t in zip(self.bounds,T):
            m=slice(last,end);a=base[:,m];e=expo[m];b=np.sqrt(a)*Z[:,m];f=np.sqrt(e);ww=loading[m,None]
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
    v,F,g=eng.curve(p);pred,unit,vs=r.project(y,(v,F,g));j=np.clip(np.searchsorted(v,vs)-1,0,len(v)-2);a=(vs-v[j])/(v[j+1]-v[j]);gr=g[j]+a[:,None]*(g[j+1]-g[j]);B=gr*r.ROOT
    return pred,B,vs
if __name__=='__main__':
    t=time.time();e=Engine();p=np.array([.10,.20,1.9,-.75,np.log(.04)]);v,F,g=e.curve(p);print('time',time.time()-t,'n',len(v),'atm',F[len(v)//2,4::9],flush=True)
    pred,b,vs=project(e,p);print('rmse',np.sqrt(np.mean(((pred-x)**2).sum(1))), 'v quantile',np.quantile(vs,[0,.5,1]),flush=True)
