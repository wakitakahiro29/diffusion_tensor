"""Conditional Monte Carlo for two independent forward-variance shocks.
K1 exponential or power law, K2 exponential. For a matched v3/v4 comparison,
profile a one-dimensional *snapshot* curve, but take the true two shocks.
"""
import research as r
import numpy as np
from scipy.special import ndtr,ndtri
from scipy.stats import qmc
from scipy.fft import rfft,irfft,next_fast_len

class Engine:
    def __init__(self,power=8,stepdays=5,nstate=55,seed=74211):
        self.h=stepdays/365;self.N=int(r.D[-1]/stepdays)
        assert np.allclose(r.D/stepdays,np.round(r.D/stepdays))
        self.bounds=np.round(r.D/stepdays).astype(int)
        raw=qmc.Sobol(d=4*self.N,scramble=True,seed=seed).random_base2(power)
        raw=ndtri(np.clip(raw,1e-12,1-1e-12)).reshape(-1,4,self.N)
        self.z=raw[:,::2,:];self.zbridge=raw[:,1::2,:]
        self.vgrid=np.geomspace(.00005,3,nstate)
        self.fftlen=next_fast_len(2*self.N)
        self.times=self.h*np.arange(self.N+1)
        self.zfft=rfft(self.z[:,0,:],n=self.fftlen,axis=1)
    def exp(self,j,k,om):
        h=self.h;z=self.z[:,j];zz=self.zbridge[:,j];w=np.exp(-k*self.times[:-1]);c=-np.expm1(-k*h)/(k*np.sqrt(h));sd=np.sqrt(max(0,-np.expm1(-2*k*h)/(2*k)-c*c))
        Y=np.empty_like(z);y=np.zeros(len(z))
        for i in range(self.N):
            Y[:,i]=y
            y=np.exp(-k*h)*y+om*(c*z[:,i]+sd*zz[:,i])
        c0=om*om/(4*k)
        # deterministic mean correction reproduces v3 in the 1F limit.
        return Y, 2*c0*(1-w*w), w, c0*(w-w*w), om*w
    def rough(self,H,eta,logdelta):
        h=self.h;t=self.times;alpha=H+.5
        z=np.sqrt(2*H)*np.diff(t**alpha)/(alpha*np.sqrt(h));std=np.sqrt(max(0,h**(2*H)-z[0]**2))
        kernel=np.r_[0,z[:-1]]
        Y=irfft(self.zfft*rfft(kernel,n=self.fftlen)[None,:],n=self.fftlen,axis=1)[:,:self.N]
        Y[:,1:]+=std*self.zbridge[:,0,:-1]
        var=np.r_[0,np.cumsum(z[:-1]**2)+std**2]
        return eta*Y, eta**2*var, (1+t[:-1]/np.exp(logdelta))**(H-.5), np.zeros(self.N), eta*z/np.sqrt(h)
    def curve(self,p,kind,shock=(0.,0.)):
        # p=(k1 or H, sigma, volvol1, rho_total, k2, volvol2, angle, allocation[,logdelta])
        a,sig,om,rho,k2,om2,angle,beta=p[:8]
        y1,v1,w1,c1,l1=self.exp(0,a,om) if kind=='exp' else self.rough(a,om,p[8])
        y2,v2,w2,c2,l2=self.exp(1,k2,om2)
        th=sig**2;rho1=rho*np.cos(angle);rho2=rho*np.sin(angle)
        Z=(rho1*self.z[:,0,:]+rho2*self.z[:,1,:])*np.sqrt(self.h)
        base=th*np.exp(y1+y2-.5*(v1+v2)[None,:]);w=beta*w1+(1-beta)*w2
        ex=np.exp(w[:,None]*np.log(self.vgrid/th)+c1[:,None]+c2[:,None]+shock[0]*l1[:,None]+shock[1]*l2[:,None])
        V=np.zeros((len(Z),len(self.vgrid)));J=V.copy();dV=np.zeros((2,*V.shape));dJ=dV.copy()
        F=[];G=[];last=0
        for end,t in zip(self.bounds,r.T):
            m=slice(last,end);aa=base[:,m];ee=ex[m];bb=np.sqrt(aa)*Z[:,m];ff=np.sqrt(ee)
            V+=self.h*(aa@ee);J+=bb@ff
            for j,l in enumerate((l1,l2)):
                dV[j]+=self.h*(aa@(ee*l[m,None]));dJ[j]+=.5*(bb@(ff*l[m,None]))
            logF=J-.5*rho*rho*V;Fc=np.exp(np.clip(logF,-700,50));Fc/=Fc.mean(0)
            dd=dJ-.5*rho*rho*dV;dd-=np.mean(Fc[None,:,:]*dd,axis=1)[:,None,:]
            s=np.sqrt(np.maximum((1-rho*rho)*V,1e-16));ds=.5*(1-rho*rho)*dV/s
            fv=Fc[:,:,None];sdv=s[:,:,None];a1=(np.log(np.maximum(fv,1e-100))-r.K)/sdv+.5*sdv;a2=a1-sdv
            sign=np.where(r.K>=0,1.,-1.);n1=ndtr(sign*a1);n2=ndtr(sign*a2)
            price=(sign*(fv*n1-np.exp(r.K)*n2)).mean(0);delta=sign*n1*fv;vg=fv*np.exp(-.5*a1*a1)/np.sqrt(2*np.pi)
            dp=np.stack([(delta*dd[j,:,:,None]+vg*ds[j,:,:,None]).mean(0) for j in range(2)],axis=-1)
            lo=np.full(price.shape,.00001);hi=np.full(price.shape,4.)
            for _ in range(32):
                mid=(lo+hi)/2;st=mid*np.sqrt(t);z1=-r.K/st+.5*st;z2=z1-st
                bs=np.where(r.K>=0,ndtr(z1)-np.exp(r.K)*ndtr(z2),np.exp(r.K)*ndtr(-z2)-ndtr(-z1));lower=bs<price;lo=np.where(lower,mid,lo);hi=np.where(lower,hi,mid)
            iv=(lo+hi)/2;z1=-r.K/(iv*np.sqrt(t))+.5*iv*np.sqrt(t);vega=np.sqrt(t)*np.exp(-.5*z1*z1)/np.sqrt(2*np.pi)
            valid=(price>1e-10)&(vega>1e-7)&(iv<3.99)&np.isfinite(iv)
            grad=np.divide(dp,vega[:,:,None],out=np.full_like(dp,np.nan),where=valid[:,:,None])
            F.append(np.where(valid,iv,np.nan)*100);G.append(100*grad);last=end
        F=np.concatenate(F,axis=1);G=np.concatenate(G,axis=1);valid=np.isfinite(F).all(1)&np.isfinite(G).all((1,2))
        if valid.sum()<12:raise ValueError('insufficient IV curve')
        return self.vgrid[valid],F[valid],G[valid]

def project(eng,p,kind,y=r.Y):
    v,F,g=eng.curve(p,kind)
    pred,_,vs=r.project(y,(v,F,g[:,:,0]+g[:,:,1]))
    j=np.clip(np.searchsorted(v,vs)-1,0,len(v)-2);a=(vs-v[j])/(v[j+1]-v[j]);B=(g[j]+a[:,None,None]*(g[j+1]-g[j]))*r.ROOT[None,:,None]
    return pred,B,vs
