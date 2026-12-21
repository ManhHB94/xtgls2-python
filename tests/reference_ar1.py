# numpy port of xtgls2.mata (v3.0) cov(ar1): grid based, lifted fe representation
import numpy as np
from reference_common import *
class LamErr(Exception): pass
def keep_cols(Xs,Xraw):
    ssr=(Xraw**2).sum(0); sst=(Xs**2).sum(0); keep=(sst>1e-24*ssr)&(ssr>0)
    ix=np.where(keep)[0]
    if len(ix)==0: return keep
    G=Xs[:,ix].T@Xs[:,ix]; d=np.sqrt(np.diag(G)); Gs=G/np.outer(d,d); kk=[]
    for j in range(len(ix)):
        piv=1.0 if not kk else 1-Gs[kk,j]@np.linalg.inv(Gs[np.ix_(kk,kk)])@Gs[kk,j]
        if piv>1e-10: kk.append(j)
        else: keep[ix[j]]=False
    return keep
def lam_ac(U,M,adj):
    Pm=M[:,1:]*M[:,:-1]*adj; return (Pm*U[:,1:]*U[:,:-1]).sum()/(Pm*U[:,:-1]**2).sum()
def diffres(U,M,adj):
    Dm=(M[:,1:]*M[:,:-1])*adj; return (U[:,1:]-U[:,:-1])*Dm,Dm
def lam_fdbc(Du,Dm):
    Pm=Dm[:,1:]*Dm[:,:-1]; return 2*(Pm*Du[:,1:]*Du[:,:-1]).sum()/(Pm*Du[:,:-1]**2).sum()+1
def lam_bl(U,M,Lg):
    S=U.T@U; Nn=M.T@M; q=[]
    for s in range(3):
        sel=np.abs(Lg-s)<1e-8; q.append((S*sel).sum()/(Nn*sel).sum())
    return (q[1]-q[2])/(q[0]-q[1])
def fdols(X,Y,M,adj,slp):
    Dm=(M[:,1:]*M[:,:-1])*adj
    dY=(Y[:,1:]-Y[:,:-1])*Dm; dX=(X[:,1:,:]-X[:,:-1,:])*Dm[:,:,None]
    Xraw=X[:,:,slp].reshape(-1,len(slp)); Xd=dX[:,:,slp].reshape(-1,len(slp)); yd=dY.reshape(-1)
    kp=keep_cols(Xd,Xraw); Xk=Xd[:,kp]
    du=yd-Xk@np.linalg.solve(Xk.T@Xk,Xk.T@yd) if Xk.shape[1]>0 else yd
    return (du.reshape(dY.shape))*Dm,Dm
def pw_apply(V,M,adj,lam):
    # V N x T ; PW on runs of calendar-consecutive observed periods
    N,T=V.shape; Pm=np.zeros((N,T)); Pm[:,1:]=M[:,1:]*M[:,:-1]*adj; St=M*(1-Pm)
    Vp=np.zeros((N,T)); Vp[:,1:]=V[:,:-1]
    return St*np.sqrt(1-lam**2)*V+Pm*(V-lam*Vp),St
def re_first(Y,X,M,cpos):
    N,T,k=X.shape; Ti=M.sum(1); nn=Ti.sum()
    yb=(Y*M).sum(1)/Ti; Xb=(X*M[:,:,None]).sum(1)/Ti[:,None]
    ix=[j for j in range(k) if j!=cpos]
    ywd=((Y-yb[:,None])*M).reshape(-1)
    Xwd=np.stack([((X[:,:,j]-Xb[:,[j]])*M).reshape(-1) for j in ix],1)
    kp=keep_cols(Xwd,np.stack([(X[:,:,j]*M).reshape(-1) for j in ix],1)); Xwd=Xwd[:,kp]
    bw=np.linalg.lstsq(Xwd,ywd,rcond=None)[0] if Xwd.shape[1] else None
    rssw=((ywd-Xwd@bw)**2).sum() if bw is not None else (ywd**2).sum(); Kw=Xwd.shape[1]
    se2=rssw/(nn-N-Kw)
    bb=np.linalg.lstsq(Xb,yb,rcond=None)[0]; rssb=((yb-Xb@bb)**2).sum(); Kb=np.linalg.matrix_rank(Xb)
    sB2=rssb/(N-Kb); Tbar=Ti[0] if Ti.min()==Ti.max() else N/(1/Ti).sum()
    su2=max(0,sB2-se2/Tbar); th=1-np.sqrt(se2/(se2+Ti*su2)) if su2>0 else np.zeros(N)
    yq=(Y-th[:,None]*yb[:,None])*M; Xq=(X-th[:,None,None]*Xb[:,None,:])*M[:,:,None]
    b=np.linalg.solve(Xq.reshape(-1,k).T@Xq.reshape(-1,k),Xq.reshape(-1,k).T@yq.reshape(-1))
    return ((Y-X@b)*M),b
def contig_all(M,adj):
    N,T=M.shape; Pm=np.zeros((N,T)); Pm[:,1:]=M[:,1:]*M[:,:-1]*adj
    return bool(np.all((M*(1-Pm)).sum(1)==1))
def re_pw(U,M,adj,lam,kre):
    N,T=U.shape; Us,St=pw_apply(U,M,adj,lam); Ti=M.sum(1)
    alpha=np.sqrt((1+lam)/(1-lam)); d2=alpha**2+(Ti-1)
    f=(alpha*(St*Us).sum(1)+((M-St)*Us).sum(1))/d2
    ss=(St*(Us-alpha*f[:,None])**2).sum()+((M-St)*(Us-f[:,None])**2).sum()
    den=(Ti-1).sum()-kre; s2=ss/den
    su2=max(0,((d2*f**2).sum()-N*s2)/((1-lam)**2*d2.sum())); return s2,su2
def re_wls(U,M,Lg,lam):
    N,T=U.shape; S=U.T@U; Nn=M.T@M; Up=(np.arange(T)[:,None]<=np.arange(T)[None,:]); W=Nn*Up
    Z=np.where(Lg==0,1.0,lam**Lg); Y=S/(Nn+(Nn==0))
    a11=W.sum(); a12=(W*Z).sum(); a22=(W*Z**2).sum(); b1=(W*Y).sum(); b2=(W*Z*Y).sum(); d=a11*a22-a12**2
    su2=(a22*b1-a12*b2)/d; se=(a11*b2-a12*b1)/d
    if su2<0: su2=0; se=b2/a22
    return se*(1-lam**2),su2
def R_run(model,X,Y,M,tau,lamest="ac",igls=False,nmk=False,robust=True,cpos=None,maxit=300,tol=1e-7):
    N,T,k=X.shape; Lg=np.abs(tau[:,None]-tau[None,:]).astype(float); adj=(np.diff(tau)==1).astype(float)
    Ti=M.sum(1); nobs=Ti.sum(); Mf=M.astype(float); Xz=X*Mf[:,:,None]; Yz=Y*Mf
    if model==3:
        Hf=helmert(T); To=T-1
        Xd=Xz-(Xz.sum(1)/Ti[:,None])[:,None,:]*Mf[:,:,None]; Yd=Yz-(Yz.sum(1)/Ti)[:,None]*Mf
        Xs=np.einsum('rt,itk->irk',Hf,Xd); Ys=Yd@Hf.T
        Ds=[]
        for i in range(N):
            o=np.where(M[i])[0]; n=len(o); A=helmert(n); E=np.zeros((n,T)); E[np.arange(n),o]=1; Ds.append(A@E@Hf.T)
        slp=list(range(k))
    else: Xs=Xz; Ys=Yz; To=T; slp=[j for j in range(k) if j!=cpos]
    def weights(Om):
        G=[]
        for i in range(N):
            if model==3: D=Ds[i]; G.append(D.T@np.linalg.inv(D@Om@D.T)@D)
            else:
                o=np.where(M[i])[0]; g=np.zeros((T,T)); g[np.ix_(o,o)]=np.linalg.inv(Om[np.ix_(o,o)]); G.append(g)
        return G
    # first step
    if model==2: ul0,b0=re_first(Y,X,M,cpos); u=ul0.copy()
    else:
        b0=np.linalg.solve(np.einsum('irk,irl->kl',Xs,Xs),np.einsum('irk,ir->k',Xs,Ys)); u=Ys-Xs@b0; ul0=u
    contig=contig_all(M,adj) if model==2 else False
    if model in(2,3) and lamest=="fdbc": Du0,Dm0=fdols(Xz,Yz,Mf,adj,slp)
    kre=k if nmk else 0
    it=0; diff=tol+1; bprev=None; lam=None
    while it<maxit and diff>tol:
        if not igls: diff=0
        if it==0: ul=ul0; Du,Dm=Du0 if lamest=="fdbc" and model>1 else None,Dm0 if lamest=="fdbc" and model>1 else None
        else:
            if model==3: ul=(Yz-Xz@bprev)*Mf; Du,Dm=diffres(ul,Mf,adj)
            else:
                ul=u; Du,Dm=diffres(ul,Mf,adj)
        lam=lam_ac(ul,Mf,adj) if lamest=="ac" else (lam_bl(ul,Mf,Lg) if lamest=="bl" else lam_fdbc(Du,Dm))
        if abs(lam)>=1: raise LamErr(lam)
        if model==2:
            if contig:
                if it==0:
                    Xp=np.stack([pw_apply(Xz[:,:,j],Mf,adj,lam)[0] for j in range(k)],2); yp=pw_apply(Yz,Mf,adj,lam)[0]
                    bpw=np.linalg.solve(Xp.reshape(-1,k).T@Xp.reshape(-1,k),Xp.reshape(-1,k).T@yp.reshape(-1)); ulc=(Yz-Xz@bpw)*Mf
                else: ulc=u
                s2eta,su2=re_pw(ulc,Mf,adj,lam,kre)
            else:
                ulc=ul0 if it==0 else u; s2eta,su2=re_wls(ulc,Mf,Lg,lam)
            Om=su2*np.ones((T,T))+s2eta*gamma(lam,Lg)
        else:
            Om=gamma(lam,Lg) if model==1 else (Hf@gamma(lam,Lg)@Hf.T)
        Om=(Om+Om.T)/2; G=weights(Om)
        A=sum(Xs[i].T@G[i]@Xs[i] for i in range(N)); b=np.linalg.solve(A,sum(Xs[i].T@G[i]@Ys[i] for i in range(N)))
        if it>0: diff=np.max(np.abs(b-bprev)/(np.abs(bprev)+1))
        bprev=b.copy(); u=Ys-Xs@b; it+=1
    Ainv=np.linalg.inv(A)
    if model!=2:
        dfs=(nobs-N-(k if nmk else 0)) if model==3 else nobs-(k if nmk else 0)
        s2eta=sum(u[i]@G[i]@u[i] for i in range(N))/dfs
        G=[g/s2eta for g in G]; Ainv=Ainv*s2eta
    Sc=np.array([Xs[i].T@G[i]@u[i] for i in range(N)])
    adjc=N/(N-1)*((nobs-1)/(nobs-k) if nmk else 1); Vr=adjc*Ainv@(Sc.T@Sc)@Ainv
    sige=np.sqrt(s2eta/(1-lam**2)); 
    return dict(lam=lam,b=b,V=Ainv,Vr=Vr,s2eta=s2eta,su2=(su2 if model==2 else None),it=it,sige=sige)
