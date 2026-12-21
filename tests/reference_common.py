import numpy as np
def helmert(T):
    H=np.zeros((T-1,T))
    for r in range(1,T):
        H[r-1,:r]=1/np.sqrt(r*(r+1)); H[r-1,r]=-r/np.sqrt(r*(r+1))
    return H
def gamma(lam,Lg):
    P=np.where(Lg==0,1.0,lam**Lg)
    return P/(1-lam**2)
def make_data(seed,N,tau,miss,lam=0.5,k=2,kind="mix"):
    rng=np.random.default_rng(seed); T=len(tau)
    X=rng.normal(size=(N,T,k)); X[:,:,0]+=rng.normal(size=(N,1))   # slope 0 varies across units too
    mu=rng.normal(size=N)*1.2
    e=np.zeros((N,T)); eta=rng.normal(size=(N,T))*0.6
    # AR(1) in calendar time: step between grid columns = tau difference
    e[:,0]=eta[:,0]/np.sqrt(1-lam**2)
    for t in range(1,T):
        h=tau[t]-tau[t-1]; e[:,t]=lam**h*e[:,t-1]+eta[:,t]*np.sqrt((1-lam**(2*h))/(1-lam**2))
    y=X@np.array([1.0,-0.5,0.3,0.2][:k])+mu[:,None]+e
    M=np.ones((N,T),bool)
    if miss=="contig":     # each panel observed over one run of consecutive grid periods
        for i in range(N):
            a=rng.integers(0,2); b=T-rng.integers(0,2); M[i,:a]=False; M[i,b:]=False
    elif miss=="holes":
        M=rng.uniform(size=(N,T))>0.2
        for i in range(N):
            if M[i].sum()<3: M[i,:3]=True
    # make sure every grid period is observed by someone and each pair of periods too
    return X,y,M
