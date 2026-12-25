"""Classical baselines implemented with NumPy/Pillow to respect Windows App Control.
HOG blocks, linear hinge-loss SVM trained by SGD, bootstrap CART random forest.
SVM sigmoid margins are ranking scores, not calibrated probabilities.
"""
import numpy as np
from PIL import Image

def hog(im):
    a=np.asarray(im.convert("L").resize((64,64),Image.Resampling.BILINEAR),dtype=np.float32)/255
    gy,gx=np.gradient(a); mag=np.hypot(gx,gy); angle=(np.arctan2(gy,gx)*180/np.pi)%180
    b=angle/20; lo=np.floor(b).astype(int)%9; frac=b-np.floor(b)
    yy,xx=np.indices(a.shape); cell=(yy//8)*8+xx//8
    hist=np.bincount((cell*9+lo).ravel(),weights=(mag*(1-frac)).ravel(),minlength=576)+np.bincount((cell*9+(lo+1)%9).ravel(),weights=(mag*frac).ravel(),minlength=576)
    hist=hist.reshape(8,8,9)
    blocks=np.concatenate([hist[:7,:7],hist[:7,1:],hist[1:,:7],hist[1:,1:]],axis=2)
    blocks/=np.sqrt(np.sum(blocks**2,axis=2,keepdims=True)+1e-6)
    blocks=np.minimum(blocks,.2); blocks/=np.sqrt(np.sum(blocks**2,axis=2,keepdims=True)+1e-6)
    return blocks.astype(np.float32).ravel()

class LinearHingeSVM:
    def __init__(self,epochs=30,seed=20261207): self.epochs=epochs; self.seed=seed
    def fit(self,x,y):
        x=np.asarray(x,np.float32); y=np.asarray(y,int)
        self.mean=x.mean(0); self.std=np.maximum(x.std(0),.05); x=(x-self.mean)/self.std
        rng=np.random.default_rng(self.seed); self.w=np.zeros(x.shape[1],np.float32); self.b=0.
        t=2*y-1; c=np.bincount(y,minlength=2); wt=len(y)/(2*c)
        for epoch in range(self.epochs):
            order=rng.permutation(len(y)); lr=.015/(1+epoch*.09)
            for a in range(0,len(y),128):
                i=order[a:a+128]; z=x[i]; margin=t[i]*(z@self.w+self.b); mask=margin<1
                v=wt[y[i]]*t[i]*mask
                self.w-=lr*(.001*self.w-(z.T@v)/len(i)); self.b+=lr*v.mean()
        return self
    def predict_proba(self,x):
        z=((x-self.mean)/self.std)@self.w+self.b; p=1/(1+np.exp(-np.clip(z,-35,35)))
        return np.c_[1-p,p]

class RandomForest:
    def __init__(self,n_trees=40,max_depth=10,seed=20261207):
        self.n_trees=n_trees; self.max_depth=max_depth; self.seed=seed
    def fit(self,x,y):
        self.trees=[]; x=np.asarray(x,np.float32); y=np.asarray(y,int)
        rng=np.random.default_rng(self.seed); d=x.shape[1]; n=len(y)
        def grow(idx,depth):
            yy=y[idx]; prob=float(yy.mean())
            if depth>=self.max_depth or len(idx)<20 or prob==0 or prob==1: return (prob,)
            best=None; parent=2*prob*(1-prob)
            for j in rng.choice(d,size=min(24,d),replace=False):
                v=x[idx,j]
                for t in np.quantile(v,[.25,.5,.75]):
                    left=v<=t; nl=int(left.sum()); nr=len(idx)-nl
                    if min(nl,nr)<8: continue
                    pl=yy[left].mean(); pr=yy[~left].mean(); gain=parent-(nl*2*pl*(1-pl)+nr*2*pr*(1-pr))/len(idx)
                    if best is None or gain>best[0]: best=(gain,int(j),float(t),left)
            if best is None or best[0]<=0: return (prob,)
            _,j,t,left=best
            return (j,t,grow(idx[left],depth+1),grow(idx[~left],depth+1))
        # Equal-class bootstrap preserves minority representation.
        pools=[np.flatnonzero(y==c) for c in (0,1)]
        for _ in range(self.n_trees):
            idx=np.r_[rng.choice(pools[0],n//2,replace=True),rng.choice(pools[1],n-n//2,replace=True)]
            self.trees.append(grow(idx,0))
        return self
    def predict_proba(self,x):
        x=np.asarray(x,np.float32); p=np.zeros(len(x))
        for tree in self.trees:
            def walk(t,idx):
                if not len(idx): return
                if len(t)==1: p[idx]+=t[0]; return
                j,threshold,L,R=t; left=x[idx,j]<=threshold; walk(L,idx[left]);walk(R,idx[~left])
            walk(tree,np.arange(len(x)))
        p/=len(self.trees);return np.c_[1-p,p]
