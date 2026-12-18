from pathlib import Path
import time, warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from utils.evaluation import prediction_summary
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
SEED=425
MAX_USERS=1800
MAX_ITEMS=1200
MIN_USER_RATINGS=8
TEST_FRACTION=.20
K_NEIGHBORS=10
CLUSTER_COUNTS=[5,10,20]
HERE=Path(__file__).resolve().parent
ROOT=next((p for p in [HERE,*HERE.parents] if (p/'dataset'/'ratings.csv').exists()),None)
if ROOT is None:
    raise SystemExit('ERROR: Put the project folders (with utils/) in AIE425_Project (with dataset/ratings.csv).')
DATA=ROOT/'dataset'/'ratings.csv'
OUT=ROOT/'results'/'section 3 results'; OUT.mkdir(parents=True,exist_ok=True)
FIG=OUT/'figures'; FIG.mkdir(parents=True,exist_ok=True)

def load_data():
    print(f'Loading {DATA} ...')
    raw=pd.read_csv(DATA)
    original=list(raw.columns)
    norm={str(c).strip().lower().replace(' ','_'):c for c in original}
    def find(candidates):
        for c in candidates:
            if c in norm: return norm[c]
        return None
    uc=find(['user_id','userid','user','user-id','reviewer_id','customer_id'])
    ic=find(['book_id','item_id','movie_id','movieid','itemid','isbn','product_id','bookid'])
    rc=find(['rating','ratings','score','user_rating'])
    if not (uc and ic and rc):
        raise ValueError('Could not identify user/item/rating columns in ratings.csv. Found columns: '+', '.join(map(str,original))+'. Expected examples: userId/movieId/rating or user_id/book_id/rating.')
    df=raw[[uc,ic,rc]].copy(); df.columns=['user_id','item_id','rating']; df=df.dropna()
    df['rating']=pd.to_numeric(df['rating'],errors='coerce'); df=df.dropna(subset=['rating'])
    # Preserve the dataset's rating scale; discard non-positive ratings only.
    df=df[df.rating>0].drop_duplicates(['user_id','item_id'],keep='last')
    active=df.user_id.value_counts(); df=df[df.user_id.isin(active[active>=MIN_USER_RATINGS].index)]
    popular=df.item_id.value_counts().head(MAX_ITEMS).index; df=df[df.item_id.isin(popular)]
    chosen=df.user_id.value_counts().sort_values(ascending=False).head(MAX_USERS).index; df=df[df.user_id.isin(chosen)].copy()
    counts=df.user_id.value_counts(); df=df[df.user_id.isin(counts[counts>=5].index)].copy()
    users=np.sort(df.user_id.unique()); items=np.sort(df.item_id.unique())
    um={v:i for i,v in enumerate(users)}; im={v:i for i,v in enumerate(items)}
    df['u']=df.user_id.map(um).astype(np.int32); df['i']=df.item_id.map(im).astype(np.int32)
    # Deterministic per-user split; each retained user keeps at least 2 train ratings.
    rng=np.random.default_rng(SEED); test_mask=np.zeros(len(df),dtype=bool)
    for u, inds in df.groupby('u',sort=False).indices.items():
        inds=np.asarray(inds); rng.shuffle(inds); n=max(1,int(round(len(inds)*TEST_FRACTION)))
        if len(inds)-n<2: n=max(0,len(inds)-2)
        test_mask[inds[:n]]=True
    train=df.iloc[np.flatnonzero(~test_mask)].copy(); test=df.iloc[np.flatnonzero(test_mask)].copy()
    # Reproducible bounded evaluation set for practical laptop runtime.
    if len(test)>5000: test=test.sample(5000,random_state=SEED).copy()
    shape=(len(users),len(items))
    R=sp.csr_matrix((train.rating.to_numpy(float),(train.u,train.i)),shape=shape)
    M=sp.csr_matrix((np.ones(len(train)),(train.u,train.i)),shape=shape)
    sums=np.asarray(R.sum(axis=1)).ravel(); cnt=np.asarray(M.sum(axis=1)).ravel(); means=sums/np.maximum(cnt,1)
    C=R.copy(); C.data=C.data-np.repeat(means,np.diff(C.indptr))
    raters=[R[:,i].tocoo() for i in range(R.shape[1])]
    print(f'Columns detected: user={uc}, item={ic}, rating={rc}')
    print(f'Working subset: {shape[0]} users x {shape[1]} items; train={len(train)}, test={len(test)}')
    return df,train,test,R,M,C,means,users,items,raters

def similarities(C,M):
    """Mean-centred cosine over co-rated coordinates; >=2 co-ratings required."""
    t=time.perf_counter(); dot=(C@C.T).toarray(); co=(M@M.T).toarray()
    sq=C.copy(); sq.data **= 2
    left=(sq@M.T).toarray(); right=(M@sq.T).toarray()
    den=np.sqrt(np.maximum(left,0)*np.maximum(right,0))
    sim=np.divide(dot,den,out=np.zeros_like(dot),where=(den>1e-12)&(co>=2))
    np.fill_diagonal(sim,0); elapsed=time.perf_counter()-t
    return sim,co,elapsed

def cluster_features(R,M,max_features=250):
    pop=np.asarray(M.sum(axis=0)).ravel(); cols=np.argsort(pop)[-min(max_features,R.shape[1]):]
    X=R[:,cols].toarray().astype(np.float32); mask=M[:,cols].toarray().astype(bool)
    means=np.asarray(R.sum(axis=1)).ravel()/np.maximum(np.asarray(M.sum(axis=1)).ravel(),1)
    X[mask]-=np.repeat(means,mask.sum(axis=1)); X/=np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-8)
    return X

def fit_clusters(R,M,k):
    X=cluster_features(R,M); t=time.perf_counter()
    model=KMeans(n_clusters=k,random_state=SEED,n_init=10,max_iter=100).fit(X)
    fit=time.perf_counter()-t
    sil=silhouette_score(X,model.labels_,sample_size=min(1000,len(X)),random_state=SEED) if len(X)>k else np.nan
    return model.labels_,model.inertia_,sil,fit

def predict_one(u,item,R,means,sim_row,raters,allowed=None,k=K_NEIGHBORS,relax=0,labels=None):
    # Candidates have rated the target item. k is a maximum; only positive usable neighbors count.
    col=raters[item]; cand=col.row; vals=col.data
    keep=cand!=u; cand=cand[keep]; vals=vals[keep]
    if len(cand)==0:return np.nan,0
    scores=sim_row[cand]; keep=scores>0; cand=cand[keep]; vals=vals[keep]; scores=scores[keep]
    if len(cand)==0:return np.nan,0
    if allowed is not None:
        inside=np.isin(cand,allowed); in_idx=np.flatnonzero(inside); out_idx=np.flatnonzero(~inside)
        in_idx=in_idx[np.argsort(scores[in_idx])[::-1]]
        out_idx=out_idx[np.argsort(scores[out_idx])[::-1]]
        chosen=np.r_[in_idx[:k],out_idx[:max(0,min(relax,k-len(in_idx[:k])))]]
        # For strict clustering relax=0; boundary relaxation fills unused slots with outside neighbors.
        chosen=chosen[np.argsort(scores[chosen])[::-1]][:k]
    else: chosen=np.argsort(scores)[::-1][:k]
    if len(chosen)==0:return np.nan,0
    s=scores[chosen]; users=cand[chosen]; ratings=vals[chosen]
    den=np.sum(np.abs(s))
    if den<=1e-12:return np.nan,0
    return float(np.clip(means[u]+np.sum(s*(ratings-means[users]))/den,1,5)),len(chosen)

def evaluate(test,R,means,sim,raters,labels=None,relax=0,k=K_NEIGHBORS):
    actual=[];pred=[];used=[]
    for row in test.itertuples(index=False):
        u=int(row.u); item=int(row.i); allowed=None if labels is None else np.flatnonzero(labels==labels[u])
        p,n=predict_one(u,item,R,means,sim[u],raters,allowed,k,relax,labels)
        actual.append(float(row.rating));pred.append(p);used.append(n)
    p=np.asarray(pred)
    return prediction_summary(actual,p),p

def user_neighbors(u,sim,labels=None,k=10):
    scores=sim[u].copy(); scores[u]=-np.inf
    if labels is not None: scores[labels!=labels[u]]=-np.inf
    idx=np.flatnonzero(np.isfinite(scores)&(scores>0)); idx=idx[np.argsort(scores[idx])[::-1]][:k]
    return idx

def save(df,name):
    path=OUT/name; df.to_csv(path,index=False); print('Saved:',path); return path

def write_note(name,text):
    (OUT/name).write_text(text,encoding='utf-8')
