"""
FAST DIFFUSION using numpy vectorized ops — no Python loops.
"""
import numpy as np
from collections import defaultdict, deque
import scipy.sparse as sp
import time

np.random.seed(42)

def run_fast(L, steps=5000, periodic=False):
    N = L**3
    print(f"  L={L} N={N} ({'periodic' if periodic else 'open'})...",end='',flush=True)
    t0=time.time()
    
    # Build sparse adjacency matrix
    rows,cols=[],[]
    deg=np.zeros(N)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                i=x*L*L+y*L+z
                for dx,dy,dz in [(1,0,0),(-1,0,0),(0,1,0),
                                  (0,-1,0),(0,0,1),(0,0,-1)]:
                    if periodic:
                        nx,ny,nz=(x+dx)%L,(y+dy)%L,(z+dz)%L
                        j=nx*L*L+ny*L+nz
                    else:
                        nx,ny,nz=x+dx,y+dy,z+dz
                        if not(0<=nx<L and 0<=ny<L and 0<=nz<L): continue
                        j=nx*L*L+ny*L+nz
                    rows.append(i); cols.append(j); deg[i]+=1
    
    A=sp.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(N,N))
    # Laplacian action: L@m = A@m - deg*m
    
    source=(L//2)*L*L+(L//2)*L+(L//2)
    m=np.zeros(N); m[source]=1000.0
    
    dt=0.1/deg.max()  # stability
    for _ in range(steps):
        dm = A@m - deg*m  # discrete Laplacian
        dm[source]=0
        m += dt*dm
        m=np.clip(m,0,None)
        m[source]=1000.0
    
    print(f" {time.time()-t0:.1f}s",flush=True)
    
    # BFS
    adj2=defaultdict(list)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                i=x*L*L+y*L+z
                for dx,dy,dz in [(1,0,0),(-1,0,0),(0,1,0),
                                  (0,-1,0),(0,0,1),(0,0,-1)]:
                    if periodic:
                        nx,ny,nz=(x+dx)%L,(y+dy)%L,(z+dz)%L
                    else:
                        nx,ny,nz=x+dx,y+dy,z+dz
                        if not(0<=nx<L and 0<=ny<L and 0<=nz<L): continue
                    adj2[i].append(nx*L*L+ny*L+nz)
    
    dist=[-1]*N; dist[source]=0; q=deque([source])
    while q:
        u=q.popleft()
        for v in adj2[u]:
            if dist[v]==-1: dist[v]=dist[u]+1; q.append(v)
    
    # Shells — vectorized
    d_arr=np.array(dist)
    sm=defaultdict(list); sg=defaultdict(list)
    for d in range(1, L//2):
        idx=np.where(d_arr==d)[0]
        if len(idx)==0: continue
        sm[d]=list(m[idx])
        for i in idx:
            if adj2[i]:
                g_=max(abs(m[i]-m[j]) for j in adj2[i])
                sg[d].append(g_)
    
    ds=sorted(sm.keys())
    ms=[np.mean(sm[d]) for d in ds]
    gs=[np.mean(sg[d]) for d in ds]
    
    def fit(xs,ys,dmin=2):
        idx=[i for i,d in enumerate(xs) if dmin<=d<=len(xs)-2 and ys[i]>1e-6]
        if len(idx)<3: return 0.0
        sl,_=np.polyfit(np.log([xs[i] for i in idx]),
                        np.log([ys[i] for i in idx]),1)
        return sl
    
    return fit(ds,ms), fit(ds,gs), ds, ms, gs

print("="*55)
print("FAST DISCRETE GRAVITY: L=15,20,25,30")
print("Vectorized sparse ops — exact same physics")
print("="*55)
print(f"\n{'L':>4} {'BC':>8} {'m~r^n':>9} {'g~r^n':>9} {'g err':>7}")
print("-"*48)

all_results=[]
for L,periodic in [(15,False),(20,False),(25,False),(30,False),
                   (20,True),(30,True)]:
    sm_,sg_,ds,ms,gs=run_fast(L,steps=8000,periodic=periodic)
    bc='periodic' if periodic else 'open'
    print(f"  {L:>2}  {bc:>8}  {sm_:>9.4f}  {sg_:>9.4f}  {abs(sg_+2):>7.4f}")
    all_results.append((L,bc,sm_,sg_))

print("\n"+"="*55)
print("TREND: m(r) slope converging to -1?")
print("="*55)
open_r=[(L,sm,sg) for L,bc,sm,sg in all_results if bc=='open' and sm<-0.5]
if len(open_r)>=2:
    Ls=np.array([r[0] for r in open_r],dtype=float)
    sms=[r[1] for r in open_r]
    trend,_=np.polyfit(np.log(Ls),sms,1)
    print(f"\nm slope values: {[f'{r[1]:.4f}' for r in open_r]}")
    print(f"Trend per log(L): {trend:+.4f}")
    converging = trend < -0.1
    print(f"Converging toward -1: {converging}")
    if converging:
        for Lext in [50,100]:
            ext=np.polyval([trend,_],np.log(Lext))
            print(f"  Extrapolated L={Lext}: m~r^{ext:.3f}")

print("\ng(r) across sizes:")
for L,bc,sm,sg in all_results:
    if bc=='open':
        print(f"  L={L}: {sg:.4f}  err={abs(sg+2):.4f}")

