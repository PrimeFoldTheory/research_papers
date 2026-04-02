"""
ASYMMETRIC J STRESS TEST
Does 1/r² survive when transport is not perfectly symmetric?

In real fold dynamics, J_ij may differ from J_ji because:
- Φ (fold density) varies spatially
- τ̄ biases flow direction
- κ modulates local transport strength

Test: replace J_ij = -D(m_j - m_i) with
      J_ij = -D(m_j - m_i) * f_ij
where f_ij ≠ f_ji (asymmetric factor)

Three asymmetry types:
A) Random multiplicative noise (±20%, ±50%, ±80%)
B) Gradient-biased: flow easier downhill
C) Density-biased: high-m nodes resist inflow

If g(r) ~ r^{-2} survives all three: robust result.
If it breaks: symmetry is load-bearing.
"""
import numpy as np
from collections import defaultdict, deque
import scipy.sparse as sp

np.random.seed(42)

def run_asymmetric(L, asymmetry_type='noise', strength=0.2, steps=8000):
    N = L**3
    
    # Build adjacency
    rows, cols = [], []
    for x in range(L):
        for y in range(L):
            for z in range(L):
                i = x*L*L+y*L+z
                for dx,dy,dz in [(1,0,0),(-1,0,0),(0,1,0),
                                  (0,-1,0),(0,0,1),(0,0,-1)]:
                    nx,ny,nz=x+dx,y+dy,z+dz
                    if 0<=nx<L and 0<=ny<L and 0<=nz<L:
                        rows.append(i)
                        cols.append(nx*L*L+ny*L+nz)
    
    rows = np.array(rows); cols = np.array(cols)
    n_edges = len(rows)
    
    source = (L//2)*L*L+(L//2)*L+(L//2)
    m = np.zeros(N); m[source] = 1000.0
    
    # Asymmetric transport weights f_ij
    if asymmetry_type == 'noise':
        # Random multiplicative: f_ij = 1 + ε_ij where ε ~ U(-s, s)
        f_weights = 1.0 + strength * (2*np.random.rand(n_edges) - 1)
    elif asymmetry_type == 'gradient_bias':
        # Flow easier from high to low m (initial)
        # f_ij = 1 + s if m_j < m_i else 1 - s
        # At start m is zero except source — use position as proxy
        src_xyz = np.array([L//2, L//2, L//2])
        node_xyz = np.array([[i//(L*L), (i//L)%L, i%L] for i in range(N)])
        dist_to_src = np.sqrt(np.sum((node_xyz - src_xyz)**2, axis=1))
        # f_ij: easier to flow away from source
        f_weights = np.where(dist_to_src[cols] > dist_to_src[rows],
                             1.0 + strength, 1.0 - strength)
    elif asymmetry_type == 'density_bias':
        # Will be updated each step based on current m
        f_weights = np.ones(n_edges)
    
    # Run diffusion with asymmetric transport
    dt = 0.05 / 6  # stability
    
    for step in range(steps):
        if asymmetry_type == 'density_bias' and step % 500 == 0:
            # Update: flow harder into high-m nodes
            m_norm = m / (m.max() + 1e-10)
            f_weights = 1.0 - strength * m_norm[cols]
            f_weights = np.clip(f_weights, 0.1, 2.0)
        
        # Compute: dm_i = Σ_j f_ji * D * (m_j - m_i)
        # = D * Σ_j [f_ji * m_j - f_ji * m_i]
        # Build sparse matrix with asymmetric weights
        # A[i,j] = f_ij (contribution of j to i)
        flow = f_weights * (m[cols] - m[rows])  # f_ij*(m_j - m_i) along each edge
        dm = np.bincount(rows, weights=flow, minlength=N)
        dm[source] = 0
        m += dt * dm
        m = np.clip(m, 0, None)
        m[source] = 1000.0
    
    # BFS + fit
    adj2 = defaultdict(list)
    for r,c in zip(rows,cols):
        adj2[r].append(c)
    
    dist=[-1]*N; dist[source]=0; q=deque([source])
    while q:
        u=q.popleft()
        for v in adj2[u]:
            if dist[v]==-1: dist[v]=dist[u]+1; q.append(v)
    
    sg = defaultdict(list)
    for i in range(N):
        d=dist[i]
        if 0<d<=L//2-1:
            g_=max(abs(m[i]-m[j]) for j in adj2[i]) if adj2[i] else 0
            sg[d].append(g_)
    
    ds=sorted(sg.keys())
    gs=[np.mean(sg[d]) for d in ds]
    
    idx=[i for i,d in enumerate(ds) if 2<=d<=len(ds)-2 and gs[i]>1e-6]
    if len(idx)<3: return 0.0
    sl,_=np.polyfit(np.log([ds[i] for i in idx]),
                    np.log([gs[i] for i in idx]),1)
    return sl

print("="*60)
print("ASYMMETRIC J STRESS TEST")
print("Does 1/r² survive broken transport symmetry?")
print("="*60)
print(f"\n{'Test':>30} {'g exponent':>11} {'err vs -2':>10} {'verdict':>10}")
print("-"*65)

# Baseline symmetric
from scipy.sparse import csr_matrix

def run_symmetric(L, steps=8000):
    N=L**3
    rows,cols=[],[]
    for x in range(L):
        for y in range(L):
            for z in range(L):
                i=x*L*L+y*L+z
                for dx,dy,dz in [(1,0,0),(-1,0,0),(0,1,0),
                                  (0,-1,0),(0,0,1),(0,0,-1)]:
                    nx,ny,nz=x+dx,y+dy,z+dz
                    if 0<=nx<L and 0<=ny<L and 0<=nz<L:
                        rows.append(i); cols.append(nx*L*L+ny*L+nz)
    rows=np.array(rows); cols=np.array(cols)
    A=csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(N,N))
    deg=np.array(A.sum(axis=1)).flatten()
    source=(L//2)*L*L+(L//2)*L+(L//2)
    m=np.zeros(N); m[source]=1000.0
    dt=0.05/deg.max()
    for _ in range(steps):
        dm=A@m-deg*m; dm[source]=0
        m+=dt*dm; m=np.clip(m,0,None); m[source]=1000.0
    adj2=defaultdict(list)
    for r,c in zip(rows,cols): adj2[r].append(c)
    dist=[-1]*N; dist[source]=0; q=deque([source])
    while q:
        u=q.popleft()
        for v in adj2[u]:
            if dist[v]==-1: dist[v]=dist[u]+1; q.append(v)
    sg=defaultdict(list)
    for i in range(N):
        d=dist[i]
        if 0<d<=L//2-1:
            g_=max(abs(m[i]-m[j]) for j in adj2[i]) if adj2[i] else 0
            sg[d].append(g_)
    ds=sorted(sg.keys()); gs=[np.mean(sg[d]) for d in ds]
    idx=[i for i,d in enumerate(ds) if 2<=d<=len(ds)-2 and gs[i]>1e-6]
    if len(idx)<3: return 0.0
    sl,_=np.polyfit(np.log([ds[i] for i in idx]),
                    np.log([gs[i] for i in idx]),1)
    return sl

L = 20  # fast but meaningful

sg_sym = run_symmetric(L)
err = abs(sg_sym+2); v = "✓" if err<0.1 else "~"
print(f"  {'Symmetric (baseline)':>28}  {sg_sym:>11.4f} {err:>10.4f} {v:>10}")

# Asymmetric tests
tests = [
    ('noise', 0.10, 'Random ±10%'),
    ('noise', 0.20, 'Random ±20%'),
    ('noise', 0.50, 'Random ±50%'),
    ('noise', 0.80, 'Random ±80%'),
    ('gradient_bias', 0.20, 'Gradient-biased ±20%'),
    ('gradient_bias', 0.50, 'Gradient-biased ±50%'),
    ('density_bias', 0.20, 'Density-biased ±20%'),
    ('density_bias', 0.50, 'Density-biased ±50%'),
]

results = [(sg_sym, 'symmetric')]
for atype, strength, label in tests:
    sg = run_asymmetric(L, atype, strength)
    err = abs(sg+2)
    if err < 0.15:   v = "✓ survives"
    elif err < 0.4:  v = "~ weakened"
    else:            v = "✗ breaks"
    print(f"  {label:>28}  {sg:>11.4f} {err:>10.4f} {v:>10}")
    results.append((sg, label))

print("\n" + "="*60)
print("VERDICT")
print("="*60)
survived = [(sg,l) for sg,l in results if abs(sg+2)<0.15 and l!='symmetric']
weakened = [(sg,l) for sg,l in results if 0.15<=abs(sg+2)<0.4]
broken   = [(sg,l) for sg,l in results if abs(sg+2)>=0.4 and l!='symmetric']

print(f"\n  Survives (<0.15 err): {len(survived)}/{len(tests)}")
print(f"  Weakened (0.15-0.4):  {len(weakened)}/{len(tests)}")
print(f"  Breaks   (>0.4 err):  {len(broken)}/{len(tests)}")

if len(broken) == 0:
    print("\n  1/r² ROBUST under all asymmetry types tested.")
    print("  Symmetric transport is NOT required.")
    print("  The inverse-square law is a topological consequence,")
    print("  not an artifact of transport symmetry.")
elif len(survived) > len(broken):
    print("\n  1/r² PARTIALLY ROBUST.")
    print("  Survives moderate asymmetry, degrades under extreme perturbation.")
    if broken:
        print(f"  Breaks at: {[l for _,l in broken]}")
else:
    print("\n  1/r² FRAGILE under asymmetric transport.")
    print("  Symmetric J is load-bearing.")
    print("  The theory needs additional constraints to hold.")

