"""
MATCHED OMEGA TEST
Pure Kuramoto with SAME omega distribution as fold.
Not random — derived from fold tau dynamics.

If fold still wins: advantage is structural, not frequency-based.
If they tie: fold advantage was just the omega structure.
"""
import numpy as np

rng = np.random.default_rng(42)
K=-1.5; alpha=3.0; dt=0.05; steps=5000; N=200

print("=" * 65)
print("MATCHED OMEGA TEST")
print("Pure Kuramoto with fold-derived omega distribution")
print("=" * 65)

# Step 1: Run fold to equilibrium, record final omega distribution
print("\nStep 1: Recording fold omega distribution at convergence...")

def get_fold_omegas(N, steps, dt, alpha):
    """Run fold to near-equilibrium, return final omega values"""
    theta = rng.uniform(0, 2*np.pi, (N, 3))
    tau   = rng.uniform(0, 1.0, (N, 3))
    for _ in range(steps):
        dtau = 1.0 - 0.3*tau - alpha*np.maximum(0, tau-1.0)
        tau  = np.clip(tau + dtau*dt, 0, None)
        omega = 2*np.pi * np.clip(tau, 0, 1.0)
        s01 = np.sin(theta[:,1]-theta[:,0])
        s02 = np.sin(theta[:,2]-theta[:,0])
        s10 = np.sin(theta[:,0]-theta[:,1])
        s12 = np.sin(theta[:,2]-theta[:,1])
        s20 = np.sin(theta[:,0]-theta[:,2])
        s21 = np.sin(theta[:,1]-theta[:,2])
        dtheta = omega + K*np.stack([s01+s02,s10+s12,s20+s21],axis=1)
        theta += dtheta*dt
    # Return final omega values
    final_omega = 2*np.pi * np.clip(tau, 0, 1.0)
    return final_omega

fold_omegas = get_fold_omegas(N, steps, dt, alpha)
print(f"Fold omega stats:")
print(f"  Mean: {fold_omegas.mean():.4f}")
print(f"  Std:  {fold_omegas.std():.4f}")
print(f"  Min:  {fold_omegas.min():.4f}")
print(f"  Max:  {fold_omegas.max():.4f}")

# Step 2: Run all three systems
print("\nStep 2: Running three systems, 200 trials each...")

def run_batch(N, steps, dt, K, alpha, mode='fold', matched_omegas=None):
    theta = rng.uniform(0, 2*np.pi, (N, 3))
    tau   = rng.uniform(0, 1.0, (N, 3))
    
    if mode == 'fold':
        omega_fixed = None
    elif mode == 'random':
        omega_fixed = rng.uniform(0.5, 2.0, (N, 3))
    elif mode == 'matched':
        # Sample from fold omega distribution
        idx = rng.integers(0, len(matched_omegas), (N, 3))
        omega_fixed = matched_omegas.flatten()[idx]
    
    for _ in range(steps):
        if mode == 'fold':
            dtau = 1.0 - 0.3*tau - alpha*np.maximum(0, tau-1.0)
            tau  = np.clip(tau + dtau*dt, 0, None)
            omega = 2*np.pi * np.clip(tau, 0, 1.0)
        else:
            omega = omega_fixed
            
        s01 = np.sin(theta[:,1]-theta[:,0])
        s02 = np.sin(theta[:,2]-theta[:,0])
        s10 = np.sin(theta[:,0]-theta[:,1])
        s12 = np.sin(theta[:,2]-theta[:,1])
        s20 = np.sin(theta[:,0]-theta[:,2])
        s21 = np.sin(theta[:,1]-theta[:,2])
        dtheta = omega + K*np.stack([s01+s02,s10+s12,s20+s21],axis=1)
        theta += dtheta*dt
        
    ops = np.abs(np.sum(np.exp(1j*theta), axis=1)) / 3
    return ops

fold_ops    = run_batch(N, steps, dt, K, alpha, 'fold')
random_ops  = run_batch(N, steps, dt, K, alpha, 'random')
matched_ops = run_batch(N, steps, dt, K, alpha, 'matched', fold_omegas)

fn = np.sum(fold_ops    < 0.15)
rn = np.sum(random_ops  < 0.15)
mn = np.sum(matched_ops < 0.15)

print(f"\nRESULTS:")
print(f"{'System':>20}  {'Neutral':>8}  {'Mean op':>8}  {'Std op':>8}")
print(f"{'-'*20}  {'-'*8}  {'-'*8}  {'-'*8}")
print(f"{'Fold (full)':>20}  {fn:>6}/{N}  {fold_ops.mean():>8.4f}  {fold_ops.std():>8.4f}")
print(f"{'Pure (random ω)':>20}  {rn:>6}/{N}  {random_ops.mean():>8.4f}  {random_ops.std():>8.4f}")
print(f"{'Pure (matched ω)':>20}  {mn:>6}/{N}  {matched_ops.mean():>8.4f}  {matched_ops.std():>8.4f}")

print()
print("=" * 65)
print("VERDICT")
print("=" * 65)

if fn > mn and fn > rn:
    print(f"""
FOLD STILL WINS with matched omega. ✓

Fold:    {fn}/{N}
Matched: {mn}/{N}  
Random:  {rn}/{N}

The fold advantage is NOT due to omega structure alone.
The tau accumulation dynamics provide genuine additional
basin-shaping beyond what the frequency distribution gives.

CLAIM UPGRADED:
"The fold advantage persists when pure Kuramoto is given
 the same frequency distribution as fold dynamics. The
 structural contribution of fold is independent of its
 frequency spectrum."

This is the strongest possible result.
""")
elif fn == mn:
    print(f"""
TIED with matched omega.

Fold:    {fn}/{N}
Matched: {mn}/{N}

The fold advantage comes ENTIRELY from omega structure.
The tau dynamics don't add beyond the frequencies.

HONEST CLAIM:
"Fold dynamics produce a characteristic frequency
 distribution that biases toward color neutrality.
 The advantage is mediated through omega, not through
 additional dynamical structure."

Still interesting — fold produces a BETTER omega distribution.
But the claim needs to be more careful.
""")
else:
    print(f"""
Matched beats or ties fold in some metrics.
Fold:    {fn}/{N}
Matched: {mn}/{N}

Detailed analysis needed.
""")

