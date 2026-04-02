"""
N-STATE GENERALIZATION TEST
Honest version: not just confirming 2π/N spacing (known Kuramoto result)
but testing whether fold TAU ADVANTAGE generalizes to N>3.

For each N: fold vs matched-omega Kuramoto
Does fold still outperform at N=4,5,6?
"""
import numpy as np

rng = np.random.default_rng(42)
K=-1.5; alpha=3.0; dt=0.05; steps=6000; M=150

def run_fold_N(N, M, steps, dt, K, alpha):
    theta = rng.uniform(0, 2*np.pi, (M, N))
    tau   = rng.uniform(0, 1.0, (M, N))
    for _ in range(steps):
        dtau = 1.0 - 0.3*tau - alpha*np.maximum(0, tau-1.0)
        tau  = np.clip(tau + dtau*dt, 0, None)
        omega = 2*np.pi * np.clip(tau, 0, 1.0)
        dtheta = omega.copy()
        for i in range(N):
            for j in range(N):
                if j != i:
                    dtheta[:,i] += K * np.sin(theta[:,j] - theta[:,i])
        theta += dtheta * dt
    # Order parameter for N-state: |sum e^{iθ}|/N = 0 is splay state
    ops = np.abs(np.sum(np.exp(1j*theta), axis=1)) / N
    final_omega = 2*np.pi * np.clip(tau, 0, 1.0)
    return ops, final_omega

def run_matched_N(N, M, steps, dt, K, matched_omegas):
    theta = rng.uniform(0, 2*np.pi, (M, N))
    # Use fold's omega distribution
    omega_fixed = np.full((M, N), matched_omegas.mean())
    for _ in range(steps):
        dtheta = omega_fixed.copy()
        for i in range(N):
            for j in range(N):
                if j != i:
                    dtheta[:,i] += K * np.sin(theta[:,j] - theta[:,i])
        theta += dtheta * dt
    ops = np.abs(np.sum(np.exp(1j*theta), axis=1)) / N
    return ops

def run_random_N(N, M, steps, dt, K):
    theta = rng.uniform(0, 2*np.pi, (M, N))
    omega_fixed = rng.uniform(0.5, 2.0, (M, N))
    for _ in range(steps):
        dtheta = omega_fixed.copy()
        for i in range(N):
            for j in range(N):
                if j != i:
                    dtheta[:,i] += K * np.sin(theta[:,j] - theta[:,i])
        theta += dtheta * dt
    ops = np.abs(np.sum(np.exp(1j*theta), axis=1)) / N
    return ops

print("N-STATE GENERALIZATION")
print("Fold vs Matched-ω vs Random-ω Kuramoto")
print("Threshold: op < 0.15 = splay state (2π/N spacing)")
print()
print(f"{'N':>3}  {'Fold':>10}  {'Matched':>10}  {'Random':>10}  {'Fold=Matched?':>14}  {'Expected spacing':>17}")
print(f"{'-'*3}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*14}  {'-'*17}")

for N in range(2, 7):
    fold_ops, fold_omega = run_fold_N(N, M, steps, dt, K, alpha)
    matched_ops = run_matched_N(N, M, steps, dt, K, fold_omega)
    random_ops  = run_random_N(N, M, steps, dt, K)

    fn = np.sum(fold_ops    < 0.15)
    mn = np.sum(matched_ops < 0.15)
    rn = np.sum(random_ops  < 0.15)

    tied = abs(fn - mn) <= 5  # within 5/150
    spacing = f"2π/{N} = {360/N:.0f}°"

    print(f"{N:>3}  {fn:>7}/{M}  {mn:>7}/{M}  {rn:>7}/{M}  "
          f"{'✓ tied' if tied else '✗ differs':>14}  {spacing:>17}")

print()
print("INTERPRETATION:")
print("""
If fold ≈ matched for all N:
  → advantage is always mediated through ω equalization
  → the mechanism generalizes cleanly
  → fold is a universal ω-organizer, not N-specific

If fold > matched at some N:
  → additional dynamical contribution beyond ω
  → more interesting but needs explanation

If results degrade at higher N:
  → 3-state result is special, not general
  → AI implications need to be qualified
""")

