"""
IS TAU EQUILIBRATION TO IDENTICAL VALUES A FEATURE OR ARTIFACT?

Our symmetric setup: equal rates, equal inputs → all tau → same value
Real fold network: heterogeneous rates, asymmetric inputs

Test: does heterogeneous fold still self-tune to useful omega?
Or does the self-tuning only work in symmetric setups?
"""
import numpy as np

rng = np.random.default_rng(42)
K=-1.5; dt=0.05; steps=5000; N=200

print("=" * 65)
print("TAU EQUILIBRATION: FEATURE OR ARTIFACT?")
print("=" * 65)

print("""
Our previous result:
  All tau → 1.0 exactly → all omega → 2π exactly
  Zero variance. Perfect uniformity.

This was a SYMMETRIC setup:
  - Equal accumulation rates (γ=1.0 for all nodes)
  - Equal inputs (1.0 for all nodes)
  - Same threshold κ=1.0 for all

In a real heterogeneous fold network:
  - Different rates per node
  - Different inputs
  - Possibly different thresholds

Does self-tuning survive heterogeneity?
""")

def run_heterogeneous(N, steps, dt, K, alpha=3.0,
                      rate_spread=0.5, input_spread=0.5):
    """Fold with heterogeneous rates and inputs"""
    theta = rng.uniform(0, 2*np.pi, (N, 3))
    tau   = rng.uniform(0, 1.0, (N, 3))
    # Different rates per node per trial
    rates  = 1.0 + rng.uniform(-rate_spread, rate_spread, (N,3))
    inputs = 1.0 + rng.uniform(-input_spread, input_spread, (N,3))
    
    for _ in range(steps):
        dtau = inputs*rates - 0.3*tau - alpha*np.maximum(0, tau-1.0)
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
    
    ops = np.abs(np.sum(np.exp(1j*theta), axis=1)) / 3
    final_omega = 2*np.pi * np.clip(tau, 0, 1.0)
    return ops, final_omega

print("Testing across heterogeneity levels:")
print(f"{'Rate spread':>12}  {'Neutral':>8}  {'ω mean':>8}  {'ω std':>8}")
print(f"{'-'*12}  {'-'*8}  {'-'*8}  {'-'*8}")

spreads = [0.0, 0.1, 0.3, 0.5, 0.8, 1.0]
for spread in spreads:
    ops, omegas = run_heterogeneous(N, steps, dt, K,
                                    rate_spread=spread,
                                    input_spread=spread)
    neutral = np.sum(ops < 0.15)
    print(f"{spread:>12.1f}  {neutral:>6}/{N}  "
          f"{omegas.mean():>8.4f}  {omegas.std():>8.4f}")

print()
print("INTERPRETATION:")
print("""
If neutral rate stays high across spreads:
  Self-tuning is robust → real feature

If neutral rate drops with heterogeneity:
  Self-tuning is artifact of symmetric setup → must qualify claim
""")

# Also check: what omega distribution does heterogeneous fold produce?
print("Omega distributions at different heterogeneity levels:")
print(f"{'Spread':>8}  {'ω min':>8}  {'ω max':>8}  {'ω std':>8}  {'uniform?':>10}")
print(f"{'-'*8}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*10}")
for spread in [0.0, 0.3, 0.5, 1.0]:
    ops, omegas = run_heterogeneous(N, steps, dt, K,
                                    rate_spread=spread,
                                    input_spread=spread)
    uniform = omegas.std() < 0.1
    print(f"{spread:>8.1f}  {omegas.min():>8.4f}  {omegas.max():>8.4f}  "
          f"{omegas.std():>8.4f}  {'✓' if uniform else '✗':>10}")

