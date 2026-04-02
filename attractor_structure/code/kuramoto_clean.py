"""
CLEAN KURAMOTO FOLD
theta evolves freely under coupling.
tau sets natural frequency ONLY — doesn't assign theta.
Soft reset keeps tau continuous.
"""

import numpy as np

print("=" * 65)
print("CLEAN KURAMOTO FOLD")
print("theta free, tau sets frequency only")
print("=" * 65)

K = -1.5       # inhibitory
alpha = 3.0    # soft reset
dt = 0.01
steps = 30000

def run_clean(seed):
    rng = np.random.default_rng(seed)
    
    theta = rng.uniform(0, 2*np.pi, 3)  # free initial phases
    tau = rng.uniform(0, 1.0, 3)
    
    for step in range(steps):
        # Tau soft dynamics
        dtau = 1.0 - 0.3*tau - alpha*np.maximum(0, tau - 1.0)
        tau = np.clip(tau + dtau*dt, 0, None)
        
        # Natural frequency from tau position (not direct assignment)
        omega = 2*np.pi * np.clip(tau, 0, 1.0)
        
        # Kuramoto: free phase evolution
        dtheta = np.zeros(3)
        for i in range(3):
            dtheta[i] = omega[i]  # natural frequency
            for j in range(3):
                if j != i:
                    dtheta[i] += K * np.sin(theta[j] - theta[i])
        
        theta = theta + dtheta * dt
    
    # Measure color neutrality
    order_param = np.abs(np.sum(np.exp(1j*theta))) / 3.0
    
    diffs = np.sort([(theta[j]-theta[i]) % (2*np.pi) 
                     for i in range(3) for j in range(3) if j!=i])[:3]
    
    neutral = order_param < 0.2
    
    return order_param, diffs, neutral

print(f"K={K}, α={alpha}, steps={steps}")
print()
print(f"{'Trial':>6}  {'|∑e^iθ|/3':>11}  {'d1/π':>7}  {'d2/π':>7}  {'d3/π':>7}  {'Neutral':>8}")
print(f"{'-'*6}  {'-'*11}  {'-'*7}  {'-'*7}  {'-'*7}  {'-'*8}")

results = []
ops = []

for seed in range(20):
    op, diffs, neutral = run_clean(seed)
    results.append(neutral)
    ops.append(op)
    print(f"{seed:>6}  {op:>11.4f}  {diffs[0]/np.pi:>7.4f}  "
          f"{diffs[1]/np.pi:>7.4f}  {diffs[2]/np.pi:>7.4f}  "
          f"{'✓' if neutral else '✗':>8}")

n = sum(results)
mean_op = np.mean(ops)
print()
print(f"Neutral: {n}/20 | Mean op: {mean_op:.4f}")
print(f"Target spacing: 0.6667π")
print()

if n >= 15:
    print("✓ COLOR NEUTRALITY EMERGENT")
    print("120° is the attractor from random start.")
elif mean_op < 0.5:
    print(f"Moving toward neutrality (op={mean_op:.4f})")
    print("Increase K magnitude or steps.")
else:
    print(f"op={mean_op:.4f} — not neutral yet")
    # Sweep K values quickly
    print()
    print("Sweeping K values:")
    for K_test in [-1.0, -2.0, -3.0, -5.0, -10.0]:
        ops_k = []
        for seed in range(5):
            rng = np.random.default_rng(seed)
            theta = rng.uniform(0, 2*np.pi, 3)
            tau = rng.uniform(0, 1.0, 3)
            for step in range(steps):
                dtau = 1.0 - 0.3*tau - alpha*np.maximum(0, tau-1.0)
                tau = np.clip(tau + dtau*dt, 0, None)
                omega = 2*np.pi * np.clip(tau, 0, 1.0)
                dtheta = np.zeros(3)
                for i in range(3):
                    dtheta[i] = omega[i]
                    for j in range(3):
                        if j != i:
                            dtheta[i] += K_test * np.sin(theta[j]-theta[i])
                theta = theta + dtheta*dt
            ops_k.append(np.abs(np.sum(np.exp(1j*theta)))/3)
        print(f"  K={K_test:>6.1f}: mean op={np.mean(ops_k):.4f}")

