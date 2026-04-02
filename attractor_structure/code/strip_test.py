"""
STRIP TESTS 1-3
Test 1: Remove tau→theta mapping entirely
Test 2: Kill soft reset
Test 3: Randomize topology

These are the "break your own success" tests.
"""

import numpy as np

print("=" * 65)
print("STRIP TESTS — BREAK YOUR OWN SUCCESS")
print("=" * 65)

rng = np.random.default_rng(42)

def run_pure_kuramoto_3state(K, seed, steps=30000, dt=0.01):
    """
    Test 1+2: Pure Kuramoto, no tau, no reset, no normalization.
    Just three oscillators with random natural frequencies
    and inhibitory coupling.
    Nothing from fold dynamics at all.
    """
    rng2 = np.random.default_rng(seed)
    theta = rng2.uniform(0, 2*np.pi, 3)
    # Natural frequencies: random, not from tau
    omega = rng2.uniform(0.5, 2.0, 3)
    
    for _ in range(steps):
        dtheta = omega.copy()
        for i in range(3):
            for j in range(3):
                if j != i:
                    dtheta[i] += K * np.sin(theta[j] - theta[i])
        theta += dtheta * dt
    
    op = np.abs(np.sum(np.exp(1j*theta))) / 3
    return op

def run_pure_kuramoto_2state(K, seed, steps=20000, dt=0.01):
    """
    Test 1+2: Pure Kuramoto, 2 oscillators.
    No tau, no reset, no fold machinery.
    """
    rng2 = np.random.default_rng(seed)
    theta = rng2.uniform(0, 2*np.pi, 2)
    omega = rng2.uniform(0.5, 2.0, 2)
    
    for _ in range(steps):
        dtheta = omega.copy()
        for i in range(2):
            dtheta[i] += K * np.sin(theta[1-i] - theta[i])
        theta += dtheta * dt
    
    delta = abs((theta[1]-theta[0]) % (2*np.pi))
    if delta > np.pi: delta = 2*np.pi - delta
    return delta

print("\nTEST 1+2: PURE KURAMOTO (no tau, no reset, no fold)")
print("=" * 40)
print("If attractor holds here, fold machinery is NOT responsible.")
print("If it breaks, fold machinery IS load-bearing.")
print()

# 3-state
print("3-state pure Kuramoto (K=-1.5):")
ops = [run_pure_kuramoto_3state(-1.5, s) for s in range(20)]
neutral = sum(1 for op in ops if op < 0.15)
print(f"  Color neutral: {neutral}/20, mean op = {np.mean(ops):.4f}")

# 2-state  
print("2-state pure Kuramoto (K=-1.5):")
deltas = [run_pure_kuramoto_2state(-1.5, s) for s in range(20)]
anti = sum(1 for d in deltas if abs(d-np.pi) < 0.3)
print(f"  Anti-phase: {anti}/20, mean |Δθ-π| = {np.mean([abs(d-np.pi) for d in deltas]):.4f}")

print()
print("Interpretation:")
if neutral >= 15:
    print("  3-state: attractor exists WITHOUT fold machinery.")
    print("  This is standard Kuramoto anti-sync. Known result.")
    print("  Fold machinery is NOT required for the attractor.")
    print("  What fold adds: the WHY (ternary irreducibility + su(3)).")
else:
    print("  3-state: fold machinery IS load-bearing for attractor.")
    print("  The result is specific to fold dynamics.")

if anti >= 15:
    print("  2-state: anti-phase exists WITHOUT fold machinery.")
    print("  Standard 2-oscillator inhibitory sync. Known result.")
else:
    print("  2-state: fold machinery IS load-bearing.")

print()
print("TEST 3: RANDOM TOPOLOGY")
print("=" * 40)
print("Break the cyclic structure. Random directed graph.")
print("Does 120° still emerge?")
print()

def run_random_topology_3state(K, seed, steps=30000, dt=0.01):
    """
    Random coupling topology — not cyclic.
    Each pair has random coupling weight.
    """
    rng2 = np.random.default_rng(seed)
    theta = rng2.uniform(0, 2*np.pi, 3)
    omega = rng2.uniform(0.5, 2.0, 3)
    # Random asymmetric coupling matrix
    W = K * np.abs(rng2.standard_normal((3,3)))
    np.fill_diagonal(W, 0)
    
    for _ in range(steps):
        dtheta = omega.copy()
        for i in range(3):
            for j in range(3):
                if j != i:
                    dtheta[i] += W[i,j] * np.sin(theta[j] - theta[i])
        theta += dtheta * dt
    
    op = np.abs(np.sum(np.exp(1j*theta))) / 3
    return op

ops_random = [run_random_topology_3state(-1.5, s) for s in range(20)]
neutral_random = sum(1 for op in ops_random if op < 0.15)
print(f"Random topology 3-state: {neutral_random}/20 neutral")
print(f"Mean op = {np.mean(ops_random):.4f}")
print()

if neutral_random >= 15:
    print("Cyclic topology NOT required — attractor emerges from")
    print("random inhibitory coupling on 3 nodes.")
elif neutral_random >= 8:
    print("Partial: cyclic topology helps but not required.")
    print(f"Random topology gives {neutral_random}/20 vs cyclic 20/20.")
else:
    print("Cyclic topology IS required for clean attractor.")
    print(f"Random topology: {neutral_random}/20 vs cyclic: 20/20.")
    print("The cycle structure is load-bearing.")

print()
print("=" * 65)
print("HONEST VERDICT")
print("=" * 65)

pure_k_works = neutral >= 15
random_topo_works = neutral_random >= 15

if pure_k_works and random_topo_works:
    print("""
RESULT: Fold machinery is NOT the source of the attractors.

Standard Kuramoto with inhibitory coupling produces:
  - 2-state → anti-phase (known result since Kuramoto 1984)
  - 3-state → color neutrality (known result in oscillator theory)
  - Random topology → same attractors

What fold theory ADDS:
  - The WHY: ternary irreducibility forces 3 states
  - The ALGEBRA: su(3) from fold transitions (not from Kuramoto)
  - The CONSERVATION: Big Five theorems
  - The PHYSICAL INTERPRETATION: color = fold phase, 
    confinement = dynamical attractor

The attractor is a general property of inhibitory oscillators.
The connection to SU(3) and the Standard Model is what's new.

HONEST CLAIM:
  "The fold cycle is the minimal physical system that
   combines (a) the algebraic structure of su(3) with
   (b) the dynamical attractor of color neutrality.
   The attractor is general; the algebra is specific to
   the ternary fold cycle."

That's stronger and more honest than claiming
fold dynamics uniquely produce the attractor.
""")
elif pure_k_works and not random_topo_works:
    print("""
RESULT: Attractor is general Kuramoto, but cyclic topology matters.

Cyclic structure enforces the attractor more robustly.
This is consistent with fold theory — the cycle IS the structure.
""")
else:
    print("""
RESULT: Fold machinery IS load-bearing for at least one attractor.
The result is specific to fold dynamics, not just Kuramoto.
That's actually a STRONGER claim for the paper.
""")

