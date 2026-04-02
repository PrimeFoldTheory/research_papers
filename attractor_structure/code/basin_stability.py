import numpy as np

rng = np.random.default_rng(42)
K=-1.5; alpha=3.0; dt=0.05; steps=5000; N=200

def batch(N, fold=True):
    theta = rng.uniform(0,2*np.pi,(N,3))
    tau   = rng.uniform(0,1.0,(N,3))
    omega_p = rng.uniform(0.5,2.0,(N,3))
    for _ in range(steps):
        if fold:
            dtau = 1.0-0.3*tau-alpha*np.maximum(0,tau-1.0)
            tau  = np.clip(tau+dtau*dt,0,None)
            omega = 2*np.pi*np.clip(tau,0,1.0)
        else:
            omega = omega_p
        s01 = np.sin(theta[:,1]-theta[:,0])
        s02 = np.sin(theta[:,2]-theta[:,0])
        s10 = np.sin(theta[:,0]-theta[:,1])
        s12 = np.sin(theta[:,2]-theta[:,1])
        s20 = np.sin(theta[:,0]-theta[:,2])
        s21 = np.sin(theta[:,1]-theta[:,2])
        dtheta = omega + K*np.stack([s01+s02, s10+s12, s20+s21],axis=1)
        theta += dtheta*dt
    return np.abs(np.sum(np.exp(1j*theta),axis=1))/3

fold_ops = batch(N, fold=True)
pure_ops = batch(N, fold=False)
fn = np.sum(fold_ops<0.15)
pn = np.sum(pure_ops<0.15)
print(f"BASIN: Fold {fn}/{N} vs Pure {pn}/{N} (ratio {fn/max(pn,1):.2f}x)")

# Perturbation
print("\nPERTURBATION RECOVERY")
def perturb(kick, fold=True, steps=5000):
    theta = np.array([0.0, 2*np.pi/3, 4*np.pi/3])
    theta[0] += kick
    tau = np.ones(3)*0.5
    omega_p = np.ones(3)
    for _ in range(steps):
        if fold:
            dtau = 1.0-0.3*tau-alpha*np.maximum(0,tau-1.0)
            tau = np.clip(tau+dtau*dt,0,None)
            omega = 2*np.pi*np.clip(tau,0,1.0)
        else:
            omega = omega_p
        dtheta = omega + K*np.array([
            np.sin(theta[1]-theta[0])+np.sin(theta[2]-theta[0]),
            np.sin(theta[0]-theta[1])+np.sin(theta[2]-theta[1]),
            np.sin(theta[0]-theta[2])+np.sin(theta[1]-theta[2]),
        ])
        theta += dtheta*dt
    return np.abs(np.sum(np.exp(1j*theta)))/3

print(f"{'Kick/π':>7}  {'Fold':>7}  {'Pure':>7}  {'Fold better?':>13}")
for kick in [0.3, 1.0, np.pi/2, np.pi*0.9]:
    fop = perturb(kick, True)
    pop = perturb(kick, False)
    better = fop < pop
    print(f"{kick/np.pi:>7.3f}  {fop:>7.4f}  {pop:>7.4f}  {'✓' if better else '~':>13}")

# Competing attractor
print("\nCOMPETING ATTRACTOR 0°,180°,180°")
for label, fold in [('Fold',True),('Pure',False)]:
    theta = np.array([0.0, np.pi, np.pi])
    tau = np.ones(3)*0.5
    omega_p = np.ones(3)
    for _ in range(5000):
        if fold:
            dtau = 1.0-0.3*tau-alpha*np.maximum(0,tau-1.0)
            tau = np.clip(tau+dtau*dt,0,None)
            omega = 2*np.pi*np.clip(tau,0,1.0)
        else:
            omega = omega_p
        dtheta = omega+K*np.array([
            np.sin(theta[1]-theta[0])+np.sin(theta[2]-theta[0]),
            np.sin(theta[0]-theta[1])+np.sin(theta[2]-theta[1]),
            np.sin(theta[0]-theta[2])+np.sin(theta[1]-theta[2]),
        ])
        theta += dtheta*dt
    op = np.abs(np.sum(np.exp(1j*theta)))/3
    print(f"{label}: op={op:.4f} → {'neutral ✓' if op<0.15 else 'stuck ✗'}")

print("\nSUMMARY")
print(f"Basin: Fold {fn}/{N} ({fn/N*100:.0f}%) vs Pure {pn}/{N} ({pn/N*100:.0f}%)")
if fn > pn*1.1:
    print("✓ Fold has deeper basin — fold dynamics ACTIVELY select color neutrality")
    print("  beyond what generic Kuramoto provides.")
elif fn >= pn:
    print("~ Comparable basins with fold advantage")
else:
    print("~ Pure Kuramoto matches fold basin")

