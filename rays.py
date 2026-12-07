"""Step 1: light rays around a Schwarzschild black hole (G=c=M=1).
Photon orbit equation: d2u/dphi2 = 3u^2 - u, with u = 1/r."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def f(s):
    u, w = s
    return np.array([w, 3*u*u - u])

def trace(b, dphi=0.002, max_phi=20.0):
    s, phi, path = np.array([0.0, 1.0/b]), 0.0, []   # starts far away, impact parameter b
    while phi < max_phi:
        k1 = f(s); k2 = f(s+dphi/2*k1); k3 = f(s+dphi/2*k2); k4 = f(s+dphi*k3)
        s = s + dphi/6*(k1 + 2*k2 + 2*k3 + k4); phi += dphi
        if s[0] >= 0.5: return path, True            # r <= 2: crossed the horizon
        if s[0] <= 0:   return path, False           # escaped to infinity
        path.append((s[0], phi))
    return path, True                                 # orbiting the photon sphere: call it captured

lo, hi = 4.0, 6.0
for _ in range(30):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if trace(mid)[1] else (lo, mid)
print(f"critical impact parameter: {(lo+hi)/2:.4f}  (theory: 3*sqrt(3) = {3*3**0.5:.4f})")

fig, ax = plt.subplots(figsize=(8, 6), facecolor="black")
ax.set_facecolor("black")
for b in np.linspace(1.0, 9.0, 33):
    path, hit = trace(b)
    u, phi = np.array(path).T
    r = 1/u; m = r < 40
    ax.plot((r*np.cos(phi))[m], (r*np.sin(phi))[m], color="#ff5533" if hit else "#6fa8ff", lw=0.9)
t = np.linspace(0, 2*np.pi, 200)
ax.fill(2*np.cos(t), 2*np.sin(t), "white")
ax.plot(3*np.cos(t), 3*np.sin(t), "w--", lw=0.6)
ax.set_xlim(-12, 40); ax.set_ylim(-15, 15); ax.set_aspect("equal"); ax.axis("off")
plt.savefig("rays.png", dpi=130, facecolor="black")
