"""Step 2: ray-traced black hole image with a thin accretion disk (NumPy, M=1).
One ray per pixel, traced backward from the camera. Same math as the WebGL version."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

W, H = 480, 270
cam = np.array([0.0, 3.0, -30.0])
fwd = -cam/np.linalg.norm(cam)
right = np.cross([0, 1, 0], fwd); right /= np.linalg.norm(right)
up = np.cross(fwd, right)

jj, ii = np.mgrid[0:H, 0:W]
x = (2*(ii+0.5)/W - 1) * (W/H) * 0.625
y = (1 - 2*(jj+0.5)/H) * 0.625
v = fwd + x.reshape(-1, 1)*right + y.reshape(-1, 1)*up
v /= np.linalg.norm(v, axis=1, keepdims=True)
N = v.shape[0]
p = np.tile(cam, (N, 1))
h2 = np.sum(np.cross(p, v)**2, axis=1)[:, None]
img = np.zeros(N); alive = np.ones(N, bool)
nrm = lambda a: np.linalg.norm(a, axis=1)
acc = lambda q: -3*h2*q/nrm(q)[:, None]**5

with np.errstate(all="ignore"):
    for _ in range(600):
        dt = np.clip(0.05*nrm(p), 0.05, 1.0)[:, None]
        a = acc(p)
        pn = p + v*dt + 0.5*a*dt**2
        vn = v + 0.5*(a + acc(pn))*dt
        t = p[:, 1]/(p[:, 1] - pn[:, 1])
        rh = nrm(p + (pn - p)*t[:, None])
        disk = alive & (p[:, 1]*pn[:, 1] < 0) & (rh > 6) & (rh < 14)
        img[disk] = np.clip(1.6*(6/rh[disk])**1.5, 0, 1)
        fell = alive & (nrm(pn) < 2)
        esc = alive & (nrm(pn) > 50) & (np.sum(pn*vn, axis=1) > 0)
        d = vn[esc]/nrm(vn[esc])[:, None]
        key = np.floor(d*70)
        hsh = np.sin(key @ np.array([12.9898, 78.233, 37.719]))*43758.5453
        img[esc] = np.where(hsh - np.floor(hsh) > 0.97, 0.45, 0.0)
        step = alive & ~disk & ~fell & ~esc
        p[step], v[step] = pn[step], vn[step]
        alive = step
        if not alive.any(): break

plt.imsave("render.png", img.reshape(H, W), cmap="inferno", vmin=0, vmax=1)
print("saved render.png")
