# Schwarzschild black hole

Light rays traced through the exact Schwarzschild solution of Einstein's vacuum equations (G = c = M = 1).

- `rays.py`: single-photon paths via RK4 on d²u/dφ² + u = 3u². Finds the critical impact parameter (3√3 ≈ 5.196).
- `render.py`: NumPy ray-traced image with an accretion disk.
- `index.html`: the same math as a WebGL fragment shader. Open it on any phone, or host it with GitHub Pages.
