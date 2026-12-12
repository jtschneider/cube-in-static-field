"""
Conducting cube in a homogeneous static electric field.

Solves Laplace's equation in 3D by finite differences (sparse CG), then plots
the midplane z = 0: field lines plus contours of |E| / E0.

Units: cube edge a = 1, applied field E0 = 1 along +x. Everything scales
linearly with E0, and lengths scale with a, so the figure is universal.

Requirements: numpy, scipy, matplotlib
Usage:        python cube_field.py            (default h = a/24, ~10 s)
              python cube_field.py --n 32     (finer grid, slower)
"""
import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.interpolate import RegularGridInterpolator

A_HALF = 0.5          # half edge length
ALPHA = 3.644         # cube polarizability / (eps0 a^3), used only for the outer BC


def solve(n_per_edge: int, L: float):
    """Return grid x and the potential on the full 3D grid."""
    h = 1.0 / n_per_edge
    n = int(round(2 * L / h)) + 1
    x = np.linspace(-L, L, n)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")

    # Outer boundary: uniform field plus the cube's dipole field.
    # This keeps the error from a finite box small.
    R = np.sqrt(X**2 + Y**2 + Z**2)
    phi_bc = -X + ALPHA * X / (4 * np.pi * np.maximum(R, 1e-12) ** 3)

    tol = 1e-9
    inside = (np.abs(X) <= A_HALF + tol) & (np.abs(Y) <= A_HALF + tol) & (np.abs(Z) <= A_HALF + tol)
    outer = np.zeros_like(inside)
    outer[[0, -1], :, :] = True
    outer[:, [0, -1], :] = True
    outer[:, :, [0, -1]] = True

    fixed = inside | outer
    # Neutral cube centred at the origin sits at potential 0 by symmetry.
    phi_fixed = np.where(inside, 0.0, phi_bc)

    unknown = ~fixed
    idx = -np.ones(X.shape, dtype=np.int64)
    N = int(unknown.sum())
    idx[unknown] = np.arange(N)
    I = np.argwhere(unknown)
    ii = idx[unknown]

    # 7-point Laplacian (scaled by h^2): 6 phi_i - sum(neighbours) = 0
    rows, cols, vals = [ii], [ii], [np.full(N, 6.0)]
    b = np.zeros(N)
    for d in range(3):
        for s in (-1, 1):
            J = I.copy()
            J[:, d] += s
            jj = idx[J[:, 0], J[:, 1], J[:, 2]]
            m = jj >= 0
            rows.append(ii[m]); cols.append(jj[m]); vals.append(-np.ones(m.sum()))
            b[~m] += phi_fixed[J[~m, 0], J[~m, 1], J[~m, 2]]
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))

    t = time.time()
    sol, info = spla.cg(A, b, x0=phi_bc[unknown], rtol=1e-8, maxiter=5000)
    print(f"CG finished (info={info}) in {time.time() - t:.1f} s, {N:,} unknowns")

    phi = phi_fixed.copy()
    phi[unknown] = sol
    return x, phi


def trace_line(p, Efun, xmax, ymax, ds=0.005, nmax=5000):
    """RK4 along the unit field direction until hitting the cube or leaving the box."""
    def u(q):
        e = Efun(q)
        return e / np.linalg.norm(e)

    def in_cube(q):
        return abs(q[0]) <= A_HALF and abs(q[1]) <= A_HALF

    pts = [p.copy()]
    for _ in range(nmax):
        k1 = u(p); k2 = u(p + ds / 2 * k1); k3 = u(p + ds / 2 * k2); k4 = u(p + ds * k3)
        q = p + ds / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if in_cube(q):
            lo, hi = 0.0, 1.0          # bisect to the surface
            for _ in range(30):
                m = 0.5 * (lo + hi)
                if in_cube(p + m * (q - p)):
                    hi = m
                else:
                    lo = m
            pts.append(p + lo * (q - p))
            return np.array(pts), True
        p = q
        pts.append(p.copy())
        if p[0] > xmax or abs(p[1]) > ymax:
            break
    return np.array(pts), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24, help="grid points per cube edge")
    ap.add_argument("--L", type=float, default=2.5, help="half width of the simulation box")
    ap.add_argument("--out", default="cube_field.png")
    args = ap.parse_args()

    x, phi3 = solve(args.n, args.L)
    k = len(x) // 2
    phi = phi3[:, :, k]                    # midplane z = 0; E_z = 0 there by symmetry
    h = x[1] - x[0]

    Ex = -np.gradient(phi, h, axis=0)
    Ey = -np.gradient(phi, h, axis=1)
    Emag = np.hypot(Ex, Ey)
    X, Y = np.meshgrid(x, x, indexing="ij")
    # Mask the cube and its surface nodes (one-sided differences there are unreliable)
    Emag[(np.abs(X) <= A_HALF + 1e-9) & (np.abs(Y) <= A_HALF + 1e-9)] = np.nan

    fx = RegularGridInterpolator((x, x), Ex)
    fy = RegularGridInterpolator((x, x), Ey)
    Efun = lambda q: np.array([fx(q)[0], fy(q)[0]])

    xmax, ymax = 2.3, 1.45
    fig, ax = plt.subplots(figsize=(10, 6.6))

    # |E|/E0 contours
    levels = [0.5, 0.75, 0.9, 1.1, 1.25, 1.5, 2.0]
    colors = ["#185FA5", "#378ADD", "#85B7EB", "#EF9F27", "#D85A30", "#E24B4A", "#A32D2D"]
    cs = ax.contour(x, x, Emag.T, levels=levels, colors=colors, linewidths=1.6)
    ax.clabel(cs, fmt="%g", fontsize=8, inline=True)

    # Field lines: start evenly spaced upstream, mirror using the symmetries
    # phi(-x, y) = -phi(x, y) and phi(x, -y) = phi(x, y).
    for y0 in np.arange(0.1, ymax, 0.2):
        line, hit = trace_line(np.array([-xmax, y0]), Efun, xmax, ymax)
        for sy in (1, -1):
            P = line * np.array([1, sy])
            segs = [P]
            if hit:
                segs.append(P[::-1] * np.array([-1, 1]))
            for S in segs:
                ax.plot(S[:, 0], S[:, 1], color="0.45", lw=0.9, zorder=1)
            # arrowheads at x = -1.6 and x = +1.6
            for S in segs:
                for xa in (-1.6, 1.6):
                    j = np.where(np.diff(np.sign(S[:, 0] - xa)) != 0)[0]
                    if len(j) and abs(S[j[0], 1]) < ymax - 0.05:
                        p, q = S[j[0]], S[min(j[0] + 3, len(S) - 1)]
                        ax.annotate("", xy=q, xytext=p,
                                    arrowprops=dict(arrowstyle="-|>", color="0.45", lw=0.9))

    ax.add_patch(plt.Rectangle((-A_HALF, -A_HALF), 1, 1, fc="0.85", ec="0.2", lw=1, zorder=3))
    ax.text(-0.32, 0, "−", ha="center", va="center", fontsize=16, zorder=4)
    ax.text(0.32, 0, "+", ha="center", va="center", fontsize=16, zorder=4)

    ax.set_xlim(-xmax, xmax)
    ax.set_ylim(-ymax, ymax)
    ax.set_aspect("equal")
    ax.set_xlabel("x / a")
    ax.set_ylabel("y / a")
    ax.set_title(r"Conducting cube in uniform field $E_0\,\hat x$, midplane $z=0$: field lines and $|E|/E_0$")
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"saved {args.out}")

    # Sanity checks
    i_face = np.argmin(np.abs(x + A_HALF))
    En_face = (-3 * phi[i_face, k] + 4 * phi[i_face - 1, k] - phi[i_face - 2, k]) / (2 * h)
    print(f"|E|/E0 at centre of the up-field face: {abs(En_face):.3f}")
    i2 = np.argmin(np.abs(x - 2.0))
    print(f"phi(2a,0,0) = {phi[i2, k]:.5f}  (dipole estimate {-2 + ALPHA * 2 / (4 * np.pi * 8):.5f})")
    plt.show()


if __name__ == "__main__":
    main()
