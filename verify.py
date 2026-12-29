# 1. Model and closed-form statistics
from math import sqrt, exp, cos, sin, pi, copysign, log
from statistics import NormalDist
import json, os, random, time

R2 = 1 / sqrt(2)
TSIRELSON = 2 * sqrt(2)

def invert(F, u, lo=0.0, hi=1.0, it=60):
    """Inverse of a nondecreasing function on [lo, hi] by bisection."""
    for _ in range(it):
        mid = (lo + hi) / 2
        if F(mid) < u: lo = mid
        else: hi = mid
    return (lo + hi) / 2

# Rank laws (cumulative distributions on [0,1]); uniform = quantum equilibrium.
def F_uniform(v): return v
def F_first(alpha):                       # shifts the symmetric part
    return lambda v: v + alpha * v * (1 - v)
def F_second(beta):                       # shifts the antisymmetric part only
    return lambda v: v + beta * v * (1 - v) * (2 * v - 1)
def F_power(s):                           # reflection-symmetric; s=1 is uniform
    return lambda v: 0.5 + 0.5 * copysign(abs(2 * v - 1) ** s, 2 * v - 1)

def stats_first_then_second(F1, F2, c):
    """First pointer has rank law F1, weight 1/2. Second pointer has rank law F2
    and negative-branch weight (1 + A c)/2 fixed by the first outcome A.
    Returns (P(first=-1), P(second=-1), E[product])."""
    p = (1 + c) / 2
    a0 = F1(0.5)                          # P(first = -1)
    m2 = a0 * F2(1 - p) + (1 - a0) * F2(p)
    E = (1 - a0) * (1 - 2 * F2(p)) - a0 * (1 - 2 * F2(1 - p))
    return a0, m2, E

def stats(FA, FB, c, order="AB"):
    """Statistics for stations A and B. order='AB': A is measured first."""
    if order == "AB":
        mA, mB, E = stats_first_then_second(FA, FB, c)
    else:
        mB, mA, E = stats_first_then_second(FB, FA, c)
    return mA, mB, E

def chsh(FA, FB, order="AB"):
    """Three relative settings with dot product 1/sqrt2 and one with -1/sqrt2."""
    return abs(3 * stats(FA, FB, R2, order)[2] - stats(FA, FB, -R2, order)[2])

LAWS = {"Uniform": F_uniform, "First family (alpha=0.6)": F_first(0.6),
        "Second family (beta=0.6)": F_second(0.6)}
print("Station A in equilibrium, A measured first; closed forms")
print(f"{'rank law of B':28s} {'m_B(c=0)':>9s} {'|S|':>9s}")
exact = {}
for name, F in LAWS.items():
    mB = stats(F_uniform, F, 0.0)[1]; S = chsh(F_uniform, F)
    exact[name] = (mB, S)
    print(f"{name:28s} {mB:9.5f} {S:9.5f}")
print(f"Tsirelson bound {TSIRELSON:.5f}")

# 2. Independent check of the threshold rule by integrating the guidance equation
# Gaussian packets of unit width translate at speeds -1 and +1 with orthogonal spin labels.
# Density rho = p g(z+t) + (1-p) g(z-t); current j = -p g(z+t) + (1-p) g(z-t); dz/dt = j/rho.
ND = NormalDist()
def velocity(z, t, p):
    a = p * exp(-0.5 * (z + t) ** 2); b = (1 - p) * exp(-0.5 * (z - t) ** 2)
    s = a + b
    return (b - a) / s if s > 0.0 else (1.0 if z > 0 else -1.0)

def final_position(z0, p, T=8.0, dt=0.01):
    z, t = z0, 0.0
    for _ in range(int(T / dt)):
        k1 = velocity(z, t, p); k2 = velocity(z + 0.5 * dt * k1, t + 0.5 * dt, p)
        k3 = velocity(z + 0.5 * dt * k2, t + 0.5 * dt, p); k4 = velocity(z + dt * k3, t + dt, p)
        z += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6; t += dt
    return z

n_rank, mismatches, total, worst = 200, 0, 0, 0.0
t0 = time.time()
weights = [0.5, (1 + R2) / 2, (1 - R2) / 2, 0.3, 0.9]
for i, p in enumerate(weights, 1):
    bad = 0
    for k in range(n_rank):
        v = (k + 0.5) / n_rank
        if abs(v - p) < 2e-3:            # trajectories that sit on the branch boundary
            continue
        zT = final_position(ND.inv_cdf(v), p)
        total += 1
        if (zT < 0) != (v < p): bad += 1
        worst = max(worst, 8.0 - abs(zT) if abs(zT) < 8 else 0.0)
    mismatches += bad
    print(f"weight {i}/{len(weights)}  p={p:.4f}  trajectories disagreeing with the rank rule: {bad}   [{time.time()-t0:.1f} s]")
print(f"Total: {mismatches} disagreements in {total} integrated trajectories")
assert mismatches == 0

# 3. Seeded Monte Carlo experiment (Table 2): outcomes generated pair by pair
def sample_rank(F, rng):                 # inverse-transform sampling of a rank
    return invert(F, rng.random())

def run_pairs(FA, FB, c, n, rng):
    sA = sB = sAB = 0
    for _ in range(n):
        A = -1 if sample_rank(FA, rng) < 0.5 else 1
        B = -1 if sample_rank(FB, rng) < (1 + A * c) / 2 else 1
        sA += (A == -1); sB += (B == -1); sAB += A * B
    return sA / n, sB / n, sAB / n

N = 200000
rng = random.Random(20261221)
table1 = []
for j, (name, F) in enumerate(LAWS.items(), 1):
    t0 = time.time()
    _, mB0, _ = run_pairs(F_uniform, F, 0.0, N, rng)
    Es = [run_pairs(F_uniform, F, c, N, rng)[2] for c in (R2, R2, R2, -R2)]
    S = abs(Es[0] + Es[1] + Es[2] - Es[3])
    seS = sqrt(sum(1 - e * e for e in Es) / N)
    seM = sqrt(mB0 * (1 - mB0) / N)
    mB_exact, S_exact = exact[name]
    table1.append(dict(law=name, mB=mB0, mB_se=seM, mB_exact=mB_exact, S=S, S_se=seS, S_exact=S_exact))
    print(f"[{j}/3] {name:26s} m_B(0) = {mB0:.4f} ± {seM:.4f} (exact {mB_exact:.4f})   "
          f"|S| = {S:.4f} ± {seS:.4f} (exact {S_exact:.4f})   [{time.time()-t0:.1f} s]")
    assert abs(S - S_exact) < 5 * seS and abs(mB0 - mB_exact) < 5 * seM

# 4. No-signalling audit and the power family F_s
GRID = [i / 100 - 1 for i in range(201)]
def audit(FA, FB, order="AB"):
    """Largest change of each local probability over all relative angles, against the value
    when the other station does nothing (branch weight 1/2)."""
    refA, refB = FA(0.5), FB(0.5)
    dA = max(abs(stats(FA, FB, c, order)[0] - refA) for c in GRID)
    dB = max(abs(stats(FA, FB, c, order)[1] - refB) for c in GRID)
    return dA, dB

print(f"{'rank law of B':28s} {'max shift A':>11s} {'max shift B':>11s} {'|S| std':>8s}  verdict")
audit_rows = []
for name, F in LAWS.items():
    dA, dB = audit(F_uniform, F); S = chsh(F_uniform, F)
    verdict = ("signalling" if max(dA, dB) > 1e-12 else "no signalling") + \
              (", above Tsirelson" if S > TSIRELSON + 1e-9 else "")
    audit_rows.append(dict(law=name, shiftA=dA, shiftB=dB, S=S, verdict=verdict))
    print(f"{name:28s} {dA:11.2e} {dB:11.2e} {S:8.5f}  {verdict}")

def g(c, s):                        # E(c) = -g(c) for the power family
    return copysign(abs(c) ** s, c)

def S_sym(theta, s):               # settings a=0, b=theta, a'=2 theta, b'=-theta
    return 3 * g(cos(theta), s) - g(cos(3 * theta), s)

def S_sym_max(s, n=20000):
    best, arg = -9.0, 0.0
    for i in range(n + 1):
        th = (pi / 2) * i / n
        v = S_sym(th, s)
        if v > best: best, arg = v, th
    lo, hi = max(arg - pi / (2 * n), 0.0), min(arg + pi / (2 * n), pi / 2)
    for _ in range(80):                                   # golden-section refinement
        m1, m2 = lo + (hi - lo) * 0.382, lo + (hi - lo) * 0.618
        if S_sym(m1, s) < S_sym(m2, s): lo = m1
        else: hi = m2
    th = (lo + hi) / 2
    return S_sym(th, s), th

def chsh_planar(x, y, z, s):       # a = 0, a' = x, b = y, b' = z
    E = lambda t: -g(cos(t), s)
    return abs(E(-y) + E(-z) + E(x - y) - E(x - z))

def planar_search(s, n=72):
    best, arg = 0.0, (0, 0, 0)
    step = 2 * pi / n
    for i in range(n):
        for j in range(n):
            for k in range(n):
                v = chsh_planar(i * step, j * step, k * step, s)
                if v > best: best, arg = v, (i * step, j * step, k * step)
    x = list(arg); st = step
    for _ in range(200):
        improved = False
        for d in range(3):
            for sg in (-1, 1):
                y = x[:]; y[d] += sg * st
                v = chsh_planar(*y, s)
                if v > best + 1e-15: best, x, improved = v, y, True
        if not improved: st /= 2
        if st < 1e-10: break
    return best

x0 = log(3) / 8
def lower_bound(s):                 # Theorem 2(ii) for s >= 1.0016
    return 3 * exp(-x0 - x0 * x0 / s) - exp(-9 * x0)

print("\nPower family F_s (reflection-symmetric), A measured first")
print(f"{'s':>6s} {'max shift B':>11s} {'standard':>9s} {'sym. opt.':>9s} {'theta (deg)':>11s} {'coplanar':>9s} {'lower bd':>9s}")
power_rows = []
t0 = time.time()
for idx, s in enumerate((0.05, 0.25, 0.5, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0), 1):
    F = F_power(s); dA, dB = audit(F_uniform, F)
    for c in GRID:
        assert abs(stats(F_uniform, F, c)[2] + g(c, s)) < 1e-12
    S_std = chsh(F_uniform, F)
    S_opt, th = S_sym_max(s)
    S_glob = planar_search(s)
    lb = lower_bound(s) if s >= 1.0016 else None
    assert S_glob <= S_opt + 1e-9 and S_opt >= S_std - 1e-12 and S_opt > 2
    if lb is not None: assert S_opt >= lb > 2
    power_rows.append(dict(s=s, shiftB=dB, S_standard=S_std, S_symmetric=S_opt, theta_deg=th * 180 / pi,
                           S_coplanar_search=S_glob, lower_bound=lb))
    print(f"{s:6.2f} {dB:11.2e} {S_std:9.5f} {S_opt:9.5f} {th * 180 / pi:11.3f} {S_glob:9.5f} "
          f"{(f'{lb:.5f}' if lb else '   --'):>9s}   [{idx}/11, {time.time() - t0:.0f} s]")
print(f"\nAt s = 2 the symmetric optimum is at theta = pi/8: 3cos^2(pi/8) - cos^2(3pi/8) = {3*cos(pi/8)**2 - cos(3*pi/8)**2:.6f} = 1 + sqrt2 = {1+sqrt(2):.6f}")
print(f"Limit of the lower bound as s -> infinity: (8/3) 3^(-1/8) = {(8/3) * 3 ** (-1/8):.5f}")

# Random search over non-coplanar settings (unit vectors in 3D), as a check on the coplanar optimum
def rand_unit(rng):
    while True:
        x, y, z = (2 * rng.random() - 1 for _ in range(3))
        r2 = x * x + y * y + z * z
        if 1e-4 < r2 <= 1:
            r = sqrt(r2); return (x / r, y / r, z / r)
dot = lambda u, v: u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
rng3 = random.Random(31)
print("\nRandom non-coplanar settings (200,000 draws per s): best |S| found vs symmetric optimum")
for s in (0.5, 1.0, 2.0, 5.0):
    best = 0.0
    for _ in range(200000):
        a, a2, b, b2 = (rand_unit(rng3) for _ in range(4))
        E = lambda u, v: -g(dot(u, v), s)
        best = max(best, abs(E(a, b) + E(a, b2) + E(a2, b) - E(a2, b2)))
    opt = S_sym_max(s)[0]
    assert best <= opt + 1e-9
    print(f"   s = {s:4.1f}: random search {best:.5f}   symmetric optimum {opt:.5f}")

# 5. Order theorem: symmetric rank laws at both stations
# For reflection-symmetric F_A, F_B every local probability is 1/2, in either order, and
# E(c) = 1 - 2 F_second((1+c)/2). The coincidence curve images the law of the later station.
pairs = [("equilibrium A, F_0.5 at B", F_uniform, F_power(0.5)),
         ("F_2 at A, F_0.5 at B", F_power(2.0), F_power(0.5)),
         ("second family at A, F_3 at B", F_second(0.6), F_power(3.0))]
worst_local, worst_img = 0.0, 0.0
order_rows = []
print(f"{'pair':32s} {'c':>6s} {'E, A first':>11s} {'E, B first':>11s} {'1-2F_B(p)':>10s} {'1-2F_A(p)':>10s}")
for name, FA, FB in pairs:
    for order in ("AB", "BA"):
        dA, dB = audit(FA, FB, order)
        worst_local = max(worst_local, dA, dB)
    for c in GRID:
        p = (1 + c) / 2
        E_AB = stats(FA, FB, c, "AB")[2]; E_BA = stats(FA, FB, c, "BA")[2]
        worst_img = max(worst_img, abs(E_AB - (1 - 2 * FB(p))), abs(E_BA - (1 - 2 * FA(p))))
    for c in (R2, 0.3):
        p = (1 + c) / 2
        E_AB = stats(FA, FB, c, "AB")[2]; E_BA = stats(FA, FB, c, "BA")[2]
        order_rows.append(dict(pair=name, c=c, E_A_first=E_AB, E_B_first=E_BA))
        print(f"{name:32s} {c:6.3f} {E_AB:11.5f} {E_BA:11.5f} {1 - 2 * FB(p):10.5f} {1 - 2 * FA(p):10.5f}")
print(f"\nLargest change of any local probability, all angles, both orders: {worst_local:.1e}")
print(f"Largest deviation of E from 1 - 2 F_second((1+c)/2):              {worst_img:.1e}")
assert worst_local < 1e-12 and worst_img < 1e-12

# Inversion: recover F_B on a grid from a sampled coincidence curve (Monte Carlo, A in equilibrium)
rng2 = random.Random(7)
FB = F_power(0.5); n_pairs = 100000; worst_rec = 0.0
for c in (-0.6, -0.2, 0.2, 0.6):
    E_hat = run_pairs(F_uniform, FB, c, n_pairs, rng2)[2]
    p = (1 + c) / 2
    F_hat = (1 - E_hat) / 2
    worst_rec = max(worst_rec, abs(F_hat - FB(p)))
    print(f"   c = {c:+.1f}:  F_B(p) recovered {F_hat:.4f}   true {FB(p):.4f}")
print(f"Largest reconstruction error with {n_pairs} pairs per setting: {worst_rec:.4f} (standard error about {1/sqrt(n_pairs):.4f})")

# 6. Controls
# (a) Local model with a setting-independent shared angle and unbounded outputs sqrt2 cos(lambda - setting).
M = 20000
def corr(a, b, clip):
    tot = 0.0
    for k in range(M):
        lam = 2 * pi * (k + 0.5) / M
        x = sqrt(2) * cos(lam - a); y = sqrt(2) * cos(lam - b)
        if clip: x = 1.0 if x > 0 else -1.0; y = 1.0 if y > 0 else -1.0
        tot += x * y
    return tot / M
a, a2, b, b2 = 0.0, pi / 2, pi / 4, -pi / 4
for clip, label in ((False, "unbounded outputs"), (True, "outputs thresholded to ±1")):
    S = corr(a, b, clip) + corr(a, b2, clip) + corr(a2, b, clip) - corr(a2, b2, clip)
    print(f"Local model, {label:26s}: CHSH combination = {S:.5f}")

# (b) Purity of the reduced state of a Gaussian pair, by direct quadrature, against 2 sigma Sigma/(sigma^2 + Sigma^2).
def purity(sig, Sig, n=150, L=15.0):
    xs = [-L + 2 * L * (i + 0.5) / n for i in range(n)]; h = 2 * L / n
    psi = [[exp(-(x - y) ** 2 / (8 * sig ** 2) - (x + y) ** 2 / (8 * Sig ** 2)) for y in xs] for x in xs]
    norm = sum(v * v for row in psi for v in row) * h * h
    rho = [[sum(pa * pb for pa, pb in zip(psi[i], psi[j])) * h / norm for j in range(n)] for i in range(n)]
    return sum(rho[i][j] ** 2 for i in range(n) for j in range(n)) * h * h
for sig, Sig in ((1.0, 1.0), (0.5, 2.0), (1.0, 3.0)):
    print(f"sigma={sig}, Sigma={Sig}: purity {purity(sig, Sig):.5f}   formula {2 * sig * Sig / (sig ** 2 + Sig ** 2):.5f}")

# 7. Figure and saved results
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.linewidth": 0.6})
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.55))
cs = [i / 400 - 1 for i in range(801)]
for s, ls, col in ((0.25, "-", "#1b4f72"), (0.5, "--", "#2e86c1"), (1.0, "-", "#7d3c98"),
                   (2.0, "-.", "#ca6f1e"), (5.0, ":", "#a93226")):
    ax[0].plot(cs, [-g(c, s) for c in cs], ls, color=col, lw=1.1, label=fr"$s={s:g}$")
ax[0].set_xlabel(r"$c=\mathbf{a}\cdot\mathbf{b}$")
ax[0].set_ylabel(r"correlation $E(c)$")
ax[0].legend(frameon=False, fontsize=7, loc="upper right")
ax[0].text(0.03, 0.05, "(a)", transform=ax[0].transAxes)
ss = [0.02 * i for i in range(1, 501)]
ax[1].plot(ss, [2 ** (2 - s / 2) for s in ss], "--", color="#2e86c1", lw=1.0, label="standard settings")
ax[1].plot(ss, [S_sym_max(s, 4000)[0] for s in ss], "-", color="#1b4f72", lw=1.2, label="optimal symmetric settings")
ax[1].plot([r["s"] for r in power_rows if r["s"] <= 10], [r["S_coplanar_search"] for r in power_rows if r["s"] <= 10],
           "o", ms=3.2, mfc="none", color="#a93226", label="global coplanar search")
for yv, lab, dy, va in ((4, "algebraic maximum 4", 0.04, "bottom"), (2 * sqrt(2), r"Tsirelson $2\sqrt{2}$", 0.04, "bottom"),
                       (2, "local bound 2", -0.05, "top")):
    ax[1].axhline(yv, color="0.6", lw=0.5)
    ax[1].text(9.9, yv + dy, lab, ha="right", va=va, fontsize=6.5, color="0.35")
ax[1].set_xlabel(r"exponent $s$ of the rank law $F_s$")
ax[1].set_ylabel(r"CHSH value $|S|$")
ax[1].set_xlim(0, 10); ax[1].set_ylim(0, 4.3)
ax[1].legend(frameon=False, fontsize=6.8, loc="lower left")
ax[1].text(0.97, 0.05, "(b)", transform=ax[1].transAxes, ha="right")
fig.tight_layout()

drive = "/content/drive/MyDrive"
out_dir = os.path.join(drive, "Outputs", "Spin_Pointers") if os.path.isdir(drive) else "spin_pointers_results"
os.makedirs(out_dir, exist_ok=True)
fig.savefig(os.path.join(out_dir, "fig_power_family.pdf"))
with open(os.path.join(out_dir, "results.json"), "w") as f:
    json.dump(dict(table1=table1, audit=audit_rows, power_family=power_rows, order=order_rows,
                   pairs_per_setting=N, seed=20261221), f, indent=1)
rows = "\n".join(f"{r['law']} & {r['mB_exact']:.5f} & ${r['mB']:.4f}\\pm{r['mB_se']:.4f}$ & {r['S_exact']:.5f} & ${r['S']:.4f}\\pm{r['S_se']:.4f}$\\\\"
                 for r in table1)
with open(os.path.join(out_dir, "table_mc.tex"), "w") as f:
    f.write("\\begin{tabular}{lrrrr}\n\\toprule\nRank law & $m(0)$ exact & $m(0)$ sampled & $|S|$ exact & $|S|$ sampled\\\\\n\\midrule\n" + rows + "\n\\bottomrule\n\\end{tabular}\n")
print("Saved fig_power_family.pdf, results.json and table_mc.tex to", out_dir)

# 8. Noisy angular tests and order inference
import numpy as np
from math import comb, ceil
from fractions import Fraction as F
from pathlib import Path
target=Path(out_dir)
def design(n,shift):
    t=np.arange(n)*pi/n
    c=np.cos(t[:,None]-t-shift*pi/n)
    return c*abs(c)
def threshold(K):
    U,s,V=np.linalg.svd(K,full_matrices=False)
    W=U@V
    v=len(K)/s.sum()
    X=U*np.sqrt(s*v)
    Y=V.T*np.sqrt(s*v)
    assert np.allclose(X@Y.T,v*K)
    assert np.allclose((X**2).sum(1),1) and np.allclose((Y**2).sum(1),1)
    assert np.isclose(np.sum(W*K),s.sum())
    return float(v)
v5=5/(3+sqrt(5))
assert abs(threshold(design(5,0))-v5)<1e-12
d=1/sqrt(2)+.25
v4=2/(sqrt(1.5+sqrt(2)*d)+sqrt(1.5-sqrt(2)*d))
assert abs(threshold(design(4,.5))-v4)<1e-12
angles=2*pi*np.arange(5)/5
k=np.cos(angles[:,None]-angles); k*=abs(k)
assert np.isclose(np.sum(k*(np.eye(5)-.4)),3+sqrt(5))
def sphere(m):
    z,w=np.polynomial.legendre.leggauss(m)
    z=np.repeat(z,2*m); t=np.tile(np.arange(2*m)*pi/m,m)
    r=np.sqrt(1-z*z)
    X=np.stack([r*np.cos(t),r*np.sin(t),z],axis=1)
    u=np.sqrt(np.repeat(w/(4*m),2*m))
    c=X@X.T
    M=c*abs(c)*np.outer(u,u)
    e,V=np.linalg.eigh(M)
    W=(V*np.sign(e))@V.T
    assert np.isclose(np.sum(W*M),sum(abs(e)))
    if m==12:
        coef=np.zeros(12); I=F(1,4); A=0
        for j in range(1,12,2):
            coef[j]=np.sign(float(I))*(2*j+1)
            A+=abs((2*j+1)*I); I*=F(2-j,j+5)
        B=np.polynomial.legendre.legval(c,coef)*np.outer(u,u)
        assert np.allclose(B@B@B,B,atol=1e-10)
        assert 2*A-F(7,6)==F(1717,1536)
        assert np.sum(B*M)>=float(2*A-F(7,6))
        print('Degree-11 score at 90%',.9*np.sum(B*M))
        np.savez_compressed(target/'sphere12.npz',axes=X,weights=u**2,polar=W,cutoff=B)
    return float(1/sum(abs(e)))
ms=[3,4,5,6,8,10,12]
vs=[sphere(m) for m in ms]
def risk(n,c):
    p,q=(1+c)/2,(1+c*c)/2
    return .5*sum(comb(n,j)*min(p**j*(1-p)**(n-j),q**j*(1-q)**(n-j)) for j in range(n+1))
trials={str(v):ceil(8*11**2*log(20)/(v*(3+sqrt(5))-5)**2) for v in [1,.99,.98,.96]}
nlist=np.arange(4,29)
colors=['#106A78','#BE5426','#213553']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans','text.usetex':False})
fig,ax=plt.subplots(1,2,figsize=(9,3.55),layout='constrained')
for h,name,col in zip([0,.5],['Shared','Half-step'],colors):
    ax[0].plot(nlist,[threshold(design(n,h)) for n in nlist],'.-',lw=1.2,color=col,label=name)
ax[0].axhline(3*pi/10,ls='--',color=colors[2],label='Circle limit')
ax[0].set(xlabel='Directions per station',ylabel='Critical visibility',title='(a) Planar directions',ylim=(.939,1.004))
ax[1].plot(ms,vs,'o-',color=colors[0],label='Grid bound')
ax[1].fill_between(ms,vs,6/7,color=colors[0],alpha=.09)
ax[1].axhline(6/7,ls='--',color=colors[2],label='Sphere limit')
ax[1].set(xlabel='Number of latitudes',ylabel='Visibility upper bound',title='(b) Spherical directions')
for a in ax:a.legend(frameon=False);a.grid(axis='y',alpha=.17)
fig.savefig(target/'visibility.pdf');plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(9,3.45),layout='constrained')
cs=np.linspace(0,1,301)
for b,col in zip([2,3,5],colors):
    ax[0].plot(cs,(cs-cs**b)/2,color=col,label=f'b = {b}')
    x=b**(-1/(b-1));ax[0].plot(x,(x-x**b)/2,'o',color=col)
ax[0].set(title='(a) Separation from equilibrium',xlabel='Axis dot product',ylabel='Probability difference')
ns=np.arange(1,201)
for c,col in zip([.5,.75,.95],colors):
    ax[1].plot(ns,[risk(int(n),c) for n in ns],color=col,label=f'c = {c}')
ax[1].set(title='(b) Orders with exponents 1 and 2',xlabel='Independent pairs',ylabel='Minimum equal-prior error')
for a in ax:a.legend(frameon=False);a.grid(axis='y',alpha=.17)
fig.savefig(target/'order.pdf');plt.close(fig)
answers=dict(pentagon=v5,shifted=v4,circle=3*pi/10,sphere=6/7,grid=dict(zip(ms,vs)),error={n:risk(n,.5) for n in [50,100,200]},trials=trials)
print(json.dumps(answers,indent=2))
(target/'visibility.json').write_text(json.dumps(answers,indent=2))



# 9. Independent integral checks of the conditional-rank and harmonic formulas
def integral(f,t):
    x,w=np.polynomial.legendre.leggauss(24)
    return t/2*np.dot(w,f((x+1)*t/2))
for lam in [-1.,-.4,0.,.7,1.]:
    for c in np.linspace(-1,1,31):
        p=(1+c)/2
        def conditional(u,v):return 1+lam*(2*u-1)*(2*v-1)**3
        nodes,ww=np.polynomial.legendre.leggauss(8)
        upper=(nodes+3)/4
        ea=1-2*integral(lambda v:np.dot(ww/2,conditional(upper[:,None],v)),p)
        eb=1-2*integral(lambda u:np.dot(ww/2,conditional(u,upper[:,None])),p)
        assert abs(ea+c-lam*(1-c**4)/8)<1e-12
        assert abs(eb+c-lam*(1-c**2)/8)<1e-12
        assert abs(ea-eb-lam*c**2*(1-c**2)/8)<1e-12
I=.25
for j in range(1,20,2):
    h=integral(lambda x:x*x*np.polynomial.legendre.Legendre.basis(j)(x),1.)
    b=4/pi*integral(lambda x:np.cos(x)**2*np.cos(j*x),pi/2)
    assert abs(h-I)<1e-12 and abs(b-8*sin(j*pi/2)/(pi*j*(4-j*j)))<1e-12
    I*=(2-j)/(5+j)
print("Conditional-rank and harmonic integral checks passed.")
