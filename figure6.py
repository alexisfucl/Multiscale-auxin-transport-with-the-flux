"""
Figure 6 of the paper

    Multiscale models for polar auxin transport in plants. Part 2. With-the-flux transport
    Alexis Farman, Adriana T. Dawes, and Benjamin J. Walker

Steady states with fixed auxin at the boundaries.
  (a) Stable steady states for large N in the (A_L, A_R) plane. The grey region of bistability lies between the stability
      boundaries A_out = A_H(A_in); the dashed lines are the auxin threshold a_c = 5/6. Circle and square: boundary values of (c)
      and (d).
  (b) Polarity of all steady states against A_R, at A_L = 1.2 and N = 20. Solid: stable; dashed: unstable; diamond: Hopf
      bifurcation; dots: folds.
  (c) The two stable states at (A_L, A_R) = (1.2, 1.0), for N = 100, with the leading-order composite solution.
  (d) The unpolarised state at (0.7, 0.5), for N = 100, with the leading-order continuum solution.

    python figure6.py               draw the figure from the saved results
    python figure6.py --simulate    compute the saved results again (10 seconds), and then draw the figure
    python figure6.py --reversal    run a result quoted in Section 5 without a figure (5 seconds)

The saved results are in data/figure6.npz, and the figure is written to figures/figure6.pdf.

Notation. Pe, gamma, and delta are the parameters of the paper, and a_c = delta/(gamma Pe) is the auxin threshold. There are N
cells, and eps = 1/N. Time is the PIN time theta = t/eps^2. A state is an array Y of shape (3, N) with rows a, p+, and p-.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["PATH"] = "/Library/TeX/texbin" + os.pathsep + os.environ.get("PATH", "")          # default location of LaTeX on macOS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, minimize_scalar

HERE = Path(__file__).resolve().parent
DATA, OUTPUT = HERE/"data"/"figure6.npz", HERE/"figures"/"figure6.pdf"

REFERENCE = PE, GAMMA, DELTA = (1.2, 0.5, 0.5)                # (Pe, gamma, delta): the reference parameters of the paper
A_C = DELTA/(GAMMA*PE)                                        # auxin threshold a_c = 5/6


# ======================================================================================================================
# Discrete model, equation (2.5) of the paper
# ======================================================================================================================
#     J_i          = a_i - a_{i+1} + Pe (p+_i a_i - p-_{i+1} a_{i+1})          (flux from cell i to cell i+1)
#     da_i/dtheta  = J_{i-1} - J_i
#     dp+_i/dtheta = gamma [J_i]_+ (1 - p+_i - p-_i) - delta p+_i
#     dp-_i/dtheta = gamma [-J_{i-1}]_+ (1 - p+_i - p-_i) - delta p-_i

def dirichlet_rhs(Y, Pe, gamma, delta):
    """Fixed auxin at the boundaries: a_1 = A_L and a_N = A_R. The two membranes that face no interface carry no PIN."""
    a, pp, pm = Y
    J = np.zeros(len(a) + 1)                                  # J_0..J_N, where J_0 = J_N = 0 because there is no interface
    J[1:-1] = a[:-1] - a[1:] + Pe*(pp[:-1]*a[:-1] - pm[1:]*a[1:])
    free = 1.0 - (pp + pm)
    dY = np.stack([J[:-1] - J[1:], gamma*np.maximum(J[1:], 0.0)*free - delta*pp, gamma*np.maximum(-J[:-1], 0.0)*free - delta*pm])
    dY[0, 0] = dY[0, -1] = 0.0
    return dY


def adaptive_run(rhs, Y, theta_eval, Pe, gamma, delta, rtol=1e-9, atol=1e-12):
    """Adaptive Runge-Kutta (DOP853) from theta = theta_eval[0]; returns the states at the times theta_eval."""
    f = lambda theta, y: rhs(y.reshape(Y.shape), Pe, gamma, delta).ravel()
    sol = solve_ivp(f, (theta_eval[0], theta_eval[-1]), Y.ravel(), method="DOP853", t_eval=theta_eval, rtol=rtol, atol=atol)
    assert sol.success, sol.message
    return sol.y.T.reshape(-1, *Y.shape)


def unpolarised(N, auxin):
    """State with the given auxin (a number or a profile) and no membrane PIN."""
    Y = np.zeros((3, N))
    Y[0] = auxin
    return Y


# ======================================================================================================================
# Steady states with fixed auxin at the boundaries, and their stability
# ======================================================================================================================
def steady_state(A_in, A_out, N, Pe, gamma, delta):
    """
    Steady state with rightward transport, a_1 = A_in and a_N = A_out. If A_out < A_in, this state carries auxin down the imposed
    gradient; if A_out > A_in, it is the strong counter-gradient state (None if there is none). The active PIN is uniform, p+_i = p, and
        a_i = a_* + (A_out - a_*) R^{-(N-i)},   a_* = a_c/(1 - p),   R = 1 + Pe p.
    The condition a_1 = A_in is solved for z = log|a_* - A_in|, which keeps full accuracy when a_* is very close to A_in. The states
    with leftward transport follow by reflection.
    """
    n, a_c = N - 1, delta/(gamma*Pe)

    def log_rise(gap, a_star):                                # log of |a_* - A_in| (R^n - 1)
        n_log_R = n*np.log(1 + Pe*(1 - a_c/a_star))
        return gap + n_log_R + np.log(-np.expm1(-n_log_R))

    if A_out < A_in:
        target, sign, hi = np.log(A_in - A_out), 1.0, np.log(1e6)
        f = lambda z: log_rise(z, A_in + np.exp(z)) - target if A_in + np.exp(z) > a_c else -np.inf
    else:
        if A_in <= a_c:
            return None
        target, sign, p_in = np.log(A_out - A_in), -1.0, 1 - a_c/A_in
        rise = lambda p: log_rise(np.log(A_in - a_c/(1 - p)), a_c/(1 - p))
        fold = minimize_scalar(lambda p: -rise(p), bounds=(1e-14*p_in, p_in*(1 - 1e-14)), method="bounded",
                               options=dict(xatol=1e-15))     # the largest rise that N cells allow
        if -fold.fun < target:
            return None
        hi = np.log(A_in - a_c/(1 - fold.x))
        f = lambda z: log_rise(z, A_in - np.exp(z)) - target
    lo = -800.0
    while f(lo) > 0:
        lo -= 400.0
    a_star = A_in + sign*np.exp(brentq(f, lo, hi, xtol=1e-14, rtol=1e-15, maxiter=500))
    p = 1 - a_c/a_star
    Y = unpolarised(N, a_star + (A_out - a_star)*np.exp((np.arange(N) - n)*np.log(1 + Pe*p)))
    Y[0, 0], Y[0, -1] = A_in, A_out
    Y[1, :-1] = p
    return Y


def reflect(Y):
    """Mirror image of a state: x -> 1 - x, with p+ and p- exchanged."""
    return Y[[0, 2, 1], ::-1]


def growth_rate_dirichlet(Y, Pe, gamma, delta):
    """
    Largest real part of the eigenvalues of the discrete model linearised about the steady state Y: the state is linearly stable if it
    is negative. The Jacobian is exact, for the unknowns a_2..a_{N-1}, p+_1..p+_{N-1}, and p-_2..p-_N, at a state without zero fluxes.
    """
    a, pp, pm = Y
    N = len(a)
    k = np.arange(N - 1)
    J = a[:-1] - a[1:] + Pe*(pp[:-1]*a[:-1] - pm[1:]*a[1:])
    free = 1 - pp - pm
    DJ = np.zeros((N - 1, 3, N))                              # derivatives of J_i with respect to a, p+, and p-
    DJ[k, 0, k], DJ[k, 0, k + 1] = 1 + Pe*pp[:-1], -(1 + Pe*pm[1:])
    DJ[k, 1, k], DJ[k, 2, k + 1] = Pe*a[:-1], -Pe*a[1:]
    right, left = gamma*np.maximum(J, 0.0), gamma*np.maximum(-J, 0.0)
    M = np.zeros((3, N, 3, N))
    M[0, 1:-1] = DJ[:-1] - DJ[1:]
    M[1, :-1] = (gamma*(J > 0)*free[:-1])[:, None, None]*DJ
    M[1, k, 1, k] -= right + delta
    M[1, k, 2, k] -= right
    M[2, 1:] = -(gamma*(J < 0)*free[1:])[:, None, None]*DJ
    M[2, k + 1, 2, k + 1] -= left + delta
    M[2, k + 1, 1, k + 1] -= left
    unknowns = np.r_[1:N - 1, N:2*N - 1, 2*N + 1:3*N]
    return np.linalg.eigvals(M.reshape(3*N, 3*N)[np.ix_(unknowns, unknowns)]).real.max()


def stability_boundary(A_in):
    """A_H(A_in): the outflow value at which the strong counter-gradient state loses its stability, by bisection."""
    N = 400 if A_in < 0.93 else 200

    def growth(A_out):                                        # nan if there is no such state
        Y = steady_state(A_in, A_out, N, *REFERENCE)
        return np.nan if Y is None else growth_rate_dirichlet(Y, *REFERENCE)

    lo, hi = A_in*1.0001, max(A_in**2/A_C, A_in*1.0001*1.001)
    while growth(hi) < 0:
        lo, hi = hi, hi*1.2
    assert growth(hi) > 0
    while hi - lo >= 1e-5*hi:
        mid = 0.5*(lo + hi)
        lo, hi = (mid, hi) if growth(mid) < 0 else (lo, mid)
    return 0.5*(lo + hi)


def steady_state_family(direction, A_L=1.2, N=20):
    """All steady states with rightward or leftward transport at A_L = 1.2, for active PIN p: rows A_R, polarity, and growth rate."""
    p_L, k, rows = 1 - A_C/A_L, np.arange(N), []
    for p in np.unique(np.concatenate((np.geomspace(1e-4, 0.05, 140), np.linspace(0.05, p_L - 1e-3, 260),
                                       np.linspace(p_L - 0.03, p_L - 1e-4, 1500), p_L + np.linspace(-1e-3, 1e-3, 9),
                                       np.linspace(p_L + 1e-3, 0.97, 160)))):
        # profile from the inflow (k = 0) to the outflow (k = N - 1); A_L is the inflow value or the outflow value
        a_star, R = A_C/(1 - p), 1 + PE*p
        a_in = A_L if direction == "right" else a_star + (A_L - a_star)*R**(-(N - 1))
        a = a_star + (a_in - a_star)*R**k
        A_R = a[-1] if direction == "right" else a_in
        if 0.3 < A_R < 30:
            Y = np.array([a, np.where(k < N - 1, p, 0.0), np.zeros(N)])
            rows.append([A_R, p if direction == "right" else -p, growth_rate_dirichlet(Y, *REFERENCE)])
    return np.array(rows)


def simulate():
    """
    Steady states with fixed auxin at the boundaries, which are exact solutions of the discrete model, and their stability, from the
    eigenvalues of its exact Jacobian.
      (a) stability boundary A_out = A_H(A_in) of the strong counter-gradient states, with N = 400 cells for A_in < 0.93 and N = 200
          cells otherwise;
      (b) both families of steady states at A_L = 1.2 and N = 20, traced by the active PIN p;
      (c), (d) profiles at (A_L, A_R) = (1.2, 1.0) and (0.7, 0.5), for N = 100.
    """
    A_in = np.concatenate([np.linspace(0.845, 0.95, 8), np.linspace(1.0, 1.4, 9)])
    with ProcessPoolExecutor() as pool:
        A_H = np.array(list(pool.map(stability_boundary, A_in)))
    return dict(A_in=A_in, A_H=A_H, right=steady_state_family("right"), left=steady_state_family("left"),
                rightward=steady_state(1.2, 1.0, 100, *REFERENCE)[0], leftward=reflect(steady_state(1.0, 1.2, 100, *REFERENCE))[0],
                unpolarised=steady_state(0.7, 0.5, 100, *REFERENCE)[0])


# ======================================================================================================================
# Drawing
# ======================================================================================================================
# The figure has the text width of the paper, so that it prints at scale 1: titles and axis labels 9 pt; ticks, legends, and
# annotations 8 pt. The text is set with LaTeX.

WIDTH = 444.53284/72.27                                       # inches
SMALL = 8                                                     # font size of the annotations
BLUE, RED, GREY = "#1f4e8a", "#c0392b", "0.45"                # blue: leftward transport; red: rightward transport
LEGEND = dict(frameon=True, facecolor="white", edgecolor="#bbbbbb", framealpha=1.0, fancybox=False)

STYLE = {
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "Computer Modern Roman"],
    "text.latex.preamble": r"\usepackage{amsmath,amssymb}",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 300, "savefig.bbox": None, "figure.dpi": 100,
    "axes.linewidth": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.8,
    "ytick.major.width": 0.8, "xtick.major.pad": 2.5, "ytick.major.pad": 2.5, "axes.titlepad": 3.0, "axes.labelpad": 1.5,
}


def page(height):
    """A figure of the given height (inches), and a function that adds axes to it, with their position and size in inches."""
    fig = plt.figure(figsize=(WIDTH, height))
    return fig, lambda x, y, w, h, **kw: fig.add_axes([x/WIDTH, y/height, w/WIDTH, h/height], **kw)


def box(ax, grid=True):
    ax.set_axisbelow(True)
    if grid:
        ax.grid(True, color="0.88", lw=0.45)
    ax.tick_params(direction="out")


def arrow(ax, start, end, color, lw, size, **kw):
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=size, shrinkA=0,
                                                          shrinkB=0), **kw)


def draw(D):
    """The figure, from the arrays D that simulate() returns."""
    green = "#2a9d5c"                                         # unpolarised states
    dashes, unstable = (0, (4, 2)), (0, (2.4, 1.6))
    white = dict(mfc="white", mec="k", mew=0.75)              # circle, square, and diamond
    legend = dict(handlelength=1.5, handletextpad=0.45, labelspacing=0.2, borderpad=0.3, borderaxespad=0.5, **LEGEND)
    centred = dict(fontsize=SMALL, ha="center", va="center")

    # layout in inches: left margin, gap between the columns, right margin; bottom margin, lower row, gap, upper row, title band
    L0, G, R0 = 0.39, 0.71, 0.10
    B0, H2, GR, H1, TOP = 0.31, 0.98, 0.57, 1.24, 0.16
    WA = (WIDTH - L0 - G - R0)/2
    fig, add = page(B0 + H2 + GR + H1 + TOP)
    a, b = add(L0, B0 + H2 + GR, WA, H1), add(L0 + WA + G, B0 + H2 + GR, WA, H1)
    c, d = add(L0, B0, WA, H2), add(L0 + WA + G, B0, WA, H2)

    # (a) stable states for large N
    last = D["A_in"][-1]
    A_H = PchipInterpolator(np.append(A_C, D["A_in"]), np.append(A_C, D["A_H"]))
    xs, xw = np.linspace(A_C, last, 400), np.linspace(A_C, 3.0, 500)
    upper, lower = np.minimum(A_H(np.minimum(xw, last)), 3.0), np.interp(xw, A_H(xs), xs)       # A_R = A_H(A_L), and A_L = A_H(A_R)
    a.fill_between(xw, lower, upper, color="0.86", lw=0, zorder=0)
    a.fill_between([0.0, A_C], [0.0]*2, [A_C]*2, color=tuple(1 - 0.18*(1 - v) for v in to_rgb(green)), lw=0, zorder=0)
    a.plot(xs, A_H(xs), color="k", lw=1.0, zorder=3)
    a.plot(A_H(xs), xs, color="k", lw=1.0, zorder=3)
    a.axvline(A_C, color=GREY, lw=0.75, ls=dashes, zorder=2)
    a.axhline(A_C, color=GREY, lw=0.75, ls=dashes, zorder=2)
    a.set_xlim(0, 3); a.set_ylim(0, 3)
    a.set_xticks(np.arange(0, 3.01, 0.5)); a.set_yticks(np.arange(0, 3.01, 0.5))
    a.set_xlabel(r"$A_L$"); a.set_ylabel(r"$A_R$")
    a.set_title(r"\textbf{(a)} Stable states, $N\to\infty$")
    a.text(0.40, 0.18, r"unpolarised", color="#1d6b40", **centred)
    a.text(2.05, 0.42, r"rightward only", color=RED, **centred)
    a.text(0.42, 1.85, "leftward\nonly", color=BLUE, multialignment="center", linespacing=1.05, **centred)
    a.text(2.2, 2.1, r"bistability", **centred)
    a.text(2.72, 1.38, r"$A_H$", **centred)
    a.text(1.36, 2.72, r"$A_H$", **centred)
    a.text(0.76, 2.6, r"$a_c$", color=GREY, **dict(centred, ha="right"))
    a.text(2.95, 0.60, r"$a_c$", color=GREY, **dict(centred, ha="right"))
    for A_L, A_R, shape in ((1.2, 1.0, "o"), (0.7, 0.5, "s")):
        a.plot(A_L, A_R, shape, ms=4.0, zorder=5, **white)
    box(a, grid=False)

    # (b) steady states at A_L = 1.2, N = 20: each family in pieces of constant stability
    for family, colour in ((D["right"].T, RED), (D["left"].T, BLUE)):
        A_R, polarity, growth = family
        ends = np.append(np.flatnonzero(np.diff(growth < 0)), len(A_R) - 1)
        for start, end in zip(np.append(0, ends[:-1] + 1), ends):
            piece, stable = slice(start, min(end + 2, len(A_R))), growth[start] < 0
            b.plot(A_R[piece], polarity[piece], color=colour, lw=1.15 if stable else 0.9, ls="-" if stable else unstable,
                   solid_capstyle="butt", dash_capstyle="butt")
    b.axhline(0, color=GREY, lw=0.5, zorder=1)
    A_R, polarity, growth = D["right"].T
    (k,) = np.flatnonzero(np.diff(np.sign(growth)))           # Hopf bifurcation: the growth rate changes sign
    t = growth[k]/(growth[k] - growth[k + 1])
    b.plot(A_R[k] + t*(A_R[k + 1] - A_R[k]), polarity[k] + t*(polarity[k + 1] - polarity[k]), "D", ms=3.8, zorder=6, **white)
    for A_R, polarity, _ in (D["right"].T, D["left"].T):      # folds: turning points of A_R along each family
        for k in np.flatnonzero(np.diff(np.sign(np.diff(A_R)))) + 1:
            b.plot(A_R[k], polarity[k], "o", ms=3.4, color="k", zorder=6)
    b.set_xscale("log"); b.set_xlim(0.8, 22); b.set_ylim(-1.04, 0.44)
    b.set_xticks([1, 2, 5, 10, 20], [r"$1$", r"$2$", r"$5$", r"$10$", r"$20$"]); b.minorticks_off()
    b.set_yticks([-1, -0.5, 0], [r"$-1$", r"$-0.5$", r"$0$"])
    b.set_xlabel(r"$A_R$"); b.set_ylabel(r"$p^+_i-p^-_{i+1}$")
    b.set_title(r"\textbf{(b)} Steady states at $A_L=1.2$, $N=20$")
    b.text(1.55, 0.17, r"rightward", color=RED, **centred)
    b.text(1.55, -0.86, r"leftward", color=BLUE, **centred)
    b.legend([Line2D([], [], color="k", lw=1.15), Line2D([], [], color="k", lw=0.9, ls=unstable),
              Line2D([], [], marker="D", ls="none", ms=3.8, **white), Line2D([], [], marker="o", ls="none", ms=3.4, color="k")],
             [r"stable", r"unstable", r"Hopf bifurcation", r"fold"], loc="upper right",
             bbox_to_anchor=(0.985, (1.04 - 0.07)/(0.44 + 1.04)), **dict(legend, borderaxespad=0.0))
    box(b)

    # (c) the two stable states at (1.2, 1.0)
    N, every = 100, 3
    i = np.arange(1, N + 1); x = i/N
    A_L, A_R = 1.2, 1.0
    R_L, R_R = 1 + PE*(1 - A_C/A_L), 1 + PE*(1 - A_C/A_R)
    for name, colour, composite in (("rightward", RED, A_L + (A_R - A_L)*R_L**(-(N - i))),
                                    ("leftward", BLUE, A_R + (A_L - A_R)*R_R**(-(i - 1)))):
        c.plot(x, composite, color=colour, lw=1.0, zorder=3)
        c.plot(x[::every], D[name][::every], "o", ms=2.6, mfc="white", mec=colour, mew=0.65, zorder=4)
    c.set_xlim(0, 1); c.set_ylim(0.985, 1.215)
    c.set_yticks([1.0, 1.1, 1.2], [r"$1.0$", r"$1.1$", r"$1.2$"])
    c.set_xlabel(r"$x$"); c.set_ylabel(r"$a$")
    title_c = c.set_title(r"\textbf{(c)} Bistability, $(A_L,A_R)=(1.2,1.0)$")
    c.text(0.52, 1.169, r"rightward", color=RED, **dict(centred, ha="right"))
    arrow(c, (0.56, 1.169), (0.72, 1.169), RED, 0.9, 7)
    c.text(0.48, 1.031, r"leftward", color=BLUE, **dict(centred, ha="left"))
    arrow(c, (0.44, 1.031), (0.28, 1.031), BLUE, 0.9, 7)
    line = Line2D([], [], color="0.3", lw=1.0)
    c.legend([Line2D([], [], marker="o", ls="none", ms=2.8, mfc="white", mec="0.3", mew=0.65), line],
             [r"lattice, $N=100$", r"leading-order composite"], loc="center", bbox_to_anchor=(0.53, 0.5), **legend)
    box(c)

    # (d) the unpolarised state at (0.7, 0.5)
    A_L, A_R = 0.7, 0.5
    d.plot(x, A_C - (A_C - A_L)**(1 - x)*(A_C - A_R)**x, color=green, lw=1.0, zorder=3)
    d.plot(x[::every], D["unpolarised"][::every], "s", ms=2.4, mfc="white", mec=green, mew=0.65, zorder=4)
    d.axhline(A_C, color=GREY, lw=0.75, ls=dashes, zorder=2)
    d.text(0.97, A_C - 0.03, r"$a_c$", color=GREY, **dict(centred, ha="right", va="top"))
    d.set_xlim(0, 1); d.set_ylim(0.30, 0.90)
    d.set_yticks([0.4, 0.6, 0.8])
    d.set_xlabel(r"$x$"); d.set_ylabel(r"$a$")
    title_d = d.set_title(r"\textbf{(d)} Unpolarised, $(A_L,A_R)=(0.7,0.5)$")
    d.legend([Line2D([], [], marker="s", ls="none", ms=2.6, mfc="white", mec="0.3", mew=0.65), line],
             [r"lattice, $N=100$", r"continuum, leading order"], loc="lower left", **legend)
    box(d)
    for ax in (c, d):
        ax.set_xticks(np.arange(0, 1.01, 0.2))
    fig.align_ylabels([a, c]); fig.align_ylabels([b, d])

    # the circle and the square of (a), repeated after the titles of (c) and (d)
    fig.canvas.draw()
    for title, shape in ((title_c, "o"), (title_d, "s")):
        text = title.get_window_extent(renderer=fig.canvas.get_renderer())
        x, y = fig.transFigure.inverted().transform((text.x1 + 5.0*fig.dpi/72, 0.5*(text.y0 + text.y1)))
        fig.add_artist(Line2D([x], [y], marker=shape, ms=4.0, ls="none", transform=fig.transFigure, **white))
    return fig


# ======================================================================================================================
# Result quoted in Section 5 without a figure
# ======================================================================================================================
def reversal_run(N, A_out):
    """One run of reversal(): returns the lines to print."""
    theta_end = 12000
    Y = steady_state(1.2, A_out, N, *REFERENCE)
    Y[0, 1:-1] += 1e-4*np.random.default_rng(3).uniform(-1, 1, N - 2)
    theta = np.arange(0, theta_end + 0.5, 1.0)
    Y = adaptive_run(dirichlet_rhs, Y, theta, *REFERENCE)
    amplitude = [np.ptp(Y[w:w + 200, 0, N - 2])/2 for w in range(100, theta_end - 199, 1000)]
    polarity = Y[:, 1, :-1] - Y[:, 2, 1:]                     # one value for each interface i = 1..N-1
    switch = [int(theta[np.argmax(polarity[:, i] < 0)]) if (polarity[:, i] < 0).any() else None for i in (N - 2, N//2, 0)]
    return (f"N = {N}, A_out = {A_out}: final mean polarity {polarity[-1].mean():+.4f}\n"
            f"  amplitude next to the outflow, every 1000 units of theta: {' '.join(f'{v:.1e}' for v in amplitude)}\n"
            f"  theta at which the polarity switches at the outflow, in the middle, and at the inflow: {switch}")


def reversal():
    """
    Section 5: just above the stability boundary A_H, the oscillations of the counter-gradient state grow without saturating, and a
    polarity switch then sweeps across the domain from the outflow boundary and reverses the direction of transport.

    The inflow value is A_in = 1.2, for which A_H = 3.478. The initial state is the counter-gradient steady state with random noise of size
    1e-4 in the auxin of every interior cell. Prints, for one run below A_H and two runs above it, the amplitude of the oscillation in the
    cell next to the outflow over successive windows of 200 units of theta, and the time at which the polarity p+_i - p-_{i+1} changes
    sign at three interfaces.
    """
    with ProcessPoolExecutor(3) as pool:
        for lines in pool.map(reversal_run, (100, 100, 200), (3.470, 3.485, 3.485)):
            print(lines, flush=True)


# ======================================================================================================================
# Command line
# ======================================================================================================================
def main():
    parser = argparse.ArgumentParser(description="Draw Figure 6.")
    parser.add_argument("--simulate", action="store_true", help="compute the saved results again before drawing")
    parser.add_argument("--reversal", action="store_true", help="run a result quoted in Section 5, and draw nothing")
    arguments = parser.parse_args()
    if arguments.reversal:
        reversal()
        return
    if arguments.simulate or not DATA.exists():
        print("computing the results", flush=True)
        DATA.parent.mkdir(exist_ok=True)
        np.savez_compressed(DATA, **simulate())
    plt.rcParams.update(STYLE)
    OUTPUT.parent.mkdir(exist_ok=True)
    draw(dict(np.load(DATA))).savefig(OUTPUT)
    print("drawn in figures/figure6.pdf")


if __name__ == "__main__":
    main()
