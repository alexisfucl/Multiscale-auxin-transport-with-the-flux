"""
Figure 8 of the paper

    Multiscale models for polar auxin transport in plants. Part 2. With-the-flux transport
    Alexis Farman, Adriana T. Dawes, and Benjamin J. Walker

Stability of uniform canalisation on a ring, and the emergence of a travelling pulse.
  (a) Existence and stability of the polarised steady states in the (Pe, gamma abar) plane, for delta = 0.5. Solid curve:
      abar = a_c, the auxin threshold. Dashed curve: D_fin = 0, that is, abar = a_LW. Long waves grow between the two curves, on
      rings of more than N_crit cells (thin contours, N_crit = 20, 30, and 50). Star: the parameters of (b).
  (b) Emergence of a pulse on a ring of N = 100 cells: auxin a_i (top) and PIN p+_i (bottom) at five times, light to dark, each
      shifted to align with the last one. Red dashed: the quasi-steady value J_i/(kappa + J_i) of PIN, with kappa = delta/gamma, for
      the last profile. Light red: the PIN lag, the difference between the two.

    python figure8.py               draw the figure from the saved results of the simulation
    python figure8.py --simulate    run the simulation again (1 second), and then draw the figure

The saved results are in data/figure8.npz, and the figure is written to figures/figure8.pdf.

Notation. Pe, gamma, and delta are the parameters of the paper, and a_c = delta/(gamma Pe) is the auxin threshold. There are N
cells, and eps = 1/N. Time is the PIN time theta = t/eps^2. A state is an array Y of shape (3, N) with rows a, p+, and p-.
"""
import argparse
import os
from pathlib import Path

os.environ["PATH"] = "/Library/TeX/texbin" + os.pathsep + os.environ.get("PATH", "")          # default location of LaTeX on macOS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

HERE = Path(__file__).resolve().parent
DATA, OUTPUT = HERE/"data"/"figure8.npz", HERE/"figures"/"figure8.pdf"

REFERENCE = PE, GAMMA, DELTA = (1.2, 0.5, 0.5)                # (Pe, gamma, delta): the reference parameters of the paper
A_C = DELTA/(GAMMA*PE)                                        # auxin threshold a_c = 5/6


# ======================================================================================================================
# Discrete model, equation (2.5) of the paper
# ======================================================================================================================
#     J_i          = a_i - a_{i+1} + Pe (p+_i a_i - p-_{i+1} a_{i+1})          (flux from cell i to cell i+1)
#     da_i/dtheta  = J_{i-1} - J_i
#     dp+_i/dtheta = gamma [J_i]_+ (1 - p+_i - p-_i) - delta p+_i
#     dp-_i/dtheta = gamma [-J_{i-1}]_+ (1 - p+_i - p-_i) - delta p-_i
#
# The right-hand side also accepts many states at once, in an array of shape (..., 3, N).

def ring_fluxes(a, pp, pm, Pe):
    a_next, pm_next = np.roll(a, -1, axis=-1), np.roll(pm, -1, axis=-1)
    return a - a_next + Pe*(pp*a - pm_next*a_next)


def ring_rhs(Y, Pe, gamma, delta):
    """Periodic ring."""
    a, pp, pm = Y[..., 0, :], Y[..., 1, :], Y[..., 2, :]
    J = ring_fluxes(a, pp, pm, Pe)
    J_previous = np.roll(J, 1, axis=-1)
    free = 1.0 - pp - pm
    return np.stack([J_previous - J, gamma*np.maximum(J, 0.0)*free - delta*pp,
                     gamma*np.maximum(-J_previous, 0.0)*free - delta*pm], axis=-2)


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


def canalised(N, abar, Pe, gamma, delta):
    """Uniform canalisation: auxin abar and the rightward polarity p+ = 1 - a_c/abar (no membrane PIN if abar <= a_c)."""
    Y = unpolarised(N, abar)
    Y[1] = max(0.0, 1 - delta/(gamma*Pe)/abar)
    return Y


# ======================================================================================================================
# Linear stability of uniform canalisation on a ring (Section 6.2 and supplement section SM6)
# ======================================================================================================================
# The results depend on gamma and abar only through g = gamma abar. A mode exp(ik j + mu theta), where j numbers the cells, grows if
# Re mu > 0, and mu is a root of
#     mu^2 + (sigma + zeta) mu + (sigma + delta) zeta = 0,      zeta = 4 sin^2(k/2) + q (1 - e^{-ik}),
# with q = Pe p_* = Pe - delta/g and sigma = Pe g - delta.

def g_LW(Pe, delta):
    """Upper end of the long-wave band, g = gamma a_LW, where D_fin = 0."""
    return (delta + np.sqrt(delta**2 + 8*delta*(Pe + 2)))/(2*(Pe + 2))


def critical_wavenumber(Pe, g, delta):
    """
    k_c: waves of the discrete model grow for 0 < k < k_c. With h = 4 sin^2(k/2) and C = 1 + q/2, k_c is given by the positive root of
        C (sigma + C h)^2 + q^2 (C h - delta)(1 - h/4) = 0.
    Returns nan if no wave grows.
    """
    q = Pe - delta/g; sigma = Pe*g - delta; C = 1 + q/2
    c2 = q*q*C/4 - C**3                                       # minus the coefficients of the quadratic
    c1 = -(q*q*(delta/4 + C) + 2*C*C*sigma)
    c0 = q*q*delta - C*sigma*sigma
    if not c0 > 0:
        return np.nan
    h = (-c1 - np.sqrt(c1*c1 - 4*c2*c0))/(2*c2)
    return 2*np.arcsin(np.sqrt(h)/2)


def N_crit(Pe, g, delta):
    """Uniform canalisation is unstable on rings of more than N_crit cells."""
    return 2*np.pi/critical_wavenumber(Pe, g, delta)


# ======================================================================================================================
# Simulation
# ======================================================================================================================
def simulate():
    """
    (b): emergence of a travelling pulse on a ring of 100 cells, from uniform canalisation with abar = 1 and the auxin profile
        a_i = sin^2(8 pi i/N) + 1/2 + 2e-4 cos(2 pi i/N),
    that is, a short wave, which decays, and a small long wave, which grows.
    """
    N, theta = 100, np.arange(0.0, 3000.0 + 1e-9, 10.0)
    x = np.arange(N)/N
    Y = canalised(N, 1.0, *REFERENCE)
    Y[0] = np.sin(8*np.pi*x)**2 + 0.5 + 2e-4*np.cos(2*np.pi*x)
    Y = adaptive_run(ring_rhs, Y, theta, *REFERENCE, rtol=1e-10)
    assert np.abs(Y[:, 0].mean(axis=1) - 1).max() < 1e-12     # the mean auxin concentration is conserved
    return dict(theta=theta, a=Y[:, 0], p_plus=Y[:, 1])


# ======================================================================================================================
# Drawing
# ======================================================================================================================
# The figure has the text width of the paper, so that it prints at scale 1: titles and axis labels 9 pt; ticks, legends, and
# annotations 8 pt. The text is set with LaTeX.

WIDTH = 444.53284/72.27                                       # inches
SMALL = 8                                                     # font size of the annotations
RED = "#c0392b"
LEGEND = dict(frameon=True, facecolor="white", edgecolor="#bbbbbb", framealpha=1.0, fancybox=False)

STYLE = {
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "Computer Modern Roman"],
    "text.latex.preamble": r"\usepackage{amsmath,amssymb}\DeclareMathSizes{9}{9}{6.75}{5.6}",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 300, "savefig.bbox": None, "figure.dpi": 100,
    "axes.linewidth": 0.77, "xtick.major.size": 2.75, "ytick.major.size": 2.75, "xtick.major.width": 0.85,
    "ytick.major.width": 0.85, "xtick.major.pad": 2.75, "ytick.major.pad": 2.75, "axes.titlepad": 3.5, "axes.labelpad": 2.0,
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


def baseline_xlabels(fig, axes, gap=2.0):
    """Put the x labels of the panels on one baseline, `gap` pt below the lowest tick label."""
    for ax in axes:
        ax.xaxis.label.set_va("baseline")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    lowest = min(t.get_window_extent(renderer).y0 for ax in axes for t in ax.get_xticklabels() if t.get_text())
    labels = [ax.xaxis.label for ax in axes]
    ascent = max(t.get_window_extent(renderer).y1 - t.get_transform().transform(t.get_position())[1] for t in labels)
    for ax in axes:
        frame = ax.get_window_extent(renderer)
        ax.xaxis.set_label_coords(0.5, (lowest - gap*fig.dpi/72 - ascent - frame.y0)/frame.height)


def draw(D):
    """The figure, from the arrays D that simulate() returns."""
    abar, kappa = 1.0, DELTA/GAMMA
    Pe_max, g_max, scale = 4.0, 1.03, 0.9505                  # axis limits of (a); common scale of line widths and marker sizes
    band = "#f1f1f1"                                          # shading of (a): the band in which long waves grow
    text = dict(ha="center", va="center", fontsize=SMALL, zorder=6)

    def ncrit_contour(level, n=500):
        """The contour N_crit = level inside the band: Pe, and gamma abar on its lower and upper branches, from its tip."""
        def lowest(Pe):                                       # the smallest N_crit at this Pe, and where it is attained
            lo, hi = DELTA/Pe, g_LW(Pe, DELTA)
            r = minimize_scalar(lambda g: N_crit(Pe, g, DELTA), bounds=(lo + 1e-7*(hi - lo), hi - 1e-7*(hi - lo)),
                                method="bounded", options=dict(xatol=1e-12))
            return r.x, r.fun
        tip = brentq(lambda Pe: lowest(Pe)[1] - level, np.sqrt(DELTA) + 1e-3, Pe_max, xtol=1e-12)
        Pes = tip + (Pe_max - tip)*np.linspace(0, 1, n)[1:]**2
        lower, upper = [], []
        for Pe in Pes:
            g_mid = lowest(Pe)[0]
            f = lambda g: N_crit(Pe, g, DELTA) - level
            lower.append(brentq(f, DELTA/Pe + 1e-12, g_mid, xtol=1e-14))
            upper.append(brentq(f, g_mid, g_LW(Pe, DELTA) - 1e-12, xtol=1e-14))
        g_tip = lowest(tip)[0]
        return np.append(tip, Pes), np.append(g_tip, lower), np.append(g_tip, upper)

    def page_angle(ax, p, q):
        """Angle (degrees) on the page of the segment from p to q (data coordinates)."""
        a, b = ax.transData.transform([p, q])
        return float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0])))

    def aligned_profiles():
        """Five profiles (a, p+): when the amplitude reaches 5%, 20%, 45%, and 75% of its final value (after the initial transient),
        and at theta = 2000. The last crest is at the centre of the ring."""
        theta, a, p = D["theta"], D["a"], D["p_plus"]
        amplitude = a.max(axis=1) - a.min(axis=1)
        chosen = [int(np.argmax((theta >= 100) & (amplitude >= f*amplitude[-1]))) for f in (0.05, 0.20, 0.45, 0.75)]
        last = int(np.argmin(np.abs(theta - 2000)))
        centre = a.shape[1]//2 - int(np.argmax(a[last]))
        reference = np.fft.fft(a[last] - a[last].mean())
        profiles = []
        for k in chosen + [last]:                             # the shift that maximises the cross-correlation with the last profile
            correlation = np.real(np.fft.ifft(np.conj(np.fft.fft(a[k] - a[k].mean()))*reference))
            shift = int(np.argmax(correlation)) + centre
            profiles.append((np.roll(a[k], shift), np.roll(p[k], shift)))
        return profiles

    # layout in inches: margins, gap between (a) and (b), and gap between the two panels of (b)
    H, left, gap, right, bottom, top, gap_b = 2.90, 0.385, 0.52, 0.48, 0.33, 0.165, 0.11
    w, h = (WIDTH - left - gap - right)/2, H - bottom - top
    h_b = (h - gap_b)/2
    fig, add = page(H)
    axA = add(left, bottom, w, h)
    axB1, axB2 = add(left + w + gap, bottom + h_b + gap_b, w, h_b), add(left + w + gap, bottom, w, h_b)
    axB1.sharex(axB2)

    # (a) existence and stability
    P1, P2 = np.linspace(1e-3, Pe_max, 2000), np.linspace(np.sqrt(DELTA), Pe_max, 1500)          # the curves meet at Pe = sqrt(delta)
    threshold = np.minimum(DELTA/P1, g_max)
    axA.fill_between(P1, 0, threshold, color="#e2e2e2", lw=0, zorder=0)                          # no polarised states
    axA.fill_between(P1, threshold, g_max, color="#cdcdcd", lw=0, zorder=0)                      # polarised states stable
    axA.fill_between(P2, DELTA/P2, g_LW(P2, DELTA), color=band, lw=0, zorder=0)
    axA.plot(P1, DELTA/P1, "k-", lw=1.5*scale, zorder=4, label=r"$\bar a=a_c$")
    axA.plot(P2, g_LW(P2, DELTA), "k--", lw=1.5*scale, zorder=4, label=r"$D_{\mathrm{fin}}=0$", dashes=(4.5, 2.2))
    axA.set_xlim(0, Pe_max); axA.set_ylim(0, g_max)
    axA.set_xticks(np.arange(0, 4.1, 1)); axA.set_yticks(np.arange(0, 1.01, 0.2))
    axA.plot(PE, GAMMA*abar, marker="*", ms=10*scale, color="k", mec="k", zorder=7, ls="")

    # contours of N_crit; each label sits on the upper branch, at Pe = P, turned along the contour
    contours = {level: ncrit_contour(level) for level in (20, 30, 50)}
    for level, P, name in ((20, 2.50, r"$20$"), (30, 2.15, r"$N_{\mathrm{crit}}\!=\!30$"), (50, 1.23, r"$50$")):
        Pes, lower, upper = contours[level]
        axA.plot(np.append(Pes[::-1], Pes[1:]), np.append(upper[::-1], lower[1:]), color="0.30", lw=0.6*scale, zorder=3)
        g = lambda P: np.interp(P, Pes, upper)
        axA.text(P, g(P), name, rotation=page_angle(axA, (P - 0.02, g(P - 0.02)), (P + 0.02, g(P + 0.02))), rotation_mode="anchor",
                 color="0.25", bbox=dict(facecolor=band, edgecolor="none", pad=0.6), **text)

    # region labels; the label of the band is turned along the mid-line of the contour N_crit = 20
    Pes, lower, upper = contours[20]
    middle = lambda P: float(np.interp(P, Pes, 0.5*(lower + upper)))
    axA.text(3.37, middle(3.37), "Long waves\ngrow", multialignment="center", linespacing=1.1, rotation_mode="anchor",
             rotation=page_angle(axA, (2.87, middle(2.87)), (3.87, middle(3.87))), **text)
    frame = dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="0.2", lw=0.8*scale)
    axA.text(1.45, 0.928, r"$\bar a>a_c$", bbox=frame, **text)
    axA.text(0.88, 0.335, r"$\bar a<a_c$", bbox=frame, **text)
    axA.text(2.30, 0.762, "Polarised steady states stable", **text)
    axA.text(1.05, 0.165, "No polarised\nsteady states", linespacing=1.15, **text)
    axA.set_xlabel(r"$\mathrm{Pe}$"); axA.set_ylabel(r"$\gamma\bar a$")
    axA.set_title(r"\textbf{(a)} Existence and stability of polarised states")
    axA.legend(loc="upper right", handlelength=2.4, handletextpad=0.5, labelspacing=0.3, borderpad=0.4, borderaxespad=0.5, **LEGEND)
    box(axA, grid=False)

    # (b) emergence of a pulse
    profiles, cells = aligned_profiles(), np.arange(100) - 50
    for (a, p), grey in zip(profiles, np.linspace(0.78, 0.0, len(profiles))):
        axB1.plot(cells, a, color=str(grey), lw=1.1*scale)
        axB2.plot(cells, p, color=str(grey), lw=1.1*scale)
    a, p = profiles[-1]
    J = a - np.roll(a, -1) + PE*p*a                           # flux from cell i to cell i + 1 (here p- = 0)
    assert J.min() > 0
    axB2.fill_between(cells, J/(J + kappa), p, color="#f3cfca", lw=0, zorder=0.8)
    axB2.plot(cells, J/(J + kappa), color=RED, lw=1.1*scale, ls=(0, (3.5, 1.6)), zorder=3)
    axB2.annotate("PIN lag", xy=(5.0, 0.225), xytext=(13.5, 0.30), color=RED, fontsize=SMALL, ha="left", va="center", zorder=6,
                  arrowprops=dict(arrowstyle="-|>", color=RED, lw=0.7*scale, mutation_scale=6*scale, shrinkA=1, shrinkB=0))
    axB2.text(5.5, 0.435, r"$J_i/(\kappa+J_i)$", color=RED, fontsize=SMALL, ha="left", va="center")

    # reference lines, labelled on the right of the panels
    for ax, y, style, name in ((axB1, abar, (0, (1, 1.3)), r"$\bar a$"), (axB1, A_C, (0, (4, 2)), r"$a_c$"),
                               (axB1, g_LW(PE, DELTA)/GAMMA, (0, (5, 1.5, 1, 1.5)), r"$a_{\mathrm{LW}}$"),
                               (axB2, 1 - A_C/abar, (0, (4, 2)), r"$1-a_c/\bar a$")):
        ax.axhline(y, color="0.15", lw=0.8*scale, ls=style, zorder=1)
        fig.text(1.012, y, name, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=SMALL)
    axB1.set_xlim(-50, 49); axB1.set_ylim(0.77, 1.66); axB2.set_ylim(-0.015, 0.50)
    axB2.set_xticks(np.arange(-40, 41, 20))
    axB1.set_yticks(np.arange(0.8, 1.61, 0.2)); axB2.set_yticks(np.arange(0, 0.51, 0.1))
    axB1.set_ylabel(r"$a_i$"); axB2.set_ylabel(r"$p^+_i$"); axB2.set_xlabel("cell, co-moving frame")
    axB1.tick_params(labelbottom=False)
    arrow(axB1, (-9.5, 1.05), (-0.45, 1.60), "k", 0.8*scale, 8*scale, zorder=6)
    axB1.text(-3.6, 1.57, "time", ha="right", va="center", fontsize=SMALL)
    axB1.set_title(r"\textbf{(b)} Emergence of a pulse ($N=100$)")
    box(axB1); box(axB2)
    fig.align_ylabels([axB1, axB2])
    baseline_xlabels(fig, (axA, axB2))
    return fig


# ======================================================================================================================
# Command line
# ======================================================================================================================
def main():
    parser = argparse.ArgumentParser(description="Draw Figure 8.")
    parser.add_argument("--simulate", action="store_true", help="run the simulation again before drawing")
    if parser.parse_args().simulate or not DATA.exists():
        print("running the simulation", flush=True)
        DATA.parent.mkdir(exist_ok=True)
        np.savez_compressed(DATA, **simulate())
    plt.rcParams.update(STYLE)
    OUTPUT.parent.mkdir(exist_ok=True)
    draw(dict(np.load(DATA))).savefig(OUTPUT)
    print("drawn in figures/figure8.pdf")


if __name__ == "__main__":
    main()
