"""
Figure 4 of the paper

    Multiscale models for polar auxin transport in plants. Part 2. With-the-flux transport
    Alexis Farman, Adriana T. Dawes, and Benjamin J. Walker

Redistribution of auxin and reversal of the PIN polarity on a ring, for (Pe, gamma, delta) = (2, 3, 3): auxin (top) and polarity
p+_i - p-_i (bottom) at (a) tau = 0.00375, (b) tau = 0.06, and (c) tau = 0.15. Red: rightward polarity; blue: leftward polarity;
dashed line: auxin threshold a_c = 1/2.

    python figure4.py               draw the figure from the saved results of the simulation
    python figure4.py --simulate    run the simulation again (5 seconds), and then draw the figure

The saved results are in data/figure4.npz, and the figure is written to figures/figure4.pdf.

Notation. Pe, gamma, and delta are the parameters of the paper, and a_c = delta/(gamma Pe) is the auxin threshold. There are N
cells, and eps = 1/N. Time is the PIN time theta = t/eps^2, and the advective time is tau = eps theta. A state is an array Y of
shape (3, N) with rows a, p+, and p-.
"""
import argparse
import os
from pathlib import Path

os.environ["PATH"] = "/Library/TeX/texbin" + os.pathsep + os.environ.get("PATH", "")          # default location of LaTeX on macOS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA, OUTPUT = HERE/"data"/"figure4.npz", HERE/"figures"/"figure4.pdf"

PARAMETERS = (2.0, 3.0, 3.0)                                  # (Pe, gamma, delta), with the auxin threshold a_c = 1/2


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


def rk4_step(rhs, Y, dt, Pe, gamma, delta):
    k1 = rhs(Y, Pe, gamma, delta)
    k2 = rhs(Y + 0.5*dt*k1, Pe, gamma, delta)
    k3 = rhs(Y + 0.5*dt*k2, Pe, gamma, delta)
    k4 = rhs(Y + dt*k3, Pe, gamma, delta)
    return Y + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)


def rk4_run(rhs, Y, dt, theta_eval, Pe, gamma, delta):
    """Fourth-order Runge-Kutta with the fixed step dt, from theta = 0; returns the states at the times theta_eval (multiples of dt)."""
    states, n = [], 0
    for theta in theta_eval:
        while n < round(theta/dt):
            Y = rk4_step(rhs, Y, dt, Pe, gamma, delta)
            n += 1
        states.append(Y)
    return np.array(states)


def unpolarised(N, auxin):
    """State with the given auxin (a number or a profile) and no membrane PIN."""
    Y = np.zeros((3, N))
    Y[0] = auxin
    return Y


# ======================================================================================================================
# Simulation
# ======================================================================================================================
def simulate():
    """
    Redistribution of auxin on a ring of 1600 cells, from the auxin 1 + 0.1 cos(2 pi x) without membrane PIN. A relative random
    perturbation of size 1e-8 breaks the mirror symmetry of the initial profile.
    """
    N, tau = 1600, np.array([0.00375, 0.06, 0.15])
    x = (np.arange(N) + 0.5)/N
    auxin = (1 + 0.1*np.cos(2*np.pi*x))*(1 + 1e-8*np.random.default_rng(2).standard_normal(N))
    return dict(x=x, tau=tau, Y=rk4_run(ring_rhs, unpolarised(N, auxin), 0.01, tau*N, *PARAMETERS).astype(np.float32))


# ======================================================================================================================
# Drawing
# ======================================================================================================================
# The figure has the text width of the paper, so that it prints at scale 1: titles and axis labels 9 pt; ticks, legends, and
# annotations 8 pt. The text is set with LaTeX.

WIDTH = 444.53284/72.27                                       # inches
SMALL = 8                                                     # font size of the annotations
BLUE, RED, GREY = "#1f4e8a", "#c0392b", "0.45"                # blue: leftward transport; red: rightward transport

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


def draw(D):
    """The figure, from the arrays D that simulate() returns."""
    a_c, lw, dark, threshold = 0.5, 1.0, "0.2", "0.42"        # dark: event labels; threshold: the line at a_c and its label
    titles = (r"\textbf{(a)} Accumulation and depletion", r"\textbf{(b)} Pulse propagation", r"\textbf{(c)} After polarity reversal")
    times = (r"$\tau=0.00375$", r"$\tau=0.06$", r"$\tau=0.15$")
    label = dict(fontsize=SMALL, color=dark, ha="center", va="center")
    pointer = lambda shrinkA, shrinkB: dict(arrowstyle="-|>", color=dark, lw=0.9, mutation_scale=7.2, shrinkA=shrinkA, shrinkB=shrinkB)

    def with_zeros(x, m):
        """Insert the zeros of the piecewise-linear polarity, so that red and blue meet exactly at zero."""
        k = np.flatnonzero(m[:-1]*m[1:] < 0)
        zeros = x[k] - m[k]*(x[k + 1] - x[k])/(m[k + 1] - m[k])
        x, m = np.concatenate([x, zeros]), np.concatenate([m, np.zeros(len(zeros))])
        order = np.argsort(x, kind="stable")
        return x[order], m[order]

    # layout in inches: bottom margin, polarity row, gap, auxin row, title band; left margin, gap between columns, right margin
    B0, HP, HG, HA, TOP = 0.335, 0.72, 0.06, 0.90, 0.175
    L0, G, R0 = 0.51, 0.33, 0.12
    WC = (WIDTH - L0 - 2*G - R0)/3
    fig, add = page(B0 + HP + HG + HA + TOP)
    auxin = [add(L0 + c*(WC + G), B0 + HP + HG, WC, HA) for c in range(3)]
    polarity = [add(L0 + c*(WC + G), B0, WC, HP, sharex=auxin[c]) for c in range(3)]

    x = (D["x"] + 0.25) % 1 - 0.25                            # the ring is shown on [-1/4, 3/4)
    order = np.argsort(x)
    for c, Y in enumerate(D["Y"].astype(float)[:, :, order]):
        ax = auxin[c]
        ax.axhline(a_c, color=threshold, lw=0.82, ls=(0, (3.5, 2)), zorder=1)
        ax.plot(x[order], Y[0], color="k", lw=lw, zorder=4)
        ax.set_ylim(0.3, 3.45); ax.set_yticks([1, 2, 3])
        ax.set_title(titles[c])
        ax.text(0.975, 0.955, times[c], transform=ax.transAxes, fontsize=SMALL, ha="right", va="top")
        ax.tick_params(labelbottom=False)

        ax = polarity[c]
        xp, m = with_zeros(x[order], Y[1] - Y[2])
        ax.axhline(0, color=GREY, lw=0.55, zorder=2)
        for side, colour in ((m >= 0, RED), (m <= 0, BLUE)):
            ax.fill_between(xp, 0, m, where=side, color=colour, alpha=0.13, lw=0, interpolate=True, zorder=1)
        for side, colour in ((m >= 0, RED), (m <= 0, BLUE)):
            ax.plot(xp, np.where(side, m, np.nan), color=colour, lw=lw, zorder=4)
        ax.set_ylim(-0.98, 0.72); ax.set_yticks([-0.5, 0, 0.5])
        ax.set_xlim(-0.25, 0.75)
        ax.set_xticks([-0.25, 0, 0.25, 0.5, 0.75], [r"$-0.25$", r"$0$", r"$0.25$", r"$0.5$", r"$0.75$"])
        ax.set_xlabel(r"$x$")
        for ax in (auxin[c], polarity[c]):
            box(ax)
            if c > 0:
                ax.tick_params(labelleft=False)

    # tick labels of the first column, with a_c named at the dashed line
    auxin[0].set_yticklabels([r"$1$", r"$2$", r"$3$"])
    auxin[0].set_yticks([a_c], labels=[r"$a_c$"], minor=True)
    auxin[0].tick_params(axis="y", which="minor", length=0)
    for t in auxin[0].yaxis.get_minorticklabels():
        t.set_color(threshold)
    polarity[0].set_yticklabels([r"$-0.5$", r"$0$", r"$0.5$"])
    auxin[0].set_ylabel(r"$a_i$"); polarity[0].set_ylabel(r"$p_i^+-p_i^-$")
    fig.align_ylabels([auxin[0], polarity[0]])

    # (a): accumulation at the initial minimum x = 1/2, depletion at the initial maximum x = 0
    auxin[0].annotate(r"depletion", xy=(0.0, 1.17), xytext=(0.0, 2.0), zorder=6, arrowprops=pointer(1.5, 0), **label)
    auxin[0].annotate(r"accumulation", xy=(0.5, 1.66), xytext=(0.5, 2.38), zorder=6, arrowprops=pointer(1.5, 0), **label)
    ax = polarity[0]
    ax.text(0.17, 0.255, r"rightward", fontsize=SMALL, color=RED, ha="center", va="center")
    for start, end, y, colour in ((0.34, 0.475, 0.255, RED), (-0.045, -0.205, -0.24, BLUE), (0.705, 0.545, -0.24, BLUE)):
        arrow(ax, (start, y), (end, y), colour, 0.9, 7.2, zorder=6)
    ax.text(0.60, -0.75, r"leftward", fontsize=SMALL, color=BLUE, ha="center", va="center")
    # (b): the pulse moves left, into the rightward-polarised region, and reverses its polarity
    arrow(auxin[1], (0.30, 2.85), (0.06, 2.85), "k", 1.0, 7.7, zorder=6)
    auxin[1].text(0.10, 2.3, r"pulse motion", **label)
    polarity[1].annotate("polarity\nreverses", xy=(0.348, 0.0), xytext=(0.6, 0.36), linespacing=1.0, zorder=6,
                         arrowprops=pointer(1.0, 0.5), **label)
    # (c): the bracket marks the formerly rightward-polarised region, 0 < x < 1/2
    polarity[2].plot([0, 0, 0.5, 0.5], [0.11, 0.2, 0.2, 0.11], color=dark, lw=0.9, zorder=5, solid_joinstyle="miter")
    polarity[2].text(0.25, 0.44, r"formerly rightward", **label)
    return fig


# ======================================================================================================================
# Command line
# ======================================================================================================================
def main():
    parser = argparse.ArgumentParser(description="Draw Figure 4.")
    parser.add_argument("--simulate", action="store_true", help="run the simulation again before drawing")
    if parser.parse_args().simulate or not DATA.exists():
        print("running the simulation", flush=True)
        DATA.parent.mkdir(exist_ok=True)
        np.savez_compressed(DATA, **simulate())
    plt.rcParams.update(STYLE)
    OUTPUT.parent.mkdir(exist_ok=True)
    draw(dict(np.load(DATA))).savefig(OUTPUT)
    print("drawn in figures/figure4.pdf")


if __name__ == "__main__":
    main()
