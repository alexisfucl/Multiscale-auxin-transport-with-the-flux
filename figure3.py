"""
Figure 3 of the paper

    Multiscale models for polar auxin transport in plants. Part 2. With-the-flux transport
    Alexis Farman, Adriana T. Dawes, and Benjamin J. Walker

Initial selection of the PIN polarity on a ring, for (Pe, gamma, delta) = (2, 3, 3).
  (a) Interfacial polarity that forms from unallocated PIN, rescaled by its growth, at theta = 0.5 and 1 for N = 400, with the
      prediction -M_sep(x). The strip above shows the initial auxin A(x).
  (b) Largest relative error in (a) against N.
  (c) Fraction of the cells that select the rightward polarity from a uniform initial bias M_0, for N = 400 and 1600, with the
      predicted fraction.

    python figure3.py               draw the figure from the saved results of the simulations
    python figure3.py --simulate    run the simulations again (10 seconds), and then draw the figure

The saved results are in data/figure3.npz, and the figure is written to figures/figure3.pdf.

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
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
DATA, OUTPUT = HERE/"data"/"figure3.npz", HERE/"figures"/"figure3.pdf"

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
# Simulations
# ======================================================================================================================
def initial_auxin(x):
    """Initial auxin A(x) , and its derivative."""
    return 1 + 0.1*np.cos(2*np.pi*x), -0.2*np.pi*np.sin(2*np.pi*x)


def simulate():
    """
    Initial selection of the PIN polarity on a ring, from the auxin A(x) at the cell centres.

    (a), (b): no membrane PIN at theta = 0. At theta = 0.5 and 1, the interfacial polarity M = (p+_i - p-_{i+1})/eps is compared with
      the leading-order prediction M_sep(x) (1 - exp(sigma(x) theta)), where M_sep = A_x/(Pe (A - a_c)) and
      sigma = gamma Pe (A - a_c). The error is the largest relative error over the interfaces with |A_x| > 0.3, that is, away from the
      extrema of A, where M_sep vanishes.
    (c): uniform initial bias p+ = eps M_0 (or p- = -eps M_0 if M_0 < 0). The fraction of cells with p+ > p- at theta = 4 is compared
      with the fraction of cells with M_0 > M_sep(x_i).
    """
    Pe, gamma, delta = PARAMETERS
    a_c, dt = delta/(gamma*Pe), 0.005
    rings, thetas = np.array([200, 400, 800, 1600, 3200]), (0.5, 1.0)
    error = []
    for N in rings:
        x_cell, x_face = (np.arange(N) + 0.5)/N, (np.arange(N) + 1.0)/N
        states = rk4_run(ring_rhs, unpolarised(N, initial_auxin(x_cell)[0]), dt, thetas, *PARAMETERS)
        A, A_x = initial_auxin(x_face)
        sigma, M_sep = gamma*Pe*(A - a_c), A_x/(Pe*(A - a_c))
        use = np.abs(A_x) > 0.3
        M = [N*(Y[1] - np.roll(Y[2], -1)) for Y in states]
        predicted = [M_sep*(1 - np.exp(sigma*theta)) for theta in thetas]
        error.append([np.max(np.abs(m[use] - p[use])/np.abs(p[use])) for m, p in zip(M, predicted)])
        if N == 400:
            x, polarity = x_face, np.array([m/(np.exp(sigma*theta) - 1) for m, theta in zip(M, thetas)])

    M_0 = np.round(np.arange(-46, 47)*0.025, 10)
    fraction = []
    for N in (400, 1600):
        A, A_x = initial_auxin((np.arange(N) + 0.5)/N)
        Y = np.zeros((len(M_0), 3, N))
        Y[:, 0] = A
        Y[:, 1] = np.where(M_0[:, None] > 0, M_0[:, None]/N, 0.0)
        Y[:, 2] = np.where(M_0[:, None] < 0, -M_0[:, None]/N, 0.0)
        Y = rk4_run(ring_rhs, Y, dt, [4.0], *PARAMETERS)[-1]
        M_sep = A_x/(Pe*(A - a_c))
        fraction.append((Y[:, 1] > Y[:, 2]).mean(1))
    return dict(N=rings, error=np.array(error).T, x=x, polarity=polarity, M_0=M_0, fraction=np.array(fraction),
                predicted=(M_0[:, None] > M_sep).mean(1), max_M_sep=M_sep.max())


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
    Pe, gamma, delta = PARAMETERS
    lw = 1.0
    marker = lambda shape, size, colour: dict(ls="none", marker=shape, ms=size, mfc="white", mec=colour, mew=0.88)
    grey, orange = "0.5", "#e08214"                           # (a), (b): theta = 0.5 and theta = 1
    early, late = marker("o", 3.3, grey), marker("s", 2.85, orange)
    N400, N1600 = marker("o", 3.3, "0.6"), marker("D", 2.65, "0.15")
    legend = dict(handlelength=1.3, handletextpad=0.4, borderpad=0.3, labelspacing=0.15, borderaxespad=0.3, **LEGEND)
    theory = Line2D([], [], color="k", lw=lw)

    # layout in inches: bottom margin, main row, gap, strip, title band; left margin, widths of (a), (b), and the gaps
    B0, HM, HS, HT, TOP = 0.335, 1.03, 0.06, 0.28, 0.18
    L0, WA, G1, WE, G2, R0 = 0.51, 1.76, 0.42, 0.70, 0.50, 0.01
    WB = WIDTH - (L0 + WA + G1 + WE + G2 + R0)
    fig, add = page(B0 + HM + HS + HT + TOP)
    xs = np.linspace(0, 1, 400)
    A, A_x = initial_auxin(xs)

    # (a), strip: the initial auxin, with arrows down its gradient
    strip = add(L0, B0 + HM + HS, WA, HT)
    strip.plot(xs, A, color="k", lw=lw, zorder=2)
    for x0, x1 in ((0.13, 0.37), (0.87, 0.63)):
        arrow(strip, (x0, initial_auxin(x0)[0] + 0.055), (x1, initial_auxin(x1)[0] + 0.055), "0.3", 0.9, 7.7, zorder=3)
    strip.set_xlim(0, 1); strip.set_ylim(0.86, 1.19)
    strip.set_yticks([0.9, 1.1], [r"$0.9$", r"$1.1$"])
    strip.set_xticks([0, 0.25, 0.5, 0.75, 1]); strip.tick_params(labelbottom=False)
    strip.set_ylabel(r"$A$")
    strip.set_title(r"\textbf{(a)} Polarity points down the gradient")
    box(strip)

    # (a), main: rescaled interfacial polarity for N = 400, at every tenth interface
    ax = add(L0, B0, WA, HM, sharex=strip)
    ax.plot(xs, -A_x/(Pe*(A - delta/(gamma*Pe))), color="k", lw=lw, zorder=5)
    ax.plot(D["x"][2::10], D["polarity"][0][2::10], zorder=3, **early)
    ax.plot(D["x"][7::10], D["polarity"][1][7::10], zorder=3, **late)
    ax.axhline(0, color=GREY, lw=0.55)
    ax.set_xlim(0, 1); ax.set_ylim(-1.0, 0.9)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], [r"$0$", r"$0.25$", r"$0.5$", r"$0.75$", r"$1$"])
    ax.set_yticks([-0.5, 0, 0.5], [r"$-0.5$", r"$0$", r"$0.5$"])
    ax.set_xlabel(r"$x$"); ax.set_ylabel(r"$M/(\mathrm e^{\sigma(x)\theta}-1)$")
    ax.text(0.975, 0.78, r"rightward", fontsize=SMALL, color="0.3", va="center", ha="right")
    ax.text(0.975, -0.88, r"leftward", fontsize=SMALL, color="0.3", va="center", ha="right")
    ax.legend([theory, Line2D([], [], **early), Line2D([], [], **late)],
              [r"$-M_{\mathrm{sep}}(x)$", r"$\theta=0.5$", r"$\theta=1$"], loc="lower left", **legend)
    box(ax)
    fig.align_ylabels([strip, ax])

    # (b): largest relative error in (a), with a guide proportional to 1/N
    ax = add(L0 + WA + G1, B0, WE, HM + HS + HT)
    N = D["N"].astype(float)
    ax.loglog(N, D["error"][0], color=grey, lw=0.77, marker="o", ms=2.85, mfc="white", mec=grey, mew=0.77)
    ax.loglog(N, D["error"][1], color=orange, lw=0.77, marker="s", ms=2.65, mfc="white", mec=orange, mew=0.77)
    guide = 0.5*float(np.exp(np.mean(np.log(D["error"][0]*N))))
    ax.loglog(N, guide/N, color="0.25", lw=0.83, ls=(0, (2.5, 1.5)))
    ax.text(1150, 0.8*guide/1150, r"$N^{-1}$", fontsize=SMALL, color="0.25", ha="right", va="top")
    ax.set_xlim(150, 4300); ax.set_ylim(2.3e-4, 0.17)
    ax.minorticks_off()
    ax.set_xticks([200, 800, 3200], [r"$200$", r"$800$", r"$3200$"])
    ax.set_yticks([1e-3, 1e-2, 1e-1], [r"$0.001$", r"$0.01$", r"$0.1$"])
    ax.set_xlabel(r"$N$"); ax.set_title(r"\textbf{(b)} Error")
    box(ax)

    # (c): fraction of rightward-polarised cells at theta = 4 against the initial bias
    ax = add(L0 + WA + G1 + WE + G2, B0, WB, HM + HS + HT)
    M_0, predicted, largest, right = D["M_0"], D["predicted"], float(D["max_M_sep"]), 1.26
    ax.plot(np.r_[-right, M_0, right], np.r_[predicted[0], predicted, predicted[-1]], color="k", lw=lw, zorder=5)
    ax.plot(M_0, D["fraction"][0], zorder=3, **N400)
    ax.plot(M_0[1::2], D["fraction"][1][1::2], zorder=4, **N1600)
    for v in (largest, -largest):
        ax.axvline(v, color="0.2", lw=1.1, ls=(0, (1, 1.6)), zorder=1)
    centred = dict(fontsize=SMALL, ha="center", va="center", linespacing=1.1)
    ax.text(-(right + largest)/2, 0.76, "left\npolarised", color=BLUE, **centred)
    ax.text(0.0, 0.76, "mixed\npolarity", color="0.15", **centred)
    ax.text((right + largest)/2, 0.76, "right\npolarised", color=RED, **centred)
    ax.text(-largest - 0.03, 0.97, r"$\min M_{\mathrm{sep}}$", fontsize=SMALL, ha="right", va="center")
    ax.text(largest + 0.03, 0.03, r"$\max M_{\mathrm{sep}}$", fontsize=SMALL, ha="left", va="center")
    ax.set_xlim(-right, right); ax.set_ylim(-0.05, 1.05)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1], [r"$-1$", r"$-0.5$", r"$0$", r"$0.5$", r"$1$"])
    ax.set_yticks([0, 0.5, 1], [r"$0$", r"$0.5$", r"$1$"])
    ax.set_xlabel(r"initial bias $M_0$"); ax.set_ylabel(r"fraction rightward")
    ax.set_title(r"\textbf{(c)} A weak bias can override the gradient", loc="right")
    ax.legend([theory, Line2D([], [], **N400), Line2D([], [], **N1600)], [r"theory", r"$N=400$", r"$N=1600$"],
              loc="lower right", bbox_to_anchor=(largest - 0.04, -0.05), bbox_transform=ax.transData, **legend)
    box(ax)
    return fig


# ======================================================================================================================
# Command line
# ======================================================================================================================
def main():
    parser = argparse.ArgumentParser(description="Draw Figure 3.")
    parser.add_argument("--simulate", action="store_true", help="run the simulations again before drawing")
    if parser.parse_args().simulate or not DATA.exists():
        print("running the simulations", flush=True)
        DATA.parent.mkdir(exist_ok=True)
        np.savez_compressed(DATA, **simulate())
    plt.rcParams.update(STYLE)
    OUTPUT.parent.mkdir(exist_ok=True)
    draw(dict(np.load(DATA))).savefig(OUTPUT)
    print("drawn in figures/figure3.pdf")


if __name__ == "__main__":
    main()
