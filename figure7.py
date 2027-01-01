"""
Figure 7 of the paper

    Multiscale models for polar auxin transport in plants. Part 2. With-the-flux transport
    Alexis Farman, Adriana T. Dawes, and Benjamin J. Walker

A front that reaches the outflow boundary, for A_L = 1.6, A_R = 1.4, and an initial front from 1.6 down to 1.4.
  (a) Auxin on N = 200 cells at tau = 0, 0.15, 0.3, 0.4, and 0.6 (light to dark), with the two-term composite solution.
  (b) The 14 cells next to the outflow, at the same times, with the leading-order and two-term composite solutions.
  (c) Largest error of both composites at tau = 0.5 against N, over all cells and in the cell j = N - i = 1.

    python figure7.py               draw the figure from the saved results of the simulations
    python figure7.py --simulate    run the simulations again (2 seconds), and then draw the figure

The saved results are in data/figure7.npz, and the figure is written to figures/figure7.pdf.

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
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Rectangle
from scipy.integrate import solve_ivp
from scipy.special import erf

HERE = Path(__file__).resolve().parent
DATA, OUTPUT = HERE/"data"/"figure7.npz", HERE/"figures"/"figure7.pdf"

REFERENCE = PE, GAMMA, DELTA = (1.2, 0.5, 0.5)                # (Pe, gamma, delta): the reference parameters of the paper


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
# Composite solution
# ======================================================================================================================
class Front:
    """
    Matched asymptotic solution for rightward transport between fixed boundary values (Section 5), when the initial auxin is a smooth
    front a_init(x) = A_L + (B - A_L) (1 + erf((x - x_c)/w))/2 and the outflow value is A_R. With x_i = i/N and j = N - i:

      outer solution           a^(0) = a_init(x - Pe tau),   a^(1) = tau G(x - Pe tau),   G = d/dx[D(a_init) d a_init/dx],
                               where D is the effective diffusivity that includes the PIN lag;
      outflow boundary layer   A^(0)_j = b_0 + (A_R - b_0) R^{-j},   R = 1 + Pe (1 - a_c/b_0),   b_0 = a^(0)(1, tau),
                               and A^(1)_j in closed form (method layer_correction);
      composite                a_i = a^(0) + eps a^(1) + [A^(0)_j - b_0] + eps [A^(1)_j - b_1 + j a^(0)_x(1, tau)],   b_1 = a^(1)(1, tau).
    """
    def __init__(self, A_L, B, A_R, x_c, w, Pe, gamma, delta):
        self.A_L, self.B, self.A_R, self.x_c, self.w = A_L, B, A_R, x_c, w
        self.Pe, self.gamma, self.a_c = Pe, gamma, delta/(gamma*Pe)

    def initial(self, x):
        """a_init and its first two derivatives."""
        z = (np.asarray(x, dtype=float) - self.x_c)/self.w
        a = self.A_L + 0.5*(self.B - self.A_L)*(1 + erf(z))
        a_x = (self.B - self.A_L)/(self.w*np.sqrt(np.pi))*np.exp(-z**2)
        return a, a_x, -2*z/self.w*a_x

    def outer(self, x, tau):
        """a^(0), its x-derivative, and a^(1)."""
        Pe, gamma, a_c = self.Pe, self.gamma, self.a_c
        a, a_x, a_xx = self.initial(np.asarray(x) - Pe*tau)
        D = 1 + Pe/2 + (1 - Pe/(gamma*a))*a_c/(a - a_c)
        D_a = (Pe/(gamma*a**2))*a_c/(a - a_c) - (1 - Pe/(gamma*a))*a_c/(a - a_c)**2
        return a, a_x, tau*(D_a*a_x**2 + D*a_xx)

    def layer_correction(self, j, R, b0, b0_t, b1):
        """A^(1)_j = (b0_t/Pe) j + b1 + (c0 + c1 j) R^{-j} + (d0 + d1 j) R^{-2j}, where b0_t = d b_0/d tau."""
        Pe, gam, AR = self.Pe, self.gamma, self.A_R
        c0 = ((-AR**2*Pe**2*R*b0_t - AR**2*Pe**2*b0_t + 2*AR**2*Pe*R**2*b0_t - 2*AR**2*Pe*b0_t - AR**2*R**3*b0_t
              + AR**2*R**2*b0_t + AR**2*R*b0_t - AR**2*b0_t + 2*AR*Pe**2*R*b0*b0_t + 2*AR*Pe**2*b0*b0_t - 5*AR*Pe*R**2*b0*b0_t
              + AR*Pe*R*b0*b0_t + 4*AR*Pe*b0*b0_t + 3*AR*R**3*b0*b0_t - 4*AR*R**2*b0*b0_t - AR*R*b0*b0_t + 2*AR*b0*b0_t
              - Pe**2*R*b0**2*b0_t - Pe**2*b0**2*b0_t - Pe*R**4*b0**2*b1 + 3*Pe*R**3*b0**2*b1 - 3*Pe*R**2*b0**2*b1
              + 3*Pe*R**2*b0**2*b0_t + Pe*R*b0**2*b1 - Pe*R*b0**2*b0_t - 2*Pe*b0**2*b0_t - 2*R**3*b0**2*b0_t
              + 3*R**2*b0**2*b0_t - b0**2*b0_t)/(Pe*R*b0**2*(R**3 - 3*R**2 + 3*R - 1)))
        c1 = ((-AR*Pe**2*R*b0*b1*gam + AR*Pe**2*b0*b1*gam + AR*Pe**2*b0_t + AR*Pe*R**2*b0*b1*gam - 2*AR*Pe*R*b0*b1*gam
              - AR*Pe*R*b0_t + AR*Pe*b0*b1*gam + AR*Pe*b0_t + Pe**2*R*b0**2*b1*gam - Pe**2*b0**2*b1*gam - Pe**2*b0*b0_t
              - Pe*R**2*b0**2*b1*gam + 2*Pe*R*b0**2*b1*gam + Pe*R*b0*b0_t - Pe*b0**2*b1*gam - Pe*b0*b0_t
              + R**2*b0**2*b0_t*gam - R*b0**2*b0_t*gam)/(Pe*R*b0**2*gam*(R - 1)))
        d0 = (b0_t*(AR**2*Pe**2*R + AR**2*Pe**2 - 2*AR**2*Pe*R**2 + 2*AR**2*Pe + AR**2*R**3 - AR**2*R**2 - AR**2*R + AR**2
              - 2*AR*Pe**2*R*b0 - 2*AR*Pe**2*b0 + 5*AR*Pe*R**2*b0 - AR*Pe*R*b0 - 4*AR*Pe*b0 - 3*AR*R**3*b0 + 4*AR*R**2*b0
              + AR*R*b0 - 2*AR*b0 + Pe**2*R*b0**2 + Pe**2*b0**2 - 3*Pe*R**2*b0**2 + Pe*R*b0**2 + 2*Pe*b0**2 + 2*R**3*b0**2
              - 3*R**2*b0**2 + b0**2)/(Pe*R*b0**2*(R**3 - 3*R**2 + 3*R - 1)))
        d1 = (b0_t*(AR**2*Pe**2 - 2*AR**2*Pe*R + 2*AR**2*Pe + AR**2*R**2 - 2*AR**2*R + AR**2 - 2*AR*Pe**2*b0 + 4*AR*Pe*R*b0
              - 4*AR*Pe*b0 - 2*AR*R**2*b0 + 4*AR*R*b0 - 2*AR*b0 + Pe**2*b0**2 - 2*Pe*R*b0**2 + 2*Pe*b0**2 + R**2*b0**2
              - 2*R*b0**2 + b0**2)/(Pe*R*b0**2*(R**2 - 2*R + 1)))
        w = R**(-j)
        return b0_t/Pe*j + b1 + (c0 + c1*j)*w + (d0 + d1*j)*w**2

    def composite(self, N, tau, two_terms=True):
        """Two-term or leading-order composite solution at the N cells."""
        i = np.arange(1, N + 1); j = (N - i).astype(float)
        a0, _, a1 = self.outer(i/N, tau)
        b0, b0_x, b1 = (float(v[0]) for v in self.outer(np.array([1.0]), tau))
        R = 1 + self.Pe*(1 - self.a_c/b0)
        a = a0 + (self.A_R - b0)*R**(-j)
        if two_terms:
            a = a + (a1 + self.layer_correction(j, R, b0, -self.Pe*b0_x, b1) - b1 + j*b0_x)/N
        a[0], a[-1] = self.A_L, self.A_R
        return a

    def initial_state(self, N):
        """Initial state of the discrete model: composite auxin at tau = 0, with the quasi-steady PIN p+ = 1 - a_c/a^(0)."""
        Y = unpolarised(N, self.composite(N, 0.0))
        Y[1, :-1] = 1 - self.a_c/self.outer(np.arange(1, N)/N, 0.0)[0]
        return Y


FRONT = Front(A_L=1.6, B=1.4, A_R=1.4, x_c=0.5, w=0.12, Pe=PE, gamma=GAMMA, delta=DELTA)


# ======================================================================================================================
# Simulations
# ======================================================================================================================
def simulate():
    """
    The front FRONT crosses the domain and reaches the outflow boundary, on N = 50 to 3200 cells: states for N = 200, and the largest
    errors of both composite solutions at tau = 0.5, over all cells and in the cell j = N - i = 1.
    """
    tau, rings = np.array([0.0, 0.15, 0.3, 0.4, 0.5, 0.6]), np.array([50, 100, 200, 400, 800, 1600, 3200])
    errors = dict(leading_all=[], leading_j1=[], two_term_all=[], two_term_j1=[])
    for N in rings:
        Y = adaptive_run(dirichlet_rhs, FRONT.initial_state(N), tau*N, *REFERENCE, rtol=1e-12, atol=1e-14)
        if N == 200:
            states = Y
        for name, two_terms in (("leading", False), ("two_term", True)):
            error = np.abs(Y[4, 0] - FRONT.composite(N, 0.5, two_terms))
            errors[name + "_all"].append(error.max()); errors[name + "_j1"].append(error[N - 2])
    return dict(tau=tau, Y=states, N=rings, **errors)


# ======================================================================================================================
# Drawing
# ======================================================================================================================
# The figure has the text width of the paper, so that it prints at scale 1: titles and axis labels 9 pt; ticks, legends, and
# annotations 8 pt. The text is set with LaTeX.

WIDTH = 444.53284/72.27                                       # inches
SMALL = 8                                                     # font size of the annotations
GREY = "0.45"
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
    N, j_max, every = 200, 14, 6                              # (b) shows the cells j <= j_max, and (a) every sixth cell
    lw, thin, dashes = 1.0, 0.9, (0, (2.5, 1.5))              # solid curves, and dashed curves
    dark, time = "0.3", "0.2"                                 # legend handles of (a) and (b); arrow of time and its label
    cells = dict(ls="none", marker="o", mfc="white", mew=0.65)
    legend = dict(handlelength=1.3, handletextpad=0.45, labelspacing=0.2, borderpad=0.3, **LEGEND)

    # layout in inches: bottom margin, title band; left margin, gaps between the panels, right margin, width of (b) and (c)
    H, B0, TOP = 2.10, 0.350, 0.160
    L0, G1, G2, R0, WB = 0.375, 0.49, 0.57, 0.012, 1.555
    HA, WA = H - B0 - TOP, WIDTH - L0 - G1 - G2 - R0 - WB - WB
    fig, add = page(H)
    xb = L0 + WA + G1
    ax1, ax2, ax3 = add(L0, B0, WA, HA), add(xb, B0, WB, HA), add(xb + WB + G2, B0, WB, HA)
    xlim_b, ylim_b = (j_max + 0.3, -0.3), (1.28, 1.62)        # j increases to the left, so that the outflow is on the right
    zoom_x = 1 - xlim_b[0]/N                                  # left edge of the window of (b) in (a)

    # (a), (b): discrete model and composite solutions at five times
    i = np.arange(1, N + 1); x = i/N; j = N - i
    near = j <= j_max
    times = (0, 1, 2, 3, 5)                                   # all times but tau = 0.5
    for k, colour in zip(times, plt.get_cmap("Reds")(np.linspace(0.42, 0.95, len(times)))):
        a, tau = D["Y"][k, 0], D["tau"][k]
        two, leading = FRONT.composite(N, tau), FRONT.composite(N, tau, two_terms=False)
        ax1.plot(x, two, color=colour, lw=lw, zorder=2)
        ax1.plot(x[::every], a[::every], ms=2.4, mec=colour, zorder=3, **cells)
        ax2.plot(j[near], two[near], color=colour, lw=lw, zorder=2)
        ax2.plot(j[near], leading[near], color=colour, lw=thin, ls=dashes, zorder=2)
        ax2.plot(j[near], a[near], ms=2.4, mec=colour, zorder=3, **cells)
    lattice = Line2D([], [], ms=2.6, mec=dark, **cells)
    solid, dashed = Line2D([], [], color=dark, lw=lw), Line2D([], [], color=dark, lw=thin, ls=dashes)
    yticks = [1.3, 1.4, 1.5, 1.6]

    ax1.set_xlim(0, 1); ax1.set_ylim(1.25, 1.65)
    ax1.set_xticks(np.arange(0, 1.01, 0.2)); ax1.set_yticks(yticks, [r"$%.1f$" % v for v in yticks])
    ax1.set_xlabel(r"$x$"); ax1.set_ylabel(r"$a$")
    ax1.set_title(r"\textbf{(a)} Front approaching the outflow")
    ax1.add_patch(Rectangle((zoom_x, ylim_b[0]), 1 - zoom_x, ylim_b[1] - ylim_b[0], fc="0.95", ec="none", zorder=0.3))
    ax1.plot([1, zoom_x, zoom_x, 1], [ylim_b[1], ylim_b[1], ylim_b[0], ylim_b[0]], color="0.3", lw=0.7,
             solid_joinstyle="miter", solid_capstyle="butt", clip_on=False, zorder=1.6)
    arrow(ax1, (0.40, 1.526), (0.912, 1.526), time, 0.9, 7.5, zorder=1)
    ax1.text(0.375, 1.526, r"$\tau$", ha="right", va="center", fontsize=SMALL, color=time)
    ax1.legend([lattice, solid], [r"lattice, $N=%d$" % N, r"two-term composite"], loc="lower left", borderaxespad=0.5, **legend)
    box(ax1)

    ax2.set_xlim(*xlim_b); ax2.set_ylim(*ylim_b)
    ax2.set_yticks(yticks, ["", r"$1.4$", r"$1.5$", ""])
    ax2.set_xlabel(r"$j=N-i$"); ax2.set_ylabel(r"$a$")
    ax2.set_title(r"\textbf{(b)} Outflow cells")
    ax2.legend([lattice, solid, dashed], [r"lattice", r"two-term composite", r"leading-order composite"], loc="lower center",
               borderaxespad=0.35, **legend)
    box(ax2)

    # (c): convergence at tau = 0.5, with guides proportional to 1/N and 1/N^2
    def error_style(composite, everywhere):
        colour, shape = {"leading": ("0.6", "s"), "two_term": ("0.1", "o")}[composite]
        return dict(color=colour, marker=shape, ms=3.3, mew=0.8, mec=colour, mfc=colour if everywhere else "white",
                    lw=lw if everywhere else thin, ls="-" if everywhere else dashes)
    for composite, order in (("leading", 3), ("two_term", 4)):
        ax3.loglog(D["N"], D[composite + "_all"], zorder=order, **error_style(composite, True))
        ax3.loglog(D["N"], D[composite + "_j1"], zorder=order, **error_style(composite, False))
    first = lambda n: 2.2*D["leading_all"][-1]*(n/3200.0)**-1
    second = lambda n: 0.35*D["two_term_j1"][-1]*(n/3200.0)**-2
    for guide in (first, second):
        ax3.loglog([800, 3200], [guide(800), guide(3200)], color=GREY, lw=0.7)
    ax3.annotate(r"$N^{-1}$", xy=(1500, first(1500)), xytext=(1.0, 3.5), textcoords="offset points", ha="left", va="bottom",
                 fontsize=SMALL, color=GREY)
    ax3.annotate(r"$N^{-2}$", xy=(2000, second(2000)), xytext=(-2.0, -3.5), textcoords="offset points", ha="right", va="top",
                 fontsize=SMALL, color=GREY)
    ax3.set_xlim(40, 4500); ax3.set_ylim(1e-6, 0.6)
    ax3.set_xlabel(r"$N$"); ax3.set_ylabel(r"max.\ error at $\tau=0.5$")
    ax3.set_title(r"\textbf{(c)} Convergence")
    # two legends: the colour gives the composite, and the line style gives where the error is measured
    handle = lambda composite, everywhere: Line2D([], [], **error_style(composite, everywhere))
    ax3.add_artist(ax3.legend([handle("leading", True), handle("two_term", True)], [r"leading-order composite", r"two-term composite"],
                              loc="upper center", borderaxespad=0.35, **legend))
    ax3.legend([(handle("leading", True), handle("two_term", True)), (handle("leading", False), handle("two_term", False))],
               [r"all cells", r"$j=1$"], loc="lower left", borderaxespad=0.35,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)}, **dict(legend, handlelength=3.0))
    box(ax3)

    # connectors from the window in (a) to the panel (b), drawn under the axes
    for y, edge in ((ylim_b[1], 1.0), (ylim_b[0], 0.0)):
        fig.add_artist(ConnectionPatch(xyA=(1, y), xyB=(0.0, edge), coordsA="data", coordsB="axes fraction", axesA=ax1, axesB=ax2,
                                       color="0.5", lw=0.6, capstyle="butt", shrinkA=0, shrinkB=0, zorder=-1))
    baseline_xlabels(fig, (ax1, ax2, ax3))
    return fig


# ======================================================================================================================
# Command line
# ======================================================================================================================
def main():
    parser = argparse.ArgumentParser(description="Draw Figure 7.")
    parser.add_argument("--simulate", action="store_true", help="run the simulations again before drawing")
    if parser.parse_args().simulate or not DATA.exists():
        print("running the simulations", flush=True)
        DATA.parent.mkdir(exist_ok=True)
        np.savez_compressed(DATA, **simulate())
    plt.rcParams.update(STYLE)
    OUTPUT.parent.mkdir(exist_ok=True)
    draw(dict(np.load(DATA))).savefig(OUTPUT)
    print("drawn in figures/figure7.pdf")


if __name__ == "__main__":
    main()
