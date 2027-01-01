"""
Figure 11 of the paper

    Multiscale models for polar auxin transport in plants. Part 2. With-the-flux transport
    Alexis Farman, Adriana T. Dawes, and Benjamin J. Walker

Shape and size of the large pulse between no-flux boundaries, for abar = 1.
  (a) a_i during one rightward crossing for N = 400, when the crest is near x = 0.1, 0.3, 0.5, 0.7, and 0.9 (dark to light); dotted,
      the auxin threshold a_c.
  (b) Profiles at the last rightward passage of the crest through x = 1/2, for N = 400 to 6400 (light to dark), scaled as in (7.4):
      eps^{1/2}(a_i - a_floor) against Z = eps^{-1/2}(x - x_crest). The floor is the median of a_i over the cells farther than 0.3
      from the crest.
  (c) Width at half height, in cells, and height above the floor, averaged over the late rightward passages of x = 1/2, against N;
      dashed, N^{1/2} through the last points.

    python figure11.py               draw the figure from the saved results of the simulations
    python figure11.py --simulate    run the simulations again (15 minutes on 12 cores), and then draw the figure

The saved results are in data/figure11.npz, and the figure is written to figures/figure11.pdf.

Notation. Pe, gamma, and delta are the parameters of the paper, and a_c = delta/(gamma Pe) is the auxin threshold. There are N
cells, and eps = 1/N. Time is the PIN time theta = t/eps^2, and the advective time is tau = eps theta. A state is an array Y of
shape (3, N) with rows a, p+, and p-.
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
from matplotlib.font_manager import FontProperties
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
DATA, OUTPUT = HERE/"data"/"figure11.npz", HERE/"figures"/"figure11.pdf"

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

def noflux_rhs(Y, Pe, gamma, delta):
    """No-flux boundaries: J_0 = J_N = 0. Cell i is centred at x_i = eps (i - 1/2)."""
    a, pp, pm = Y[..., 0, :], Y[..., 1, :], Y[..., 2, :]
    J = np.zeros(a.shape[:-1] + (a.shape[-1] + 1,))           # J_0..J_N
    J[..., 1:-1] = a[..., :-1] - a[..., 1:] + Pe*(pp[..., :-1]*a[..., :-1] - pm[..., 1:]*a[..., 1:])
    free = 1.0 - (pp + pm)
    return np.stack([J[..., :-1] - J[..., 1:], gamma*np.maximum(J[..., 1:], 0.0)*free - delta*pp,
                     gamma*np.maximum(-J[..., :-1], 0.0)*free - delta*pm], axis=-2)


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


def add_noise(Y, size, seed):
    """Add random auxin noise with zero mean and the given largest value."""
    noise = np.random.default_rng(seed).standard_normal(Y.shape[-1])
    noise -= noise.mean()
    noise *= size/np.max(np.abs(noise))
    Z = Y.copy()
    Z[0] += noise
    return Z


# ======================================================================================================================
# Simulations
# ======================================================================================================================
#             N: final theta, theta between snapshots, relative and absolute tolerances
FROM_NOISE = {1600: (1e5, 40, 1e-8, 1e-11), 800: (8e4, 20, 1e-8, 1e-11), 400: (6e4, 10, 1e-9, 1e-12),
              200: (4e4, 10, 1e-9, 1e-12), 100: (3e4, 5, 1e-9, 1e-12)}


def large_pulse(N):
    """
    The large pulse for abar = 1 on N <= 1600 cells, from the uniform state without membrane PIN and auxin noise of size 1e-3. Returns
    snapshots of the auxin in single precision, their times theta, and the final state.
    """
    theta_end, every, rtol, atol = FROM_NOISE[N]
    Y = add_noise(unpolarised(N, 1.0), 1e-3, seed=1)
    theta = np.arange(0, theta_end + 1, every)
    auxin = [Y[:1].astype(np.float32)]
    for start in np.arange(0, theta_end, 500.0):              # the integrator restarts every 500 units of theta
        inside = theta[(theta > start) & (theta <= start + 500)]
        states = adaptive_run(noflux_rhs, Y, np.union1d(inside, [start, start + 500]), *REFERENCE, rtol, atol)
        auxin.append(states[1:1 + len(inside), 0].astype(np.float32))
        Y = states[-1]
    return np.concatenate(auxin), theta, Y


def large_pulse_from(Y, N):
    """
    As large_pulse, on N = 3200 or 6400 cells, from the final state Y for N = 1600, interpolated onto the larger domain: it settles over
    16 units of the advective time tau (about ten round trips), and is then recorded over 7 units. RK4 with the step 0.1.
    """
    n, dt = Y.shape[-1], 0.1
    Y = np.array([np.interp((np.arange(N) + 0.5)/N, (np.arange(n) + 0.5)/n, row) for row in Y])
    Y[0] *= 1/Y[0].mean()
    theta = N*(16 + 0.025*np.arange(1, 281))
    states = rk4_run(noflux_rhs, Y, dt, theta, *REFERENCE)
    assert np.isfinite(states).all() and abs(states[-1, 0].mean() - 1) < 1e-9        # the mean auxin concentration is conserved
    return states[:, 0].astype(np.float32), theta, states[-1]


def pulse_shape(a):
    """
    Crest cell, floor, height, and width of the pulse in a: the floor is the median of a_i over the cells farther than 0.3 from the
    crest (in x), the height is that of the crest above the floor, and the width (in cells) is measured at half this height.
    """
    x = (np.arange(len(a)) + 0.5)/len(a)
    crest = int(np.argmax(a))
    floor = np.median(a[np.abs(x - x[crest]) > 0.3])
    height = a[crest] - floor
    half = floor + 0.5*height
    left = right = crest
    while left > 0 and a[left - 1] > half:
        left -= 1
    while right < len(a) - 1 and a[right + 1] > half:
        right += 1
    width = right + (a[right] - half)/(a[right] - a[right + 1]) - (left - (a[left] - half)/(a[left] - a[left - 1]))
    return crest, floor, height, width


def simulate():
    """
    The large pulse on N = 100 to 6400 cells, for abar = 1. It is measured each time its crest passes x = 1/2 moving right, over the last
    7 units of tau of each run.
      (a) crossing: a_i at five times of one rightward crossing for N = 400
      (b) Z and scaled: scaled profiles at the last passage of x = 1/2, for N = 400 to 6400
      (c) width and height for every N, averaged over the passages
    """
    with ProcessPoolExecutor(max_workers=5) as pool:
        runs = dict(zip(FROM_NOISE, pool.map(large_pulse, FROM_NOISE)))
        larger = {N: pool.submit(large_pulse_from, runs[1600][2], N) for N in (3200, 6400)}
        runs.update({N: run.result() for N, run in larger.items()})
    results = dict(N=np.array(sorted(runs)), width=[], height=[])

    # (a): the last full rightward crossing, with the crest nearest to x = 0.1, 0.3, 0.5, 0.7, and 0.9
    auxin = runs[400][0]
    crest = np.argmax(auxin, axis=1)/400
    end = len(crest) - 1
    while not (crest[end] > 0.9 and crest[end - 1] < crest[end]):
        end -= 1
    start = end
    while start > 0 and crest[start - 1] <= crest[start] + 0.01:
        start -= 1
    results["crossing"] = auxin[[start + int(np.argmin(np.abs(crest[start:end + 1] - x))) for x in (0.1, 0.3, 0.5, 0.7, 0.9)]]

    # (b), (c): snapshots just before the crest passes x = 1/2
    for N in results["N"]:
        auxin, tau = runs[N][0].astype(float), runs[N][1]/N
        crest = (np.argmax(auxin, axis=1) + 0.5)/N
        passages = [k for k in range(len(tau) - 1) if tau[k] > tau[-1] - 7 and crest[k] <= 0.5 < crest[k + 1]]
        height, width = np.mean([pulse_shape(auxin[k])[2:] for k in passages], axis=0)
        results["width"].append(width); results["height"].append(height)
        if N >= 400:
            a = auxin[passages[-1]]
            cell, floor, _, _ = pulse_shape(a)
            Z = (np.arange(N) - cell)/N**0.5
            near = (Z > -8) & (Z < 3)
            results[f"Z_{N}"], results[f"scaled_{N}"] = Z[near], (a[near] - floor)/N**0.5
    return results


# ======================================================================================================================
# Drawing
# ======================================================================================================================
# The figure has the text width of the paper, so that it prints at scale 1: titles and axis labels 9 pt; ticks, legends, and
# annotations 8 pt. The text is set with LaTeX.

WIDTH = 444.53284/72.27                                       # inches
SMALL = 8                                                     # font size of the annotations
BLUE, GREY = "#1f4e8a", "0.45"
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


def text_size(fig, text, size=SMALL):
    """Width, height above the baseline, and depth below it (pt) of a text set with LaTeX."""
    w, h, d = fig.canvas.get_renderer().get_text_width_height_descent(text, FontProperties(size=size), "TeX")
    return 72/fig.dpi*w, 72/fig.dpi*(h - d), 72/fig.dpi*d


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
    rc = plt.rcParams
    pt = lambda v: v*1.0714                                   # line widths, marker sizes, and arrow sizes
    spacing = lambda v: v*5.6*1.0714/8                        # legend spacings, in units of the legend text
    label_a, label_b = "$a_i$", r"$\epsilon^{1/2}(a_i-a_{\mathrm{floor}})$"
    gap, frame, legend_frame = 2.6, 0.5*rc["axes.linewidth"], 0.5*rc["patch.linewidth"]    # from a label to the nearest line; half widths

    # layout in inches: margins and width of the panels; their left edges follow from the widths (pt) of the tick labels and y labels,
    # with the same white space on both sides of (b)
    H, left, right, top, bottom, w = 2.11, 0.015, 0.02, 0.16, 0.372, 1.5205
    h = H - top - bottom
    fig, add = page(H)
    ticks = lambda labels: max(text_size(fig, s)[0] for s in labels) + rc["ytick.major.size"] + rc["ytick.major.pad"]

    def turned(label):                                        # width of a y label, with its gap: at least the height and depth of "lp"
        _, above, below = text_size(fig, label, 9)
        _, above_lp, below_lp = text_size(fig, "lp", 9)
        return max(above + below, above_lp + below_lp) + rc["axes.labelpad"]

    a = (turned(label_a) + ticks([f"${v}$" for v in (1, 2, 3, 4, 5)]))/72
    b = (turned(label_b) + ticks([f"${v:.2f}$" for v in (0, 0.02, 0.04, 0.06, 0.08, 0.10)]))/72
    c = ticks(["$1$", "$10$", "$100$"])/72
    space = (WIDTH - left - right - 3*w - a - b - c)/2
    x_a = left + a
    x_b = x_a + w + space + b
    axes = [add(x, bottom, w, h) for x in (x_a, x_b, x_b + w + space + c)]

    # (a): one crossing
    ax = axes[0]
    for a, colour in zip(D["crossing"].astype(float), plt.cm.viridis(np.linspace(0.1, 0.85, 5))):
        ax.plot((np.arange(400) + 0.5)/400, a, color=colour, lw=pt(0.9))
    ax.axhline(A_C, color=GREY, lw=pt(0.6), ls=":")
    ax.annotate("", xy=(0.95, 4.6), xytext=(0.55, 4.6), arrowprops=dict(arrowstyle="->", lw=pt(0.7), color="0.3",
                mutation_scale=pt(8), shrinkA=pt(2), shrinkB=pt(2)))
    ax.text(0.55, 4.75, "direction", fontsize=SMALL, color="0.3", va="bottom")
    ax.set_xlim(0, 1); ax.set_ylim(0.6, 5.6)
    ax.set_xticks([0, 0.5, 1], ["$0$", "$0.5$", "$1$"]); ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_xlabel("$x$"); ax.set_ylabel(label_a)
    ax.set_title(r"\textbf{(a)} One crossing, $N=400$")
    box(ax)

    # (b): scaled profiles
    ax, rings = axes[1], [N for N in D["N"] if N >= 400]
    for N, colour in zip(rings, plt.cm.Greys(np.linspace(0.35, 0.95, len(rings)))):
        ax.plot(D[f"Z_{N}"], D[f"scaled_{N}"], color=colour, lw=pt(1.0), label=f"$N={N}$")
    ax.set_xlim(-7, 2.5); ax.set_ylim(-0.004, 0.105)
    ax.set_xticks([-6, -4, -2, 0, 2]); ax.set_yticks([0, 0.02, 0.04, 0.06, 0.08, 0.10])
    ax.set_xlabel(r"$Z=\epsilon^{-1/2}(x-x_{\mathrm{crest}})$"); ax.set_ylabel(label_b)
    ax.set_title(r"\textbf{(b)} Mid-domain pulse, scaled")
    inside = frame + gap + legend_frame
    ax.legend(loc="upper left", bbox_to_anchor=(inside/(72*w), 1 - inside/(72*h)), borderaxespad=0, handlelength=spacing(1.3),
              labelspacing=spacing(0.1), borderpad=spacing(0.3), handletextpad=spacing(0.3), **LEGEND)
    box(ax)

    # (c): width and height, with guides proportional to N^{1/2}
    ax, N, width, height = axes[2], D["N"], D["width"], D["height"]
    marks = dict(color=BLUE, ms=pt(3.0), lw=pt(0.8), mew=pt(1.0))
    ax.loglog(N, width, "o-", **marks)
    ax.loglog(N, height, "s-", mfc="white", **marks)
    (x0, x1), (y0, y1) = (70, 9500), (0.6, 600)
    guide = dict(color=GREY, lw=pt(0.6), ls="--")
    for values in (width, height):
        ax.loglog([x0, x1], [values[-1]*(x0/N[-1])**0.5, values[-1]*(x1/N[-1])**0.5], **guide)
    ax.text(5200, width[-1]*1.25, "width (cells)", fontsize=SMALL, ha="right", va="bottom")
    ax.text(5200, height[-1]*1.3, "height", fontsize=SMALL, ha="right", va="bottom")
    # the label N^{1/2} starts at N = 400, midway between the lower guide and the frame
    decade_x, decade_y = 72*w/np.log10(x1/x0), 72*h/np.log10(y1/y0)          # length of one decade (pt)
    cos = 1/np.hypot(1, 0.5*decade_y/decade_x)                # of the angle of the guide on the page
    _, above, below = text_size(fig, "$N^{1/2}$")
    guide_400 = decade_y*np.log10(height[-1]*(400/N[-1])**0.5/y0)            # height of the guide there (pt)
    y = (cos*(guide_400 - above) - 0.5*guide["lw"] + below + frame)/(1 + cos)
    ax.text(400, y0*10**(y/decade_y), "$N^{1/2}$", fontsize=SMALL, color=GREY, ha="left", va="baseline")
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_xticks([100, 400, 1600, 6400], ["$100$", "$400$", "$1600$", "$6400$"])
    ax.set_yticks([1, 10, 100], ["$1$", "$10$", "$100$"]); ax.minorticks_off()
    ax.set_xlabel("$N$")
    ax.set_title(r"\textbf{(c)} Size against $N$")
    box(ax)
    baseline_xlabels(fig, axes)
    return fig


# ======================================================================================================================
# Command line
# ======================================================================================================================
def main():
    parser = argparse.ArgumentParser(description="Draw Figure 11.")
    parser.add_argument("--simulate", action="store_true", help="run the simulations again before drawing")
    if parser.parse_args().simulate or not DATA.exists():
        print("running the simulations", flush=True)
        DATA.parent.mkdir(exist_ok=True)
        np.savez_compressed(DATA, **simulate())
    plt.rcParams.update(STYLE)
    OUTPUT.parent.mkdir(exist_ok=True)
    draw(dict(np.load(DATA))).savefig(OUTPUT)
    print("drawn in figures/figure11.pdf")


if __name__ == "__main__":
    main()
