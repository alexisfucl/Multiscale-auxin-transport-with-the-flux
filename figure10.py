"""
Figure 10 of the paper

    Multiscale models for polar auxin transport in plants. Part 2. With-the-flux transport
    Alexis Farman, Adriana T. Dawes, and Benjamin J. Walker

Onset of oscillations between no-flux boundaries.
  (a)-(c) a_i - abar in space and on the advective time tau, for N = 100 and abar - a_c = 0.0019 (a: standing wave just above the
      onset), 0.0047 (b: small wave, below the jump), and 0.0057 (c: large pulse, above the jump; saturated colour scale).
  (d) Late amplitude, max_i a_i - abar, against abar for N = 100, from nearly uniform states (blue, "flat start") and from large
      pulses (red, "large start"). Both outcomes exist in the grey band, from the smallest abar at which a large pulse persists
      (dashed line) to the abar at which the nearly uniform states jump to a large pulse (dash-dotted line). Grey lines: the auxin
      threshold a_c (dotted) and the onset abar^NF_crit of (7.2) (dashed). The inset shows the small wave.
  (e) Speeds against abar - a_c for N = 400: the round-trip speed 2/T (diamonds, T: period in tau) of the standing waves, and the
      crest speed (circles) once a travelling crest exists, that is, once the two speeds agree to within 1%.
Parameters: delta = 0.5 and gamma Pe = 0.6 throughout, so a_c = 5/6; Pe = 1.2 in (a)-(c), sqrt(delta)/0.59 = 1.1985 in (d), and 1.2
(blue) and 0.6 (red) in (e).

    python figure10.py               draw the figure from the saved results of the simulations
    python figure10.py --simulate    run the simulations again (15 minutes on 12 cores), and then draw the figure

The saved results are in data/figure10.npz, and the figure is written to figures/figure10.pdf.

Notation. Pe, gamma, and delta are the parameters of the paper, and a_c = delta/(gamma Pe) is the auxin threshold. There are N
cells, and eps = 1/N. Time is the PIN time theta = t/eps^2. The advective time is tau = eps theta, so a speed in cells per unit
theta equals a speed in x per unit tau. A state is an array Y of shape (3, N) with rows a, p+, and p-.
"""
import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["PATH"] = "/Library/TeX/texbin" + os.pathsep + os.environ.get("PATH", "")          # default location of LaTeX on macOS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
DATA, OUTPUT = HERE/"data"/"figure10.npz", HERE/"figures"/"figure10.pdf"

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
WAVES = {"a": (0.0019, 2.4e5), "b": (0.0047, 2.4e5), "c": (0.0057, 8e4)}          # abar - a_c, and time theta in which the wave settles
# close to onset: values of abar - a_c for each (Pe, gamma)
NEAR_ONSET = {(1.2, 0.5): [1.5e-4, 2.0e-4, 2.5e-4, 2.9e-4, 4.0e-4, 6.0e-4, 1.0e-3, 2.0e-3, 5.0e-3],
              (0.6, 1.0): [1.5e-4, 2.5e-4, 5.0e-4, 1.0e-3, 2.0e-3, 5.0e-3]}
# farther from onset, for both parameter sets: values of abar - a_c, time step, final theta
FARTHER = [([0.01, 0.02, 0.05, 0.1, 0.2], 0.1, 6e4), ([0.5, 1.0], 0.02, 4e4), ([2.0], 0.005, 4e4)]


def noflux_wave(distance, settling):
    """
    (a)-(c): a wave on 100 cells with abar = a_c + distance, from the uniform state without membrane PIN and auxin noise of size 1e-6.
    Returns 240 frames of a_i - abar over two periods, and their times tau. RK4 with the step 0.1.
    """
    N, dt, frames, abar = 100, 0.1, 240, A_C + distance
    Y = rk4_run(noflux_rhs, add_noise(unpolarised(N, abar), 1e-6, seed=2), dt, [settling], *REFERENCE)[-1]
    # period: time between upward crossings of the mean position by the centre of mass, over about seven round trips
    theta = dt*np.arange(5, 20001, 5)
    states = rk4_run(noflux_rhs, Y, dt, theta, *REFERENCE)
    centre = (states[:, 0]*(np.arange(N) + 0.5)/N).sum(-1)/states[:, 0].sum(-1)
    centre -= centre.mean()
    period = np.mean(np.diff(theta[:-1][(centre[:-1] < 0) & (centre[1:] >= 0)]))
    theta = round(2*period/frames/dt)*dt*np.arange(frames)
    return rk4_run(noflux_rhs, states[-1], dt, theta, *REFERENCE)[:, 0] - abar, theta/N


def hysteresis_noflux():
    """
    (d): late amplitude on 100 cells for 167 mean concentrations, abar = a_c + (pi^2 + d)/(gamma Pe N^2) with d from -40 to 160, from
    three initial states:
      flat       the uniform state without membrane PIN, plus auxin noise of size 0.01 eps^2 = 1e-6;
      large_1    the large pulse that forms at abar = 1, with its auxin shifted uniformly to the new mean;
      large_2    the same, from the large pulse at abar = 1.2.
    The amplitude is the largest value of a_i - abar over the last 1000 units of theta. A run has converged once its amplitude has
    changed by less than 2% over the last 1e4 units, or once it has decayed to the uniform state (accepted only where that state is
    stable). The amplitude of the runs that are still changing at theta = 1.2e5 is set to nan, and is not drawn. RK4 with the step 0.1.

    Here gamma Pe = 0.6 and sqrt(delta)/Pe = 0.59, so Pe = 1.1985, gamma = 0.5006, and a_c = 5/6.
    """
    N, dt = 100, 0.1
    Pe = math.sqrt(DELTA)/0.59
    gamma = 0.6/Pe
    a_c, noise, x = DELTA/(gamma*Pe), 0.01*(1/N)**2, (np.arange(N) + 0.5)/N
    onset = a_c + 4*math.sin(math.pi/(2*N))**2/(gamma*Pe)     # onset with no-flux boundaries, (7.2)
    abars = np.array([a_c + (math.pi**2 + d)/(0.6*N**2) for d in [*np.arange(-40, 30.01, 0.5), *np.arange(35, 161, 5)]])
    rng = np.random.default_rng(12345 + N)

    def nearly_uniform(abar, size):
        """Uniform state plus auxin noise with zero mean: half random, half the first cosine mode, which is the first to grow."""
        r = rng.uniform(-1, 1, N)
        r -= r.mean()
        return unpolarised(N, abar + size*(0.5*r/np.abs(r).max() + 0.5*np.cos(np.pi*x)))

    def shifted(Y, abar):
        Y = Y.copy()
        Y[0] += abar - Y[0].mean()
        return Y

    large = rk4_run(noflux_rhs, np.array([nearly_uniform(abar, 1e-3) for abar in (1.0, 1.2)]), dt, [3e4], Pe, gamma, DELTA)[-1]
    Y = np.array([shifted(pulse, abar) for pulse in large for abar in abars] + [nearly_uniform(abar, noise) for abar in abars])
    abar = np.tile(abars, 3)

    # all runs are advanced together, in blocks of 1000 units of theta, until each has converged
    active, amplitude, history = np.ones(len(Y), bool), np.zeros(len(Y)), []
    while active.any() and len(history) < 120:
        k = np.flatnonzero(active)
        Z, largest = Y[k], np.full(len(k), -np.inf)
        for s in range(10000):
            Z = rk4_step(noflux_rhs, Z, dt, Pe, gamma, DELTA)
            if s % 10 == 0:
                largest = np.maximum(largest, Z[:, 0].max(-1))
        Y[k], amplitude[k] = Z, largest - abar[k]
        history.append(amplitude.copy())
        if len(history) > 10:
            now, last, earlier = history[-1], history[-2], history[-11]
            steady = (abs(now - earlier) <= 0.02*abs(now)) & (abs(now - last) <= 0.02*abs(now))
            decayed = (abar < onset) & (now < 0.01*noise) & (now < earlier)
            active &= ~(steady | decayed)
    amplitude[active] = np.nan
    large_1, large_2, flat = amplitude.reshape(3, -1)
    return dict(abar=abars, flat=flat, large_1=large_1, large_2=large_2)


def record_waves(Y, abar, Pe, gamma, dt, theta_end, window):
    """
    Advance the states Y on N cells, one for each value of abar, with RK4, and record every 0.5 units of theta over the last window: the
    times, the centre of mass of the auxin (in x), and the centre of the upper half of the auxin bump (in cells).
    """
    N = Y.shape[-1]
    cells = np.arange(N) + 0.5
    abar = np.array(abar)[:, None]
    theta, mass, crest = [], [], []
    for s in range(1, round(theta_end/dt) + 1):
        Y = rk4_step(noflux_rhs, Y, dt, Pe, gamma, DELTA)
        if s*dt > theta_end - window and s % round(0.5/dt) == 0:
            a = Y[:, 0]
            w = np.maximum(a - (abar + 0.5*(a.max(-1, keepdims=True) - abar)), 0.0)
            theta.append(s*dt); mass.append((a*(cells/N)).sum(-1)/a.sum(-1)); crest.append((w*cells).sum(-1)/w.sum(-1))
    assert np.isfinite(Y).all(), "time step too large"
    return np.array(theta), np.array(mass).T, np.array(crest).T


def round_trip_speed(theta, mass, N):
    """2/T, where T is the mean time (in tau) between upward crossings of the mean position by the centre of mass."""
    m = mass - mass.mean()
    k = np.flatnonzero((m[:-1] < 0) & (m[1:] >= 0))
    crossings = theta[k] + (theta[1] - theta[0])*(-m[k]/(m[k + 1] - m[k]))
    return 2/(float(np.mean(np.diff(crossings)))/N)


def crest_speed(theta, crest, N):
    """Speed of the crest while it crosses the middle 30% of the domain: median over the crossings of the slope of a linear fit."""
    middle = np.flatnonzero((crest > 0.35*N) & (crest < 0.65*N))
    slopes = []
    for k in np.split(middle, np.flatnonzero(np.diff(middle) > 1) + 1):
        if len(k) < 5:
            continue
        fit = np.polyfit(theta[k], crest[k], 1)
        residual = crest[k] - np.polyval(fit, theta[k])
        if 1 - (residual**2).sum()/((crest[k] - crest[k].mean())**2).sum() > 0.98:              # only crossings at steady speed
            slopes.append(abs(fit[0]))
    return float(np.median(slopes))


def speeds_near_onset(Pe, gamma):
    """
    (e), on 400 cells close to onset, where the waves settle slowly: rows abar - a_c, round-trip speed, and crest speed, after a time
    theta = 4.8e5. To settle sooner, each run starts from an auxin cosine of about the size of the saturated small wave.
    """
    N, abar = 400, [A_C + distance for distance in NEAR_ONSET[Pe, gamma]]

    def cosine_state(abar):
        d = gamma*Pe*N**2*(abar - A_C) - math.pi**2           # scaled distance from onset
        beta = 32*gamma*math.sqrt(DELTA/gamma)/(9*math.pi**2)
        size = (1/N)**2*(max(min(d, 18.0), 1.0)/(2*beta)/math.sqrt(gamma))
        return unpolarised(N, abar + size*np.cos(math.pi*(np.arange(N) + 0.5)/N))

    theta, mass, crest = record_waves(np.array([cosine_state(a) for a in abar]), abar, Pe, gamma, 0.1, 4.8e5, 12000.0)
    return np.array([[a - A_C, round_trip_speed(theta, m, N), crest_speed(theta, c, N)] for a, m, c in zip(abar, mass, crest)]).T


def speeds_farther(Pe, gamma, distances, dt, theta_end):
    """(e), on 400 cells farther from onset: rows abar - a_c and crest speed, from random auxin noise, over about six round trips."""
    N, abar = 400, [A_C + distance for distance in distances]
    Y = np.array([add_noise(unpolarised(N, a), 1e-6 if a < 0.9 else 1e-3, seed=k) for k, a in enumerate(abar)])
    theta, _, crest = record_waves(Y, abar, Pe, gamma, dt, theta_end, 12*N/min(Pe, math.sqrt(DELTA)))
    return np.array([[a - A_C, crest_speed(theta, c, N)] for a, c in zip(abar, crest)]).T


def simulate():
    """All the simulations of the figure, in parallel processes."""
    with ProcessPoolExecutor() as pool:
        near = {p: pool.submit(speeds_near_onset, *p) for p in NEAR_ONSET}
        amplitudes = pool.submit(hysteresis_noflux)
        far = {p: [pool.submit(speeds_farther, *p, *case) for case in FARTHER] for p in NEAR_ONSET}
        waves = {panel: pool.submit(noflux_wave, *case) for panel, case in WAVES.items()}
        results = amplitudes.result()
        for panel in WAVES:
            results[f"excess_{panel}"], results[f"tau_{panel}"] = waves[panel].result()
        for Pe, gamma in NEAR_ONSET:
            results[f"near_{Pe}"] = near[Pe, gamma].result()
            results[f"far_{Pe}"] = np.hstack([run.result() for run in far[Pe, gamma]])
    return results


# ======================================================================================================================
# Drawing
# ======================================================================================================================
# The figure has the text width of the paper, so that it prints at scale 1: titles and axis labels 9 pt; ticks, legends, and
# annotations 8 pt. The text is set with LaTeX.

WIDTH = 444.53284/72.27                                       # inches
SMALL = 8                                                     # font size of the annotations
BLUE, RED = "#1f4e8a", "#c0392b"
LEGEND = dict(frameon=True, facecolor="white", edgecolor="#bbbbbb", framealpha=1.0, fancybox=False)

STYLE = {
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "Computer Modern Roman"],
    "text.latex.preamble": r"\usepackage{amsmath,amssymb}\DeclareMathSizes{9}{9}{6.75}{5.6}",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 600, "savefig.bbox": None, "figure.dpi": 100,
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


def break_at_jumps(x, y, jump):
    """Drop the missing values, and insert a gap wherever y changes by more than `jump`, so that no line is drawn across it."""
    x, y = x[np.isfinite(y)], y[np.isfinite(y)]
    k = np.flatnonzero(np.abs(np.diff(y)) > jump) + 1
    return np.insert(x, k, np.nan), np.insert(y, k, np.nan)


def draw(D):
    """The figure, from the arrays D that simulate() returns."""
    N, sqrt_delta, rc = 100, math.sqrt(DELTA), plt.rcParams
    onset = A_C + 4*math.sin(math.pi/(2*N))**2/0.6            # onset with no-flux boundaries, (7.2), with gamma Pe = 0.6
    #               title, colour range, ticks of the colour bar, end of the colour bar with an arrow
    space_time = {"a": ("Near onset", 6.5e-4, [-6e-4, 0, 6e-4], "neither"),
                  "b": ("Below the jump", 0.022, [-0.02, 0, 0.02], "neither"),
                  "c": ("Above the jump", 0.4, [-0.4, 0, 0.4], "max")}
    xlim_d, top_d = (0.8268, 0.8620), 1.62                    # axes of (d)
    xlim_inset, top_inset = (0.8346, 0.8390), 0.052           # axes of the inset of (d)
    yticks_d, yticks_e = np.arange(0, 1.51, 0.25), np.arange(0.6, 1.21, 0.1)
    label_d, label_e, label_onset = r"late $\max_i a_i-\bar a$", "speed", r"$\bar a^{\mathrm{NF}}_{\mathrm{crit}}$"

    pt = lambda v: v*1.0482                                   # line widths and marker sizes
    spacing = lambda v: v*5.7*1.0482/8                        # legend spacings, in units of the legend text
    circles = dict(marker="o", mfc="white", mew=pt(0.8), lw=pt(0.9))
    flat_style, large_style = dict(circles, mec=BLUE, ms=pt(2.1), color=BLUE), dict(circles, mec=RED, ms=pt(3.6), color=RED)
    fold_line, jump_line = dict(color="k", lw=pt(0.8), ls=(0, (4, 2))), dict(color="k", lw=pt(0.8), ls=(0, (5, 1.6, 1, 1.6)))
    onset_line, a_c_line = dict(color="0.55", lw=pt(0.6), ls=(0, (2.5, 1.5))), dict(color="0.45", lw=pt(0.6), ls=(0, (1, 1.4)))
    minor = dict(which="minor", length=pt(1.4), width=pt(0.6))
    gap, frame, legend_frame = 2.6, 0.5*rc["axes.linewidth"], 0.5*rc["patch.linewidth"]    # from a label to the nearest line; half widths

    # layout in inches: margins, height of (a)-(c), gap between the rows, width of (e), and colour bars (gap and width)
    H, left, right, top, bottom, h_top, row_gap, w_e, gap_bar, w_bar = 3.90, 0.015, 0.02, 0.16, 0.345, 1.20, 0.576, 2.420, 0.029, 0.081
    fig, add = page(H)
    # the left edges and widths of the panels follow from the widths (pt) of the tick labels and y labels
    size, pad = rc["ytick.major.size"], rc["ytick.major.pad"]
    widest = lambda labels: max(text_size(fig, label)[0] for label in labels)
    turned = lambda label: sum(text_size(fig, label, 9)[1:]) + rc["axes.labelpad"]         # width of a y label, with its gap
    bars = [widest([f"${v:g}$" for v in ticks]) for _, _, ticks, _ in space_time.values()]
    x_a = left + (turned(label_d) + widest([f"${v:.2f}$" for v in yticks_d]) + size + pad)/72
    w_a = (WIDTH - right - x_a - 3*(gap_bar + w_bar) - (3*(size + pad) + sum(bars) + 2*(12.0 + size))/72)/3
    x_top = [x_a]
    for w in bars[:2]:
        x_top.append(x_top[-1] + w_a + gap_bar + w_bar + (size + pad + w + 12.0 + size)/72)
    x_e, h_d = WIDTH - right - w_e, H - top - h_top - row_gap - bottom
    w_d = x_e - (widest([f"${v:.1f}$" for v in yticks_e]) + size + pad + turned(label_e) + 9.0)/72 - x_a

    # (a)-(c): space-time plots
    top_row = []
    for panel, x in zip("abc", x_top):
        title, vmax, ticks, extend = space_time[panel]
        y = bottom + h_d + row_gap
        ax, bar = add(x, y, w_a, h_top), add(x + w_a + gap_bar, y, w_bar, h_top)
        image = ax.pcolormesh((np.arange(N) + 0.5)/N, D[f"tau_{panel}"], D[f"excess_{panel}"], cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                              shading="auto", rasterized=True)
        fig.colorbar(image, cax=bar, extend=extend).set_ticks(ticks, labels=[f"${v:g}$" for v in ticks])
        ax.set_xlim(0, 1); ax.set_ylim(0, 4.5)
        ax.set_xticks([0, 0.5, 1], ["$0$", "$0.5$", "$1$"]); ax.set_yticks([0, 1, 2, 3, 4])
        if panel == "a":
            ax.set_ylabel(r"$\tau$")
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("$x$")
        ax.set_title(rf"\textbf{{({panel})}} {title}")
        bar.set_title(r"$a_i-\bar a$", fontsize=SMALL, loc="left")
        top_row.append(ax)
    ax_d, ax_e = add(x_a, bottom, w_d, h_d), add(x_e, bottom, w_e, h_d)

    # (d): late amplitude
    ax, w, h = ax_d, 72*w_d, 72*h_d                           # size of the panel (pt)
    dx, dy = (xlim_d[1] - xlim_d[0])/w, 1.04*top_d/h          # data units per pt
    abar, flat, large = D["abar"].round(7), D["flat"], np.fmax(D["large_1"], D["large_2"])
    is_large = large > 0.3
    fold, jump = abar[is_large].min(), abar[flat > 0.3].min()
    ax.set_xlim(*xlim_d); ax.set_ylim(-0.04*top_d, top_d)
    ax.axvspan(fold, jump, color="#aaaaaa", alpha=0.22, lw=0, zorder=0)
    ax.axvline(fold, zorder=1, **fold_line)
    ax.axvline(jump, zorder=1, **jump_line)
    ax.plot(*break_at_jumps(abar[is_large], large[is_large], 0.2), zorder=3, **large_style)
    # uniform state: stable up to the onset (solid), unstable beyond it (dotted)
    ax.plot([xlim_d[0], onset], [0, 0], color="0.2", lw=pt(0.9), zorder=1.5)
    ax.plot([onset, xlim_d[1]], [0, 0], color="0.2", lw=pt(0.9), ls=(0, (1, 1.4)), zorder=1.5)
    ax.plot(*break_at_jumps(abar, flat, 0.2), zorder=4, **flat_style)
    _, above, below = text_size(fig, "bistable")
    ax.text(0.5*(fold + jump), top_d - (frame + gap + above)*dy, "bistable", fontsize=SMALL, ha="center", va="baseline", zorder=6)
    end = 1 - (frame + 2*gap + above + below)/h               # the next two lines end below "bistable"
    ax.axvline(A_C, ymax=end, zorder=1, **a_c_line)
    ax.axvline(onset, ymax=end, zorder=1, **onset_line)
    # the label of the onset is centred between its line and the line of the jump; a_c is as far from its own line
    space = 0.5*((jump - onset)/dx - 0.5*onset_line["lw"] - 0.5*jump_line["lw"] - text_size(fig, label_onset)[0])
    ax.text(A_C - (0.5*a_c_line["lw"] + space)*dx, 0.80*top_d, "$a_c$", fontsize=SMALL, ha="right", va="center", zorder=6)
    ax.text(onset + (0.5*onset_line["lw"] + space)*dx, 0.80*top_d, label_onset, fontsize=SMALL, ha="left", va="center", zorder=6)
    corner = ((jump - xlim_d[0])/dx + 0.5*jump_line["lw"] + gap + legend_frame)/w, 1 - (gap + frame + legend_frame)/h
    ax.legend([Line2D([], [], **flat_style), Line2D([], [], **large_style)], ["flat start", "large start"], loc="upper left",
              bbox_to_anchor=corner, borderaxespad=0, handlelength=spacing(1.8), labelspacing=spacing(0.05),
              borderpad=spacing(0.25), handletextpad=spacing(0.35), **LEGEND)
    ax.set_xticks([0.83, 0.84, 0.85, 0.86], ["$0.83$", "$0.84$", "$0.85$", "$0.86$"])
    ax.set_xticks(np.arange(0.828, 0.8621, 0.002), minor=True); ax.set_yticks(yticks_d)
    ax.set_xlabel(r"$\bar a$"); ax.set_ylabel(label_d)
    ax.set_title(r"\textbf{(d)} $\mathrm{Pe}^2>\delta$: jump and hysteresis")
    box(ax); ax.tick_params(**minor)

    # inset of (d): the small wave, from the nearly uniform states. Its tick labels end just inside the right frame, and its top lies
    # just below the red circles
    edge = w - frame - gap - size - pad - widest(("$0$", "$0.04$"))
    radius = 0.5*(large_style["ms"] + large_style["mew"])
    x, y = (abar[is_large] - xlim_d[0])/dx, (large[is_large] + 0.04*top_d)/dy
    roof = (y[(x >= edge - 96.0 - radius) & (x <= edge + radius)] - radius).min() - gap - frame
    inset = ax.inset_axes([(edge - 96.0)/w, 24.0/h, 96.0/w, (roof - 24.0)/h])
    dx, dy = (xlim_inset[1] - xlim_inset[0])/96.0, top_inset/(roof - 24.0)
    small = (flat < 0.3) & (abar > onset - 2e-4)
    inset.plot(abar[small], flat[small], **dict(flat_style, ls="none", ms=pt(2.0)))
    inset.axvspan(onset - 1e-3, jump, color="#aaaaaa", alpha=0.22, lw=0, zorder=0)
    inset.axvline(jump, zorder=1, **jump_line)
    inset.axvline(onset, zorder=1, **onset_line)
    inset.set_xlim(*xlim_inset); inset.set_ylim(0, top_inset)
    inset.set_xticks([0.835, 0.839], ["$0.835$", "$0.839$"]); inset.set_yticks([0, 0.04], ["$0$", "$0.04$"])
    inset.yaxis.tick_right()
    _, above, below = text_size(fig, label_onset)
    inset.text(onset + (0.5*onset_line["lw"] + gap)*dx, top_inset - (gap + frame + above)*dy, label_onset, fontsize=SMALL,
               ha="left", va="baseline")
    inset.text(0.5, 1 - (3*gap + frame + above + below + text_size(fig, "small wave")[1])/(roof - 24.0), "small wave",
               transform=inset.transAxes, fontsize=SMALL, ha="center", va="baseline")
    box(inset)
    ax.indicate_inset_zoom(inset, edgecolor="0.25", alpha=0.9, lw=pt(0.6))

    # (e): speeds
    ax, w, h = ax_e, 72*w_e, 72*h_d
    ax.set_xscale("log"); ax.set_xlim(1e-4, 3); ax.set_ylim(0.55, 1.27)
    dy, end = (1.27 - 0.55)/h, 1 - (frame + gap)/w            # data units per pt; right end of the labels
    circle = dict(ls="none", marker="o", ms=pt(3.0), mfc="white", mew=pt(0.8))
    diamond = dict(ls="none", marker="D", mfc="white", mew=pt(0.8))
    for Pe, colour, ms, order in ((1.2, BLUE, 4.6, 4), (0.6, RED, 2.9, 5)):
        distance, round_trip, crest = D[f"near_{Pe}"]
        travelling = np.abs(crest/round_trip - 1) < 0.01
        x_wave, wave = distance[~travelling], round_trip[~travelling]
        x_pulse, pulse = np.hstack([[distance[travelling], crest[travelling]], D[f"far_{Pe}"]])
        ax.plot(x_wave, wave, color=colour, lw=pt(0.9), zorder=3)
        ax.plot(x_pulse, pulse, color=colour, lw=pt(0.9), zorder=3)
        jumps = Pe**2 > DELTA                                 # the small wave jumps to the large pulse
        ax.plot([x_wave[-1], x_pulse[0]], [wave[-1], pulse[0]], color=colour, lw=pt(0.8 if jumps else 0.9),
                ls=(0, (1, 1.2)) if jumps else "-", zorder=3)
        ax.plot(x_wave, wave, mec=colour, ms=pt(ms), zorder=order, **diamond)
        ax.plot(x_pulse, pulse, mec=colour, zorder=5, **circle)
        ax.axhline(Pe, color=colour, lw=pt(0.6), ls=":")
        # label: below the blue circles, above the red ones; the nearest circle is that at abar - a_c = 0.5
        label = rf"$\mathrm{{Pe}}={Pe}$"
        _, above, below = text_size(fig, label)
        offset = 0.5*(circle["ms"] + circle["mew"]) + gap
        y = pulse[x_pulse > 0.4][0] + (-(offset + above) if jumps else offset + below)*dy
        ax.text(end, y, label, transform=ax.get_yaxis_transform(), fontsize=SMALL, color=colour, ha="right", va="baseline")
    ax.axhline(sqrt_delta, color="k", lw=pt(0.6), ls=(0, (4, 2)))
    y = sqrt_delta + (0.5*pt(0.6) + gap + text_size(fig, r"$\sqrt\delta$")[2])*dy
    ax.text(end, y, r"$\sqrt\delta$", transform=ax.get_yaxis_transform(), fontsize=SMALL, ha="right", va="baseline")
    ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1], ["$10^{-4}$", "$10^{-3}$", "$10^{-2}$", "$10^{-1}$", "$1$"])
    ax.set_yticks(yticks_e)
    ax.set_xlabel(r"$\bar a-a_c$"); ax.set_ylabel(label_e)
    ax.legend([Line2D([], [], mec="0.3", ms=pt(3.6), **diamond), Line2D([], [], mec="0.3", **circle)],
              ["round-trip speed $2/T$", "crest speed"], loc="center right", bbox_to_anchor=(end - legend_frame/w, 0.52),
              handlelength=spacing(1.4), handletextpad=spacing(0.3), borderpad=spacing(0.3), labelspacing=spacing(0.2),
              borderaxespad=0, **LEGEND)
    ax.set_title(r"\textbf{(e)} Speed, $N=400$")
    box(ax); ax.tick_params(**minor)
    baseline_xlabels(fig, top_row)
    baseline_xlabels(fig, (ax_d, ax_e))
    return fig


# ======================================================================================================================
# Command line
# ======================================================================================================================
def main():
    parser = argparse.ArgumentParser(description="Draw Figure 10.")
    parser.add_argument("--simulate", action="store_true", help="run the simulations again before drawing")
    if parser.parse_args().simulate or not DATA.exists():
        print("running the simulations", flush=True)
        DATA.parent.mkdir(exist_ok=True)
        np.savez_compressed(DATA, **simulate())
    plt.rcParams.update(STYLE)
    OUTPUT.parent.mkdir(exist_ok=True)
    draw(dict(np.load(DATA))).savefig(OUTPUT)
    print("drawn in figures/figure10.pdf")


if __name__ == "__main__":
    main()
