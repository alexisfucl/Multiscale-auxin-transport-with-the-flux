"""
Figure 9 of the paper

    Multiscale models for polar auxin transport in plants. Part 2. With-the-flux transport
    Alexis Farman, Adriana T. Dawes, and Benjamin J. Walker

Travelling auxin pulses on a ring, for abar = 1.
  (a) Formation of the pulses on N = 400 cells: a_i against theta = t/eps^2, in the frame moving with the final pulses.
  (b) Hysteresis on N = 400 cells: crest (top) and trough (bottom) of the late state as gamma increases (blue) and then decreases
      (red). Dashed vertical line: the collapse of the pulse. Dash-dotted: the onset of instability of the uniform state (black,
      dotted where it is unstable). Grey dashed curve: the auxin threshold a_c.
  (c) Pulse profiles, aligned at their crests, on N = 100, 200, ..., 3200 cells (light to dark), at theta = 1e5.
  (d) Whole rings of N = 100, 400, and 1600 cells, offset, at theta = 1e5.
  (e) Number of pulses at theta = 1e5 against N. Dashed: N k_max/(2 pi), from the fastest-growing linear mode.
  (f) Speed of a single pulse on a ring of N cells, and of the pulse trains of (c) to (e).

    python figure9.py                   draw the figure from the saved results of the simulations
    python figure9.py --simulate        run the simulations again (10 minutes on 12 cores), and then draw the figure
    python figure9.py --quasi-steady    run a result quoted in the Discussion without a figure (1 minute)

The saved results are in data/figure9.npz, and the figure is written to figures/figure9.pdf.

Notation. Pe, gamma, and delta are the parameters of the paper, and a_c = delta/(gamma Pe) is the auxin threshold. There are N
cells, and eps = 1/N. Time is the PIN time theta = t/eps^2. The advective time is tau = eps theta, so a speed in cells per unit
theta equals a speed in x per unit tau. A state is an array Y of shape (3, N) with rows a, p+, and p-.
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
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent
DATA, OUTPUT = HERE/"data"/"figure9.npz", HERE/"figures"/"figure9.pdf"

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


def canalised(N, abar, Pe, gamma, delta):
    """Uniform canalisation: auxin abar and the rightward polarity p+ = 1 - a_c/abar (no membrane PIN if abar <= a_c)."""
    Y = unpolarised(N, abar)
    Y[1] = max(0.0, 1 - delta/(gamma*Pe)/abar)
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
# Linear stability of uniform canalisation on a ring (Section 6.2 and supplement section SM6)
# ======================================================================================================================
# The results depend on gamma and abar only through g = gamma abar. A mode exp(ik j + mu theta), where j numbers the cells, grows if
# Re mu > 0, and mu is a root of
#     mu^2 + (sigma + zeta) mu + (sigma + delta) zeta = 0,      zeta = 4 sin^2(k/2) + q (1 - e^{-ik}),
# with q = Pe p_* = Pe - delta/g and sigma = Pe g - delta.

def g_LW(Pe, delta):
    """Upper end of the long-wave band, g = gamma a_LW, where D_fin = 0."""
    return (delta + np.sqrt(delta**2 + 8*delta*(Pe + 2)))/(2*(Pe + 2))


def growth_rate(k, Pe, g, delta):
    """Largest Re mu of the two roots."""
    q = Pe - delta/g; sigma = Pe*g - delta
    zeta = 4*np.sin(k/2)**2 + q*(1 - np.exp(-1j*k))
    B = sigma + zeta
    root = np.sqrt(B*B - 4*(Pe*g*zeta) + 0j)                  # sigma + delta = Pe g
    return np.maximum(((-B + root)/2).real, ((-B - root)/2).real)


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


def fastest_wavenumber(Pe, g, delta):
    """k_max: the wavenumber with the largest growth rate."""
    k = np.linspace(critical_wavenumber(Pe, g, delta)*1e-4, critical_wavenumber(Pe, g, delta), 2001)
    i = int(np.argmax(growth_rate(k, Pe, g, delta)))
    return minimize_scalar(lambda k: -growth_rate(k, Pe, g, delta), bounds=(k[max(i - 1, 0)], k[min(i + 1, 2000)]),
                           method="bounded", options=dict(xatol=1e-14)).x


# ======================================================================================================================
# Simulations
# ======================================================================================================================
RINGS = (100, 200, 400, 800, 1600, 3200)
PULSE = 0.02                                                  # smallest amplitude (crest minus trough) of a pulse


def pulse_positions(a):
    """Cells of the pulses on the ring: peaks of a with a prominence of at least 20% of max a - min a, and of at least 0.001."""
    N = len(a)
    peaks, _ = find_peaks(np.concatenate([a, a, a]), prominence=max(0.2*(a.max() - a.min()), 1e-3))
    return peaks[(peaks >= N) & (peaks < 2*N)] - N


def pulse_train(N):
    """
    (a), (c)-(f): pulses that form from uniform canalisation with abar = 1 and auxin noise of size 1e-4. Returns the state at
    theta = 1e5; the speed of the pulses (cells per unit theta), the median over the last 20% of the run; and, for N = 400 only,
    snapshots of the auxin: their times, every 10 from theta = 300 to 1e4 and then every 200, and the profiles.
    """
    theta_end, dt = 1e5, 10.0

    def displacement(a0, a1):
        """Distance (cells) that the pattern moves from a0 to a1: the peak of the periodic cross-correlation, refined by a parabola
        through the three points around it."""
        c = np.real(np.fft.ifft(np.conj(np.fft.fft(a0 - a0.mean()))*np.fft.fft(a1 - a1.mean())))
        s = int(np.argmax(c))
        left, mid, right = c[(s - 1) % N], c[s], c[(s + 1) % N]
        d = s + 0.5*(left - right)/(left - 2*mid + right)
        return d - N if d > N/2 else d

    Y = add_noise(canalised(N, 1.0, *REFERENCE), 1e-4, seed=1)
    times, snapshots, speeds = [], [], []
    for start in np.arange(0.0, theta_end, 500.0):            # the integrator restarts every 500 units of theta
        theta = np.arange(start, start + 500.0 + 1e-9, dt)
        states = adaptive_run(ring_rhs, Y, theta, *REFERENCE)
        for k in range(1, len(theta)):
            if theta[k] >= 0.8*theta_end:
                speeds.append(displacement(states[k - 1, 0], states[k, 0])/dt)
            if N == 400 and theta[k] >= 300 and (theta[k] <= 1e4 or theta[k] % 200 == 0):
                times.append(theta[k]); snapshots.append(states[k, 0].astype(np.float32))
        Y = states[-1]
    assert abs(Y[0].mean() - 1) < 1e-12                       # the mean auxin concentration is conserved
    return Y, np.median(speeds), np.array(times), np.array(snapshots)


def advance(Y, gamma, duration):
    return adaptive_run(ring_rhs, Y, (0.0, duration), PE, gamma, DELTA)[-1]


def crest_and_trough(Y, gamma):
    """The state after 20 units of theta, and the largest and smallest a_i over that time."""
    states = adaptive_run(ring_rhs, Y, np.arange(0, 20 + 1e-9, 0.25), PE, gamma, DELTA)
    return states[-1], states[:, 0].max(), states[:, 0].min()


def relax_pulse(Y, gamma):
    """Follow a pulse until its crest and trough change by less than 1e-6 in 520 units of theta, for at most 6e4 units."""
    theta, previous = 0.0, (np.inf, np.inf)
    while theta < 6e4:
        Y, crest, trough = crest_and_trough(advance(Y, gamma, 500.0), gamma)
        theta += 520
        if max(abs(crest - previous[0]), abs(trough - previous[1])) < 1e-6:
            break
        previous = crest, trough
    return Y


def relax_uniform(Y, gamma):
    """Follow a perturbed uniform state until the perturbation decays, or grows into a settled pulse, for at most 2e5 units of theta."""
    theta, amplitude = 0.0, []
    while theta < 2e5:
        Y, crest, trough = crest_and_trough(advance(Y, gamma, 500.0), gamma)
        theta += 520
        amplitude.append(crest - trough)
        settled = len(amplitude) >= 2 and amplitude[-1] > PULSE and abs(amplitude[-1] - amplitude[-2]) < 1e-6
        decaying = len(amplitude) > 6 and amplitude[-1] < 1e-4 and np.all(np.diff(amplitude[-7:]) < 0)
        if amplitude[-1] < 1e-9 or settled or decaying:
            break
    return Y


def sweep(gammas, pulse=None):
    """
    Late states on 400 cells at each value of gamma in turn: rows gamma, crest, and trough, and the states. Each run continues from the
    late state at the previous gamma if that state is a pulse. Otherwise, it starts from the uniform state (unpolarised for
    abar <= a_c, polarised for abar > a_c) with auxin noise of size 1e-4.
    """
    rows, states = [], []
    for k, gamma in enumerate(gammas):
        if pulse is None:
            Y = relax_uniform(add_noise(canalised(400, 1.0, PE, gamma, DELTA), 1e-4, seed=k + 1), gamma)
        else:
            Y = relax_pulse(pulse, gamma)
        _, crest, trough = crest_and_trough(Y, gamma)
        rows.append((gamma, crest, trough)); states.append(Y)
        pulse = Y if crest - trough > PULSE else None
    return np.array(rows).T, states


def hysteresis_ring():
    """
    (b): a single pulse on 400 cells as gamma varies.
      1. Forward sweep: gamma increases from 0.37 to 0.55 in steps of 0.005.
      2. Backward sweep: gamma decreases from 0.55 to 0.37, starting from the last state of the forward sweep.
      3. Fine backward sweep: gamma decreases from 0.3995 to 0.395 in steps of 0.0005, starting from the pulse at gamma = 0.4.
      4. Collapse times: the pulse at gamma = 0.399 is followed at three values of gamma just below the value at which it disappears,
         until its amplitude falls below 0.05.
    Returns the results, and the pulse of the forward sweep at gamma = 0.5.
    """
    at = lambda states, gammas, gamma: states[int(np.argmin(np.abs(gammas - gamma)))]
    gammas = np.round(np.arange(0.37, 0.55 + 1e-12, 0.005), 6)
    forward, states_f = sweep(gammas)
    backward, states_b = sweep(gammas[::-1], pulse=states_f[-1])
    fine_gammas = np.round(np.arange(0.395, 0.3995 + 1e-12, 0.0005), 6)[::-1]
    fine, states = sweep(fine_gammas, pulse=at(states_b, gammas[::-1], 0.4))
    collapse = []
    for gamma in (0.3975, 0.398, 0.3984):
        Y, theta = at(states, fine_gammas, 0.399), 0.0
        while np.ptp(Y[0]) >= 0.05:
            Y = advance(Y, gamma, 100.0)
            theta += 100.0
        collapse.append((gamma, theta))
    return dict(forward=forward, backward=backward, fine=fine, collapse=np.array(collapse).T), at(states_f, gammas, 0.5)


def pulse_speed(Y):
    """Speed (cells per unit theta) of a single pulse: one cell divided by the time in which its auxin profile moves by exactly one
    cell."""
    N = Y.shape[-1]
    assert len(pulse_positions(Y[0])) == 1
    a, pp, pm = Y
    # first estimate of the time, from conservation of auxin in the frame of the pulse
    J, i = ring_fluxes(a, pp, pm, PE), int(np.argmin(a))
    T0 = 1.0/((J.mean() - 0.5*(J[i - 1] + J[i]))/(a.mean() - a[i]))
    # the time T at which the profile is closest to its initial copy, shifted by one cell
    f = lambda t, y: ring_rhs(y.reshape(3, N), *REFERENCE).ravel()
    sol = solve_ivp(f, (0, 1.5*T0), Y.ravel(), method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True).sol
    copy = np.roll(a, 1)
    T = brentq(lambda t: np.dot(sol(t)[:N] - copy, f(t, sol(t))[:N]), 0.6*T0, 1.4*T0, xtol=1e-15, rtol=1e-15)
    assert np.abs(sol(T)[:N] - copy).max() < 1e-6             # zero for an exact travelling wave
    return 1.0/T


def small_ring_speed(Y, N):
    """(f), N = 50 to 250: the pulse Y on 100 cells is interpolated onto N cells (Fourier interpolation), and settles."""
    n = Y.shape[-1]
    modes = np.exp(2j*np.pi*np.outer(np.arange(N)*n/N, np.fft.fftfreq(n)*n)/n)
    Z = np.array([np.real(modes @ np.fft.fft(v))/n for v in Y])
    Z[1:] = np.clip(Z[1:], 0, 1)
    Z[0] += 1 - Z[0].mean()
    for _ in range(15):
        Z = advance(Z, GAMMA, 2000.0)
    return pulse_speed(relax_pulse(Z, GAMMA))


def large_ring_speeds(Y, rings):
    """(f), N = 400 to 2400: the pulse Y on 400 cells settles, and is then stretched from each ring onto the next one."""
    speeds = []
    for N in rings:
        n = Y.shape[-1]
        if N > n:
            Y = np.array([np.interp(np.arange(N)/N, np.arange(n + 1)/n, np.append(v, v[0])) for v in Y])
            Y[0] += 1 - Y[0].mean()
        Y = relax_pulse(Y, GAMMA)                             # for N = 1600 and 2400, the limit of 6e4 units of theta is reached
        speeds.append(pulse_speed(Y))
    return speeds


def simulate():
    """All the simulations of the figure, in parallel processes."""
    small, large = (50, 60, 70, 80, 90, 100, 120, 150, 180, 215, 250), (400, 600, 800, 1200, 1600, 2400)
    with ProcessPoolExecutor() as pool:
        sweeps = pool.submit(hysteresis_ring)
        trains = dict(zip(RINGS, pool.map(pulse_train, RINGS)))
        small_speeds = [pool.submit(small_ring_speed, trains[100][0], N) for N in small]
        results, pulse = sweeps.result()
        large_speeds = pool.submit(large_ring_speeds, pulse, large)
        speeds = [s.result() for s in small_speeds] + large_speeds.result()
    return dict(theta=trains[400][2], a=trains[400][3], train_speed=np.array([trains[N][1] for N in RINGS]),
                **{f"ring_{N}": trains[N][0][0] for N in RINGS}, **results, single=np.array([small + large, np.array(speeds)/PE]))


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
    rings, train_speed = {N: D[f"ring_{N}"] for N in RINGS}, dict(zip(RINGS, D["train_speed"]))
    S = 1.0795                                                # common scale of line widths and marker sizes
    minor = dict(which="minor", length=1.4*S, width=0.6*S)
    gap = 2.6                                                 # from a label to its line, or to the frame (pt)

    def moved(a, s):
        """The periodic profile a moved by s cells (not necessarily an integer), by Fourier interpolation."""
        N = len(a)
        return np.real(np.fft.ifft(np.fft.fft(a)*np.exp(-2j*np.pi*(np.fft.fftfreq(N)*N)*s/N)))

    def pulse_profile(a, half=60):
        """Cells from the crest and auxin profile of one pulse of the ring a: the pulse with the median crest."""
        N = len(a)
        if N < 2*half:
            return np.arange(N) - N//2, np.roll(a, N//2 - int(np.argmax(a)))
        profiles = np.array([np.roll(a, half - int(i))[:2*half] for i in pulse_positions(a)])
        return np.arange(-half, half), profiles[int(np.argsort(profiles.max(axis=1))[len(profiles)//2])]

    def points_per_unit(ax):
        """Points on the page per unit of x and of y."""
        (x0, y0), (x1, y1) = ax.transData.transform([(0, 0), (1, 1)])
        return (x1 - x0)*72/fig.dpi, (y1 - y0)*72/fig.dpi

    def label_above(ax, x, y, label, ha):
        """A label just above the horizontal line at y."""
        y += (gap + 0.5*0.7*S + text_size(fig, label)[2])/points_per_unit(ax)[1]
        ax.text(x, y, label, fontsize=SMALL, ha=ha, va="baseline")

    # layout in inches: margins, heights of the rows, colour bar of (a), and widths of the panels
    H, left, right, top, bottom, gap_rows, h2 = 4.50, 0.425, 0.02, 0.165, 0.34, 0.58, 1.57
    gap_bar, w_bar, gap_ab, w_b = 0.055, 0.077, 0.90, 3.344
    gap_b, ratio_b = 0.064, 1.22                              # the two panels of (b): gap, and ratio of their heights
    gaps = (0.21, 0.44, 0.49)                                 # gaps before (d), (e), and (f)
    h1, y_top = H - top - gap_rows - h2 - bottom, bottom + h2 + gap_rows
    w_a, w2 = WIDTH - left - gap_bar - w_bar - gap_ab - w_b - right, (WIDTH - left - sum(gaps) - right)/4
    x_b, h_trough = left + w_a + gap_bar + w_bar + gap_ab, (h1 - gap_b)/(1 + ratio_b)
    fig, add = page(H)
    axA, bar = add(left, y_top, w_a, h1), add(left + w_a + gap_bar, y_top, w_bar, h1)
    axB1 = add(x_b, y_top + h_trough + gap_b, w_b, ratio_b*h_trough)
    axB2 = add(x_b, y_top, w_b, h_trough, sharex=axB1)
    axC, axD, axE, axF = [add(left + k*w2 + sum(gaps[:k]), bottom, w2, h2) for k in range(4)]

    # (a) formation of the pulses
    theta = D["theta"]
    a = np.array([moved(row, -train_speed[400]*t) for row, t in zip(D["a"].astype(float), theta)])
    edges = np.concatenate([[theta[0]], np.sqrt(theta[:-1]*theta[1:]), [theta[-1]]])
    image = axA.pcolormesh(np.arange(401), edges, a, cmap="Greys", vmin=0.78, vmax=1.56, shading="flat", rasterized=True)
    axA.set_yscale("log"); axA.set_ylim(theta[0], theta[-1])
    colorbar = fig.colorbar(image, cax=bar)
    colorbar.set_ticks(np.round(np.arange(0.8, 1.51, 0.1), 1))
    colorbar.set_label(r"$a_i$", rotation=0, labelpad=7*S, va="center")
    axA.set_xlabel("cell, co-moving frame"); axA.set_ylabel(r"$\theta=t/\epsilon^2$")
    axA.set_xticks([0, 100, 200, 300, 400]); axA.set_yticks([1e3, 1e4, 1e5])
    axA.set_title(r"\textbf{(a)} Formation and persistence")
    axA.tick_params(direction="out"); axA.tick_params(**minor)

    # (b) hysteresis
    # onset: the value of gamma at which N_crit = 400
    onset = brentq(lambda g: N_crit(PE, g, DELTA) - 400, DELTA/PE + 1e-9, 0.5)
    # collapse: just below it, the pulse takes a time theta to disappear, and 1/theta^2 is nearly linear in gamma; the collapse is where
    # the fitted line reaches zero
    slope, intercept = np.polyfit(D["collapse"][0], D["collapse"][1]**-2.0, 1)
    collapse = -intercept/slope
    # the backward sweep, with the pulses of the fine sweep
    fine = D["fine"]
    backward = np.hstack([D["backward"], fine[:, fine[1] - fine[2] > PULSE]])
    backward = backward[:, np.argsort(backward[0])]
    g_left, g_right = 0.3835, 0.540
    circles = dict(marker="o", mfc="white", mew=0.8*S, lw=0.9*S)
    red, blue = dict(circles, ms=3.8*S, mec=RED, color=RED), dict(circles, ms=2.2*S, mec=BLUE, color=BLUE)
    for ax, row, jump in ((axB1, 1, 0.2), (axB2, 2, 0.02)):
        ax.axvspan(collapse, onset, color="#aaaaaa", alpha=0.22, lw=0, zorder=0)
        ax.axvline(collapse, color="k", lw=0.8*S, ls=(0, (4, 2)), zorder=1)
        ax.axvline(onset, color="k", lw=0.8*S, ls=(0, (5, 1.6, 1, 1.6)), zorder=1)
        ax.plot([g_left, onset], [1, 1], color="0.2", lw=0.9*S, zorder=1.5)
        ax.plot([onset, g_right], [1, 1], color="0.2", lw=0.9*S, ls=(0, (1, 1.4)), zorder=1.5)
        ax.plot(*break_at_jumps(backward[0], backward[row], jump), zorder=3, **red)
        ax.plot(*break_at_jumps(D["forward"][0], D["forward"][row], jump), zorder=4, **blue)
        box(ax); ax.tick_params(**minor)
    g = np.linspace(g_left, g_right, 300)
    axB2.plot(g, DELTA/(g*PE), color="0.55", lw=0.9*S, ls=(0, (5, 2)), zorder=2)
    axB1.set_xlim(g_left, g_right); axB1.set_ylim(0.9, 2.07); axB2.set_ylim(0.735, 1.17)
    axB1.set_yticks([1.0, 1.2, 1.4, 1.6, 1.8, 2.0]); axB2.set_yticks([0.8, 0.9, 1.0, 1.1])
    axB2.set_xticks([0.40, 0.45, 0.50]); axB2.set_xticks(np.arange(0.39, 0.541, 0.01), minor=True)
    axB1.set_ylabel(r"$\max_i a_i$"); axB2.set_ylabel(r"$\min_i a_i$"); axB2.set_xlabel(r"$\gamma\bar a$")
    axB1.tick_params(labelbottom=False)
    axB1.set_title(r"\textbf{(b)} Hysteresis")
    fig.align_ylabels([axB1, axB2])
    axB1.text(0.5*(collapse + onset), 1.33, "bistable", fontsize=SMALL, ha="center", va="center", rotation=90,
              rotation_mode="anchor", zorder=6)
    axB1.legend([Line2D([], [], **blue), Line2D([], [], **red)], ["forward sweep", "backward sweep"], loc="center right",
                bbox_to_anchor=(1.0, 1.365), bbox_transform=axB1.get_yaxis_transform(), handlelength=2.0, borderaxespad=0.5,
                labelspacing=0.25, handletextpad=0.5, borderpad=0.35, **LEGEND)
    # a_c just above its curve, and abar just inside the frame, below the circles of the uniform state (radius 2.554 pt)
    per_x, per_y = points_per_unit(axB2)
    w, _, depth = text_size(fig, r"$a_c$")
    axB2.text(0.47, DELTA/((0.47 - 0.5*w/per_x)*PE) + (gap + 0.5*0.9*S + depth)/per_y/0.98, r"$a_c$", fontsize=SMALL, color="0.35",
              ha="center", va="baseline", zorder=6)
    axB2.text(g_left + (gap + 0.5*plt.rcParams["axes.linewidth"])/per_x, 1.0 - (2.554 + gap + text_size(fig, r"$\bar a$")[1])/per_y,
              r"$\bar a$", fontsize=SMALL, color="0.2", ha="left", va="baseline", zorder=6)

    # (c) pulse profiles
    lines = []
    for N, grey, width in zip(RINGS, np.linspace(0.72, 0.0, 6), np.linspace(2.4, 0.9, 6)):
        lines += axC.plot(*pulse_profile(rings[N]), color=str(grey), lw=width*S, solid_capstyle="round")
    a_LW = g_LW(PE, DELTA)/GAMMA
    axC.axhline(A_C, color="0.15", lw=0.7*S, ls=(0, (4, 2)), zorder=1)
    axC.axhline(a_LW, color="0.15", lw=0.7*S, ls=(0, (5, 1.5, 1, 1.5)), zorder=1)
    axC.set_xlim(-60, 60); axC.set_ylim(0.76, 1.78)
    axC.set_xticks([-50, 0, 50]); axC.set_yticks([0.8, 1.0, 1.2, 1.4, 1.6])
    axC.set_xlabel("cells from crest"); axC.set_ylabel(r"$a_i$")
    axC.legend([lines[0], lines[-1]], [r"$N\!=\!100$", r"$N\!=\!3200$"], loc="upper right", handlelength=1.6,
               labelspacing=0.15, borderpad=0.3, handletextpad=0.4, borderaxespad=0.4, **LEGEND)
    label_above(axC, 23, A_C, r"$a_c$", "center")
    label_above(axC, -55.5, a_LW, r"$a_{\mathrm{LW}}$", "left")
    axC.set_title(r"\textbf{(c)} Pulse profiles")
    box(axC)

    # (d) pulse trains; every label is the same distance above the top of its ring, the distance that centres "N = 400" below the ring
    # above it
    offsets, name = {100: 0.0, 400: 1.02, 1600: 2.04}, lambda N: r"$N=%d$" % N
    axD.set_xlim(0, 1); axD.set_ylim(0.70, 3.86)
    per_y = points_per_unit(axD)[1]
    space = (rings[1600].min() + offsets[1600] - rings[400].max() - offsets[400])*per_y - 0.6*S
    rise = 0.5*0.6*S + 0.5*(space - sum(text_size(fig, name(400))[1:]))
    for N, offset in offsets.items():
        axD.plot((np.arange(N) + 0.5)/N, rings[N] + offset, color="k", lw=0.6*S)
        axD.text(0.965, rings[N].max() + offset + (rise + text_size(fig, name(N))[2])/per_y, name(N), ha="right", va="baseline",
                 fontsize=SMALL)
    axD.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "", "0.5", "", "1"]); axD.set_yticks([])
    axD.set_xlabel(r"$x=\epsilon i$"); axD.set_ylabel(r"$a_i$ (offset)", labelpad=2.75)
    axD.set_title(r"\textbf{(d)} Pulse trains")
    box(axD)

    # (e) pulse count
    n = np.logspace(np.log10(40), np.log10(4300), 50)
    axE.loglog(n, n*fastest_wavenumber(PE, GAMMA, DELTA)/(2*np.pi), color="0.3", lw=0.8*S, ls=(0, (4, 2)),
               label=r"$Nk_{\max}/2\pi$")
    axE.loglog(RINGS, [len(pulse_positions(rings[N])) for N in RINGS], "o", color="k", ms=3.2*S, mew=1.0*S, label="pulse count",
               zorder=4)
    axE.set_xlim(40, 4300); axE.set_ylim(0.7, 70)
    axE.set_xticks([100, 1000]); axE.set_yticks([1, 10])
    axE.set_xlabel(r"$N$"); axE.set_ylabel("number of pulses")
    axE.legend(loc="upper left", handlelength=1.3, labelspacing=0.15, borderpad=0.25, handletextpad=0.4, borderaxespad=0.4, **LEGEND)
    axE.set_title(r"\textbf{(e)} Pulse count")
    box(axE); axE.tick_params(**minor)

    # (f) pulse speed
    axF.axhline(1.0, color="0.15", lw=0.7*S, ls=(0, (1, 1.3)), zorder=1)
    axF.semilogx(*D["single"], "-o", color="k", lw=0.9*S, ms=2.4*S, mew=1.0*S, zorder=3, label="single pulse")
    axF.semilogx(RINGS, D["train_speed"]/PE, "-s", color="0.25", lw=0.8*S, ms=3.4*S, mfc="none", mec="k", mew=0.8*S, zorder=5,
                 label="pulse train")
    axF.text(48, 0.992, r"$c=\mathrm{Pe}$", ha="left", va="top", fontsize=SMALL)
    axF.legend(loc="lower right", handlelength=1.5, labelspacing=0.2, borderpad=0.3, handletextpad=0.35, borderaxespad=0.45, **LEGEND)
    axF.set_xlim(40, 4300); axF.set_ylim(0.765, 1.02)
    axF.set_xticks([100, 1000]); axF.set_yticks([0.80, 0.85, 0.90, 0.95, 1.00])
    axF.set_xlabel(r"$N$"); axF.set_ylabel(r"pulse speed $c/\mathrm{Pe}$")
    axF.set_title(r"\textbf{(f)} Pulse speed")
    box(axF); axF.tick_params(**minor)

    # the title of (a) is centred over the panel, its colour bar, and the tick labels of the bar
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    frame = axA.get_window_extent(renderer)
    end = max(t.get_window_extent(renderer).x1 for t in bar.yaxis.get_ticklabels() if t.get_text())
    axA.title.set_x(0.5*(end - frame.x0)/frame.width)
    baseline_xlabels(fig, (axA, axB2))
    baseline_xlabels(fig, (axC, axD, axE, axF))
    return fig


# ======================================================================================================================
# Result quoted in the Discussion without a figure
# ======================================================================================================================
def quasi_steady_run(N, abar, K, start, theta_end, dt):
    """One run of quasi_steady(): returns the line to print."""
    Y = canalised(N, abar, *REFERENCE)
    Y[0] += 1e-2*np.random.default_rng(1).uniform(-1, 1, N)
    Y[0] += abar - Y[0].mean()
    if start == "pulses":
        Y[0] += 0.2*np.cos(2*np.pi*np.arange(N)/N*round(N/100))
        Y = rk4_run(ring_rhs, Y, 0.1, [6000], *REFERENCE)[-1]
    before = np.ptp(Y[0])
    Y = rk4_run(ring_rhs, Y, dt, [theta_end], PE, K*GAMMA, K*DELTA)[-1]
    return f"N = {N}, mean auxin {abar}, K = {K}, from {start}: range of auxin {before:.3f} -> {np.ptp(Y[0]):.1e}"


def quasi_steady():
    """
    Discussion: with quasi-steady PIN, uniform canalisation on the ring is stable and no travelling pulses form.

    The parameters are (Pe, gamma, delta) = (1.2, 0.5 K, 0.5 K). A larger K makes PIN faster without changing the auxin threshold
    a_c = 5/6, so that PIN becomes quasi-steady as K increases. The initial state is either the travelling pulses that form at K = 1, or
    uniform canalisation with random noise of size 1e-2. Prints the range max a - min a of the auxin before and after each run: it stays
    large only for K = 1.
    """
    #        N, mean auxin, K, initial state, final theta, time step
    cases = [(100, 1.0, 1, "pulses", 1000, 0.1), (100, 1.0, 3, "pulses", 4000, 0.1), (100, 1.0, 10, "pulses", 2000, 0.1),
             (100, 1.0, 100, "pulses", 1000, 0.015), (100, 1.0, 100, "noise", 1000, 0.015), (100, 0.9, 100, "pulses", 1000, 0.015),
             (400, 1.0, 100, "pulses", 6000, 0.015), (100, 1.0, 400, "pulses", 600, 0.004)]
    with ProcessPoolExecutor(6) as pool:
        for line in pool.map(quasi_steady_run, *zip(*cases)):
            print(line, flush=True)


# ======================================================================================================================
# Command line
# ======================================================================================================================
def main():
    parser = argparse.ArgumentParser(description="Draw Figure 9.")
    parser.add_argument("--simulate", action="store_true", help="run the simulations again before drawing")
    parser.add_argument("--quasi-steady", action="store_true", help="run a result quoted in the Discussion, and draw nothing")
    arguments = parser.parse_args()
    if arguments.quasi_steady:
        quasi_steady()
        return
    if arguments.simulate or not DATA.exists():
        print("running the simulations", flush=True)
        DATA.parent.mkdir(exist_ok=True)
        np.savez_compressed(DATA, **simulate())
    plt.rcParams.update(STYLE)
    OUTPUT.parent.mkdir(exist_ok=True)
    draw(dict(np.load(DATA))).savefig(OUTPUT)
    print("drawn in figures/figure9.pdf")


if __name__ == "__main__":
    main()
