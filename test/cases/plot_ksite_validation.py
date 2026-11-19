#!/usr/bin/env python3
"""
K-Site LH2 self-pressurisation: simulated vs measured validation figure.

Reads the probe CSVs the running case writes (ksite_p_ullage.csv, ksite_T138.csv,
ksite_T105.csv, ksite_T24.csv) and the digitised measurements in
test/cases/data/, and renders a four-panel comparison. Safe to run while the
case is still going: it plots whatever is on disk and labels the window.

    python test/cases/plot_ksite_validation.py
    python test/cases/plot_ksite_validation.py --out myfig.png --duration 14400

Several runs can be overlaid, which is what a paired A/B needs (the probe files
are suffixed by the case's XCAL_KSITE_TAG):

    python test/cases/plot_ksite_validation.py         --tag _gate --label "donor gate" --tag _nogate --label control

`--watch N` re-renders every N seconds until interrupted, so the PNG tracks a
run that is still going.

Design notes (why the panels are what they are):
  * Absolute pressure alone is a weak metric - a MAPE on it can stay small
    while the *sign* of the error flips mid-run. So the rise (p - p0) and the
    pressurisation rate dp/dt are plotted alongside, and the rate is compared
    on secants over the SAME intervals the measurements supply.
  * Simulated vs measured is encoded by mark type (solid line vs ringed
    circles), never by hue, so the three sensor hues carry sensor identity
    only. Every series is direct-labelled as well as being in the legend.
  * A third dimension - WHICH RUN - is encoded by line style, again not by hue.
    Hue would collide: in panel D it already means sensor identity, so reusing
    it for run identity would make one colour mean two different things in two
    panels. Line style keeps "colour follows the entity" intact, and the runs
    are meant to lie on top of each other anyway - divergence is the signal.
"""

import argparse
import csv
import os
import re
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# --- tokens -----------------------------------------------------------------
PAGE     = "#f9f9f7"
SURFACE  = "#fcfcfb"
INK      = "#0b0b0b"
INK_2    = "#52514e"
MUTED    = "#898781"
GRID     = "#e1e0d9"
BASELINE = "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

SENSORS = [("T138", 1.38, BLUE), ("T105", 1.05, ORANGE), ("T24", 0.24, AQUA)]

# Run identity, in fixed order and never cycled - see the design notes. Solid is
# the primary run, so a single-run figure is unchanged from before.
RUN_STYLES = ["solid", (0, (5.5, 2.2)), (0, (1, 1.7)), (0, (7, 2, 1, 2))]

# Emphasis, applied ONLY when at least one run is still being written. A run the
# solver is still appending to is drawn heavier and opaque; finished runs recede
# so the live trace reads against them as context rather than competing with
# them. With nothing live - every run finished - emphasis is off and all runs
# draw identically, so a published figure never inherits a transient state.
# Seconds since the last probe write for a run to still count as live. Probes
# are written every PROBE_DT of SIMULATED time (60 s by default), which on this
# case costs roughly 3 min of wallclock - so the gap between writes is minutes,
# not seconds, and a 5 min threshold flickered a running solver to "finished"
# on any slowdown. 15 min is comfortably above the observed cadence while still
# catching a run that has actually stopped.
LIVE_MAX_AGE = 900.0
LW_LIVE, LW_DONE, LW_FLAT = 2.9, 1.7, 2.0
ALPHA_DONE = 0.38
B_SEMI = 0.965           # tank semi-minor axis: sensor z = height - b_semi


# --- io ---------------------------------------------------------------------
def read_probe(path):
    """XCALibre probe CSV: 'time,f'. Tolerates a torn final line (live file)."""
    t, v = [], []
    if not os.path.exists(path):
        return np.array([]), np.array([])
    with open(path, newline="") as fh:
        for row in csv.reader(fh):
            if len(row) < 2 or row[0].lstrip().startswith("#"):
                continue
            try:
                a, b = float(row[0]), float(row[1])
            except ValueError:
                continue                     # header, or a half-flushed line
            if np.isfinite(a) and np.isfinite(b):
                t.append(a)
                v.append(b)
    t, v = np.asarray(t), np.asarray(v)
    if t.size == 0:
        return t, v
    order = np.argsort(t, kind="stable")     # keep last write per timestamp
    t, v = t[order], v[order]
    keep = np.ones(t.size, bool)
    keep[:-1] = t[1:] != t[:-1]
    return t[keep], v[keep]


def read_measured_pressure(path):
    t, p = [], []
    with open(path) as fh:
        for ln in fh:
            if not ln.strip() or ln.startswith("#") or ln.startswith("time"):
                continue
            f = ln.split(",")
            if len(f) < 2:
                continue
            t.append(float(f[0]))
            p.append(float(f[1]))
    return np.asarray(t), np.asarray(p)


def read_measured_temps(path):
    out = {}
    with open(path) as fh:
        for ln in fh:
            if not ln.strip() or ln.startswith("#") or ln.startswith("sensor"):
                continue
            f = ln.split(",")
            if len(f) < 3:
                continue
            key = f[0].strip()
            out.setdefault(key, ([], []))
            out[key][0].append(float(f[1]))
            out[key][1].append(float(f[2]))
    return {k: (np.asarray(a), np.asarray(b)) for k, (a, b) in out.items()}


def run_status(log_path, max_age=600.0):
    """Last progress line from the solver log, ANSI stripped.

    Returns None for a log nobody has touched in `max_age` seconds. Without that
    check a leftover log from an earlier run supplies a stale ETA, which the
    figure then prints beside a live trace - the figure said "ETA 0:00:01" over a
    run with 14 hours left.
    """
    if not os.path.exists(log_path):
        return None
    if time.time() - os.path.getmtime(log_path) > max_age:
        return None
    ansi = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
    with open(log_path, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        fh.seek(max(0, fh.tell() - 200000))
        tail = fh.read().decode("utf8", "replace")
    hits = re.findall(r"ETA:\s*([0-9:]+)\s*\(([0-9.]+)\s*ms/it\)",
                      ansi.sub("", tail))
    return hits[-1] if hits else None


# --- helpers ----------------------------------------------------------------
def at(t, y, q):
    """Linear interpolation, holding the end values outside the range."""
    if t.size < 2:
        return float("nan")
    return float(np.interp(q, t, y, left=y[0], right=y[-1]))


def value_at_zero(t, y):
    """Series value at t = 0, back-extrapolated from the first two samples."""
    if t.size == 0:
        return float("nan")
    if t.size == 1 or t[0] <= 0.0:
        return at(t, y, 0.0)
    slope = (y[1] - y[0]) / (t[1] - t[0])
    return float(y[0] - slope * t[0])


def rolling_slope(t, y, window):
    """Least-squares dp/dt over a centred window, in Pa/s."""
    out = np.full(t.size, np.nan)
    for i, ti in enumerate(t):
        m = (t >= ti - window / 2) & (t <= ti + window / 2)
        if m.sum() >= 3:
            out[i] = np.polyfit(t[m], y[m], 1)[0]
    return out


def style(ax, xlabel, ylabel, title):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(BASELINE)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=9, length=3)
    ax.set_xlabel(xlabel, color=INK_2, fontsize=9.5)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9.5)
    ax.set_title(title, color=INK, fontsize=11, loc="left", pad=9)


class Run:
    """One simulation's probe series, as read off disk."""

    def __init__(self, root, tag, label, ls):
        self.tag, self.label, self.ls = tag, label, ls
        p_path = os.path.join(root, "ksite_p_ullage%s.csv" % tag)
        self.tp, self.sp = read_probe(p_path)
        self.T = {n: read_probe(os.path.join(root, "ksite_%s%s.csv" % (n, tag)))
                  for n, _, _ in SENSORS}
        # Live == the solver is still appending. Probes are written on a fixed
        # interval, so file age is the honest test; run duration is not, because
        # a run that died at 60% looks the same on disk as one still at 60%.
        try:
            self.live = (time.time() - os.path.getmtime(p_path)) < LIVE_MAX_AGE
        except OSError:
            self.live = False
        self.lw, self.alpha = LW_FLAT, 1.0      # set by set_emphasis()

    def set_emphasis(self, any_live):
        """Weight and opacity for this run, given whether ANY run is live."""
        if not any_live:                        # nothing running: no emphasis
            self.lw, self.alpha = LW_FLAT, 1.0
        elif self.live:
            self.lw, self.alpha = LW_LIVE, 1.0
        else:
            self.lw, self.alpha = LW_DONE, ALPHA_DONE

    @property
    def ok(self):
        return self.tp.size >= 2

    @property
    def t_end(self):
        return float(self.tp[-1]) if self.tp.size else 0.0


def build_figure(a, runs, xt, xp, xT):
    """Render the four panels for every run in `runs` onto one figure."""
    t_end = max(r.t_end for r in runs)
    xlim = (0.0, t_end * 1.04)
    multi = len(runs) > 1
    pri = runs[0]
    any_live = any(r.live for r in runs)
    for r in runs:
        r.set_emphasis(any_live)

    def hrs(x):
        return x / 3600.0

    plt.rcParams["font.family"] = ["DejaVu Sans"]
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.6), dpi=150)
    fig.patch.set_facecolor(PAGE)
    (axA, axB), (axC, axD) = axes
    m = xt <= xlim[1]

    # ---- A: absolute ullage pressure --------------------------------------
    style(axA, "time  [h]", "ullage pressure  [kPa]", "A   Ullage pressure")
    for r in runs:
        axA.plot(hrs(r.tp), r.sp / 1e3, color=BLUE, lw=r.lw, ls=r.ls,
                 alpha=r.alpha, zorder=4 if r.live else 3,
                 label=("XCALibre (Schrage)" if not multi
                        else "XCALibre - %s" % r.label))
    axA.plot(hrs(xt[m]), xp[m] / 1e3, ls="none", marker="o", ms=7,
             mfc=INK, mec=SURFACE, mew=1.5, zorder=4,
             label="measured  (Hasan et al. 1991)")
    axA.set_xlim(hrs(xlim[0]), hrs(xlim[1]))
    axA.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="upper left")

    # ---- B: pressure rise -------------------------------------------------
    style(axB, "time  [h]", r"$\Delta p = p - p_0$  [kPa]",
          "B   Pressure rise, each series referenced to its own $p_0$")
    xp0 = value_at_zero(xt, xp)
    for r in runs:
        sp0 = value_at_zero(r.tp, r.sp)
        axB.plot(hrs(r.tp), (r.sp - sp0) / 1e3, color=BLUE, lw=r.lw, ls=r.ls,
                 alpha=r.alpha,
                 zorder=3,
                 label=(("XCALibre   $p_0$ = %.2f kPa" % (sp0 / 1e3))
                        if not multi
                        else ("%s   $p_0$ = %.2f kPa" % (r.label, sp0 / 1e3))))
    axB.plot(hrs(xt[m]), (xp[m] - xp0) / 1e3, ls="none", marker="o", ms=7,
             mfc=INK, mec=SURFACE, mew=1.5, zorder=4,
             label="measured   $p_0$ = %.2f kPa (extrapolated)" % (xp0 / 1e3))
    axB.set_xlim(hrs(xlim[0]), hrs(xlim[1]))
    axB.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="upper left")

    # ---- C: pressurisation rate -------------------------------------------
    # The per-interval secants are drawn for the PRIMARY run only: one measured
    # set plus one simulated set is already four marks per interval, and a
    # second run's would be unreadable rather than informative.
    style(axC, "time  [h]", "d$p$/d$t$  [Pa s$^{-1}$]",
          "C   Pressurisation rate - sim fitted over %.0f s, "
          "measured as secants" % a.window)
    for r in runs:
        axC.plot(hrs(r.tp), rolling_slope(r.tp, r.sp, a.window), color=BLUE,
                 lw=r.lw, ls=r.ls, alpha=r.alpha, zorder=4 if r.live else 3,
                 label=(("XCALibre, %.0f s fit" % a.window) if not multi
                        else ("%s, %.0f s fit" % (r.label, a.window))))
    first = True
    for i in range(xt.size - 1):
        t0, t1 = xt[i], xt[i + 1]
        if t1 <= 0 or t0 >= xlim[1]:
            continue
        lo, hi = max(t0, 0.0), min(t1, xlim[1])
        sec = (xp[i + 1] - xp[i]) / (t1 - t0)
        axC.plot([hrs(lo), hrs(hi)], [sec, sec], color=INK, lw=2.0,
                 solid_capstyle="butt", zorder=4,
                 label="measured secant" if first else None)
        slo, shi = max(t0, 0.0), min(t1, pri.t_end)
        if shi > slo:
            ssec = ((at(pri.tp, pri.sp, shi) - at(pri.tp, pri.sp, slo))
                    / (shi - slo))
            # Dash-dot at a lighter weight: this is a DERIVED overlay (the
            # primary run resampled onto the measurement intervals), not a run
            # of its own. It must not share a dash pattern with RUN_STYLES,
            # which already carries run identity in this same hue.
            axC.plot([hrs(lo), hrs(hi)], [ssec, ssec], color=BLUE, lw=1.5,
                     ls=(0, (3, 1.3, 0.8, 1.3)), solid_capstyle="butt",
                     # Inherit the parent run's opacity: this overlay IS that
                     # run, resampled. Left opaque it became the loudest line in
                     # the panel while the run it describes was faded out.
                     alpha=pri.alpha, zorder=5,
                     label=(("%s, same interval"
                             % (pri.label if multi else "XCALibre"))
                            if first else None))
        first = False
    axC.set_xlim(hrs(xlim[0]), hrs(xlim[1]))
    axC.margins(y=0.16)                      # keep the lowest secant off the edge
    # Lower left: dp/dt starts high and decays, and the only excursion BELOW
    # zero is the donor gate's collapse at t > 1.2 h, so this corner stays clear
    # even at three runs. "upper right" put the box on the measured secant.
    axC.legend(frameon=False, fontsize=8.5, labelcolor=INK_2, loc="lower left")

    # ---- D: thermal stratification ----------------------------------------
    style(axD, "time  [h]", "temperature  [K]", "D   Thermal stratification")
    for name, h, col in SENSORS:
        for r in runs:
            st, sv = r.T[name]
            if st.size:
                axD.plot(hrs(st), sv, color=col, lw=r.lw, ls=r.ls,
                         alpha=r.alpha, zorder=4 if r.live else 3)
        # Direct-label once per sensor, off the primary run, so the annotation
        # does not double up where the two runs agree.
        st, sv = pri.T[name]
        if st.size:
            axD.annotate("%s  z = %+.2f m" % (name, h - B_SEMI),
                         (hrs(st[-1]), sv[-1]), color=col, fontsize=9,
                         va="center", ha="left",
                         xytext=(6, 0), textcoords="offset points")
        if name in xT:
            et, ev = xT[name]
            k = (et <= xlim[1]) & (et >= -200)
            axD.plot(hrs(et[k]), ev[k], ls="none", marker="o", ms=7,
                     mfc=col, mec=SURFACE, mew=1.5, zorder=4)
    if not multi:
        axD.plot([], [], color=MUTED, lw=2.0, label="XCALibre")
    axD.plot([], [], ls="none", marker="o", ms=7, mfc=MUTED, mec=SURFACE,
             mew=1.5, label="measured")
    if multi:
        # One proxy per run, in the run's own line style. No generic "XCALibre"
        # entry here: it would render identically to the primary run and read as
        # a fourth, different series.
        for r in runs:
            axD.plot([], [], color=MUTED, lw=r.lw, ls=r.ls, alpha=r.alpha,
                     label=r.label)
    axD.set_xlim(hrs(xlim[0]), hrs(xlim[1]) * 1.26)
    # Centre-left, not upper-left: the top of this panel is where T138 lives and
    # it only climbs as the tank stratifies, so an upper-left legend ends up on
    # top of the curve. The gap between T24 and T105 stays open all run.
    axD.legend(frameon=False, fontsize=8.5, labelcolor=INK_2, loc="upper left")

    # ---- header / footer --------------------------------------------------
    pct = 100.0 * t_end / a.duration
    head = ("K-Site K(i) LH2 self-pressurisation - 50% fill, "
            "$q_w$ = 3.5 W m$^{-2}$, Schrage")
    if multi:
        prog = ",   ".join("%s %.1f%%" % (r.label, 100.0 * r.t_end / a.duration)
                           for r in runs)
        sub = ("of %s s target:   %s   -   measurements run to %s s"
               % (format(int(a.duration), ","), prog, format(int(xt[-1]), ",")))
    else:
        sub = ("simulated %s s of %s s  (%.1f%%)   -   measurements run to %s s"
               % (format(int(t_end), ","), format(int(a.duration), ","), pct,
                  format(int(xt[-1]), ",")))
    st = run_status(a.log)
    if st:
        sub += "   -   ETA %s at %s ms/step" % (st[0], st[1])
    if a.stamp:
        sub += "   -   rendered %s" % a.stamp
    fig.suptitle(head, color=INK, fontsize=14, x=0.062, ha="left", y=0.975)
    fig.text(0.062, 0.930, sub, color=INK_2, fontsize=9.5, ha="left")
    foot = ("Measurements digitised from Hasan, Lin & Van Dresar (1991) "
            "NASA TM-103804, as supplied with Fernandes et al., "
            "Int. J. Heat Mass Transfer 256 (2026) 128067.")
    if pct < 99:
        foot += "   RUN IN PROGRESS - partial trace."
    fig.text(0.062, 0.014, foot, color=MUTED, fontsize=8, ha="left")
    fig.tight_layout(rect=(0.0, 0.030, 1.0, 0.912))
    return fig, t_end, pct


def report(runs, xt, xp, xT, duration):
    """The same comparison as the figure, as numbers."""
    xp0 = value_at_zero(xt, xp)
    for r in runs:
        t_end = r.t_end
        sp0 = value_at_zero(r.tp, r.sp)
        xp_end = at(xt, xp, t_end)
        dps, dpx = r.sp[-1] - sp0, xp_end - xp0
        print("\n  [%s]  window 0 -> %.1f s  (%.1f%% of target)"
              % (r.label, t_end, 100.0 * t_end / duration))
        print("  p_ullage  sim %8.3f kPa   exp %8.3f kPa   err %+7.3f kPa  (%+.2f%%)"
              % (r.sp[-1] / 1e3, xp_end / 1e3, (r.sp[-1] - xp_end) / 1e3,
                 100 * (r.sp[-1] - xp_end) / xp_end))
        if dpx != 0:
            print("  rise      sim %8.3f kPa   exp %8.3f kPa   err %+7.3f kPa"
                  "  (%+.1f%% of rise)"
                  % (dps / 1e3, dpx / 1e3, (dps - dpx) / 1e3,
                     100 * (dps - dpx) / dpx))
        print("  mean dp/dt  sim %7.4f   exp %7.4f Pa/s"
              % (dps / t_end, dpx / t_end))
        for name, h, _ in SENSORS:
            st_, sv_ = r.T[name]
            if not st_.size or name not in xT:
                continue
            e = at(xT[name][0], xT[name][1], t_end)
            print("  %-5s z=%+.3f m  sim %7.3f K   exp %7.3f K   err %+6.3f K"
                  % (name, h - B_SEMI, sv_[-1], e, sv_[-1] - e))
    # Divergence between the runs is the whole point of a paired figure.
    if len(runs) == 2:
        a_, b_ = runs
        t = min(a_.t_end, b_.t_end)
        d = at(a_.tp, a_.sp, t) - at(b_.tp, b_.sp, t)
        print("\n  [%s] - [%s] at t = %.0f s:  %+.1f Pa"
              % (a_.label, b_.label, t, d))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, "..", ".."))
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=repo, help="where the probe CSVs live")
    ap.add_argument("--data", default=os.path.join(here, "data"))
    ap.add_argument("--log", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--duration", type=float, default=14400.0)
    ap.add_argument("--window", type=float, default=600.0)
    ap.add_argument("--tag", action="append", default=None,
                    help="probe-file suffix (the case's XCAL_KSITE_TAG); "
                         "repeat to overlay runs")
    ap.add_argument("--label", action="append", default=None,
                    help="legend label for the matching --tag")
    ap.add_argument("--watch", type=float, default=0.0,
                    help="re-render every N seconds until interrupted")
    a = ap.parse_args()
    a.out = a.out or os.path.join(a.root, "ksite_Ki_schrage_validation_live.png")
    a.log = a.log or os.path.join(a.root, "ksite_Ki_run.log")
    a.stamp = None

    tags = a.tag if a.tag else [""]
    labels = list(a.label) if a.label else []
    labels += [(t.lstrip("_") or "XCALibre") for t in tags[len(labels):]]

    xt, xp = read_measured_pressure(
        os.path.join(a.data, "ksite_Ki_3.5Wm2_pressure.csv"))
    xT = read_measured_temps(
        os.path.join(a.data, "ksite_Ki_3.5Wm2_temperatures.csv"))

    while True:
        runs = [Run(a.root, t, labels[i], RUN_STYLES[i % len(RUN_STYLES)])
                for i, t in enumerate(tags)]
        missing = [r.tag or "(untagged)" for r in runs if not r.ok]
        runs = [r for r in runs if r.ok]
        if not runs:
            msg = "no simulated pressure samples yet - nothing to plot"
            if a.watch:
                print(msg + "; retrying in %.0f s" % a.watch)
                time.sleep(a.watch)
                continue
            sys.exit(msg)
        if missing:
            print("skipping (no samples yet): %s" % ", ".join(missing))
        if a.watch:
            a.stamp = time.strftime("%H:%M:%S")
        fig, t_end, pct = build_figure(a, runs, xt, xp, xT)
        fig.savefig(a.out, facecolor=PAGE)
        plt.close(fig)
        print("wrote %s  (%.1f%%, t = %.0f s)" % (a.out, pct, t_end))
        report(runs, xt, xp, xT, a.duration)
        if not a.watch:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
