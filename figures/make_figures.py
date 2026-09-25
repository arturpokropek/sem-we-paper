# Paper guide: Figures 1-5 and Appendix C calibration graphic
# Purpose: Render framework and coefficient/stability graphics using Matplotlib.
# Inputs / outputs: Writes five PNG/PDF pairs beside this script; dense grid is read from study4_simulations/.

# -*- coding: utf-8 -*-
"""Figures for the SEM-WE manuscript.

Coefficient and stability panels use literal values from these result tables:
- Study 1 headline: manuscript Table 2 (study1_synthetic/cache/sem_model_comparison.csv)
- Study 2a: ../study4_simulations/sim2a_extended_results.csv
- Study 4 (Twitter): ../twitter_analysis/r_ladder_results.csv
The effective-N panel reads the dense simulation grid directly.
Colors: Okabe-Ito blue/vermillion pair.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, Ellipse, FancyBboxPatch
import numpy as np
import os

OUT = os.path.dirname(os.path.abspath(__file__))

BLUE = "#0072B2"      # b_pe (environment path)
VERM = "#D55E00"      # b_am (migration path)
INK = "#333333"
MUTED = "#8a8a8a"
GRID = "#dddddd"

plt.rcParams.update({
    "font.size": 8.5,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.linewidth": 0.8,
    "font.family": "DejaVu Sans",
})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300,
                    bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ----------------------------------------------------------------------
# Figure 1: framework schematic + structural model with Study 1 estimates
# ----------------------------------------------------------------------
fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.2, 3.0),
                               gridspec_kw={"width_ratios": [1.05, 1.0]})

# Panel (a): pipeline
axa.set_xlim(0, 10); axa.set_ylim(0, 10); axa.axis("off")
steps = [
    "Corpus of documents",
    "Join multi-word phrases;\ntrain word2vec (skip-gram, d = 100)",
    "Indicator embeddings\nE  (m × d)",
    "Centered cosine matrix S\n(= Pearson correlation matrix)",
    "SEM in lavaan: loadings, fit,\nstructural paths among latents",
]
y = 9.35
H, GAP = 1.25, 0.50
for i, s in enumerate(steps):
    box = FancyBboxPatch((0.7, y - H), 8.6, H,
                         boxstyle="round,pad=0.10",
                         fc="#f2f2f0", ec=MUTED, lw=0.8)
    axa.add_patch(box)
    axa.text(5.0, y - H / 2, s, ha="center", va="center", fontsize=7.4)
    if i < len(steps) - 1:
        axa.annotate("", xy=(5.0, y - H - GAP + 0.06),
                     xytext=(5.0, y - H - 0.06),
                     arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0))
    y -= H + GAP
axa.text(0.2, 9.85, "(a)  From text to a fitted model", fontsize=9,
         fontweight="bold", ha="left")
axa.text(5.0, 0.45, "No document is ever scored.", ha="center",
         fontsize=7.4, style="italic", color=MUTED)

# Panel (b): structural model, Study 1 estimates (satisfactory threshold)
axb.set_xlim(0, 10); axb.set_ylim(0, 10); axb.axis("off")
axb.text(0.2, 9.85, "(b)  Structural model (Study 1 estimates)", fontsize=9,
         fontweight="bold", ha="left")


def latent(ax, x, yc, label, sub):
    e = Ellipse((x, yc), 2.9, 1.9, fc="white", ec=INK, lw=1.1)
    ax.add_patch(e)
    ax.text(x, yc + 0.22, label, ha="center", va="center", fontsize=8.6,
            fontweight="bold")
    ax.text(x, yc - 0.40, sub, ha="center", va="center", fontsize=6.2,
            color=MUTED)


def indstack(ax, x, yc, n_label):
    for k in range(3):
        r = mpatches.Rectangle((x - 0.5, yc - 0.72 + k * 0.52), 1.0, 0.40,
                               fc="#f2f2f0", ec=MUTED, lw=0.7)
        ax.add_patch(r)
    ax.text(x, yc - 1.30, n_label, ha="center", fontsize=6.2, color=MUTED)


latent(axb, 2.6, 7.6, "PE", "environment")
latent(axb, 2.6, 3.0, "AM", "migration")
latent(axb, 7.5, 5.3, "TV", "vaccines")

indstack(axb, 0.62, 7.6, "15 ind.")
indstack(axb, 0.62, 3.0, "13 ind.")
indstack(axb, 9.48, 5.3, "12 ind.")
axb.plot([1.12, 2.6 - 1.45], [7.6, 7.6], color=MUTED, lw=0.7)
axb.plot([1.12, 2.6 - 1.45], [3.0, 3.0], color=MUTED, lw=0.7)
axb.plot([7.5 + 1.45, 8.98], [5.3, 5.3], color=MUTED, lw=0.7)

a1 = FancyArrowPatch((4.1, 7.25), (6.05, 5.75), arrowstyle="-|>",
                     mutation_scale=12, color=BLUE, lw=1.6)
a2 = FancyArrowPatch((4.1, 3.35), (6.05, 4.85), arrowstyle="-|>",
                     mutation_scale=12, color=VERM, lw=1.6)
axb.add_patch(a1); axb.add_patch(a2)
axb.text(5.25, 7.05, "β = .142", fontsize=8, color=BLUE, ha="center")
axb.text(5.25, 3.55, "β = .279", fontsize=8, color=VERM, ha="center")
cov = FancyArrowPatch((2.6, 6.6), (2.6, 4.0), arrowstyle="<|-|>",
                      mutation_scale=10, color=MUTED, lw=1.1,
                      connectionstyle="arc3,rad=0.5")
axb.add_patch(cov)
axb.text(3.85, 5.3, "r = .313", fontsize=7.4, color=MUTED, ha="center")
axb.text(7.5, 3.85, "R² = .122", fontsize=7.4, color=MUTED, ha="center")
save(fig, "fig1_framework")

# ----------------------------------------------------------------------
# Figure 2: Study 1 coefficient dot plot (Table 2 values)
# ----------------------------------------------------------------------
rows = [  # label, b_pe, b_am, is_benchmark
    ("Benchmark: external survey (N = 1,736)", 0.179, 0.327, True),
    ("Benchmark: persona attitudes, pooled",   0.183, 0.302, True),
    ("M1  Dictionary stance count",           -0.015, -0.000, False),
    ("M2  Centroid, pro-only",                -0.551, -0.339, False),
    ("M3  Centroid, stance contrast",          0.315,  0.352, False),
    ("M4  LLM annotation, local",              0.157,  0.372, False),
    ("M5  LLM annotation, frontier",           0.147,  0.382, False),
    ("M6  SEM-WE (proposed)",                  0.142,  0.279, False),
]
labels = [r[0] for r in rows][::-1]
pe = np.array([r[1] for r in rows])[::-1]
am = np.array([r[2] for r in rows])[::-1]
bench = np.array([r[3] for r in rows])[::-1]
ypos = np.arange(len(rows))

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax, vals, col, ref, ttl in [
        (axes[0], pe, BLUE, 0.183, "Environment path  (b_pe)"),
        (axes[1], am, VERM, 0.302, "Migration path  (b_am)")]:
    ax.axvline(0, color=GRID, lw=0.9, zorder=0)
    ax.axvline(ref, color=MUTED, lw=1.0, ls="--", zorder=0)
    for i in range(len(vals)):
        if bench[i]:
            ax.plot(vals[i], ypos[i], marker="D", ms=6, mfc="white",
                    mec=INK, mew=1.2, ls="none", zorder=3)
        else:
            big = labels[i].startswith("M6")
            ax.plot(vals[i], ypos[i], marker="o",
                    ms=7.5 if big else 6, mfc=col if big else "white",
                    mec=col, mew=1.4, ls="none", zorder=3)
    ax.set_xlim(-0.65, 0.5)
    ax.set_title(ttl, fontsize=8.8)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_yticks(ypos)
axes[0].set_yticklabels(labels, fontsize=7.6)
fig.suptitle("")
fig.tight_layout()
save(fig, "fig2_study1_coefficients")

# ----------------------------------------------------------------------
# Figure 3: Study 2a stability (sim2a_extended_results.csv values)
# ----------------------------------------------------------------------
n = np.array([125, 250, 500, 1000, 2000, 4000, 8400])
pe_m = np.array([0.337, 0.317, 0.203, 0.216, 0.229, 0.203, 0.160])
pe_s = np.array([1.630, 1.318, 0.301, 0.108, 0.077, 0.048, 0.022])
am_m = np.array([0.653, 0.480, 0.395, 0.335, 0.300, 0.280, 0.263])
am_s = np.array([1.629, 1.317, 0.284, 0.095, 0.069, 0.047, 0.028])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
off = 1.06
ax1.errorbar(n / off, pe_m, yerr=pe_s, fmt="o-", ms=4.5, lw=1.4,
             color=BLUE, capsize=2.5, label="b_pe (environment)")
ax1.errorbar(n * off, am_m, yerr=am_s, fmt="s-", ms=4.5, lw=1.4,
             color=VERM, capsize=2.5, label="b_am (migration)")
ax1.set_xscale("log")
ax1.set_ylim(-1.05, 1.6)
ax1.axhline(0, color=GRID, lw=0.9)
ax1.set_xlabel("Corpus size (documents, log scale)")
ax1.set_ylabel("Standardized path (mean ± SD)")
ax1.set_title("(a)  Recovery across retrains", fontsize=8.8)
ax1.legend(frameon=False, fontsize=7.4, loc="upper right")

ax2.plot(n, pe_s, "o-", ms=4.5, lw=1.4, color=BLUE, label="SD of b_pe")
ax2.plot(n, am_s, "s-", ms=4.5, lw=1.4, color=VERM, label="SD of b_am")
ax2.set_xscale("log"); ax2.set_yscale("log")
ax2.set_xlabel("Corpus size (documents, log scale)")
ax2.set_ylabel("Run-to-run SD (log scale)")
ax2.set_title("(b)  Instability shrinks with corpus size", fontsize=8.8)
ax2.legend(frameon=False, fontsize=7.4)
for ax in (ax1, ax2):
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.tight_layout()
save(fig, "fig3_study2a_stability")

# ----------------------------------------------------------------------
# Figure 4: Study 4 (Twitter) coefficient dot plot (r_ladder_results.csv)
# ----------------------------------------------------------------------
rows4 = [
    ("M0  Human gold, polychoric (WLSMV)", 0.500, 0.363, True),
    ("M0  Human gold, net-stance (FIML)",  0.469, 0.256, True),
    ("M6  SEM-WE (no labels)",             0.384, 0.166, False),
    ("BERT supervised, polychoric",        0.274, 0.217, False),
    ("BERT supervised, net-stance",        0.265, 0.148, False),
    ("M4  LLM local, polychoric",          0.233, 0.322, False),
    ("M4  LLM local, net-stance",          0.247, 0.294, False),
    ("M3  Centroid, stance contrast",      0.139, 0.356, False),
    ("M2  Centroid, pro-only",             0.209, 0.008, False),
    ("M1  Dictionary stance count",       -0.016, -0.012, False),
]
labels4 = [r[0] for r in rows4][::-1]
pe4 = np.array([r[1] for r in rows4])[::-1]
am4 = np.array([r[2] for r in rows4])[::-1]
bench4 = np.array([r[3] for r in rows4])[::-1]
y4 = np.arange(len(rows4))

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
for ax, vals, col, ref, ttl in [
        (axes[0], pe4, BLUE, 0.500, "Environment path  (b_pe)"),
        (axes[1], am4, VERM, 0.363, "Migration path  (b_am)")]:
    ax.axvline(0, color=GRID, lw=0.9, zorder=0)
    ax.axvline(ref, color=MUTED, lw=1.0, ls="--", zorder=0)
    for i in range(len(vals)):
        if bench4[i]:
            ax.plot(vals[i], y4[i], marker="D", ms=6, mfc="white",
                    mec=INK, mew=1.2, ls="none", zorder=3)
        else:
            big = labels4[i].startswith("M6")
            ax.plot(vals[i], y4[i], marker="o",
                    ms=7.5 if big else 6, mfc=col if big else "white",
                    mec=col, mew=1.4, ls="none", zorder=3)
    ax.set_xlim(-0.12, 0.62)
    ax.set_title(ttl, fontsize=8.8)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_yticks(y4)
axes[0].set_yticklabels(labels4, fontsize=7.6)
fig.tight_layout()
save(fig, "fig4_twitter_coefficients")

# ----------------------------------------------------------------------
# Figure C1 (appendix): closed-form N_eff approximation vs back-solved values
# Data: dense Monte Carlo grid, 30 (n_docs, d) cells x 2 paths = 60 points
# Source: study4_simulations/sim_effectiveN_dense_results.csv
# ----------------------------------------------------------------------
import csv
DENSE = os.path.join(OUT, "..", "study4_simulations", "sim_effectiveN_dense_results.csv")
try:
    rows = list(csv.DictReader(open(DENSE)))
    nn = np.array([float(r["n_docs"]) for r in rows] * 2)
    dd = np.array([float(r["d"]) for r in rows] * 2)
    obs = np.array([float(r["Neff_pe"]) for r in rows]
                   + [float(r["Neff_am"]) for r in rows])
    # Manuscript working approximation: divisor 3000, capped at document count.
    pred = np.minimum(nn, nn * np.sqrt(nn * dd) / 3000.0)

    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    dvals = sorted(set(dd))
    markers = {25: "o", 50: "s", 100: "D", 200: "^", 300: "v"}
    for dv in dvals:
        m = dd == dv
        ax.plot(pred[m], obs[m], markers.get(dv, "o"), ms=5,
                mfc="none", mec=BLUE, mew=1.2, ls="none",
                label=f"d = {int(dv)}")
    lims = [8, 20000]
    ax.plot(lims, lims, color=MUTED, lw=1.0, ls="--", zorder=0)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel(r"Predicted  $N_{\rm eff} = n\sqrt{nd}\,/\,3000$")
    ax.set_ylabel("Back-solved $N_{\\rm eff}$ (Monte Carlo)")
    ax.legend(frameon=False, fontsize=7.4, loc="upper left")
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    save(fig, "fig5_neff_formula")
except FileNotFoundError:
    print("dense grid CSV not found; skipping fig5")

print("all figures done")
