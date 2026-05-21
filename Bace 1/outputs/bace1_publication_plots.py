import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

# =========================
# PATHS
# =========================

OUT_DIR = r"C:\Users\poula\Desktop\quad redo\Bace 1\outputs"

RANDOM_QUAD = os.path.join(
    OUT_DIR,
    "bace1_test_with_QUAD.csv"
)

SCAFFOLD_QUAD = os.path.join(
    OUT_DIR,
    "bace1_scaffold_test_with_QUAD.csv"
)

RANDOM_ABLATION = os.path.join(
    OUT_DIR,
    "bace1_ablation_results.csv"
)

SCAFFOLD_ABLATION = os.path.join(
    OUT_DIR,
    "bace1_scaffold_ablation_results.csv"
)

RANDOM_ENRICH = os.path.join(
    OUT_DIR,
    "bace1_enrichment_results.csv"
)

# =========================
# LOAD DATA
# =========================

rand_df = pd.read_csv(
    RANDOM_QUAD
)

scaf_df = pd.read_csv(
    SCAFFOLD_QUAD
)

rand_ab = pd.read_csv(
    RANDOM_ABLATION
)

scaf_ab = pd.read_csv(
    SCAFFOLD_ABLATION
)

enrich_df = pd.read_csv(
    RANDOM_ENRICH
)

# =========================
# STYLE
# =========================

plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10
})

# =========================
# FIGURE 1
# Prediction scatter
# =========================

plt.figure(figsize=(6,6))

plt.scatter(
    rand_df["pIC50"],
    rand_df["rf_mean_pred"],
    s=18,
    alpha=0.5
)

lims = [
    min(
        rand_df["pIC50"].min(),
        rand_df["rf_mean_pred"].min()
    ),
    max(
        rand_df["pIC50"].max(),
        rand_df["rf_mean_pred"].max()
    )
]

plt.plot(
    lims,
    lims,
    linestyle="--"
)

plt.xlabel("Observed pIC50")

plt.ylabel("Predicted pIC50")

plt.title(
    "BACE1 Random Split:\nObserved vs Predicted Activity"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUT_DIR,
        "FIG1_bace1_prediction_scatter.png"
    ),
    dpi=600
)

plt.close()

# =========================
# FIGURE 2
# Reliability panels
# =========================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(10,10)
)

plots = [
    ("U_norm", "Uncertainty"),
    ("D_norm", "Disagreement"),
    ("AD_norm", "AD Risk"),
    ("QUAD", "QUAD")
]

for ax, (col, title) in zip(
    axes.flatten(),
    plots
):

    ax.scatter(
        rand_df["abs_error"],
        rand_df[col],
        s=14,
        alpha=0.45
    )

    ax.set_xlabel(
        "|Prediction Error|"
    )

    ax.set_ylabel(
        "Normalized Risk"
    )

    ax.set_title(title)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUT_DIR,
        "FIG2_bace1_reliability_panels.png"
    ),
    dpi=600
)

plt.close()

# =========================
# FIGURE 3
# Ablation comparison
# =========================

methods = rand_ab["method"]

x = np.arange(
    len(methods)
)

width = 0.35

plt.figure(figsize=(10,6))

plt.bar(
    x - width/2,
    rand_ab["pearson_r"],
    width=width,
    label="Random Split"
)

plt.bar(
    x + width/2,
    scaf_ab["pearson_r"],
    width=width,
    label="Scaffold Split"
)

plt.xticks(
    x,
    methods,
    rotation=25
)

plt.ylabel(
    "Pearson r"
)

plt.title(
    "BACE1 Reliability Ablation:\nRandom vs Scaffold Validation"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUT_DIR,
        "FIG3_bace1_ablation_comparison.png"
    ),
    dpi=600
)

plt.close()

# =========================
# FIGURE 4
# Enrichment
# =========================

plt.figure(figsize=(6,6))

plt.plot(
    enrich_df["top_fraction"] * 100,
    enrich_df["QUAD_mean_error"],
    marker="o",
    label="QUAD"
)

plt.plot(
    enrich_df["top_fraction"] * 100,
    enrich_df["UNC_mean_error"],
    marker="o",
    label="Uncertainty"
)

plt.xlabel(
    "Top-Risk Fraction (%)"
)

plt.ylabel(
    "Mean Absolute Error"
)

plt.title(
    "BACE1 Reliability Enrichment"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUT_DIR,
        "FIG4_bace1_enrichment.png"
    ),
    dpi=600
)

plt.close()

# =========================
# FIGURE 5
# Random vs Scaffold QUAD
# =========================

vals = [
    0.3033,
    0.0711
]

labels = [
    "Random",
    "Scaffold"
]

plt.figure(figsize=(5,5))

plt.bar(
    labels,
    vals
)

plt.ylabel(
    "Pearson r"
)

plt.title(
    "BACE1 QUAD Performance\nAcross Validation Regimes"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUT_DIR,
        "FIG5_bace1_quad_regimes.png"
    ),
    dpi=600
)

plt.close()

print(
    "\n✅ BACE1 publication figures generated"
)

print(
    "\nSaved in:"
)

print(OUT_DIR)