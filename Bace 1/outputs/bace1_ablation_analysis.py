import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =======================
# PATHS
# =======================

INPUT_CSV = r"C:\Users\poula\Desktop\quad redo\Bace 1\outputs\bace1_test_with_ad_risk.csv"

TRAIN_CSV = r"C:\Users\poula\Desktop\quad redo\Bace 1\outputs\bace1_train_with_ad_risk.csv"

OUT_DIR = r"C:\Users\poula\Desktop\quad redo\Bace 1\outputs"

# =======================
# COLUMN NAMES
# =======================

Y_COL = "pIC50"

PRED_COL = "rf_mean_pred"

UNC_COL = "rf_uncertainty"

DIS_COL = "disagreement"

AD_COL = "ad_risk"

# =======================
# HELPERS
# =======================

def normalize_using_train(train_values, test_values):

    train_values = np.asarray(
        train_values,
        dtype=float
    )

    test_values = np.asarray(
        test_values,
        dtype=float
    )

    train_min = np.min(train_values)

    train_max = np.max(train_values)

    denom = train_max - train_min

    if denom < 1e-12:

        return (
            np.zeros_like(train_values),
            np.zeros_like(test_values)
        )

    train_norm = (
        train_values - train_min
    ) / denom

    test_norm = (
        test_values - train_min
    ) / denom

    return train_norm, test_norm


def pearson_r(x, y):

    x = np.asarray(x, dtype=float)

    y = np.asarray(y, dtype=float)

    x = x - np.mean(x)

    y = y - np.mean(y)

    denom = (
        np.sqrt(np.sum(x**2)) *
        np.sqrt(np.sum(y**2))
    )

    if denom < 1e-12:

        return np.nan

    return float(np.sum(x * y) / denom)


def rankdata(a):

    a = np.asarray(a)

    order = np.argsort(a, kind="mergesort")

    ranks = np.empty_like(order, dtype=float)

    ranks[order] = np.arange(1, len(a)+1)

    sorted_a = a[order]

    i = 0

    while i < len(a):

        j = i

        while (
            j + 1 < len(a)
            and sorted_a[j + 1] == sorted_a[i]
        ):
            j += 1

        if j > i:

            ranks[order[i:j+1]] = (
                i + j + 2
            ) / 2

        i = j + 1

    return ranks


def spearman_rho(x, y):

    return pearson_r(
        rankdata(x),
        rankdata(y)
    )

# =======================
# MAIN
# =======================

def main():

    os.makedirs(
        OUT_DIR,
        exist_ok=True
    )

    # -------------------
    # LOAD DATA
    # -------------------

    train_df = pd.read_csv(TRAIN_CSV)

    test_df = pd.read_csv(INPUT_CSV)

    # -------------------
    # CLEAN DATA
    # -------------------

    required_cols = [
        Y_COL,
        PRED_COL,
        UNC_COL,
        DIS_COL,
        AD_COL
    ]

    test_df = test_df.dropna(
        subset=required_cols
    ).copy()

    train_df = train_df.dropna(
        subset=[UNC_COL, DIS_COL, AD_COL]
    ).copy()

    # -------------------
    # ABSOLUTE ERROR
    # -------------------

    test_df["abs_error"] = np.abs(
        test_df[PRED_COL] - test_df[Y_COL]
    )

    # =======================
    # NORMALIZATION
    # =======================

    _, test_df["U_norm"] = normalize_using_train(
        train_df[UNC_COL],
        test_df[UNC_COL]
    )

    _, test_df["D_norm"] = normalize_using_train(
        train_df[DIS_COL],
        test_df[DIS_COL]
    )

    _, test_df["AD_norm"] = normalize_using_train(
        train_df[AD_COL],
        test_df[AD_COL]
    )

    # =======================
    # RISK COMBINATIONS
    # =======================

    test_df["UNC_ONLY"] = (
        test_df["U_norm"]
    )

    test_df["DIS_ONLY"] = (
        test_df["D_norm"]
    )

    test_df["AD_ONLY"] = (
        test_df["AD_norm"]
    )

    test_df["UNC_DIS"] = (
        test_df["U_norm"] +
        test_df["D_norm"]
    ) / 2.0

    test_df["UNC_AD"] = (
        test_df["U_norm"] +
        test_df["AD_norm"]
    ) / 2.0

    test_df["DIS_AD"] = (
        test_df["D_norm"] +
        test_df["AD_norm"]
    ) / 2.0

    test_df["QUAD"] = (
        test_df["U_norm"] +
        test_df["D_norm"] +
        test_df["AD_norm"]
    ) / 3.0

    # =======================
    # CORRELATIONS
    # =======================

    methods = [
        "UNC_ONLY",
        "DIS_ONLY",
        "AD_ONLY",
        "UNC_DIS",
        "UNC_AD",
        "DIS_AD",
        "QUAD"
    ]

    results = []

    y = test_df["abs_error"].to_numpy()

    print("\n========== ABLATION RESULTS ==========\n")

    for method in methods:

        x = test_df[method].to_numpy()

        pr = pearson_r(x, y)

        sr = spearman_rho(x, y)

        results.append({
            "method": method,
            "pearson_r": pr,
            "spearman_rho": sr
        })

        print(
            f"{method:10s} | "
            f"Pearson r = {pr:.4f} | "
            f"Spearman ρ = {sr:.4f}"
        )

    # =======================
    # SAVE RESULTS CSV
    # =======================

    results_df = pd.DataFrame(results)

    results_csv = os.path.join(
        OUT_DIR,
        "bace1_ablation_results.csv"
    )

    results_df.to_csv(
        results_csv,
        index=False
    )

    # =======================
    # BAR PLOT
    # =======================

    plt.figure(figsize=(9, 6))

    plt.bar(
        results_df["method"],
        results_df["pearson_r"]
    )

    plt.ylabel("Pearson correlation")

    plt.xlabel("Risk formulation")

    plt.title(
        "BACE1 Ablation Analysis"
    )

    plt.xticks(rotation=30)

    plt.tight_layout()

    plot_path = os.path.join(
        OUT_DIR,
        "bace1_ablation_barplot.png"
    )

    plt.savefig(
        plot_path,
        dpi=300
    )

    plt.close()

    # =======================
    # SUMMARY
    # =======================

    print("\n✅ Ablation analysis completed")

    print("\nSaved CSV:")

    print(results_csv)

    print("\nSaved plot:")

    print(plot_path)


if __name__ == "__main__":

    main()