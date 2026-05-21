import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =======================
# PATHS
# =======================

TEST_CSV = r"C:\Users\poula\Desktop\quad redo\Bace 1\outputs\bace1_test_with_ad_risk.csv"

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

        train_norm = np.zeros_like(train_values)

        test_norm = np.zeros_like(test_values)

    else:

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

    test_df = pd.read_csv(TEST_CSV)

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

    for col in required_cols:

        if col not in test_df.columns:

            raise ValueError(
                f"Missing column '{col}' "
                f"in TEST CSV"
            )

    for col in [UNC_COL, DIS_COL, AD_COL]:

        if col not in train_df.columns:

            raise ValueError(
                f"Missing column '{col}' "
                f"in TRAIN CSV"
            )

    train_df = train_df.dropna(
        subset=[UNC_COL, DIS_COL, AD_COL]
    ).copy()

    test_df = test_df.dropna(
        subset=required_cols
    ).copy()

    # -------------------
    # ABSOLUTE ERROR
    # -------------------

    test_df["abs_error"] = np.abs(
        test_df[PRED_COL] - test_df[Y_COL]
    )

    # =======================
    # TRAINING-ONLY NORMALIZATION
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
    # QUAD SCORE
    # =======================

    test_df["QUAD"] = (
        test_df["U_norm"] +
        test_df["D_norm"] +
        test_df["AD_norm"]
    ) / 3.0

    # =======================
    # CORRELATIONS
    # =======================

    x = test_df["QUAD"].to_numpy()

    y = test_df["abs_error"].to_numpy()

    pr = pearson_r(x, y)

    sr = spearman_rho(x, y)

    # =======================
    # SAVE CSV
    # =======================

    out_csv = os.path.join(
        OUT_DIR,
        "bace1_test_with_QUAD.csv"
    )

    test_df.to_csv(
        out_csv,
        index=False
    )

    # =======================
    # PLOT 1
    # =======================

    plt.figure(figsize=(6, 6))

    plt.scatter(
        x,
        y,
        alpha=0.7
    )

    plt.xlabel("QUAD score")

    plt.ylabel("|Prediction error|")

    plt.title(
        f"BACE1: |error| vs QUAD\n"
        f"Pearson r = {pr:.3f}, "
        f"Spearman ρ = {sr:.3f}"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUT_DIR,
            "A_bace1_error_vs_QUAD.png"
        ),
        dpi=300
    )

    plt.close()

    # =======================
    # PLOT 2
    # =======================

    plt.figure(figsize=(6, 6))

    plt.scatter(
        test_df["U_norm"],
        y,
        alpha=0.5,
        label="Uncertainty"
    )

    plt.scatter(
        test_df["D_norm"],
        y,
        alpha=0.5,
        label="Disagreement"
    )

    plt.scatter(
        test_df["AD_norm"],
        y,
        alpha=0.5,
        label="AD risk"
    )

    plt.scatter(
        test_df["QUAD"],
        y,
        alpha=0.8,
        label="QUAD"
    )

    plt.xlabel("Normalized risk value")

    plt.ylabel("|Prediction error|")

    plt.legend()

    plt.title(
        "BACE1: Error vs risk components"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUT_DIR,
            "B_bace1_error_vs_components.png"
        ),
        dpi=300
    )

    plt.close()

    # =======================
    # PLOT 3
    # =======================

    plt.figure(figsize=(6, 6))

    plt.hist(
        test_df["QUAD"],
        bins=30
    )

    plt.xlabel("QUAD score")

    plt.ylabel("Count")

    plt.title(
        "BACE1: QUAD distribution"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUT_DIR,
            "C_bace1_QUAD_distribution.png"
        ),
        dpi=300
    )

    plt.close()

    # =======================
    # PRINT SUMMARY
    # =======================

    print("\n✅ QUAD computed for BACE1")

    print("\nSaved CSV:")

    print(out_csv)

    print(
        f"\nPearson r "
        f"(QUAD vs error): {pr:.4f}"
    )

    print(
        f"Spearman ρ "
        f"(QUAD vs error): {sr:.4f}"
    )


if __name__ == "__main__":

    main()