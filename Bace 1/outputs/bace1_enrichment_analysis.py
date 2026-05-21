import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =======================
# PATHS
# =======================

TEST_CSV = r"C:\Users\poula\Desktop\quad redo\Bace 1\outputs\bace1_test_with_QUAD.csv"

OUT_DIR = r"C:\Users\poula\Desktop\quad redo\Bace 1\outputs"

# =======================
# COLUMN NAMES
# =======================

Y_COL = "pIC50"

PRED_COL = "rf_mean_pred"

QUAD_COL = "QUAD"

UNC_COL = "U_norm"

# =======================
# SETTINGS
# =======================

TOP_FRACTIONS = [
    0.05,
    0.10,
    0.20,
    0.30,
    0.40,
    0.50
]

# =======================
# HELPERS
# =======================

def mean_top_error(df, risk_col, frac):

    n_total = len(df)

    n_top = max(1, int(frac * n_total))

    ranked = df.sort_values(
        risk_col,
        ascending=False
    )

    top_df = ranked.iloc[:n_top]

    return float(
        top_df["abs_error"].mean()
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

    df = pd.read_csv(TEST_CSV)

    required_cols = [
        Y_COL,
        PRED_COL,
        QUAD_COL,
        UNC_COL
    ]

    for col in required_cols:

        if col not in df.columns:

            raise ValueError(
                f"Missing column '{col}'"
            )

    df = df.dropna(
        subset=required_cols
    ).copy()

    # -------------------
    # ABSOLUTE ERROR
    # -------------------

    df["abs_error"] = np.abs(
        df[PRED_COL] - df[Y_COL]
    )

    # =======================
    # ENRICHMENT ANALYSIS
    # =======================

    results = []

    print(
        "\n========== ENRICHMENT ANALYSIS ==========\n"
    )

    for frac in TOP_FRACTIONS:

        quad_error = mean_top_error(
            df,
            QUAD_COL,
            frac
        )

        unc_error = mean_top_error(
            df,
            UNC_COL,
            frac
        )

        results.append({
            "top_fraction": frac,
            "QUAD_mean_error": quad_error,
            "UNC_mean_error": unc_error
        })

        print(
            f"Top {int(frac*100):2d}% | "
            f"QUAD error = {quad_error:.4f} | "
            f"UNC error = {unc_error:.4f}"
        )

    # =======================
    # SAVE RESULTS CSV
    # =======================

    results_df = pd.DataFrame(results)

    results_csv = os.path.join(
        OUT_DIR,
        "bace1_enrichment_results.csv"
    )

    results_df.to_csv(
        results_csv,
        index=False
    )

    # =======================
    # PLOT
    # =======================

    plt.figure(figsize=(7, 6))

    plt.plot(
        results_df["top_fraction"] * 100,
        results_df["QUAD_mean_error"],
        marker="o",
        label="QUAD"
    )

    plt.plot(
        results_df["top_fraction"] * 100,
        results_df["UNC_mean_error"],
        marker="o",
        label="Uncertainty only"
    )

    plt.xlabel(
        "Top-risk fraction selected (%)"
    )

    plt.ylabel(
        "Mean absolute prediction error"
    )

    plt.title(
        "BACE1 Enrichment Analysis"
    )

    plt.legend()

    plt.tight_layout()

    plot_path = os.path.join(
        OUT_DIR,
        "bace1_enrichment_plot.png"
    )

    plt.savefig(
        plot_path,
        dpi=300
    )

    plt.close()

    # =======================
    # SUMMARY
    # =======================

    print(
        "\n✅ Enrichment analysis completed"
    )

    print("\nSaved CSV:")

    print(results_csv)

    print("\nSaved plot:")

    print(plot_path)


if __name__ == "__main__":

    main()