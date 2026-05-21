import os
import numpy as np
import pandas as pd

from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

# =======================
# PATHS
# =======================

INPUT_SPLIT_CSV = r"C:\Users\poula\Desktop\quad redo\gsk3b\outputs\gsk3b_frozen_split_ecfp4_2048.csv"

RF_TEST_CSV = r"C:\Users\poula\Desktop\quad redo\gsk3b\outputs\gsk3b_rf_ensemble_uncertainty.csv"

RF_TRAIN_CSV = r"C:\Users\poula\Desktop\quad redo\gsk3b\outputs\gsk3b_train_rf_ensemble_uncertainty.csv"

OUT_DIR = r"C:\Users\poula\Desktop\quad redo\gsk3b\outputs"

# Columns
Y_COL = "pIC50"

FP_COL = "ecfp4_2048"

SPLIT_COL = "split"

VALID_COL = "smiles_valid"

RF_MEAN_COL = "rf_mean_pred"

# =======================
# FIXED MLP SETTINGS
# =======================

MLP_PARAMS = dict(
    hidden_layer_sizes=(256, 128),
    activation="relu",
    solver="adam",
    alpha=1e-4,
    max_iter=500,
    random_state=123,
    early_stopping=True
)

# =======================
# HELPERS
# =======================

def bitstring_to_array(bitstring: str) -> np.ndarray:

    return np.fromiter(
        (1 if c == "1" else 0 for c in bitstring),
        dtype=np.int8
    )


def ensure_2048(bitstring: str, nbits=2048) -> bool:

    return (
        isinstance(bitstring, str)
        and len(bitstring) == nbits
        and set(bitstring).issubset({"0", "1"})
    )

# =======================
# MAIN
# =======================

def main():

    os.makedirs(OUT_DIR, exist_ok=True)

    # -------------------
    # LOAD DATA
    # -------------------

    df = pd.read_csv(INPUT_SPLIT_CSV)

    if VALID_COL in df.columns:

        df = df[df[VALID_COL] == 1].copy()

    df = df.dropna(
        subset=[Y_COL, FP_COL, SPLIT_COL]
    ).copy()

    bad_fp = ~df[FP_COL].apply(ensure_2048)

    if bad_fp.any():

        raise ValueError(
            "Invalid fingerprint detected"
        )

    # -------------------
    # BUILD X/y
    # -------------------

    X = np.vstack(
        df[FP_COL].apply(bitstring_to_array).to_numpy()
    )

    y = df[Y_COL].to_numpy(dtype=float)

    train_mask = (
        df[SPLIT_COL] == "train"
    ).to_numpy()

    test_mask = (
        df[SPLIT_COL] == "test"
    ).to_numpy()

    X_train = X[train_mask]

    y_train = y[train_mask]

    X_test = X[test_mask]

    # -------------------
    # SCALE
    # -------------------

    scaler = StandardScaler(
        with_mean=True,
        with_std=True
    )

    X_train_s = scaler.fit_transform(X_train)

    X_test_s = scaler.transform(X_test)

    # -------------------
    # TRAIN MLP
    # -------------------

    print(
        "Training fixed MLP "
        "for disagreement (GSK3β)..."
    )

    mlp = MLPRegressor(**MLP_PARAMS)

    mlp.fit(X_train_s, y_train)

    # -------------------
    # PREDICT
    # -------------------

    print("Predicting with MLP...")

    y_mlp_test = mlp.predict(X_test_s)

    y_mlp_train = mlp.predict(X_train_s)

    # -------------------
    # LOAD RF CSVs
    # -------------------

    rf_test = pd.read_csv(RF_TEST_CSV)

    rf_train = pd.read_csv(RF_TRAIN_CSV)

    # -------------------
    # RF PREDICTIONS
    # -------------------

    rf_mean_test = rf_test[
        RF_MEAN_COL
    ].to_numpy(dtype=float)

    rf_mean_train = rf_train[
        RF_MEAN_COL
    ].to_numpy(dtype=float)

    # -------------------
    # CHECK LENGTHS
    # -------------------

    if len(rf_mean_test) != len(y_mlp_test):

        raise ValueError(
            "Test length mismatch"
        )

    if len(rf_mean_train) != len(y_mlp_train):

        raise ValueError(
            "Train length mismatch"
        )

    # -------------------
    # DISAGREEMENT
    # -------------------

    disagreement_test = np.abs(
        rf_mean_test - y_mlp_test
    )

    disagreement_train = np.abs(
        rf_mean_train - y_mlp_train
    )

    # =======================
    # SAVE TEST OUTPUT
    # =======================

    test_out_df = rf_test.copy()

    test_out_df["mlp_pred"] = y_mlp_test

    test_out_df["disagreement"] = disagreement_test

    test_csv = os.path.join(
        OUT_DIR,
        "gsk3b_test_with_disagreement.csv"
    )

    test_out_df.to_csv(
        test_csv,
        index=False
    )

    # =======================
    # SAVE TRAIN OUTPUT
    # =======================

    train_out_df = rf_train.copy()

    train_out_df["mlp_pred"] = y_mlp_train

    train_out_df["disagreement"] = disagreement_train

    train_csv = os.path.join(
        OUT_DIR,
        "gsk3b_train_with_disagreement.csv"
    )

    train_out_df.to_csv(
        train_csv,
        index=False
    )

    # =======================
    # PRINT SUMMARY
    # =======================

    print(
        "\n✅ MLP disagreement "
        "computed for GSK3β"
    )

    print("\nSaved TEST CSV:")

    print(test_csv)

    print("\nSaved TRAIN CSV:")

    print(train_csv)

    print("\nColumns added:")

    print("  mlp_pred")

    print(
        "  disagreement = "
        "|rf_mean_pred - mlp_pred|"
    )


if __name__ == "__main__":

    main()