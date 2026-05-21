import os
import numpy as np
import pandas as pd

from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

# =======================
# PATHS
# =======================

INPUT_SPLIT_CSV = r"C:\Users\poula\Desktop\quad redo\Bace 1\outputs\bace1_scaffold_split_ecfp4_2048.csv"

RF_TEST_CSV = r"C:\Users\poula\Desktop\quad redo\Bace 1\outputs\bace1_scaffold_rf_ensemble_uncertainty.csv"

RF_TRAIN_CSV = r"C:\Users\poula\Desktop\quad redo\Bace 1\outputs\bace1_scaffold_train_rf_ensemble_uncertainty.csv"

OUT_DIR = r"C:\Users\poula\Desktop\quad redo\Bace 1\outputs"

# =======================
# COLUMN NAMES
# =======================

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

def bitstring_to_array(bitstring: str):

    return np.fromiter(
        (
            1 if c == "1"
            else 0
            for c in bitstring
        ),
        dtype=np.int8
    )


def ensure_2048(
    bitstring: str,
    nbits=2048
) -> bool:

    return (
        isinstance(bitstring, str)
        and len(bitstring) == nbits
        and set(bitstring).issubset(
            {"0", "1"}
        )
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
    # LOAD FULL SPLIT
    # -------------------

    df = pd.read_csv(
        INPUT_SPLIT_CSV
    )

    if VALID_COL in df.columns:

        df = df[
            df[VALID_COL] == 1
        ].copy()

    df = df.dropna(
        subset=[
            Y_COL,
            FP_COL,
            SPLIT_COL
        ]
    ).copy()

    bad_fp = ~df[
        FP_COL
    ].apply(ensure_2048)

    if bad_fp.any():

        raise ValueError(
            "Invalid fingerprint detected"
        )

    # =======================
    # BUILD X/y
    # =======================

    X = np.vstack(
        df[FP_COL]
        .apply(bitstring_to_array)
        .to_numpy()
    )

    y = df[
        Y_COL
    ].to_numpy(dtype=float)

    train_mask = (
        df[SPLIT_COL] == "train"
    ).to_numpy()

    test_mask = (
        df[SPLIT_COL] == "test"
    ).to_numpy()

    X_train = X[train_mask]

    y_train = y[train_mask]

    X_test = X[test_mask]

    # =======================
    # SCALE
    # =======================

    scaler = StandardScaler(
        with_mean=True,
        with_std=True
    )

    X_train_s = scaler.fit_transform(
        X_train
    )

    X_test_s = scaler.transform(
        X_test
    )

    # =======================
    # TRAIN MLP
    # =======================

    print(
        "\nTraining scaffold MLP..."
    )

    mlp = MLPRegressor(
        **MLP_PARAMS
    )

    mlp.fit(
        X_train_s,
        y_train
    )

    # =======================
    # PREDICT
    # =======================

    print(
        "Predicting with scaffold MLP..."
    )

    y_test_mlp = mlp.predict(
        X_test_s
    )

    y_train_mlp = mlp.predict(
        X_train_s
    )

    # =======================
    # LOAD RF RESULTS
    # =======================

    rf_test = pd.read_csv(
        RF_TEST_CSV
    )

    rf_train = pd.read_csv(
        RF_TRAIN_CSV
    )

    if RF_MEAN_COL not in rf_test.columns:

        raise ValueError(
            f"Missing '{RF_MEAN_COL}' "
            "in RF TEST CSV"
        )

    if RF_MEAN_COL not in rf_train.columns:

        raise ValueError(
            f"Missing '{RF_MEAN_COL}' "
            "in RF TRAIN CSV"
        )

    # =======================
    # DISAGREEMENT
    # =======================

    rf_test_mean = rf_test[
        RF_MEAN_COL
    ].to_numpy(dtype=float)

    rf_train_mean = rf_train[
        RF_MEAN_COL
    ].to_numpy(dtype=float)

    if len(rf_test_mean) != len(y_test_mlp):

        raise ValueError(
            "Test length mismatch"
        )

    if len(rf_train_mean) != len(y_train_mlp):

        raise ValueError(
            "Train length mismatch"
        )

    test_disagreement = np.abs(
        rf_test_mean - y_test_mlp
    )

    train_disagreement = np.abs(
        rf_train_mean - y_train_mlp
    )

    # =======================
    # SAVE TEST
    # =======================

    test_out = rf_test.copy()

    test_out["mlp_pred"] = (
        y_test_mlp
    )

    test_out["disagreement"] = (
        test_disagreement
    )

    test_csv = os.path.join(
        OUT_DIR,
        "bace1_scaffold_test_with_disagreement.csv"
    )

    test_out.to_csv(
        test_csv,
        index=False
    )

    # =======================
    # SAVE TRAIN
    # =======================

    train_out = rf_train.copy()

    train_out["mlp_pred"] = (
        y_train_mlp
    )

    train_out["disagreement"] = (
        train_disagreement
    )

    train_csv = os.path.join(
        OUT_DIR,
        "bace1_scaffold_train_with_disagreement.csv"
    )

    train_out.to_csv(
        train_csv,
        index=False
    )

    # =======================
    # SUMMARY
    # =======================

    print(
        "\n✅ Scaffold disagreement computed"
    )

    print(
        "\nSaved TEST CSV:"
    )

    print(test_csv)

    print(
        "\nSaved TRAIN CSV:"
    )

    print(train_csv)

    print(
        "\nColumns added:"
    )

    print(
        "  mlp_pred"
    )

    print(
        "  disagreement"
    )


if __name__ == "__main__":

    main()