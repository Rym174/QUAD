import os
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor

# =======================
# PATHS
# =======================

INPUT_SPLIT_CSV = r"C:\Users\poula\Desktop\quad redo\Bace 1\outputs\bace1_scaffold_split_ecfp4_2048.csv"

OUT_DIR = r"C:\Users\poula\Desktop\quad redo\Bace 1\outputs"

# =======================
# COLUMN NAMES
# =======================

Y_COL = "pIC50"

FP_COL = "ecfp4_2048"

SPLIT_COL = "split"

VALID_COL = "smiles_valid"

# =======================
# RF ENSEMBLE SETTINGS
# =======================

N_ENSEMBLE = 40

BASE_RF_SEED = 1000

RF_PARAMS = dict(
    n_estimators=500,
    n_jobs=-1,
    bootstrap=True,
    max_features=1.0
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
    # LOAD DATA
    # -------------------

    df = pd.read_csv(
        INPUT_SPLIT_CSV
    )

    print(
        "Loaded:",
        INPUT_SPLIT_CSV
    )

    print(
        "Rows:",
        len(df)
    )

    # -------------------
    # VALIDITY FILTER
    # -------------------

    if VALID_COL in df.columns:

        df = df[
            df[VALID_COL] == 1
        ].copy()

    # -------------------
    # BASIC CHECKS
    # -------------------

    for col in [
        Y_COL,
        FP_COL,
        SPLIT_COL
    ]:

        if col not in df.columns:

            raise ValueError(
                f"Missing column '{col}'"
            )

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

    print(
        "\nTrain size:",
        X_train.shape[0]
    )

    print(
        "Test size:",
        X_test.shape[0]
    )

    # =======================
    # RF ENSEMBLE
    # =======================

    all_test_preds = []

    all_train_preds = []

    print(
        f"\nTraining RF ensemble "
        f"(n={N_ENSEMBLE})..."
    )

    for i in range(N_ENSEMBLE):

        seed = BASE_RF_SEED + i

        rf = RandomForestRegressor(
            random_state=seed,
            **RF_PARAMS
        )

        print(
            f"  RF {i+1}/{N_ENSEMBLE} "
            f"(seed={seed})"
        )

        rf.fit(
            X_train,
            y_train
        )

        test_preds = rf.predict(
            X_test
        )

        train_preds = rf.predict(
            X_train
        )

        all_test_preds.append(
            test_preds
        )

        all_train_preds.append(
            train_preds
        )

    # =======================
    # STACK PREDICTIONS
    # =======================

    test_preds_array = np.vstack(
        all_test_preds
    )

    train_preds_array = np.vstack(
        all_train_preds
    )

    # =======================
    # MEAN + UNCERTAINTY
    # =======================

    test_mean_pred = (
        test_preds_array.mean(axis=0)
    )

    test_std_pred = (
        test_preds_array.std(
            axis=0,
            ddof=1
        )
    )

    train_mean_pred = (
        train_preds_array.mean(axis=0)
    )

    train_std_pred = (
        train_preds_array.std(
            axis=0,
            ddof=1
        )
    )

    # =======================
    # SAVE TEST
    # =======================

    test_df = df.loc[
        test_mask
    ].copy()

    test_df["rf_mean_pred"] = (
        test_mean_pred
    )

    test_df["rf_uncertainty"] = (
        test_std_pred
    )

    test_csv = os.path.join(
        OUT_DIR,
        "bace1_scaffold_rf_ensemble_uncertainty.csv"
    )

    test_df.to_csv(
        test_csv,
        index=False
    )

    # =======================
    # SAVE TRAIN
    # =======================

    train_df = df.loc[
        train_mask
    ].copy()

    train_df["rf_mean_pred"] = (
        train_mean_pred
    )

    train_df["rf_uncertainty"] = (
        train_std_pred
    )

    train_csv = os.path.join(
        OUT_DIR,
        "bace1_scaffold_train_rf_ensemble_uncertainty.csv"
    )

    train_df.to_csv(
        train_csv,
        index=False
    )

    # =======================
    # SUMMARY
    # =======================

    print(
        "\n✅ Scaffold RF ensemble completed"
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
        "  rf_mean_pred"
    )

    print(
        "  rf_uncertainty "
        "(sample SD, ddof=1)"
    )


if __name__ == "__main__":

    main()