import os
import numpy as np
import pandas as pd

from rdkit import DataStructs

# =======================
# PATHS
# =======================

SPLIT_CSV = r"C:\Users\poula\Desktop\quad redo\Bace 1\outputs\bace1_scaffold_split_ecfp4_2048.csv"

TEST_WITH_DISAGREE_CSV = r"C:\Users\poula\Desktop\quad redo\Bace 1\outputs\bace1_scaffold_test_with_disagreement.csv"

TRAIN_WITH_DISAGREE_CSV = r"C:\Users\poula\Desktop\quad redo\Bace 1\outputs\bace1_scaffold_train_with_disagreement.csv"

OUT_DIR = r"C:\Users\poula\Desktop\quad redo\Bace 1\outputs"

# =======================
# COLUMN NAMES
# =======================

SMILES_COL = "smiles"

FP_COL = "ecfp4_2048"

SPLIT_COL = "split"

VALID_COL = "smiles_valid"

# =======================
# HELPERS
# =======================

def bitstring_to_bv(bitstring: str):

    return DataStructs.CreateFromBitString(
        bitstring
    )


def ensure_2048(
    bitstring: str,
    nbits=2048
):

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
    # LOAD SPLIT
    # -------------------

    df = pd.read_csv(
        SPLIT_CSV
    )

    if VALID_COL in df.columns:

        df = df[
            df[VALID_COL] == 1
        ].copy()

    for col in [
        SMILES_COL,
        FP_COL,
        SPLIT_COL
    ]:

        if col not in df.columns:

            raise ValueError(
                f"Missing column '{col}'"
            )

    df = df.dropna(
        subset=[
            SMILES_COL,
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
    # SPLIT
    # =======================

    train_df = df[
        df[SPLIT_COL] == "train"
    ].copy()

    test_df = df[
        df[SPLIT_COL] == "test"
    ].copy()

    print(
        "\nTrain rows:",
        len(train_df)
    )

    print(
        "Test rows:",
        len(test_df)
    )

    # =======================
    # TRAIN FINGERPRINTS
    # =======================

    print(
        "\nConverting train fingerprints..."
    )

    train_fps = [
        bitstring_to_bv(s)
        for s in train_df[
            FP_COL
        ].tolist()
    ]

    # =======================
    # TEST AD RISK
    # =======================

    test_out = pd.read_csv(
        TEST_WITH_DISAGREE_CSV
    )

    test_fp_table = test_df[
        [SMILES_COL, FP_COL]
    ].copy()

    test_merged = test_out.merge(
        test_fp_table,
        on=SMILES_COL,
        how="left",
        suffixes=("", "_fp")
    )

    print(
        "\nComputing TEST -> TRAIN "
        "max Tanimoto..."
    )

    test_max_sims = []

    for i, fp_bits in enumerate(
        test_merged[f"{FP_COL}_fp"].tolist(),
        start=1
    ):

        bv = bitstring_to_bv(fp_bits)

        sims = DataStructs.BulkTanimotoSimilarity(
            bv,
            train_fps
        )

        max_sim = (
            float(max(sims))
            if sims else float("nan")
        )

        test_max_sims.append(max_sim)

        if (
            i % 50 == 0
            or i == len(test_merged)
        ):

            print(
                f"  TEST {i}/{len(test_merged)}"
            )

    test_merged[
        "ad_max_tanimoto"
    ] = test_max_sims

    test_merged[
        "ad_risk"
    ] = (
        1.0
        - test_merged[
            "ad_max_tanimoto"
        ]
    )

    # =======================
    # TRAIN AD RISK
    # =======================

    train_out = pd.read_csv(
        TRAIN_WITH_DISAGREE_CSV
    )

    train_fp_table = train_df[
        [SMILES_COL, FP_COL]
    ].copy()

    train_merged = train_out.merge(
        train_fp_table,
        on=SMILES_COL,
        how="left",
        suffixes=("", "_fp")
    )

    print(
        "\nComputing TRAIN -> TRAIN "
        "max Tanimoto..."
    )

    train_max_sims = []

    train_bvs = [
        bitstring_to_bv(s)
        for s in train_merged[
            f"{FP_COL}_fp"
        ].tolist()
    ]

    for i, bv in enumerate(
        train_bvs
    ):

        sims = DataStructs.BulkTanimotoSimilarity(
            bv,
            train_bvs
        )

        sims[i] = -1.0

        max_sim = (
            float(max(sims))
            if sims else float("nan")
        )

        train_max_sims.append(
            max_sim
        )

        if (
            (i + 1) % 100 == 0
            or (i + 1) == len(train_bvs)
        ):

            print(
                f"  TRAIN {i+1}/{len(train_bvs)}"
            )

    train_merged[
        "ad_max_tanimoto"
    ] = train_max_sims

    train_merged[
        "ad_risk"
    ] = (
        1.0
        - train_merged[
            "ad_max_tanimoto"
        ]
    )

    # =======================
    # SAVE TEST
    # =======================

    test_csv = os.path.join(
        OUT_DIR,
        "bace1_scaffold_test_with_ad_risk.csv"
    )

    test_merged.to_csv(
        test_csv,
        index=False
    )

    # =======================
    # SAVE TRAIN
    # =======================

    train_csv = os.path.join(
        OUT_DIR,
        "bace1_scaffold_train_with_ad_risk.csv"
    )

    train_merged.to_csv(
        train_csv,
        index=False
    )

    # =======================
    # SUMMARY
    # =======================

    print(
        "\n✅ Scaffold AD risk computed"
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
        "  ad_max_tanimoto"
    )

    print(
        "  ad_risk"
    )


if __name__ == "__main__":

    main()