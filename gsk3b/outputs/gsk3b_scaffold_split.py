import os
import random
import numpy as np
import pandas as pd

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

# =======================
# PATHS
# =======================

INPUT_CSV = r"C:\Users\poula\Desktop\quad redo\gsk3b\outputs\gsk3b_frozen_split_ecfp4_2048.csv"

OUT_DIR = r"C:\Users\poula\Desktop\quad redo\gsk3b\outputs"

# =======================
# SETTINGS
# =======================

TEST_FRACTION = 0.20

RANDOM_SEED = 42

# =======================
# COLUMN NAMES
# =======================

SMILES_COL = "smiles"

VALID_COL = "smiles_valid"

# =======================
# HELPERS
# =======================

def generate_scaffold(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:

        return None

    scaffold = MurckoScaffold.MurckoScaffoldSmiles(
        mol=mol
    )

    return scaffold

# =======================
# MAIN
# =======================

def main():

    os.makedirs(
        OUT_DIR,
        exist_ok=True
    )

    random.seed(RANDOM_SEED)

    # -------------------
    # LOAD DATA
    # -------------------

    df = pd.read_csv(INPUT_CSV)

    if VALID_COL in df.columns:

        df = df[
            df[VALID_COL] == 1
        ].copy()

    df = df.dropna(
        subset=[SMILES_COL]
    ).copy()

    print(
        "\nLoaded rows:",
        len(df)
    )

    # =======================
    # GENERATE SCAFFOLDS
    # =======================

    print(
        "\nGenerating Bemis-Murcko scaffolds..."
    )

    df["scaffold"] = df[
        SMILES_COL
    ].apply(generate_scaffold)

    df = df.dropna(
        subset=["scaffold"]
    ).copy()

    print(
        "Rows with valid scaffolds:",
        len(df)
    )

    # =======================
    # GROUP BY SCAFFOLD
    # =======================

    scaffold_groups = {}

    for idx, scaffold in zip(
        df.index,
        df["scaffold"]
    ):

        scaffold_groups.setdefault(
            scaffold,
            []
        ).append(idx)

    scaffold_list = list(
        scaffold_groups.keys()
    )

    random.shuffle(scaffold_list)

    # =======================
    # BUILD TEST SPLIT
    # =======================

    target_test_size = int(
        TEST_FRACTION * len(df)
    )

    test_indices = []

    current_size = 0

    for scaffold in scaffold_list:

        group = scaffold_groups[
            scaffold
        ]

        test_indices.extend(group)

        current_size += len(group)

        if current_size >= target_test_size:

            break

    test_indices = set(test_indices)

    # =======================
    # ASSIGN SPLITS
    # =======================

    split_labels = []

    for idx in df.index:

        if idx in test_indices:

            split_labels.append(
                "test"
            )

        else:

            split_labels.append(
                "train"
            )

    df["split"] = split_labels

    # =======================
    # SUMMARY
    # =======================

    train_count = (
        df["split"] == "train"
    ).sum()

    test_count = (
        df["split"] == "test"
    ).sum()

    print(
        "\nTrain molecules:",
        train_count
    )

    print(
        "Test molecules:",
        test_count
    )

    print(
        "Unique scaffolds:",
        df["scaffold"].nunique()
    )

    train_scaffolds = set(
        df.loc[
            df["split"] == "train",
            "scaffold"
        ]
    )

    test_scaffolds = set(
        df.loc[
            df["split"] == "test",
            "scaffold"
        ]
    )

    overlap = (
        train_scaffolds
        &
        test_scaffolds
    )

    print(
        "Shared scaffolds between train/test:",
        len(overlap)
    )

    # =======================
    # SAVE
    # =======================

    out_csv = os.path.join(
        OUT_DIR,
        "gsk3b_scaffold_split_ecfp4_2048.csv"
    )

    df.to_csv(
        out_csv,
        index=False
    )

    print(
        "\n✅ GSK3β scaffold split completed"
    )

    print(
        "\nSaved CSV:"
    )

    print(out_csv)

if __name__ == "__main__":

    main()