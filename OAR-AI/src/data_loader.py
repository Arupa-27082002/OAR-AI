"""
src/data_loader.py
──────────────────
Loads, validates, and returns clean train/test splits.
All integrity checks are centralised here — nothing downstream
needs to worry about NaNs, index drift, or column mismatches.
"""
import numpy as np
import pandas as pd
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import (
    TRAIN_PATH, TEST_PATH, FEATURE_COLS,
    COORD_COLS, TARGET_COL,
    LAT_BOUNDS, LON_BOUNDS, CLASSES,
)


def load_splits(train_path: str = TRAIN_PATH,
                test_path:  str = TEST_PATH,
                verbose:    bool = True) -> dict:
    """
    Load and validate train/test Excel splits.

    Returns
    -------
    dict with keys:
        X_train, y_train, coords_train,
        X_test,  y_test,  coords_test,
        train_df, test_df
    """
    train = pd.read_excel(train_path)
    test  = pd.read_excel(test_path)

    # ── Drop stale prediction column if present ───────────────────────────────
    if "Prediction" in test.columns:
        test = test.drop(columns=["Prediction"])
        if verbose:
            print("  [loader] Dropped stale 'Prediction' column from test.")

    # ── Column parity check ───────────────────────────────────────────────────
    missing_in_test  = set(FEATURE_COLS) - set(test.columns)
    missing_in_train = set(FEATURE_COLS) - set(train.columns)
    if missing_in_test or missing_in_train:
        raise ValueError(
            f"Feature mismatch!\n"
            f"  Missing in test : {missing_in_test}\n"
            f"  Missing in train: {missing_in_train}"
        )

    # ── No NaN / Inf ──────────────────────────────────────────────────────────
    for name, df in [("train", train), ("test", test)]:
        nan_count = df[FEATURE_COLS + [TARGET_COL]].isnull().sum().sum()
        if nan_count:
            raise ValueError(f"{nan_count} NaN(s) found in {name}.")
        num = df[FEATURE_COLS].select_dtypes(include=[np.number])
        inf_count = np.isinf(num.values).sum()
        if inf_count:
            raise ValueError(f"{inf_count} Inf value(s) found in {name}.")

    # ── Coordinate bounds (Odisha) ────────────────────────────────────────────
    for name, df in [("train", train), ("test", test)]:
        if not df["latitude"].between(*LAT_BOUNDS).all():
            raise ValueError(f"Latitude OOB in {name}.")
        if not df["longitude"].between(*LON_BOUNDS).all():
            raise ValueError(f"Longitude OOB in {name}.")

    # ── Reset indices for guaranteed positional alignment ─────────────────────
    train = train.reset_index(drop=True)
    test  = test.reset_index(drop=True)

    X_train      = train[FEATURE_COLS].copy()
    y_train      = train[TARGET_COL].copy()
    coords_train = train[COORD_COLS].copy()

    X_test       = test[FEATURE_COLS].copy()
    y_test       = test[TARGET_COL].copy()
    coords_test  = test[COORD_COLS].copy()

    if verbose:
        print("=" * 60)
        print("  DATA LOADED & VALIDATED")
        print("=" * 60)
        print(f"  Train : {X_train.shape}  |  Test : {X_test.shape}")
        print(f"  Features : {len(FEATURE_COLS)}")
        lat  = coords_train["latitude"]
        lon  = coords_train["longitude"]
        print(f"  Coordinate bounds: "
              f"lat [{lat.min():.2f}, {lat.max():.2f}]  "
              f"lon [{lon.min():.2f}, {lon.max():.2f}]")
        print(f"\n  Class distribution (train):")
        vc = y_train.value_counts().sort_index()
        for idx, cnt in vc.items():
            print(f"    {idx}={CLASSES[idx]:8s}  {cnt:5d}  "
                  f"({cnt/len(y_train)*100:.1f}%)")
        print(f"\n  Class distribution (test):")
        vc = y_test.value_counts().sort_index()
        for idx, cnt in vc.items():
            print(f"    {idx}={CLASSES[idx]:8s}  {cnt:5d}  "
                  f"({cnt/len(y_test)*100:.1f}%)")

    return dict(
        X_train=X_train, y_train=y_train, coords_train=coords_train,
        X_test=X_test,   y_test=y_test,   coords_test=coords_test,
        train_df=train,  test_df=test,
    )
