"""
Simple baselines for next-day streamflow, using only the station's own past streamflow:

- persistence: tomorrow's streamflow equals today's
- linear regression on the last `window` days

Both use the same data, chronological split, test days and metric (NSE) as the
GNNs, so the scores are directly comparable.

Run from the repository root:
    python -m cluster_scripts.baselines
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from source.training_config import TARGET_STATION, TARGET_VARIABLE, TRAIN_RATIO

# Graphs 5-10 use the MAP file and graphs 1-4, 11 and 12 the individual stations
DATA_FILES = ["SLC_MAP_all_data_2011_2022.parquet", "SLC_all_data_2011_2022.parquet"]


def nse(y_true, y_pred):
    """Nash-Sutcliffe efficiency (same formula as sklearn's r2_score)."""
    return 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2)


def persistence_nse(flow, window):
    """NSE of predicting day t with day t-1, on the days a GNN with this window predicts."""
    return nse(flow[window:], flow[window - 1:-1])


def make_windows(flow, window):
    """Inputs are `window` consecutive days, the target is the following day."""
    X = np.lib.stride_tricks.sliding_window_view(flow[:-1], window)
    return X, flow[window:]


def linear_regression_nse(train, test, window):
    """Train and test NSE of a least-squares fit on past streamflow."""
    X_train, y_train = make_windows(train, window)
    X_test, y_test = make_windows(test, window)
    model = LinearRegression().fit(X_train, y_train)
    # Negative streamflow is set to zero, as for the GNNs
    return tuple(nse(y, np.maximum(model.predict(X), 0)) for X, y in ((X_train, y_train), (X_test, y_test)))


def top_days_variance_share(y_true, k=5):
    """Share of the NSE denominator that comes from the k most extreme days."""
    deviations = np.sort((y_true - y_true.mean()) ** 2)
    return deviations[-k:].sum() / deviations.sum()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simple baselines for next-day streamflow at Florida.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/input_data"))
    parser.add_argument("--start-date", default="2011-01-01")
    parser.add_argument("--end-date", default="2022-03-28")
    parser.add_argument("--window", type=int, default=36, help="Input window of the GNNs (1 for 'conv').")
    args = parser.parse_args()

    for file_name in DATA_FILES:
        df = pd.read_parquet(args.data_dir / file_name).loc[args.start_date:args.end_date]
        flow = df[f"[{TARGET_STATION}] {TARGET_VARIABLE}"].to_numpy(dtype=float)
        if np.isnan(flow).any():
            raise ValueError(f"{file_name}: the target has missing values.")

        n_train = int(TRAIN_RATIO * len(flow))  # train + validation, as in the final GNN training
        train, test = flow[:n_train], flow[n_train:]
        first_day = df.index[n_train + args.window]

        print(file_name)
        print(f"  test days: {len(test) - args.window} ({first_day:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d})")
        lr_train, lr_test = linear_regression_nse(train, test, args.window)
        print(f"  persistence        NSE train: {persistence_nse(train, args.window):.4f}  test: {persistence_nse(test, args.window):.4f}")
        print(f"  linear regression  NSE train: {lr_train:.4f}  test: {lr_test:.4f}")
        print(f"  share of test variance from the 5 most extreme days: {top_days_variance_share(test[args.window:]):.1%}")
