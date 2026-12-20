"""Chronological validation and feature ablation for the PV student solution."""

from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd

COURSEWORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COURSEWORK_DIR))
from solution import fit as fit_lagged_model  # noqa: E402
from solution import predict as predict_lagged_model  # noqa: E402

CUTOFFS = ["2025-05-01", "2025-08-01", "2025-11-01", "2025-11-30"]
BASELINE_VARIANTS = ["linear", "quadratic", "cubic", "temperature"]
HORIZON = 96
RIDGE_ALPHA = 10.0


def design(frame, kind):
    g = frame["nwp_ghi"].to_numpy(dtype=float) / 1000.0
    t = (frame["nwp_temp"].to_numpy(dtype=float) - 20.0) / 15.0
    cols = {
        "linear": [g],
        "quadratic": [g, g * g],
        "cubic": [g, g * g, g * g * g],
        "temperature": [g, g * g, g * g * g, g * t, g * g * t],
    }
    if kind not in cols:
        raise ValueError(f"unknown baseline variant {kind!r}")
    return np.column_stack(cols[kind])


def fit_baseline(train, kind, ridge=RIDGE_ALPHA):
    models = {}
    for site, frame in train.groupby("site"):
        frame = frame.sort_values("time")
        x = design(frame, kind)
        y = (frame["power_mw"] / frame["capacity_mw"]).to_numpy(dtype=float)
        valid = np.isfinite(x).all(axis=1) & np.isfinite(y)
        if int(valid.sum()) < x.shape[1]:
            raise ValueError(f"not enough finite rows for {kind!r} at site {site!r}")
        xv, yv = x[valid], y[valid]
        models[site] = np.linalg.solve(
            xv.T @ xv + ridge * np.eye(xv.shape[1]), xv.T @ yv
        )
    return models


def predict_baseline(models, kind, site, forecast):
    capacity = forecast["capacity_mw"].to_numpy(dtype=float)
    return np.clip(design(forecast, kind) @ models[site], 0.0, 1.0) * capacity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "train.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "rolling_results.csv",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.data, parse_dates=["time"])
    rows = []
    for cutoff_text in CUTOFFS:
        cutoff = pd.Timestamp(cutoff_text)
        train = df[df.time < cutoff]
        baseline_models = {
            kind: fit_baseline(train, kind) for kind in BASELINE_VARIANTS
        }
        lagged_model = fit_lagged_model(train)

        linear = {}
        for site, frame in train.groupby("site"):
            x = frame.nwp_ghi.to_numpy(dtype=float) / 1000.0
            y = (frame.power_mw / frame.capacity_mw).to_numpy(dtype=float)
            finite = np.isfinite(x) & np.isfinite(y)
            if int(finite.sum()) < 2:
                raise ValueError(f"not enough finite linear baseline rows at {site!r}")
            linear[site] = (x[finite] @ y[finite]) / (x[finite] @ x[finite] + 1.0)

        for site, future in df[df.time >= cutoff].groupby("site"):
            future = future.sort_values("time")
            for block in range(4):
                window = future.iloc[block * 768:(block + 1) * 768]
                if len(window) < 768:
                    continue
                history = window.iloc[:-HORIZON]
                forecast = window.iloc[-HORIZON:]
                actual = forecast.power_mw.to_numpy(dtype=float)
                capacity = forecast.capacity_mw.to_numpy(dtype=float)
                outputs = {
                    "seasonal_naive": (
                        history.power_mw.to_numpy(dtype=float)[-HORIZON:]
                    ),
                    "baseline_linear": np.clip(
                        linear[site] * forecast.nwp_ghi.to_numpy(dtype=float) / 1000.0,
                        0.0,
                        1.0,
                    ) * capacity,
                }
                for kind in BASELINE_VARIANTS:
                    outputs[kind] = predict_baseline(
                        baseline_models[kind], kind, site, forecast
                    )
                outputs["lagged_quadratic"] = predict_lagged_model(
                    lagged_model, history, forecast
                )

                for name, prediction in outputs.items():
                    if prediction.shape != (HORIZON,) or not np.isfinite(prediction).all():
                        raise ValueError(
                            f"{name} returned invalid predictions for {site}, "
                            f"{cutoff_text}, block {block + 1}"
                        )
                    nmae = np.mean(np.abs(prediction - actual) / capacity) * 100.0
                    rows.append(
                        {
                            "cutoff": cutoff_text,
                            "site": site,
                            "block": block + 1,
                            "forecast_date": str(forecast.time.iloc[0].date()),
                            "model": name,
                            "ridge_alpha": (
                                RIDGE_ALPHA
                                if name in BASELINE_VARIANTS or name == "lagged_quadratic"
                                else np.nan
                            ),
                            "nmae_pct": nmae,
                        }
                    )

    result = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print("Mean per-site nMAE over the four cutoffs")
    summary = result.groupby(["cutoff", "model"]).nmae_pct.mean().unstack("model")
    print(summary.round(5).to_string())
    print("All cutoff/site/block cases, equally weighted")
    print(result.groupby("model").nmae_pct.mean().sort_values().round(5).to_string())

    paired = result.pivot(
        index=["cutoff", "site", "block"],
        columns="model",
        values="nmae_pct",
    )
    delta = paired["lagged_quadratic"] - paired["quadratic"]
    print(
        "Lagged quadratic vs quadratic windows: "
        f"wins={(delta < 0).sum()}, ties={(delta == 0).sum()}, "
        f"losses={(delta > 0).sum()}, total={len(delta)}"
    )
    print("Largest lagged-quadratic regressions vs quadratic")
    print(paired.loc[delta.sort_values(ascending=False).head(5).index].round(4).to_string())
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
