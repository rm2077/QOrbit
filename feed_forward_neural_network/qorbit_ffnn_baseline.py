"""QOrbit classical feed-forward neural-network baseline.

Expected CSV columns:
  x0,y0,z0,vx0,vy0,vz0,dt,x,y,z,vx,vy,vz
Optional column:
  orbit_id  (recommended: split by orbit_id to avoid trajectory leakage)

Units: position km, velocity km/s, dt seconds. Epochs are retained in the
source dataset/interface but are not model inputs because dt is the requested
propagation offset. This is a data-only baseline; no numerical integration is
performed during model inference.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

INPUT_COLS = ["x0", "y0", "z0", "vx0", "vy0", "vz0", "dt"]
TARGET_COLS = ["x", "y", "z", "vx", "vy", "vz"]


class Standardizer:
    def fit(self, a: np.ndarray) -> "Standardizer":
        self.mean = a.mean(axis=0, keepdims=True)
        self.std = a.std(axis=0, keepdims=True)
        self.std[self.std < 1e-12] = 1.0
        return self

    def transform(self, a: np.ndarray) -> np.ndarray:
        return (a - self.mean) / self.std

    def inverse(self, a: np.ndarray) -> np.ndarray:
        return a * self.std + self.mean


class OrbitFFNN(nn.Module):
    def __init__(self, input_dim: int = 7, output_dim: int = 6,
                 hidden: tuple[int, ...] = (128, 128, 128)):
        super().__init__()
        layers: list[nn.Module] = []
        width = input_dim
        for h in hidden:
            layers.extend([nn.Linear(width, h), nn.Tanh()])
            width = h
        layers.append(nn.Linear(width, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def split_indices(df, seed=42):
    """
    Split by orbit_id, stratified by orbit_class.

    Each orbit belongs to exactly one of:
    training, validation, or testing.
    """

    if "orbit_id" not in df.columns:
        raise ValueError("Dataset must contain orbit_id.")

    if "orbit_class" not in df.columns:
        raise ValueError("Dataset must contain orbit_class.")

    rng = np.random.default_rng(seed)

    # Each orbit must belong to exactly one class
    groups = df[["orbit_id", "orbit_class"]].drop_duplicates()

    if groups["orbit_id"].duplicated().any():
        raise ValueError(
            "An orbit_id appears under multiple orbit classes."
        )

    train_orbits = []
    val_orbits = []
    test_orbits = []

    for orbit_class, group in groups.groupby("orbit_class"):

        orbit_ids = group["orbit_id"].to_numpy().copy()
        rng.shuffle(orbit_ids)

        n = len(orbit_ids)

        if n < 3:
            raise ValueError(
                f"Class {orbit_class} has fewer than 3 orbits."
            )

        # Approximately 60% / 20% / 20%
        n_test = max(1, round(0.20 * n))
        n_val = max(1, round(0.20 * n))
        n_train = n - n_val - n_test

        if n_train < 1:
            raise ValueError(
                f"Not enough orbits in class {orbit_class}."
            )

        train_orbits.extend(orbit_ids[:n_train])
        val_orbits.extend(
            orbit_ids[n_train:n_train + n_val]
        )
        test_orbits.extend(orbit_ids[n_train + n_val:])

    train_idx = np.flatnonzero(
        df["orbit_id"].isin(train_orbits).to_numpy()
    )

    val_idx = np.flatnonzero(
        df["orbit_id"].isin(val_orbits).to_numpy()
    )

    test_idx = np.flatnonzero(
        df["orbit_id"].isin(test_orbits).to_numpy()
    )

    return train_idx, val_idx, test_idx


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path, help="Orekit-generated training CSV")
    p.add_argument("--out", type=Path, default=Path("qorbit_ffnn_output"))
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hidden", type=int, nargs="+", default=[128, 128, 128])
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    required = INPUT_COLS + TARGET_COLS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing CSV columns: {missing}")
    df = df.dropna(subset=required).reset_index(drop=True)
    x = df[INPUT_COLS].to_numpy(dtype=np.float64)
    y = df[TARGET_COLS].to_numpy(dtype=np.float64)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Dataset contains non-finite values.")

    tr, va, te = split_indices(df, args.seed)
    xs, ys = Standardizer().fit(x[tr]), Standardizer().fit(y[tr])
    x_scaled, y_scaled = xs.transform(x), ys.transform(y)

    def tensor(a):
        return torch.tensor(a, dtype=torch.float32)
    train_ds = TensorDataset(tensor(x_scaled[tr]), tensor(y_scaled[tr]))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    xv, yv = tensor(x_scaled[va]).to(device), tensor(y_scaled[va]).to(device)
    xt, yt = tensor(x_scaled[te]).to(device), tensor(y_scaled[te]).to(device)

    model = OrbitFFNN(hidden=tuple(args.hidden)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    n_params = sum(q.numel() for q in model.parameters() if q.requires_grad)
    history = []
    best_val, best_epoch, stale = float("inf"), 0, 0
    best_path = args.out / "best_ffnn.pt"
    train_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(xv), yv).cpu())
        train_loss = float(np.mean(losses))
        history.append({"epoch": epoch, "train_mse_scaled": train_loss,
                        "val_mse_scaled": val_loss})
        if val_loss < best_val:
            best_val, best_epoch, stale = val_loss, epoch, 0
            torch.save(model.state_dict(), best_path)
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch={epoch:4d} train={train_loss:.6e} val={val_loss:.6e}")
        if stale >= args.patience:
            break

    training_seconds = time.perf_counter() - train_start
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    model.eval()
    with torch.no_grad():
        # Warm-up, then measure batched inference latency.
        _ = model(xt)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        repetitions = 100
        for _ in range(repetitions):
            _ = model(xt)
        if device.type == "cuda":
            torch.cuda.synchronize()
        inference_ms_per_batch = (time.perf_counter() - t0) * 1000 / repetitions
        pred_scaled = model(xt).cpu().numpy()

    pred = ys.inverse(pred_scaled)
    truth = y[te]
    pos_err_km = np.linalg.norm(pred[:, :3] - truth[:, :3], axis=1)
    vel_err_km_s = np.linalg.norm(pred[:, 3:] - truth[:, 3:], axis=1)
    metrics = {
        "device": str(device), "n_samples": int(len(df)),
        "n_train": int(len(tr)), "n_validation": int(len(va)), "n_test": int(len(te)),
        "trainable_parameters": int(n_params), "best_epoch": int(best_epoch),
        "epochs_run": int(len(history)), "best_validation_mse_scaled": float(best_val),
        "training_seconds_including_validation": float(training_seconds),
        "inference_ms_per_test_batch": float(inference_ms_per_batch),
        "test_batch_size": int(len(te)),
        "position_error_km_mean": float(pos_err_km.mean()),
        "position_error_km_median": float(np.median(pos_err_km)),
        "position_error_km_p95": float(np.percentile(pos_err_km, 95)),
        "position_error_km_max": float(pos_err_km.max()),
        "fraction_position_error_below_1km": float(np.mean(pos_err_km < 1.0)),
        "velocity_error_km_s_mean": float(vel_err_km_s.mean()),
        "velocity_error_km_s_max": float(vel_err_km_s.max()),
        "note": "Data-only FFNN; no numerical integration at inference."
    }
    pd.DataFrame(history).to_csv(args.out / "loss_history.csv", index=False)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    np.savez(args.out / "normalization.npz", x_mean=xs.mean, x_std=xs.std,
             y_mean=ys.mean, y_std=ys.std)
    print("\nTEST METRICS")
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved model and results under: {args.out.resolve()}")


if __name__ == "__main__":
    main()
