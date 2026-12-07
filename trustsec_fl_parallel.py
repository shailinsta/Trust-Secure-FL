#!/usr/bin/env python3
"""TrustSec-FL: PARALLEL experiment runner for DGX Spark (GB10) and multi-node runs.

Runs the exact experiment grid of trustsec_fl_dgx_spark.py (clean, Byzantine,
ablation, DP-style, FGSM, cross-dataset) but executes the ~400 independent federated
trials concurrently in a pool of worker processes that share the GPU. Each trial
re-seeds itself, so results do not depend on the number of workers or the order.

Every finished trial is saved immediately to <output-dir>/shards/, so an interrupted
run resumes where it stopped (just re-run the same command), and the trial list can
be split across several machines. A final merge writes all the usual CSVs/figures.

QUICK START (one DGX Spark)
  # 1) optional, ~5 min: measure the best worker count on this machine
  /opt/ai-ml/bin/python3 -u trustsec_fl_parallel.py --data-dir . --require-gpu \
      --benchmark-workers 1 4 6 8 10 12
  # 2) full run (default --workers = min(8, (CPU cores - 2) // 2) = 8 on DGX Spark)
  nohup /opt/ai-ml/bin/python3 -u trustsec_fl_parallel.py --data-dir . --require-gpu \
      --workers 8 > trustsec_parallel.log 2>&1 &
  tail -f trustsec_parallel.log

SEVERAL MACHINES (e.g. two DGX Sparks), each with the data and this script:
  machine A:  ... trustsec_fl_parallel.py --data-dir . --require-gpu --num-nodes 2 --node-rank 0
  machine B:  ... trustsec_fl_parallel.py --data-dir . --require-gpu --num-nodes 2 --node-rank 1
  then copy B's trustsec_results_parallel/shards/*.pkl into A's shards/ folder and on A run:
              ... trustsec_fl_parallel.py --data-dir . --require-gpu --num-nodes 2 --merge-only

Outputs: <output-dir>/ (default trustsec_results_parallel/) with the same CSVs and
figures/ as the sequential script, plus shards/, cache/, logs/worker_<pid>.log.
"""
from __future__ import annotations
import os
# One BLAS/OpenMP thread pool per worker; must be set before numpy/torch are imported.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import argparse, copy, gc, hashlib, json, os, random, time, warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional

warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve, balanced_accuracy_score)
from scipy.stats import wilcoxon
import pickle, sys, traceback
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool


DATASETS = {
    "CIDDS-001": {
        "file": "cidds-001-openstack.parquet",   # alternative: cidds-001-externalserver.parquet
        "min_rows": 20000,
        "target_rows": 20000,
        "label_candidates": ["class", "Class", "label", "Label", "attack", "Attack"],
    },
    "NF-CSE-CIC-IDS2018": {
        "file": "NF-CSE-CIC-IDS2018.parquet",    # also accepts "NF-CSE-CIC-IDS2018 (1).parquet"
        "min_rows": 50000,
        "target_rows": 50000,
        "label_candidates": ["Label", "label", "Attack", "attack", "y"],
    },
    "NF-ToN-IoT": {
        "file": "NF-ToN-IoT.parquet",
        "min_rows": 30000,
        "target_rows": 30000,
        "label_candidates": ["Label", "label", "Attack", "attack", "y"],
    },
    "UNSW-NB15": {
        "file": "UNSW_NB15_training-set.parquet",  # alternative: UNSW_NB15_testing-set.parquet
        "min_rows": 20000,
        "target_rows": 20000,
        "label_candidates": ["label", "Label", "attack_cat", "Attack"],
    },
}

# Columns that must never be used as model features
DROP_ALWAYS = {
    "src_ip", "dst_ip", "source_ip", "destination_ip",
    "ipv4_src_addr", "ipv4_dst_addr", "srcip", "dstip",
    "flow_id", "id", "timestamp", "date first seen", "date_first_seen",
    "attack_cat", "attacktype", "attack_id", "attackdescription",
    "attack", "class",  # kept only as label source
}


class MLP(nn.Module):
    """Variable-input MLP: input_dim → 128 → 64 → 1; ReLU + dropout 0.2."""
    def __init__(self, input_dim: int):
        super().__init__()
        self.input_dim = input_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def gpu_setup(require_gpu: bool):
    if require_gpu and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected. Run this notebook in the DGX Spark CUDA/PyTorch environment "
            "(or run without --require-gpu)."
        )
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=" * 78)
    print("TRUSTSEC-FL GPU ENVIRONMENT")
    print("PyTorch:", torch.__version__, "| CUDA build:", torch.version.cuda)
    print("Device:", dev)
    if dev.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        print("GPU:", p.name, "| memory:", round(p.total_memory / 1e9, 2), "GB")
        print("BF16 supported:", bool(torch.cuda.is_bf16_supported()))
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        print("WARNING: CPU fallback; this is not the requested DGX GPU execution.")
    print("=" * 78)
    return dev


def _find_label_column(df: pd.DataFrame, candidates: List[str]) -> str:
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    # fallback: any column that looks like a label
    for c in df.columns:
        if c.lower() in {"label", "class", "y", "target", "attack"}:
            return c
    raise ValueError(
        f"No label column found. Looked for {candidates}. "
        f"Available columns: {list(df.columns)}"
    )


def _binarize_label(series: pd.Series) -> np.ndarray:
    """Map any label representation to {0=benign, 1=attack}."""
    s = series.copy()
    if pd.api.types.is_numeric_dtype(s):
        # already 0/1 or multi-class numeric
        vals = set(s.dropna().unique())
        if vals.issubset({0, 1}):
            return s.astype(np.int64).to_numpy()
        # multi-class numeric → anything non-zero is attack
        return (s != 0).astype(np.int64).to_numpy()

    # string / object labels
    s = s.astype(str).str.strip().str.lower()
    benign = {"benign", "normal", "0", "false", "no", "none", "—", "-", "nan", ""}
    y = (~s.isin(benign)).astype(np.int64)
    return y.to_numpy()


def load_dataset(name: str, data_dir: Path, allow_small: bool, smoke: bool, strict: bool = False):
    meta = DATASETS[name]
    path = data_dir / meta["file"]

    # graceful fallback for the alternate filenames that appear in the Jupyter listing
    if not path.exists():
        alt_map = {
            "cidds-001-openstack.parquet": [
                "cidds-001-externalserver.parquet",
                "cidds-001-openstack.parquet",
            ],
            "NF-CSE-CIC-IDS2018.parquet": [
                "NF-CSE-CIC-IDS2018 (1).parquet",
                "NF-CSE-CIC-IDS2018.parquet",
            ],
            "UNSW_NB15_training-set.parquet": [
                "UNSW_NB15_testing-set.parquet",
                "UNSW_NB15_training-set.parquet",
            ],
        }
        for alt in alt_map.get(meta["file"], []):
            cand = data_dir / alt
            if cand.exists():
                path = cand
                break
        else:
            raise FileNotFoundError(
                f"Missing dataset file for {name}. Expected one of:\n"
                f"  {path}\n  or the alternate names listed in the JupyterLab folder."
            )

    # read
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, low_memory=False)

    if len(df) < meta["min_rows"] and not allow_small:
        raise ValueError(
            f"{path.name} has {len(df):,} rows; target is at least {meta['min_rows']:,}. "
            "Use --allow-small-data only for pipeline testing, never for manuscript results."
        )

    # locate & binarize label
    label_col = _find_label_column(df, meta["label_candidates"])
    y = _binarize_label(df[label_col])
    if set(np.unique(y)) != {0, 1}:
        raise ValueError(
            f"{path.name}: after binarization Label must contain both 0 and 1; "
            f"found {sorted(set(y))}."
        )

    # feature selection: all numeric columns except the label and known identifiers
    drop = {label_col.lower()} | DROP_ALWAYS
    feature_cols = []
    for c in df.columns:
        if c.lower() in drop:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            feature_cols.append(c)
        else:
            # try coercion
            coerced = pd.to_numeric(df[c], errors="coerce")
            if coerced.notna().mean() > 0.9:  # mostly numeric
                df[c] = coerced
                feature_cols.append(c)

    if len(feature_cols) < 4:
        raise ValueError(
            f"{path.name}: only {len(feature_cols)} usable numeric features found. "
            f"Columns: {list(df.columns)}"
        )

    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    if X.isna().any().any():
        # simple median imputation for residual NaNs (document upstream cleaning for paper)
        X = X.fillna(X.median(numeric_only=True))
    X = X.to_numpy(dtype=np.float32)

    # balanced sub-sampling (manuscript Table 2 style)
    rng = np.random.default_rng(2026)
    class0 = np.where(y == 0)[0]
    class1 = np.where(y == 1)[0]
    n_each = min(len(class0), len(class1))
    target_each = meta["target_rows"] // 2
    if n_each < 2:
        raise ValueError(f"{path.name}: minority class has only {n_each} rows.")
    target_met = n_each >= target_each
    if not target_met and not (allow_small or smoke):
        msg = (
            f"{path.name}: only {n_each:,} examples in the minority class; "
            f"target is {target_each:,} per class."
        )
        if strict:
            raise ValueError(msg + " Run without --strict-row-targets to use all available rows.")
        print(
            f"WARNING: {msg} Using all {n_each:,} minority rows "
            f"(balanced total {2 * n_each:,}); report this in the manuscript."
        )
    n_each = min(n_each, target_each)
    if smoke:
        n_each = min(n_each, 1200)
    keep = np.concatenate(
        [rng.choice(class0, n_each, replace=False),
         rng.choice(class1, n_each, replace=False)]
    )
    rng.shuffle(keep)
    X, y = X[keep], y[keep]

    meta_out = {
        "file": str(path),
        "rows": int(len(y)),
        "features": int(X.shape[1]),
        "feature_names": feature_cols,
        "attack_rate": float(y.mean()),
        "TargetPerClass": int(target_each),
        "UsedPerClass": int(n_each),
        "TargetMet": bool(target_met),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return X, y, meta_out


def make_clients(y: np.ndarray, n_clients: int, seed: int):
    """Stratified random partition; each client approximately preserves class rate."""
    rng = np.random.default_rng(seed)
    parts = [[] for _ in range(n_clients)]
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        chunks = np.array_split(idx, n_clients)
        for i, ch in enumerate(chunks):
            parts[i].extend(ch.tolist())
    out = []
    for p in parts:
        rng.shuffle(p)
        out.append(np.asarray(p, dtype=np.int64))
    return out


def client_train_val_splits(client_indices: List[np.ndarray], y: np.ndarray, seed: int):
    result = []
    for cid, idx in enumerate(client_indices):
        if len(idx) < 8:
            raise ValueError(f"Client {cid} has too few records ({len(idx)}).")
        tr, va = train_test_split(
            idx, test_size=0.2, random_state=seed + cid, stratify=y[idx]
        )
        result.append((tr, va))
    return result


def to_state_cpu(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def load_state(model, state, device):
    model.load_state_dict({k: v.to(device) for k, v in state.items()})


def flatten_state(state):
    return torch.cat([v.reshape(-1).float() for v in state.values()])


def aggregate_states(states: List[dict], weights: np.ndarray):
    w = np.asarray(weights, dtype=np.float64)
    w = np.maximum(w, 0)
    if not np.isfinite(w).all() or w.sum() <= 1e-12:
        w = np.ones(len(states), dtype=np.float64)
    w = w / w.sum()
    out = {}
    for k in states[0]:
        acc = torch.zeros_like(states[0][k], dtype=torch.float64)
        for wi, st in zip(w, states):
            acc.add_(st[k].double(), alpha=float(wi))
        out[k] = acc.to(states[0][k].dtype)
    return out


def binary_metrics(y_true, prob):
    pred = (prob >= 0.5).astype(np.int64)
    out = {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "BalancedAccuracy": balanced_accuracy_score(y_true, pred),
        "ROC_AUC": roc_auc_score(y_true, prob) if len(np.unique(y_true)) == 2 else np.nan,
        "PR_AUC": average_precision_score(y_true, prob) if len(np.unique(y_true)) == 2 else np.nan,
    }
    return out, pred


@torch.no_grad()
def predict(model, X, device, batch_size=8192):
    model.eval()
    outputs = []
    for start in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[start:start + batch_size], dtype=torch.float32, device=device)
        outputs.append(torch.sigmoid(model(xb)).float().cpu().numpy())
    return np.concatenate(outputs)


def train_one_client(global_state, X, y, train_idx, val_idx, device, cfg, client_id, attack, seed, input_dim):
    seed_everything(seed + client_id)
    model = MLP(input_dim).to(device)
    load_state(model, global_state, device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    criterion = nn.BCEWithLogitsLoss()
    tx = torch.as_tensor(X[train_idx], dtype=torch.float32)
    ty = torch.as_tensor(y[train_idx], dtype=torch.float32)
    ds = TensorDataset(tx, ty)
    loader = DataLoader(
        ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=0, pin_memory=(device.type == "cuda"), drop_last=False,
    )
    losses = []
    epoch_losses = []
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
    model.train()
    for epoch in range(cfg.local_epochs):
        epoch_batch_losses = []
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            if attack == "label_flip":
                yb = 1.0 - yb
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(xb)
                loss = criterion(logits, yb)
            loss.backward()
            opt.step()
            lv = float(loss.detach().float().cpu())
            losses.append(lv)
            epoch_batch_losses.append(lv)
        epoch_losses.append(float(np.mean(epoch_batch_losses)) if epoch_batch_losses else np.nan)
    # Local validation metrics use original labels (only training labels are flipped).
    probs = predict(model, X[val_idx], device)
    local_m, _ = binary_metrics(y[val_idx], probs)
    local_loss_var = float(np.var(losses, ddof=0)) if len(losses) > 1 else 0.0
    state = to_state_cpu(model)
    del model, opt, loader, ds, tx, ty
    return state, local_m["Accuracy"], local_m["F1"], local_loss_var, epoch_losses


def minmax01(values):
    a = np.asarray(values, dtype=np.float64)
    lo = np.nanmin(a)
    hi = np.nanmax(a)
    if hi - lo < 1e-12:
        return np.zeros_like(a)
    return np.clip((a - lo) / (hi - lo), 0, 1)


def trust_scores(global_state, client_states, accs, f1s, loss_vars, kappa=0.5, ablation="full"):
    """Implements Algorithms 2,4,5; equal coefficients are fixed defaults.

    Risk components are min-max normalized within the current round because
    Algorithm 4 requires R_i in [0,1], while raw loss variance and L2 distance
    have different units. The manuscript should state this normalization.
    """
    g = flatten_state(global_state).numpy()
    vectors = np.stack([flatten_state(s).numpy() for s in client_states])
    # Manuscript Eq. (3): cosine(W_i, W_global), not cosine of update deltas.
    cos = []
    for v in vectors:
        den = np.linalg.norm(v) * np.linalg.norm(g)
        cos.append(float(np.dot(v, g) / den) if den > 1e-12 else 0.0)
    cosine_risk = np.clip(1.0 - np.asarray(cos), 0, 2) / 2.0
    med = np.median(vectors, axis=0)
    div = np.linalg.norm(vectors - med[None, :], axis=1)
    div = minmax01(div)
    loss_norm = minmax01(loss_vars)
    components = {
        "no_cosine": [loss_norm, div],
        "no_divergence": [cosine_risk, loss_norm],
        "no_loss_variance": [cosine_risk, div],
        "full": [cosine_risk, loss_norm, div],
    }
    if ablation not in components:
        raise ValueError(f"Unknown ablation: {ablation}")
    risk = np.clip(np.mean(np.stack(components[ablation], axis=0), axis=0), 0, 1)
    # alpha=beta=gamma=1/3 (manuscript leaves values unspecified; declare this default).
    scores = (np.asarray(accs) + np.asarray(f1s) + (1.0 - risk)) / 3.0
    threshold = float(scores.mean() - kappa * scores.std(ddof=0))
    trusted = np.where(scores >= threshold)[0]
    if len(trusted) == 0:
        trusted = np.arange(len(scores))
    weights = np.zeros(len(scores), dtype=np.float64)
    weights[trusted] = np.maximum(scores[trusted], 0)
    if weights.sum() <= 1e-12:
        weights[trusted] = 1.0
    return scores, risk, threshold, trusted, weights


def poison_state(local_state, global_state, scale, seed):
    """Additive model poisoning: Gaussian noise scaled to global parameter norm."""
    rng = np.random.default_rng(seed)
    out = {}
    g = flatten_state(global_state).numpy()
    norm = float(np.linalg.norm(g))
    total = max(int(g.size), 1)
    sigma = float(scale) * norm / np.sqrt(total)
    for k, v in local_state.items():
        noise = rng.normal(0.0, sigma, size=tuple(v.shape)).astype(np.float32)
        out[k] = v + torch.from_numpy(noise).to(dtype=v.dtype)
    return out


def clip_client_model_updates(states, global_state, clip_norm):
    """Clip each client's model update in L2 norm for client-level central DP."""
    g = flatten_state(global_state)
    clipped = []
    for state in states:
        delta = flatten_state(state) - g
        norm = float(torch.linalg.vector_norm(delta).item())
        scale = min(1.0, clip_norm / max(norm, 1e-12))
        out = {}
        offset = 0
        for k, v in global_state.items():
            n = v.numel()
            d = delta[offset:offset + n].reshape(v.shape) * scale
            out[k] = (v.float() + d).to(dtype=v.dtype)
            offset += n
        clipped.append(out)
    return clipped


def add_gaussian_aggregate_noise(state, noise_multiplier, clip_norm, n_clients, seed):
    """Add central Gaussian noise to the clipped, uniformly averaged client update."""
    if noise_multiplier <= 0:
        return state
    rng = np.random.default_rng(seed)
    # Replacement sensitivity for a mean of N updates, each clipped to C, is 2C/N.
    sigma = noise_multiplier * (2.0 * clip_norm / max(n_clients, 1))
    out = {}
    for k, v in state.items():
        noise = rng.normal(0.0, sigma, size=tuple(v.shape)).astype(np.float32)
        out[k] = v + torch.from_numpy(noise).to(dtype=v.dtype)
    return out


def fgsm_attack(model, X, y, device, epsilon):
    """Feature-space FGSM evaluation; assumes features are scaled to a bounded range."""
    xb = torch.as_tensor(X, dtype=torch.float32, device=device).detach().requires_grad_(True)
    yb = torch.as_tensor(y, dtype=torch.float32, device=device)
    model.eval()
    loss = nn.BCEWithLogitsLoss()(model(xb), yb)
    model.zero_grad(set_to_none=True)
    loss.backward()
    adv = (xb + epsilon * xb.grad.sign()).detach()
    return torch.sigmoid(model(adv)).float().detach().cpu().numpy()


def run_trial(name, X, y, seed, cfg, device, method="trustsec", byz_fraction=0.0,
              attack="none", ablation="full", dp_sigma=0.0, eval_data=None,
              fgsm_epsilon=0.0, input_dim=None):
    if input_dim is None:
        input_dim = X.shape[1]
    seed_everything(seed)
    all_idx = np.arange(len(y))
    tr_idx, te_idx = train_test_split(
        all_idx, test_size=cfg.test_size, random_state=seed, stratify=y
    )
    Xtr, ytr = X[tr_idx], y[tr_idx]
    Xte, yte = X[te_idx], y[te_idx]
    clients = make_clients(ytr, cfg.num_clients, seed)
    splits = client_train_val_splits(clients, ytr, seed)
    n_mal = int(round(byz_fraction * cfg.num_clients)) if byz_fraction > 0 else 0
    # Deterministic malicious-client selection; actual fraction is always recorded.
    rng = np.random.default_rng(seed + 991)
    malicious = set(
        rng.choice(cfg.num_clients, size=n_mal, replace=False).tolist()
    ) if n_mal else set()
    model = MLP(input_dim).to(device)
    init = to_state_cpu(model)
    global_state = init
    rows = []
    final_prob = None
    start_all = time.perf_counter()
    client_logs = []
    loss_logs = []
    fgsm_final = {}
    for rnd in range(1, cfg.rounds + 1):
        t0 = time.perf_counter()
        states = []
        accs = []
        f1s = []
        lvars = []
        for cid, (client_tr, client_va) in enumerate(splits):
            client_attack = "label_flip" if (cid in malicious and attack == "label_flip") else "none"
            st, a, f, lv, epoch_losses = train_one_client(
                global_state, Xtr, ytr, client_tr, client_va, device, cfg,
                cid, client_attack, seed + rnd * 100, input_dim,
            )
            for ep, ep_loss in enumerate(epoch_losses, 1):
                loss_logs.append({
                    "Dataset": name, "Seed": seed, "Method": method, "Attack": attack,
                    "Round": rnd, "Client": cid, "LocalEpoch": ep,
                    "MeanTrainingLoss": ep_loss, "LossVariance": lv,
                })
            if cid in malicious and attack == "additive":
                st = poison_state(st, global_state, cfg.poison_scale, seed + rnd * 1000 + cid)
            states.append(st)
            accs.append(a)
            f1s.append(f)
            lvars.append(lv)
        if method == "fedavg":
            # Algorithm 1 specifies an unweighted arithmetic mean over N clients.
            aggregate_weights = np.ones(cfg.num_clients, dtype=np.float64)
            scores = np.ones(cfg.num_clients)
            risks = np.zeros(cfg.num_clients)
            threshold = np.nan
            trusted = np.arange(cfg.num_clients)
        elif method == "trustsec":
            scores, risks, threshold, trusted, aggregate_weights = trust_scores(
                global_state, states, accs, f1s, lvars, cfg.kappa, ablation=ablation,
            )
        else:
            raise ValueError(method)

        # Optional DP path (clip + noise) – only when dp_sigma > 0
        if dp_sigma > 0:
            states = clip_client_model_updates(states, global_state, clip_norm=1.0)
            global_state = aggregate_states(states, np.ones(len(states)))
            global_state = add_gaussian_aggregate_noise(
                global_state, dp_sigma, 1.0, cfg.num_clients, seed + rnd,
            )
        else:
            global_state = aggregate_states(states, aggregate_weights)

        load_state(model, global_state, device)
        probs = predict(model, (eval_data[0] if eval_data is not None else Xte), device)
        eval_y = (eval_data[1] if eval_data is not None else yte)
        metrics, pred = binary_metrics(eval_y, probs)
        final_prob = probs
        if fgsm_epsilon > 0 and rnd == cfg.rounds:
            adv_prob = fgsm_attack(
                model, (eval_data[0] if eval_data is not None else Xte),
                eval_y, device, fgsm_epsilon,
            )
            fgsm_final, _ = binary_metrics(eval_y, adv_prob)
        trusted_set = set(trusted.tolist())
        for cid in range(cfg.num_clients):
            client_logs.append({
                "Dataset": name, "Seed": seed, "Method": method, "Attack": attack,
                "RequestedMaliciousFraction": byz_fraction, "Round": rnd, "Client": cid,
                "TrustScore": float(scores[cid]), "RiskScore": float(risks[cid]),
                "Trusted": int(cid in trusted_set),
                "Malicious": int(cid in malicious),
            })
        rows.append({
            "Dataset": name, "Seed": seed, "Method": method, "Attack": attack,
            "RequestedMaliciousFraction": byz_fraction, "NumMalicious": n_mal,
            "ActualMaliciousFraction": n_mal / cfg.num_clients, "Round": rnd,
            **metrics, "Threshold": threshold, "MeanTrust": float(np.mean(scores)),
            "MeanRisk": float(np.mean(risks)), "TrustedClients": int(len(trusted)),
            "RoundTime_s": time.perf_counter() - t0,
            "PeakGPUAllocatedGB": (
                torch.cuda.max_memory_allocated(device) / 1e9
                if device.type == "cuda" else np.nan
            ),
            "Ablation": ablation, "DPSigma": dp_sigma,
            "ApproxEpsilonBasicComposition": (
                (cfg.rounds / (2 * dp_sigma ** 2)
                 + 2 * np.sqrt((cfg.rounds / (2 * dp_sigma ** 2)) * np.log(1e5)))
                if dp_sigma > 0 else np.nan
            ),
            "Delta": (1e-5 if dp_sigma > 0 else np.nan),
            **({f"FGSM_{k}": v for k, v in fgsm_final.items()} if fgsm_final else {}),
        })
        print(
            f"[{name:18s}] seed={seed} {method:8s} {attack:10s} p={byz_fraction:.2f} "
            f"round={rnd:02d}/{cfg.rounds} F1={metrics['F1']:.4f} "
            f"trusted={len(trusted)}/{cfg.num_clients} time={rows[-1]['RoundTime_s']:.1f}s"
        )
    total = time.perf_counter() - start_all
    return pd.DataFrame(rows), eval_y, final_prob, total, client_logs, loss_logs


def save_curves(y, prob, prefix, outdir):
    fpr, tpr, _ = roc_curve(y, prob)
    pr, rc, _ = precision_recall_curve(y, prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr)
    ax.plot([0, 1], [0, 1], "--", lw=1)
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title=f"ROC — {prefix}")
    fig.tight_layout()
    fig.savefig(outdir / f"{prefix}_ROC.png", dpi=220)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rc, pr)
    ax.set(xlabel="Recall", ylabel="Precision", title=f"Precision–Recall — {prefix}")
    fig.tight_layout()
    fig.savefig(outdir / f"{prefix}_PR.png", dpi=220)
    plt.close(fig)
    cm = confusion_matrix(y, (prob >= 0.5).astype(int))
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set(
        xticks=[0, 1], yticks=[0, 1],
        xticklabels=["Benign", "Attack"], yticklabels=["Benign", "Attack"],
        xlabel="Predicted", ylabel="Actual", title=f"Confusion matrix — {prefix}",
    )
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(outdir / f"{prefix}_CM.png", dpi=220)
    plt.close(fig)


def summarize(all_rows: pd.DataFrame, outdir: Path):
    # Use independent seed-level final-round observations; never use rounds as independent samples.
    final = all_rows.sort_values("Round").groupby(
        ["Dataset", "Seed", "Method", "Attack", "RequestedMaliciousFraction", "Ablation", "DPSigma"],
        as_index=False,
    ).tail(1)
    final.to_csv(outdir / "seed_level_final_metrics.csv", index=False)
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC", "BalancedAccuracy"]
    grouped = final.groupby(
        ["Dataset", "Method", "Attack", "RequestedMaliciousFraction", "Ablation", "DPSigma"]
    )[metrics].agg(["mean", "std"])
    grouped.to_csv(outdir / "mean_std_summary.csv")
    # Paired Wilcoxon on the same seed for TrustSec-FL vs FedAvg, separately per dataset/attack/p.
    tests = []
    for keys, g in final.groupby(
        ["Dataset", "Attack", "RequestedMaliciousFraction", "Ablation", "DPSigma"]
    ):
        p = g.pivot(index="Seed", columns="Method", values="F1").dropna()
        if {"fedavg", "trustsec"}.issubset(p.columns) and len(p) >= 2:
            try:
                stat, pv = wilcoxon(
                    p["trustsec"], p["fedavg"], alternative="two-sided", method="auto"
                )
            except ValueError:
                stat, pv = np.nan, np.nan
            tests.append({
                "Dataset": keys[0], "Attack": keys[1],
                "RequestedMaliciousFraction": keys[2],
                "Ablation": keys[3], "DPSigma": keys[4],
                "N_paired_seeds": len(p),
                "FedAvg_F1_mean": p.fedavg.mean(),
                "TrustSec_F1_mean": p.trustsec.mean(),
                "Mean_paired_delta": (p.trustsec - p.fedavg).mean(),
                "Wilcoxon_stat": stat, "p_value": pv,
            })
    pd.DataFrame(tests).to_csv(outdir / "paired_seed_significance.csv", index=False)
    return final


def parse_args():
    ap = argparse.ArgumentParser(description="TrustSec-FL extended DGX Spark experiment runner")
    ap.add_argument("--data-dir", type=Path, default=Path("."))
    ap.add_argument("--output-dir", type=Path, default=Path("trustsec_results_parallel"))
    ap.add_argument("--require-gpu", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="Quick pipeline test; NOT for manuscript")
    ap.add_argument("--allow-small-data", action="store_true", help="NOT for manuscript")
    ap.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33, 44, 55])
    ap.add_argument("--clients", type=int, default=6)
    ap.add_argument(
        "--byz-clients", type=int, default=10,
        help="Separate client count for exact 10/20/30 percent Byzantine experiments",
    )
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--local-epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--kappa", type=float, default=0.5)
    ap.add_argument("--poison-scale", type=float, default=1.0)
    ap.add_argument("--test-size", type=float, default=0.20)
    ap.add_argument("--fgsm-epsilon", type=float, default=0.05)
    ap.add_argument(
        "--skip-extended", action="store_true",
        help="Skip ablation, DP-style, FGSM, and cross-dataset experiments",
    )
    ap.add_argument(
        "--strict-row-targets", action="store_true",
        help="Abort if a dataset has fewer minority-class rows than target_rows/2 "
             "(default: use all available rows and record the shortfall)",
    )
    ap.add_argument(
        "--stop-on-dataset-error", dest="continue_on_dataset_error", action="store_false",
        help="Abort the whole run if one dataset fails (default: skip it and continue)",
    )
    # ---- parallel execution ----
    ap.add_argument("--workers", type=int, default=0,
                    help="Parallel worker processes sharing the GPU (0 = auto: min(8, (cores-2)//2))")
    ap.add_argument("--threads-per-worker", type=int, default=2,
                    help="CPU threads per worker for torch/numpy (default 2)")
    ap.add_argument("--num-nodes", type=int, default=1, help="Machines the trial list is split across")
    ap.add_argument("--node-rank", type=int, default=0, help="This machine's index, 0..num-nodes-1")
    ap.add_argument("--merge-only", action="store_true",
                    help="Do not run trials; merge existing shards into CSVs/figures")
    ap.add_argument("--allow-partial-merge", action="store_true",
                    help="Merge even if some trials are missing (NOT for manuscript)")
    ap.add_argument("--benchmark-workers", type=int, nargs="+", default=None,
                    help="Only measure throughput for these worker counts, e.g. 1 4 8 12, and exit")
    ap.add_argument("--benchmark-rounds", type=int, default=3)
    ap.add_argument("--benchmark-dataset", choices=list(DATASETS), default=None)
    return ap.parse_args()


def setup_run(args):
    unknown = [d for d in args.datasets if d not in DATASETS]
    if unknown:
        raise ValueError(f"Unknown dataset(s) {unknown}; choose from {list(DATASETS)}")
    if args.smoke:
        args.seeds = [11, 22]
        args.rounds = 2
        args.local_epochs = 1
        if not args.allow_small_data:
            raise ValueError("SMOKE = True requires ALLOW_SMALL_DATA = True")
    if args.clients < 2 or args.byz_clients < 2:
        raise ValueError("Both client counts must be >=2")

    cfg = argparse.Namespace(
        num_clients=args.clients, rounds=args.rounds, local_epochs=args.local_epochs,
        batch_size=args.batch_size, lr=args.lr, kappa=args.kappa,
        poison_scale=args.poison_scale, test_size=args.test_size,
    )
    byz_cfg = copy.copy(cfg)
    byz_cfg.num_clients = args.byz_clients
    device = gpu_setup(args.require_gpu)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    figdir = out / "figures"
    figdir.mkdir(exist_ok=True)
    manifest = {
        "project": "TrustSec-FL",
        "device": str(device),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "model": "input_dim-128-64-1 MLP; ReLU; dropout=0.2 (input_dim taken from data)",
        "clean_clients": cfg.num_clients,
        "byzantine_clients": byz_cfg.num_clients,
        "rounds": cfg.rounds,
        "local_epochs": cfg.local_epochs,
        "batch_size": cfg.batch_size,
        "learning_rate": cfg.lr,
        "seeds": args.seeds,
        "trust_coefficients": {"alpha": 1 / 3, "beta": 1 / 3, "gamma": 1 / 3},
        "risk_coefficients": {"lambda1": 1 / 3, "lambda2": 1 / 3, "lambda3": 1 / 3},
        "threshold": "mean(scores)-kappa*population_std(scores)",
        "kappa": cfg.kappa,
        "smoke_test": bool(args.smoke),
        "not_for_manuscript": bool(args.smoke or args.allow_small_data),
        "privacy_note": (
            "DP mode clips client model updates to L2=1, uniformly averages them, "
            "and adds Gaussian noise with replacement sensitivity 2C/N. "
            "ApproxEpsilonBasicComposition is a conservative basic-composition estimate "
            "for the Gaussian mechanism at delta=1e-5; verify assumptions and accounting "
            "independently before making formal DP claims."
        ),
        "partition_note": "Stratified random client partition; this is not a non-IID Dirichlet partition.",
        "datasets": list(args.datasets),
    }
    (out / "experiment_config.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"Byzantine runs use N={byz_cfg.num_clients}; malicious counts for 10/20/30% are "
        f"{[round(p * byz_cfg.num_clients) for p in (.1, .2, .3)]}, actual fractions "
        f"{[round(p * byz_cfg.num_clients) / byz_cfg.num_clients for p in (.1, .2, .3)]}."
    )

    import traceback
    return dict(cfg=cfg, byz_cfg=byz_cfg, device=device, out=out, figdir=figdir, manifest=manifest)


def report(args, cfg, byz_cfg, out, figdir, manifest, all_results, dataset_manifest,
           all_client_logs, all_loss_logs, cross_rows, input_dims, datasets, failed_datasets):
    """Merge stage: identical tables and figures to the sequential script."""
    if not all_results:
        raise RuntimeError(
            "No experiment completed: the experiment stage produced no results. "
            "Fix the dataset error(s) above, then re-run."
        )
    result =pd.concat(all_results, ignore_index=True)
    result.to_csv(out / "all_round_results.csv", index=False)
    final = summarize(result, out)
    pd.DataFrame(dataset_manifest).to_csv(out / "dataset_manifest.csv", index=False)
    pd.DataFrame(all_client_logs).to_csv(out / "client_trust_evolution.csv", index=False)
    pd.DataFrame(all_loss_logs).to_csv(out / "client_training_loss_diagnostics.csv", index=False)
    if cross_rows:
        cross = pd.DataFrame(cross_rows)
        cross.to_csv(out / "cross_dataset_generalization.csv", index=False)
        cross.groupby(["TrainDataset", "TestDataset"])[
            ["Accuracy", "F1", "BalancedAccuracy", "ROC_AUC", "PR_AUC"]
        ].agg(["mean", "std"]).to_csv(out / "cross_dataset_summary.csv")

    print("Paired seed significance (TrustSec-FL vs FedAvg):")
    sig_path = out / "paired_seed_significance.csv"
    if sig_path.stat().st_size > 1:
        print(pd.read_csv(sig_path).to_string())
    else:
        print("  (no paired comparisons available)")

    comm_rows = []  # reset so re-running this cell does not duplicate rows
    # Communication estimate: model payload only; control/scalar metadata shown separately.
    # Because input_dim can differ per dataset we report a representative value.
    rep_dim = next(iter(input_dims.values())) if input_dims else 43
    model_bytes = (rep_dim * 128 + 128 + 128 * 64 + 64 + 64 * 1 + 1) * 4  # FP32
    for method in ("fedavg", "trustsec"):
        comm_rows.append({
            "Method": method,
            "Clients": cfg.num_clients,
            "Rounds": cfg.rounds,
            "ModelParameters": model_bytes // 4,
            "BytesPerModel": model_bytes,
            "ClientUploadBytes": model_bytes * cfg.num_clients * cfg.rounds,
            "ServerBroadcastBytes": model_bytes * cfg.num_clients * cfg.rounds,
            "TrustMetadataBytes": (
                cfg.num_clients * 8 * cfg.rounds if method == "trustsec" else 0
            ),
            "TotalEstimatedBytes": (
                2 * model_bytes * cfg.num_clients * cfg.rounds
                + (cfg.num_clients * 8 * cfg.rounds if method == "trustsec" else 0)
            ),
            "Assumption": (
                "FP32 full-model upload and broadcast; excludes protocol headers, "
                "compression, retries, and transport overhead. Parameter count uses "
                f"representative input_dim={rep_dim}."
            ),
        })
    comm_df = pd.DataFrame(comm_rows)
    comm_df.to_csv(out / "communication_cost_comparison.csv", index=False)
    print(comm_df.to_string())

    if not comm_df.empty:
        plot_comm = comm_df.copy()
        plot_comm["TotalEstimatedMB"] = plot_comm["TotalEstimatedBytes"] / (1024.0 ** 2)
        plot_comm["ClientUploadMB"] = plot_comm["ClientUploadBytes"] / (1024.0 ** 2)
        plot_comm["ServerBroadcastMB"] = plot_comm["ServerBroadcastBytes"] / (1024.0 ** 2)
        plot_comm["TrustMetadataMB"] = plot_comm["TrustMetadataBytes"] / (1024.0 ** 2)
        fig, ax = plt.subplots(figsize=(8, 5))
        x = np.arange(len(plot_comm))
        width = 0.58
        ax.bar(x, plot_comm["ClientUploadMB"], width, label="Client uploads")
        ax.bar(
            x, plot_comm["ServerBroadcastMB"], width,
            bottom=plot_comm["ClientUploadMB"], label="Server broadcasts",
        )
        ax.bar(
            x, plot_comm["TrustMetadataMB"], width,
            bottom=plot_comm["ClientUploadMB"] + plot_comm["ServerBroadcastMB"],
            label="Trust metadata",
        )
        ax.set_xticks(x, plot_comm["Method"].str.upper())
        ax.set_ylabel("Estimated communication payload (MiB)")
        ax.set_title("Estimated communication cost per experiment")
        ax.legend()
        for i, total_mb in enumerate(plot_comm["TotalEstimatedMB"]):
            ax.text(i, total_mb, f"{total_mb:.3f} MiB", ha="center", va="bottom")
        fig.tight_layout()
        fig.savefig(figdir / "Communication_cost_comparison.png", dpi=220)
        plt.close(fig)

    trust_df = pd.DataFrame(all_client_logs)
    if not trust_df.empty:
        trust_primary = trust_df[
            (trust_df["Method"] == "trustsec")
            & (trust_df["Attack"] == "none")
            & (trust_df["RequestedMaliciousFraction"] == 0)
        ]
        for dataset_name, dg in trust_primary.groupby("Dataset"):
            client_round = dg.groupby(["Client", "Round"], as_index=False).agg(
                TrustScore=("TrustScore", "mean"),
                RiskScore=("RiskScore", "mean"),
            )
            if not client_round.empty:
                fig, ax = plt.subplots(figsize=(9, 5.5))
                for cid, cg in client_round.groupby("Client"):
                    ax.plot(
                        cg["Round"], cg["TrustScore"], marker="o",
                        linewidth=1.5, markersize=3, label=f"Client {int(cid)}",
                    )
                ax.set(
                    xlabel="Communication round", ylabel="Mean trust score",
                    ylim=(0, 1.02),
                    title=f"Client-level trust evolution — {dataset_name}",
                )
                ax.legend(ncol=2, fontsize=8)
                ax.grid(alpha=.2)
                fig.tight_layout()
                fig.savefig(figdir / f"{dataset_name}_client_trust_evolution.png", dpi=220)
                plt.close(fig)

                trust_matrix = client_round.pivot(
                    index="Client", columns="Round", values="TrustScore"
                ).sort_index()
                risk_matrix = client_round.pivot(
                    index="Client", columns="Round", values="RiskScore"
                ).sort_index()
                fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
                for ax, matrix, title, cmap, vmin, vmax in (
                    (axes[0], trust_matrix, "Trust score", "viridis", 0, 1),
                    (axes[1], risk_matrix, "Risk score", "magma", 0, 1),
                ):
                    im = ax.imshow(
                        matrix.values, aspect="auto", interpolation="nearest",
                        cmap=cmap, vmin=vmin, vmax=vmax,
                    )
                    ax.set_title(title)
                    ax.set_xlabel("Communication round")
                    ax.set_ylabel("Client")
                    ax.set_xticks(np.arange(len(matrix.columns)))
                    ax.set_xticklabels(matrix.columns)
                    ax.set_yticks(np.arange(len(matrix.index)))
                    ax.set_yticklabels([f"Client {int(c)}" for c in matrix.index])
                    fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
                fig.suptitle(f"Client trust and risk heatmaps — {dataset_name}")
                fig.savefig(figdir / f"{dataset_name}_client_trust_risk_heatmap.png", dpi=220)
                plt.close(fig)

    # F1 by round, clean primary experiments only.
    clean = result[
        (result.Attack == "none")
        & (result.RequestedMaliciousFraction == 0)
        & (result.Ablation == "full")
        & (result.DPSigma == 0)
    ]
    for name, g in clean.groupby("Dataset"):
        fig, ax = plt.subplots(figsize=(7, 5))
        for method, gm in g.groupby("Method"):
            curve = gm.groupby("Round").F1.agg(["mean", "std"])
            ax.plot(curve.index, curve["mean"], marker="o", label=method)
            ax.fill_between(
                curve.index,
                curve["mean"] - curve["std"].fillna(0),
                curve["mean"] + curve["std"].fillna(0),
                alpha=.15,
            )
        ax.set(
            xlabel="Communication round", ylabel="F1-score", ylim=(0, 1.02),
            title=f"TrustSec-FL vs FedAvg — {name}",
        )
        ax.legend()
        fig.tight_layout()
        fig.savefig(figdir / f"{name}_F1_rounds.png", dpi=220)
        plt.close(fig)

    # Byzantine degradation curves use actual, not requested, participation fractions.
    byz = final[
        final.Attack.isin(["label_flip", "additive"])
        & (final.Ablation == "full")
        & (final.DPSigma == 0)
    ]
    for attack, g in byz.groupby("Attack"):
        fig, ax = plt.subplots(figsize=(7, 5))
        for method, gm in g.groupby("Method"):
            z = gm.groupby("ActualMaliciousFraction").F1.agg(["mean", "std"])
            ax.errorbar(
                z.index, z["mean"], yerr=z["std"], marker="o", capsize=3, label=method,
            )
        ax.set(
            xlabel="Actual malicious-client fraction", ylabel="F1-score", ylim=(0, 1.02),
            title=f"Byzantine robustness — {attack}",
        )
        ax.legend()
        fig.tight_layout()
        fig.savefig(figdir / f"Byzantine_{attack}_F1.png", dpi=220)
        plt.close(fig)

    # Local training-loss convergence
    lossdf = pd.DataFrame(all_loss_logs)
    if not lossdf.empty:
        for name, g in lossdf[lossdf.Method == "trustsec"].groupby("Dataset"):
            round_curve = g.groupby("Round").MeanTrainingLoss.agg(["mean", "std"])
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.plot(round_curve.index, round_curve["mean"], marker="o")
            ax.fill_between(
                round_curve.index,
                round_curve["mean"] - round_curve["std"].fillna(0),
                round_curve["mean"] + round_curve["std"].fillna(0),
                alpha=.18,
            )
            ax.set(
                xlabel="Communication round",
                ylabel="Mean local BCE training loss",
                title=f"Training-loss convergence by round — {name}",
            )
            fig.tight_layout()
            fig.savefig(figdir / f"{name}_training_loss_by_round.png", dpi=220)
            plt.close(fig)
            epoch_curve = g.groupby("LocalEpoch").MeanTrainingLoss.agg(["mean", "std"])
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.plot(epoch_curve.index, epoch_curve["mean"], marker="o")
            ax.fill_between(
                epoch_curve.index,
                epoch_curve["mean"] - epoch_curve["std"].fillna(0),
                epoch_curve["mean"] + epoch_curve["std"].fillna(0),
                alpha=.18,
            )
            ax.set(
                xlabel="Local training epoch",
                ylabel="Mean BCE training loss",
                title=f"Training-loss convergence by local epoch — {name}",
            )
            fig.tight_layout()
            fig.savefig(figdir / f"{name}_training_loss_by_epoch.png", dpi=220)
            plt.close(fig)

    # Ablation summary
    ab = final[
        (final.Method == "trustsec")
        & (final.Attack == "none")
        & (final.DPSigma == 0)
    ]
    if not ab.empty:
        ab.groupby(["Dataset", "Ablation"])[
            ["F1", "BalancedAccuracy", "ROC_AUC", "PR_AUC", "ApproxEpsilonBasicComposition"]
        ].agg(["mean", "std"]).to_csv(out / "ablation_summary.csv")
    dp = final[
        (final.Method == "trustsec")
        & (final.Attack == "none")
        & (final.DPSigma > 0)
    ]
    if not dp.empty:
        dp.groupby(["Dataset", "DPSigma"])[
            ["F1", "BalancedAccuracy", "ROC_AUC", "PR_AUC", "ApproxEpsilonBasicComposition"]
        ].agg(["mean", "std"]).to_csv(out / "dp_noise_comparison.csv")

    # FGSM summary and clean-vs-adversarial robustness figure
    fgcols = [c for c in final.columns if c.startswith("FGSM_")]
    if fgcols:
        fg = final[
            (final.Method == "trustsec")
            & (final.Attack == "none")
            & (final.DPSigma == 0)
            & (final.Ablation == "full")
        ]
        fg.groupby("Dataset")[fgcols].agg(["mean", "std"]).to_csv(
            out / "fgsm_robustness_summary.csv"
        )
        if not fg.empty:
            vals = fg.groupby("Dataset")[["F1", "FGSM_F1"]].mean()
            fig, ax = plt.subplots(figsize=(8, 5))
            vals.plot(kind="bar", ax=ax)
            ax.set(
                xlabel="Dataset", ylabel="F1-score", ylim=(0, 1.02),
                title=f"Clean vs FGSM robustness (epsilon={args.fgsm_epsilon})",
            )
            ax.legend(["Clean F1", "FGSM F1"])
            fig.tight_layout()
            fig.savefig(figdir / "FGSM_clean_vs_adversarial.png", dpi=220)
            plt.close(fig)

    # Ablation comparison figure
    if not ab.empty:
        av = ab.groupby("Ablation").F1.agg(["mean", "std"])
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(av.index, av["mean"], yerr=av["std"].fillna(0), capsize=3)
        ax.set(
            xlabel="Trust-score configuration", ylabel="F1-score", ylim=(0, 1.02),
            title="TrustSec-FL ablation study",
        )
        fig.tight_layout()
        fig.savefig(figdir / "TrustSec_ablation_F1.png", dpi=220)
        plt.close(fig)

    # DP noise comparison figure
    if not dp.empty:
        dv = dp.groupby("DPSigma").F1.agg(["mean", "std"])
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.errorbar(dv.index, dv["mean"], yerr=dv["std"], marker="o", capsize=3)
        ax.set(
            xlabel="Gaussian noise multiplier", ylabel="F1-score", ylim=(0, 1.02),
            title="Client-level DP noise–utility comparison",
        )
        fig.tight_layout()
        fig.savefig(figdir / "DP_noise_utility.png", dpi=220)
        plt.close(fig)

    # Cross-dataset generalization heatmap
    if cross_rows:
        heat = pd.DataFrame(cross_rows).groupby(
            ["TrainDataset", "TestDataset"]
        ).F1.mean().unstack()
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(heat.values, vmin=0, vmax=1, cmap="viridis")
        fig.colorbar(im, ax=ax, label="F1-score")
        ax.set_xticks(range(len(heat.columns)), heat.columns, rotation=35, ha="right")
        ax.set_yticks(range(len(heat.index)), heat.index)
        ax.set(
            xlabel="Test dataset", ylabel="Training dataset",
            title="Cross-dataset generalization (mean F1)",
        )
        for i in range(len(heat.index)):
            for j in range(len(heat.columns)):
                if np.isfinite(heat.values[i, j]):
                    ax.text(
                        j, i, f"{heat.values[i, j]:.3f}",
                        ha="center", va="center", color="white",
                    )
        fig.tight_layout()
        fig.savefig(figdir / "Cross_dataset_F1_heatmap.png", dpi=220)
        plt.close(fig)

    manifest.update({
        "completed_round_rows": int(len(result)),
        "completed_datasets": list(datasets),
        "failed_datasets": failed_datasets,
        "strict_row_targets": args.strict_row_targets,
        "row_target_shortfalls": {
            r["Dataset"]: {"target_per_class": r["TargetPerClass"], "used_per_class": r["UsedPerClass"]}
            for r in dataset_manifest if not r["TargetMet"]
        },
        "completed_dataset_count": len(dataset_manifest),
        "finished_unix_time": time.time(),
        "extended_analyses_enabled": not args.skip_extended,
        "byzantine_requested_fractions": [.1, .2, .3],
        "byzantine_actual_fractions": sorted(set(
            [round(round(p * byz_cfg.num_clients) / byz_cfg.num_clients, 6)
             for p in (.1, .2, .3)]
        )),
        "communication_estimate": "FP32 model payload; excludes headers/compression/retries",
        "fgsm_epsilon": args.fgsm_epsilon,
        "dp_sigma_values": [.5, 1.0] if not args.skip_extended else [],
        "dp_clip_norm": 1.0,
        "dp_delta": 1e-5,
        "input_dims": input_dims,
    })
    (out / "experiment_config.json").write_text(json.dumps(manifest, indent=2))
    print("\nCOMPLETE. Results:", out.resolve())
    print(
        "Outputs include main metrics, ablation, DP-style noise, FGSM, "
        "cross-dataset, communication, client trust and loss diagnostics."
    )
    if args.smoke or args.allow_small_data:
        print("WARNING: smoke/small-data run is NOT FOR MANUSCRIPT.")

    # Console summary of the key result tables.
    print("\nMean ± std of final-round metrics:")
    print(pd.read_csv(out / "mean_std_summary.csv", header=[0, 1], index_col=list(range(6))).to_string())
    print("\nDataset row targets:")
    print(pd.read_csv(out / "dataset_manifest.csv")[
        ["Dataset", "file", "rows", "features", "TargetPerClass", "UsedPerClass", "TargetMet"]
    ].to_string())
    print("\nFigures written to:", figdir.resolve())


# ---------------------------------------------------------------------------
# Parallel execution layer
# ---------------------------------------------------------------------------
# Every federated trial (dataset x experiment x seed x method) is independent and
# re-seeds itself inside run_trial(), so trials can run in any order, in any process,
# on any node, and produce the same numbers as the sequential script. Each finished
# trial is written to <output-dir>/shards/<task-id>.pkl; a final merge stage rebuilds
# every CSV and figure of the sequential script from the shards.

def recommended_workers() -> int:
    """Default worker count: one busy CPU core per worker (Python + CUDA launches),
    two cores kept for the OS / Jupyter / parent, capped at 8 because beyond that the
    single GB10 GPU time-slices between CUDA contexts and throughput stops scaling.
    Measure on your machine with --benchmark-workers."""
    cores = os.cpu_count() or 4
    return max(1, min(8, (cores - 2) // 2))


def run_config(args, byz: bool = False):
    return argparse.Namespace(
        num_clients=args.byz_clients if byz else args.clients, rounds=args.rounds,
        local_epochs=args.local_epochs, batch_size=args.batch_size, lr=args.lr,
        kappa=args.kappa, poison_scale=args.poison_scale, test_size=args.test_size,
    )


FINGERPRINT_KEYS = (
    "clients", "byz_clients", "rounds", "local_epochs", "batch_size", "lr", "kappa",
    "poison_scale", "test_size", "fgsm_epsilon", "smoke", "allow_small_data",
    "strict_row_targets",
)


def task_fingerprint(args, shas) -> str:
    """Identifies the settings + data a shard was produced with; stale shards are re-run."""
    blob = {k: getattr(args, k) for k in FINGERPRINT_KEYS}
    blob["data"] = shas
    return hashlib.sha256(json.dumps(blob, sort_keys=True, default=str).encode()).hexdigest()[:16]


def prepare_datasets(args, names, cache_dir: Path):
    """Load each dataset once in the parent and cache X/y as .npy for the workers."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    metas, failed = {}, {}
    for name in names:
        try:
            X, y, meta = load_dataset(
                name, args.data_dir, args.allow_small_data, args.smoke, args.strict_row_targets
            )
        except Exception as exc:
            if not args.continue_on_dataset_error:
                raise
            failed[name] = f"{type(exc).__name__}: {exc}"
            print("\n" + "!" * 78)
            print(f"DATASET {name} FAILED and was skipped: {failed[name]}")
            traceback.print_exc()
            print("!" * 78)
            continue
        np.save(cache_dir / f"{name}_X.npy", X)
        np.save(cache_dir / f"{name}_y.npy", y)
        metas[name] = meta
        print(
            f"DATASET {name}: X={X.shape}; attack_rate={y.mean():.4f}; "
            f"SHA256={meta['sha256'][:16]}...; features={meta['features']}"
        )
    return metas, failed


def build_tasks(args, metas):
    """Same experiment grid, in the same order, as the sequential script."""
    tasks = []

    def add(**t):
        t.setdefault("method", "trustsec")
        t.setdefault("attack", "none")
        t.setdefault("frac", 0.0)
        t.setdefault("ablation", "full")
        t.setdefault("dp_sigma", 0.0)
        t.setdefault("target", None)
        t["id"] = "__".join(
            str(t[k]) for k in
            ("dataset", "kind", "method", "attack", "frac", "ablation", "dp_sigma", "target", "seed")
        )
        t["order"] = len(tasks)
        # Relative cost ~ local training steps; Byzantine runs have more, smaller clients.
        t["cost"] = metas[t["dataset"]]["rows"] * (1.15 if t["kind"] == "byzantine" else 1.0)
        tasks.append(t)

    names = list(metas)
    for name in names:
        for seed in args.seeds:
            for method in ("fedavg", "trustsec"):
                add(dataset=name, kind="clean", seed=seed, method=method)
        for attack in ("label_flip", "additive"):
            for frac in (.10, .20, .30):
                for seed in args.seeds:
                    for method in ("fedavg", "trustsec"):
                        add(dataset=name, kind="byzantine", seed=seed, method=method,
                            attack=attack, frac=frac)
        if not args.skip_extended:
            for ablation in ("no_cosine", "no_divergence", "no_loss_variance"):
                for seed in args.seeds:
                    add(dataset=name, kind="ablation", seed=seed, ablation=ablation)
            for sigma in (0.5, 1.0):
                for seed in args.seeds:
                    add(dataset=name, kind="dp", seed=seed, dp_sigma=sigma)
    if not args.skip_extended and len(names) > 1:
        for source in names:
            for target in names:
                if source == target:
                    continue
                ds, dt = metas[source]["features"], metas[target]["features"]
                if ds != dt:
                    print(f"[cross-dataset] Skipping {source} → {target}: feature dim mismatch ({ds} vs {dt})")
                    continue
                for seed in args.seeds:
                    add(dataset=source, kind="cross", seed=seed, target=target)
    return tasks


# ----------------------------- worker side ---------------------------------
_W = {}


def _init_worker(args_dict, cache_dir, figdir, log_dir):
    args = argparse.Namespace(**args_dict)
    log = open(Path(log_dir) / f"worker_{os.getpid()}.log", "a", buffering=1)
    sys.stdout = log
    sys.stderr = log
    warnings.filterwarnings("ignore", category=FutureWarning)
    torch.set_num_threads(max(1, args.threads_per_worker))
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.zeros(1, device=dev).sum().item()  # create the CUDA context up front
    _W.update(args=args, device=dev, cache_dir=Path(cache_dir), figdir=Path(figdir), data={})


def _data(name):
    if name not in _W["data"]:
        c = _W["cache_dir"]
        _W["data"][name] = (np.load(c / f"{name}_X.npy"), np.load(c / f"{name}_y.npy"))
    return _W["data"][name]


def _cross_eval_set(Xt, yt):
    n = min(len(yt), max(2000, int(0.2 * len(yt))))
    rng = np.random.default_rng(4401)
    i0 = np.where(yt == 0)[0]
    i1 = np.where(yt == 1)[0]
    ne = min(n // 2, len(i0), len(i1))
    ix = np.concatenate([rng.choice(i0, ne, False), rng.choice(i1, ne, False)])
    return Xt[ix], yt[ix]


def run_task(task, fingerprint, shard_dir):
    t0 = time.perf_counter()
    args, device = _W["args"], _W["device"]
    X, y = _data(task["dataset"])
    cfg = run_config(args, byz=task["kind"] == "byzantine")
    eval_data = _cross_eval_set(*_data(task["target"])) if task["kind"] == "cross" else None
    is_clean_trustsec = task["kind"] == "clean" and task["method"] == "trustsec"
    print(f"\n=== START {task['id']}", flush=True)
    df, ey, prob, _, cl, ll = run_trial(
        task["dataset"], X, y, task["seed"], cfg, device, method=task["method"],
        byz_fraction=task["frac"], attack=task["attack"], ablation=task["ablation"],
        dp_sigma=task["dp_sigma"], eval_data=eval_data,
        fgsm_epsilon=args.fgsm_epsilon if is_clean_trustsec else 0, input_dim=X.shape[1],
    )
    if is_clean_trustsec:
        save_curves(ey, prob, f"{task['dataset']}_seed{task['seed']}_TrustSec", _W["figdir"])
    cross_row = None
    if task["kind"] == "cross":
        final_row = df.iloc[-1].to_dict()
        cross_row = {
            "TrainDataset": task["dataset"], "TestDataset": task["target"], "Seed": task["seed"],
            **{k: final_row[k] for k in ("Accuracy", "F1", "BalancedAccuracy", "ROC_AUC", "PR_AUC")},
        }
    secs = time.perf_counter() - t0
    shard = {
        "task": task, "fingerprint": fingerprint,
        # Cross-dataset trials only contribute their final metrics (as in the sequential script).
        "rows": None if task["kind"] == "cross" else df,
        "client_logs": cl, "loss_logs": ll, "cross_row": cross_row, "seconds": secs,
    }
    path = Path(shard_dir) / f"{task['id']}.pkl"
    tmp = path.parent / (path.name + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(shard, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)  # atomic: a crash never leaves a half-written shard
    print(f"=== DONE {task['id']} in {secs:.1f}s", flush=True)
    return task["id"], secs, float(df.iloc[-1]["F1"])


def _warm(_):
    time.sleep(0.5)  # make sure every worker in the pool starts and initialises
    return os.getpid()


def _bench_task(dataset, rounds):
    args = _W["args"]
    X, y = _data(dataset)
    cfg = run_config(args)
    cfg.rounds = rounds
    t0 = time.perf_counter()
    run_trial(dataset, X, y, 11, cfg, _W["device"], method="trustsec", input_dim=X.shape[1])
    return time.perf_counter() - t0


# ----------------------------- parent side ---------------------------------
def _make_pool(n, args, cache_dir, figdir, log_dir):
    return ProcessPoolExecutor(
        max_workers=n, mp_context=mp.get_context("spawn"), initializer=_init_worker,
        initargs=(vars(args), str(cache_dir), str(figdir), str(log_dir)),
    )


def _fmt(sec):
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


def _load_shard(path):
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def run_benchmark(args, ctx, cache_dir, log_dir):
    name = args.benchmark_dataset or args.datasets[0]
    metas, _ = prepare_datasets(args, [name], cache_dir)
    if name not in metas:
        raise RuntimeError(f"Benchmark dataset {name} could not be loaded.")
    print(
        f"\nBENCHMARK on {name}: each worker count runs 2 trials per worker "
        f"({args.benchmark_rounds} rounds, {args.local_epochs} local epochs, {args.clients} clients)."
    )
    rows = []
    for n in sorted(set(args.benchmark_workers)):
        with _make_pool(n, args, cache_dir, ctx["figdir"], log_dir) as ex:
            list(ex.map(_warm, range(n)))
            t0 = time.perf_counter()
            futs = [ex.submit(_bench_task, name, args.benchmark_rounds) for _ in range(2 * n)]
            per_trial = [f.result() for f in futs]
            wall = time.perf_counter() - t0
        tput = 2 * n / wall * 3600
        rows.append({"Workers": n, "WallSeconds": round(wall, 1),
                     "MeanTrialSeconds": round(float(np.mean(per_trial)), 1),
                     "TrialsPerHour": round(tput, 1)})
        print(f"  workers={n:3d}  wall={wall:7.1f}s  mean trial={np.mean(per_trial):6.1f}s  "
              f"throughput={tput:8.1f} trials/h", flush=True)
    bench = pd.DataFrame(rows)
    bench["Speedup"] = (bench["TrialsPerHour"] / bench["TrialsPerHour"].iloc[0]).round(2)
    best = bench.iloc[0]
    for _, r in bench.iloc[1:].iterrows():
        if r["TrialsPerHour"] >= 1.10 * best["TrialsPerHour"]:  # keep adding workers while it helps >=10%
            best = r
    bench.to_csv(ctx["out"] / "worker_benchmark.csv", index=False)
    print("\n" + bench.to_string(index=False))
    if int(best["Workers"]) == int(bench["Workers"].max()):
        why = "throughput was still rising at the largest count tested; try higher counts too"
    else:
        why = "adding more workers gave <10% extra throughput"
    print(f"\nRECOMMENDED: --workers {int(best['Workers'])} ({why}). "
          f"Saved {ctx['out'] / 'worker_benchmark.csv'}")


def main():
    args = parse_args()
    ctx = setup_run(args)
    out, figdir = ctx["out"], ctx["figdir"]
    cache_dir, shard_dir, log_dir = out / "cache", out / "shards", out / "logs"
    for d in (cache_dir, shard_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)
    if not (0 <= args.node_rank < args.num_nodes):
        raise ValueError("--node-rank must be in [0, --num-nodes)")

    if args.benchmark_workers:
        run_benchmark(args, ctx, cache_dir, log_dir)
        return

    metas, failed_datasets = prepare_datasets(args, args.datasets, cache_dir)
    if not metas:
        raise RuntimeError("No dataset could be loaded; fix the errors above and re-run.")
    tasks = build_tasks(args, metas)
    fps = {
        t["id"]: task_fingerprint(args, [metas[t["dataset"]]["sha256"]]
                                  + ([metas[t["target"]]["sha256"]] if t["target"] else []))
        for t in tasks
    }

    def shard_ok(t):
        s = _load_shard(shard_dir / f"{t['id']}.pkl")
        return s is not None and s.get("fingerprint") == fps[t["id"]]

    # Longest-processing-time-first ordering balances the pool; nodes take every k-th task.
    by_cost = sorted(tasks, key=lambda t: (-t["cost"], t["order"]))
    my_tasks = by_cost[args.node_rank::args.num_nodes]
    todo = [] if args.merge_only else [t for t in my_tasks if not shard_ok(t)]
    n_workers = min(args.workers or recommended_workers(), max(len(todo), 1))
    run_msg = (f"{len(todo)} to run with {n_workers} parallel worker(s) "
               f"[{os.cpu_count()} CPU cores, {args.threads_per_worker} thread(s)/worker]"
               if todo else "nothing left to run")
    print(
        f"\nPLAN: {len(tasks)} trials in total; node {args.node_rank + 1}/{args.num_nodes} owns "
        f"{len(my_tasks)}; {len(my_tasks) - len(todo)} already done (resumed); {run_msg}."
    )
    print(f"Per-trial round logs: {log_dir}/worker_<pid>.log", flush=True)

    failures = {}
    if todo:
        t_start = time.perf_counter()
        done = 0
        try:
            with _make_pool(n_workers, args, cache_dir, figdir, log_dir) as ex:
                futs = {ex.submit(run_task, t, fps[t["id"]], str(shard_dir)): t for t in todo}
                for fut in as_completed(futs):
                    t = futs[fut]
                    done += 1
                    try:
                        _, secs, f1 = fut.result()
                        msg = f"F1={f1:.4f} ({secs:.0f}s)"
                    except Exception as exc:
                        failures[t["id"]] = f"{type(exc).__name__}: {exc}"
                        msg = f"FAILED: {failures[t['id']]}"
                    el = time.perf_counter() - t_start
                    eta = el / done * (len(todo) - done)
                    print(
                        f"[{done:4d}/{len(todo)}] {t['dataset']:18s} {t['kind']:9s} {t['method']:8s} "
                        f"{t['attack']:10s} p={t['frac']:.2f} {t['ablation']:16s} dp={t['dp_sigma']:.1f} "
                        f"{('→' + t['target']) if t['target'] else '':20s} seed={t['seed']}  {msg}  "
                        f"| elapsed {_fmt(el)}  ~ETA {_fmt(eta)}",
                        flush=True,
                    )
        except BrokenProcessPool as exc:
            print(f"\nWORKER POOL CRASHED ({exc}). Finished trials are saved; re-run the same "
                  "command to resume (consider fewer --workers if memory ran out).")
            raise
        print(f"\nNode finished {len(todo) - len(failures)}/{len(todo)} trials in "
              f"{_fmt(time.perf_counter() - t_start)}.")
    if failures:
        (out / f"failed_tasks_node{args.node_rank}.json").write_text(json.dumps(failures, indent=2))
        print(f"{len(failures)} trial(s) FAILED (see {out}/failed_tasks_node{args.node_rank}.json "
              "and logs/). Re-run the same command to retry only those trials.")
        sys.exit(1)

    # ------------------------------- merge -------------------------------------
    missing = [t for t in tasks if not shard_ok(t)]
    if missing:
        if args.num_nodes > 1 and not args.merge_only:
            print(
                f"\nThis node is done. {len(missing)} trials belong to other nodes. When all nodes "
                f"have finished, put every node's {shard_dir.name}/ files into one {shard_dir} and run "
                "the same command once with --merge-only."
            )
            return
        if not args.allow_partial_merge:
            print(f"\n{len(missing)} of {len(tasks)} trials have no result yet, e.g. {missing[0]['id']}. "
                  "Run them first (same command without --merge-only), or pass "
                  "--allow-partial-merge (NOT for manuscript: paired statistics need every seed).")
            sys.exit(1)
    shards = [_load_shard(shard_dir / f"{t['id']}.pkl") for t in tasks if t not in missing]
    all_results, all_client_logs, all_loss_logs, cross_rows = [], [], [], []
    for s in shards:
        if s["rows"] is not None:
            all_results.append(s["rows"])
        all_client_logs.extend(s["client_logs"])
        all_loss_logs.extend(s["loss_logs"])
        if s["cross_row"] is not None:
            cross_rows.append(s["cross_row"])
    total_gpu_seconds = sum(s["seconds"] for s in shards)
    ctx["manifest"]["parallel"] = {
        "workers_last_run": n_workers if todo else None, "threads_per_worker": args.threads_per_worker,
        "num_nodes": args.num_nodes, "trials": len(tasks), "merged_trials": len(shards),
        "partial_merge": bool(missing), "sum_of_trial_seconds": round(total_gpu_seconds, 1),
    }
    print(f"\nMERGING {len(shards)} trial results (sum of trial times {_fmt(total_gpu_seconds)}).")
    report(
        args, ctx["cfg"], ctx["byz_cfg"], out, figdir, ctx["manifest"], all_results,
        [{"Dataset": n, **m} for n, m in metas.items()], all_client_logs, all_loss_logs,
        cross_rows, {n: m["features"] for n, m in metas.items()}, list(metas), failed_datasets,
    )


if __name__ == "__main__":
    main()
