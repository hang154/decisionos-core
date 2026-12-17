"""TimeCut Sequence Encoder v2. Train on a DecisionTrace corpus with PyTorch 2.4+."""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
import torch.nn.functional as F

from . import atomic_write, run_cli, sha256, single_writer
from .corpus_builder import FEATURES, LABELS, SPLITS

HEADS = ("vol_logit", "dd_logit", "anom_logit", "fwd_vol_pred")


class _Block(nn.Module):
    def __init__(self, width, heads, hidden, dropout):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.out = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, width),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        b, t, d = x.shape
        qkv = self.qkv(self.norm(x)).view(b, t, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        z = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.drop.p if self.training else 0.0
        )
        x = x + self.drop(self.out(z.transpose(1, 2).reshape(b, t, d)))
        return x + self.ff(x)


class TimeCutSequenceEncoder(nn.Module):
    def __init__(
        self, d_in=12, d_model=256, nhead=8, num_layers=6, dim_feedforward=1024, dropout=0.1, embed_dim=128
    ):
        super().__init__()
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead")
        self.register_buffer("mean", torch.zeros(d_in))
        self.register_buffer("std", torch.ones(d_in))
        self.project = nn.Linear(d_in, d_model)
        self.position = nn.Parameter(torch.randn(1, 20, d_model) * 0.02)
        self.blocks = nn.Sequential(
            *[_Block(d_model, nhead, dim_feedforward, dropout) for _ in range(num_layers)]
        )
        self.regime = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, embed_dim))
        self.heads = nn.Linear(embed_dim, 4)

    def encode_steps(self, x):
        x = self.project((x - self.mean) / self.std)
        return self.blocks(x + self.position[:, : x.size(1)].to(x.dtype))

    def forward(self, x):
        features = self.regime(self.encode_steps(x)[:, -1])
        logits = self.heads(features).float()
        return dict(
            vol_logit=logits[:, 0],
            dd_logit=logits[:, 1],
            anom_logit=logits[:, 2],
            fwd_vol_pred=F.softplus(logits[:, 3]) * 0.025,
            embedding=F.normalize(features.float(), dim=-1),
        )


def load_tensors(corpus_dir):
    path = Path(corpus_dir) / "timecut_tensors.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as arrays:
            x = arrays["X"]
            y = np.column_stack([arrays[k] for k in LABELS])
            split, dates = arrays["split"], arrays["cutoff_date"]
            if "feature_names" in arrays and tuple(arrays["feature_names"]) != FEATURES:
                raise ValueError("Unexpected feature order")
    else:
        table = pq.read_table(
            path.with_name("timeseries_windows.parquet"),
            columns=["seq_features", "split", "cutoff_date", *LABELS],
        )
        x = table["seq_features"].combine_chunks().flatten().flatten().to_numpy().reshape(-1, 20, 12)
        split = table["split"].to_numpy().astype(str)
        dates = table["cutoff_date"].to_numpy()
        y = np.column_stack([table[k].to_numpy() for k in LABELS])
    dates = dates.astype("datetime64[D]")
    expected = np.where(
        dates < np.datetime64("2024-01-01"),
        "train",
        np.where(dates < np.datetime64("2024-10-01"), "val", "test"),
    )
    if (
        not np.array_equal(split, expected)
        or np.isnat(dates).any()
        or set(split) != set(SPLITS)
        or len(split) != len(x)
    ):
        raise ValueError("Missing or inconsistent chronological split")
    if (
        x.shape != (len(y), 20, 12)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or not np.isin(y[:, :3], [0, 1]).all()
        or (y[:, 3] < 0).any()
    ):
        raise ValueError("Invalid sequence or target")
    return x.astype(np.float32, copy=False), y.astype(np.float32), split


def _metrics(y, prob, forecast):
    label, vol = y[:, 0], y[:, 3]
    corr = None
    if np.ptp(forecast) and np.ptp(vol):
        corr = float(spearmanr(vol, forecast).statistic)
    return dict(
        auroc=float(roc_auc_score(label, prob)) if np.ptp(label) else None,
        brier=float(brier_score_loss(label, prob)),
        f1=float(f1_score(label, prob >= 0.5, zero_division=0)),
        spearman=corr,
        n=len(y),
    )


def _baselines(x, y, train, test):
    last = x[:, -1]
    results = {}
    for name, data in (("Persistence/EWMA", last[:, [5]]), ("Ridge/Logistic", last)):
        scaler = StandardScaler()
        a = scaler.fit_transform(data[train].astype("float64"))
        b = scaler.transform(data[test].astype("float64"))
        labels = y[train, 0]
        if np.ptp(labels):
            prob = LogisticRegression(max_iter=500).fit(a, labels).predict_proba(b)[:, 1]
        else:
            prob = np.full(len(b), labels[0])
        forecast = (
            data[test, 0] if name == "Persistence/EWMA" else Ridge(alpha=1.0).fit(a, y[train, 3]).predict(b)
        )
        results[name] = _metrics(y[test], prob, forecast)
    return results


def _epoch(model, x, y, indices, batch_size, optimizer=None):
    train = optimizer is not None
    model.train(train)
    if train:
        indices = indices[torch.randperm(len(indices), device=x.device)]
    loss_sum = x.new_zeros(())
    predictions = []
    use_cuda = x.is_cuda
    with torch.set_grad_enabled(train):
        for batch in indices.split(batch_size):
            inputs, targets = x.index_select(0, batch), y.index_select(0, batch)
            if train:
                optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                out = model(inputs)
                cls = torch.stack([out[k] for k in HEADS[:3]], dim=1)
                reg = out["fwd_vol_pred"]
                loss = F.binary_cross_entropy_with_logits(cls, targets[:, :3]) + F.smooth_l1_loss(
                    reg * 40, targets[:, 3] * 40
                )
            if train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
                optimizer.step()
            loss_sum += loss.detach() * len(batch)
            predictions.append(torch.cat((cls.detach().sigmoid(), reg.detach()[:, None]), 1))
    # Only epoch-sized transfers. No scalar reads, synchronization or logging inside a step.
    predictions = torch.cat(predictions).cpu().numpy()
    truth = y.index_select(0, indices).cpu().numpy()
    value = float(loss_sum.cpu()) / len(indices)
    if not math.isfinite(value):
        raise FloatingPointError("Non-finite epoch loss")
    metrics = _metrics(truth, predictions[:, 0], predictions[:, 3])
    for i, key in enumerate(("drawdown_auroc", "anomaly_auroc"), 1):
        metrics[key] = float(roc_auc_score(truth[:, i], predictions[:, i])) if np.ptp(truth[:, i]) else None
    return value, metrics


def _save_json(path, value):
    atomic_write(path, lambda f: f.write(json.dumps(value, indent=2, allow_nan=False).encode()))


def _save_history(out, history):
    atomic_write(
        out / "train_history.jsonl",
        lambda f: f.writelines((json.dumps(row, allow_nan=False) + "\n").encode() for row in history),
    )


def train(
    corpus_dir,
    out_dir,
    epochs=25,
    batch_size=2048,
    vram_fraction=None,
    device="auto",
    lr=3e-4,
    seed=50268,
    d_model=256,
    nhead=8,
    num_layers=6,
    dim_feedforward=1024,
    dropout=0.1,
    embed_dim=128,
    resume=False,
):
    started = time.monotonic()
    if min(epochs, batch_size) <= 0 or (vram_fraction is not None and not 0 < vram_fraction <= 1):
        raise ValueError("Invalid epochs, batch size or VRAM fraction")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    cuda = dev.type == "cuda"
    hardware = dict(
        device=str(dev),
        gpu_name=None,
        gpu_uuid=None,
        torch_version=str(torch.__version__),
        vram_fraction=vram_fraction,
        precision="bf16" if cuda else "fp32",
    )
    if cuda:
        torch.cuda.set_device(dev.index if dev.index is not None else torch.cuda.current_device())
        if vram_fraction is not None:
            torch.cuda.set_per_process_memory_fraction(vram_fraction, dev)
        properties = torch.cuda.get_device_properties(dev)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("TimeCut GPU training requires BF16 support")
        hardware.update(
            gpu_name=properties.name,
            gpu_uuid=str(properties.uuid),
            total_vram_mb=properties.total_memory / 2**20,
            free_vram_mb=torch.cuda.mem_get_info(dev)[0] / 2**20,
        )
        torch.cuda.reset_peak_memory_stats(dev)
    torch.manual_seed(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    best_path = out / "timecut_v2_best.pt"
    last_path = out / "timecut_v2_last.pt"
    source = Path(corpus_dir) / "timecut_tensors.npz"
    if not source.exists():
        source = source.with_name("timeseries_windows.parquet")
    config = dict(
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        embed_dim=embed_dim,
    )
    run = dict(
        model_config=config,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        input_sha256=sha256(source),
        device=str(dev),
    )
    features, targets, split = load_tensors(corpus_dir)
    indices = {s: np.flatnonzero(split == s) for s in SPLITS}
    model = TimeCutSequenceEncoder(**config)
    # Statistics are fit on the training set only and travel with the weights.
    samples = features[indices["train"]].reshape(-1, len(FEATURES))
    model.mean.copy_(torch.from_numpy(samples.mean(0, dtype=np.float64)))
    model.std.copy_(torch.from_numpy(samples.std(0, dtype=np.float64).clip(min=1e-6)))
    del samples
    model.to(dev)
    x, y = torch.as_tensor(features, device=dev), torch.as_tensor(targets, device=dev)
    batches = {s: torch.as_tensor(idx, device=dev) for s, idx in indices.items()}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, fused=cuda)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    history, best, previous_time = [], math.inf, 0.0
    best_bytes = None
    if resume and last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        best_bytes = state["best_bytes"]
        if state["run"] != run or hashlib.sha256(best_bytes).hexdigest() != state["best_sha256"]:
            raise ValueError("Resume configuration, source or checkpoint hash mismatch")
        if not best_path.exists() or sha256(best_path) != state["best_sha256"]:
            atomic_write(best_path, lambda f: f.write(best_bytes))
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        history, best, previous_time = state["history"], state["best"], state["elapsed"]
        torch.set_rng_state(state["rng"])
        if cuda:
            torch.cuda.set_rng_state(state["cuda_rng"], dev)
        del state
        _save_history(out, history)
    for epoch in range(len(history) + 1, epochs + 1):
        t0 = time.monotonic()
        train_loss, train_metrics = _epoch(model, x, y, batches["train"], batch_size, opt)
        train_seconds = time.monotonic() - t0
        val_loss, val_metrics = _epoch(model, x, y, batches["val"], batch_size)
        history.append(
            dict(
                epoch=epoch,
                lr=opt.param_groups[0]["lr"],
                train_loss=train_loss,
                val_loss=val_loss,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                train_seconds=train_seconds,
            )
        )
        schedule.step()
        if val_loss < best:
            best = val_loss
            snapshot = dict(
                model=model.state_dict(),
                model_config=config,
                epoch=epoch,
                val_loss=val_loss,
                features=FEATURES,
            )
            stream = io.BytesIO()
            torch.save(snapshot, stream)
            best_bytes = stream.getvalue()
            atomic_write(best_path, lambda f: f.write(best_bytes))
        state = dict(
            run=run,
            history=history,
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            scheduler=schedule.state_dict(),
            best=best,
            best_bytes=best_bytes,
            best_sha256=sha256(best_path),
            elapsed=previous_time + time.monotonic() - started,
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(dev) if cuda else None,
        )
        atomic_write(last_path, lambda f: torch.save(state, f))
        _save_history(out, history)
    checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    _, test = _epoch(model, x, y, batches["test"], batch_size)
    results = _baselines(features, targets, indices["train"], indices["test"])
    results["TimeCut v2"] = test
    elapsed = previous_time + time.monotonic() - started
    n_train = len(indices["train"]) * epochs
    train_time = sum(row["train_seconds"] for row in history)
    report = dict(
        hardware=hardware,
        run=run,
        elapsed_seconds=elapsed,
        throughput_samples_sec=n_train / train_time,
        effective_samples_sec=n_train / elapsed,
        peak_vram_mb=torch.cuda.max_memory_allocated(dev) / 2**20 if cuda else 0.0,
        sha256=sha256(best_path),
        best_epoch=checkpoint["epoch"],
        best_val_loss=best,
        split_counts={k: len(v) for k, v in indices.items()},
        test_metrics=results,
        classification_target=LABELS[0],
        regression_target=LABELS[3],
    )
    windows = Path(corpus_dir) / "timeseries_windows.parquet"
    if windows.is_file() and "permno" in pq.read_schema(windows).names:
        report["assets"] = len(pq.read_table(windows, columns=["permno"])["permno"].unique())
    _save_json(out / "timecut_v2_report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--vram-fraction", type=float)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=50268)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--dim-feedforward", type=int, default=1024)
    parser.add_argument("--resume", action="store_true")
    print(json.dumps(single_writer(parser.parse_args(), train), allow_nan=False))


if __name__ == "__main__":
    run_cli("decisionos_core.timecut_encoder", main)
