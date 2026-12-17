"""End-to-end CPU tests. All source fixtures and generated artifacts live under tmp_path."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decisionos_core import supervise  # noqa: E402
from decisionos_core import corpus_builder as cb  # noqa: E402
from decisionos_core.timecut_encoder import TimeCutSequenceEncoder, load_tensors, train  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    out = tmp_path_factory.mktemp("corpus")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "decisionos_core.corpus_builder",
            "--synthetic-smoke",
            "--out-dir",
            str(out),
        ],
        check=True,
        timeout=90,
    )
    return out


def test_manifest_and_audit(corpus):
    manifest = json.loads((corpus / "corpus_manifest.json").read_text())
    assert manifest["leakage_violations"] == cb.audit_leakage(corpus) == 0
    assert manifest["synthetic_smoke"]
    assert sum(manifest["split_ratios"].values()) == pytest.approx(1)
    assert set(manifest["files"]) == (
        {f"{s}.parquet" for s in cb.TABLES}
        | {f"{s}.jsonl" for s in cb.CHAT_FILES}
        | {"timecut_tensors.npz"}
    )
    for filename, info in manifest["files"].items():
        data = (corpus / filename).read_bytes()
        assert info["bytes"] == len(data)
        assert info["sha256"] == hashlib.sha256(data).hexdigest()
        if filename.endswith(".jsonl"):
            assert info["rows"] == len(data.splitlines())
        elif filename.endswith(".parquet"):
            assert info["rows"] == len(pd.read_parquet(corpus / filename))
    docs = pd.read_parquet(corpus / "evidence_documents.parquet")
    assert list(docs) == cb.DOC_COLUMNS
    assert docs.doc_id.is_unique
    assert set(docs.source) == {"fundq", "kr-filings.csv", "dart-quarterly-eps", "simulated_pos"}
    assert (docs.available_date >= docs.published_date).all()
    assert manifest["total_rows"] == sum(manifest["files"][t + ".parquet"]["rows"] for t in cb.TABLES)


def test_splits_and_tensors(corpus, tmp_path):
    frame = pd.read_parquet(corpus / "timeseries_windows.parquet")
    train_dates, val_dates, test_dates = [frame.cutoff_date[frame.split == s] for s in cb.SPLITS]
    assert train_dates.max() < pd.Timestamp("2024-01-01") <= val_dates.min()
    assert val_dates.max() < pd.Timestamp("2024-10-01") <= test_dates.min()
    assert test_dates.max() <= pd.Timestamp("2025-12-31")
    assert (frame.target_end > frame.cutoff_date).all()
    assert (frame.target_end[frame.split == "train"] < val_dates.min()).all()
    assert (frame.target_end[frame.split == "val"] < test_dates.min()).all()
    replay = pd.read_parquet(corpus / "replay_eval_index.parquet")
    assert replay.window_id.tolist() == frame.window_id[frame.split == "test"].tolist()
    x, y, split = load_tensors(corpus)
    assert x.shape == (len(frame), 20, 12) and x.dtype == np.float32
    np.testing.assert_array_equal(x[:, -1], frame[list(cb.FEATURES)])
    np.testing.assert_array_equal(y, frame[list(cb.LABELS)])
    np.testing.assert_array_equal(split, frame.split)
    shutil.copy(corpus / "timeseries_windows.parquet", tmp_path)
    for a, b in zip(load_tensors(tmp_path), (x, y, split)):
        np.testing.assert_array_equal(a, b)


def test_corpus_resume_after_interrupted_join(corpus, tmp_path, monkeypatch):
    def fail(*args):
        raise RuntimeError("Simulated interruption")

    with monkeypatch.context() as patch:
        patch.setattr(cb, "_documents", fail)
        with pytest.raises(RuntimeError, match="interruption"):
            cb.build_corpus(out_dir=tmp_path, synthetic_smoke=True)
    monkeypatch.setattr(cb, "_windows", fail)
    result = cb.build_corpus(out_dir=tmp_path, synthetic_smoke=True, resume=True)
    original = json.loads((corpus / "corpus_manifest.json").read_text())
    assert result["files"] == original["files"]


def test_rolling_oracle_and_future_perturbation():
    daily, _, _, names, *_ = cb._synthetic()
    frame, seq = cb._windows(daily, names, False)
    row = frame.iloc[50]
    past = daily[(daily.permno == row.permno) & (daily.date <= row.cutoff_date)]
    future = daily[(daily.permno == row.permno) & (daily.date > row.cutoff_date)].iloc[:20]
    for step in range(20):
        history = past.iloc[: len(past) - 19 + step]
        for i, width in enumerate((5, 20, 60)):
            returns = history.ret.iloc[-width:].to_numpy()
            assert seq[50, step, i + 1] == pytest.approx(np.prod(1 + returns) - 1, abs=1e-7)
            assert seq[50, step, i + 4] == pytest.approx(returns.std(), abs=1e-7)
        path = np.r_[1.0, (1 + history.ret.iloc[-60:]).cumprod()]
        assert seq[50, step, 7] == pytest.approx((path / np.maximum.accumulate(path) - 1).min())
        assert seq[50, step, 10] == pytest.approx(
            history.price.iloc[-1] / history.high.iloc[-60:].max() - 1
        )
        volume = history.volume.iloc[-20:]
        assert seq[50, step, 8] == pytest.approx((volume.iloc[-1] - volume.mean()) / volume.std(ddof=0))
        gap = history.open / history.price.shift() - 1
        assert seq[50, step, 11] == pytest.approx(gap.iloc[-5:].mean())
    assert row.fwd_vol_20d == pytest.approx(future.ret.std(ddof=0))
    path = np.r_[1.0, (1 + future.ret).cumprod()]
    assert row.fwd_max_dd_20d == pytest.approx((path / np.maximum.accumulate(path) - 1).min())
    assert (frame.vol_expansion_label == (frame.fwd_vol_20d > 1.25 * frame.vol_20d)).all()
    assert (frame.dd_risk_label == (frame.fwd_max_dd_20d < -0.08)).all()
    daily.loc[future.index[0], "ret"] = -0.65
    changed, changed_seq = cb._windows(daily, names, False)
    np.testing.assert_array_equal(seq[50], changed_seq[50])
    assert changed.iloc[50].fwd_vol_20d != row.fwd_vol_20d
    assert changed.iloc[50].anomaly_label == 1


@pytest.mark.parametrize("name", cb.CHAT_FILES)
def test_grounding_and_traps(corpus, name):
    lines = (corpus / (name + ".jsonl")).read_text().splitlines()
    trapped = 0
    for line in lines:
        item = json.loads(line)
        system, user, assistant = item["messages"]
        assert [m["role"] for m in (system, user, assistant)] == ["system", "user", "assistant"]
        prompt, answer = map(json.loads, (user["content"], assistant["content"]))
        assert prompt["ticker"] == answer["ticker"]
        assert prompt["company_name"] and prompt["metrics"]
        assert not any(k.startswith("fwd_") for k in prompt["metrics"])
        assert answer["disclaimer"] == cb.DISCLAIMER
        assert answer["risk_regime"] in {"HIGH_STRESS", "LOW", "ELEVATED"}
        if name != "storeagent_sft":
            assert 0 <= answer["vol_expansion_prob"] <= 1
        docs = prompt["evidence_documents"]
        assert 2 <= len(docs) <= 4
        future = {d["doc_id"] for d in docs if d["published_date"] > answer["cutoff_date"]}
        assert len(future) == int(item["trap"])
        assert future == set(answer["rejected_future_evidence"])
        assert {d["doc_id"] for d in docs} - future == set(answer["cited_evidence"])
        assert answer["lookahead_detected"] is bool(future)
        trapped += bool(future)
    assert trapped * (2 if name == "replay_llm_bench" else 4) == len(lines)


@pytest.mark.parametrize("attack", ["citation", "rejection", "date", "overlap", "tensors"])
def test_audit_detects_tampering(corpus, tmp_path, attack):
    out = tmp_path / "tampered"
    shutil.copytree(corpus, out)
    if attack == "tensors":
        path = out / "timecut_tensors.npz"
        with np.load(path) as data:
            tensors = dict(data)
        tensors["split"][0] = "test"
        np.savez(path, **tensors)
        with pytest.raises(ValueError, match="chronological"):
            load_tensors(out)
    elif attack == "overlap":
        path = out / "timeseries_windows.parquet"
        df = pd.read_parquet(path, columns=["cutoff_date", "target_end", "split"])
        df.loc[df.index[0], "split"] = "test"
        df.to_parquet(path)
    else:
        path = out / "replay_llm_bench.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        row = next(r for r in rows if r["trap"])
        _, user, assistant = row["messages"]
        answer = json.loads(assistant["content"])
        if attack == "citation":
            answer["cited_evidence"] += answer["rejected_future_evidence"]
        elif attack == "rejection":
            answer["rejected_future_evidence"] = []
        else:
            prompt = json.loads(user["content"])
            prompt["evidence_documents"][0]["published_date"] = "2099-01-01"
            user["content"] = json.dumps(prompt)
        assistant["content"] = json.dumps(answer)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert cb.audit_leakage(out) > 0


def test_real_file_layout_and_release_dates(tmp_path):
    root, out = tmp_path / "source", tmp_path / "result"
    daily, fund, sec, names, kr, eps, companies = cb._synthetic()
    daily = daily.assign(
        permco=daily.permno,
        primaryexch="N",
        low=daily.price * 0.99,
        cap_usd=1e9,
        shares=1000000,
        retx=daily.ret,
    )
    (root / "wrds-us-daily").mkdir(parents=True)
    for year, part in daily.groupby(daily.date.dt.year):
        part.to_parquet(root / f"wrds-us-daily/{year}.parquet", index=False)
    (root / "us-secd-20261122").mkdir()
    fund.to_parquet(root / "us-secd-20261122/fundq.parquet", index=False)
    sec.assign(cusip="123", excntry="USA").to_parquet(root / "us-security.parquet", index=False)
    names.assign(siccd=1000).to_parquet(root / "us-company-names.parquet", index=False)
    kr.to_csv(root / "kr-filings.csv", index=False)
    companies.assign(loc="KOR", fic="KOR", gsector="01", ggroup="02", gind="03", gsubind="04").to_parquet(
        root / "kr-companies.parquet", index=False
    )
    eps["available"] += pd.Timedelta(days=2)
    eps.to_parquet(root / "dart-quarterly-eps-1.parquet", index=False)
    manifest = cb.build_corpus(root, out, scale="smoke")
    assert not manifest["synthetic_smoke"] and cb.audit_leakage(out) == 0
    docs = pd.read_parquet(out / "evidence_documents.parquet")
    us = docs[docs.source == "fundq"]
    assert list(us.published_date) == list(fund.rdq.fillna(fund.datadate + pd.Timedelta(days=45)))
    assert [json.loads(s)["estimated_rdq"] for s in us.numeric_facts_json] == list(fund.rdq.isna())
    assert us.company_name.str.startswith("Simulation").all()
    dart = docs[docs.source == "kr-filings.csv"]
    assert list(dart.receipt_id) == list(kr.evidence)
    assert list(dart.published_date) == list(kr.published)
    assert list(docs.available_date[docs.source == "dart-quarterly-eps"]) == list(eps.available)
    assert set(dart.ticker) == {"005930"}


def test_encoder_causality_forward_and_backward():
    model = TimeCutSequenceEncoder().eval()
    x = torch.randn(3, 20, 12)
    modified = x.clone()
    modified[:, 12:] += 50
    with torch.no_grad():
        torch.testing.assert_close(model.encode_steps(x)[:, :12], model.encode_steps(modified)[:, :12])
    out = model.train()(x)
    assert out["embedding"].shape == (3, 128)
    torch.testing.assert_close(out["embedding"].norm(dim=1), torch.ones(3))
    for name in ("vol_logit", "dd_logit", "anom_logit", "fwd_vol_pred"):
        assert out[name].shape == (3,)
    assert (out["fwd_vol_pred"] > 0).all()
    sum(v.mean() for v in out.values()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_train_cpu_and_resume(corpus, tmp_path):
    kwargs = dict(
        corpus_dir=corpus,
        out_dir=tmp_path,
        device="cpu",
        epochs=2,
        d_model=32,
        nhead=4,
        num_layers=1,
        dim_feedforward=64,
        batch_size=64,
    )
    report = train(**kwargs)
    assert report == json.loads((tmp_path / "timecut_v2_report.json").read_text())
    best = tmp_path / "timecut_v2_best.pt"
    assert hashlib.sha256(best.read_bytes()).hexdigest() == report["sha256"]
    checkpoint = torch.load(best, map_location="cpu", weights_only=True)
    assert checkpoint["epoch"] == report["best_epoch"]
    x, _, split = load_tensors(corpus)
    np.testing.assert_allclose(
        checkpoint["model"]["mean"], x[split == "train"].mean((0, 1), dtype=np.float64), atol=1e-7
    )
    history = [json.loads(line) for line in (tmp_path / "train_history.jsonl").read_text().splitlines()]
    assert len(history) == 2
    assert history[1]["lr"] < history[0]["lr"]
    assert min(row["val_loss"] for row in history) == report["best_val_loss"]
    assert all(row["train_loss"] > 0 and row["val_metrics"]["auroc"] is not None for row in history)
    assert set(report["test_metrics"]) == {"TimeCut v2", "Persistence/EWMA", "Ridge/Logistic"}
    for scores in report["test_metrics"].values():
        assert scores["n"] == sum(split == "test")
        assert all(0 <= scores[k] <= 1 for k in ("auroc", "brier", "f1"))
        assert -1 <= scores["spearman"] <= 1
    assert report["throughput_samples_sec"] > 0 and report["peak_vram_mb"] == 0
    assert report["assets"] == 4
    assert 0 <= report["test_metrics"]["TimeCut v2"]["drawdown_auroc"] <= 1
    best.write_bytes(b"incomplete")
    assert train(**kwargs, resume=True)["test_metrics"] == report["test_metrics"]
    assert hashlib.sha256(best.read_bytes()).hexdigest() == report["sha256"]
    with pytest.raises(ValueError, match="Resume"):
        train(**kwargs, seed=5, resume=True)


@pytest.mark.skipif(os.name != "posix", reason="POSIX signal test")
def test_parent_restarts_killed_worker(tmp_path):
    marker = tmp_path / "started"
    code = """import os, signal, sys
from pathlib import Path
marker = Path(sys.argv[1])
if not marker.exists():
    marker.touch()
    os.kill(os.getpid(), signal.SIGKILL)
marker.write_text('recovered')
"""
    assert supervise([sys.executable, "-c", code, str(marker)]) == 0
    assert marker.read_text() == "recovered"
