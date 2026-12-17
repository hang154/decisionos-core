"""Cutoff-aware dense retrieval. Run with --smoke for a local hashed TF-IDF index.

Ticker scopes include market-wide documents (empty ticker, *, ALL or GLOBAL).
With no ticker the entire corpus is searched. Dates are calendar days, inclusive.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

from . import atomic_write, sha256


def save_json(path, obj):
    data = (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    atomic_write(path, lambda stream: stream.write(data))


def supervise(module, args, work):
    """One writer per output directory. Restart lost workers, never retry user stops."""
    if os.environ.get("DECISIONOS_WORKER") == module:
        try:
            work(args)
        except Exception as error:
            response = getattr(error, "response", None)
            if getattr(response, "status_code", None) != 429:
                raise
            wait = response.headers.get("Retry-After", "60")
            time.sleep(int(wait) if wait.isdigit() else 60)
            raise SystemExit(75) from error
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(args.out_dir, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        argv = [sys.executable, "-m", module, *sys.argv[1:]]
        env = dict(os.environ, DECISIONOS_WORKER=module)
        stopped = False
        child = None

        def stop(sig, _frame):
            nonlocal stopped
            stopped = True
            if child is not None:
                child.send_signal(sig)

        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, stop)
        retries = 0
        while not stopped:
            child = subprocess.Popen(argv, env=env, pass_fds=(fd,))
            code = child.wait()
            if stopped or code == 0:
                raise SystemExit(code if code >= 0 else 128 - code)
            if code != 75 and code >= 0 and code < 128:
                raise SystemExit(code)  # invalid input or deterministic Python exception
            if hasattr(args, "resume") and "--resume" not in argv:
                argv.append("--resume")
            print(f"Worker exited {code}, restarting", file=sys.stderr, flush=True)
            time.sleep(min(60, 2 ** min(retries, 6)) if retries else 0)
            retries += 1
    finally:
        os.close(fd)


def _days(values):
    import pandas as pd
    # Preserve the source's calendar date even for timezone-aware timestamps.
    dates = pd.to_datetime(values.astype("string").str[:10], errors="raise", format="mixed")
    if dates.isna().any():
        raise ValueError("Missing evidence date")
    return dates.to_numpy(dtype="datetime64[D]")


def _cutoff(value):
    day = np.datetime64(str(value), "D")
    if np.isnat(day):
        raise ValueError("Missing cutoff_date")
    return day


def _ticker(value):
    key = str(value or "").strip().upper()
    return "*" if key in ("", "*", "ALL", "GLOBAL") else key


def _documents(frame):
    fields = ("market", "ticker", "company_name", "period_end", "event_type",
              "title", "summary_text", "numeric_facts_json", "source")
    text = frame.reindex(columns=fields).fillna("").astype(str)
    return ["passage: " + " ".join(row) for row in text.itertuples(index=False, name=None)]


class CutoffEvidenceIndex:
    def __init__(self, docs, model_path=None, *, smoke=False, vram_fraction=0.8,
                 batch_size=64, _vectors=None, _idf=None, _tickers=None):
        self.meta = docs.reset_index(drop=True).copy()
        if not len(docs) or docs.doc_id.isna().any() or docs.doc_id.astype(str).duplicated().any():
            raise ValueError("Expected nonempty corpus with unique doc_id")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.meta["doc_id"] = docs.doc_id.astype(str).to_numpy()
        self.published = _days(docs.published_date)
        self.available = _days(docs.available_date)
        self.meta["published_date"] = self.published.astype(str)
        self.meta["available_date"] = self.available.astype(str)
        self.meta["ticker"] = docs.ticker.fillna("").astype(str).to_numpy()
        if "period_end" in docs:
            self.meta["period_end"] = docs.period_end.astype("string").fillna("").to_numpy()
        self.scopes = {}
        if _tickers is None:
            _tickers = self.meta.groupby(self.meta.ticker.map(_ticker), sort=False).indices
        self.tickers = {k: np.asarray(v, dtype=np.int64) for k, v in _tickers.items()}
        self.all_rows = np.arange(len(docs))
        self.smoke = smoke
        self.batch_size = batch_size
        self.model_path = str(model_path) if model_path else None
        self.gpu_name = None
        if smoke:
            from sklearn.feature_extraction.text import HashingVectorizer
            self.hasher = HashingVectorizer(n_features=2048, alternate_sign=False,
                                            analyzer="char_wb", ngram_range=(3, 5), norm=None)
            self.idf = _idf
            if _idf is None:
                # Fit only on the first observable day, never future document frequencies.
                visible = np.maximum(self.published, self.available)
                first = docs.iloc[np.flatnonzero(visible == visible.min())]
                counts = self.hasher.transform(_documents(first))
                self.idf = 1 + np.log((1 + len(first)) / (1 + counts.getnnz(axis=0)))
        else:
            import torch
            from sentence_transformers import SentenceTransformer
            if not model_path or not 0 < vram_fraction <= 1 or not torch.cuda.is_available():
                raise ValueError("GPU indexing requires CUDA, --model-path and 0 < --vram-fraction <= 1")
            torch.cuda.set_per_process_memory_fraction(vram_fraction, device=0)
            self.gpu_name = torch.cuda.get_device_name(0)
            self.encoder = SentenceTransformer(str(model_path), device="cuda:0")
        if _vectors is None:
            for start in range(0, len(docs), batch_size):
                batch = self._encode(_documents(docs.iloc[start:start + batch_size]))
                if start == 0:
                    _vectors = np.empty((len(docs), batch.shape[1]), dtype=np.float16)
                _vectors[start:start + len(batch)] = batch
        self.embeddings = _vectors
        if self.embeddings.shape[0] != len(docs):
            raise ValueError("Embedding and metadata lengths differ")
        self.meta = self.meta.drop(columns=["numeric_facts_json", "receipt_id"], errors="ignore")

    def _encode(self, texts):
        if self.smoke:
            from sklearn.preprocessing import normalize
            weights = self.hasher.transform(texts).multiply(self.idf)
            return normalize(weights).toarray().astype(np.float32)
        return self.encoder.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                   convert_to_numpy=True, show_progress_bar=False)

    def _eligible(self, ticker, cutoff_date):
        rows = self.all_rows
        if ticker is not None:
            key = _ticker(ticker)
            if key not in self.scopes:
                global_rows = self.tickers.get("*", self.all_rows[:0])
                self.scopes[key] = np.union1d(self.tickers.get(key, self.all_rows[:0]), global_rows)
            rows = self.scopes[key]
        cutoff = _cutoff(cutoff_date)
        allowed = (self.available[rows] <= cutoff) & (self.published[rows] <= cutoff)
        return rows, allowed

    def count_blocked_future_docs(self, ticker, cutoff_date):
        rows, allowed = self._eligible(ticker, cutoff_date)
        return int(len(rows) - np.count_nonzero(allowed))

    def retrieve(self, query, cutoff_date, ticker=None, top_k=5):
        scope, allowed = self._eligible(ticker, cutoff_date)
        rows = scope[allowed]
        if not len(rows) or top_k <= 0:
            return []
        vector = self._encode(["query: " + query])[0].astype(np.float32)
        # Bound transient FP32 memory for unscoped searches. Only eligible rows are read.
        scores = np.empty(len(rows), dtype=np.float32)
        for start in range(0, len(rows), 8192):
            block = rows[start:start + 8192]
            scores[start:start + len(block)] = np.matmul(
                self.embeddings[block], vector, dtype=np.float32)
        best = np.argsort(-scores, kind="stable")[:top_k]
        hits = self.meta.iloc[rows[best]].to_dict("records")
        return [dict(hit, score=float(scores[i])) for hit, i in zip(hits, best)]

    def save(self, out_dir):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        # Never truncate files that may still be memory-mapped by a live reader.
        atomic_write(out / "embeddings.npy", lambda stream: np.save(stream, self.embeddings))
        atomic_write(out / "doc_meta.parquet", lambda stream: self.meta.to_parquet(stream, index=False))
        save_json(out / "ticker_index.json", {k: v.tolist() for k, v in self.tickers.items()})
        files = ["embeddings.npy", "doc_meta.parquet", "ticker_index.json"]
        if self.smoke:
            atomic_write(out / "idf.npy", lambda stream: np.save(stream, self.idf))
            files.append("idf.npy")
        manifest = dict(model_path=self.model_path, smoke=self.smoke,
                        hashes={name: sha256(out / name) for name in files})
        save_json(out / "index_manifest.json", manifest)
        return sha256(out / "index_manifest.json")

    @classmethod
    def load(cls, out_dir, model_path=None, **kwargs):
        import pandas as pd
        out = Path(out_dir)
        info = json.loads((out / "index_manifest.json").read_text())
        for name, digest in info["hashes"].items():
            if sha256(out / name) != digest:
                raise ValueError(f"Corrupt index file {name}")
        return cls(pd.read_parquet(out / "doc_meta.parquet"), model_path or info["model_path"],
                   smoke=info["smoke"], _vectors=np.load(out / "embeddings.npy", mmap_mode="r"),
                   _tickers=json.loads((out / "ticker_index.json").read_text()),
                   _idf=np.load(out / "idf.npy") if info["smoke"] else None, **kwargs)


def benchmark(index, bench_path=None, limit=1000):
    """Prefer replay queries. Fill remaining slots from the latest dated evidence."""
    queries = []
    if bench_path and Path(bench_path).is_file():
        from .replay_eval import evidence_sets, unpack_sample
        with open(bench_path, encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                sample = unpack_sample(json.loads(line))
                if sample.get("split", "test") != "test":
                    continue
                gold, _ = evidence_sets(sample)
                if gold:
                    # Never put gold IDs, document text or the injected trap in the query.
                    query = sample.get("query") or (
                        f"{sample.get('ticker', '')} {sample.get('company_name', '')} "
                        f"latest financial results as of {sample['cutoff_date']}")
                    queries.append((query, sample["cutoff_date"], sample.get("ticker"), gold))
                if len(queries) >= limit:
                    break
    replay_count = len(queries)
    visible = np.maximum(index.published, index.available)
    earliest = visible.min()
    for i in np.argsort(visible, kind="stable")[::-1]:
        if len(queries) >= limit:
            break
        if not index.smoke and visible[i] == earliest:
            break
        row = index.meta.iloc[i]
        query = " ".join(str(row.get(k, "")) for k in ("ticker", "company_name", "period_end",
                                                       "event_type"))
        if not query.strip():
            query = str(row.get("title", ""))
        queries.append((query, str(visible[i]), row.ticker, {row.doc_id}))
    if not queries or (not index.smoke and len(queries) < 1000):
        raise ValueError("Need at least 1,000 out-of-time queries for production evaluation")
    totals = np.zeros(3)
    leaks = returned = blocked = 0
    elapsed = 0.
    for query, cutoff, ticker, gold in queries:
        start = time.perf_counter()
        hits = index.retrieve(query, cutoff, ticker, top_k=10)
        elapsed += time.perf_counter() - start
        blocked += index.count_blocked_future_docs(ticker, cutoff)
        returned += len(hits)
        day = _cutoff(cutoff)
        leaks += sum(max(_cutoff(h["published_date"]), _cutoff(h["available_date"])) > day
                     for h in hits)
        ranks = [r for r, hit in enumerate(hits, 1) if hit["doc_id"] in gold]
        totals += [sum(r <= k for r in ranks) / len(gold) for k in (1, 5)] + [
            1 / ranks[0] if ranks else 0.]
    n = len(queries)
    return dict(zip(("Recall@1", "Recall@5", "MRR@10"), totals / n),
                temporal_leakage_rate=float(leaks / max(returned, 1)), blocked_future_docs=blocked,
                avg_query_ms=1000 * elapsed / n, index_size_docs=len(index.meta),
                query_count=n, replay_queries=replay_count, gpu_name=index.gpu_name)


def run(args):
    import pandas as pd
    start = time.perf_counter()
    docs = pd.read_parquet(args.corpus_dir / "evidence_documents.parquet")
    index = CutoffEvidenceIndex(docs, args.model_path, smoke=args.smoke,
                                vram_fraction=args.vram_fraction, batch_size=args.batch_size)
    digest = index.save(args.out_dir)
    report = benchmark(index, args.bench_jsonl or args.corpus_dir / "replay_llm_bench.jsonl",
                       args.queries)
    report.update(index_sha256=digest, elapsed_seconds=time.perf_counter() - start,
                  smoke=args.smoke)
    save_json(args.out_dir / "rag_eval_report.json", report)
    if report["temporal_leakage_rate"]:
        raise RuntimeError("Temporal leakage detected")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model-path")
    p.add_argument("--bench-jsonl", type=Path)
    p.add_argument("--vram-fraction", type=float, default=0.8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--queries", type=int, default=1000)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.batch_size < 1 or args.queries < 1 or (not args.smoke and not args.model_path):
        p.error("Specify positive batch/query counts and --model-path unless using --smoke")
    supervise("decisionos_core.evidence_rag", args, run)


if __name__ == "__main__":
    main()
