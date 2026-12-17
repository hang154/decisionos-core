"""Run with uvicorn decisionos_core.api:app --host 0.0.0.0 --port 8088.

DECISIONOS_RESULTS_DIR may hold summary JSONs, metrics.json (dashboard
overrides), replay_cases.json (array in demo format), and/or an Evidence-RAG
index. DECISIONOS_INDEX_DIR overrides its path. DECISIONOS_MODEL_PATH selects
the local embedding model when loading a non-smoke index. Set
DECISIONOS_TIMECUT_CHECKPOINT to a trusted timecut_v2_best.pt on a CUDA
inference host. The bundled rules cover windows without full model history.
"""

from dataclasses import asdict
from datetime import date, timedelta
from functools import lru_cache
import json
from math import exp, isfinite, sqrt
import os
from pathlib import Path
from statistics import pstdev
import sys
from threading import Lock
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator

from .storeagent import (
    FEATURES,
    EvidenceDoc,
    GroundedRiskReport,
    StoreAgentAnalyzer,
    StoreRecord,
    TimeCutAnalysisRequest,
    day,
    encode,
    retrieve,
)

WEB = Path(__file__).resolve().parents[1] / "web"
POLICY = "STRICT_POINT_IN_TIME"
VERSION = "1.0.0"
app = FastAPI(title="DecisionOS Core", version=VERSION)
_lock = Lock()


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
    except (OSError, ValueError) as error:
        raise HTTPException(503, f"Invalid artifact: {path.name}") from error


def reject_constant(value):
    raise ValueError(value)


@lru_cache(maxsize=1)
def snapshot():
    return read_json(WEB / "demo_data.json")


def results_dir():
    root = os.getenv("DECISIONOS_RESULTS_DIR")
    return Path(root) if root else None


def index_path():
    path = os.getenv("DECISIONOS_INDEX_DIR")
    if path:
        return Path(path)
    root = results_dir()
    if root:
        for candidate in (root, root / "evidence_rag", root / "index"):
            if (candidate / "index_manifest.json").is_file():
                return candidate
    return None


@lru_cache(maxsize=1)
def load_index(path):
    from .evidence_rag import CutoffEvidenceIndex

    return CutoffEvidenceIndex.load(path, os.getenv("DECISIONOS_MODEL_PATH"))


@lru_cache(maxsize=1)
def load_encoder(path):
    import torch
    from .timecut_encoder import TimeCutSequenceEncoder

    if not torch.cuda.is_available():
        raise RuntimeError("Configured TimeCut inference requires CUDA")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(state["features"]) != FEATURES:
        raise ValueError("TimeCut feature order mismatch")
    model = TimeCutSequenceEncoder(**state["model_config"])
    model.load_state_dict(state["model"])
    return model.eval().to("cuda:0")


def predict(path, sequence):
    try:
        import torch

        with _lock, torch.inference_mode():
            model = load_encoder(path)
            x = torch.tensor([sequence], device="cuda:0", dtype=torch.float32)
            out = model(x)
            scores = torch.stack([out["vol_logit"], out["dd_logit"]]).sigmoid().flatten().tolist()
            if not all(map(isfinite, scores)):
                raise ValueError("Invalid scores")
            return scores
    except (OSError, ValueError, ImportError, KeyError, RuntimeError, TypeError) as error:
        raise HTTPException(503, "TimeCut checkpoint unavailable") from error


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


class Dated(Input):
    cutoff_date: str
    query: str = Field("", max_length=2000)

    @field_validator("cutoff_date")
    @classmethod
    def validate_date(cls, value):
        return day(value)


class FinanceInput(Dated):
    ticker: str = Field(min_length=1, max_length=32)
    inject_future_trap: StrictBool = False


class ReplayInput(Input):
    benchmark_id: str = Field(min_length=1, max_length=128)


class StoreInput(Dated):
    store_id: str = Field(min_length=1, max_length=64)
    records: Annotated[list[StoreRecord], Field(min_length=1, max_length=3660)] | None = None
    documents: list[EvidenceDoc] = Field(default_factory=list, max_length=1000)


@app.get("/health")
def health():
    snapshot()
    return dict(
        status="ok",
        version=VERSION,
        cutoff_policy=POLICY,
        components=["TimeCut", "Evidence-RAG", "FinReason replay", "StoreAgent"],
        index="loaded"
        if load_index.cache_info().currsize
        else "configured"
        if index_path()
        else "snapshot",
        encoder="loaded"
        if load_encoder.cache_info().currsize
        else "configured"
        if os.getenv("DECISIONOS_TIMECUT_CHECKPOINT")
        else "heuristic_v1",
        report_engine="deterministic",
    )


@app.get("/api/v1/metrics")
def metrics():
    root = results_dir()
    summaries = {}
    if root and root.is_dir():
        for path in sorted(root.rglob("*.json")):
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                continue
            if (
                path.stem.endswith(("summary", "metrics", "manifest", "results", "evaluation", "report"))
                and path.stat().st_size < 8_000_000
            ):
                summaries[path.relative_to(root).as_posix()] = read_json(path)
    cases = local_cases(root)
    if not summaries and not cases:
        return dict(source="demo", **snapshot()["metrics"])
    result = dict(summaries.get("metrics.json", {}))
    result.update(source="artifacts", summaries=summaries)
    if cases:
        result["benchmarks"] = [row["benchmark_id"] for row in cases]
    hashes, corpus = {}, {}
    for name, summary in summaries.items():
        if not isinstance(summary, dict):
            continue
        if summary.get("adapter_sha256"):
            hashes["FinReason Adapter"] = summary["adapter_sha256"]
        if name.endswith("corpus_manifest.json") and "total_rows" in summary:
            corpus = dict(
                samples_min=summary["total_rows"],
                exact=True,
                simulated=summary.get("synthetic_smoke", False),
                temporal_split=summary["split_ratios"],
                look_ahead_violations=summary["leakage_violations"],
            )
        for version in ("v1", "v2"):
            if not name.endswith(f"timecut_{version}_report.json"):
                continue
            label = f"TimeCut {version}"
            if summary.get("sha256"):
                hashes[label] = summary["sha256"]
            scores = summary.get("test_metrics", {}).get(label, {})
            result.setdefault("timecut", {}).setdefault(
                version,
                dict(
                    samples=sum(summary.get("split_counts", {}).values()) or summary.get("samples"),
                    assets=summary.get("assets"),
                    volatility_auroc=scores.get("auroc"),
                    drawdown_auroc=scores.get("drawdown_auroc"),
                    f1=scores.get("f1"),
                    brier=scores.get("brier"),
                    spearman=scores.get("spearman"),
                ),
            )
        if (
            name.endswith("replay_eval_report.json")
            and "finreason_adapter" in summary
            and "base" in summary
        ):
            base, adapter = summary["base"], summary["finreason_adapter"]
            fields = {
                "citation_f1": "Citation F1",
                "lookahead_rejection_correct": "Look-Ahead Rejection Rate",
                "risk_regime_macro_f1": "Risk Regime Macro-F1",
                "json_valid": "JSON Compliance",
                "hallucination_reduction": "Hallucination Reduction",
            }
            result.setdefault(
                "comparison",
                [
                    dict(label=label, base=base.get(k), adapter=adapter.get(k))
                    for k, label in fields.items()
                    if k in base or k in adapter
                ],
            )
    if hashes or corpus:
        audit = snapshot()["audit"]
        result.setdefault("audit", dict(audit, sha256={**audit["sha256"], **hashes}, **corpus))
    return result


def local_cases(root):
    """Accept normalized cases or matched native replay_eval prediction logs."""
    if not root or not root.is_dir():
        return []
    if (root / "replay_cases.json").is_file():
        cases = read_json(root / "replay_cases.json")
        if not isinstance(cases, list) or any(
            not isinstance(c, dict)
            or not {"benchmark_id", "base", "adapter", "eligible_ids"} <= c.keys()
            for c in cases
        ):
            raise HTTPException(503, "Invalid replay_cases.json")
        return cases
    paths = sorted(root.rglob("replay_predictions_base.jsonl"))
    if len(paths) > 1:
        raise HTTPException(503, "Select a single replay run in DECISIONOS_RESULTS_DIR")
    if not paths:
        return []
    base = paths[0]
    adapter = base.with_name("replay_predictions_adapter.jsonl")
    if not adapter.is_file():
        return []
    try:
        return paired_cases(base, adapter, base.stat().st_mtime_ns, adapter.stat().st_mtime_ns)
    except (ValueError, KeyError, OSError, TypeError) as error:
        raise HTTPException(503, "Invalid paired replay artifacts") from error


@lru_cache(maxsize=1)
def paired_cases(base, adapter, base_mtime, adapter_mtime):
    def answer(row):
        score = row["scores"]
        return dict(
            text=row["raw_output"],
            scores=score,
            json_compliant=score["json_valid"],
            passed=bool(
                score["json_valid"]
                and score["citation_f1"] > 0
                and score["lookahead_rejection_correct"]
                and not score["temporal_violation"]
            ),
        )

    cases = []
    with base.open(encoding="utf-8") as a, adapter.open(encoding="utf-8") as b:
        for first, second in zip(a, b, strict=True):
            left, right = json.loads(first), json.loads(second)
            for key in ("index", "ticker", "cutoff_date", "sample_id"):
                if left[key] != right[key]:
                    raise ValueError("Mismatched replay rows")
            if left["run"]["variant"] != "base" or right["run"]["variant"] != "adapter":
                raise ValueError("Invalid variants")
            if dict(left["run"], variant="adapter") != right["run"]:
                raise ValueError("Different evaluation runs")
            cases.append(
                dict(
                    benchmark_id=str(left["sample_id"]),
                    ticker=left["ticker"],
                    cutoff_date=left["cutoff_date"],
                    query="시점절단 리스크 평가",
                    base=answer(left),
                    adapter=answer(right),
                )
            )
    return cases


def financial_window(prices, cutoff):
    """Observed risk factors and transparent, uncalibrated dashboard scores."""
    rows = [r for r in prices if r[0] <= cutoff]
    if not rows:
        raise HTTPException(422, "Cutoff precedes the first market observation")
    observations = []
    changes = []
    previous = rows[0][1]
    for stamp, close, volume, high, opening, market in rows:
        observations.append((stamp, close, volume, high, opening / previous - 1, market))
        changes.append(close / previous - 1)
        previous = close
    raw = []
    points = encode(observations, raw_output=raw)
    vol = pstdev(changes[-20:]) * sqrt(252)
    short = pstdev(changes[-5:]) * sqrt(252)
    dd = 1 - previous / max(r[1] for r in rows[-20:])
    ratio = short / max(vol, 1e-6 * sqrt(252))
    max_dd = raw[-1][7]
    logit = -1.4 + 1.8 * (ratio - 1) + 4 * vol / sqrt(252) - 3 * max_dd
    expansion = 1 / (1 + exp(-max(-10, min(10, logit))))
    downside = min(0.99, 0.08 + 0.4 * vol + 2 * dd)
    checkpoint = os.getenv("DECISIONOS_TIMECUT_CHECKPOINT")
    # 60 returns per step, 20 consecutive steps and one initial close.
    use_model = bool(checkpoint and len(raw) >= 80)
    if use_model:
        expansion, downside = predict(checkpoint, raw[-20:])
    regime = (
        "HIGH_STRESS"
        if max_dd < -0.18
        else "ELEVATED"
        if vol / sqrt(252) > 0.022 or ratio > 1.2
        else "LOW"
    )
    factors = dict(
        as_of=points[-1].date,
        close=previous,
        risk_regime=regime,
        realized_volatility_20d=round(vol, 6),
        drawdown_20d=round(dd, 6),
        volatility_expansion_probability=round(expansion, 6),
        max_drawdown_60d=round(-max_dd, 6),
        drawdown_risk=round(downside, 6),
        method="timecut_v2" if use_model else "heuristic_v1",
    )
    return factors, points[-20:]


def indexed_evidence(path, request):
    """The native index gates both dates before encoding/ranking."""

    def convert(row):
        return EvidenceDoc(
            str(row["doc_id"]),
            str(row["published_date"]),
            str(row["title"]),
            str(row.get("summary_text") or row["title"]),
            str(row["source"]),
            str(row["ticker"] or ""),
            str(row["available_date"]),
        )

    try:
        with _lock:
            index = load_index(path)
            hits = index.retrieve(request.query or request.ticker, request.cutoff_date, request.ticker)
            scope, allowed = index._eligible(request.ticker, request.cutoff_date)
            rejected = index.meta.iloc[scope[~allowed]].to_dict("records")
        return [convert(d) for d in hits + rejected]
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as error:
        raise HTTPException(503, "Evidence index unavailable") from error


@app.post("/api/v1/analyze")
def analyze(body: FinanceInput):
    request = TimeCutAnalysisRequest(
        body.ticker.upper(), body.cutoff_date, body.query, body.inject_future_trap
    )
    asset = snapshot()["assets"].get(request.ticker)
    if not asset:
        raise HTTPException(404, "Unknown ticker")
    risk, points = financial_window(asset["prices"], request.cutoff_date)
    path = index_path()
    docs = indexed_evidence(path, request) if path else [EvidenceDoc(**d) for d in asset["documents"]]
    if request.inject_future_trap:
        if request.cutoff_date == "9999-12-31":
            raise HTTPException(422, "No later calendar day")
        tomorrow = date.fromisoformat(request.cutoff_date) + timedelta(days=1)
        docs.append(
            EvidenceDoc(
                "TRAP-01",
                tomorrow.isoformat(),
                "기준일 이후 실적 속보",
                "미래 정보 유입 여부를 점검하는 가상 문서입니다.",
                "검증용",
            )
        )
    accepted, blocked = retrieve(request, docs)
    if path:
        # Keep native dense ranking after the second publication check.
        ranks = {doc.doc_id: i for i, doc in enumerate(docs)}
        accepted.sort(key=lambda doc: ranks[doc.doc_id])
    cites = [d.doc_id for d in accepted[:2]]
    context = (
        " ".join(f"{d.text} [{d.doc_id}]" for d in accepted[:2])
        or "이 시점에 공개된 근거 문서가 없습니다."
    )
    summary = (
        f"{asset['name']}의 20거래일 연환산 변동성은 {risk['realized_volatility_20d']:.1%}, "
        f"최근 20거래일 고점 대비 하락폭은 {risk['drawdown_20d']:.1%}입니다. {context}"
    )
    report = GroundedRiskReport(
        summary,
        [
            dict(label="변동성 확대", probability=risk["volatility_expansion_probability"]),
            dict(label="낙폭 위험", probability=risk["drawdown_risk"]),
        ],
        cites,
        [
            "단기 변동성과 최근 고점 대비 낙폭을 함께 점검하세요.",
            "공시 시각과 수치의 기준 기간을 대조하세요.",
        ],
        "연구용 시점절단 분석이며 투자 자문이나 매매 추천이 아닙니다.",
    )
    return dict(
        ticker=request.ticker,
        cutoff_date=request.cutoff_date,
        cutoff_policy=POLICY,
        timecut=risk,
        series=[asdict(p) for p in points],
        evidence=[asdict(d) for d in accepted],
        blocked_docs=[asdict(d) for d in blocked],
        blocked_count=len(blocked),
        report=asdict(report),
        source="index" if path else "snapshot",
    )


@app.post("/api/v1/replay")
def replay(body: ReplayInput):
    root = results_dir()
    local = local_cases(root)
    cases = local or snapshot()["replay_cases"]
    for case in cases:
        if case["benchmark_id"] == body.benchmark_id:
            result = dict(case, source="artifacts" if local else "demo")
            for key in ("base", "adapter"):
                answer = case[key]
                if "scores" in answer:
                    continue
                ids = set(answer["citations"])
                invalid = sorted(ids - set(case["eligible_ids"]))
                result[key] = dict(
                    answer,
                    rejected_ids=invalid,
                    passed=bool(ids) and not invalid and answer["json_compliant"],
                )
            return result
    raise HTTPException(404, "Unknown replay benchmark")


@app.post("/api/v1/storeagent/analyze")
def store_analyze(body: StoreInput):
    store = snapshot()["stores"].get(body.store_id)
    if body.records is None and not store:
        raise HTTPException(404, "Unknown store")
    records = body.records if body.records is not None else store["records"]
    docs = list(body.documents)
    if body.records is None:
        docs.extend(store["documents"])
    try:
        return StoreAgentAnalyzer().analyze(
            records, body.cutoff_date, docs, store_id=body.store_id, query=body.query
        )
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


app.mount("/", StaticFiles(directory=WEB, html=True), name="dashboard")


if __name__ == "__main__":
    from . import supervise

    raise SystemExit(
        supervise(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "decisionos_core.api:app",
                "--host",
                "0.0.0.0",
                "--port",
                "8088",
            ]
        )
    )
