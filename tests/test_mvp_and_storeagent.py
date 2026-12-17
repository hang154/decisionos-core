"""Package 3. All tests are offline, including native artifact readers."""

import asyncio
from dataclasses import asdict, replace
from io import StringIO
import json
from pathlib import Path
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decisionos_core import api  # noqa: E402
from decisionos_core.storeagent import (  # noqa: E402
    EvidenceDoc,
    StoreAgentAnalyzer,
    StoreAgentConverter,
    StoreRecord,
    TimeCutSeriesPoint,
    generate_demo_stores,
)

DAY = "2025-06-12"
ANALYZE = "/api/v1/analyze"
STORE = "/api/v1/storeagent/analyze"
REPLAY = "/api/v1/replay"
METRICS = "/api/v1/metrics"


def _loop_factory():
    """Bound selector sleep on hosts that disable cross-thread socket wakeups."""
    loop = asyncio.new_event_loop()

    def tick():
        loop.call_later(0.01, tick)

    tick()
    return loop


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("DECISIONOS_RESULTS_DIR", raising=False)
    monkeypatch.delenv("DECISIONOS_INDEX_DIR", raising=False)
    monkeypatch.delenv("DECISIONOS_TIMECUT_CHECKPOINT", raising=False)
    with TestClient(api.app, backend_options={"loop_factory": _loop_factory}) as c:
        yield c


def test_health_and_web(client):
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["version"]
    assert "StoreAgent" in health["components"]
    assert health["cutoff_policy"] == "STRICT_POINT_IN_TIME"
    assert "금융 시점절단" in client.get("/").text
    for path in ("app.js", "styles.css", "demo_data.json"):
        assert client.get("/" + path).status_code == 200
    assert client.get("/decisionos_core/api.py").status_code == 404


def test_metrics_and_native_report(client, monkeypatch):
    demo = client.get(METRICS).json()
    assert demo["source"] == "demo"
    assert len(demo["comparison"]) == 5
    assert demo["timecut"]["v1"]["assets"] == 2616
    monkeypatch.setenv("DECISIONOS_RESULTS_DIR", str(api.WEB))

    # Supply the real report names while keeping the workspace read-only.
    class Artifact(type(Path())):
        def stat(self, **kw):
            return (api.WEB / "demo_data.json").stat()

        def is_dir(self):
            return True

        def is_file(self):
            return False

        def rglob(self, glob):
            return [self / name for name in reports] if glob == "*.json" else []

        def read_text(self, **kw):
            return json.dumps(reports[self.name])

    reports = {
        "replay_eval_report.json": {
            "base": {"citation_f1": 0.45},
            "finreason_adapter": {"citation_f1": 0.86},
        },
        "timecut_v2_report.json": {"sha256": "a" * 64, "test_metrics": {"TimeCut v2": {"auroc": 0.71}}},
        "corpus_manifest.json": {
            "total_rows": 123,
            "split_ratios": {"train": 0.7, "val": 0.15, "test": 0.15},
            "leakage_violations": 0,
        },
    }
    monkeypatch.setattr(api, "results_dir", lambda: Artifact(api.WEB))
    live = client.get(METRICS).json()
    assert live["source"] == "artifacts"
    assert live["timecut"]["v2"]["volatility_auroc"] == 0.71
    assert live["audit"]["sha256"]["TimeCut v2"] == "a" * 64
    assert live["audit"]["samples_min"] == 123
    assert live["comparison"] == [{"label": "Citation F1", "base": 0.45, "adapter": 0.86}]


@pytest.mark.parametrize("ticker", ["NVDA", "AAPL", "TSLA", "005930", "000660"])
def test_finance_parity_and_future_trap(client, ticker):
    body = dict(ticker=ticker, cutoff_date=DAY, query="실적", inject_future_trap=False)
    clean = client.post(ANALYZE, json=body).json()
    trapped = client.post(ANALYZE, json=dict(body, inject_future_trap=True)).json()
    assert trapped["blocked_count"] == clean["blocked_count"] + 1 == len(trapped["blocked_docs"])
    assert all(d["published_date"] > DAY for d in trapped["blocked_docs"])
    assert all(d["published_date"] <= DAY for d in trapped["evidence"])
    assert set(trapped["report"]["citations"]) <= {d["doc_id"] for d in trapped["evidence"]}
    assert all(clean[key] == trapped[key] for key in ("timecut", "series", "report", "evidence"))
    assert len(clean["series"]) == 20 and all(len(p["features"]) == 12 for p in clean["series"])
    signals = api.snapshot()["assets"][ticker]["signals"]
    assert clean["timecut"] == next(s for s in signals if s["as_of"] == DAY)


def test_no_future_price_dependence(client, monkeypatch):
    body = dict(ticker="NVDA", cutoff_date="2025-05-28")
    original = client.post(ANALYZE, json=body).json()
    assert any(d["published_date"] == body["cutoff_date"] for d in original["evidence"])
    asset = api.snapshot()["assets"]["NVDA"]
    monkeypatch.setitem(
        asset,
        "prices",
        [r if r[0] <= body["cutoff_date"] else [r[0], 100000, *r[2:]] for r in asset["prices"]],
    )
    assert original == client.post(ANALYZE, json=body).json()


def test_replay_cases(client):
    for case in api.snapshot()["replay_cases"]:
        replay = client.post(REPLAY, json={"benchmark_id": case["benchmark_id"]}).json()
        assert not replay["base"]["passed"] and replay["base"]["rejected_ids"]
        assert replay["adapter"]["passed"]
        assert (
            replay["adapter"]["published_date"]
            <= replay["cutoff_date"]
            < replay["base"]["published_date"]
        )


def test_matching_native_predictions(monkeypatch):
    def stream(path, **kwargs):
        row = dict(
            index=0,
            sample_id="benchmark",
            ticker="NVDA",
            cutoff_date=DAY,
            raw_output="모델 응답",
            run=dict(variant=path.name, benchmark_sha256="same"),
            scores=dict(
                json_valid=True,
                citation_f1=1,
                lookahead_rejection_correct=True,
                temporal_violation=path.name == "base",
            ),
        )
        return StringIO(json.dumps(row))

    monkeypatch.setattr(Path, "open", stream)
    (case,) = api.paired_cases(Path("base"), Path("adapter"), 1, 2)
    assert not case["base"]["passed"] and case["adapter"]["passed"]
    with pytest.raises(ValueError):
        api.paired_cases(Path("adapter"), Path("base"), 1, 2)


def test_all_stores_reproduce_snapshot(client):
    generated = generate_demo_stores()
    assert len(generated) == 5
    modes = set()
    for key, store in api.snapshot()["stores"].items():
        assert store["records"] == generated[key]["records"]
        response = client.post(STORE, json=dict(store_id=key, cutoff_date=DAY))
        assert response.status_code == 200
        data = response.json()
        assert data["report"] == store["reports"][DAY]
        assert data["report"]["actions"]
        modes.update(r["code"] for r in data["report"]["risks"])
        assert all(d["published_date"] <= DAY for d in data["evidence"])
        assert set(data["report"]["citations"]) <= {d["doc_id"] for d in data["evidence"]}
    assert modes == {"REVENUE_DROP", "ROAS_DEGRADATION", "STOCKOUT_RISK", "REVIEW_SENTIMENT_SHOCK"}


def observations():
    baseline = [StoreRecord(f"2025-06-{i:02d}", 100000, 10, 5, 1000, 4, 8, 4.8) for i in range(5, 12)]
    today = StoreRecord(DAY, 50000, 6, 1, 2000, 1, 2, 2.5, "환불 요청")
    return baseline + [today]


def test_late_pos_and_external_evidence_do_not_reach_ranker(client):
    rows = observations()
    later = "2025-06-13"
    records = [
        *rows,
        replace(rows[0], date=later, review_text="FUTURE"),
        replace(rows[0], date="2025-06-04", published_date=later, review_text="LATE"),
    ]
    docs = [
        EvidenceDoc("RAIN", DAY, "강수 기록", "폭우", "날씨"),
        EvidenceDoc("FUTURE", later, "미래", "FUTURE", "뉴스"),
        EvidenceDoc("LATE", DAY, "공개 지연", "LATE", "뉴스", available_date=later),
    ]
    converter = StoreAgentConverter()
    window = converter.convert(reversed(records), DAY, docs)
    assert len(window.blocked) == 4
    assert window.series == converter.convert(rows, DAY).series
    assert all(len(p.features) == 12 and max(map(abs, p.features)) <= 1 for p in window.series)
    with pytest.raises(ValueError):
        TimeCutSeriesPoint(DAY, (1.0,))
    requests = []

    def prioritize(payload):
        requests.append(payload)
        return payload["risks"][::-1]

    result = StoreAgentAnalyzer(prioritize).analyze(records, DAY, docs)
    assert len(requests) == 1
    assert "FUTURE" not in str(requests) and "LATE" not in str(requests)
    assert len(result["report"]["risks"]) == 4
    assert result["report"]["engine"] == "llm_prioritized"
    assert "[RAIN]" in result["report"]["summary"]
    clean = StoreAgentAnalyzer().analyze(rows, DAY, docs[:1])
    bad = StoreAgentAnalyzer(lambda _: ["INVENTED"]).analyze(records, DAY, docs)
    assert clean["report"] == bad["report"]
    response = client.post(
        STORE,
        json=dict(
            store_id="custom",
            cutoff_date=DAY,
            records=list(map(asdict, records)),
            documents=list(map(asdict, docs)),
        ),
    )
    assert response.status_code == 200 and response.json()["report"] == clean["report"]


@pytest.mark.parametrize(
    ("path", "body", "code"),
    [
        (ANALYZE, dict(ticker="NVDA", cutoff_date="2025-02-29"), 422),
        (ANALYZE, dict(ticker="NVDA", cutoff_date="2020-01-01"), 422),
        (ANALYZE, dict(ticker="UNKNOWN", cutoff_date=DAY), 404),
        (REPLAY, dict(benchmark_id="missing"), 404),
        (STORE, dict(store_id="missing", cutoff_date=DAY), 404),
        (STORE, dict(store_id="cafe", cutoff_date="2020-01-01"), 422),
        (STORE, dict(store_id="cafe", cutoff_date=DAY, records=[asdict(observations()[0])] * 2), 422),
    ],
)
def test_invalid_requests(client, path, body, code):
    assert client.post(path, json=body).status_code == code


def test_corpus_feature_parity_and_model_input(client, monkeypatch):
    import numpy as np
    from decisionos_core import corpus_builder as corpus

    assert api.FEATURES == corpus.FEATURES
    prices = api.snapshot()["assets"]["NVDA"]["prices"]
    close, volume, high, opening, market = np.array([r[1:] for r in prices]).T
    previous = np.r_[close[0], close[:-1]]
    arrays = dict(
        price=close,
        volume=volume,
        high=high,
        gap=opening / previous - 1,
        market_log=np.log1p(market),
        ret=close / previous - 1,
    )
    expected, _ = corpus._features(arrays, np.array([88]))
    calls = []

    def predict(path, sequence):
        calls.append(path)
        np.testing.assert_allclose(sequence, expected[0], atol=1e-6)
        return 0.35, 0.68

    monkeypatch.setenv("DECISIONOS_TIMECUT_CHECKPOINT", "mock-model")
    monkeypatch.setattr(api, "predict", predict)
    result = client.post(ANALYZE, json=dict(ticker="NVDA", cutoff_date=prices[88][0])).json()
    assert calls == ["mock-model"]
    assert result["timecut"]["drawdown_risk"] == 0.68
    assert result["timecut"]["method"] == "timecut_v2"


def test_native_index_gates_late_availability(client, monkeypatch):
    import pandas as pd
    from decisionos_core.evidence_rag import CutoffEvidenceIndex

    records = [
        dict(
            doc_id=key,
            title="주문",
            published_date=DAY,
            available_date=available,
            source="IR",
            ticker=ticker,
        )
        for key, ticker, available in [
            ("OK", "NVDA", DAY),
            ("OTHER", "TSLA", DAY),
            ("LATE", "NVDA", "2025-06-13"),
        ]
    ]
    index = CutoffEvidenceIndex(pd.DataFrame(records), smoke=True)
    monkeypatch.setenv("DECISIONOS_INDEX_DIR", "memory")
    monkeypatch.setattr(api, "load_index", lambda path: index)
    response = client.post(ANALYZE, json=dict(ticker="NVDA", cutoff_date=DAY, query="주문")).json()
    assert response["report"]["citations"] == ["OK"]
    assert [d["doc_id"] for d in response["blocked_docs"]] == ["LATE"]
    assert response["source"] == "index"


def test_native_store_input_and_publication_boundary():
    row = dict(
        ticker="SMB0001",
        cutoff_date=DAY,
        daily_sales=120000,
        inventory_days=1,
        ad_spend=5000,
        roas=1.2,
        review_rating=4,
        reservation_count=5,
    )
    other = dict(row, ticker="SMB0002")
    result = StoreAgentAnalyzer().analyze([row, other], DAY, store_id="SMB0001")
    assert len(result["series"]) == 1
    assert result["latest"]["revenue"] == 120000
    assert result["report"]["risks"][0]["code"] == "STOCKOUT_RISK"
