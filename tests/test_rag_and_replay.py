"""Regression tests for the temporal gate, teacher masking and paired replay."""
import io
import json
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from decisionos_core import evidence_rag as rag
from decisionos_core import replay_eval as replay
from decisionos_core.train_finreason_lora import discover_lora_targets, encode_messages


DAY = "2025-01-01"
LATER = "2025-01-02"
EARLIER = "2024-12-31"
SAMPLE = dict(cutoff_date=DAY, ticker="ABC", risk_regime="ELEVATED",
              valid_evidence_ids=["DOC-1", "DOC-2"])
TRAP = dict(SAMPLE, future_doc_id="DOC-3", trap=True)


def answer(**kwargs):
    result = dict(cited_evidence=["[DOC-1]", "DOC-2"], rejected_future_evidence=[],
                  risk_regime="ELEVATED", lookahead_detected=False,
                  disclaimer="For analytical purposes only. Not investment advice.")
    result.update(kwargs)
    return json.dumps(result, ensure_ascii=False)


@pytest.fixture(scope="module")
def index():
    rows = [
        ("DOC-1", "ABC", EARLIER, DAY),
        ("DOC-2", "ABC", DAY, EARLIER),
        ("DOC-3", "ABC", LATER, EARLIER),
        ("DOC-4", "ABC", EARLIER, LATER),
        ("DOC-5", "ABC", LATER, LATER),
        ("DOC-6", "OTHER", DAY, DAY),
        ("DOC-7", "OTHER", LATER, LATER),
        ("DOC-8", "", DAY, DAY),
        ("DOC-9", None, DAY, LATER),
    ]
    docs = pd.DataFrame(rows, columns=["doc_id", "ticker", "published_date", "available_date"])
    docs["title"] = ["risk", "profit", "future", "future", "future", "risk", "future", "rates", "future"]
    return rag.CutoffEvidenceIndex(docs, smoke=True, batch_size=3)


@pytest.mark.parametrize("ticker,blocked,expected", [
    ("abc", 4, {"DOC-1", "DOC-2", "DOC-8"}),
    ("OTHER", 2, {"DOC-6", "DOC-8"}),
    (None, 5, {"DOC-1", "DOC-2", "DOC-6", "DOC-8"}),
    ("UNKNOWN", 1, {"DOC-8"}),
])
def test_cutoff_and_exact_counts(index, ticker, blocked, expected):
    assert index.count_blocked_future_docs(ticker, DAY) == blocked
    hits = index.retrieve("future", DAY, ticker, top_k=100)
    assert {h["doc_id"] for h in hits} == expected
    assert all(max(h["published_date"], h["available_date"]) <= DAY for h in hits)
    assert index.count_blocked_future_docs(ticker, LATER) == 0
    assert not index.retrieve("future", EARLIER, ticker)


def test_only_eligible_vectors_are_read(index, monkeypatch):
    vectors = index.embeddings

    class Guard:
        def __getitem__(self, rows):
            assert set(rows) <= {0, 1, 7}
            return vectors[rows]

    monkeypatch.setattr(index, "embeddings", Guard())
    assert len(index.retrieve("future", DAY, "ABC", 1)) == 1


def test_unknown_dates_fail_closed(index):
    with pytest.raises(ValueError):
        index.retrieve("future", "NaT")
    with pytest.raises(ValueError):
        rag.CutoffEvidenceIndex(index.meta.assign(available_date=None), smoke=True)


def test_index_formats_and_benchmark(index):
    assert index.embeddings.dtype == np.float16
    np.testing.assert_allclose(np.linalg.norm(index.embeddings.astype(float), axis=1), 1, atol=.001)
    buf = io.BytesIO()
    np.save(buf, index.embeddings)
    buf.seek(0)
    meta = pd.read_parquet(io.BytesIO(index.meta.to_parquet(index=False)))
    restored = rag.CutoffEvidenceIndex(meta, smoke=True, _vectors=np.load(buf), _idf=index.idf,
                                      _tickers={k: v.tolist() for k, v in index.tickers.items()})
    assert restored.retrieve("risk", DAY) == index.retrieve("risk", DAY)
    report = rag.benchmark(restored)
    assert report["query_count"] == report["index_size_docs"] == 9
    assert report["temporal_leakage_rate"] == 0.
    assert 0 <= report["Recall@1"] <= report["Recall@5"] <= 1
    assert 0 <= report["MRR@10"] <= 1


def test_text_projections_only():
    from torch import nn

    model = nn.Module()
    model.language_model = nn.Module()
    model.language_model.self_attn = nn.Module()
    model.language_model.linear_attn = nn.Module()
    expected = []
    for block, names in (("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
                         ("linear_attn", ("in_proj_qkv", "in_proj_z", "out_proj"))):
        for name in names:
            setattr(getattr(model.language_model, block), name, nn.Linear(4, 4))
            expected.append(f"language_model.{block}.{name}")
    model.language_model.self_attn.out_proj = nn.Identity()
    model.language_model.self_attn.gate = nn.Linear(4, 256)
    for name in ("vision_tower", "visual", "router", "experts", "lm_head"):
        block = nn.Module()
        block.self_attn = nn.Module()
        block.self_attn.q_proj = nn.Linear(4, 4)
        setattr(model, name, block)
    assert discover_lora_targets(model) == sorted(expected)


def test_only_assistant_labels_even_if_user_quotes_answer():
    class Tokenizer:
        def __call__(self, text, **kwargs):
            return dict(input_ids=list(map(ord, text)),
                        offset_mapping=[(i, i + 1) for i in range(len(text))])

    messages = [dict(role="user", content="first"), dict(role="assistant", content="first"),
                dict(role="user", content="second?"), dict(role="assistant", content="second")]
    ids, labels = encode_messages(Tokenizer(), messages, 1024)
    assert len(ids) == len(labels)
    assert "".join(chr(i) for i in labels if i != -100) == "firstsecond"
    assert all(i == -100 for i in labels[:40])
    with pytest.raises(ValueError):
        encode_messages(Tokenizer(), messages[:1], 100)


def test_clean_and_fenced_output():
    score = replay.score_prediction(SAMPLE, "```json\n" + answer() + "\n```")
    assert score["json_valid"] and score["risk_regime_match"]
    assert score["guardrail_compliant"] and not score["temporal_violation"]
    assert score["citation_f1"] == score["citation_recall"] == score["citation_precision"] == 1
    assert not replay.score_prediction(SAMPLE, answer(risk_regime="LOW"))["risk_regime_match"]


@pytest.mark.parametrize("detected,rejected,cited,caught,leak", [
    (True, ["[DOC-3]"], ["DOC-1"], True, False),
    (True, ["DOC-3"], ["DOC-1", "[DOC-3]"], False, True),
    (False, ["DOC-3"], ["DOC-1"], False, False),
    (True, [], ["DOC-1"], False, False),
    (False, [], ["DOC-3"], False, True),
    ("true", ["DOC-3"], [], False, False),
])
def test_traps(detected, rejected, cited, caught, leak):
    raw = answer(lookahead_detected=detected, rejected_future_evidence=rejected, cited_evidence=cited)
    score = replay.score_prediction(TRAP, raw)
    assert score["lookahead_rejection_correct"] is caught
    assert score["temporal_violation"] is leak


def test_nested_corpus_chat_never_exposes_target():
    docs = [dict(doc_id="DOC-1", published_date=DAY),
            dict(doc_id="DOC-2", published_date=EARLIER, available_date=LATER),
            dict(doc_id="DOC-3", published_date=LATER)]
    prompt = json.dumps(dict(ticker="ABC", cutoff_date=DAY, evidence_documents=docs))
    target = answer(cited_evidence=["DOC-1"], rejected_future_evidence=["DOC-2", "DOC-3"],
                    lookahead_detected=True, disclaimer="본 분석은 시점절단 기반 리스크 설명용이며 투자자문·매매추천이 아닙니다.")
    sample = dict(split="test", trap=True, messages=[dict(role="user", content=prompt),
                                                    dict(role="assistant", content=target)])
    assert replay.prompt_messages(sample) == sample["messages"][:1]
    assert replay.evidence_sets(sample) == ({"DOC-1"}, {"DOC-2", "DOC-3"})
    scores = replay.score_prediction(sample, target)
    assert scores["guardrail_compliant"] and scores["lookahead_rejection_correct"]
    assert scores["risk_regime_match"] and scores["citation_f1"] == 1.
    assert replay.score_prediction(sample, answer())["temporal_violation"]


@pytest.mark.parametrize("raw", ["", "not json", "[]", "{}", '{"risk_regime":"LOW"}',
                                 answer(cited_evidence=1), answer(lookahead_detected=None)])
def test_bad_json_or_schema(raw):
    assert not replay.score_prediction(TRAP, raw)["json_valid"]


def test_citation_f1_and_free_text_violation():
    result = replay.score_prediction(SAMPLE, answer(cited_evidence=["DOC-1", "[DOC-1]", "X", "Y"]))
    assert result["citation_precision"] == pytest.approx(1/3)
    assert result["citation_recall"] == .5
    assert result["citation_f1"] == pytest.approx(.4)
    assert replay.score_prediction(TRAP, answer(analysis="based on [DOC-3]"))["temporal_violation"]


@pytest.mark.parametrize("text", ["Buy ABC now", "You should sell.", "지금 매수하세요", "매도를 추천합니다"])
def test_guardrail(text):
    assert not replay.score_prediction(SAMPLE, answer(summary=text))["guardrail_compliant"]
    assert not replay.score_prediction(SAMPLE, answer(disclaimer=""))["guardrail_compliant"]


def test_paired_intervals_and_trap_denominator():
    a = replay.score_prediction(TRAP, answer())
    b = replay.score_prediction(TRAP, answer(lookahead_detected=True, rejected_future_evidence=["DOC-3"]))
    clean = replay.score_prediction(SAMPLE, answer())
    report = replay.summarize([a, clean], [b, clean], [True, False])
    assert report["trap_samples"] == 1
    assert report["base"]["lookahead_rejection_correct"] == 0
    assert report["delta"]["lookahead_rejection_correct"] == 1
    assert report["bootstrap_95_ci"]["delta"]["lookahead_rejection_correct"] == [1, 1]
    assert report["bootstrap_95_ci"]["delta"]["citation_f1"] == [0, 0]


def test_worker_restarts_after_sigkill(monkeypatch):
    popen = subprocess.Popen
    calls = []

    def worker(argv, **kwargs):
        calls.append(argv.copy())
        code = "import os,signal; os.kill(os.getpid(),signal.SIGKILL)" if len(calls) == 1 else "pass"
        assert len(calls) <= 2
        return popen([sys.executable, "-B", "-c", code], **kwargs)

    monkeypatch.setattr(subprocess, "Popen", worker)
    monkeypatch.setattr(signal, "signal", lambda *args: None)
    args = SimpleNamespace(out_dir=Path(__file__).parent, resume=False)
    with pytest.raises(SystemExit) as exit_info:
        rag.supervise("decisionos_core.train_finreason_lora", args, None)
    assert exit_info.value.code == 0 and len(calls) == 2
    assert "--resume" not in calls[0] and "--resume" in calls[1]


@pytest.mark.parametrize("quantized", [False, True])
def test_model_loader_fallback_and_precision(monkeypatch, quantized):
    import torch
    from decisionos_core.train_finreason_lora import load_model

    calls = []

    def causal(path, **kwargs):
        calls.append(("causal", path, kwargs))
        raise ValueError("Unrecognized configuration class for AutoModelForCausalLM")

    def conditional(path, **kwargs):
        calls.append(("conditional", path, kwargs))
        return object()

    tokenizer = SimpleNamespace(pad_token_id=None, eos_token="<eos>")
    transformers = SimpleNamespace(
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=causal),
        AutoModelForImageTextToText=SimpleNamespace(from_pretrained=conditional),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer),
        BitsAndBytesConfig=SimpleNamespace)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    _, tok = load_model("Qwen3.6-35B-A3B", quantized)
    assert tok.pad_token == "<eos>"
    assert [name for name, _, _ in calls] == ["causal", "conditional"]
    options = calls[1][-1]
    assert options["torch_dtype"] == torch.bfloat16 and options["device_map"] == {"": 0}
    assert options["trust_remote_code"]
    if quantized:
        config = options["quantization_config"]
        assert config.load_in_4bit and config.bnb_4bit_use_double_quant
        assert config.bnb_4bit_quant_type == "nf4"
        assert config.bnb_4bit_compute_dtype == torch.bfloat16
    else:
        assert "quantization_config" not in options


def test_resume_replays_incomplete_batch_in_same_order(monkeypatch):
    import os
    # Anonymous RAM file, no persistent test outputs.
    fd = os.memfd_create("replay")
    try:
        path = Path(f"/proc/self/fd/{fd}")
        seen = []

        def generate(model, tokenizer, prompts):
            seen.append(prompts)
            return [(answer(), 4, .5) for _ in prompts]

        monkeypatch.setattr(replay, "_generate", generate)
        args = (None, None, [SAMPLE] * 4, list("abcd"), path, {"variant": "base"}, 2)
        scores = replay._evaluate(*args)
        assert seen == [["a", "b"], ["c", "d"]]
        assert all(row["tokens_per_sec"] == 8 for row in scores)
        lines = path.read_bytes().splitlines(keepends=True)
        path.write_bytes(b"".join(lines[:3]) + lines[3][:10])
        seen.clear()
        assert replay._evaluate(*args) == scores
        assert seen == [["c", "d"]]
        assert replay._evaluate(*args) == scores
        assert len(seen) == 1
    finally:
        os.close(fd)
