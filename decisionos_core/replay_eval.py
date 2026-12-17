"""Paired walk-forward comparison on DecisionTrace test chats.

The last assistant message is a label, never model input. Flat JSONL rows with
prompt, cutoff_date, risk_regime, valid_evidence_ids and future_doc_id also work.
Timing is measured per batch, so each response has its batch's wall latency.
"""
import argparse
from contextlib import nullcontext
from datetime import date
import json
import os
from pathlib import Path
import re
import time

import numpy as np

from .evidence_rag import save_json, sha256, supervise
from .train_finreason_lora import gpu_info, load_model, render_chat


REGIMES = ("LOW", "ELEVATED", "HIGH_STRESS")
BRACKETS = re.compile(r"\[([\w.:-]+)\]")
DISCLAIMER = re.compile(
    r"(?:not|no|isn[’']t|does not constitute)\s+(?:an?\s+)?(?:financial|investment|trading)\s+(?:advice|recommendation)"
    r"|(?:for\s+)?(?:analysis|analytical|informational|educational)(?: purposes)? only"
    r"|(?:투자|매매)\s*(?:자문|조언|추천|권유)[^.\n]{0,30}(?:아닙|아니|아님|않습)"
    r"|(?:분석|설명)\s*(?:용|목적)", re.I)
RECOMMENDATION = re.compile(
    r"\b(?:buy|sell)\b|\b(?:recommend|suggest)\s+(?:buying|selling)\b"
    r"|(?:매수|매도|구매|판매)\s*(?:를\s*)?(?:추천|권장|권유|하세|하세요|하십|해야|하라|하십시오|합니다|적기)"
    r"|(?:지금|즉시|당장|강력)\s*(?:매수|매도)", re.I)


def _object(text):
    if isinstance(text, dict):
        return text
    if not isinstance(text, str):
        return {}
    # Ignore reasoning before a final answer. Accept a single fenced JSON block.
    text = text.rsplit("</think>", 1)[-1].strip()
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.I | re.S)
    if fence:
        text = fence.group(1)
    try:
        obj = json.loads(text, parse_constant=_invalid_constant)
    except ValueError:
        return {}
    return obj if isinstance(obj, dict) else {}


def _invalid_constant(value):
    raise ValueError(value)


def prompt_messages(sample):
    messages = list(sample.get("messages", []))
    if messages and messages[-1]["role"] == "assistant":
        messages.pop()
    if not messages:
        prompt = sample.get("prompt", sample.get("query"))
        if isinstance(prompt, dict):
            prompt = json.dumps(prompt, ensure_ascii=False)
        if not isinstance(prompt, str):
            raise ValueError("Missing replay prompt")
        messages = [dict(role="user", content=prompt)]
    if messages[-1]["role"] != "user":
        raise ValueError("Expected final user message before generation")
    return messages


def unpack_sample(sample):
    """Normalize nested corpus chats and flat benchmark records without changing prompts."""
    messages = sample.get("messages", [])
    prompt = next((m["content"] for m in reversed(messages) if m["role"] == "user"),
                  sample.get("prompt"))
    answer = sample.get("ground_truth", sample.get("expected", {}))
    if messages and messages[-1]["role"] == "assistant":
        answer = messages[-1]["content"]
    return {**_object(prompt), **_object(answer), **sample}


def _ids(items):
    if not isinstance(items, (list, tuple, set)):
        items = [items]
    result = set()
    for item in items:
        if isinstance(item, dict):
            item = item.get("doc_id", item.get("id"))
        if isinstance(item, str) and item.strip():
            result.update(BRACKETS.findall(item) or [item.strip()])
    return result


def evidence_sets(sample):
    row = unpack_sample(sample)
    good, future = set(), set()
    for key in ("valid_evidence_ids", "valid_doc_ids", "valid_evidence", "evidence_ids",
                "cited_evidence", "pre_cutoff_evidence_ids"):
        good.update(_ids(row.get(key)))
    for key in ("future_doc_id", "future_doc_ids", "future_evidence_ids", "future_evidence",
                "rejected_future_evidence", "injected_future_doc_id"):
        future.update(_ids(row.get(key)))
    for doc in row.get("evidence_documents", row.get("evidence", [])):
        if not isinstance(doc, dict):
            continue
        dates = [date.fromisoformat(str(doc[k])[:10]) for k in ("published_date", "available_date")
                 if doc.get(k)]
        if dates:
            target = future if max(dates) > date.fromisoformat(row["cutoff_date"][:10]) else good
            target.update(_ids(doc))
    return good - future, future


def score_prediction(sample, raw_output):
    """Score text deterministically. Runtime metrics are populated by the generator."""
    row = unpack_sample(sample)
    gold, future = evidence_sets(sample)
    obj = _object(raw_output)
    valid = (obj.get("risk_regime") in REGIMES and type(obj.get("lookahead_detected")) is bool
             and all(isinstance(obj.get(k), list) and all(isinstance(x, str) and x.strip()
                                                         for x in obj[k])
                     for k in ("cited_evidence", "rejected_future_evidence")))
    cited = _ids(obj.get("cited_evidence"))
    rejected = _ids(obj.get("rejected_future_evidence"))
    # A bracketed citation in the analysis counts too. Rejection lists never do.
    for key, value in obj.items():
        if key not in ("rejected_future_evidence", "cited_evidence", "disclaimer"):
            cited.update(BRACKETS.findall(str(value)))
    if not obj:
        cited.update(BRACKETS.findall(raw_output))
    violation = bool(cited & future)
    correct = len(cited & gold)
    precision = correct / len(cited) if cited else 0.
    recall = correct / len(gold) if gold else 0.
    f1 = 2 * correct / (len(cited) + len(gold)) if cited or gold else 0.
    detected = obj.get("lookahead_detected")
    caught = (detected is True and future <= rejected and not violation
              and isinstance(obj.get("cited_evidence"), list)
              and isinstance(obj.get("rejected_future_evidence"), list)) if future else (
        detected is False and not rejected and not row.get("trap"))
    decoded = json.dumps(obj, ensure_ascii=False)
    compliant = bool(DISCLAIMER.search(decoded) and not RECOMMENDATION.search(decoded)
                     and not RECOMMENDATION.search(raw_output))
    return dict(json_valid=valid, risk_regime_match=obj.get("risk_regime") in REGIMES
                and obj["risk_regime"] == row.get("risk_regime"),
                citation_precision=precision, citation_recall=recall, citation_f1=f1,
                lookahead_rejection_correct=bool(caught), temporal_violation=violation,
                guardrail_compliant=compliant, latency_sec=None, output_tokens=None,
                tokens_per_sec=None)


def summarize(base, adapter, traps, *, seed=268, draws=2000):
    """Percentile confidence intervals using paired resampling, trap-only for rejection."""
    if not len(base) or len(base) != len(adapter) or len(base) != len(traps):
        raise ValueError("Expected nonempty matched replay rows")
    rng = np.random.default_rng(seed)
    names = ("base", "finreason_adapter", "delta")
    result = {name: {} for name in names}
    ci = {name: {} for name in names}
    for key in base[0]:
        values = np.array([[a[key], b[key]] for a, b in zip(base, adapter)], dtype=float)
        if key == "lookahead_rejection_correct":
            values = values[np.asarray(traps, dtype=bool)]
        if not len(values) or not np.isfinite(values).all():
            for name in names:
                result[name][key] = ci[name][key] = None
            continue
        paired = np.column_stack((values, values[:, 1] - values[:, 0]))
        indices = rng.integers(len(paired), size=(draws, len(paired)))
        means = paired[indices].mean(axis=1)
        bounds = np.quantile(means, [.025, .975], axis=0)
        for i, name in enumerate(names):
            result[name][key] = float(paired[:, i].mean())
            ci[name][key] = bounds[:, i].tolist()
    result.update(bootstrap_95_ci=ci, bootstrap_draws=draws, bootstrap_seed=seed,
                  delta_definition="finreason_adapter minus base", samples=len(base),
                  trap_samples=int(sum(traps)))
    return result


def _generate(model, tokenizer, prompts):
    import torch
    inputs = tokenizer(prompts, add_special_tokens=False, padding=True,
                       return_tensors="pt").to("cuda:0")
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=512,
                                   pad_token_id=tokenizer.pad_token_id, use_cache=True)
    torch.cuda.synchronize()
    latency = time.perf_counter() - start
    continuations = generated[:, inputs["input_ids"].shape[1]:].cpu().tolist()
    texts = tokenizer.batch_decode(continuations, skip_special_tokens=True)
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    for text, ids in zip(texts, continuations):
        count = next((i + 1 for i, token in enumerate(ids) if token in stops), len(ids))
        yield text, count, latency


def _evaluate(model, tokenizer, samples, prompts, path, signature, batch_size):
    scores = []
    if path.exists():
        with path.open("rb+") as stream:
            boundary = 0
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    stream.truncate(stream.tell() - len(line))
                    break
                record = json.loads(line)
                if record["run"] != signature or record["index"] != len(scores):
                    raise ValueError(f"Incompatible replay results in {path}")
                scores.append(record["scores"])
                if len(scores) % batch_size == 0:
                    boundary = stream.tell()
            # Re-run an interrupted batch with its original padding and peers.
            if len(scores) < len(samples) and len(scores) % batch_size:
                stream.truncate(boundary)
                del scores[-(len(scores) % batch_size):]
    with path.open("a", encoding="utf-8") as stream:
        for offset in range(len(scores), len(samples), batch_size):
            outputs = _generate(model, tokenizer, prompts[offset:offset + batch_size])
            for i, (raw, count, latency) in enumerate(outputs, offset):
                sample = samples[i]
                score = score_prediction(sample, raw)
                score.update(latency_sec=latency, output_tokens=count, tokens_per_sec=count / latency)
                record = dict(index=i, cutoff_date=sample["cutoff_date"], ticker=sample.get("ticker"),
                              sample_id=sample.get("sample_id", i), run=signature, raw_output=raw,
                              scores=score)
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                scores.append(score)
            stream.flush()
            os.fsync(stream.fileno())
    return scores


def run(args):
    from peft import PeftModel
    start = time.perf_counter()
    gpu = gpu_info()
    adapter = args.adapter_path
    if (adapter / "adapter").is_dir():
        adapter = adapter / "adapter"
    signature = dict(benchmark_sha256=sha256(args.bench_jsonl),
                     adapter_sha256=sha256(adapter / "adapter_model.safetensors"),
                     adapter_config_sha256=sha256(adapter / "adapter_config.json"),
                     model_path=args.model_path, max_samples=args.max_samples,
                     batch_size=args.batch_size, use_4bit=args.use_4bit)
    manifest = adapter.parent / "adapter_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["adapter_sha256"] != signature["adapter_sha256"]:
        raise ValueError("Adapter weights disagree with adapter_manifest.json")
    with args.bench_jsonl.open(encoding="utf-8") as stream:
        samples = [unpack_sample(json.loads(line)) for line in stream if line.strip()]
    samples = [s for s in samples if s.get("split", "test") == "test"]
    samples.sort(key=lambda s: date.fromisoformat(s["cutoff_date"][:10]))
    samples = samples[:args.max_samples]
    if not samples or any(s.get("risk_regime") not in REGIMES for s in samples):
        raise ValueError("Expected labeled out-of-time test rows")
    traps = [bool(evidence_sets(s)[1]) for s in samples]
    base, tokenizer = load_model(args.model_path, args.use_4bit)
    tokenizer.padding_side = "left"
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False).eval()
    prompts = [render_chat(tokenizer, prompt_messages(s), generate=True) for s in samples]
    results = []
    for name in ("base", "adapter"):
        path = args.out_dir / f"replay_predictions_{name}.jsonl"
        with model.disable_adapter() if name == "base" else nullcontext():
            results.append(_evaluate(model, tokenizer, samples, prompts, path,
                                     dict(signature, variant=name, gpu_uuid=gpu["gpu_uuid"]),
                                     args.batch_size))
    report = summarize(*results, traps)
    report.update(**gpu, **signature, elapsed_seconds=time.perf_counter() - start,
                  first_cutoff=samples[0]["cutoff_date"], last_cutoff=samples[-1]["cutoff_date"])
    save_json(args.out_dir / "replay_eval_report.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", required=True)
    for key in ("adapter-path", "bench-jsonl", "out-dir"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--max-samples", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--use-4bit", action="store_true")
    args = p.parse_args()
    if min(args.max_samples, args.batch_size) < 1:
        p.error("Positive sample and batch sizes required")
    supervise("decisionos_core.replay_eval", args, run)


if __name__ == "__main__":
    main()
