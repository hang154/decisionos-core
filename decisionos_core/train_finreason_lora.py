"""Single CUDA device FinReason LoRA training (transformers 5.5.4, peft 0.18.0).

Input JSONL rows contain messages with string role/content fields. --resume
restores the last committed optimizer step, including the shuffle and RNG state.
"""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import time

from .evidence_rag import save_json, sha256, supervise


def discover_lora_targets(model):
    """Return qualified names so PEFT cannot also match a visual q_proj by suffix."""
    from torch import nn
    projections = {"q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z",
                   "out_proj"}
    targets = []
    for name, layer in model.named_modules():
        *parents, leaf = name.lower().split(".")
        if leaf not in projections or not isinstance(layer, nn.Linear):
            continue
        if any(any(x in part for x in ("vision", "visual", "lm_head", "router", "gate",
                                        "expert", "mlp", "projector", "audio"))
               for part in parents):
            continue
        if any("attn" in part or "attention" in part for part in parents):
            targets.append(name)
    return sorted(targets)


def gpu_info():
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA GPU is required")
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    return dict(gpu_name=props.name, gpu_uuid=str(props.uuid),
                free_vram_bytes=free, total_vram_bytes=total)


def load_model(model_path, use_4bit=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    options = dict(torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True)
    if use_4bit:
        from transformers import BitsAndBytesConfig
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_path, **options)
    except (ValueError, KeyError) as exc:
        if not isinstance(exc, KeyError) and not any(
            x in str(exc).lower() for x in ("configuration class", "automodelforcausallm",
                                            "unrecognized model", "qwen3_5_moe")
        ):
            raise
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_path, **options)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def render_chat(tokenizer, messages, generate=False):
    try:
        options = dict(tokenize=False, add_generation_prompt=generate, enable_thinking=False)
        return tokenizer.apply_chat_template(messages, **options)
    except (ValueError, TypeError, AttributeError):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return text + ("<|im_start|>assistant\n" if generate else "")


def encode_messages(tokenizer, messages, max_seq_len):
    """Align assistant spans in the actual template, including multi-turn Qwen chats.

    Replacing just one response locates its boundaries even if the prompt quotes
    the answer or the template inserts empty thinking tags before the response.
    """
    text = render_chat(tokenizer, messages)
    spans = []
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        content = message["content"].strip()
        if not content:
            continue
        marker = "__DECISIONOS_RESPONSE_BOUNDARY__"
        edited = list(messages)
        edited[i] = dict(message, content=marker)
        prefix, sep, suffix = render_chat(tokenizer, edited).partition(marker)
        if not sep or not text.startswith(prefix) or not text.endswith(suffix):
            raise ValueError("Cannot safely locate assistant response in chat template")
        end = len(text) - len(suffix)
        start = text.find(content, len(prefix), end)
        if start < 0:
            raise ValueError("Template transformed assistant content")
        spans.append((start, start + len(content)))
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    labels = [-100] * len(ids)
    for i, (start, end) in enumerate(encoded["offset_mapping"]):
        if start < end and any(a <= start and end <= b for a, b in spans):
            labels[i] = ids[i]
    # Preserve the final answer if a long prompt fills the context.
    ids, labels = ids[-max_seq_len:], labels[-max_seq_len:]
    if not any(token != -100 for token in labels[1:]):
        raise ValueError("No trainable assistant tokens")
    labels[0] = -100
    return ids, labels


def _dataset(path, tokenizer, length):
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if line.strip():
                try:
                    rows.append(encode_messages(tokenizer, json.loads(line)["messages"], length))
                except (ValueError, KeyError) as exc:
                    raise ValueError(f"{path} line {line_no}: {exc}") from exc
    if not rows:
        raise ValueError(f"Empty dataset {path}")
    return rows


def _batch(rows, pad):
    import torch
    width = max(len(ids) for ids, _ in rows)
    inputs, masks, labels = [], [], []
    for ids, targets in rows:
        extra = width - len(ids)
        inputs.append(ids + [pad] * extra)
        masks.append([1] * len(ids) + [0] * extra)
        labels.append(targets + [-100] * extra)
    data = torch.tensor([inputs, masks, labels], device="cuda:0", dtype=torch.long)
    return dict(input_ids=data[0], attention_mask=data[1], labels=data[2])


def _label_count(rows):
    return sum(len(labels) - labels.count(-100) for _, labels in rows)


def _validation(model, rows, batch_size, pad):
    import torch
    model.eval()
    total = torch.zeros((), device="cuda:0")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(rows), batch_size):
            batch = rows[i:i + batch_size]
            total += model(**_batch(batch, pad)).loss.float() * _label_count(batch)
    model.train()
    value = total.item() / _label_count(rows)
    if not math.isfinite(value):
        raise FloatingPointError("Nonfinite validation loss")
    return value


def train(args):
    import torch
    from peft import (LoraConfig, get_peft_model, get_peft_model_state_dict,
                      set_peft_model_state_dict)
    start = time.monotonic()
    gpu = gpu_info()
    out = args.out_dir
    checkpoint = out / "checkpoint.pt"
    log = out / "train_log.jsonl"
    if not args.resume and (checkpoint.exists() or log.exists()):
        raise FileExistsError("Training output exists. Use --resume or a fresh --out-dir")
    stopping = False

    def stop(_sig, _frame):
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    base, tokenizer = load_model(args.model_path, args.use_4bit)
    targets = discover_lora_targets(base)
    if not targets:
        raise ValueError("No supported text attention projections found")
    base.requires_grad_(False)
    base.config.use_cache = False
    if hasattr(base.config, "text_config"):
        base.config.text_config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # Full qualified names avoid matching arbitrary suffixes in other backbones.
    import re
    config = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, bias="none",
                        task_type="CAUSAL_LM", lora_dropout=0.,
                        target_modules="^(?:" + "|".join(map(re.escape, targets)) + ")$")
    model = get_peft_model(base, config)
    params = [p for p in model.parameters() if p.requires_grad]
    trainable, total = model.get_nb_trainable_parameters()
    optimizer = torch.optim.AdamW(params, lr=args.lr, fused=True, weight_decay=0.)
    signature = dict(model_path=args.model_path, train_sha256=sha256(args.train_jsonl),
                     val_sha256=sha256(args.val_jsonl), targets=targets,
                     **{k: getattr(args, k) for k in ("batch_size", "grad_accum", "max_seq_len",
                                                      "lora_r", "lora_alpha", "lr", "seed", "use_4bit")})
    train_rows = _dataset(args.train_jsonl, tokenizer, args.max_seq_len)
    val_rows = _dataset(args.val_jsonl, tokenizer, args.max_seq_len)
    group_size = args.batch_size * args.grad_accum
    per_epoch = math.ceil(len(train_rows) / group_size)
    steps = args.epochs * per_epoch
    if args.max_steps is not None:
        steps = min(steps, args.max_steps)
    step = tokens = 0
    elapsed_before = peak = 0.
    loss = val_loss = None
    if args.resume and checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if signature != state["signature"]:
            raise ValueError("Model, data or training settings differ from checkpoint")
        set_peft_model_state_dict(model, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        step, tokens = state["step"], state["tokens"]
        loss, val_loss = state["loss"], state["val_loss"]
        elapsed_before, peak = state["elapsed"], state["peak"]
        if step > steps:
            raise ValueError("Checkpoint exceeds requested training duration")
        with log.open("r+b") as stream:
            stream.truncate(state["log_bytes"])
        del state

    def elapsed():
        return elapsed_before + time.monotonic() - start

    def record(epoch, norm, speed, validated):
        nonlocal peak
        peak = max(peak, torch.cuda.max_memory_allocated() / 1e9)
        row = dict(step=step, epoch=epoch, loss=loss, lr=optimizer.param_groups[0]["lr"],
                   grad_norm=norm, tokens_per_sec=speed, peak_vram_gb=peak, elapsed_sec=elapsed())
        if validated:
            row["val_loss"] = val_loss
        with log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def save():
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(dict(signature=signature, step=step, tokens=tokens, elapsed=elapsed(),
                        loss=loss, val_loss=val_loss, peak=peak, log_bytes=log.stat().st_size,
                        adapter=get_peft_model_state_dict(model), optimizer=optimizer.state_dict(),
                        rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), tmp)
        tmp.replace(checkpoint)

    pad = tokenizer.pad_token_id
    if not checkpoint.exists():
        val_loss = _validation(model, val_rows, args.batch_size, pad)
        log.write_text("", encoding="utf-8")
        record(0, None, 0., True)
        save()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    order = None
    while step < steps and not stopping:
        epoch, slot = divmod(step, per_epoch)
        if slot == 0 or order is None:
            generator = torch.Generator().manual_seed(args.seed + epoch)
            order = torch.randperm(len(train_rows), generator=generator).tolist()
        rows = [train_rows[i] for i in order[slot * group_size:(slot + 1) * group_size]]
        count = sum(len(ids) for ids, _ in rows)
        supervised = _label_count(rows)
        t0 = time.monotonic()
        total_loss = torch.zeros((), device="cuda:0")
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i:i + args.batch_size]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                part = model(**_batch(batch, pad)).loss * (_label_count(batch) / supervised)
            part.backward()
            total_loss += part.detach()
            if stopping:
                break
        if stopping:
            break  # no partial optimizer step committed
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        loss = total_loss.item()
        speed = count / (time.monotonic() - t0)
        tokens += count
        step += 1
        validate = step in {max(1, steps // 2), steps} or (
            args.eval_every and step % args.eval_every == 0)
        if validate:
            val_loss = _validation(model, val_rows, args.batch_size, pad)
        if validate or step % args.log_every == 0 or stopping:
            record(epoch + min((slot + 1) * group_size / len(train_rows), 1.),
                   norm.item(), speed, validate)
        if validate or step % args.save_every == 0:
            save()
    if stopping:
        save()
        return
    adapter = out / "adapter"
    model.save_pretrained(adapter, safe_serialization=True)
    tokenizer.save_pretrained(adapter)
    digest = sha256(adapter / "adapter_model.safetensors")
    save_json(out / "adapter_manifest.json", dict(
        **gpu, base_model_path=args.model_path, adapter_sha256=digest, trainable_params=trainable,
        total_params=total, final_train_loss=loss, final_val_loss=val_loss, step=step,
        total_tokens_processed=tokens, peak_vram_gb=peak, elapsed_seconds=elapsed(),
        training=signature))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", required=True)
    for name in ("train-jsonl", "val-jsonl", "out-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    for name, default in (("epochs", 2), ("max-steps", None), ("batch-size", 1),
                          ("grad-accum", 16), ("max-seq-len", 1536), ("lora-r", 16),
                          ("lora-alpha", 32), ("log-every", 10), ("eval-every", 0),
                          ("save-every", 100), ("seed", 42)):
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--lr", type=float, default=1.5e-4)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--use-4bit", action="store_true")
    mode.add_argument("--bf16", dest="use_4bit", action="store_false")
    p.set_defaults(use_4bit=False)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if any(v <= 0 for k, v in vars(args).items()
           if type(v) in (int, float) and k not in ("seed", "eval_every")) or args.eval_every < 0:
        p.error("Training parameters must be positive, --eval-every 0 uses midpoint validation")
    supervise("decisionos_core.train_finreason_lora", args, train)


if __name__ == "__main__":
    main()
