import json
import time
import argparse
import statistics
import os
import re

try:
    import torch
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False
from transformers import AutoTokenizer, AutoModelForTokenClassification
import joblib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="out")
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--input", default="data/dev.jsonl")
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--runs", type=int, default=50)
    if TORCH_AVAILABLE:
        ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    crf_path = os.path.join(args.model_dir, 'crf_model.pkl')
    use_crf = os.path.exists(crf_path)

    if use_crf:
        bundle = joblib.load(crf_path)
        tok_name = bundle.get('tokenizer_name', args.model_name or 'distilbert-base-uncased')
        tokenizer = AutoTokenizer.from_pretrained(tok_name)
        crf = bundle['crf']
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir if args.model_name is None else args.model_name)
        if TORCH_AVAILABLE:
            model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
            model.to(args.device)
            model.eval()

    texts = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            texts.append(obj["text"])

    if not texts:
        print("No texts found in input file.")
        return

    times_ms = []

    # warmup
    for _ in range(5):
        t = texts[0]
        if use_crf:
            enc = tokenizer(
                t,
                truncation=True,
                max_length=args.max_length,
                return_offsets_mapping=True,
            )
            ids = enc["input_ids"]
            tokens = tokenizer.convert_ids_to_tokens(ids if isinstance(ids, list) else ids[0].tolist())
            feats = []
            om = enc["offset_mapping"]
            offsets = om if isinstance(om, list) else om[0].tolist()
            for (start, end), tok in zip(offsets, tokens):
                if start == 0 and end == 0:
                    continue
                def shape_of(token: str) -> str:
                    out = []
                    for ch in token:
                        if ch.isalpha():
                            out.append('x')
                        elif ch.isdigit():
                            out.append('d')
                        else:
                            out.append(ch)
                    return ''.join(out)
                lower = tok.lower()
                def normalize_numbers(text: str) -> str:
                    NUM_WORDS = {
                        'zero': '0', 'oh': '0', 'o': '0',
                        'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5',
                        'six': '6', 'seven': '7', 'eight': '8', 'nine': '9'
                    }
                    s = text
                    for k in list(NUM_WORDS.keys()):
                        s = re.sub(rf"double\s+{k}", NUM_WORDS[k]*2, s)
                        s = re.sub(rf"triple\s+{k}", NUM_WORDS[k]*3, s)
                    for w, d in NUM_WORDS.items():
                        s = re.sub(rf"\b{w}\b", d, s)
                    return s
                norm = normalize_numbers(lower)
                digits = ''.join(ch for ch in norm if ch.isdigit())
                EMAIL_HINT_WORDS = { 'email', 'gmail', 'yahoo', 'outlook', 'dot', 'at' }
                PHONE_HINT_WORDS = { 'phone', 'mobile', 'cell' }
                CC_HINT_WORDS = { 'card', 'credit', 'debit', 'visa', 'master', 'number' }
                feats.append({
                    'bias': '1',
                    'token': tok,
                    'lower': lower,
                    'shape': shape_of(tok),
                    'len': str(len(tok)),
                    'prefix1': lower[:1],
                    'prefix2': lower[:2],
                    'prefix3': lower[:3],
                    'suffix1': lower[-1:],
                    'suffix2': lower[-2:],
                    'suffix3': lower[-3:],
                    'contains_at': str('@' in tok),
                    'contains_dot': str('.' in tok or ' dot ' in lower),
                    'is_digit': str(tok.isdigit()),
                    'has_digit': str(any(ch.isdigit() for ch in tok)),
                    'digits_len': str(len(digits)),
                    'is_subword': str(tok.startswith('##')),
                    'is_email_hint': str(lower in EMAIL_HINT_WORDS or '@' in tok),
                    'is_phone_hint': str(lower in PHONE_HINT_WORDS),
                    'is_cc_hint': str(lower in CC_HINT_WORDS),
                })
            _ = crf.predict_single(feats)
        else:
            enc = tokenizer(
                t,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            if not TORCH_AVAILABLE:
                raise RuntimeError("Torch is not available for HF latency measurement.")
            with torch.no_grad():
                _ = model(input_ids=enc["input_ids"].to(args.device), attention_mask=enc["attention_mask"].to(args.device))

    for i in range(args.runs):
        t = texts[i % len(texts)]
        if use_crf:
            enc = tokenizer(
                t,
                truncation=True,
                max_length=args.max_length,
                return_offsets_mapping=True,
            )
            ids = enc["input_ids"]
            tokens = tokenizer.convert_ids_to_tokens(ids if isinstance(ids, list) else ids[0].tolist())
            feats = []
            om = enc["offset_mapping"]
            offsets = om if isinstance(om, list) else om[0].tolist()
            for (start_off, end_off), tok in zip(offsets, tokens):
                if start_off == 0 and end_off == 0:
                    continue
                def shape_of(token: str) -> str:
                    out = []
                    for ch in token:
                        if ch.isalpha():
                            out.append('x')
                        elif ch.isdigit():
                            out.append('d')
                        else:
                            out.append(ch)
                    return ''.join(out)
                lower = tok.lower()
                def normalize_numbers(text: str) -> str:
                    NUM_WORDS = {
                        'zero': '0', 'oh': '0', 'o': '0',
                        'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5',
                        'six': '6', 'seven': '7', 'eight': '8', 'nine': '9'
                    }
                    s = text
                    for k in list(NUM_WORDS.keys()):
                        s = re.sub(rf"double\s+{k}", NUM_WORDS[k]*2, s)
                        s = re.sub(rf"triple\s+{k}", NUM_WORDS[k]*3, s)
                    for w, d in NUM_WORDS.items():
                        s = re.sub(rf"\b{w}\b", d, s)
                    return s
                norm = normalize_numbers(lower)
                digits = ''.join(ch for ch in norm if ch.isdigit())
                EMAIL_HINT_WORDS = { 'email', 'gmail', 'yahoo', 'outlook', 'dot', 'at' }
                PHONE_HINT_WORDS = { 'phone', 'mobile', 'cell' }
                CC_HINT_WORDS = { 'card', 'credit', 'debit', 'visa', 'master', 'number' }
                feats.append({
                    'bias': '1',
                    'token': tok,
                    'lower': lower,
                    'shape': shape_of(tok),
                    'len': str(len(tok)),
                    'prefix1': lower[:1],
                    'prefix2': lower[:2],
                    'prefix3': lower[:3],
                    'suffix1': lower[-1:],
                    'suffix2': lower[-2:],
                    'suffix3': lower[-3:],
                    'contains_at': str('@' in tok),
                    'contains_dot': str('.' in tok or ' dot ' in lower),
                    'is_digit': str(tok.isdigit()),
                    'has_digit': str(any(ch.isdigit() for ch in tok)),
                    'digits_len': str(len(digits)),
                    'is_subword': str(tok.startswith('##')),
                    'is_email_hint': str(lower in EMAIL_HINT_WORDS or '@' in tok),
                    'is_phone_hint': str(lower in PHONE_HINT_WORDS),
                    'is_cc_hint': str(lower in CC_HINT_WORDS),
                })
            start = time.perf_counter()
            _ = crf.predict_single(feats)
            end = time.perf_counter()
        else:
            enc = tokenizer(
                t,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            if not TORCH_AVAILABLE:
                raise RuntimeError("Torch is not available for HF latency measurement.")
            start = time.perf_counter()
            with torch.no_grad():
                _ = model(input_ids=enc["input_ids"].to(args.device), attention_mask=enc["attention_mask"].to(args.device))
            end = time.perf_counter()
        times_ms.append((end - start) * 1000.0)

    p50 = statistics.median(times_ms)
    times_sorted = sorted(times_ms)
    p95 = times_sorted[int(0.95 * len(times_sorted)) - 1]

    print(f"Latency over {args.runs} runs (batch_size=1):")
    print(f"  p50: {p50:.2f} ms")
    print(f"  p95: {p95:.2f} ms")


if __name__ == "__main__":
    main()
