import json
import argparse
import os
import re
from transformers import AutoTokenizer, AutoModelForTokenClassification
from labels import ID2LABEL, label_is_pii

import joblib

try:
    import torch
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False


def bio_to_spans(text, offsets, label_ids):
    spans = []
    current_label = None
    current_start = None
    current_end = None

    for (start, end), lid in zip(offsets, label_ids):
        if start == 0 and end == 0:
            continue
        label = ID2LABEL.get(int(lid), "O")
        if label == "O":
            if current_label is not None:
                spans.append((current_start, current_end, current_label))
                current_label = None
            continue

        prefix, ent_type = label.split("-", 1)
        if prefix == "B":
            if current_label is not None:
                spans.append((current_start, current_end, current_label))
            current_label = ent_type
            current_start = start
            current_end = end
        elif prefix == "I":
            if current_label == ent_type:
                current_end = end
            else:
                if current_label is not None:
                    spans.append((current_start, current_end, current_label))
                current_label = ent_type
                current_start = start
                current_end = end

    if current_label is not None:
        spans.append((current_start, current_end, current_label))

    return spans


def bio_to_spans_labels(text, offsets, labels):
    spans = []
    current_label = None
    current_start = None
    current_end = None

    for (start, end), lab in zip(offsets, labels):
        if start == 0 and end == 0:
            continue
        if lab == "O":
            if current_label is not None:
                spans.append((current_start, current_end, current_label))
                current_label = None
            continue

        prefix, ent_type = lab.split("-", 1)
        if prefix == "B":
            if current_label is not None:
                spans.append((current_start, current_end, current_label))
            current_label = ent_type
            current_start = start
            current_end = end
        elif prefix == "I":
            if current_label == ent_type:
                current_end = end
            else:
                if current_label is not None:
                    spans.append((current_start, current_end, current_label))
                current_label = ent_type
                current_start = start
                current_end = end

    if current_label is not None:
        spans.append((current_start, current_end, current_label))

    return spans


def _is_email_like(s: str) -> bool:
    t = s.lower()
    if '@' in t:
        return True
    return (' at ' in t and ' dot ' in t)


def _digits_count(s: str) -> int:
    return sum(ch.isdigit() for ch in s)


def _is_phone_like(s: str) -> bool:
    return _digits_count(s) >= 7


def _is_cc_like(s: str) -> bool:
    return _digits_count(s) >= 13

from features import normalize_numbers, digits_count_normalized

def merge_spans(text, spans):
    merged = []
    spans_sorted = sorted(spans, key=lambda x: (x[2], x[0], x[1]))
    i = 0
    while i < len(spans_sorted):
        s, e, lab = spans_sorted[i]
        j = i + 1
        while j < len(spans_sorted) and spans_sorted[j][2] == lab:
            s2, e2, _ = spans_sorted[j]
            gap = text[e:s2]
            if lab in ('PHONE', 'CREDIT_CARD'):
                if len(gap.strip()) == 0 or gap.strip() in {'-', '.', 'dash', 'space', 'hyphen'}:
                    e = e2
                    j += 1
                    continue
                else:
                    break
            elif lab == 'EMAIL':
                if ' at ' in gap or ' dot ' in gap or len(gap.strip()) == 0:
                    e = e2
                    j += 1
                    continue
                else:
                    break
            else:
                break
        merged.append((s, e, lab))
        i = j
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="out")
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--input", default="data/dev.jsonl")
    ap.add_argument("--output", default="out/dev_pred.json")
    ap.add_argument("--max_length", type=int, default=256)
    if TORCH_AVAILABLE:
        ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    # Check for CRF model first
    crf_path = os.path.join(args.model_dir, 'crf_model.pkl')
    use_crf = os.path.exists(crf_path)

    if use_crf:
        bundle = joblib.load(crf_path)
        tok_name = bundle.get('tokenizer_name', args.model_name or 'distilbert-base-uncased')
        tokenizer = AutoTokenizer.from_pretrained(tok_name)
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_dir if args.model_name is None else args.model_name)
        if TORCH_AVAILABLE:
            model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
            model.to(args.device)
            model.eval()

    results = {}

    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            text = obj["text"]
            uid = obj["id"]

            enc = tokenizer(
                text,
                return_offsets_mapping=True,
                truncation=True,
                max_length=args.max_length,
            )
            om = enc["offset_mapping"]
            offsets = om[0].tolist() if hasattr(om[0], 'tolist') else om
            if TORCH_AVAILABLE and not use_crf:
                input_ids = enc["input_ids"].to(args.device)
                attention_mask = enc["attention_mask"].to(args.device)

            if use_crf:
                from features import token_features
                tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"]) if isinstance(enc["input_ids"], list) else tokenizer.convert_ids_to_tokens(enc["input_ids"][0].tolist())
                feats = []
                labels_mask = []
                for (start, end), t in zip(offsets, tokens):
                    if start == 0 and end == 0:
                        labels_mask.append(False)
                        continue
                    labels_mask.append(True)
                
                # We need to pass the full list of tokens and the index to token_features
                # But token_features expects tokens list.
                # The loop above iterates over tokens.
                # We should first collect valid tokens and then extract features.
                
                valid_tokens = []
                valid_indices = []
                for i, ((start, end), t) in enumerate(zip(offsets, tokens)):
                    if start == 0 and end == 0:
                        continue
                    valid_tokens.append(t)
                    valid_indices.append(i)
                
                feats = [token_features(valid_tokens, i) for i in range(len(valid_tokens))]

                bundle = joblib.load(crf_path)
                crf = bundle['crf']
                pred_labels = crf.predict([feats])[0]
                # Rebuild full-length labels inserting 'O' for special tokens
                full_labels = []
                j = 0
                for (start, end) in offsets:
                    if start == 0 and end == 0:
                        full_labels.append('O')
                    else:
                        full_labels.append(pred_labels[j])
                        j += 1
                spans = bio_to_spans_labels(text, offsets, full_labels)
            else:
                if not TORCH_AVAILABLE:
                    raise RuntimeError("Neither CRF model nor Torch is available for inference.")
                with torch.no_grad():
                    out = model(input_ids=input_ids, attention_mask=attention_mask)
                    logits = out.logits[0]
                    pred_ids = logits.argmax(dim=-1).cpu().tolist()
                spans = bio_to_spans(text, offsets, pred_ids)
            
            # Merge fragmented spans
            spans = merge_spans(text, spans)
            
            ents = []
            for s, e, lab in spans:
                seg = text[s:e]
                # Heuristic validators to reduce false positives
                if lab == 'EMAIL' and not _is_email_like(seg):
                    continue
                if lab == 'PHONE' and digits_count_normalized(seg) < 7:
                    continue
                if lab == 'CREDIT_CARD' and digits_count_normalized(seg) < 13:
                    continue
                ents.append(
                    {
                        "start": int(s),
                        "end": int(e),
                        "label": lab,
                        "pii": bool(label_is_pii(lab)),
                    }
                )
            results[uid] = ents

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Wrote predictions for {len(results)} utterances to {args.output}")


if __name__ == "__main__":
    main()
