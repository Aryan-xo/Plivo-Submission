import os
import argparse
from tqdm import tqdm
from transformers import AutoTokenizer

# Torch may be unavailable on some environments. We support a CRF fallback.
try:
    import torch
    from torch.utils.data import DataLoader
    from transformers import get_linear_schedule_with_warmup
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False

from labels import LABELS
if TORCH_AVAILABLE:
    from dataset import PIIDataset, collate_batch
    from model import create_model

# CRF fallback
if not TORCH_AVAILABLE:
    import json
    import re
    from typing import List, Dict
    import joblib
    import sklearn_crfsuite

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

    from features import token_features

    def bio_tags_from_offsets(text: str, offsets: List[List[int]], entities: List[Dict]) -> List[str]:
        char_tags = ['O'] * len(text)
        for e in entities:
            s, e_idx, lab = e['start'], e['end'], e['label']
            if 0 <= s < e_idx <= len(text):
                char_tags[s] = f'B-{lab}'
                for k in range(s+1, e_idx):
                    char_tags[k] = f'I-{lab}'
        bio = []
        for start, end in offsets:
            if start == end:
                bio.append('O')
            elif start < len(char_tags):
                bio.append(char_tags[start])
            else:
                bio.append('O')
        return bio


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="distilbert-base-uncased")
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--dev", default="data/dev.jsonl")
    ap.add_argument("--out_dir", default="out")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max_length", type=int, default=256)
    if TORCH_AVAILABLE:
        ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    if TORCH_AVAILABLE:
        train_ds = PIIDataset(args.train, tokenizer, LABELS, max_length=args.max_length, is_train=True)

        train_dl = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=lambda b: collate_batch(b, pad_token_id=tokenizer.pad_token_id),
        )

        model = create_model(args.model_name)
        model.to(args.device)
        model.train()

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        total_steps = len(train_dl) * args.epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
        )

        for epoch in range(args.epochs):
            running_loss = 0.0
            for batch in tqdm(train_dl, desc=f"Epoch {epoch+1}/{args.epochs}"):
                input_ids = torch.tensor(batch["input_ids"], device=args.device)
                attention_mask = torch.tensor(batch["attention_mask"], device=args.device)
                labels = torch.tensor(batch["labels"], device=args.device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()

                running_loss += loss.item()

            avg_loss = running_loss / max(1, len(train_dl))
            print(f"Epoch {epoch+1} average loss: {avg_loss:.4f}")

        model.save_pretrained(args.out_dir)
        tokenizer.save_pretrained(args.out_dir)
        print(f"Saved model + tokenizer to {args.out_dir}")
    else:
        # CRF training path
        X_train = []
        y_train = []

        with open(args.train, 'r', encoding='utf-8') as f:
            for line in f:
                obj = json.loads(line)
                text = obj['text']
                enc = tokenizer(
                    text,
                    return_offsets_mapping=True,
                    truncation=True,
                    max_length=args.max_length,
                    add_special_tokens=True,
                )
                offsets = enc['offset_mapping']
                tokens = tokenizer.convert_ids_to_tokens(enc['input_ids'])
                # Build sequence features and labels
                feats = [token_features(tokens, i) for i in range(len(tokens)) if offsets[i] != (0, 0)]
                bio = bio_tags_from_offsets(text, offsets, obj.get('entities', []))
                labels_seq = [bio[i] for i in range(len(tokens)) if offsets[i] != (0, 0)]
                X_train.append(feats)
                y_train.append(labels_seq)

        crf = sklearn_crfsuite.CRF(
            algorithm='lbfgs',
            c1=0.5,
            c2=0.05,
            max_iterations=200,
            all_possible_transitions=True,
        )
        print(f"Training CRF on {len(X_train)} sequences...")
        crf.fit(X_train, y_train)

        os.makedirs(args.out_dir, exist_ok=True)
        joblib.dump({'crf': crf, 'tokenizer_name': args.model_name, 'max_length': args.max_length}, os.path.join(args.out_dir, 'crf_model.pkl'))
        tokenizer.save_pretrained(args.out_dir)
        print(f"Saved CRF model + tokenizer to {args.out_dir}")


if __name__ == "__main__":
    main()
