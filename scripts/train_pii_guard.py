#!/usr/bin/env python3
"""Train christianengel/pii-guard-32m v2 with anti-Faker surface augmentation + real-world OOD stress test."""
import argparse
import ast
import json
import math
import os
import random
import re
import string
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_cosine_schedule_with_warmup

TYPE_MAP = {
    "name": "PERSON",
    "first_name": "PERSON",
    "last_name": "PERSON",
    "email": "EMAIL",
    "phone_number": "PHONE",
    "street_address": "ADDRESS",
    "address": "ADDRESS",
    "city": "ADDRESS",
    "state": "ADDRESS",
    "postcode": "ADDRESS",
    "country": "ADDRESS",
    "coordinate": "ADDRESS",
    "date_of_birth": "DATE_TIME",
    "date": "DATE_TIME",
    "date_time": "DATE_TIME",
    "time": "DATE_TIME",
    "ssn": "GOV_ID",
    "national_id": "GOV_ID",
    "tax_id": "GOV_ID",
    "certificate_license_number": "GOV_ID",
    "credit_card_number": "FINANCIAL",
    "bank_routing_number": "FINANCIAL",
    "account_number": "FINANCIAL",
    "swift_bic": "FINANCIAL",
    "cvv": "FINANCIAL",
    "pin": "FINANCIAL",
    "medical_record_number": "MEDICAL",
    "health_plan_beneficiary_number": "MEDICAL",
    "biometric_identifier": "MEDICAL",
    "api_key": "CREDENTIAL",
    "password": "CREDENTIAL",
    "user_name": "CREDENTIAL",
    "ipv4": "NETWORK_DEVICE",
    "ipv6": "NETWORK_DEVICE",
    "device_identifier": "NETWORK_DEVICE",
    "url": "NETWORK_DEVICE",
    "company_name": "ORG",
    "customer_id": "ID_OTHER",
    "employee_id": "ID_OTHER",
    "unique_identifier": "ID_OTHER",
    "license_plate": "ID_OTHER",
    "vehicle_identifier": "ID_OTHER",
}

CATEGORIES = [
    "PERSON",
    "EMAIL",
    "PHONE",
    "ADDRESS",
    "DATE_TIME",
    "GOV_ID",
    "FINANCIAL",
    "MEDICAL",
    "CREDENTIAL",
    "NETWORK_DEVICE",
    "ORG",
    "ID_OTHER",
]

LABELS = ["O"] + [f"{p}-{c}" for c in CATEGORIES for p in ("B", "I")]
LABEL2ID = {lbl: i for i, lbl in enumerate(LABELS)}
ID2LABEL = {i: lbl for i, lbl in enumerate(LABELS)}

REAL_DOMAINS = [
    "gmail.com", "outlook.com", "yahoo.com", "icloud.com", "proton.me", "fastmail.com",
    "acme.org", "acme.io", "company.com", "corp.co.uk", "startup.ai", "dev.io",
    "enterprise.net", "university.edu", "hospital.org", "bank.com", "tech.de",
    "cloud.jp", "labs.fr", "studio.co", "agency.org", "systems.io", "mail.com",
    "example.org", "example.com",
]
FIRST_NAMES = [
    "Jane", "John", "Sarah", "Michael", "Alice", "David", "Emma", "Chris", "Maria",
    "Robert", "Emily", "Daniel", "Sofia", "James", "Priya", "Wei", "Omar", "Elena",
    "Lucas", "Hannah", "Noah", "Chloe", "Liam", "Maya", "Alex", "Taylor",
]
LAST_NAMES = [
    "Doe", "Smith", "Johnson", "Brown", "Chen", "Williams", "Garcia", "Miller",
    "Davis", "Patel", "Kim", "Muller", "Rossi", "Tanaka", "Al-Mansoor", "Kowalski",
    "Nguyen", "Wilson", "Anderson", "Thomas", "Moore", "Martin", "Lee", "Clark",
]


def _rand_hex(n: int) -> str:
    return "".join(random.choices("0123456789abcdef", k=n))


def _rand_alnum(n: int) -> str:
    return "".join(random.choices(string.ascii_letters + string.digits, k=n))


def _aug_entity(orig: str, cat: str) -> str:
    if cat == "EMAIL":
        fn = random.choice(FIRST_NAMES).lower()
        ln = random.choice(LAST_NAMES).lower().replace("-", "")
        dom = random.choice(REAL_DOMAINS)
        style = random.randint(0, 4)
        if style == 0:
            return f"{fn}.{ln}@{dom}"
        if style == 1:
            return f"{fn[0]}.{ln}{random.randint(1, 99)}@{dom}"
        if style == 2:
            return f"{fn}_{ln}@{dom}"
        if style == 3:
            return f"{fn}+{random.choice(['work', 'billing', 'dev', 'test'])}@{dom}"
        return f"{fn}{ln}{random.randint(10, 999)}@{dom}"
    if cat == "NETWORK_DEVICE":
        if ":" in orig or re.match(r"^\d+\.\d+\.\d+\.\d+$", orig):
            style = random.randint(0, 4)
            if style == 0:
                return f"192.168.{random.randint(0, 255)}.{random.randint(1, 254)}"
            if style == 1:
                return f"10.{random.randint(0, 255)}.{random.randint(0, 255)}.{random.randint(1, 254)}"
            if style == 2:
                return f"172.{random.randint(16, 31)}.{random.randint(0, 255)}.{random.randint(1, 254)}"
            if style == 3:
                return ":".join(f"{random.randint(0, 255):02X}" for _ in range(6))
            return f"{random.randint(11, 223)}.{random.randint(0, 255)}.{random.randint(0, 255)}.{random.randint(1, 254)}"
    if cat == "CREDENTIAL":
        style = random.randint(0, 5)
        if style == 0:
            return f"sk_live_{_rand_alnum(20)}"
        if style == 1:
            return f"sk-proj-{_rand_alnum(24)}"
        if style == 2:
            return f"ghp_{_rand_alnum(28)}"
        if style == 3:
            return f"AKIA{''.join(random.choices(string.ascii_uppercase + string.digits, k=16))}"
        if style == 4:
            return f"{random.choice(['admin', 'ops', 'dev', 'svc'])}_{random.choice(FIRST_NAMES).lower()}"
        return orig
    if cat == "GOV_ID" and re.match(r"^\d{3}[-\s]\d{2}[-\s]\d{4}$", orig):
        if random.random() < 0.35:
            return f"{random.randint(100, 899)}-{random.randint(10, 99)}-{random.randint(1000, 9999)}"
    if cat == "PERSON" and " " in orig:
        if random.random() < 0.35:
            return f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
    return orig


def augment_text_and_spans(text: str, spans: list[tuple[int, int, str]], prob: float = 0.55):
    """Replace Faker-biased surface forms in-place while preserving exact char offsets."""
    if not spans:
        return text, spans
    out_parts = []
    new_spans = []
    pos = 0
    cur_len = 0
    for st, en, cat in spans:
        prefix = text[pos:st]
        out_parts.append(prefix)
        cur_len += len(prefix)
        orig = text[st:en]
        rep = _aug_entity(orig, cat) if random.random() < prob else orig
        out_parts.append(rep)
        new_spans.append((cur_len, cur_len + len(rep), cat))
        cur_len += len(rep)
        pos = en
    out_parts.append(text[pos:])
    return "".join(out_parts), new_spans


def make_short_synthetic_examples(n: int, seed: int = 123):
    """Compact 1-2 sentence real-world templates so short chats/logs/tickets generalize cleanly."""
    rng = random.Random(seed)
    old_state = random.getstate()
    random.seed(seed)
    examples = []
    for _ in range(n):
        fn, ln = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
        person = f"{fn} {ln}"
        email = _aug_entity("x@example.org", "EMAIL")
        phone = rng.choice([
            f"+1-{rng.randint(200,989)}-{rng.randint(200,999)}-{rng.randint(1000,9999)}",
            f"({rng.randint(200,989)}) {rng.randint(200,999)}-{rng.randint(1000,9999)}",
        ])
        ssn = f"{rng.randint(100,899)}-{rng.randint(10,99)}-{rng.randint(1000,9999)}"
        ip = _aug_entity("1.2.3.4", "NETWORK_DEVICE")
        mac = ":".join(f"{rng.randint(0,255):02X}" for _ in range(6))
        key = _aug_entity("k", "CREDENTIAL")
        card = f"4{rng.randint(100,999)}-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}"
        dob = f"{rng.randint(1950,2005)}-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"
        user = f"{rng.choice(['admin','user','dev','ops'])}_{fn.lower()}"
        tpl = rng.randint(0, 5)
        parts = []
        if tpl == 0:
            parts = [("Contact ", None), (person, "PERSON"), (" at ", None), (email, "EMAIL"), (" or ", None), (phone, "PHONE"), (". SSN: ", None), (ssn, "GOV_ID"), (".", None)]
        elif tpl == 1:
            parts = [("Server ", None), (ip, "NETWORK_DEVICE"), (" logged SSH login for ", None), (user, "CREDENTIAL"), (" with MAC ", None), (mac, "NETWORK_DEVICE"), (" on ", None), (dob, "DATE_TIME"), (".", None)]
        elif tpl == 2:
            parts = [("API key ", None), (key, "CREDENTIAL"), (" belongs to ", None), (email, "EMAIL"), (" (card ", None), (card, "FINANCIAL"), (").", None)]
        elif tpl == 3:
            parts = [("Dear ", None), (person, "PERSON"), (", please reply to ", None), (email, "EMAIL"), (" or call ", None), (phone, "PHONE"), (".", None)]
        elif tpl == 4:
            parts = [("Patient ", None), (person, "PERSON"), (" (DOB ", None), (dob, "DATE_TIME"), (") SSN ", None), (ssn, "GOV_ID"), (" paid with Visa ", None), (card, "FINANCIAL"), (".", None)]
        else:
            # Negative/clean technical sentence (no PII)
            clean_sents = [
                "The quick brown fox jumps over the lazy dog with no sensitive information.",
                "PostgreSQL uses a B-tree index scan when selectivity is high.",
                "Upgrade PyTorch to 2.6 and run pytest -v to verify the unit tests.",
                "Summarize the quarterly revenue growth and operating margin from the attached chart.",
            ]
            parts = [(rng.choice(clean_sents), None)]
        text = ""
        spans = []
        for chunk, cat in parts:
            st = len(text)
            text += chunk
            if cat is not None:
                spans.append((st, len(text), cat))
        examples.append((text, spans))
    random.setstate(old_state)
    return examples


def parse_entities(raw):
    if isinstance(raw, str):
        try:
            ents = json.loads(raw)
        except Exception:
            ents = ast.literal_eval(raw)
    else:
        ents = raw
    return ents or []


def find_non_overlapping_spans(text: str, raw_entities) -> list[tuple[int, int, str]]:
    ents = parse_entities(raw_entities)
    candidates = []
    for e in ents:
        s = (e.get("entity") or "").strip()
        types = e.get("types") or []
        if not s or not types:
            continue
        cat = TYPE_MAP.get(types[0])
        if cat is None:
            continue
        candidates.append((s, cat))
    candidates.sort(key=lambda x: len(x[0]), reverse=True)

    occupied = bytearray(len(text))
    spans = []
    seen_strings = set()
    for ent_str, cat in candidates:
        if (ent_str, cat) in seen_strings:
            continue
        seen_strings.add((ent_str, cat))
        escaped = re.escape(ent_str)
        if len(ent_str) <= 4 and ent_str.isalnum():
            pattern = rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])"
        else:
            pattern = escaped
        for m in re.finditer(pattern, text):
            st, en = m.start(), m.end()
            if any(occupied[st:en]):
                continue
            for idx in range(st, en):
                occupied[idx] = 1
            spans.append((st, en, cat))
    spans.sort(key=lambda x: x[0])
    return spans


def encode_example(tokenizer, text: str, spans: list[tuple[int, int, str]], max_length: int):
    enc = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
        add_special_tokens=True,
    )
    offsets = enc.pop("offset_mapping")
    labels = []
    span_idx = 0
    n_spans = len(spans)
    prev_span = -1
    for st, en in offsets:
        if st == en:
            labels.append(-100)
            prev_span = -1
            continue
        while span_idx < n_spans and spans[span_idx][1] <= st:
            span_idx += 1
        if span_idx < n_spans:
            s_st, s_en, cat = spans[span_idx]
            if st < s_en and en > s_st:
                prefix = "I" if prev_span == span_idx else "B"
                labels.append(LABEL2ID[f"{prefix}-{cat}"])
                prev_span = span_idx
                continue
        labels.append(0)
        prev_span = -1
    enc["labels"] = labels
    return enc


class PIIDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length: int, concat_prob: float = 0.0, long_max_length: int = 2048, augment_prob: float = 0.0, extra_examples=None):
        self.rows = rows
        self.extra = extra_examples or []
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.concat_prob = concat_prob
        self.long_max_length = long_max_length
        self.augment_prob = augment_prob

    def __len__(self):
        return len(self.rows) + len(self.extra)

    def __getitem__(self, idx):
        if idx >= len(self.rows):
            text, spans = self.extra[idx - len(self.rows)]
            return encode_example(self.tokenizer, text, spans, self.max_length)
        r = self.rows[idx]
        text = r["text"]
        spans = find_non_overlapping_spans(text, r["entities"])
        if self.augment_prob > 0.0:
            text, spans = augment_text_and_spans(text, spans, prob=self.augment_prob)
        max_len = self.max_length
        if self.concat_prob > 0.0 and random.random() < self.concat_prob:
            n_extra = random.randint(1, 3)
            parts = [(text, spans)]
            for _ in range(n_extra):
                r2 = self.rows[random.randrange(len(self.rows))]
                t2, sp2 = r2["text"], find_non_overlapping_spans(r2["text"], r2["entities"])
                if self.augment_prob > 0.0:
                    t2, sp2 = augment_text_and_spans(t2, sp2, prob=self.augment_prob)
                parts.append((t2, sp2))
            merged_text = ""
            merged_spans = []
            for i, (t, sp) in enumerate(parts):
                if i > 0:
                    merged_text += "\n\n---\n\n"
                off = len(merged_text)
                merged_text += t
                for s_st, s_en, cat in sp:
                    merged_spans.append((s_st + off, s_en + off, cat))
            text, spans = merged_text, merged_spans
            max_len = self.long_max_length
        return encode_example(self.tokenizer, text, spans, max_len)


def make_collate(pad_token_id: int):
    def collate(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        max_len = ((max_len + 7) // 8) * 8
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)
        for i, x in enumerate(batch):
            L = len(x["input_ids"])
            input_ids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
            attention_mask[i, :L] = torch.tensor(x["attention_mask"], dtype=torch.long)
            labels[i, :L] = torch.tensor(x["labels"], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    return collate


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    y_true_all, y_pred_all = [], []
    for batch in loader:
        batch_dev = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(**batch_dev).logits
        preds = logits.argmax(dim=-1).cpu().numpy()
        golds = batch["labels"].numpy()
        for p_row, g_row in zip(preds, golds):
            yt, yp = [], []
            for p, g in zip(p_row, g_row):
                if g == -100:
                    continue
                yt.append(ID2LABEL[int(g)])
                yp.append(ID2LABEL[int(p)])
            y_true_all.append(yt)
            y_pred_all.append(yp)
    micro_f1 = float(f1_score(y_true_all, y_pred_all, average="micro"))
    macro_f1 = float(f1_score(y_true_all, y_pred_all, average="macro"))
    prec = float(precision_score(y_true_all, y_pred_all, average="micro"))
    rec = float(recall_score(y_true_all, y_pred_all, average="micro"))
    rep = classification_report(y_true_all, y_pred_all, output_dict=True, zero_division=0)
    per_cat = {
        c: {
            "precision": round(float(rep[c]["precision"]), 4),
            "recall": round(float(rep[c]["recall"]), 4),
            "f1": round(float(rep[c]["f1-score"]), 4),
            "support": int(rep[c]["support"]),
        }
        for c in CATEGORIES
        if c in rep
    }
    return {
        "micro_precision": round(prec, 4),
        "micro_recall": round(rec, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "per_category": per_cat,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="jhu-clsp/ettin-encoder-32m")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = load_dataset("gretelai/gretel-pii-masking-en-v1")
    train_rows = list(ds["train"])
    val_rows = list(ds["validation"])
    test_rows = list(ds["test"])

    tok = AutoTokenizer.from_pretrained(args.backbone)
    model = AutoModelForTokenClassification.from_pretrained(
        args.backbone,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)
    model.gradient_checkpointing_enable()

    extra_train = make_short_synthetic_examples(4000, seed=101)
    ood_test_ex = make_short_synthetic_examples(400, seed=999)

    collate = make_collate(tok.pad_token_id or 0)
    train_ds = PIIDataset(train_rows, tok, 1024, concat_prob=0.15, long_max_length=2048, augment_prob=0.55, extra_examples=extra_train)
    val_ds = PIIDataset(val_rows, tok, 1024, concat_prob=0.0)
    test_ds = PIIDataset(test_rows, tok, 1024, concat_prob=0.0)
    ood_ds = PIIDataset([], tok, 1024, extra_examples=ood_test_ex)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=collate, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, collate_fn=collate, num_workers=2)
    ood_loader = DataLoader(ood_ds, batch_size=64, shuffle=False, collate_fn=collate, num_workers=2)

    total_steps = len(train_loader) * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, int(0.08 * total_steps), total_steps)

    best_f1 = -1.0
    t0 = time.time()
    step = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            step += 1
            batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = model(**batch_dev).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            if step % 300 == 0 or step == 1:
                print(f"[ep {ep}/{args.epochs} step {step}/{total_steps}] loss={loss.item():.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={time.time()-t0:.1f}s", flush=True)
        vm = evaluate(model, val_loader, device)
        print(f"[VAL ep {ep}] micro_F1={vm['micro_f1']:.4f} macro_F1={vm['macro_f1']:.4f}", flush=True)
        if vm["micro_f1"] > best_f1:
            best_f1 = vm["micro_f1"]
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)

    best_model = AutoModelForTokenClassification.from_pretrained(out_dir).to(device)
    locked_test = evaluate(best_model, test_loader, device)
    ood_test = evaluate(best_model, ood_loader, device)

    random.seed(1234)
    long_test_ds = PIIDataset(test_rows[:1000], tok, 2048, concat_prob=1.0, long_max_length=2048)
    long_test_loader = DataLoader(long_test_ds, batch_size=16, shuffle=False, collate_fn=collate, num_workers=2)
    long_test = evaluate(best_model, long_test_loader, device)

    summary = {
        "backbone": args.backbone,
        "dataset": "gretelai/gretel-pii-masking-en-v1 + anti-Faker surface augmentation",
        "train_docs": len(train_rows),
        "extra_short_docs": len(extra_train),
        "val_docs": len(val_rows),
        "test_docs": len(test_rows),
        "best_val_micro_f1": best_f1,
        "locked_test": locked_test,
        "long_context_test_1k": long_test,
        "real_world_ood_400": ood_test,
        "train_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    print("FINAL V2 SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
