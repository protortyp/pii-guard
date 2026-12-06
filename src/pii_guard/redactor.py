from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

DEFAULT_REPO_ID = "christianengel/pii-guard-32m"
VARIANT_FILES = {
    "int8": "onnx/model_quantized.onnx",
    "fp16": "onnx/model_fp16.onnx",
    "fp32": "onnx/model.onnx",
}


@dataclass(frozen=True)
class EntitySpan:
    label: str
    start: int
    end: int
    text: str
    score: float


def _softmax_max(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=-1, keepdims=True)
    ids = probs.argmax(axis=-1)
    scores = probs[np.arange(len(ids)), ids]
    return ids, scores


def merge_bio_spans(
    text: str,
    label_ids: Sequence[int],
    scores: Sequence[float],
    offsets: Sequence[tuple[int, int]],
    id2label: dict[int, str],
    min_score: float = 0.0,
) -> list[EntitySpan]:
    spans: list[EntitySpan] = []
    cur_cat: str | None = None
    cur_start = 0
    cur_end = 0
    cur_scores: list[float] = []

    def flush() -> None:
        nonlocal cur_cat, cur_scores
        if cur_cat is not None:
            s, e = cur_start, cur_end
            while s < e and text[s].isspace():
                s += 1
            while e > s and text[e - 1].isspace():
                e -= 1
            mean_score = float(np.mean(cur_scores))
            if mean_score >= min_score and e > s:
                spans.append(
                    EntitySpan(
                        label=cur_cat,
                        start=s,
                        end=e,
                        text=text[s:e],
                        score=round(mean_score, 4),
                    )
                )
        cur_cat = None
        cur_scores = []

    for lid, score, (start, end) in zip(label_ids, scores, offsets):
        if end <= start:
            continue
        tag = id2label[int(lid)]
        if tag == "O":
            flush()
            continue
        prefix, cat = tag.split("-", 1)
        if prefix == "B" or cur_cat != cat:
            flush()
            cur_cat = cat
            cur_start = int(start)
            cur_end = int(end)
            cur_scores = [float(score)]
        else:
            cur_end = int(end)
            cur_scores.append(float(score))
    flush()
    return spans


class PIIRedactor:
    """Zero-PyTorch ONNX Runtime PII & secret detector (up to 8,192 tokens)."""

    def __init__(
        self,
        repo_id: str = DEFAULT_REPO_ID,
        variant: str = "fp32",
        providers: Sequence[str] | None = None,
        max_length: int = 8192,
    ) -> None:
        if variant not in VARIANT_FILES:
            raise ValueError(f"variant must be one of {sorted(VARIANT_FILES)}, got {variant!r}")
        model_path = hf_hub_download(repo_id, VARIANT_FILES[variant])
        tok_path = hf_hub_download(repo_id, "tokenizer.json")
        cfg_path = hf_hub_download(repo_id, "config.json")

        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        self.id2label = {int(k): v for k, v in cfg["id2label"].items()}
        self.tokenizer = Tokenizer.from_file(tok_path)
        self.tokenizer.enable_truncation(max_length=max_length)
        self.session = ort.InferenceSession(
            model_path,
            providers=list(providers) if providers is not None else ["CPUExecutionProvider"],
        )

    def detect(self, text: str, min_score: float = 0.0) -> list[EntitySpan]:
        if not text:
            return []
        enc = self.tokenizer.encode(text)
        input_ids = np.asarray([enc.ids], dtype=np.int64)
        attention_mask = np.asarray([enc.attention_mask], dtype=np.int64)
        logits = self.session.run(None, {"input_ids": input_ids, "attention_mask": attention_mask})[
            0
        ][0]
        ids, scores = _softmax_max(logits)
        return merge_bio_spans(
            text=text,
            label_ids=ids,
            scores=scores,
            offsets=enc.offsets,
            id2label=self.id2label,
            min_score=min_score,
        )

    def redact(
        self,
        text: str,
        min_score: float = 0.0,
        template: str = "[{label}]",
    ) -> str:
        spans = self.detect(text, min_score=min_score)
        if not spans:
            return text
        parts: list[str] = []
        pos = 0
        for sp in spans:
            parts.append(text[pos : sp.start])
            parts.append(template.format(label=sp.label))
            pos = sp.end
        parts.append(text[pos:])
        return "".join(parts)
