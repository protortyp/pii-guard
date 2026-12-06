# pii-guard

Fast **32M-parameter, 8,192-token Apache-2.0 PII & secret redaction** library, CLI, and training recipe backed by [`christianengel/pii-guard-32m`](https://huggingface.co/christianengel/pii-guard-32m) (ModernBERT/Ettin-32M + ONNX Runtime, zero PyTorch required at inference time).

- **Model weights & ONNX (`FP32` / `FP16` / `INT8`):** [huggingface.co/christianengel/pii-guard-32m](https://huggingface.co/christianengel/pii-guard-32m)
- **Live 100% In-Browser WebGPU/WASM Demo:** [huggingface.co/spaces/christianengel/pii-guard-32m-demo](https://huggingface.co/spaces/christianengel/pii-guard-32m-demo)

## Locked Benchmark (`gretelai/gretel-pii-masking-en-v1`, 12 PII & Secret Categories)

| Split | Micro-F1 | Macro-F1 | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: |
| Locked Test (5,000 docs, 21,378 spans) | **0.9708** | **0.9726** | 0.9677 | 0.9739 |
| Long-Context Multi-Doc (1K-2K tokens, 1,000 seqs) | **0.9667** | **0.9644** | 0.9644 | 0.9691 |

Latency (batch 1, 256 tokens, `p50`): **2.36 ms** RTX 3090 (ONNX FP16, `64.5 MB`) · **21.83 ms** CPU (ONNX INT8, `97.6 MB`).

## Install & Quickstart

```bash
uv tool install git+https://github.com/protortyp/pii-guard.git
# or add as a project dependency:
uv add git+https://github.com/protortyp/pii-guard.git
```

### Python

```python
from pii_guard import PIIRedactor

redactor = PIIRedactor(variant="fp32")  # "int8", "fp16", or "fp32"
text = "Contact Jane Doe at jane.doe@acme.org or +1-415-555-0192. SSN: 123-45-6789."
print(redactor.redact(text))
# Contact [PERSON] at [EMAIL] or [PHONE]. SSN: [GOV_ID].
```

### CLI

```bash
echo "Email jane.doe@acme.org, SSN 123-45-6789" | pii-guard
pii-guard --json "Contact Jane Doe at jane.doe@acme.org"
```

## Entity Categories (12 Groups)

`PERSON`, `EMAIL`, `PHONE`, `ADDRESS`, `DATE_TIME`, `GOV_ID`, `FINANCIAL`, `MEDICAL`, `CREDENTIAL`, `NETWORK_DEVICE`, `ORG`, `ID_OTHER`.

## Reproducing Training

`scripts/train_pii_guard.py` trains `jhu-clsp/ettin-encoder-32m` on the Apache-2.0 `gretelai/gretel-pii-masking-en-v1` dataset with 15% multi-document concatenation up to 2,048 tokens and evaluates on both the official 5,000-doc locked test split and a 1,000-sequence long-context test split.

## License

Apache-2.0.
