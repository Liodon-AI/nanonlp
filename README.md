# NanoNLP 🔬

**Hardware-aware on-device optimization for HuggingFace Transformers.**

NanoNLP takes any `transformers` model and applies a targeted cocktail of
MXFP4 quantization, SIMD-aligned structured pruning, and optional knowledge
distillation — producing a lean binary ready for Apple Neural Engine, Qualcomm
Hexagon NPU, Google Tensor, or any ARM CPU.

```
pip install nanonlp
```

---

## Quick Start (3 lines)

```python
import nanonlp
from transformers import AutoModelForCausalLM, AutoTokenizer

model     = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-3B")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B")

# 1. Wrap and optimize — NanoNLP auto-selects MXFP4 + structured pruning
nano = nanonlp.optimize(
    model,
    target_hardware="apple-m4-npu",
    memory_budget_gb=2.5,
    calibration_data="wikitext-2",
    tokenizer=tokenizer,
)

# 2. Export directly to CoreML .mlpackage
nano.export("llama-3-mobile.mlpackage")
```

Output:
```
══════════════════════════════════════════════════════════
  NanoNLP Optimization Summary
══════════════════════════════════════════════════════════
  Hardware target  : Apple M4 Neural Engine
  Quantization     : mxfp4
  Pruning          : structured_width (20% sparsity)
  Original size    : 6.43 GB
  Optimized size   : 1.61 GB
  Compression ratio: 4.0×
  Base perplexity  : 8.34
  Final perplexity : 8.91
  Δ perplexity     : 0.57
  Elapsed          : 142.3s
══════════════════════════════════════════════════════════
```

---

## Supported Hardware Targets

```python
nanonlp.list_hardware_targets()
# ['apple-a17-npu', 'apple-m1-npu', 'apple-m2-npu', 'apple-m3-npu',
#  'apple-m4-npu', 'generic-arm-cpu', 'generic-cpu',
#  'google-tensor-g4', 'mediatek-dimensity-9400',
#  'qualcomm-snapdragon-8-gen3', 'qualcomm-snapdragon-8-gen4']

nanonlp.get_hardware_profile("qualcomm-snapdragon-8-gen4")
# HardwareProfile(name='Snapdragon 8 Gen 4 (Elite) Hexagon NPU', npu_tops=98.0, ...)
```

---

## Key Features

### MXFP4 Quantization (OCP MX Spec)
NanoNLP implements the 2025/2026 standard Microscaling FP4 format with shared
block exponents — the most efficient sub-8-bit format for NPU inference.

```python
from nanonlp.config import OptimizationConfig, QuantizationConfig, QuantizationScheme

config = OptimizationConfig(
    target_hardware="apple-m4-npu",
    quantization=QuantizationConfig(
        scheme=QuantizationScheme.MXFP4,
        mx_block_size=32,       # OCP spec default
        weight_only=True,       # keep activations in fp16
    ),
)
nano = nanonlp.optimize(model, config=config)
```

### Hardware-Aware Structured Pruning
Pruning granularity is aligned to the target chip's SIMD lane width so the
sparse weight matrices can be executed without scalar fallback paths.

```python
from nanonlp.config import PruningConfig, PruningStrategy

config = OptimizationConfig(
    target_hardware="qualcomm-snapdragon-8-gen3",
    pruning=PruningConfig(
        strategy=PruningStrategy.STRUCTURED_WIDTH,
        sparsity_ratio=0.30,    # remove 30% of neurons
        simd_align=True,        # align to Hexagon SIMD lanes
    ),
)
```

### The Safety Valve
If optimization causes perplexity to spike beyond your threshold, NanoNLP
automatically reverts to a gentler strategy:

```python
nano = nanonlp.optimize(
    model,
    target_hardware="apple-m4-npu",
    max_perplexity_delta=0.5,   # never degrade by more than 0.5 ppl points
)
```

### Optional Knowledge Distillation
After compression, optionally recover accuracy with a fast distillation pass:

```python
from nanonlp.config import DistillationConfig

config = OptimizationConfig(
    ...
    distillation=DistillationConfig(
        enabled=True,
        num_epochs=1,
        alpha=0.5,          # 50% hard labels, 50% KL from teacher
        temperature=2.0,
    ),
)
```

### Multi-Backend Export
```python
nano.export("model.mlpackage")          # Apple CoreML
nano.export("model.tflite")             # Google LiteRT / TFLite
nano.export("model.onnx")               # Universal ONNX
nano.export("model.bin", format="qnn")  # Qualcomm AI Hub
```

---

## Installation

### Base (quantization + pruning, ONNX export)
```bash
pip install nanonlp
```

### With Apple CoreML export
```bash
pip install "nanonlp[coreml]"
```

### With Google LiteRT export
```bash
pip install "nanonlp[litert]"
```

### With Qualcomm AI Hub export
```bash
pip install "nanonlp[qualcomm]"
```

### Everything
```bash
pip install "nanonlp[all]"
```

---

## CLI

```bash
# List supported hardware
nanonlp list-targets

# Inspect a chip profile
nanonlp hardware-info apple-m4-npu

# Optimize and export in one command
nanonlp optimize \
  --model meta-llama/Llama-3.2-3B \
  --hardware apple-m4-npu \
  --budget 2.5 \
  --calibration-data wikitext-2 \
  --output llama-3-mobile.mlpackage
```

---

## Register Custom Hardware

```python
from nanonlp.hardware import HardwareProfile, register_hardware

register_hardware("my-custom-npu", HardwareProfile(
    name="My Custom NPU",
    vendor="acme",
    npu_tops=200.0,
    simd_width=512,
    supported_dtypes=["float16", "mxfp4"],
    max_model_size_gb=32.0,
    export_format="onnx",
))
```

---

## Architecture

```
nanonlp/
├── core.py          # optimize() + NanoModel
├── config.py        # OptimizationConfig, QuantizationConfig, PruningConfig, ...
├── hardware.py      # HardwareProfile registry
├── calibration.py   # Dataset loading + tokenization
├── evaluation.py    # Perplexity measurement (safety valve)
├── optimizers/
│   ├── quantizer.py # MXFP4 / INT8 / INT4 quantization
│   ├── pruner.py    # Hardware-aware structured + unstructured pruning
│   └── distiller.py # Knowledge distillation fine-tuning
├── backends/
│   ├── coreml.py    # Apple CoreML .mlpackage
│   ├── litert.py    # Google LiteRT .tflite
│   ├── onnx.py      # Universal ONNX
│   └── qnn.py       # Qualcomm AI Hub / QNN
└── cli.py           # nanonlp CLI
```

---

## License

Apache 2.0 — see [LICENSE](LICENSE).
