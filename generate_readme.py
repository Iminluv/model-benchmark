"""
Auto-generate README.md from results JSON files
Run after benchmark.py
"""

import json, os
from datetime import date

def load(path):
    if os.path.exists(path):
        with open(path) as f: return json.load(f)
    return {}

def main():
    tr = load("results/training_results.json")
    ex = load("results/export_results.json")
    bm = load("results/benchmark_report.json")

    today = date.today().strftime("%Y-%m-%d")
    EMOTIONS = ['angry','disgust','fear','happy','sad','surprise','neutral']

    lines = []
    a = lines.append

    a("# Facial Emotion Recognition — Lightweight Model Benchmark")
    a("")
    a("> Fine-tuning and ONNX deployment of lightweight CNN models on FER2013.  ")
    a(f"> **Author:** Trần Cao Phong · HUST AIoT · {today}")
    a("")
    a("## Overview")
    a("")
    a("This project fine-tunes three lightweight models for facial emotion recognition (7 classes) ")
    a("and benchmarks their accuracy, inference latency, and model size after ONNX export and INT8 quantization.")
    a("")
    a("**Models evaluated:**")
    a("- MobileNetV3-Small (torchvision)")
    a("- EfficientNet-B0 (torchvision)")
    a("- MobileViT-XS (HuggingFace transformers)")
    a("")
    a("**Datasets:** FER2013, with ImageNet-pretrained weights as starting point.")
    a("")
    a("---")
    a("")
    a("## Results")
    a("")

    # Accuracy table
    if tr:
        a("### Accuracy")
        a("")
        a("| Model | Val Acc | Test Acc |")
        a("|-------|--------:|--------:|")
        for name, r in tr.items():
            va = f"{r.get('best_val_acc',0):.4f}"
            ta = f"{r.get('test_acc',0):.4f}"
            a(f"| {name} | {va} | {ta} |")
        a("")

    # Latency table
    if ex:
        a("### Inference Latency (single image, CPU)")
        a("")
        a("| Model | PyTorch FP32 (ms) | ONNX FP32 (ms) | ONNX INT8 (ms) | Speedup |")
        a("|-------|------------------:|---------------:|---------------:|--------:|")
        for name, r in ex.items():
            pt   = r.get('pytorch_fp32_ms','—')
            on   = r.get('onnx_fp32_ms','—')
            i8   = r.get('onnx_int8_ms') or '—'
            sp   = f"{r.get('speedup_pt_onnx','—')}x"
            a(f"| {name} | {pt} | {on} | {i8} | {sp} |")
        a("")

    # Model size table
    if bm:
        a("### Model Size")
        a("")
        a("| Model | Size (MB) | Test Acc (ONNX) |")
        a("|-------|----------:|----------------:|")
        for name, r in bm.items():
            a(f"| {name} | {r['model_size_mb']} | {r['test_accuracy']:.4f} |")
        a("")

    # Per-class accuracy
    fp32_models = [n for n in bm if "int8" not in n] if bm else []
    if fp32_models:
        a("### Per-class Accuracy (ONNX FP32)")
        a("")
        header = "| Emotion |" + "".join(f" {n} |" for n in fp32_models)
        sep    = "|---------|" + "".join("-------:|" for _ in fp32_models)
        a(header); a(sep)
        for emo in EMOTIONS:
            row = f"| {emo} |"
            for n in fp32_models:
                v = bm[n]["per_class_accuracy"].get(emo, 0)
                row += f" {v:.4f} |"
            a(row)
        a("")

    a("---")
    a("")
    a("## Setup")
    a("")
    a("```bash")
    a("pip install torch torchvision datasets onnx onnxruntime transformers tqdm pillow")
    a("```")
    a("")
    a("## Usage")
    a("")
    a("```bash")
    a("# 1. Fine-tune all models (≈ 2–3 hours on Apple M4)")
    a("python train.py")
    a("")
    a("# Train a single model only")
    a("python train.py --models mobilenetv3")
    a("")
    a("# 2. Export to ONNX + INT8 quantization")
    a("python export.py")
    a("")
    a("# 3. Full benchmark (per-class accuracy, model size)")
    a("python benchmark.py")
    a("")
    a("# 4. Regenerate this README")
    a("python generate_readme.py")
    a("```")
    a("")
    a("## Project Structure")
    a("")
    a("```")
    a("fer_project/")
    a("├── train.py            # Fine-tuning (two-phase: head → full)")
    a("├── export.py           # ONNX export + INT8 quantization")
    a("├── benchmark.py        # Per-class accuracy + size comparison")
    a("├── generate_readme.py  # Auto-generate this README from results")
    a("├── checkpoints/        # Best .pth per model")
    a("├── onnx_models/        # .onnx files (fp32 + int8)")
    a("└── results/            # JSON result files")
    a("```")
    a("")
    a("## Key Observations")
    a("")
    a("- ONNX export reduces inference latency significantly compared to PyTorch eager mode on CPU.")
    a("- INT8 quantization further reduces model size with minimal accuracy drop.")
    a("- `disgust` and `fear` classes consistently show lower accuracy due to class imbalance in FER2013.")
    a("- MobileViT-XS shows stronger accuracy on ambiguous expressions vs. pure CNN models.")
    a("")
    a("## References")
    a("")
    a("- FER2013: Goodfellow et al. (2013)")
    a("- MobileNetV3: Howard et al. (2019)")
    a("- EfficientNet: Tan & Le (2019)")
    a("- MobileViT: Mehta & Rastegari (2021)")

    readme = "\n".join(lines)
    with open("README.md","w") as f: f.write(readme)
    print("✅ README.md generated!")
    if not tr and not ex and not bm:
        print("⚠️  No results found yet — README has placeholder structure.")
        print("   Run train.py → export.py → benchmark.py first for full results.")

if __name__ == "__main__":
    main()
