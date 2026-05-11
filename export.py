"""
Export trained models to ONNX + apply INT8 dynamic quantization
Compares: PyTorch fp32 vs ONNX fp32 vs ONNX INT8
"""

import os, json, time
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort
import numpy as np
from torchvision import models
from torch.quantization import quantize_dynamic

NUM_CLASSES = 7
IMG_SIZE    = 48

# ── Rebuild model skeleton (must match train.py exactly) ───────────────────
def get_model(name):
    import timm

    if name == "mobilenetv3":
        m = models.mobilenet_v3_small(weights=None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, NUM_CLASSES)

    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, NUM_CLASSES)

    elif name == "efficientnet_b2":
        m = models.efficientnet_b2(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, NUM_CLASSES)

    elif name == "mobilenetv2":
        m = models.mobilenet_v2(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, NUM_CLASSES)

    elif name == "mobilevit_xs":
        try:
            from transformers import MobileViTForImageClassification, MobileViTConfig
            cfg = MobileViTConfig(num_labels=NUM_CLASSES, image_size=IMG_SIZE)
            m   = MobileViTForImageClassification(cfg)
        except ImportError:
            m = models.mobilenet_v3_large(weights=None)
            m.classifier[3] = nn.Linear(m.classifier[3].in_features, NUM_CLASSES)

    elif name == "mobilevit_s":
        m = timm.create_model("mobilevit_s", pretrained=False, num_classes=NUM_CLASSES)

    elif name == "efficientvit_m2":
        m = timm.create_model("efficientvit_m2", pretrained=False, num_classes=NUM_CLASSES)

    elif name == "repvit_m1":
        m = timm.create_model("repvit_m1_0", pretrained=False, num_classes=NUM_CLASSES)

    elif name == "ghostnetv2":
        m = timm.create_model("ghostnetv2_100", pretrained=False, num_classes=NUM_CLASSES)

    else:
        raise ValueError(f"Unknown model: {name}")

    return m

# ── Export to ONNX FP32 ────────────────────────────────────────────────────
def export_onnx(model, name, out_dir="onnx_models"):
    os.makedirs(out_dir, exist_ok=True)
    model.eval().cpu()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    path  = f"{out_dir}/{name}.onnx"

    class Wrapper(nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, x):
            out = self.m(x)
            return out.logits if hasattr(out, 'logits') else out

    torch.onnx.export(
        Wrapper(model), dummy, path,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    onnx.checker.check_model(path)
    size_mb = os.path.getsize(path) / 1e6
    print(f"  Exported {name}.onnx  ({size_mb:.1f} MB)")
    return path

# ── Latency benchmark ──────────────────────────────────────────────────────
def benchmark_onnx(path, n_runs=200):
    sess     = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    dummy    = np.random.randn(1, 3, IMG_SIZE, IMG_SIZE).astype(np.float32)
    for _ in range(10): sess.run(None, {inp_name: dummy})
    t0 = time.perf_counter()
    for _ in range(n_runs): sess.run(None, {inp_name: dummy})
    return round((time.perf_counter() - t0) / n_runs * 1000, 2)

def benchmark_pytorch(model, n_runs=200):
    model.eval().cpu()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        for _ in range(10): model(dummy)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs): model(dummy)
    return round((time.perf_counter() - t0) / n_runs * 1000, 2)

# ── INT8 dynamic quantization + ONNX export ────────────────────────────────
def quantize_and_export(model, name, out_dir="onnx_models"):
    model.cpu().eval()
    q_model = quantize_dynamic(model, {nn.Linear, nn.Conv2d}, dtype=torch.qint8)
    path    = f"{out_dir}/{name}_int8.onnx"

    class Wrapper(nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, x):
            out = self.m(x)
            return out.logits if hasattr(out, 'logits') else out

    try:
        dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
        torch.onnx.export(
            Wrapper(q_model), dummy, path,
            input_names=["input"], output_names=["logits"],
            opset_version=17,
        )
        size_mb = os.path.getsize(path) / 1e6
        print(f"  Quantized {name}_int8.onnx  ({size_mb:.1f} MB)")
        return path
    except Exception as e:
        print(f"  INT8 ONNX export failed for {name}: {e}")
        return None

# ── Main ───────────────────────────────────────────────────────────────────
def main():
    ckpt_dir  = "checkpoints"
    available = sorted(
        f.replace("_best.pth", "")
        for f in os.listdir(ckpt_dir)
        if f.endswith("_best.pth")
    ) if os.path.exists(ckpt_dir) else []

    if not available:
        print("No checkpoints found. Run train.py first.")
        return

    print(f"\nFound checkpoints: {available}")
    results = {}

    for name in available:
        print(f"\n{'='*55}\n  Exporting: {name.upper()}\n{'='*55}")
        model = get_model(name)
        model.load_state_dict(
            torch.load(f"{ckpt_dir}/{name}_best.pth", map_location="cpu")
        )

        pt_lat = benchmark_pytorch(model)
        print(f"  PyTorch FP32 latency : {pt_lat} ms")

        onnx_path = export_onnx(model, name)
        onnx_lat  = benchmark_onnx(onnx_path)
        onnx_size = round(os.path.getsize(onnx_path) / 1e6, 1)
        print(f"  ONNX FP32  latency   : {onnx_lat} ms")

        int8_path = quantize_and_export(model, name)
        int8_lat  = benchmark_onnx(int8_path) if int8_path else None
        int8_size = round(os.path.getsize(int8_path) / 1e6, 1) if int8_path else None

        speedup = round(pt_lat / onnx_lat, 2)
        print(f"  Speedup (PT -> ONNX) : {speedup}x")

        results[name] = {
            "pytorch_fp32_ms": pt_lat,
            "onnx_fp32_ms":    onnx_lat,
            "onnx_fp32_mb":    onnx_size,
            "onnx_int8_ms":    int8_lat,
            "onnx_int8_mb":    int8_size,
            "speedup_pt_onnx": speedup,
        }

    os.makedirs("results", exist_ok=True)

    # Merge latency results into training_results.json if it exists
    tr_path = "results/training_results.json"
    if os.path.exists(tr_path):
        with open(tr_path) as f: tr = json.load(f)
        for n in results:
            if n in tr: tr[n].update(results[n])
        with open(tr_path, "w") as f: json.dump(tr, f, indent=2)

    with open("results/export_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "="*65)
    print(f"  {'Model':<20} {'PT(ms)':>8} {'ONNX(ms)':>10} {'INT8(ms)':>10} {'Speedup':>8}")
    print("  " + "-"*58)
    for n, r in results.items():
        i8 = str(r['onnx_int8_ms']) if r['onnx_int8_ms'] else "N/A"
        print(f"  {n:<20} {r['pytorch_fp32_ms']:>8} {r['onnx_fp32_ms']:>10} {i8:>10} {r['speedup_pt_onnx']:>7}x")

    print("\nSaved: results/export_results.json")
    print("Next:  python benchmark.py")

if __name__ == "__main__":
    main()
