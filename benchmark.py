"""
Full benchmark: per-class accuracy + model size comparison
Generates results/benchmark_report.json
"""

import os, json
import torch
import torch.nn as nn
import numpy as np
import onnxruntime as ort
from torchvision import transforms, models
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

NUM_CLASSES = 7
IMG_SIZE    = 48
EMOTIONS    = ['angry','disgust','fear','happy','sad','surprise','neutral']

def get_transforms():
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

def evaluate_onnx(onnx_path, test_data):
    sess     = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    tf       = get_transforms()
    preds, gts = [], []
    for item in tqdm(test_data, desc=f"  {os.path.basename(onnx_path)[:30]}", leave=False):
        img = item['image']
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.array(img))
        x   = tf(img).unsqueeze(0).numpy()
        out = sess.run(None, {inp_name: x})[0]
        preds.append(int(np.argmax(out)))
        gts.append(item['label'])
    preds = np.array(preds); gts = np.array(gts)
    acc   = float((preds == gts).mean())
    per_class = {
        emo: round(float((preds[gts==i]==gts[gts==i]).mean()),4) if (gts==i).sum()>0 else 0.0
        for i, emo in enumerate(EMOTIONS)
    }
    return round(acc,4), per_class

def main():
    print("\n📦 Loading test set...")
    ds        = load_dataset("Jeneral/fer2013")
    test_data = ds['test']
    onnx_dir  = "onnx_models"

    if not os.path.exists(onnx_dir) or not any(f.endswith(".onnx") for f in os.listdir(onnx_dir)):
        print("❌ No ONNX models found. Run export.py first."); return

    report = {}
    for fname in sorted(f for f in os.listdir(onnx_dir) if f.endswith(".onnx")):
        path = os.path.join(onnx_dir, fname)
        name = fname.replace(".onnx","")
        print(f"\n  Evaluating: {name}")
        acc, per_class = evaluate_onnx(path, test_data)
        size = round(os.path.getsize(path)/1e6, 2)
        print(f"  Accuracy: {acc:.4f}  |  Size: {size} MB")
        report[name] = {"test_accuracy":acc, "model_size_mb":size, "per_class_accuracy":per_class}

    os.makedirs("results", exist_ok=True)
    with open("results/benchmark_report.json","w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "="*55)
    print(f"  {'Model':<25} {'Acc':>8} {'Size MB':>8}")
    print("  "+"-"*43)
    for n, r in report.items():
        print(f"  {n:<25} {r['test_accuracy']:>8.4f} {r['model_size_mb']:>8}")
    print("\n✅ Saved → results/benchmark_report.json")
    print("▶  Next: python generate_readme.py")

if __name__ == "__main__":
    main()
