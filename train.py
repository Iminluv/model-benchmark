"""
Facial Emotion Recognition - Fine-tuning Lightweight Models on FER2013
Models: MobileNetV3-Small, EfficientNet-B0, MobileViT-XS,
        MobileViT-S, EfficientViT-M2, RepViT-M1,
        GhostNetV2, EfficientNet-B2, MobileNetV2
Backend: CUDA / MPS / CPU auto-detect

Requirements:
    pip install torch torchvision timm transformers datasets onnx onnxruntime tqdm pillow
"""

import os, time, json, argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, models
from datasets import load_dataset
from PIL import Image
import numpy as np
from tqdm import tqdm

# ── Config ─────────────────────────────────────────────────────────────────
NUM_CLASSES  = 7
IMG_SIZE     = 224
BATCH_SIZE   = 32
EPOCHS       = 15
LR           = 1e-3
WEIGHT_DECAY = 1e-4
EMOTIONS     = ['angry','disgust','fear','happy','sad','surprise','neutral']

ALL_MODELS   = [
    "mobilenetv3",      # 2.5M  torchvision
    "efficientnet_b0",  # 5.3M  torchvision
    "mobilevit_xs",     # 2.3M  HuggingFace transformers
    "mobilevit_s",      # 5.6M  timm
    "efficientvit_m2",  # 4.2M  timm
    "repvit_m1",        # 7.3M  timm
    "ghostnetv2",       # 6.1M  timm
    "efficientnet_b2",  # 9.2M  torchvision
    "mobilenetv2",      # 3.4M  torchvision
]

# ── Device ─────────────────────────────────────────────────────────────────
def get_device():
    if torch.backends.mps.is_available():
        print("Device: Apple MPS"); return torch.device("mps")
    elif torch.cuda.is_available():
        print("Device: CUDA");      return torch.device("cuda")
    else:
        print("Device: CPU");       return torch.device("cpu")

# ── Data ───────────────────────────────────────────────────────────────────
def get_transforms(split="train"):
    base = [
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
    ]
    aug = [
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
    ] if split == "train" else []
    norm = [
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ]
    return transforms.Compose(base + aug + norm)

class FERDataset(torch.utils.data.Dataset):
    def __init__(self, hf_ds, split="train"):
        self.data = hf_ds
        self.tf   = get_transforms(split)
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        item = self.data[idx]
        img  = item['image']
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.array(img))
        return self.tf(img), item['label']

def load_data():
    print("\nLoading FER2013 from HuggingFace...")
    ds        = load_dataset("AutumnQiu/fer2013")
    splits    = ds.keys()
    val_split = 'valid' if 'valid' in splits else 'validation'
    train_ds  = FERDataset(ds['train'],   'train')
    val_ds    = FERDataset(ds[val_split], 'val')
    test_ds   = FERDataset(ds['test'],    'val')
    mk = lambda d, sh: DataLoader(d, batch_size=BATCH_SIZE, shuffle=sh, num_workers=0)
    print(f"Train: {len(train_ds):,} | Val: {len(val_ds):,} | Test: {len(test_ds):,}")
    return mk(train_ds,True), mk(val_ds,False), mk(test_ds,False)

# ── Models ─────────────────────────────────────────────────────────────────
def get_model(name):
    """
    Returns (model, head_modules).
    head_modules: list of nn.Module objects forming the classification head,
    used to selectively unfreeze during phase-1 training.
    """
    import timm

    # ── torchvision ────────────────────────────────────────────────────────
    if name == "mobilenetv3":
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, NUM_CLASSES)
        head = [m.classifier]

    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, NUM_CLASSES)
        head = [m.classifier]

    elif name == "efficientnet_b2":
        m = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.DEFAULT)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, NUM_CLASSES)
        head = [m.classifier]

    elif name == "mobilenetv2":
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, NUM_CLASSES)
        head = [m.classifier]

    # ── HuggingFace MobileViT-XS ───────────────────────────────────────────
    elif name == "mobilevit_xs":
        try:
            from transformers import MobileViTForImageClassification, MobileViTConfig
            cfg = MobileViTConfig(num_labels=NUM_CLASSES, image_size=IMG_SIZE)
            m   = MobileViTForImageClassification(cfg)
            head = [m.classifier]
        except ImportError:
            print("  transformers not found, falling back to MobileNetV3-Large")
            m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
            m.classifier[3] = nn.Linear(m.classifier[3].in_features, NUM_CLASSES)
            head = [m.classifier]

    # ── timm models ────────────────────────────────────────────────────────
    elif name == "mobilevit_s":
        m    = timm.create_model("mobilevit_s", pretrained=True, num_classes=NUM_CLASSES)
        head = [m.head]

    elif name == "efficientvit_m2":
        m    = timm.create_model("efficientvit_m2", pretrained=True, num_classes=NUM_CLASSES)
        head = [m.head]

    elif name == "repvit_m1":
        # timm identifier: repvit_m1_0
        m    = timm.create_model("repvit_m1_0", pretrained=True, num_classes=NUM_CLASSES)
        head = [m.head]

    elif name == "ghostnetv2":
        # timm identifier: ghostnetv2_100
        m    = timm.create_model("ghostnetv2_100", pretrained=True, num_classes=NUM_CLASSES)
        head = [m.classifier]

    else:
        raise ValueError(f"Unknown model: {name}")

    print(f"  Parameters: {sum(p.numel() for p in m.parameters())/1e6:.2f}M")
    return m, head

# ── Training loop ──────────────────────────────────────────────────────────
def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    total_loss = correct = total = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for imgs, labels in tqdm(loader, desc="  "+("Train" if train else "Eval "), leave=False):
            imgs, labels = imgs.to(device), labels.to(device)
            if train: optimizer.zero_grad()
            out    = model(imgs)
            logits = out.logits if hasattr(out, 'logits') else out
            loss   = criterion(logits, labels)
            if train: loss.backward(); optimizer.step()
            total_loss += loss.item() * imgs.size(0)
            correct    += (logits.argmax(1) == labels).sum().item()
            total      += imgs.size(0)
    return total_loss / total, correct / total

# ── Train one model ────────────────────────────────────────────────────────
def train_model(name, train_loader, val_loader, test_loader, device):
    print(f"\n{'='*55}\n  Training: {name.upper()}\n{'='*55}")
    model, head_modules = get_model(name)
    model     = model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    os.makedirs("checkpoints", exist_ok=True)
    best_path = f"checkpoints/{name}_best.pth"
    best_val  = 0
    history   = []

    def make_opt(params, lr):
        return optim.AdamW(params, lr=lr, weight_decay=WEIGHT_DECAY)

    # Phase 1: freeze backbone, train head only (5 epochs)
    print("\n  Phase 1: head only (5 epochs)")
    for p in model.parameters():
        p.requires_grad_(False)
    for hm in head_modules:
        for p in hm.parameters():
            p.requires_grad_(True)
    opt = make_opt(filter(lambda p: p.requires_grad, model.parameters()), LR)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=5)
    for ep in range(1, 6):
        t0 = time.time()
        _, ta = run_epoch(model, train_loader, criterion, opt,  device, train=True)
        _, va = run_epoch(model, val_loader,   criterion, None, device, train=False)
        sch.step()
        print(f"  ep {ep:2d}/5  train={ta:.4f}  val={va:.4f}  [{time.time()-t0:.0f}s]")
        history.append({"epoch": ep, "train_acc": ta, "val_acc": va})
        if va > best_val:
            best_val = va
            torch.save(model.state_dict(), best_path)

    # Phase 2: full fine-tune (10 epochs)
    print("\n  Phase 2: full fine-tune (10 epochs)")
    for p in model.parameters():
        p.requires_grad_(True)
    opt = make_opt(model.parameters(), LR * 0.1)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
    for ep in range(6, 16):
        t0 = time.time()
        _, ta = run_epoch(model, train_loader, criterion, opt,  device, train=True)
        _, va = run_epoch(model, val_loader,   criterion, None, device, train=False)
        sch.step()
        print(f"  ep {ep:2d}/15 train={ta:.4f}  val={va:.4f}  [{time.time()-t0:.0f}s]")
        history.append({"epoch": ep, "train_acc": ta, "val_acc": va})
        if va > best_val:
            best_val = va
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=device))
    _, test_acc = run_epoch(model, test_loader, criterion, None, device, train=False)
    print(f"\n  Best Val: {best_val:.4f}  |  Test: {test_acc:.4f}")
    return model, {"model": name, "best_val_acc": best_val, "test_acc": test_acc, "history": history}

# ── Main ───────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models", nargs="+", default=ALL_MODELS,
        help="Model keys to train. Defaults to all 9. Example: --models mobilenetv3 ghostnetv2"
    )
    args = ap.parse_args()

    invalid = [n for n in args.models if n not in ALL_MODELS]
    if invalid:
        print(f"Unknown model(s): {invalid}")
        print(f"Valid options: {ALL_MODELS}")
        return

    device = get_device()
    train_loader, val_loader, test_loader = load_data()

    all_results = {}
    for name in args.models:
        _, res = train_model(name, train_loader, val_loader, test_loader, device)
        all_results[name] = res

    os.makedirs("results", exist_ok=True)
    out_path = "results/training_results.json"

    # Merge with any existing results to allow resuming partial runs
    if os.path.exists(out_path):
        with open(out_path) as f:
            existing = json.load(f)
        existing.update(all_results)
        all_results = existing

    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "="*55)
    print(f"  {'Model':<20} {'Val Acc':>10} {'Test Acc':>10}")
    print("  " + "-"*42)
    for n, r in all_results.items():
        print(f"  {n:<20} {r['best_val_acc']:>10.4f} {r['test_acc']:>10.4f}")
    print("\nSaved: results/training_results.json")
    print("Next:  python export.py")

if __name__ == "__main__":
    main()
