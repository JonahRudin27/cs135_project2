"""Frozen pretrained backbones -> one feature vector per image, cached to disk.

    python features.py --backbones efficientnet_b0 deit_tiny_distilled_patch16_224 --masks none crop
    python features.py --backbones all --masks none blackout crop crop_blackout --tta 4
    python features.py --list

Each run writes cache/feats/{backbone}__{mask}__tta{k}__{split}.npy for the
train and test splits. Masked modes need cache/masks_{split}.npz from
masking.py. train_ridge.py only reads these files, so this is the only step
that needs a GPU.

Every backbone is checked against the 10M parameter limit, counted on the
full pretrained model *including* its ImageNet classifier head, before the
head is removed.
"""
import argparse

import numpy as np

from masking import DEFAULT_SAM, MASK_MODES, SAM_MODELS, apply_mask, load_masks, pick_device
from p2_data import CACHE, load_images

# Pretrained (ImageNet) timm models under 10M params. Counts are timm's
# numbers for the full model; the script re-checks them at load time.
BACKBONES = {
    # CNNs
    "efficientnet_b0": "CNN, 5.3M",
    "efficientnet_b1": "CNN, 7.8M",
    "mobilenetv3_large_100": "CNN, 5.5M",
    "regnety_008": "CNN, 6.3M",
    "mobilenetv4_conv_medium": "CNN, 9.7M",
    # transformers / hybrids
    "deit_tiny_distilled_patch16_224": "ViT, 5.9M",
    # default tag carries a 21k-class head (12.1M); the in1k head is 5.4M
    "tiny_vit_5m_224.dist_in22k_ft_in1k": "ViT (distilled), 5.4M",
    "mobilevit_s": "CNN+ViT hybrid, 5.6M",
    "fastvit_t8": "CNN+ViT hybrid, 4.0M",
    "efficientvit_b1": "CNN+ViT hybrid, 9.1M",
}
PARAM_LIMIT = 10_000_000
FEAT_DIR = CACHE / "feats"


def mask_label(mask, sam=DEFAULT_SAM):
    """Name of a mask mode in file/config names; non-default SAM models get a suffix."""
    return mask if mask == "none" or sam == DEFAULT_SAM else f"{mask}-{sam}"


def feat_path(backbone, mask, tta, split, sam=DEFAULT_SAM):
    return FEAT_DIR / f"{backbone}__{mask_label(mask, sam)}__tta{tta}__{split}.npy"


def load_backbone(name, device):
    import sys

    import timm
    import torch

    if name.startswith("tiny_vit") and "mobile_sam" in sys.modules:
        # importing mobile_sam re-registers timm's tiny_vit_* with SAM's variant
        raise RuntimeError("mobile_sam is imported in this process; it replaces timm's TinyViT. "
                           "Run features.py in a fresh process (or restart the kernel).")

    model = timm.create_model(name, pretrained=True)
    n_full = sum(p.numel() for p in model.parameters())
    if n_full >= PARAM_LIMIT:
        raise ValueError(f"{name} has {n_full / 1e6:.2f}M params (limit 10M)")
    model.reset_classifier(0)            # forward() now returns pooled features
    model = model.to(device).eval()
    cfg = timm.data.resolve_model_data_config(model)
    print(f"{name}: {n_full / 1e6:.2f}M params with head, "
          f"{model.num_features}-d features, input {cfg['input_size'][1:]}")
    torch.set_grad_enabled(False)
    return model, cfg


def dihedral(x, k):
    """k-th of the 8 rotations/flips of an NCHW batch (lesions have no 'up')."""
    import torch
    if k >= 4:
        x = torch.flip(x, dims=[3])
    return torch.rot90(x, k % 4, dims=[2, 3])


def embed(model, cfg, imgs, device, tta=1, batch_size=64):
    """Mean of features over `tta` dihedral views, using the model's own preprocessing."""
    import torch
    import torch.nn.functional as F

    size = cfg["input_size"][1:]
    mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
    mode = "bicubic" if cfg.get("interpolation") == "bicubic" else "bilinear"
    views = [0, 4, 2, 6, 1, 3, 5, 7][:tta]   # identity, hflip, rot180, vflip, ...

    out = []
    for s in range(0, len(imgs), batch_size):
        x = torch.from_numpy(imgs[s:s + batch_size]).permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=size, mode=mode, align_corners=False, antialias=True)
        x = ((x - mean) / std).to(device)
        f = sum(model(dihedral(x, k)).float() for k in views) / len(views)
        out.append(f.cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbones", nargs="+", default=["efficientnet_b0"],
                    help="timm model names, or 'all' for every entry in BACKBONES")
    ap.add_argument("--masks", nargs="+", default=["none"], choices=MASK_MODES)
    ap.add_argument("--sam", choices=SAM_MODELS, default=DEFAULT_SAM, help="which cached masks to use")
    ap.add_argument("--tta", type=int, default=1, choices=[1, 2, 4, 8], help="dihedral views to average")
    ap.add_argument("--splits", nargs="+", default=["train", "test"], choices=["train", "test"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list", action="store_true", help="print the backbone shortlist and exit")
    args = ap.parse_args()

    if args.list:
        for k, v in BACKBONES.items():
            print(f"  {k:36s} {v}")
        return

    backbones = list(BACKBONES) if args.backbones == ["all"] else args.backbones
    device = pick_device(args.device)
    print(f"Device: {device}")
    FEAT_DIR.mkdir(parents=True, exist_ok=True)

    images = {s: load_images(s)[0] for s in args.splits}
    masks = {}
    if any(m != "none" for m in args.masks):
        masks = {s: load_masks(s, args.sam)[0] for s in args.splits}

    for name in backbones:
        todo = [(m, s) for m in args.masks for s in args.splits
                if args.force or not feat_path(name, m, args.tta, s, args.sam).exists()]
        if not todo:
            print(f"{name}: all cached")
            continue
        model, cfg = load_backbone(name, device)
        for mask, split in todo:
            imgs = apply_mask(images[split], masks.get(split), mask) if mask != "none" else images[split]
            feats = embed(model, cfg, imgs, device, tta=args.tta, batch_size=args.batch_size)
            np.save(feat_path(name, mask, args.tta, split, args.sam), feats)
            print(f"  {mask_label(mask, args.sam):22s} {split:5s} -> {feats.shape}")
        del model
        if device == "cuda":
            import torch
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
