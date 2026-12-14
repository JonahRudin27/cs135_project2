"""Lesion masks from MobileSAM, cached once and reused by every pipeline.

Run once per split (GPU helps, but CPU is fine for ~1.9k images):

    python masking.py --split train --preview 12
    python masking.py --split test

That writes cache/masks_{split}.npz. features.py then applies a mask mode on
the fly with apply_mask(), so SAM never has to load again.

Prompts, tried in order until one gives a plausible mask (stored as `stage`):
  0  one positive point at the image center (lesions are nearly always centered)
  1  the center point + a box over the central 35% of the image
  2  the center point + a box over the central 60%
SAM returns 3 candidates per prompt. We keep the connected component touching
the center and reject candidates that are tiny, cover over half the photo, or
run along its edge (what SAM returns for a faint lesion: a patch of skin), then
take the highest predicted IoU. Faint lesions often end at stage 1-2 with a
roughly box-shaped mask, i.e. a center crop. If every stage fails (stage 3,
`fallback`), the mask is the whole image, so the lesion is never thrown away.
Negative points on the corners were tried and made things worse.

--sam edgesam uses EdgeSAM instead (9.58M params, no unused layers) and writes
cache/masks_edgesam_{split}.npz; features.py / train_ridge.py take the same flag.

MobileSAM: Zhang et al. 2023, "Faster Segment Anything". 9.81M parameters as
used (10.13M in the checkpoint, which keeps TinyViT's unused ImageNet head;
see load_mobile_sam).
"""
import argparse
import time
import urllib.request

import cv2
import numpy as np

from p2_data import CACHE, RESULTS, load_images

MOBILE_SAM_URL = "https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt"
EDGE_SAM_URL = "https://huggingface.co/spaces/chongzhou/EdgeSAM/resolve/main/weights/edge_sam.pth"
SAM_MODELS = ["mobilesam", "edgesam"]
DEFAULT_SAM = "mobilesam"
MASK_MODES = ["none", "blackout", "crop", "crop_blackout"]

# ImageNet mean in uint8: after normalization these pixels become exactly 0,
# so "blacked out" regions carry no signal into the backbone.
FILL_RGB = np.array([124, 116, 104], dtype=np.uint8)

MIN_AREA, MAX_AREA = 0.003, 0.5    # fraction of the image a lesion mask may cover
MAX_BORDER = 0.10                  # max fraction of the image's edge pixels a mask may touch


def pick_device(requested="auto"):
    import torch
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def mask_path(split, sam=DEFAULT_SAM):
    # MobileSAM keeps the original file names so earlier caches stay valid
    return CACHE / (f"masks_{split}.npz" if sam == "mobilesam" else f"masks_{sam}_{split}.npz")


def _download(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {url} -> {path}")
        urllib.request.urlretrieve(url, path)


def load_sam(sam, device):
    return {"mobilesam": load_mobile_sam, "edgesam": load_edge_sam}[sam](device)


def load_mobile_sam(device):
    import torch
    from mobile_sam import SamPredictor, sam_model_registry

    weights = CACHE / "weights" / "mobile_sam.pt"
    _download(MOBILE_SAM_URL, weights)

    sam = sam_model_registry["vit_t"](checkpoint=str(weights))
    n_ckpt = sum(p.numel() for p in sam.parameters())
    # The TinyViT encoder still holds its ImageNet classifier (norm_head + head,
    # 0.32M). MobileSAM never calls it (both lines are commented out in
    # TinyViT.forward), so drop it: what remains is exactly what runs.
    sam.image_encoder.norm_head = torch.nn.Identity()
    sam.image_encoder.head = torch.nn.Identity()
    sam = sam.to(device).eval()
    n_params = sum(p.numel() for p in sam.parameters())
    print(f"MobileSAM: {n_params / 1e6:.2f}M parameters used "
          f"({n_ckpt / 1e6:.2f}M in the checkpoint incl. the unused TinyViT classifier)")
    assert n_params < 10_000_000, "MobileSAM is over the 10M parameter limit"
    torch.set_grad_enabled(False)
    return SamPredictor(sam)


def load_edge_sam(device):
    """EdgeSAM (Zhou et al. 2023): RepViT encoder distilled from SAM, 9.58M params.

    edge_sam imports mmdet/mmengine at module level, but only for an optional
    box-proposal head that the standard model never builds, so empty stand-in
    modules are enough. Its checkpoint was saved on CUDA and its own loader has
    no map_location, so we load the weights ourselves (strictly).
    """
    import sys
    import types

    import torch

    for name, attrs in {"mmdet": [], "mmdet.models": [],
                        "mmdet.models.dense_heads": ["RPNHead", "CenterNetUpdateHead"],
                        "mmdet.models.necks": ["FPN"], "projects": [],
                        "projects.EfficientDet": ["efficientdet"], "mmengine": ["ConfigDict"]}.items():
        if name not in sys.modules:
            mod = types.ModuleType(name)
            for a in attrs:
                setattr(mod, a, None)
            sys.modules[name] = mod
    from edge_sam import SamPredictor, sam_model_registry

    weights = CACHE / "weights" / "edge_sam.pth"
    _download(EDGE_SAM_URL, weights)
    sam = sam_model_registry["edge_sam"](checkpoint=None)
    sam.load_state_dict(torch.load(weights, map_location="cpu"), strict=True)
    assert sam.rpn_head is None
    sam = sam.to(device).eval()
    n_params = sum(p.numel() for p in sam.parameters())
    print(f"EdgeSAM: {n_params / 1e6:.2f}M parameters")
    assert n_params < 10_000_000, "EdgeSAM is over the 10M parameter limit"
    torch.set_grad_enabled(False)
    return _EdgeSamAdapter(SamPredictor(sam))


class _EdgeSamAdapter:
    """EdgeSAM's predict() takes num_multimask_outputs instead of SAM's multimask_output."""

    def __init__(self, predictor):
        self.predictor = predictor

    def set_image(self, img):
        self.predictor.set_image(img)

    def predict(self, multimask_output=True, **kw):
        return self.predictor.predict(num_multimask_outputs=3 if multimask_output else 1, **kw)


def center_component(mask):
    """Keep only the connected component that contains (or is nearest) the center."""
    m = mask.astype(np.uint8)
    n, lab = cv2.connectedComponents(m)
    if n <= 1:
        return mask.astype(bool)
    h, w = m.shape
    c = lab[h // 2, w // 2]
    if c == 0:  # center not in any component: take the one closest to it
        ys, xs = np.nonzero(lab)
        i = np.argmin((ys - h / 2) ** 2 + (xs - w / 2) ** 2)
        c = lab[ys[i], xs[i]]
    keep = (lab == c).astype(np.uint8)
    # close small holes (hair, glare) inside the lesion
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return keep.astype(bool)


def border_fraction(m):
    edge = np.concatenate([m[0], m[-1], m[1:-1, 0], m[1:-1, -1]])
    return edge.mean()


def check_candidate(m):
    """Clean one SAM candidate; return (mask, reason it is rejected or None)."""
    m = center_component(m)
    area = m.mean()
    if area < MIN_AREA:
        return m, "too small"
    if area > MAX_AREA:
        return m, "too large"
    if border_fraction(m) > MAX_BORDER:
        return m, "touches edge"
    return m, None


def choose_mask(masks, scores):
    """Best SAM candidate after cleanup, or (all-ones, fallback=True).

    Faint lesions make SAM return a big patch of skin instead; those masks are
    large and run off the photo, so they are rejected by area and border contact.
    """
    h, w = masks.shape[1:]
    best, best_score = None, -np.inf
    for m, s in zip(masks, scores):
        m, reason = check_candidate(m)
        if reason is None and s > best_score:
            best, best_score = m, float(s)
    if best is None:
        return np.ones((h, w), bool), float(scores.max()), True
    return best, best_score, False


BOX_FRACS = (0.35, 0.6)   # half-width of the central box prompts, as a fraction of the image
STAGE_NAMES = ["center point", "point + small box", "point + large box", "fallback (whole image)"]


def build_prompts(h, w):
    """The prompt cascade, in the order it is tried."""
    center = np.array([[w / 2, h / 2]], np.float32)
    prompts = [dict(point_coords=center, point_labels=np.array([1]))]
    for f in BOX_FRACS:
        box = np.array([w / 2 * (1 - f), h / 2 * (1 - f), w / 2 * (1 + f), h / 2 * (1 + f)])
        prompts.append(dict(point_coords=center, point_labels=np.array([1]), box=box))
    return prompts


def segment(predictor, imgs):
    n, h, w = imgs.shape[:3]
    prompts = build_prompts(h, w)

    out = np.ones((n, h, w), bool)
    score = np.zeros(n, np.float32)
    stage = np.full(n, len(prompts), np.int8)   # len(prompts) = fallback to whole image
    for i, img in enumerate(imgs):
        predictor.set_image(img)
        for k, p in enumerate(prompts):
            masks, scores, _ = predictor.predict(multimask_output=True, **p)
            m, sc, failed = choose_mask(masks, scores)
            if not failed:
                out[i], score[i], stage[i] = m, sc, k
                break
        if (i + 1) % 200 == 0 or i + 1 == n:
            counts = np.bincount(stage[: i + 1], minlength=len(prompts) + 1)
            print(f"  {i + 1}/{n} masks, by stage (point, small box, large box, fallback): {counts.tolist()}")
    return out, score, stage


def load_masks(split, sam=DEFAULT_SAM):
    """(masks, fallback) where fallback marks images whose mask is the whole photo."""
    with np.load(mask_path(split, sam)) as d:
        return d["masks"], d["fallback"]


def _square_bbox(mask, margin):
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    side = max(ys.max() - ys.min(), xs.max() - xs.min()) * (1 + 2 * margin)
    side = int(np.clip(side, 32, max(h, w)))
    y0 = int(np.clip(round(cy - side / 2), 0, h - side))
    x0 = int(np.clip(round(cx - side / 2), 0, w - side))
    return y0, x0, side


def apply_mask(imgs, masks, mode, margin=0.15):
    """Return new images for a mask mode (same shape as the input).

    none           unchanged
    blackout       pixels outside the mask set to the ImageNet mean color
    crop           square crop around the mask (+margin), resized back up
    crop_blackout  blackout, then crop
    """
    assert mode in MASK_MODES, mode
    if mode == "none":
        return imgs
    out = imgs.copy()
    h, w = imgs.shape[1:3]
    for i in range(len(imgs)):
        m = masks[i]
        if "blackout" in mode:
            out[i][~m] = FILL_RGB
        if "crop" in mode and m.any() and not m.all():
            y0, x0, s = _square_bbox(m, margin)
            out[i] = cv2.resize(out[i][y0:y0 + s, x0:x0 + s], (w, h), interpolation=cv2.INTER_AREA)
    return out


def save_preview(imgs, masks, fallback, path, n=12):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    idx = np.linspace(0, len(imgs) - 1, n).astype(int)
    rows = ["overlay"] + MASK_MODES[1:]
    fig, axes = plt.subplots(len(rows), n, figsize=(1.8 * n, 1.9 * len(rows)))
    for j, i in enumerate(idx):
        ov = imgs[i].copy()
        cnts, _ = cv2.findContours(masks[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(ov, cnts, -1, (0, 255, 0), 2)
        axes[0, j].imshow(ov)
        axes[0, j].set_title(f"#{i}" + (" FALLBACK" if fallback[i] else ""), fontsize=7)
        for r, mode in enumerate(MASK_MODES[1:], start=1):
            axes[r, j].imshow(apply_mask(imgs[i:i + 1], masks[i:i + 1], mode)[0])
    for r, name in enumerate(rows):
        axes[r, 0].set_ylabel(name, fontsize=8)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    print(f"Preview -> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["train", "test", "both"], default="both")
    ap.add_argument("--sam", choices=SAM_MODELS, default=DEFAULT_SAM)
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--limit", type=int, default=None, help="only the first N images (smoke test, not cached)")
    ap.add_argument("--preview", type=int, default=0, help="save a grid of N examples to results/")
    ap.add_argument("--force", action="store_true", help="recompute even if the cache exists")
    args = ap.parse_args()

    predictor = None
    for split in (["train", "test"] if args.split == "both" else [args.split]):
        path = mask_path(split, args.sam)
        imgs, ids = load_images(split)
        if args.limit:
            imgs, ids = imgs[: args.limit], ids[: args.limit]
        if path.exists() and not args.force and not args.limit:
            print(f"{path} exists (use --force to redo)")
            masks, fallback = load_masks(split, args.sam)
        else:
            if predictor is None:
                device = pick_device(args.device)
                print(f"Device: {device}")
                predictor = load_sam(args.sam, device)
            print(f"Segmenting {len(imgs)} {split} images")
            t0 = time.time()
            masks, score, stage = segment(predictor, imgs)
            print(f"  {(time.time() - t0) / len(imgs) * 1000:.0f} ms/image")
            fallback = stage == len(BOX_FRACS) + 1
            if not args.limit:
                CACHE.mkdir(exist_ok=True)
                np.savez_compressed(path, masks=masks, score=score, stage=stage, fallback=fallback, image_ids=ids)
                print(f"Saved {path}")
        areas = masks.reshape(len(masks), -1).mean(1)
        print(f"{split}: fallback {fallback.mean():.1%}, mask area median {np.median(areas[~fallback]):.1%} (non-fallback)")
        if args.preview:
            suffix = "" if args.sam == "mobilesam" else f"_{args.sam}"
            save_preview(imgs, masks, fallback, RESULTS / f"mask_preview{suffix}_{split}.png",
                         n=min(args.preview, len(imgs)))


if __name__ == "__main__":
    main()
