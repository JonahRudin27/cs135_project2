"""Compare cached MobileSAM vs EdgeSAM lesion masks (no models are run).

    python sam_compare.py

Prints agreement stats and writes results/sam_compare.png: both outlines on
the same photo (green = MobileSAM, magenta = EdgeSAM), for random images and
for the images where the two disagree most.
"""
import argparse

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from masking import STAGE_NAMES, mask_path
from p2_data import RESULTS, load_images, load_labels


def load(split, sam):
    with np.load(mask_path(split, sam)) as d:
        return d["masks"], d["stage"]


def iou(a, b):
    inter = np.logical_and(a, b).sum((1, 2))
    union = np.logical_or(a, b).sum((1, 2))
    return inter / np.maximum(union, 1)


def draw(img, masks_colors):
    out = img.copy()
    for m, color in masks_colors:
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, color, 2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--n-random", type=int, default=12)
    ap.add_argument("--n-worst", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(RESULTS / "sam_compare.png"))
    args = ap.parse_args()

    m_mob, s_mob = load(args.split, "mobilesam")
    m_edge, s_edge = load(args.split, "edgesam")
    agree = iou(m_mob, m_edge)
    a_mob, a_edge = m_mob.mean((1, 2)), m_edge.mean((1, 2))

    print(f"{args.split}: {len(agree)} images")
    print(f"  IoU between the two masks: median {np.median(agree):.2f}, mean {agree.mean():.2f}, "
          f"<0.5 for {np.mean(agree < 0.5):.1%} of images")
    print(f"  median mask area: MobileSAM {np.median(a_mob):.1%}, EdgeSAM {np.median(a_edge):.1%}")
    print("  prompt stage that produced the mask:")
    for k, name in enumerate(STAGE_NAMES):
        print(f"    {name:24s} MobileSAM {np.mean(s_mob == k):6.1%}   EdgeSAM {np.mean(s_edge == k):6.1%}")
    both_point = (s_mob == 0) & (s_edge == 0)
    if both_point.any():
        print(f"  IoU when both succeed from the center point alone ({both_point.mean():.0%} of images): "
              f"median {np.median(agree[both_point]):.2f}")

    if args.split == "train":
        y = load_labels()
        for lab, name in [(1, "cancer"), (0, "benign")]:
            print(f"  median IoU, {name}: {np.median(agree[y == lab]):.2f}")

    imgs, _ = load_images(args.split)
    rng = np.random.default_rng(args.seed)
    rand = rng.choice(len(agree), args.n_random, replace=False)
    worst = np.argsort(agree)[: args.n_worst]
    picks = [("random", i) for i in rand] + [("most different", i) for i in worst]

    ncol = 6
    nrow = int(np.ceil(len(picks) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.3 * ncol, 2.8 * nrow))
    for ax, (kind, i) in zip(axes.ravel(), picks):
        ax.imshow(draw(imgs[i], [(m_mob[i], (0, 255, 0)), (m_edge[i], (255, 0, 255))]))
        ax.set_title(f"#{i} ({kind})\nIoU {agree[i]:.2f}, stages M{s_mob[i]} / E{s_edge[i]}", fontsize=7,
                     color="firebrick" if kind != "random" else "black")
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes.ravel()[len(picks):]:
        ax.axis("off")
    fig.suptitle("Green = MobileSAM, magenta = EdgeSAM (same prompts and filters). "
                 "Stage 0 = center point, 1 = point + small box, 2 = point + large box. "
                 f"Last {args.n_worst}: lowest IoU between the two.", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(args.out, dpi=150)
    print(f"Figure -> {args.out}")


if __name__ == "__main__":
    main()
