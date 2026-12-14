"""Figure of the MobileSAM masking steps, for the report.

    python sam_figure.py                 # 2 images solved by the center point, 2 that needed a box
    python sam_figure.py --ids 0 14 52   # specific train image indices

For each image, one row per prompt tried, up to the one that succeeded:
  col 1     the image with that prompt drawn (star = positive point, box)
  cols 2-4  SAM's 3 candidate masks with predicted IoU, area and the verdict
            (rejected: too small / too large / touches edge; kept = best IoU)
  cols 5-7  on the successful row: final mask, and the crop / crop_blackout
            images that are fed to the backbones
Reruns SAM on just these images, through the same functions as masking.py.
"""
import argparse

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import masking
from p2_data import RESULTS, load_images, load_labels


def draw_prompt(ax, img, prompt):
    ax.imshow(img)
    x, y = prompt["point_coords"][0]
    ax.plot(x, y, marker="*", ms=14, color="lime", mec="black", mew=0.8)
    if "box" in prompt:
        x0, y0, x1, y1 = prompt["box"]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="yellow", lw=1.5))


def overlay(img, mask, color, alpha=0.45):
    out = img.astype(np.float32).copy()
    out[mask] = (1 - alpha) * out[mask] + alpha * np.array(color, np.float32)
    return out.astype(np.uint8)


def contour(img, mask, color=(0, 255, 0), width=2):
    out = img.copy()
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, color, width)
    return out


def frame(ax, color, lw=3):
    for sp in ax.spines.values():
        sp.set_edgecolor(color)
        sp.set_linewidth(lw)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", type=int, nargs="*", help="train image indices (default: picked from cached stages)")
    ap.add_argument("--per-stage", type=int, default=2)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--sam", choices=masking.SAM_MODELS, default=masking.DEFAULT_SAM)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None, help="default results/sam_steps[_{sam}].png")
    args = ap.parse_args()

    imgs, ids = load_images("train")
    y = load_labels()
    if args.ids:
        picks = args.ids
    else:
        with np.load(masking.mask_path("train", args.sam)) as d:
            stage = d["stage"]
        rng = np.random.default_rng(args.seed)
        picks = [int(i) for k in (0, 1) for i in rng.choice(np.flatnonzero(stage == k), args.per_stage, replace=False)]

    predictor = masking.load_sam(args.sam, masking.pick_device(args.device))
    out = args.out or str(RESULTS / ("sam_steps.png" if args.sam == "mobilesam" else f"sam_steps_{args.sam}.png"))
    sam_name = {"mobilesam": "MobileSAM", "edgesam": "EdgeSAM"}[args.sam]
    h, w = imgs.shape[1:3]
    prompts = masking.build_prompts(h, w)

    # run the cascade, keeping every candidate for the figure
    rows = []
    for i in picks:
        predictor.set_image(imgs[i])
        for k, p in enumerate(prompts):
            raw, scores, _ = predictor.predict(multimask_output=True, **p)
            checked = [masking.check_candidate(m) for m in raw]
            final, _, failed = masking.choose_mask(raw, scores)
            rows.append(dict(i=i, k=k, prompt=p, raw=raw, scores=scores, checked=checked,
                             final=None if failed else final))
            if not failed:
                break

    ncol = 7
    fig, axes = plt.subplots(len(rows), ncol, figsize=(2.1 * ncol, 2.35 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, row in enumerate(rows):
        i, img = row["i"], imgs[row["i"]]
        ax = axes[r, 0]
        draw_prompt(ax, img, row["prompt"])
        label = "cancer" if y[i] else "benign"
        ax.set_title(f"train #{i} ({label})\nprompt: {masking.STAGE_NAMES[row['k']]}", fontsize=7)

        kept = None
        if row["final"] is not None:
            kept = max((j for j, (_, why) in enumerate(row["checked"]) if why is None),
                       key=lambda j: row["scores"][j])
        for j in range(3):
            ax = axes[r, 1 + j]
            m_raw, (m_clean, why) = row["raw"][j], row["checked"][j]
            ax.imshow(contour(overlay(img, m_raw, (255, 40, 40)), m_clean, (255, 255, 0), 1))
            verdict = "KEPT" if j == kept else (f"rejected: {why}" if why else "rejected: lower IoU")
            ax.set_title(f"candidate {j + 1}: IoU {row['scores'][j]:.2f}, area {m_clean.mean():.0%}\n{verdict}",
                         fontsize=6.5, color="green" if j == kept else "black")
            frame(ax, "green" if j == kept else ("red" if why else "gray"), lw=3 if j == kept else 1)

        if row["final"] is not None:
            m = row["final"][None]
            panels = [(contour(img, row["final"]), "final mask"),
                      (masking.apply_mask(img[None], m, "crop")[0], "crop -> backbone"),
                      (masking.apply_mask(img[None], m, "crop_blackout")[0], "crop_blackout -> backbone")]
            for c, (im, title) in enumerate(panels, start=4):
                axes[r, c].imshow(im)
                axes[r, c].set_title(title, fontsize=7)
        else:
            axes[r, 4].text(0.5, 0.5, "no candidate passed\n-> try next prompt", ha="center", va="center",
                            fontsize=8, transform=axes[r, 4].transAxes)
            for c in (4, 5, 6):
                axes[r, c].axis("off")
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(f"{sam_name} lesion masking. Red = SAM's raw candidate, yellow outline = after keeping the "
                 "center component and filling holes. Rejected if <0.3% or >50% of the image, "
                 "or touching >10% of its edge.", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out, dpi=160)
    print(f"Figure -> {out}  (images {picks})")


if __name__ == "__main__":
    main()
