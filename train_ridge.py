"""L2-regularized ("ridge") logistic regression on cached image features.

    # one run per backbone x mask mode, scored with patient-grouped CV
    python train_ridge.py --backbones efficientnet_b0 deit_tiny_distilled_patch16_224 --masks none crop --tabular

    # concatenate several backbones into one feature vector
    python train_ridge.py --backbones efficientnet_b0 tiny_vit_5m_224 --masks crop --tabular --combine

    # complexity curve figure (for 2C), then refit on all data and write predictions
    python train_ridge.py --backbones efficientnet_b0 --masks crop --tabular --plot --predict

CV: StratifiedGroupKFold grouped by patient, stratified on (label, age group)
so every fold gets some of the rare young positives. Repeated over --seeds
splits. For each C we pool each seed's out-of-fold predictions and compute
the Problem 2 metric (min AUROC over the three age groups) plus overall AUROC.
C is chosen by --select, averaged over seeds.

Outputs (results/):
  leaderboard.csv            one row per config, appended on every run
  curves/{config}.csv        per C / seed / fold train and validation AUROC
  curves/{config}.png        train vs. validation AUROC against C (--plot)
  oof/{config}.npz           out-of-fold probabilities at the chosen C (for 2D)
  preds/{config}.txt         test probabilities from the refit model (--predict)
  --write-submission also copies those to yproba1_test.txt.
"""
import argparse
import shutil
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from features import BACKBONES, feat_path, mask_label
from masking import DEFAULT_SAM, SAM_MODELS
from p2_data import (AGE_LABELS, RESULTS, ROOT, age_groups, encode_tabular, group_aurocs,
                     load_labels, load_meta, min_group_auroc, safe_auroc)

DEFAULT_CS = np.logspace(-5, 1, 13)
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)


# ---------------------------------------------------------------- features

def build_X(backbones, mask, tta, tabular, sam=DEFAULT_SAM):
    """Train/test design matrices plus the column index range of the tabular block."""
    tr_meta, te_meta = load_meta("train"), load_meta("test")
    blocks_tr, blocks_te = [], []
    for b in backbones:
        ftr, fte = feat_path(b, mask, tta, "train", sam), feat_path(b, mask, tta, "test", sam)
        if not ftr.exists():
            raise FileNotFoundError(f"{ftr} missing: run features.py --backbones {b} --masks {mask} "
                                    f"--tta {tta} --sam {sam}")
        blocks_tr.append(np.load(ftr))
        blocks_te.append(np.load(fte) if fte.exists() else None)
    n_img = sum(b.shape[1] for b in blocks_tr)
    if tabular:
        tab_tr, tab_te = encode_tabular(tr_meta, te_meta)
        blocks_tr.append(tab_tr.to_numpy())
        blocks_te.append(tab_te.to_numpy())
    X_tr = np.hstack(blocks_tr).astype(np.float64)
    X_te = None if any(b is None for b in blocks_te) else np.hstack(blocks_te).astype(np.float64)
    return X_tr, X_te, (n_img, X_tr.shape[1])


def make_model(C, tab_cols, tab_weight, pca):
    """Standardize -> (upweight tabular columns) -> (PCA) -> L2 logistic regression.

    With ~1000 image dims and ~20 tabular dims under one L2 penalty, the
    tabular block barely counts; multiplying its standardized columns by
    tab_weight makes their coefficients cheaper (a lighter penalty on them).
    """
    steps = [StandardScaler()]
    if tab_weight != 1 and tab_cols[1] > tab_cols[0]:
        lo, hi = tab_cols
        def scale_tab(X, lo=lo, hi=hi, w=tab_weight):
            X = X.copy()
            X[:, lo:hi] *= w
            return X
        steps.append(FunctionTransformer(scale_tab))
    if pca:
        steps.append(PCA(n_components=pca, random_state=0))
    steps.append(LogisticRegression(C=C, max_iter=5000))
    return make_pipeline(*steps)


# ---------------------------------------------------------------- CV

def folds(y, ages, groups, seed, n_folds):
    strat = y * len(AGE_LABELS) + ages
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), strat, groups))


def fit_fold(X, y, tr, va, C, tab_cols, tab_weight, pca):
    with warnings.catch_warnings():
        # numpy 2.0 + macOS Accelerate emits spurious overflow warnings from matmul
        warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)
        m = make_model(C, tab_cols, tab_weight, pca).fit(X[tr], y[tr])
        return m.predict_proba(X[tr])[:, 1], m.predict_proba(X[va])[:, 1]


def cross_validate(X, y, ages, groups, Cs, seeds, n_folds, tab_cols, tab_weight, pca, n_jobs):
    """Per-fold rows and per-(C, seed) pooled out-of-fold scores."""
    splits = {s: folds(y, ages, groups, s, n_folds) for s in seeds}
    tasks = [(C, s, k, tr, va) for C in Cs for s in seeds for k, (tr, va) in enumerate(splits[s])]
    outs = Parallel(n_jobs=n_jobs)(
        delayed(fit_fold)(X, y, tr, va, C, tab_cols, tab_weight, pca) for C, s, k, tr, va in tasks)

    fold_rows, oof = [], {}
    for (C, s, k, tr, va), (p_tr, p_va) in zip(tasks, outs):
        fold_rows.append(dict(C=C, seed=s, fold=k,
                              train_auroc=safe_auroc(y[tr], p_tr),
                              val_auroc=safe_auroc(y[va], p_va),
                              train_min_group=min_group_auroc(y[tr], p_tr, ages[tr]),
                              val_min_group=min_group_auroc(y[va], p_va, ages[va])))
        oof.setdefault((C, s), np.zeros(len(y)))[va] = p_va

    pooled_rows = []
    for (C, s), p in oof.items():
        row = dict(C=C, seed=s, oof_auroc=safe_auroc(y, p), oof_min_group=min_group_auroc(y, p, ages))
        row.update({f"oof_{g}": v for g, v in group_aurocs(y, p, ages).items()})
        pooled_rows.append(row)
    return pd.DataFrame(fold_rows), pd.DataFrame(pooled_rows), oof


# ---------------------------------------------------------------- outputs

def plot_curve(fold_df, best_C, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for col, label, color in [("train_auroc", "train", "tab:blue"), ("val_auroc", "validation", "tab:orange")]:
        jitter = 1 + (0.04 if col == "val_auroc" else -0.04)
        ax.scatter(fold_df["C"] * jitter, fold_df[col], s=8, alpha=0.3, color=color)
        g = fold_df.groupby("C")[col]
        ax.plot(g.mean().index, g.mean(), "-o", ms=4, color=color, label=f"{label} (mean over folds)")
    ax.axvline(best_C, ls="--", color="gray", lw=1, label=f"chosen C = {best_C:.2g}")
    ax.set_xscale("log")
    ax.set_xlabel("C (inverse L2 strength; larger = more complex)")
    ax.set_ylabel("AUROC")
    ax.set_title(title, fontsize=8)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_config(name, X, X_te, tab_cols, y, ages, groups, args):
    t0 = time.time()
    fold_df, pooled_df, oof = cross_validate(X, y, ages, groups, args.Cs, args.seeds, args.folds,
                                             tab_cols, args.tab_weight, args.pca, args.jobs)
    by_C = pooled_df.groupby("C").agg(["mean", "std"])
    key = "oof_min_group" if args.select == "min_group" else "oof_auroc"
    best_C = float(by_C[(key, "mean")].idxmax())
    best = by_C.loc[best_C]
    fold_best = fold_df[fold_df.C == best_C]

    (RESULTS / "curves").mkdir(parents=True, exist_ok=True)
    (RESULTS / "oof").mkdir(parents=True, exist_ok=True)
    fold_df.merge(pooled_df, on=["C", "seed"]).to_csv(RESULTS / "curves" / f"{name}.csv", index=False)
    np.savez(RESULTS / "oof" / f"{name}.npz", oof=oof[(best_C, args.seeds[0])], y=y, ages=ages,
             img_id=load_meta("train")["img_id"].to_numpy(), C=best_C)

    row = dict(config=name, n_features=X.shape[1], best_C=best_C, select=args.select,
               min_group=best[("oof_min_group", "mean")], min_group_std=best[("oof_min_group", "std")],
               auroc=best[("oof_auroc", "mean")], auroc_std=best[("oof_auroc", "std")],
               **{g: best[(f"oof_{g}", "mean")] for g in AGE_LABELS},
               train_auroc=fold_best["train_auroc"].mean(),
               seeds=len(args.seeds), folds=args.folds, tab_weight=args.tab_weight, pca=args.pca,
               time=pd.Timestamp.now().isoformat(timespec="seconds"))
    lb = RESULTS / "leaderboard.csv"
    pd.DataFrame([row]).to_csv(lb, mode="a", header=not lb.exists(), index=False)

    print(f"{name}\n  C={best_C:.2g}  min-group AUROC {row['min_group']:.4f} ± {row['min_group_std']:.4f}"
          f"  overall {row['auroc']:.4f} ± {row['auroc_std']:.4f}  train {row['train_auroc']:.3f}"
          f"  [young {row['young']:.3f} adult {row['adult']:.3f} senior {row['senior']:.3f}]"
          f"  ({time.time() - t0:.0f}s)")

    if args.plot:
        plot_curve(fold_df, best_C, f"{name}  ({len(args.seeds)}x{args.folds}-fold patient-grouped CV)",
                   RESULTS / "curves" / f"{name}.png")
    if args.predict:
        if X_te is None:
            raise FileNotFoundError("test features missing; rerun features.py with --splits train test")
        model = make_model(best_C, tab_cols, args.tab_weight, args.pca).fit(X, y)
        p = model.predict_proba(X_te)[:, 1]
        (RESULTS / "preds").mkdir(parents=True, exist_ok=True)
        out = RESULTS / "preds" / f"{name}.txt"
        np.savetxt(out, p, fmt="%.6f")
        check = np.loadtxt(out)
        assert check.ndim == 1 and len(check) == len(load_meta("test")) and ((check >= 0) & (check <= 1)).all()
        print(f"  test predictions -> {out} (mean {p.mean():.3f})")
        if args.write_submission:
            shutil.copy(out, ROOT / "yproba1_test.txt")
            print("  copied to yproba1_test.txt")
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbones", nargs="*", default=["efficientnet_b0"],
                    help="feature caches to use, or 'all'; pass none (empty) with --tabular for a tabular-only baseline")
    ap.add_argument("--masks", nargs="+", default=["none"])
    ap.add_argument("--tta", type=int, default=1)
    ap.add_argument("--sam", choices=SAM_MODELS, default=DEFAULT_SAM, help="which SAM's masks the features used")
    ap.add_argument("--combine", action="store_true", help="concatenate all backbones instead of one run each")
    ap.add_argument("--tabular", action="store_true", help="append age, symptoms and region one-hot")
    ap.add_argument("--tab-weight", type=float, default=1.0, help="scale on standardized tabular columns")
    ap.add_argument("--pca", type=int, default=0, help="PCA components before the classifier (0 = off)")
    ap.add_argument("--Cs", type=float, nargs="+", default=list(DEFAULT_CS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--select", choices=["min_group", "auroc"], default="min_group")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--predict", action="store_true", help="refit on all train data, predict test")
    ap.add_argument("--write-submission", action="store_true", help="also copy predictions to yproba1_test.txt")
    args = ap.parse_args()
    if args.write_submission and not args.predict:
        ap.error("--write-submission needs --predict")

    y = load_labels()
    meta = load_meta("train")
    ages, groups = age_groups(meta), meta["patient_id"].to_numpy()
    print(f"{len(y)} images, {y.mean():.1%} positive, {len(set(groups))} patients; "
          f"positives per age group: {dict(zip(AGE_LABELS, np.bincount(ages, weights=y).astype(int).tolist()))}")

    if args.backbones == ["all"]:
        args.backbones = list(BACKBONES)
    if not args.backbones:
        if not args.tabular:
            ap.error("no backbones and no --tabular: nothing to train on")
        configs = [([], "none")]
    elif args.combine:
        configs = [(args.backbones, m) for m in args.masks]
    else:
        configs = [([b], m) for b in args.backbones for m in args.masks]

    rows = []
    for bbs, mask in configs:
        if bbs:
            X, X_te, (n_img, n_all) = build_X(bbs, mask, args.tta, args.tabular, args.sam)
            name = f"{'+'.join(bbs)}__{mask_label(mask, args.sam)}__tta{args.tta}" + ("__tab" if args.tabular else "")
        else:
            tab_tr, tab_te = encode_tabular(meta, load_meta("test"))
            X, X_te, (n_img, n_all) = tab_tr.to_numpy(), tab_te.to_numpy(), (0, tab_tr.shape[1])
            name = "tabular_only"
        if args.tab_weight != 1:
            name += f"_tw{args.tab_weight:g}"
        if args.pca:
            name += f"__pca{args.pca}"
        rows.append(run_config(name, X, X_te, (n_img, n_all), y, ages, groups, args))

    if len(rows) > 1:
        summary = pd.DataFrame(rows).sort_values("min_group", ascending=False)
        print("\nThis run, best first:")
        print(summary[["config", "best_C", "min_group", "min_group_std", "auroc", "young", "adult", "senior"]]
              .to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
