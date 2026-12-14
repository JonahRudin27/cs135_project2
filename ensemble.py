"""Average the predicted probabilities of several ridge models, scored with CV.

    python ensemble.py --backbones mobilenetv3_large_100 tiny_vit_5m_224.dist_in22k_ft_in1k --tabular
    python ensemble.py ... --tabular-member      # also average in the tabular-only ridge model
    python ensemble.py ... --rf-member           # also average in the Problem 1 random forest (part1_rf.py)
    python ensemble.py ... --predict --write-submission

Each member is a train_ridge.py-style model (one backbone's features, plus
tabular if --tabular). For every seed, all members use the *same* patient-
grouped folds; each member's C is chosen by its own CV (as in train_ridge.py),
and the ensemble's out-of-fold prediction is the mean of the members'
out-of-fold probabilities. The members alone and the concatenated-features
model are scored on the same folds, so the rows are directly comparable.
"""
import argparse
import shutil

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from features import BACKBONES
from p2_data import AGE_LABELS, RESULTS, ROOT, age_groups, group_aurocs, load_labels, load_meta, min_group_auroc, safe_auroc
from train_ridge import DEFAULT_CS, build_X, cross_validate, folds, make_model


def score(y, ages, p):
    row = dict(min_group=min_group_auroc(y, p, ages), auroc=safe_auroc(y, p))
    row.update(group_aurocs(y, p, ages))
    return row


def fit_member(X, tab_cols, y, ages, groups, args):
    """Choose C by CV; return (C, {seed: oof at that C})."""
    _, pooled, oof = cross_validate(X, y, ages, groups, args.Cs, args.seeds, args.folds, tab_cols, 1.0, 0, args.jobs)
    key = "oof_min_group" if args.select == "min_group" else "oof_auroc"
    C = float(pooled.groupby("C")[key].mean().idxmax())
    return C, {s: oof[(C, s)] for s in args.seeds}


def _rf_fold(X, y, tr, va, seed):
    import part1_rf
    return va, part1_rf.make_rf(seed).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]


def rf_oof(y, ages, groups, args):
    """Problem 1 random forest, out-of-fold on exactly the folds the ridge members use."""
    import part1_rf
    X, X_te = part1_rf.member_X()
    out = {}
    for s in args.seeds:
        res = Parallel(n_jobs=args.jobs)(delayed(_rf_fold)(X, y, tr, va, s)
                                         for tr, va in folds(y, ages, groups, s, args.folds))
        p = np.zeros(len(y))
        for va, pv in res:
            p[va] = pv
        out[s] = p
    return X, X_te, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbones", nargs="+", required=True)
    ap.add_argument("--mask", default="none")
    ap.add_argument("--tta", type=int, default=4)
    ap.add_argument("--tabular", action="store_true", help="append tabular features to each image member")
    ap.add_argument("--tabular-member", action="store_true",
                    help="add the tabular-only ridge model (no image features) as another member")
    ap.add_argument("--rf-member", action="store_true",
                    help="add the Problem 1 random forest (run part1_rf.py first) as another member")
    ap.add_argument("--Cs", type=float, nargs="+", default=list(DEFAULT_CS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--select", choices=["min_group", "auroc"], default="min_group")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--predict", action="store_true", help="refit members on all data, average test probabilities")
    ap.add_argument("--write-submission", action="store_true", help="also copy to yproba1_test.txt")
    args = ap.parse_args()
    if args.write_submission and not args.predict:
        ap.error("--write-submission needs --predict")

    y = load_labels()
    meta = load_meta("train")
    ages, groups = age_groups(meta), meta["patient_id"].to_numpy()
    short = {b: b.split(".")[0] for b in args.backbones}

    members, rows = {}, []
    for b in args.backbones:
        X, X_te, tab_cols = build_X([b], args.mask, args.tta, args.tabular)
        C, oof = fit_member(X, tab_cols, y, ages, groups, args)
        members[b] = dict(X=X, X_te=X_te, tab_cols=tab_cols, C=C, oof=oof)
        for s in args.seeds:
            rows.append(dict(model=short[b], C=C, seed=s, **score(y, ages, oof[s])))
        print(f"{short[b]}: C={C:.2g}")

    image_members = list(members)
    if args.tabular_member:
        X, X_te, tab_cols = build_X([], args.mask, args.tta, True)
        C, oof = fit_member(X, tab_cols, y, ages, groups, args)
        members["tabular_only"] = dict(X=X, X_te=X_te, tab_cols=tab_cols, C=C, oof=oof)
        short["tabular_only"] = "tabular_only"
        for s in args.seeds:
            rows.append(dict(model="tabular_only", C=C, seed=s, **score(y, ages, oof[s])))
        print(f"tabular_only: C={C:.2g}")
    if args.rf_member:
        X, X_te, oof = rf_oof(y, ages, groups, args)
        members["part1_rf"] = dict(X=X, X_te=X_te, rf=True, oof=oof)
        short["part1_rf"] = "part1_rf"
        for s in args.seeds:
            rows.append(dict(model="part1_rf", C=np.nan, seed=s, **score(y, ages, oof[s])))
        print("part1_rf: done")
    extras = [k for k in members if k not in image_members]
    all_name = "average incl. " + " + ".join(extras) if extras else None

    for s in args.seeds:
        p = np.mean([members[b]["oof"][s] for b in image_members], axis=0)
        rows.append(dict(model="average of probabilities", C=np.nan, seed=s, **score(y, ages, p)))
        if extras:
            p = np.mean([m["oof"][s] for m in members.values()], axis=0)
            rows.append(dict(model=all_name, C=np.nan, seed=s, **score(y, ages, p)))

    Xc, _, tab_c = build_X(args.backbones, args.mask, args.tta, args.tabular)
    Cc, oof_c = fit_member(Xc, tab_c, y, ages, groups, args)
    for s in args.seeds:
        rows.append(dict(model="concatenated features", C=Cc, seed=s, **score(y, ages, oof_c[s])))

    df = pd.DataFrame(rows)
    order = list(dict.fromkeys(df["model"]))
    summary = df.groupby("model", sort=False).agg(
        min_group=("min_group", "mean"), min_group_std=("min_group", "std"),
        auroc=("auroc", "mean"), auroc_std=("auroc", "std"),
        **{g: (g, "mean") for g in AGE_LABELS}).loc[order]
    print(f"\n{len(args.seeds)} seeds x {args.folds}-fold patient-grouped CV, identical folds for every row:")
    print(summary.to_string(float_format="%.4f"))

    # per-seed head-to-head on identical splits
    final = all_name or "average of probabilities"
    avg = df[df.model == final].set_index("seed")
    rivals = [short[b] for b in members] + (["average of probabilities"] if extras else [])
    for r in rivals:
        mem = df[df.model == r].set_index("seed")
        wins = int((avg["min_group"] > mem["min_group"]).sum())
        wins_auc = int((avg["auroc"] > mem["auroc"]).sum())
        print(f"'{final}' beats '{r}' on {wins}/{len(args.seeds)} seeds (worst group), "
              f"{wins_auc}/{len(args.seeds)} (overall)")

    tag = "ensemble__" + "+".join(short.values()) + f"__{args.mask}__tta{args.tta}" + ("__tab" if args.tabular else "")
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / f"{tag}.csv", index=False)

    if args.predict:
        ps = []
        for m in members.values():
            if m.get("rf"):
                import part1_rf
                model = part1_rf.make_rf(0).set_params(n_jobs=-1).fit(m["X"], y)
            else:
                model = make_model(m["C"], m["tab_cols"], 1.0, 0).fit(m["X"], y)
            ps.append(model.predict_proba(m["X_te"])[:, 1])
        p = np.mean(ps, axis=0)
        (RESULTS / "preds").mkdir(parents=True, exist_ok=True)
        out = RESULTS / "preds" / f"{tag}.txt"
        np.savetxt(out, p, fmt="%.6f")
        check = np.loadtxt(out)
        assert check.ndim == 1 and len(check) == len(load_meta("test")) and ((check >= 0) & (check <= 1)).all()
        print(f"\ntest predictions -> {out} (mean {p.mean():.3f})")
        if args.write_submission:
            shutil.copy(out, ROOT / "yproba1_test.txt")
            print("copied to yproba1_test.txt")


if __name__ == "__main__":
    main()
