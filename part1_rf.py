"""Problem 1 model as a script: random forest on tabular + one pair of image features.

    python part1_rf.py            # features (cached) + the Problem 1 selection, ~10 min
    python part1_rf.py --show     # print the cached choice

Ported from starter_notebook.ipynb (cells 14-34) without changing the method:
  * 16 hand-made image features: 11 from a GrabCut lesion mask (RGB std inside
    the lesion, circularity, 7 log Hu moments) + 5 from the whole image (RGB
    std, left/right and top/bottom mirror asymmetry)
  * every pair of those 16, each added to the tabular features, scored by
    5-fold StratifiedGroupKFold AUROC; the top 10 rechecked on seeds 1-5
  * grid search over 300 RF settings for the best pair, kept only if it beats
    the original settings on fresh seeds 11-15
The result is saved to cache/part1_rf_config.json; ensemble.py --rf-member
uses it via member_X() and make_rf().
"""
import argparse
import itertools
import json

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from p2_data import CACHE, encode_tabular, load_images, load_labels, load_meta

RF_PARAMS = dict(n_estimators=300, min_samples_leaf=3, max_features="sqrt", class_weight="balanced", n_jobs=-1)
PARAM_GRID = {
    "max_depth": [None, 4, 8, 12, 20],
    "min_samples_leaf": [1, 2, 4, 8, 16],
    "max_features": ["sqrt", 0.25, 0.5, 0.75],
    "class_weight": [None, "balanced", "balanced_subsample"],
}
CONFIG = CACHE / "part1_rf_config.json"


# ------------------------------------------------- image features (notebook cell 14)

def lesion_mask(img, work_size=128, iters=5):
    """GrabCut lesion mask seeded with a center prior (uint8 0/255) + outer contour."""
    h, w = img.shape[:2]
    s = work_size
    small = cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA)
    small = cv2.bilateralFilter(small, 7, 40, 7)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)

    yy, xx = np.mgrid[:s, :s]
    r = np.hypot(xx - (s - 1) / 2, yy - (s - 1) / 2) / (s / 2)
    gc = np.full((s, s), cv2.GC_PR_BGD, np.uint8)
    gc[r < 0.55] = cv2.GC_PR_FGD
    gc[r < 0.08] = cv2.GC_FGD
    b = max(2, int(0.04 * s))
    gc[:b, :] = gc[-b:, :] = gc[:, :b] = gc[:, -b:] = cv2.GC_BGD

    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(lab, gc, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    m = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=2)

    n, lbl, _, cent = cv2.connectedComponentsWithStats(m)
    keep = lbl[s // 2, s // 2]
    if keep == 0 and n > 1:
        d = np.hypot(cent[1:, 0] - s / 2, cent[1:, 1] - s / 2)
        keep = 1 + int(np.argmin(d))
    m = np.where(lbl == keep, 255, 0).astype(np.uint8) if keep else np.zeros_like(m)

    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    m = cv2.GaussianBlur(m, (9, 9), 0)
    _, m = cv2.threshold(m, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((h, w), np.uint8), None
    largest = max(contours, key=cv2.contourArea)
    clean = np.zeros((h, w), np.uint8)
    cv2.drawContours(clean, [largest], -1, 255, thickness=cv2.FILLED)
    return clean, largest


def color_std_features(img, mask=None):
    pixels = img.reshape(-1, 3).astype(np.float64)
    if mask is not None and mask.any():
        pixels = pixels[mask.reshape(-1) > 0]
    return pixels.std(axis=0)


def jaggedness_feature(contour):
    if contour is None:
        return np.nan
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, closed=True)
    return np.nan if perimeter == 0 else 4 * np.pi * area / perimeter ** 2


def hu_moment_features(mask):
    hu = cv2.HuMoments(cv2.moments(mask, binaryImage=True)).flatten()
    return -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)


def extract_image_features(imgs):
    rows = []
    for img in imgs:
        mask, contour = lesion_mask(img)
        std_r, std_g, std_b = color_std_features(img, mask)
        rows.append([std_r, std_g, std_b, jaggedness_feature(contour), *hu_moment_features(mask)])
    cols = ["std_R", "std_G", "std_B", "jaggedness"] + [f"hu_{i}" for i in range(1, 8)]
    return pd.DataFrame(rows, columns=cols)


# ------------------------------------------------- notebook cell 17

def simple_image_features(imgs):
    x = imgs.astype(np.float32) / 255.0
    h, w = x.shape[1:3]
    color_std = x.reshape(len(x), -1, 3).std(axis=1)
    asym_lr = np.abs(x[:, :, : w // 2] - x[:, :, ::-1][:, :, : w // 2]).mean(axis=(1, 2, 3))
    asym_ud = np.abs(x[:, : h // 2] - x[:, ::-1][:, : h // 2]).mean(axis=(1, 2, 3))
    return pd.DataFrame({"std_R": color_std[:, 0], "std_G": color_std[:, 1], "std_B": color_std[:, 2],
                         "asym_lr": asym_lr, "asym_ud": asym_ud})


def image_features(split):
    """The 16 Problem 1 image features for a split, cached to cache/part1_feats_{split}.csv."""
    path = CACHE / f"part1_feats_{split}.csv"
    if path.exists():
        return pd.read_csv(path)
    imgs, _ = load_images(split)
    print(f"Part 1 image features for {split} (GrabCut, ~30 s)...")
    df = pd.concat([extract_image_features(imgs).add_prefix("mask_"),
                    simple_image_features(imgs).add_prefix("simple_")], axis=1)
    CACHE.mkdir(exist_ok=True)
    df.to_csv(path, index=False)
    return df


def tabular():
    tab_tr, tab_te = encode_tabular(load_meta("train"), load_meta("test"))
    return tab_tr, tab_te


# ------------------------------------------------- selection (notebook cells 19-34)

def cv_auroc(X, y, groups, params, seed=0, n_folds=5):
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    scores = []
    for tr, va in cv.split(X, y, groups):
        rf = RandomForestClassifier(random_state=seed, **params).fit(X.iloc[tr], y[tr])
        scores.append(roc_auc_score(y[va], rf.predict_proba(X.iloc[va])[:, 1]))
    return float(np.mean(scores))


def select():
    y = load_labels()
    groups = load_meta("train")["patient_id"].to_numpy()
    tab, _ = tabular()
    img = image_features("train")
    image_features("test")
    with_pair = lambda pair: pd.concat([tab, img[list(pair)]], axis=1)

    base = cv_auroc(tab, y, groups, RF_PARAMS)
    print(f"tabular only: AUROC {base:.4f}")

    pairs = list(itertools.combinations(img.columns, 2))
    print(f"scoring {len(pairs)} pairs...")
    res = pd.DataFrame([dict(a=a, b=b, auroc=cv_auroc(with_pair((a, b)), y, groups, RF_PARAMS)) for a, b in pairs])
    top = res.sort_values("auroc", ascending=False).head(10).copy()
    top["recheck"] = [np.mean([cv_auroc(with_pair((r.a, r.b)), y, groups, RF_PARAMS, seed=s) for s in [1, 2, 3, 4, 5]])
                      for r in top.itertuples()]
    top = top.sort_values("recheck", ascending=False)
    best_pair = [top.iloc[0].a, top.iloc[0].b]
    print(f"best pair {best_pair}: recheck AUROC {top.iloc[0].recheck:.4f}")

    X = with_pair(best_pair)
    print("grid search over 300 settings...")
    search = GridSearchCV(RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=1), PARAM_GRID,
                          scoring="roc_auc", cv=StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0),
                          n_jobs=-1)
    search.fit(X, y, groups=groups)
    tuned = dict(RF_PARAMS, **search.best_params_)

    def fresh(params):
        return np.mean([cv_auroc(X, y, groups, params, seed=s) for s in [11, 12, 13, 14, 15]])

    orig_auc, tuned_auc = fresh(RF_PARAMS), fresh(tuned)
    final = tuned if tuned_auc > orig_auc else RF_PARAMS
    print(f"original {orig_auc:.4f} vs tuned {tuned_auc:.4f} on fresh seeds -> "
          f"{'tuned' if final is tuned else 'original'}: {final}")

    cfg = dict(best_pair=best_pair, params=final, tabular_auroc=base, pair_recheck_auroc=float(top.iloc[0].recheck),
               orig_auroc=float(orig_auc), tuned_auroc=float(tuned_auc))
    CONFIG.write_text(json.dumps(cfg, indent=2))
    print(f"saved {CONFIG}")
    return cfg


# ------------------------------------------------- used by ensemble.py

def load_config():
    if not CONFIG.exists():
        raise FileNotFoundError(f"{CONFIG} missing: run `python part1_rf.py` first")
    return json.loads(CONFIG.read_text())


def member_X():
    """(X_train, X_test) DataFrames for the chosen Problem 1 model."""
    pair = load_config()["best_pair"]
    tab_tr, tab_te = tabular()
    return (pd.concat([tab_tr, image_features("train")[pair]], axis=1),
            pd.concat([tab_te, image_features("test")[pair]], axis=1))


def make_rf(seed=0):
    params = dict(load_config()["params"])
    params["n_jobs"] = 1          # the caller parallelizes over folds
    return RandomForestClassifier(random_state=seed, **params)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    print(json.dumps(load_config(), indent=2) if a.show else "")
    if not a.show:
        select()
