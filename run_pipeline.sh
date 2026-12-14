#!/usr/bin/env bash
# Full Part 2 run: masks -> features -> ridge leaderboard.
# On Colab/Kaggle: clone the repo, put x_train_img.npz / x_test_img.npz in it
# (gdown ids are in starter_notebook.ipynb), then `bash run_pipeline.sh`.
# Every step is cached, so rerunning skips what is already done.
set -euo pipefail
cd "$(dirname "$0")"

pip install -q -r requirements.txt

BACKBONES="${BACKBONES:-all}"                       # or e.g. "efficientnet_b0 tiny_vit_5m_224"
MASKS="${MASKS:-none blackout crop crop_blackout}"
TTA="${TTA:-4}"

# 1) MobileSAM lesion masks (once per split) + a preview to eyeball
python masking.py --split both --preview 12

# 2) frozen-backbone features for every backbone x mask mode (the GPU step)
python features.py --backbones $BACKBONES --masks $MASKS --tta "$TTA"

# 3) tabular-only baseline, then ridge on every backbone x mask, image + tabular
python train_ridge.py --backbones --tabular
python train_ridge.py --backbones $BACKBONES --masks $MASKS --tta "$TTA" --tabular

echo
echo "Done. Leaderboard: results/leaderboard.csv. Pick the best config, then e.g.:"
echo "  python train_ridge.py --backbones <bb> --masks <mask> --tta $TTA --tabular --plot --predict --write-submission"
