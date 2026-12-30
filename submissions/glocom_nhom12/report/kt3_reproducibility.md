# KT3: reproducibility and unresolved scope

## MLOps tracking — archived measurements, no retraining

The original notebook writes fold0_history.csv ... fold4_history.csv containing per-epoch training loss, validation AUC (EMA without TTA), learning rate and elapsed seconds. The five original non-identifying logs are recovered from the November backup and included in src/history (30 epochs per fold; no patient IDs). It also creates a separate genuine TensorBoard run from the existing five final held-out fold measurements (EMA + TTA), not per-epoch logs. Do not interpret final-fold AUC as a learning curve.

From the submission directory (install into an isolated environment):

```sh
python -m pip install -r src/requirements-kt3.txt
python src/export_tensorboard_history.py --out /path/to/new-kt3-events
tensorboard --logdir /path/to/new-kt3-events --host 127.0.0.1
python src/test_kt3_tools.py
```

With original private logs, add `--histories src/history` and choose a new output directory. Do not publicly upload private data, checkpoints, source image identifiers or private experiment metadata. There is no public historical W&B run.

## Explainability (XAI) — implementation only, real case verification pending

The new saliency function differentiates the average of the four original TTA view probabilities with respect to the original model input, using the original held-out fold model. The score is compared with the archived OOF probability before returning an attribution. The caller must supply original authenticated weights, exact preprocessing and the authorized normalized development tensor. It is not Grad-CAM, a segmentation mask, evidence of causal reasoning, or a clinically validated explanation. No patient image or fabricated heatmap is included. The five later F0 weights are from a different preprocessing/evaluation protocol and cannot be used to demonstrate the M4 result. A case review should include at least three TP and two FP/FN chosen by a predeclared sampling rule from the same original OOF cohort, with clinical interpretation and the original score; not done here.

## Missing architecture ablation and topic 2.3 evaluation

| Configuration | Evaluation data | ROC-AUC | Status |
|---|---|---:|---|
| Original hybrid, final EMA + TTA | 800 development OOF | 0.94890625 | Reported original |
| Class-prior baseline | Same folds | 0.5 | Reported original |
| ConvNeXt-Tiny only | Same folds required | — | Not trained/evaluated in the submitted archive |
| ResNet-RS50 only | Same folds required | — | Not trained/evaluated in the submitted archive |

The class-prior baseline is not a backbone ablation. The original notebook already supports single-backbone configurations, but their quantitative comparative results are absent. No new run is claimed. The registered topic requires separate OD/OC segmentation metrics and vCDR prediction error. The present model has binary output and does not generate OD/OC masks, so those metrics cannot be calculated from its scores. Reference vCDR is not a prediction. An earlier RIM-ONE DL segmentation study on the historical gd5 branch is a separate cohort and cannot fill the REFUGE evaluation. Clinical calibration, independent labelled test evaluation and patient/eye-level independence remain unverified.
