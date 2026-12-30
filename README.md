# The Misspecification Gap in Model-Guided Design

Code and verified numerical results for the study of forecast error when a surrogate ranks candidates and the top `K` are sent for measurement.

A design round fits a surrogate on measured data, ranks a library by predicted value, and treats the predicted mean of the selected batch as a forecast of what that batch will deliver. That forecast is systematically wrong. The error is a misspecification gap: it measures how far the reported score sits from the conditional mean of the outcome given that score. A score that already reports that conditional mean is unbiased on any selected subset, by the tower property, so selection itself does not create the gap.

The gap has a closed form. It vanishes when the outcome is Gaussian, persists even under a perfect ranking, and changes sign with the shape of the upper tail. A model-free upper-tail compression index, computed from measured outcomes before any model is fitted, predicts the gap. Recalibrating with isotonic regression plus a linear tail on a held-out slice removes most of the forecast error and leaves the selected batch unchanged.

## What the experiments find

On ProteinGym substitution assays with a ridge surrogate, the reported score overpromises on most assay and training-fraction cells. In the first selection pass recorded in `results/verified_numbers.txt`, 92.8% of 607 cells (204 assays after a ceiling filter) have a positive shortfall; median predicted gain is 1.091 against 0.748 realized, and median shortfall is 0.303. The same file records a Spearman correlation of −0.4703 between the tail index and the normalized shortfall.

The later assay-level comparison in `results/probeAQ_static.txt` (198 assays) reports a median gap of 0.175 for the reported score, 0.063 after isotonic recalibration, and 0.017 after the tail-linear estimator (isotonic regression below the 80th percentile of calibration scores and a least-squares line above it). Mean absolute gaps in that table are 0.249, 0.092, and 0.057. The tail-linear forecast is closer than the reported score on 87% of assays. Because the map is strictly increasing, the selected batch and the realized gain stay the same.

The same gap appears with other surrogates, under shifted splits, on Design-Bench tasks, on several non-protein tables, and for a published reward model scoring HelpSteer and HelpSteer2 responses. Under distribution shift, recalibration fitted on the training slice can make the forecast worse; a small random pilot of candidates restores a usable forecast. Details and the supporting output files are listed below.

Every number in this README is taken from `results/`. The manuscript source is not part of this repository.

## Repository layout

```
theory/         closed-form checks and tail-shape simulations
experiments/    selection, recalibration, and plotting scripts
results/        verified summaries of the experiment outputs
figures/        plots written by the two plotting scripts
```

### `theory/`

- `theory/shortfall_theorem.py` — compares the Hermite closed form with direct simulation for linear, saturating, bimodal, and long-tailed fitness.
- `theory/normalized_shortfall.py` — evaluates the normalized shortfall against accuracy for the same shapes.
- `theory/tail_shape_simulation.py` — relates upper-tail compression to the sign of the shortfall.

### `experiments/`

Shared modules (imported under the names `probeE` and `probeH`):

- `experiments/recalibration_rules.py` — Probe E. Ridge surrogate on additive substitution features; compares raw top-`K` with calibration, lower-confidence, and shrinkage selection rules. Writes `probeE.csv`.
- `experiments/conditional_mean_recalibration.py` — Probe H. Same splits; compares the reported score with isotonic, binned, and Tweedie forecasts. Writes `probeH.csv`. Defines `tail_index` and `iso_fit`.
- `experiments/diversity_rules.py` — Probe G. Caps how many selected variants may share a mutated position. Writes `probeG.csv`.

Tail index and earlier recalibration checks:

- `experiments/tail_index.py` — computes the tail-compression index per assay and joins it to Probe C rows. Writes `tailcomp.csv`. Needs `probeC_rows.jsonl` and `ref.csv`, which are not in this repository.
- `experiments/tail_weighted_real_assays.py` — Probe I. Tail-weighted shrinkage between linear calibration and isotonic regression. Writes `probeI.csv`.
- `experiments/shrunk_recalibration.py` — convex blend of linear and isotonic forecasts on synthetic shapes. Writes `blend.csv`.
- `experiments/synthetic_grid.py` — sinh-arcsinh shape sweep of the gap. Writes `simgrid.csv`.
- `experiments/tail_weighted_recalibration.py` — tail-weighted cross-validation of the shrinkage weight. Writes `tailcv.csv`.
- `experiments/shape_robustness.py` — tail index versus gap on twelve fixed distributions. Writes `shapes.csv`.
- `experiments/prospective_tau.py` — leave-one-shape-out forecast of the gap from the tail index, using `tailcv.csv`.
- `experiments/prospective_tau_anchored.py` — the same test with the forecast forced through zero at a Gaussian tail.
- `experiments/plot_synthetic_grid.py` — plots `simgrid.csv` to `sim_recalibration.pdf`.
- `experiments/plot_recalibration.py` — plots `blend.csv` to `recalibration.pdf`.

Several of the synthetic scripts insert `/home/claude/probe` on `sys.path` and import `probeH`. They run only after that path (or an equivalent) provides `probeH`.

### `experiments/gaps/`

ProteinGym probes. Most take the assay CSV directory as `sys.argv[1]` and write a `probe*.csv` in the working directory. Later scripts import `probeE` and `probeH`, which are the two modules named above; copy or link them into `experiments/gaps/` under those names before running.

- `probeK.py` — ridge, random forest, gradient boosting, and nearest neighbours.
- `probeL.py` — leave-one-assay-out forecast of the gap from the tail index; reads `probeH.csv`.
- `probeM.py` — three successive design rounds with the measured batch fed back into training.
- `probeO.py` — closed-form gap from each assay’s empirical quantile function; reads `probeH.csv`.
- `probeP.py` — zero-shot language-model scores and split-conformal rules. Zero-shot columns are read from `PROBEP_ZS`.
- `probeQ.py` — linear, cross-fitted isotonic, and tail-weighted isotonic baselines; training-only tail index.
- `probeR.py` — shifted splits: held-out positions, held-out amino acids, low-fitness training, multiple substitutions.
- `probeS.py` — greedy, UCB, expected improvement, and Thompson sampling.
- `probeT.py` — calibration drift between the training slice and the candidate pool; oracle fit on the candidates.
- `probeU.py` — closed form and Hermite coefficients as gap forecasts, compared with the tail index.
- `probeV.py` — batch-level intervals for realized gain.
- `probeW.py` — ridge on ESM-2 residue representations. Needs the ProteinGym reference CSV as `sys.argv[2]`.
- `probeX.py` — shrinks the isotonic correction using score-shift proxies that do not use candidate fitness.
- `probeZ.py` — the ESM-2 ridge under the five splits of Probe R / Probe X.
- `probeAA.py` — splits the gap into a term that survives more training data and an estimation term.
- `probeAB.py` — linear and random-Fourier readouts on ESM-2 representations; Tweedie with a cross-validated bandwidth.
- `probeAC.py` — pilot transfer: offset and slope from a small random pilot.
- `probeAD.py` — pilot-validated choice among six forecasts.
- `probeAE.py` — the same choice with a one-standard-error guard that keeps calibration isotonic as the default.
- `probeAF.py` — variants of the guarded rule, chosen on a development half of the assays.
- `probeAG.py` — four-round campaign in which every forecast is fixed before the batch is measured.
- `probeAH.py` — bootstrap intervals and two decision analyses from saved Probe AE and Probe AG forecasts.
- `probeAI.py` — stronger surrogates and tail-aware recalibrators on random splits.
- `probeAJ.py` — surrogate families with a tail-slope diagnostic, conformal recentering, and multiple-substitution assays.
- `probeAK.py` — Design-Bench tasks with ridge, warped Gaussian process, deep ensemble, COMs, and RoMA.
- `probeAL.py` — bootstrap intervals from saved Probe Q, Probe T, and Probe AE forecasts.
- `probeAQ.py` — tail-linear recalibration as the default forecast, on static splits, a campaign, and surrogate families.
- `probeAR.py` — measured gap and tail slope against the values implied by a Gaussian copula.
- `probeAS.py` — TF-Bind-8 evolutionary search; designs scored by the exact oracle.
- `fig1_quartiles.py` — quartile table for the shortfall by accuracy and by tail index; reads `probeC.csv` and `tailcomp.csv`.
- `finite_n.py` — finite-library check of the closed form.
- `compact.py` — integer summaries of saved Probe Q, H, R, S, and T tables.
- `test_probeAC.py`, `test_probeAD.py`, `test_probeAE.py`, `test_probeAF.py` — synthetic checks of the pilot rules.

### `experiments/multidomain/` and the remaining domain probes

- `experiments/multidomain/probeJ.py` — the ProteinGym selection pipeline on any numeric table or sequence table given by a JSON spec. Writes `probeJ.csv`.
- `experiments/gaps/probeAM.py` — gap decomposition on the Probe J datasets, ridge and deep ensemble.
- `experiments/gaps/probeAO.py` — UCI superconductor descriptors and Design-Bench element counts through one protocol.
- `experiments/gaps/probeAN.py` — HelpSteer / HelpSteer2 with a frozen SmolLM2-135M encoder and a trained head.
- `experiments/gaps/probeAP.py` — the same datasets scored with Skywork-Reward-V2-Qwen3-0.6B, including best-of-`n`.

### `results/` and `figures/`

`results/` holds the transcribed, checked summaries. The per-row CSVs produced by the scripts are not stored here. `figures/sim_recalibration.pdf` and `figures/recalibration.pdf` are the outputs of the two plotting scripts. `results/verified_numbers.txt` is a verification log, not the output of a single script in this tree.

## Script to result file

Scripts write working CSVs. The files below are the summaries committed in `results/`.

| Script | Result file |
| --- | --- |
| `experiments/conditional_mean_recalibration.py` (Probe H) | `results/probeH_217.txt` |
| `experiments/tail_weighted_real_assays.py` (Probe I) | `results/probeI_shrinkage.txt` |
| `experiments/multidomain/probeJ.py` | `results/multidomain.txt` |
| `experiments/gaps/probeK.py` | `results/probeK_surrogates.txt` |
| `experiments/gaps/probeL.py` | `results/probeL_prospective.txt` |
| `experiments/gaps/probeM.py` | `results/probeM_rounds.txt` |
| `experiments/gaps/probeO.py` | `results/probeO_theorem.txt` |
| `experiments/gaps/probeP.py` | `results/probeP_sota_conformal.txt` |
| `experiments/gaps/probeQ.py` and `probeT.py` | `results/probeQT_assay_level.txt` |
| `experiments/gaps/probeR.py` | `results/probeR_shift.txt` |
| `experiments/gaps/probeS.py` | `results/probeS_acquisition.txt` |
| `experiments/gaps/probeU.py`, `probeV.py`, `probeW.py`, `probeX.py` | `results/probeUVWX.txt` |
| `experiments/gaps/probeZ.py`, `probeAA.py`, `probeAB.py` | `results/probeZ_AA_AB.txt` |
| `experiments/gaps/probeAC.py` | `results/probeAC_pilot_transfer.txt` |
| `experiments/gaps/probeAD.py` | `results/probeAD_pilot_validated.txt` |
| `experiments/gaps/probeAE.py` | `results/probeAE_guarded_pilot.txt` |
| `experiments/gaps/probeAF.py` | `results/probeAF_heldout_variants.txt` |
| `experiments/gaps/probeAG.py` | `results/probeAG_campaign.txt` |
| `experiments/gaps/probeAH.py` | `results/probeAH_intervals_decisions.txt` |
| `experiments/gaps/probeAI.py` | `results/probeAI_surrogates_recalibrators.txt` |
| `experiments/gaps/probeAJ.py` | `results/probeAJ_surrogates_conformal_multi.txt` |
| `experiments/gaps/probeAK.py` | `results/probeAK_designbench.txt`, `results/probeAK2_designbench_roma.txt` |
| `experiments/gaps/probeAL.py` | `results/probeAL_intervals.txt` |
| `experiments/gaps/probeAM.py` | `results/probeAM_crossdomain_decomposition.txt` |
| `experiments/gaps/probeAN.py` | `results/probeAN_reward_model.txt` |
| `experiments/gaps/probeAO.py` | `results/probeAO_superconductor_reconciled.txt` |
| `experiments/gaps/probeAP.py` | `results/probeAP_reward_skywork06B.txt` |
| `experiments/gaps/probeAQ.py static` | `results/probeAQ_static.txt` |
| `experiments/gaps/probeAQ.py campaign` | `results/probeAQ_campaign.txt` |
| `experiments/gaps/probeAQ.py fam` | `results/probeAQ_fam.txt` |
| `experiments/gaps/probeAR.py` | `results/probeAR_affine_diagnostic.txt` |
| `experiments/gaps/probeAS.py` | `results/probeAS_tfbind8_oracle_designs.txt` |
| `experiments/gaps/fig1_quartiles.py` | `results/fig1_quartiles.txt` |
| `experiments/gaps/finite_n.py` | `results/finite_n_simulation.txt` (also writes `finite_n_out.txt`) |

No committed summary is present for Probe E (`recalibration_rules.py`) or Probe G (`diversity_rules.py`); cell-level figures for those two probes are recorded in `results/verified_numbers.txt`. The Probe C selection run used by `tail_index.py` and `fig1_quartiles.py` is not included as a script in this repository. Theory scripts print to standard output and have no `results/` file, except `finite_n.py`.

Headline numbers used above:

- `results/verified_numbers.txt` — Probe C shortfall, tail-index correlation, Probe E and Probe G realized-gain comparisons.
- `results/probeAQ_static.txt` — assay-level reported, isotonic, and tail-linear gaps.
- `results/fig1_quartiles.txt` — shortfall by accuracy and by tail-index stratum (median normalized shortfall 0.219 over 607 cells).

## Reproducing

The repository does not record a required Python version. Direct imports across the tree are `numpy`, `pandas`, `scipy`, `sklearn`, and `matplotlib`. `Bio.Align` is optional. `torch` is required for Design-Bench neural surrogates. `torch` and `transformers` are required for ESM-2, SmolLM2, and Skywork scoring. The assay-level figures in `results/probeAQ_static.txt` are stored multiplied by 1000; the decimals above are those integers divided by 1000.

```bash
python3 -m pip install -r requirements.txt
```

Make the shared modules importable under the names the later scripts use:

```bash
cp experiments/recalibration_rules.py experiments/gaps/probeE.py
cp experiments/conditional_mean_recalibration.py experiments/gaps/probeH.py
export PYTHONPATH="$PWD/experiments:$PWD/experiments/gaps:$PWD/experiments/multidomain"
```

Theory checks, which need no external data:

```bash
python3 theory/shortfall_theorem.py
python3 theory/normalized_shortfall.py
python3 theory/tail_shape_simulation.py
python3 experiments/gaps/finite_n.py
```

ProteinGym runs, after unpacking the substitution assays into `DMS_ProteinGym_substitutions/`:

```bash
python3 experiments/recalibration_rules.py DMS_ProteinGym_substitutions
python3 experiments/diversity_rules.py DMS_ProteinGym_substitutions
python3 experiments/conditional_mean_recalibration.py DMS_ProteinGym_substitutions
python3 experiments/gaps/probeQ.py DMS_ProteinGym_substitutions
python3 experiments/gaps/probeAQ.py DMS_ProteinGym_substitutions static
python3 experiments/gaps/probeAQ.py report static probeAQ_static.csv
```

Design-Bench (the script downloads the `.npy` shards it uses):

```bash
python3 experiments/gaps/probeAK.py
```

Reward-model runs download HelpSteer and HelpSteer2 and the model weights on first use:

```bash
python3 experiments/gaps/probeAP.py
```

Worker counts and output paths are taken from environment variables named in each script (`PROBEH_WORKERS`, `PROBEAQ_WORKERS`, and so on). Many ProteinGym jobs are large; the committed `results/` files are the checked summaries of those runs.

## Data

External files are not stored in this repository.

**ProteinGym substitution assays (version 1.3).** Official project: [https://proteingym.org/](https://proteingym.org/) and [https://github.com/OATML-Markslab/ProteinGym](https://github.com/OATML-Markslab/ProteinGym). The ProteinGym repository documents the substitution archive as

```bash
curl -o DMS_ProteinGym_substitutions.zip \
  https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_ProteinGym_substitutions.zip
```

Assay annotations used by the embedding probes:

[https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/main/reference_files/DMS_substitutions.csv](https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/main/reference_files/DMS_substitutions.csv)

Probe P reads zero-shot model scores from a directory set in `PROBEP_ZS`. ProteinGym distributes those scores as `zero_shot_substitutions_scores.zip` on the same v1.3 download page.

**Design-Bench.** Canonical benchmark code: [https://github.com/brandontrabucco/design-bench](https://github.com/brandontrabucco/design-bench). The tasks used here are TF-Bind-8, Superconductor, Ant morphology, D'Kitty morphology, and UTR. `probeAK.py` downloads static `x`/`y` shards from [https://huggingface.co/datasets/beckhamc/design_bench_data](https://huggingface.co/datasets/beckhamc/design_bench_data).

**UCI superconductor data.** UCI Machine Learning Repository, dataset 464, Superconductivty Data: [https://archive.ics.uci.edu/dataset/464/superconductivty+data](https://archive.ics.uci.edu/dataset/464/superconductivty+data). Probe J and Probe AM use the 81 engineered descriptors; Design-Bench Superconductor uses element counts.

**HelpSteer and HelpSteer2.** NVIDIA releases on Hugging Face. The reward-model scripts download:

- [https://huggingface.co/datasets/nvidia/HelpSteer](https://huggingface.co/datasets/nvidia/HelpSteer) (`train.jsonl.gz`)
- [https://huggingface.co/datasets/nvidia/HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2) (`train.jsonl.gz`)

**Skywork-Reward-V2.** Default checkpoint in `probeAP.py`: [https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-0.6B](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-0.6B).

**Other models named in the scripts.** ESM-2 650M: the code loads `facebook/esm2_t33_650M_UR50D`. SmolLM2-135M: [https://huggingface.co/HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M).

**Additional tables used by Probe J and Probe AM.** These are recorded in `results/multidomain.txt`.

- Delaney solubility, DeepChem `delaney-processed.csv`: [https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/delaney-processed.csv](https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/delaney-processed.csv). The predicted-solubility column is excluded.
- QSAR fish toxicity, UCI dataset 504: [https://archive.ics.uci.edu/dataset/504/qsar+fish+toxicity](https://archive.ics.uci.edu/dataset/504/qsar+fish+toxicity).
- QSAR aquatic toxicity, UCI dataset 505: [https://archive.ics.uci.edu/dataset/505/qsar+aquatic+toxicity](https://archive.ics.uci.edu/dataset/505/qsar+aquatic+toxicity).
- GRAMPA antimicrobial-peptide measurements: [https://github.com/zswitten/Antimicrobial-Peptides](https://github.com/zswitten/Antimicrobial-Peptides), file `data/grampa.csv`. The multidomain summary restricts to *E. coli* rows.

Probe J takes a JSON spec with the local path, target column, and either feature columns or a sequence column. That spec file is not in the repository.

## License

MIT. See `LICENSE`. Copyright (c) 2026 Sarwan Ali.

## Citation

Sarwan Ali, "The Misspecification Gap in Model-Guided Design" (manuscript under review).
