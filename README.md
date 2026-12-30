# The Misspecification Gap in Model-Guided Design

Code, theory checks, and recorded results for the manuscript *The Misspecification Gap in Model-Guided Design* by Sarwan Ali (Department of Neurology, Columbia University Irving Medical Center). The manuscript is under review. This repository is the code-availability record for that work.

## What this work shows

A design round trains a surrogate on measured candidates, ranks a library by predicted value, and sends the top `K` candidates to be measured. The mean predicted value of that batch is routinely treated as a forecast of what the batch will deliver. That forecast is systematically wrong.

The error is not caused by selection itself. If the reported score is the conditional mean of the outcome given the surrogate's own score, the expected gap on any selected subset is zero, by the tower property. Selection of the highest scores cannot create a gap on its own.

The shortfall instead measures how far the reported score sits from that conditional mean. It is a misspecification gap, and it has a closed form. For a score placed on the outcome scale by an affine map, the gap vanishes when the outcome is Gaussian, persists even when the ranking is perfect, and changes sign with the shape of the upper tail: a compressed upper tail overpromises, and a long upper tail can underpromise.

A model-free upper-tail compression index, computed from measured outcomes before any model is fitted, predicts the size and sign of the gap. Recalibrating with isotonic regression plus a linear tail on a held-out slice removes most of the forecast error and leaves the selected batch unchanged.

On ProteinGym substitution assays, `results/verified_numbers.txt` records, after the ceiling filter, 92.8% of cells with a positive shortfall, median predicted gain 1.091 against 0.748 realized, median shortfall 0.303, and median held-out Spearman 0.691. The same file records a Spearman correlation of −0.470 between the tail-compression index and the normalized shortfall. The later assay-level table in `results/probeAQ_static.txt` reports, over 198 assays, that the reported score has median absolute gap 0.175 and mean absolute gap 0.249; the tail-linear estimator cuts those to 0.017 and 0.057 and is the better forecast on 87% of assays. Those `probeAQ_static.txt` figures are stored multiplied by 1000.

## Layout

- `theory/` — closed-form checks and tail-shape simulations.
- `experiments/` — selection experiments, including `experiments/gaps/` and `experiments/multidomain/`.
- `results/` — transcribed summaries of the runs. Most later files store gaps multiplied by 1000.
- `figures/` — plots written by the synthetic-grid and recalibration plotting scripts.
- `LICENSE` — MIT license.
- `.gitignore` — ignores `__pycache__/`.
- `.python-version` — the Python series the recorded runs used (3.10).
- `requirements.txt` — third-party imports used by the scripts.

### `theory/`

- `theory/shortfall_theorem.py` checks the closed form against direct simulation for linear, concave, convex, and bimodal outcome maps.
- `theory/normalized_shortfall.py` evaluates the normalized shortfall against latent accuracy.
- `theory/tail_shape_simulation.py` relates upper-tail shape to the sign of the shortfall.

### `experiments/`

- `experiments/minimal_example.py` is the self-contained example shown under "Minimal working example" below. It needs no data files.
- `experiments/probeC.py` (Probe C) is the first-pass selection run: a ridge surrogate per assay, top-`K` selection from the held-out pool, and the predicted, realized, and ceiling gains. It writes `probeC.csv` and `probeC_rows.jsonl`.
- `experiments/recalibration_rules.py` (Probe E) fits the additive ridge surrogate and tests calibration, lower-confidence-bound, and shrinkage selection rules.
- `experiments/diversity_rules.py` (Probe G) tests position-capped batch selection against greedy top-`K`.
- `experiments/conditional_mean_recalibration.py` (Probe H) fits linear, isotonic, binned, and Tweedie forecasts on a held-out slice of the training data.
- `experiments/tail_weighted_real_assays.py` (Probe I) tests tail-weighted shrinkage between linear calibration and isotonic regression.
- `experiments/tail_index.py` computes the tail-compression index and its association with the shortfall. It expects `probeC_rows.jsonl` and `ref.csv`.
- `experiments/synthetic_grid.py` runs the controlled sinh-arcsinh shape grid.
- `experiments/plot_synthetic_grid.py` plots `simgrid.csv`.
- `experiments/shape_robustness.py` tests the index across twelve distribution families.
- `experiments/tail_weighted_recalibration.py` reweights the shrinkage cross-validation objective toward the selected tail.
- `experiments/shrunk_recalibration.py` chooses a convex blend of linear and isotonic maps by cross-validation.
- `experiments/prospective_tau.py` and `experiments/prospective_tau_anchored.py` run leave-one-shape-out forecasts of the gap from the index.
- `experiments/plot_recalibration.py` plots `blend.csv`.
- `experiments/simgrid.csv`, `experiments/shapes.csv`, `experiments/tailcv.csv`, and `experiments/blend.csv` are recorded synthetic-grid and blend outputs used by the plotting and prospective scripts.

### `experiments/multidomain/`

- `experiments/multidomain/probeJ.py` (Probe J) runs the same ridge, top-`K`, gap, index, and isotonic pipeline on a table specified by JSON.

### `experiments/gaps/`

- `probeK.py` swaps the surrogate among ridge, random forest, gradient boosting, and nearest neighbors.
- `probeL.py` forecasts the gap on held-out real assays from the index.
- `probeM.py` runs three successive design rounds with the measured batch fed back into training.
- `probeO.py` evaluates the closed form on real assays from `probeH.csv`.
- `probeP.py` tests zero-shot language-model scores, ridge with those scores appended, and split-conformal recentering.
- `probeQ.py` adds linear, cross-fitted isotonic, and tail-weighted isotonic baselines, and recomputes the index on training measurements only.
- `probeR.py` repeats recalibration under four shifted splits: held-out positions, held-out amino acids, low-fitness training, and multiple substitutions.
- `probeS.py` measures the gap under greedy, upper-confidence-bound, expected-improvement, and Thompson-sampling acquisition.
- `probeT.py` measures calibration drift and a cross-validated choice among no correction, linear, and isotonic forecasts.
- `probeU.py` compares the index with the closed form and leading Hermite coefficients as gap forecasts.
- `probeV.py` builds batch-level prediction intervals from the calibration slice.
- `probeW.py` fits a ridge on ESM-2 residue representations.
- `probeX.py` shrinks the isotonic correction using score-shift proxies available before candidates are measured.
- `probeZ.py` reruns the embedding regressor under the five splits.
- `probeAA.py` splits the gap into a misspecification intercept and an estimation term that falls with training size.
- `probeAB.py` compares linear and random-Fourier-feature readouts on ESM-2 representations, with a cross-validated Tweedie baseline.
- `probeAC.py` transfers a calibration-fitted forecast with a shrunk pilot offset or slope.
- `probeAD.py` lets a measured pilot choose among candidate forecasts by held-out error.
- `probeAE.py` keeps calibration isotonic unless another forecast beats it on the pilot by more than one standard error.
- `probeAF.py` compares variants of the pilot rule, choosing on a development half of the assays.
- `probeAG.py` runs a four-round campaign in which every forecast is fixed before its batch is measured.
- `probeAH.py` reports assay-bootstrap intervals and two decision analyses from saved Probe AE and Probe AG forecasts.
- `probeAI.py` tests stronger conditional-mean surrogates and tail-aware recalibrators, including the tail-linear estimator.
- `probeAJ.py` compares surrogate families with a tail-slope diagnostic, conformal recentering, and multiple-substitution assays.
- `probeAK.py` measures the gap on Design-Bench tasks with ridge, a warped Gaussian process, a deep ensemble, a conservative objective model, and RoMA.
- `probeAL.py` reports assay-bootstrap intervals for earlier tables from saved forecasts.
- `probeAM.py` decomposes the gap on the Probe J datasets as training size grows.
- `probeAN.py` trains a ridge or ensemble head on frozen SmolLM2-135M embeddings of HelpSteer and HelpSteer2 responses.
- `probeAO.py` runs the UCI 81-descriptor and Design-Bench 86-count superconductor representations through one protocol.
- `probeAP.py` scores HelpSteer and HelpSteer2 with Skywork-Reward-V2-Qwen3-0.6B, including a best-of-`n` sweep.
- `probeAQ.py` reruns the ProteinGym experiments with the tail-linear estimator as a first-class forecast (`static`, `campaign`, or `fam`).
- `probeAR.py` compares measured gaps and tail slopes with the values implied by a Gaussian copula.
- `probeAS.py` runs offline optimization on TF-Bind-8 and scores the proposed designs with the exact oracle.
- `compact.py` prints integer summaries of saved Probe Q, R, S, T, H, X, and Z tables.
- `fig1_quartiles.py` prints accuracy and tail-index strata from `probeC.csv` and `tailcomp.csv`.
- `finite_n.py` compares the closed form with finite libraries of size `N` and batches of size `K`.
- `test_probeAC.py`, `test_probeAD.py`, `test_probeAE.py`, and `test_probeAF.py` are synthetic checks of the pilot rules.

Several later scripts import `probeE` and `probeH`. `experiments/probeE.py` is a byte-identical copy of `experiments/recalibration_rules.py`, and `experiments/probeH.py` is a byte-identical copy of `experiments/conditional_mean_recalibration.py`, under the module names those imports use. The same two files are repeated in `experiments/gaps/`, because each script adds only its own directory to the import path. The recorded numbers of the first-pass selection run (`experiments/probeC.py`) are in `results/verified_numbers.txt` and `results/fig1_quartiles.txt`.

## Script to result file

The scripts write CSV or report files in the working directory. The files under `results/` are the recorded summaries.

| Script | Recorded result |
| --- | --- |
| `experiments/probeC.py` (Probe C) | `results/verified_numbers.txt`, `results/fig1_quartiles.txt` |
| `experiments/recalibration_rules.py` (Probe E) | cell-level summary in `results/verified_numbers.txt` |
| `experiments/diversity_rules.py` (Probe G) | cell-level summary in `results/verified_numbers.txt` |
| `experiments/conditional_mean_recalibration.py` (Probe H) | `results/probeH_217.txt` |
| `experiments/tail_weighted_real_assays.py` (Probe I) | `results/probeI_shrinkage.txt` |
| `experiments/multidomain/probeJ.py` | `results/multidomain.txt` |
| `experiments/gaps/probeK.py` | `results/probeK_surrogates.txt` |
| `experiments/gaps/probeL.py` | `results/probeL_prospective.txt` |
| `experiments/gaps/probeM.py` | `results/probeM_rounds.txt` |
| `experiments/gaps/probeO.py` | `results/probeO_theorem.txt` |
| `experiments/gaps/probeP.py` | `results/probeP_sota_conformal.txt` |
| `experiments/gaps/probeQ.py` and `experiments/gaps/probeT.py` | `results/probeQT_assay_level.txt` |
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
| `experiments/gaps/finite_n.py` | `results/finite_n_simulation.txt`, `experiments/gaps/finite_n_out.txt` |
| `experiments/gaps/fig1_quartiles.py` | `results/fig1_quartiles.txt` |

## Minimal working example

`experiments/minimal_example.py` reproduces the effect and the correction on simulated data. It needs only `numpy` and `scikit-learn`, reads no files, and finishes in about 2 seconds:

```bash
python -m pip install numpy scikit-learn
python experiments/minimal_example.py
```

It builds a library of 20,000 candidates whose outcome has a compressed, Gaussian, or long upper tail, fits a ridge surrogate on 1,500 of them, selects the 20 highest-scoring candidates from the pool, and compares three forecasts of the batch mean with what the batch delivers. Gaps are (forecast − realized) / ceiling, averaged over 20 seeds. Expected output:

```text
library 20000, train 1500, held-out slice 1500, top-20 selection, 20 seeds
outcome shape            tau  forecast  realized  gap reported  gap isotonic  gap tail-linear
compressed upper tail   0.62     3.733     1.986        +0.666        +0.045           +0.156
Gaussian                1.00     3.390     3.373        +0.006        -0.028           -0.003
long upper tail         1.62     4.164     9.317        -0.512        -0.119           -0.339
```

The `tau` column is the tail-compression index computed from training outcomes alone. With a compressed tail (`tau` below 1) the reported score overpromises by 67% of the ceiling, with a Gaussian outcome the gap is near zero, and with a long tail (`tau` above 1) the sign flips. Both recalibrated forecasts shrink the gap while the selected batch stays the same. On these simulated curves isotonic regression is the closer of the two; the comparison on real assays, where the tail-linear estimator is closer, is in `results/probeAQ_static.txt`.

## Reproducing

The recorded runs used Python 3.10.22, and `.python-version` pins the 3.10 series. The scripts import the packages listed in `requirements.txt`. `biopython` is used only for BLOSUM62 in `experiments/recalibration_rules.py`; that script falls back to a match/mismatch score if the import fails. `torch` and `transformers` are required for the embedding and reward-model probes. `matplotlib` is required for the two plotting scripts.

```bash
python -m pip install -r requirements.txt
```

Theory checks, which need no assay files:

```bash
python theory/shortfall_theorem.py
python theory/normalized_shortfall.py
python theory/tail_shape_simulation.py
python experiments/gaps/finite_n.py
```

ProteinGym runs expect a directory of per-assay CSV files. After unpacking the substitution archive, the usual layout is a directory named `DMS_ProteinGym_substitutions`:

```bash
python experiments/probeC.py DMS_ProteinGym_substitutions
python experiments/recalibration_rules.py DMS_ProteinGym_substitutions
python experiments/diversity_rules.py DMS_ProteinGym_substitutions
python experiments/conditional_mean_recalibration.py DMS_ProteinGym_substitutions
python experiments/tail_weighted_real_assays.py DMS_ProteinGym_substitutions
python experiments/tail_index.py DMS_ProteinGym_substitutions
```

Later ProteinGym probes take the same assay directory. Run them from `experiments/gaps/`. The `probeE` and `probeH` modules they import are in that directory, so no `PYTHONPATH` change is needed:

```bash
cd experiments/gaps
python probeQ.py ../../DMS_ProteinGym_substitutions
python probeR.py ../../DMS_ProteinGym_substitutions
python probeAQ.py ../../DMS_ProteinGym_substitutions static
python probeAQ.py report static probeAQ_static.csv
```

Design-Bench Probe AK downloads the public `.npy` shards itself into `designbench/` unless `PROBEAK_DATA` is set:

```bash
cd experiments/gaps
python probeAK.py
python probeAK.py report
```

HelpSteer probes download `train.jsonl.gz` from the Hugging Face dataset URLs written in the scripts:

```bash
cd experiments/gaps
python probeAN.py
python probeAP.py
```

Probe J takes a JSON specification of local tables. Probe P reads zero-shot scores from `PROBEP_ZS`. Probe W and Probe Z need the ProteinGym reference CSV as a second argument for wild-type sequences.

The recorded numbers in `results/` were produced on a separate machine. Re-running a script writes new CSV output; it does not rewrite the files under `results/`.

## Data

**ProteinGym substitution assays.** The manuscript uses ProteinGym version 1.3, which contains 217 deep mutational scanning substitution assays. The official repository is [OATML-Markslab/ProteinGym](https://github.com/OATML-Markslab/ProteinGym). That repository's download instructions give:

```bash
curl -o DMS_ProteinGym_substitutions.zip \
  https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_ProteinGym_substitutions.zip
unzip DMS_ProteinGym_substitutions.zip
```

Assay annotations used by `experiments/tail_index.py` as `ref.csv` are at [DMS_substitutions.csv](https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/main/reference_files/DMS_substitutions.csv). The same benchmark is also listed on [Zenodo](https://zenodo.org/records/15293562) and [Hugging Face](https://huggingface.co/datasets/OATML-Markslab/ProteinGym_v1). The experiment scripts read per-assay CSV files, not the Hugging Face parquet export. Probe P reads ProteinGym zero-shot score files from a local directory named by `PROBEP_ZS`; the official download name for those scores is `zero_shot_substitutions_scores.zip`.

**Design-Bench.** The official benchmark is [brandontrabucco/design-bench](https://github.com/brandontrabucco/design-bench). Probe AK loads static design/score pairs for TF-Bind-8, Superconductor, Ant morphology, D'Kitty morphology, and UTR from [beckhamc/design_bench_data](https://huggingface.co/datasets/beckhamc/design_bench_data), which is the URL written in `experiments/gaps/probeAK.py`. TF-Bind-8 is the task with an exact oracle, used by Probe AS.

**UCI superconductor data.** Probe J and Probe AO use the UCI Superconductivty Data set, 81 features plus critical temperature: [UCI dataset 464](https://archive.ics.uci.edu/dataset/464/superconductivty+data), download [superconductivty+data.zip](https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip). `results/multidomain.txt` records the file as `train.csv` with target `critical_temp`. Design-Bench Superconductor uses 86 element-count features from the Design-Bench release, which is why Probe AO exists.

**HelpSteer and HelpSteer2.** Probe AN and Probe AP download:

- [nvidia/HelpSteer](https://huggingface.co/datasets/nvidia/HelpSteer), file `train.jsonl.gz`
- [nvidia/HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2), file `train.jsonl.gz`

**Skywork-Reward-V2.** Probe AP defaults to [Skywork/Skywork-Reward-V2-Qwen3-0.6B](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-0.6B). The script comment notes that `PROBEAP_LM` can select the 1.7B model. Probe AN uses [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) as a frozen encoder. Probe W defaults to [facebook/esm2_t33_650M_UR50D](https://huggingface.co/facebook/esm2_t33_650M_UR50D).

**Other tables used by Probe J.** `results/multidomain.txt` records these sources: Delaney solubility from DeepChem `delaney-processed.csv` ([file](https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/delaney-processed.csv)), with the precomputed ESOL prediction column excluded; fish toxicity from [UCI 504](https://archive.ics.uci.edu/dataset/504/qsar+fish+toxicity); aquatic toxicity from [UCI 505](https://archive.ics.uci.edu/dataset/505/qsar+aquatic+toxicity); antimicrobial peptide activity from GRAMPA, associated in that result file with Witten and Witten 2019 and the repository [zswitten/Antimicrobial-Peptides](https://github.com/zswitten/Antimicrobial-Peptides).

## License

MIT. See `LICENSE`. Copyright 2026 Sarwan Ali.

## Citation

Sarwan Ali, "The Misspecification Gap in Model-Guided Design" (manuscript under review).
