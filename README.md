# Geomagnetic Storm Forecasting

**Time-series deep learning · LSTM vs physics-inspired LSTM · NASA OMNI**

[![Verify historical inference demo](https://github.com/rahil-test123/geomagnetic-storm-forecasting/actions/workflows/demo.yml/badge.svg)](https://github.com/rahil-test123/geomagnetic-storm-forecasting/actions/workflows/demo.yml)

Academic project by **Rahil Msouhli**, Master Data Science & Big Data, Faculté des Sciences Ben M'Sik, Université Hassan II.

**My contribution:** data collection, preprocessing, implementation of both models, evaluation and the original local interface. This repository focuses on the research pipeline and the verified historical inference demo.

## The problem

Forecast the next hourly Dst index from a 24-hour window of solar-wind observations. The project compares a standard LSTM with a regularized variant inspired by the Burton equation, from data collection through evaluation.

## Recorded results

| Metric | LSTM baseline | PINN-LSTM experiment |
| --- | ---: | ---: |
| RMSE (nT) | 9.36 | **8.91** |
| MAE (nT) | 6.88 | **6.65** |
| Correlation | 0.787 | **0.812** |

These results are rounded from [`resultats_baseline.json`](resultats_baseline.json) and [`resultats_pinn.json`](resultats_pinn.json). **Inference was independently rerun on all 56,514 original test examples on 5 December 2026:** the reported scores were reproduced within 0.000001 nT. See [`validation/full_test_metrics.json`](validation/full_test_metrics.json). This verifies the saved checkpoints and evaluation, not the scientific validity of every training assumption. Training was not rerun.

## Try the trained models in one minute

The repository includes the original small model checkpoints, JSON scaling coefficients and a real 192-hour NASA OMNI excerpt. No API key, pickle file, full dataset or training run is needed for this inference demo. Dependency installation time depends on your connection; the demo itself takes only a few seconds on the tested machine.

```bash
git clone https://github.com/rahil-test123/geomagnetic-storm-forecasting.git
cd geomagnetic-storm-forecasting
python -m venv .venv
# Activate: Windows .venv\Scripts\activate | macOS/Linux source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python demo.py
```

Open `outputs/demo/report.html` in your browser. It is a standalone report with a plot, recalculated sample metrics and methodology notes. The command also exports `predictions.csv`, `metrics.json` and `predictions.png`.

![Verified inference on a selected historical storm](demo/preview.png)

The sample covers **19–27 April 2023** and contains 24 context hours followed by 168 hourly targets. It is deliberately selected around the lowest Dst in the original test split, so its scores describe an intense event and differ from the full-test metrics above. The demo performs historical replay, not live operational forecasting.

See [the demo guide](docs/DEMO.md) for validation, architecture and reproducibility details. The automated [inference checks](.github/workflows/demo.yml) run the actual saved models.

![Comparison of predictions and observations](comparaison_modeles.png)

## Approach

1. Retrieve hourly NASA OMNI data for 1981–2023 and handle missing-value codes.
2. Prepare `Bz`, density, velocity and pressure as inputs; `Dst` is the target.
3. Split chronologically: 70% training, 15% validation, 15% test. Fit MinMax scalers on training data.
4. Build 24-step windows; train a two-layer, 64-hidden-unit LSTM.
5. Compare ordinary MSE training with a physics-inspired regularization term and evaluate in physical units.

## Reproduce

Requires Python, enough RAM for the sequence arrays, and network access for the initial NASA download. The original training uses PyTorch on CPU; a GPU adaptation can accelerate it.

```bash
git clone https://github.com/rahil-test123/geomagnetic-storm-forecasting.git
cd geomagnetic-storm-forecasting
python -m venv .venv
# Activate: Windows .venv\Scripts\activate | macOS/Linux source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

Run the notebooks **from the repository root in order**:

| Notebook | Purpose |
| --- | --- |
| [01_collecte_donnees](01_collecte_donnees.ipynb) | NASA download, cleaning and exploration |
| [02_pretraitement](02_pretraitement.ipynb) | Temporal split, scaling, sequence generation |
| [03_lstm_baseline](03_lstm_baseline.ipynb) | Baseline training and metrics |
| [04_pinn_lstm](04_pinn_lstm.ipynb) | Regularized experiment and comparison |
| [05_evaluation](05_evaluation.ipynb) | Final evaluation and storm case study |

Full CSV files, sequence arrays and pickle scalers are regenerated locally and excluded from Git. Only the small original checkpoints under `artifacts/` and the selected historical JSON sample are included for the demo. The notebooks retain their original recorded outputs.

## Methodology and next steps

This is an exploratory academic experiment. The regularizer operates on normalized variables, with a rolled previous prediction at batch boundaries; it is not a dimensionally calibrated physical simulator. Linear interpolation occurs before splitting and can use later observations. A stricter forecasting study should use causal gap handling, physical-unit residuals, explicit adjacent windows, repeated seeded runs, a persistence baseline and matched training budgets (the recorded baseline uses 30 epochs, the regularized model 50).

The published scope is the research pipeline. It does not expose the separate local dashboard, which includes simulated data.

## En français

Prévision de l'indice géomagnétique Dst à une heure, à partir de 24 heures de mesures du vent solaire. Ce dépôt présente la collecte NASA, le prétraitement, les deux modèles et leurs résultats enregistrés, avec les limites du protocole explicitées.

**Stack:** Python · PyTorch · Pandas · NumPy · scikit-learn · Matplotlib.
