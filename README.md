# Geomagnetic Storm Forecasting

**Time-series deep learning · LSTM vs physics-inspired LSTM · NASA OMNI**

Academic project by **Rahil Msouhli**, Master Data Science & Big Data, Faculté des Sciences Ben M'Sik, Université Hassan II.

## The problem

Forecast the next hourly Dst index from a 24-hour window of solar-wind observations. The project compares a standard LSTM with a regularized variant inspired by the Burton equation, from data collection through evaluation.

## Recorded results

| Metric | LSTM baseline | PINN-LSTM experiment |
| --- | ---: | ---: |
| RMSE (nT) | 9.36 | **8.91** |
| MAE (nT) | 6.88 | **6.65** |
| Correlation | 0.787 | **0.812** |

These are saved experimental results, rounded from [`resultats_baseline.json`](resultats_baseline.json) and [`resultats_pinn.json`](resultats_pinn.json). Training was not rerun for this portfolio release; results depend on the protocol and random initialization.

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

CSV files, sequence arrays, scalers and model weights are regenerated locally and excluded from Git. The notebooks retain their original recorded outputs.

## Methodology and next steps

This is an exploratory academic experiment. The regularizer operates on normalized variables, with a rolled previous prediction at batch boundaries; it is not a dimensionally calibrated physical simulator. Linear interpolation occurs before splitting and can use later observations. A stricter forecasting study should use causal gap handling, physical-unit residuals, explicit adjacent windows, repeated seeded runs, a persistence baseline and matched training budgets (the recorded baseline uses 30 epochs, the regularized model 50).

The published scope is the research pipeline. It does not expose the separate local dashboard, which includes simulated data.

## En français

Prévision de l'indice géomagnétique Dst à une heure, à partir de 24 heures de mesures du vent solaire. Ce dépôt présente la collecte NASA, le prétraitement, les deux modèles et leurs résultats enregistrés, avec les limites du protocole explicitées.

**Stack:** Python · PyTorch · Pandas · NumPy · scikit-learn · Matplotlib.
