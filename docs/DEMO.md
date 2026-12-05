# Verified historical inference demo

## What the demo does

`demo.py` loads a real historical NASA OMNI excerpt, validates the hourly ordering, applies the original train-set scaling, builds 24-hour windows, executes both trained models and exports predictions, plots and metrics. It does not train models or manufacture forecasts.

The sample has 192 consecutive rows and 168 targets. The four input features are `Bz`, `Densite`, `Vitesse` and `Pression`, in that order. The Dst value at the target hour is used only for evaluation and is not included in the model input.

## Commands

```bash
python -m pip install -r requirements-demo.txt
python -m unittest discover -s tests -v
python demo.py --output outputs/demo
```

Open `outputs/demo/report.html`. For another historical excerpt with the same schema:

```bash
python demo.py --input your_sample.json --output outputs/custom
```

The JSON must contain a `records` array with at least 25 rows. Each row needs an ISO timestamp in `Date`, followed by the four numeric features and observed `Dst`. Observations must be consecutive and exactly one hour apart. The first 24 rows provide context. Inspect [`demo/sample_omni.json`](../demo/sample_omni.json) for the full schema.

## Files and provenance

| File | Purpose |
| --- | --- |
| `artifacts/lstm_baseline.pth` | Original baseline state dictionary |
| `artifacts/pinn_lstm.pth` | Original regularized model state dictionary |
| `artifacts/scaling.json` | Exact MinMaxScaler coefficients exported to portable JSON |
| `artifacts/provenance.json` | Checkpoint hashes and sample provenance |
| `forecast.py` | Model loading, normalization, windows, inference and metrics |
| `demo.py` | HTML report, PNG chart, JSON metrics and CSV predictions |
| `evaluate.py` | Evaluation of all locally regenerated test arrays |
| `tests/test_forecast.py` | Alignment, input validation, metrics and actual inference checks |

The model state dictionaries load with `torch.load(..., weights_only=True)` on CPU. The demo does not load pickle scalers. It uses the same model architecture as notebooks 03–05: 4 inputs, 64 hidden units, 2 LSTM layers and a linear output.

## Full test verification

After generating the sequence arrays through notebook 02, use:

```bash
python evaluate.py --arrays-dir . --output outputs/full_test_metrics.json
```

The verified evaluation on 5 December 2026 contains **56,514 predictions** for each model. The RMSE values are 9.36279148 and 8.90929730 nT, with differences from the original JSON values below 0.000001 nT. The published [`validation/full_test_metrics.json`](../validation/full_test_metrics.json) records software versions, hashes and numerical differences. Inference is batched to avoid forwarding the entire test set through the network at once.

The original arrays are deliberately excluded from Git. Their raw-data source and preparation are in notebooks 01–02. To compare against the archived run, retain the same upstream data and preprocessing; a future upstream-data revision can change results.

## How to interpret the demo

The excerpt is selected around the lowest Dst in the original test split. It is a challenging illustration, not a random or representative test subset. In this selected event, the regularized model has a lower RMSE but a lower correlation than the baseline. Different metrics describe different properties; one number is not enough to establish superiority.

The historical training protocol is unchanged. Its non-causal interpolation, normalized physics residual, batch-boundary rolling and unequal training budgets remain limitations. No operational warning accuracy, causal forecast guarantee, multiple-seed robustness or calibrated uncertainty is established by this demo.

## Tested environment

Python 3.13.5 on Windows, PyTorch 2.12.0+cpu, NumPy 2.3.2 and Matplotlib 3.10.7. `requirements-demo.txt` pins the directly used packages, rather than the entire transitive dependency graph. The five tests and complete demo command also passed on Ubuntu with Python 3.13 in [this GitHub Actions run](https://github.com/rahil-test123/geomagnetic-storm-forecasting/actions/runs/47570546339).
