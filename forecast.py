"""CPU inference for the original trained LSTM models. No simulated forecasts."""
from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
FEATURES = ('Bz', 'Densite', 'Vitesse', 'Pression')
MODELS = {'baseline': 'lstm_baseline.pth', 'physics_inspired': 'pinn_lstm.pth'}
WINDOW = 24


class LSTMRegressor(nn.Module):
    """Identical inference architecture to notebooks 03–05."""

    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(4, 64, 2, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        sequence, _ = self.lstm(x)
        return self.fc(sequence[:, -1, :])


def load_model(name, artifacts=ROOT / 'artifacts'):
    model = LSTMRegressor()
    state = torch.load(Path(artifacts) / MODELS[name], map_location='cpu', weights_only=True)
    model.load_state_dict(state)
    return model.eval()


def load_scaling(path=ROOT / 'artifacts' / 'scaling.json'):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def predict_windows(model, normalized_windows, scaling, batch_size=256):
    windows = np.asarray(normalized_windows)
    if windows.ndim != 3 or windows.shape[1:] != (WINDOW, len(FEATURES)):
        raise ValueError('Expected normalized windows with shape (N, 24, 4).')
    if not len(windows) or not np.isfinite(windows).all():
        raise ValueError('Windows must be non-empty and contain only finite values.')
    if batch_size < 1:
        raise ValueError('batch_size must be positive.')
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(windows), batch_size):
            batch = torch.tensor(windows[start:start + batch_size], dtype=torch.float32)
            predictions.append(model(batch).numpy().reshape(-1))
    normalized = np.concatenate(predictions).astype(np.float64)
    y = scaling['target']
    return (normalized - float(y['min'][0])) / float(y['scale'][0])


def regression_metrics(observed, predicted):
    observed = np.asarray(observed, dtype=np.float64).reshape(-1)
    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1)
    if observed.shape != predicted.shape or not len(observed):
        raise ValueError('Observed and predicted values must have matching non-empty shapes.')
    if not np.isfinite(observed).all() or not np.isfinite(predicted).all():
        raise ValueError('Metrics require finite values.')
    residual = observed - predicted
    corr = float(np.corrcoef(observed, predicted)[0, 1]) if np.std(observed) > 0 and np.std(predicted) > 0 else None
    return {'rmse_nt': float(np.sqrt(np.mean(residual ** 2))),
            'mae_nt': float(np.mean(np.abs(residual))), 'correlation': corr}


def prepare_records(records, scaling):
    if len(records) <= WINDOW:
        raise ValueError('Provide at least 25 hourly observations: 24 context rows and one target.')
    dates = []
    try:
        values = np.asarray([[r[k] for k in FEATURES] for r in records], dtype=np.float64)
        observed = np.asarray([r['Dst'] for r in records], dtype=np.float64)
        for r in records:
            date = datetime.fromisoformat(r['Date'].replace('Z', '+00:00'))
            dates.append(date.replace(tzinfo=timezone.utc) if date.tzinfo is None else date.astimezone(timezone.utc))
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError('Every row needs Date, Bz, Densite, Vitesse, Pression and Dst.') from exc
    if not np.isfinite(values).all() or not np.isfinite(observed).all():
        raise ValueError('All measurements must be finite.')
    if any((b - a).total_seconds() != 3600 for a, b in zip(dates, dates[1:])):
        raise ValueError('Dates must be ordered with exactly one hour between consecutive rows.')
    x = scaling['features']
    normalized = values * np.asarray(x['scale']) + np.asarray(x['min'])
    windows = np.stack([normalized[i:i + WINDOW] for i in range(len(records) - WINDOW)])
    return [d.isoformat() for d in dates[WINDOW:]], windows, observed[WINDOW:]


def replay(records, batch_size=256):
    scaling = load_scaling()
    dates, windows, observed = prepare_records(records, scaling)
    predictions = {name: predict_windows(load_model(name), windows, scaling, batch_size)
                   for name in MODELS}
    return dates, observed, predictions
