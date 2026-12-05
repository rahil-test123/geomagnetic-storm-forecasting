"""Generate a historical inference report: python demo.py --output outputs/demo."""
import argparse
import base64
import csv
from html import escape
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

from forecast import ROOT, replay, regression_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'demo' / 'sample_omni.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs' / 'demo')
    args = parser.parse_args()
    torch.set_num_threads(4)
    sample = json.loads(args.input.read_text(encoding='utf-8'))
    dates, observed, predictions = replay(sample['records'])
    results = {name: regression_metrics(observed, pred) for name, pred in predictions.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'metrics.json').write_text(json.dumps({
        'scope': 'selected historical sample, not the full test set',
        'selection': sample['selection'], 'n_predictions': len(observed),
        'start_utc': dates[0], 'end_utc': dates[-1], 'models': results,
    }, indent=2, allow_nan=False), encoding='utf-8')
    with (args.output / 'predictions.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['date_utc', 'observed_dst_nt', 'baseline_dst_nt', 'physics_inspired_dst_nt'])
        writer.writerows(zip(dates, observed, predictions['baseline'], predictions['physics_inspired']))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    fig, ax = plt.subplots(figsize=(12, 4.5), layout='constrained')
    ax.plot(observed, color='#152a42', label='Observed Dst', linewidth=1.7)
    ax.plot(predictions['baseline'], color='#d58a26', label='LSTM baseline', linewidth=1.3)
    ax.plot(predictions['physics_inspired'], color='#168176', label='Physics-inspired LSTM', linewidth=1.3)
    ax.set(xlabel='Hours from sample start (UTC)', ylabel='Dst (nT)',
           title=f'Historical replay · {dates[0][:10]} to {dates[-1][:10]}')
    ax.grid(alpha=0.18)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='best', frameon=False)
    fig.savefig(args.output / 'predictions.png', dpi=160)
    plt.close(fig)
    picture = base64.b64encode((args.output / 'predictions.png').read_bytes()).decode('ascii')
    rows = ''.join(f'<tr><td>{escape(name)}</td><td>{m["rmse_nt"]:.2f}</td><td>{m["mae_nt"]:.2f}</td><td>{m["correlation"]:.3f}</td></tr>'
                   for name, m in results.items())
    html = f'''<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Prévision géomagnétique · Démonstration</title><style>
body{{font:16px/1.6 system-ui,sans-serif;color:#183047;background:#f2f6f8;margin:0}}main{{max-width:1000px;margin:40px auto;padding:36px;background:white;border-radius:16px}}h1{{font-size:34px;line-height:1.15}}.tag{{color:#168176;font-weight:700;letter-spacing:.08em}}img{{width:100%;height:auto}}table{{border-collapse:collapse;width:100%}}td,th{{padding:12px;text-align:left;border-bottom:1px solid #dce4e9}}.note{{padding:18px;background:#eff7f5;border-left:4px solid #168176}}code{{font-size:14px}}@media print{{body{{background:white}}main{{margin:0;padding:12px}}}}</style>
<main><div class="tag">RAHIL MSOUHLI · DATA SCIENCE & BIG DATA</div><h1>Prévoir l'indice Dst<br>avec 24 heures de vent solaire</h1>
<p>Cette démonstration exécute deux réseaux LSTM déjà entraînés sur un extrait historique NASA OMNI. Les prédictions sont recalculées sur CPU à chaque lancement.</p>
<p><strong>{len(observed)} prévisions horaires</strong> · {escape(dates[0])} → {escape(dates[-1])}</p>
<img alt="Comparaison des observations et des deux prévisions" src="data:image/png;base64,{picture}">
<h2>Scores sur cet extrait sélectionné</h2><table><thead><tr><th>Modèle</th><th>RMSE (nT)</th><th>MAE (nT)</th><th>Corrélation</th></tr></thead><tbody>{rows}</tbody></table>
<p class="note">L'extrait est choisi autour du minimum de Dst dans le test initial : il illustre un événement intense. Ses scores ne remplacent pas ceux du test complet. Il s'agit d'un rejeu historique ; aucune collecte en direct ni simulation de prédictions n'est utilisée.</p>
<h2>Ce que le pipeline vérifie</h2><p>Ordre horaire des données, valeurs finies, normalisation du train exportée en JSON, fenêtres de 24 × 4, chargement des seuls poids PyTorch et dénormalisation en nT.</p>
<h2>Limites scientifiques</h2><p>Le protocole initial comprend une interpolation non causale, une régularisation sur variables normalisées et des budgets d'entraînement différents. Le résidu physique reste exploratoire. Ces limites sont documentées dans le README et ne sont pas corrigées par cette démo d'inférence.</p>
<p><a href="https://github.com/rahil-test123/geomagnetic-storm-forecasting">Code, notebooks et validation</a> · Fichiers générés : <code>metrics.json</code>, <code>predictions.csv</code>, <code>predictions.png</code>.</p></main></html>'''
    (args.output / 'report.html').write_text(html, encoding='utf-8')
    print(json.dumps({'predictions': len(observed), 'models': results, 'report': str(args.output / 'report.html')}, indent=2))


if __name__ == '__main__':
    main()
