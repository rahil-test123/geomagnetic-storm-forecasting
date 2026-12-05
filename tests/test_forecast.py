import copy
import json
import unittest

import numpy as np
import torch

from forecast import ROOT, load_scaling, prepare_records, replay, regression_metrics


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.records = json.loads((ROOT / 'demo' / 'sample_omni.json').read_text(encoding='utf-8'))['records']
        cls.scaling = load_scaling()

    def test_first_window_and_target_alignment(self):
        dates, windows, target = prepare_records(self.records, self.scaling)
        self.assertEqual(windows.shape, (len(self.records) - 24, 24, 4))
        self.assertEqual(target[0], self.records[24]['Dst'])
        self.assertEqual(dates[0][:19], self.records[24]['Date'][:19])
        # The first target must not leak into its input window.
        changed = copy.deepcopy(self.records[:25])
        changed[24]['Bz'] += 100
        _, other_windows, _ = prepare_records(changed, self.scaling)
        np.testing.assert_array_equal(other_windows[0], windows[0])

    def test_rejects_missing_or_reordered_hours(self):
        rows = copy.deepcopy(self.records[:26])
        rows[1], rows[2] = rows[2], rows[1]
        with self.assertRaisesRegex(ValueError, 'one hour'):
            prepare_records(rows, self.scaling)

    def test_rejects_nonfinite_values(self):
        rows = copy.deepcopy(self.records[:25])
        rows[0]['Bz'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'finite'):
            prepare_records(rows, self.scaling)

    def test_metric_known_values(self):
        scores = regression_metrics([0, 2], [1, 1])
        self.assertEqual(scores['rmse_nt'], 1)
        self.assertEqual(scores['mae_nt'], 1)
        self.assertIsNone(scores['correlation'])

    def test_actual_model_inference_is_repeatable_across_batch_sizes(self):
        rows = self.records[:48]
        _, actual, first = replay(rows, batch_size=5)
        _, _, second = replay(rows, batch_size=24)
        self.assertEqual(len(actual), 24)
        for name in first:
            self.assertTrue(np.isfinite(first[name]).all())
            np.testing.assert_allclose(first[name], second[name], atol=0.0002, rtol=0)


if __name__ == '__main__':
    unittest.main()
