"""Checks of the window slicing the policies train on (CPU, no data needed):

    python -m unittest bc.test_contracts
"""
import unittest

import torch

from bc.common import use_patch_policy

use_patch_policy()
from datasets.core import TrajectorySlicerDataset  # noqa: E402

from bc.two_cube import Windows  # noqa: E402


class ToyTrajectories:
    """Two episodes of 8 steps; observation and action values are 100 * episode + step."""

    def __init__(self, lengths=(8, 8)):
        self.lengths = list(lengths)

    def __len__(self): return len(self.lengths)
    def get_seq_length(self, i): return self.lengths[i]

    def __getitem__(self, i):
        t = (100 * i + torch.arange(self.lengths[i])).float()
        return t[:, None, None], t[:, None].repeat(1, 2), torch.zeros(self.lengths[i], 1, 1)


class Contracts(unittest.TestCase):
    def test_vqbet_overlapping_targets_and_padding(self):
        ds = TrajectorySlicerDataset(ToyTrajectories(), 5, 5, vqbet_get_future_action_chunk=False)
        obs, action, _ = ds[0]
        self.assertEqual(obs.flatten().tolist(), [0, 0, 0, 0, 0])
        self.assertEqual(action[:, 0].tolist(), [0, 0, 0, 0, 0, 1, 2, 3, 4])
        obs, action, _ = ds[7]
        self.assertEqual(obs.flatten().tolist(), [3, 4, 5, 6, 7])
        self.assertEqual(action[:, 0].tolist(), [3, 4, 5, 6, 7, 7, 7, 7, 7])

    def test_two_cube_windows_match_the_slicer(self):
        for lengths, history, chunk in [((8, 8), 5, 5), ((6, 12, 5), 5, 5), ((9, 4), 3, 1)]:
            data = ToyTrajectories(lengths)
            ds = TrajectorySlicerDataset(data, history, chunk, vqbet_get_future_action_chunk=False)
            flat = torch.cat([data[i][0].flatten() for i in range(len(data))])
            w = Windows(list(lengths), list(range(len(lengths))), history, chunk, "cpu")
            self.assertEqual(len(w), len(ds))
            for k in range(len(ds)):
                obs, action, _ = ds[k]
                self.assertEqual(flat[w.obs[k]].tolist(), obs.flatten().tolist())
                self.assertEqual(flat[w.act[k]].tolist(), action[:, 0].tolist())


if __name__ == "__main__":
    unittest.main()
