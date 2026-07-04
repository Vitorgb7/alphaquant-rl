"""Executable smoke tests for the FinRL DDQN research pipeline."""

from __future__ import annotations

import unittest
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finrl_ddqn.pipeline import build_smoke_hypers, build_train_env, process_data, resolve_state_dim


class PipelineSmokeTest(unittest.TestCase):
    def test_smoke_dataset_and_env(self) -> None:
        hypers = build_smoke_hypers()
        train_data, test_data = process_data(hypers)

        self.assertFalse(train_data.empty)
        self.assertFalse(test_data.empty)
        self.assertGreater(len(train_data), len(test_data))

        env = build_train_env(hypers)
        state, _ = env.reset()

        self.assertEqual(len(state), resolve_state_dim(hypers))
        self.assertEqual(env.action_space.shape[0], len(hypers.ticker_list))


if __name__ == "__main__":
    unittest.main(verbosity=2)

