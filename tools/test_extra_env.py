#!/usr/bin/env python3
"""EXTRA_ENV: engine switches without a recipe name reach both ranks, later than the recipe's own value, and a malformed one stops the launch."""
import shlex
import unittest

import test_pool_settings


class ExtraEnvTest(test_pool_settings.PoolSettingsTest):
    test_raw_engine_exports_cannot_override_rank_mapping = None

    def commands(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        cmds = [shlex.split(s) for s in result.stdout.splitlines() if "docker run " in s]
        self.assertEqual(len(cmds), 2)
        return cmds

    def last(self, cmd, name):
        return [a.split("=", 1)[1] for a in cmd if a.startswith(name + "=")][-1]

    def test_both_ranks_get_them_and_it_wins(self):
        for cmd in self.commands(self.launch(WORKER="test-peer", EXTRA_ENV="TF_TP_ROCE_TRACE=/dev/shm/roce-trace TF_DSV41_COEF_LATE=1")):
            self.assertEqual(self.last(cmd, "TF_TP_ROCE_TRACE"), "/dev/shm/roce-trace")
            self.assertEqual(self.last(cmd, "TF_DSV41_COEF_LATE"), "1")

    def test_nccl_settings_win_over_the_recipes_trim(self):
        for cmd in self.commands(self.launch(WORKER="test-peer", EXTRA_ENV="NCCL_PROXY_CPUSET=5-9,15-17 NCCL_MAX_NCHANNELS=8")):
            self.assertEqual(self.last(cmd, "NCCL_PROXY_CPUSET"), "5-9,15-17")
            self.assertEqual(self.last(cmd, "NCCL_MAX_NCHANNELS"), "8")
            self.assertEqual(self.last(cmd, "NCCL_BUFFSIZE"), "2097152")

    def test_unset_changes_nothing(self):
        self.assertEqual(self.commands(self.launch(WORKER="test-peer")), self.commands(self.launch(WORKER="test-peer", EXTRA_ENV="")))
        self.assertFalse([a for c in self.commands(self.launch(WORKER="test-peer")) for a in c if a.startswith("TF_TP_ROCE_TRACE")])

    def test_malformed_refuses(self):
        for bad in ("PATH=/x", "TF_DSV41_COEF_LATE", "tf_x=1", "NCCLX=1", "NCCL_DEBUG"):
            with self.subTest(bad=bad):
                r = self.launch(WORKER="test-peer", EXTRA_ENV=bad)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("EXTRA_ENV", r.stderr + r.stdout)


del test_pool_settings
if __name__ == "__main__":
    unittest.main()
