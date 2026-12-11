"""Simulator oracle: exact rewind, logging and picks. No models needed."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from assignment.training.data.task import StackTaskEnv, TaskConfig
from assignment.training.planning.oracle import Oracle, restore, snapshot, task_pick

SCENE = 100003


def make_env():
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), SCENE)
    env.reset(('init', SCENE))
    env.env.resolution = 32
    return env


def fake_agent():
    # Encoder stand-in: mean colour of the frame.
    return SimpleNamespace(a_mean=np.zeros(125, np.float32), a_std=np.ones(125, np.float32),
                           goals=torch.zeros(2, 3), ngap=torch.ones(2),
                           _encode=lambda f: torch.as_tensor(f, dtype=torch.float32).mean((1, 2))/255)


class TestRewind(unittest.TestCase):
    def test_rollout_then_restore_is_exact(self):
        rng = np.random.default_rng(0)
        acts = rng.uniform(-.3, .3, (150, 25))
        a, b = make_env(), make_env()
        for x in acts:
            a.step(x)
        for x in acts[:100]:
            b.step(x)
        snap = snapshot(b)
        for _ in range(80):
            b.step(rng.uniform(-1, 1, 25))
        restore(b, snap)
        for x in acts[100:]:
            b.step(x)
        self.assertTrue(np.array_equal(a.env.data.qpos, b.env.data.qpos))
        self.assertTrue(np.array_equal(a.env.data.qvel, b.env.data.qvel))
        self.assertEqual((a.env.elapsed_steps, len(a.env.history), a.phi, a.hold),
                         (b.env.elapsed_steps, len(b.env.history), b.phi, b.hold))
        self.assertTrue(np.array_equal(np.stack(a.env.render()), np.stack(b.env.render())))


class TestOracle(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.blocks = torch.as_tensor(rng.uniform(-.5, .5, (3, 16, 125)), dtype=torch.float32)
        self.cost = torch.tensor([3., 1., 2.])

    def run_mode(self, mode, every=1):
        env, agent = make_env(), fake_agent()
        before = snapshot(env)
        o = Oracle(mode, every, env, agent, 1795)
        picks = [o(self.blocks, self.cost, 0, 1) for _ in range(2)]
        after = snapshot(env)
        self.assertTrue(np.array_equal(before['state'], after['state']))
        self.assertEqual(before['elapsed'], after['elapsed'])
        return o, picks

    def test_log_keeps_planner_pick_and_records(self):
        o, picks = self.run_mode('log', every=2)
        self.assertEqual(picks, [1, 1])
        self.assertEqual(len(o.records), 1)
        r = o.records[0]
        self.assertEqual((r['planner'], r['pick'], r['wm']), (1, 1, [3., 1., 2.]))
        self.assertEqual(len(r['real']), 3)
        self.assertTrue(all(r['ok']))

    def test_act_real_picks_lowest_real_cost(self):
        o, picks = self.run_mode('act-real')
        r = o.records[0]
        self.assertEqual(picks[0], int(np.argmin(r['real'])))

    def test_act_task_prefers_progress_then_real_cost(self):
        o, picks = self.run_mode('act-task')
        r = o.records[0]
        rolls = [dict(placed=r['placed'][i], height=r['height'][i]) for i in range(3)]
        self.assertEqual(picks[0], task_pick(rolls, [0, 1, 2], r['real']))

    def test_skips_when_chunk_would_pass_the_horizon(self):
        env, agent = make_env(), fake_agent()
        o = Oracle('act-real', 1, env, agent, 1795)
        o.step = 1795-50
        self.assertEqual(o(self.blocks, self.cost, 0, 2), 2)
        self.assertEqual(o.records, [])


class TestTaskPick(unittest.TestCase):
    def rolls(self, placed, height):
        return [dict(placed=p, height=h) for p, h in zip(placed, height)]

    def test_more_boxes_wins(self):
        self.assertEqual(task_pick(self.rolls([0, 1, 0], [.1, .1, .1]), [0, 1, 2], [1., 3., 2.]), 1)

    def test_height_noise_is_a_tie(self):
        self.assertEqual(task_pick(self.rolls([1, 1, 1], [.1001, .1, .1004]), [0, 1, 2], [2., 1., 3.]), 1)

    def test_clearly_higher_tower_wins(self):
        self.assertEqual(task_pick(self.rolls([1, 1], [.10, .13]), [0, 1], [1., 2.]), 1)

    def test_only_ok_candidates(self):
        self.assertEqual(task_pick(self.rolls([2, 1], [.2, .1]), [1], [1., 2.]), 1)


if __name__ == '__main__':
    unittest.main()
