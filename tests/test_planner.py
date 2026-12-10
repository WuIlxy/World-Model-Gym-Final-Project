"""CPU check of the planner's subgoal tracking (H2) and trajectory cost (H1). No models needed."""
import unittest

import torch

from assignment.training.planning.agent import GoalPlanningAgent


def fake_agent(**kw):
    a = object.__new__(GoalPlanningAgent)
    cfg = dict(tau=.25, cost='final', lookahead=0, beta=0., gamma=1., agg='mean', track='window', back=2, fwd=2, hold=1,
               calib=0., surprise=0., dwell=0, clip=False, regress=0.)
    a.__dict__.update(cfg, **kw)
    a.q_now = a.penalty = None
    a.regress_changed, a.clip_sum, a.clip_calls = 0, 0., 0
    # Subgoals on a line: init at 0, g_j at j+1, so every gap is 1.
    a.init = torch.zeros(1, 2)
    a.goals = torch.tensor([[j+1., 0.] for j in range(6)])
    a.gap = a.ngap = torch.ones(6)
    a.index, a.proposal, a.streak, a.since = 0, 0, 0, 0
    a.bias, a.errors, a.expect = 0., [], None
    return a


def at(x):
    return torch.tensor([x, 0.])


class TestTracking(unittest.TestCase):
    def test_advance_skip_and_back(self):
        a = fake_agent()
        self.assertEqual(a.goal_index(at(1.)), 1)    # reached g_0 -> target g_1
        self.assertEqual(a.goal_index(at(3.)), 3)    # skipped ahead to g_2 -> target g_3
        self.assertEqual(a.goal_index(at(2.1)), 2)   # collapse back near g_1 -> target g_2
        self.assertEqual(a.goal_index(at(1.5)), 2)   # between anchors: keep target

    def test_back_to_init_and_last(self):
        a = fake_agent()
        a.index = 1
        self.assertEqual(a.goal_index(at(0.)), 0)    # back at the initial frame -> target g_0
        a.index = 5
        self.assertEqual(a.goal_index(at(6.)), 5)    # never past the last subgoal

    def test_hold(self):
        a = fake_agent(hold=2)
        self.assertEqual(a.goal_index(at(1.)), 0)
        self.assertEqual(a.goal_index(at(1.)), 1)

    def test_dwell_advances_stalled_index(self):
        a = fake_agent(track='mono', dwell=3)
        self.assertEqual([a.goal_index(at(0.)) for _ in range(4)], [0, 0, 1, 1])  # stuck at 0 -> forced to 1
        self.assertEqual(a.goal_index(at(2.)), 2)                                    # normal advance resets the count


class TestOnline(unittest.TestCase):
    def test_surprise_widens_window(self):
        a = fake_agent(hold=3)
        a.index = 5
        self.assertEqual(a.goal_index(at(2.)), 5)                  # g_1 is outside back=2, and hold=3
        self.assertEqual(a.goal_index(at(2.), surprised=True), 2)  # back=4, switch now

    def test_observe_flags_spikes_and_calibrates(self):
        a = fake_agent(surprise=5., calib=.5)
        for _ in range(10):
            a.expect = at(1.)
            self.assertFalse(a._observe(at(1.1)))
        a.expect = at(1.)
        self.assertTrue(a._observe(at(3.)))
        self.assertAlmostEqual(float(a.bias[0]), .5*(10*.1+2.), places=5)


class TestCost(unittest.TestCase):
    def test_final_matches_baseline(self):
        a = fake_agent(cost='final')
        pred = torch.randn(4, 3, 2)
        self.assertTrue(torch.allclose(a._score(pred, 2), (pred[:, -1]-a.goals[2]).square().sum(-1)))

    def test_traj_prefers_progress(self):
        a = fake_agent(cost='traj', lookahead=1, beta=.5)
        stay = torch.stack([at(1.), at(1.), at(1.)])[None]   # sits on g_0
        go = torch.stack([at(1.), at(2.), at(2.)])[None]     # reaches g_0, then g_1
        self.assertLess(float(a._score(go, 0)), float(a._score(stay, 0)))

    def test_min_rewards_reaching_next(self):
        a = fake_agent(cost='traj', lookahead=1, beta=.5, agg='min')
        stay = torch.stack([at(1.), at(1.), at(1.)])[None]
        late = torch.stack([at(1.), at(1.5), at(2.)])[None]  # passes between subgoals, ends on g_1
        self.assertLess(float(a._score(late, 0)), float(a._score(stay, 0)))


class TestRegress(unittest.TestCase):
    def ends(self, *xs):
        return torch.stack([torch.stack([at(0.), at(x)]) for x in xs])  # (n, H=2, D): only the end matters

    def test_off_matches_base(self):
        a = fake_agent()
        a.q_now = a._progress(at(3.), 2)
        pred = self.ends(1., 3.)
        self.assertTrue(torch.equal(a._score(pred, 2), a._base_score(pred, 2)))

    def test_penalty_counts_stages_behind(self):
        a = fake_agent(regress=1.)
        a.q_now = a._progress(at(3.), 2)                             # anchor 3 = g_2
        pred = self.ends(3., 1., 5.)                                 # stays, falls back two stages, moves ahead
        extra = a._score(pred, 2)-a._base_score(pred, 2)
        self.assertEqual(extra.tolist(), [0., 2., 0.])

    def test_penalty_can_change_the_pick(self):
        a = fake_agent(regress=1.)
        a.q_now = a._progress(at(3.), 2)
        pred = self.ends(2.4, 4.)                                    # closer to g_2 but a stage back, vs a stage ahead
        self.assertEqual(int(a._base_score(pred, 2).argmin()), 0)
        self.assertEqual(int(a._score(pred, 2).argmin()), 1)

    def test_window_limits(self):
        a = fake_agent(back=1, fwd=1)
        self.assertEqual(int(a._progress(at(0.), 3)), 3)             # window is anchors 3..5
        self.assertEqual(int(a._progress(at(6.), 3)), 5)


class TestClip(unittest.TestCase):
    def test_clips_to_raw_bounds_and_counts(self):
        a = fake_agent(clip=True)
        a.clip_bounds = (torch.tensor(-2.), torch.tensor(2.))       # a_mean 0, a_std .5
        blocks = torch.tensor([[[3., 0., -1.], [0., -5., 1.]]])
        self.assertEqual(a._executable(blocks).tolist(), [[[2., 0., -1.], [0., -2., 1.]]])
        self.assertAlmostEqual(a.clip_sum, 2/6)
        self.assertEqual(a.diagnostics(), {'clip_frac': round(2/6, 6)})

    def test_off_is_identity(self):
        a = fake_agent()
        blocks = torch.tensor([[[3., 0.]]])
        self.assertIs(a._executable(blocks), blocks)
        self.assertEqual(a.diagnostics(), {})


if __name__ == '__main__':
    unittest.main()
