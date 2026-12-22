"""CPU tests of the referee and the action mapping:  python -m unittest airhockey.test_rules -v"""
import unittest

import torch

from airhockey import rules
from airhockey.world import XYActions


class Goals:
    """goal_step with its state held between calls."""

    def __init__(self, n, confirmation):
        zero = torch.zeros(n, dtype=torch.long)
        self.state, self.confirmation = (zero.bool(), zero, zero, zero, zero.bool()), confirmation

    def step(self, xy, presence):
        self.state, goal, event, vanish = rules.goal_step(*self.state, xy, presence, self.confirmation)
        return goal, event, vanish


class GoalTests(unittest.TestCase):
    def test_hysteresis_sign_and_single_payment(self):
        memory = Goals(2, confirmation=3)
        memory.step(torch.tensor([[7., 36.], [120., 36.]]), torch.ones(2))
        # The disappearing puck's estimate drifts just outside the goal mouth.
        memory.step(torch.tensor([[20., 36.], [108., 36.]]), torch.ones(2))
        for _ in range(2):
            self.assertFalse(memory.step(torch.zeros(2, 2), torch.zeros(2))[1].any())
        goal, event, vanish = memory.step(torch.zeros(2, 2), torch.zeros(2))
        self.assertTrue(event.all())
        self.assertFalse(vanish.any())
        torch.testing.assert_close(goal, torch.tensor([-1., 1.]))
        self.assertFalse(memory.step(torch.zeros(2, 2), torch.zeros(2))[1].any())

    def test_return_to_play_clears_side_and_brief_absence(self):
        memory = Goals(1, confirmation=3)
        memory.step(torch.tensor([[120., 36.]]), torch.ones(1))
        for _ in range(2):
            memory.step(torch.zeros(1, 2), torch.zeros(1))
        memory.step(torch.tensor([[64., 36.]]), torch.ones(1))
        self.assertEqual(int(memory.state[1][0]), 0)
        for _ in range(3):
            goal, event, vanish = memory.step(torch.zeros(1, 2), torch.zeros(1))
        self.assertTrue(event[0] and vanish[0])
        self.assertEqual(float(goal[0]), 0)

    def test_nonfinite_and_unseen_are_not_goals(self):
        memory = Goals(1, confirmation=2)
        for _ in range(5):
            self.assertFalse(memory.step(torch.zeros(1, 2), torch.zeros(1))[1].any())
        memory.step(torch.tensor([[5., 36.]]), torch.ones(1))
        for _ in range(5):
            self.assertFalse(memory.step(torch.full((1, 2), float("nan")), torch.zeros(1))[1].any())


class TimerTests(unittest.TestCase):
    def test_hidden_possession_pauses_and_crossing_resets(self):
        frames, side = torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long)
        xy = torch.tensor([[20., 36.]])
        for _ in range(3):
            frames, side, fault = rules.possession_step(frames, side, xy, torch.ones(1), 3, 0.15)
            self.assertFalse(fault.any())
        frames, side, fault = rules.possession_step(frames, side, xy, torch.zeros(1), 3, 0.15)
        self.assertFalse(fault.any())
        self.assertEqual(int(frames[0]), 2)
        frames, side, fault = rules.possession_step(frames, side, xy, torch.ones(1), 3, 0.15)
        self.assertTrue(fault.all())
        frames, side, fault = rules.possession_step(frames, side, torch.tensor([[110., 36.]]), torch.ones(1), 3, 0.15)
        self.assertFalse(fault.any())
        self.assertEqual(int(frames[0]), 0)

    def test_centre_band_never_faults(self):
        frames, side = torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long)
        xy = torch.tensor([[70., 36.]])                    # |2 x / 127 - 1| = 0.10 < 0.15
        for _ in range(10):
            frames, side, fault = rules.possession_step(frames, side, xy, torch.ones(1), 3, 0.15)
            self.assertFalse(fault.any())

    def test_stuck_puck_faults_after_limit_and_moving_resets(self):
        anchor, last = torch.zeros(1, 2), torch.zeros(1, 2)
        frames = torch.zeros(1, dtype=torch.long)
        xy = torch.tensor([[20., 36.]])
        stuck_seen = []
        for _ in range(5):
            anchor, last, frames, stuck, side = rules.stuck_step(anchor, last, frames, xy, torch.ones(1), 3, 0.15)
            stuck_seen.append(bool(stuck))
        self.assertEqual(stuck_seen, [False, False, False, True, True])     # the first reading moves the anchor
        self.assertEqual(int(side), -1)
        anchor, last, frames, stuck, _ = rules.stuck_step(anchor, last, frames, xy + 10, torch.ones(1), 3, 0.15)
        self.assertFalse(stuck.any())
        self.assertEqual(int(frames), 0)

    def test_centre_dwell_resets_outside_band_or_when_uncertain(self):
        frames = torch.zeros(1, dtype=torch.long)
        for _ in range(3):
            frames = rules.centre_step(frames, torch.tensor([[64., 36.]]), torch.ones(1), 0.15)
        self.assertEqual(int(frames), 3)
        self.assertEqual(int(rules.centre_step(frames, torch.tensor([[64., 36.]]), torch.tensor([.9]), 0.15)), 0)
        self.assertEqual(int(rules.centre_step(frames, torch.tensor([[20., 36.]]), torch.ones(1), 0.15)), 0)


class ShapingTests(unittest.TestCase):
    def test_potential_telescopes_including_terminal(self):
        xy = torch.tensor([[83., 0.], [114., 0.], [51., 0.], [121., 0.]])
        phi = rules.puck_potential(xy, torch.ones(4))
        gamma, w = .9, .2
        goal = torch.tensor([0., 0., 1.])
        discount = gamma ** torch.arange(3)
        for terminal in (torch.tensor([False, False, True]), torch.zeros(3, dtype=torch.bool)):
            reward = goal + w * (gamma * phi[1:] * (~terminal).float() - phi[:-1])
            end = 0.0 if terminal[-1] else gamma ** 3 * phi[-1]
            torch.testing.assert_close((discount * reward).sum(), (discount * goal).sum() + w * (end - phi[0]))


class ActionTests(unittest.TestCase):
    def test_xy_caps(self):
        mapping = XYActions(torch.tensor([-.3, -.2, .1, -.2]), torch.tensor([-.1, .2, .3, .2]), torch.tensor([.02, .03]))
        previous = torch.tensor([[-.2, 0., .2, 0.]])
        new = mapping.step(previous, torch.ones(1, 4))
        torch.testing.assert_close((new - previous).reshape(1, 2, 2).norm(dim=-1)[0], mapping.max_step)
        self.assertTrue(((new >= mapping.low) & (new <= mapping.high)).all())


if __name__ == "__main__":
    unittest.main()
