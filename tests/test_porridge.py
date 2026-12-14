# Copyright 2026 Viktor Brunclík
# SPDX-License-Identifier: Apache-2.0
"""Rules of coldcap/porridge.py: temperature, rewards, early ejection, controller, validation."""

import unittest

from coldcap.porridge import (COLD, HOT, ICY, Controller, ControllerConfig, Memory,
                              PorridgeConfig, advantages, compare_validation, floor_length,
                              rewards, temperature, thinks)


class Temperature(unittest.TestCase):
    config = PorridgeConfig()

    def test_hard_and_middle_prompts_are_hot(self):
        self.assertEqual(temperature([0, 0, 0, 0], [900] * 4, self.config), HOT)
        self.assertEqual(temperature([1, 1, 0, 0], [300, 400, 900, 900], self.config), HOT)

    def test_reliable_but_rambling_is_cold(self):
        self.assertEqual(temperature([1, 1, 1, 1], [200, 600, 300, 900], self.config), COLD)
        self.assertEqual(temperature([1, 1, 1, 0], [200, 210, 205, 900], self.config), COLD)

    def test_always_right_and_already_tight_is_icy(self):
        self.assertEqual(temperature([1, 1, 1, 1], [200, 205, 210, 215], self.config), ICY)


class Rewards(unittest.TestCase):
    def test_shortest_correct_earns_most_and_wrong_earns_minus_beta(self):
        got = rewards([1, 1, 0], [100, 200, 50], alpha=1.0, beta=0.5)
        self.assertEqual(got, [2.0, 1.5, -0.5])

    def test_history_sets_a_tighter_reference(self):
        got = rewards([1], [200], alpha=1.0, beta=0.0, l_history=100)
        self.assertEqual(got, [1.5])

    def test_advantages_are_centred(self):
        adv = advantages([2.0, 1.0, 0.0])
        self.assertAlmostEqual(sum(adv), 0.0)
        self.assertGreater(adv[0], adv[1])


class EarlyEjection(unittest.TestCase):
    def test_cap_follows_shortest_correct(self):
        memory = Memory(PorridgeConfig(eject_factor=2.0, min_cap=64, max_cap=2048))
        self.assertEqual(memory.cap(7), 2048)  # unknown prompt: full budget
        memory.update(7, [1, 1, 0, 1], [300, 500, 2048, 400], step=0)
        self.assertEqual(memory.cap(7), 600)

    def test_hot_prompts_are_mostly_skipped(self):
        memory = Memory(PorridgeConfig(recheck=0.0))
        memory.update(3, [0, 0, 0, 0], [900] * 4, step=0)
        self.assertFalse(memory.worth_generating(3))
        self.assertTrue(memory.worth_generating(4))

    def test_replay_returns_cold_prompts_least_recent_first(self):
        memory = Memory(PorridgeConfig())
        memory.update(1, [1, 1, 1, 1], [100, 400, 300, 200], step=5)   # cold
        memory.update(2, [1, 1, 1, 1], [100, 400, 300, 200], step=2)   # cold, older
        memory.update(3, [0, 0, 0, 1], [900] * 4, step=1)              # hot
        memory.update(4, [1, 1, 1, 1], [100, 101, 102, 103], step=0)   # icy
        self.assertEqual(memory.replay(5), [2, 1])
        self.assertEqual(memory.replay(1), [2])
        self.assertEqual(memory.replay(5, exclude={2}), [1])

    def test_state_round_trips(self):
        memory = Memory(PorridgeConfig())
        memory.update(1, [1, 1], [10, 30], step=2)
        other = Memory(PorridgeConfig())
        other.load(memory.state())
        self.assertEqual(other.prompts, memory.prompts)


class ControllerRules(unittest.TestCase):
    def test_pushes_harder_inside_budget_and_backs_off_outside(self):
        controller = Controller(ControllerConfig(alpha=1.0, slack=0.0))
        # 30% shorter, 2 points lost: allowed 6 -> push
        controller.observe(10, base_acc=0.80, base_tokens=1000, acc=0.78, tokens=700)
        self.assertGreater(controller.alpha, 1.0)
        pushed = controller.alpha
        # 10% shorter, 5 points lost: allowed 2 -> back off and punish errors
        record = controller.observe(20, base_acc=0.80, base_tokens=1000, acc=0.75, tokens=900)
        self.assertFalse(record["within_budget"])
        self.assertLess(controller.alpha, pushed)
        self.assertGreater(controller.beta, 0.0)


class CollapseGuards(unittest.TestCase):
    def test_answer_inside_think_is_not_thinking(self):
        self.assertFalse(thinks("<think>\nFinal answer: 48 + 24 = 72\n</think>\n\nFinal answer: 72"))
        self.assertFalse(thinks("<think>\n\n</think>\n\nFinal answer: 72"))
        self.assertFalse(thinks("no think block\nFinal answer: 72"))
        self.assertTrue(thinks("<think>\nHalf of 48 is 24, and 48 plus 24 gives 72 in total.\n"
                               "</think>\n\nFinal answer: 72"))

    def test_no_reward_for_going_below_the_floor(self):
        memory = Memory(PorridgeConfig(floor=0.25))
        memory.update(1, [1, 1, 1, 1], [400, 800, 600, 900], step=0)
        floor = floor_length(memory.get(1), memory.config)
        self.assertEqual(floor, 100)
        memory.update(1, [1, 1, 1, 1], [40, 100, 300, 500], step=1)
        self.assertEqual(memory.get(1).l_first, 400)       # the floor does not chase l_min
        earned = rewards([1, 1, 1], [40, 100, 300], alpha=1.0, beta=0.0, l_floor=100)
        self.assertEqual(earned[0], earned[1])              # 40 is not better than 100
        self.assertGreater(earned[1], earned[2])

    def test_controller_backs_off_when_replies_stop_reasoning(self):
        controller = Controller(ControllerConfig(alpha=1.0))
        record = controller.observe(40, base_acc=0.63, base_tokens=1072, acc=0.45, tokens=16,
                                    thinking=0.2)
        self.assertFalse(record["within_budget"])
        self.assertLess(controller.alpha, 1.0)


class Rollback(unittest.TestCase):
    def test_out_of_budget_goes_back_to_the_last_good_checkpoint(self):
        controller = Controller(ControllerConfig(max_rollbacks=1))
        first = controller.observe(10, base_acc=0.6, base_tokens=1000, acc=0.7, tokens=600)
        self.assertIsNone(first["rollback_to"])
        controller.observe(15, base_acc=0.6, base_tokens=1000, acc=0.65, tokens=300)
        bad = controller.observe(20, base_acc=0.6, base_tokens=1000, acc=0.3, tokens=50)
        self.assertEqual(bad["rollback_to"], 15)
        self.assertFalse(bad["stop"])
        again = controller.observe(25, base_acc=0.6, base_tokens=1000, acc=0.3, tokens=50)
        self.assertTrue(again["stop"])
        restored = Controller()
        restored.load(controller.state())
        self.assertEqual((restored.last_good, restored.rollbacks), (15, 2))

    def test_no_rollback_before_any_good_checkpoint(self):
        record = Controller().observe(5, base_acc=0.6, base_tokens=1000, acc=0.3, tokens=900)
        self.assertIsNone(record["rollback_to"])


class Advantages(unittest.TestCase):
    def test_alpha_sets_the_push_when_not_scaled(self):
        small = advantages(rewards([1, 1], [100, 110], alpha=0.1, beta=0.0))
        large = advantages(rewards([1, 1], [100, 110], alpha=2.0, beta=0.0))
        self.assertGreater(large[0], 10 * small[0])

    def test_cap_never_goes_under_the_floor(self):
        memory = Memory(PorridgeConfig(floor=0.25, eject_factor=2.0, min_cap=64))
        memory.update(1, [1, 1, 1, 1], [800, 900, 1000, 1100], step=0)
        memory.update(1, [1, 1, 1, 1], [20, 900, 1000, 1100], step=1)
        self.assertEqual(memory.cap(1), 400)


def sample(key, source, tokens, finished=True, correct=1):
    return {"key": key, "source": source, "tokens": tokens, "finished": finished,
            "correct": correct}


class Validation(unittest.TestCase):
    def test_a_policy_that_only_stops_looping_saves_nothing(self):
        # What run 3 did: the base loops to the cap on half of gsm8k, the policy finishes
        # those and is right, the rest is unchanged. The pooled numbers called that a big
        # saving and an accuracy gain; paired, it is neither.
        base = [sample("g1", "gsm8k", 4096, finished=False, correct=0),
                sample("g2", "gsm8k", 500), sample("a1", "arc", 300)]
        policy = [sample("g1", "gsm8k", 600), sample("g2", "gsm8k", 500),
                  sample("a1", "arc", 300)]
        summary = compare_validation(base, policy)
        self.assertAlmostEqual(summary["saved_pct"], 0.0)
        self.assertAlmostEqual(summary["drop_pp"], 0.0)
        self.assertEqual(summary["per_source"]["gsm8k"]["looped"], 1)
        self.assertEqual(summary["per_source"]["gsm8k"]["looped_correct"], 1)

    def test_sources_count_the_same_and_saving_is_a_geometric_mean(self):
        # A long source no longer outweighs a short one: halving gsm8k (2000 tokens) and
        # leaving arc (300) alone is 1 - sqrt(0.5) saved, not 1 - 1300/2300.
        base = [sample("g", "gsm8k", 2000), sample("a", "arc", 300)]
        policy = [sample("g", "gsm8k", 1000), sample("a", "arc", 300)]
        self.assertAlmostEqual(compare_validation(base, policy)["saved_pct"],
                               100 * (1 - 0.5 ** 0.5))

    def test_worst_source_is_reported(self):
        base = [sample(f"g{i}", "gsm8k", 500, correct=0) for i in range(4)] + \
               [sample(f"c{i}", "csqa", 300) for i in range(4)]
        policy = [sample(f"g{i}", "gsm8k", 400) for i in range(4)] + \
                 [sample(f"c{i}", "csqa", 200, correct=int(i > 0)) for i in range(4)]
        summary = compare_validation(base, policy)
        self.assertAlmostEqual(summary["worst_drop_pp"], 25.0)
        self.assertAlmostEqual(summary["drop_pp"], (-100.0 + 25.0) / 2)

    def test_excluded_source_gain_does_not_hide_a_loss(self):
        # What coldcap-val showed: gsm8k (trained on) gains, csqa loses; the mean drop must
        # see only the csqa loss, while gsm8k still counts for tokens and the worst source.
        base = [sample(f"g{i}", "gsm8k", 500, correct=0) for i in range(4)] + \
               [sample(f"c{i}", "csqa", 300) for i in range(4)]
        policy = [sample(f"g{i}", "gsm8k", 250) for i in range(4)] + \
                 [sample(f"c{i}", "csqa", 300, correct=int(i > 0)) for i in range(4)]
        summary = compare_validation(base, policy, drop_exclude={"gsm8k"})
        self.assertAlmostEqual(summary["drop_pp"], 25.0)
        self.assertAlmostEqual(summary["worst_drop_pp"], 25.0)
        self.assertAlmostEqual(summary["saved_pct"], 100 * (1 - 0.5 ** 0.5))
        # Excluding every source falls back to all of them.
        everything = compare_validation(base, policy, drop_exclude={"gsm8k", "csqa"})
        self.assertAlmostEqual(everything["drop_pp"], (-100.0 + 25.0) / 2)

    def test_samples_must_pair_up(self):
        with self.assertRaises(ValueError):
            compare_validation([sample("a", "arc", 300)], [sample("b", "arc", 300)])

    def test_one_source_losing_too_much_is_out_of_budget(self):
        controller = Controller(ControllerConfig(max_source_drop=3.0))
        record = controller.judge(10, saved_pct=30.0, drop_pp=-5.0, worst_drop_pp=8.0)
        self.assertFalse(record["within_budget"])
        record = controller.judge(20, saved_pct=30.0, drop_pp=1.0, worst_drop_pp=2.0)
        self.assertTrue(record["within_budget"])


if __name__ == "__main__":
    unittest.main()
