import unittest

from video_transcribe.diarization.grouping import group_chains


class VoiceGroupingTests(unittest.TestCase):
    def test_merges_matching_long_chains_and_labels_short_by_profile(self):
        labels, details = group_chains(
            {1: 0, 2: 1, 3: 2, 4: 3, 5: 4},
            {1: 4, 2: 5, 3: 1, 4: 1, 5: 4},
            {1: [[1, 0]], 2: [[0.99, 0.01]], 3: [[1, 0]], 4: [[0.7, 0.7]], 5: [[0, 1]]},
            set(),
        )
        self.assertEqual(labels[1], labels[2])
        self.assertEqual(labels[3], labels[1])
        self.assertIsNone(labels[4])
        self.assertEqual(details[3]["reason"], "attached")

    def test_conflict_prevents_merge_and_short_attachment(self):
        labels, _ = group_chains(
            {1: 0, 2: 1, 3: 2},
            {1: 4, 2: 4, 3: 1},
            {1: [[1, 0]], 2: [[1, 0]], 3: [[1, 0]]},
            {(1, 2)},
        )
        self.assertNotEqual(labels[1], labels[2])
        self.assertIsNone(labels[3])

    def test_missing_vectors_and_ambiguity_are_unknown(self):
        labels, detail = group_chains(
            {1: 0, 2: 1, 3: 2}, {1: 3, 2: 3, 3: 1}, {1: [[1, 0]], 2: [[0, 1]]}, set()
        )
        self.assertIsNone(labels[3])
        self.assertEqual(detail[3]["reason"], "no_vector")

    def test_bad_vectors_and_cancellation(self):
        with self.assertRaises(ValueError):
            group_chains({1: 0}, {1: 3}, {1: [[0, 0]]}, set())
        with self.assertRaises(InterruptedError):
            group_chains({1: 0}, {1: 3}, {1: [[1, 0]]}, set(), cancelled=lambda: True)

    def test_short_chain_requires_a_runner_up(self):
        labels, details = group_chains(
            {1: 0, 2: 1}, {1: 4, 2: 1}, {1: [[1, 0]], 2: [[1, 0]]}, set()
        )
        self.assertIsNone(labels[2])
        self.assertIsNone(details[2]["gap"])
        self.assertEqual(details[2]["reason"], "no_runner_up")

    def test_group_similarity_is_average_of_chain_pair_scores(self):
        # A and C merge at .90. Their group average with B is (.60 + .28) / 2,
        # so the aggregate must not merge with B at the .60 threshold.
        labels, _ = group_chains(
            {1: 0, 2: 1, 3: 2},
            {1: 3, 2: 3, 3: 3},
            {
                1: [[1, 0, 0]],
                2: [[0.6, 0.8, 0]],
                3: [[0.9, -0.325, (1 - 0.81 - 0.325**2) ** 0.5]],
            },
            set(),
        )
        self.assertEqual(labels[1], labels[3])
        self.assertNotEqual(labels[1], labels[2])

    def test_stronger_short_attachment_blocks_conflicting_weaker_one(self):
        labels, details = group_chains(
            {1: 0, 2: 1, 3: 2, 4: 3},
            {1: 4, 2: 4, 3: 1, 4: 1},
            {1: [[1, 0]], 2: [[0, 1]], 3: [[0.9, 0.1]], 4: [[0.8, 0.2]]},
            {(3, 4)},
        )
        self.assertEqual(labels[3], 1)
        self.assertIsNone(labels[4])
        self.assertEqual(details[4]["reason"], "conflict")

    def test_similarity_threshold_boundaries(self):
        labels, _ = group_chains(
            {1: 0, 2: 1}, {1: 3, 2: 3}, {1: [[1, 0]], 2: [[0.60, 0.80]]}, set()
        )
        self.assertEqual(labels[1], labels[2])

        labels, details = group_chains(
            {1: 0, 2: 1, 3: 2},
            {1: 3, 2: 3, 3: 1},
            {1: [[1, 0]], 2: [[-1, 0]], 3: [[0.45, (1 - 0.45**2) ** 0.5]]},
            set(),
        )
        self.assertIn(labels[3], (labels[1], labels[2]))
        self.assertEqual(details[3]["rank"][0]["score"], 0.45)

    def test_gap_threshold_boundary(self):
        gap = 0.150001
        top = ((2 - gap**2) ** 0.5 + gap) / 2
        runner_up = ((2 - gap**2) ** 0.5 - gap) / 2
        labels, details = group_chains(
            {1: 0, 2: 1, 3: 2},
            {1: 3, 2: 3, 3: 1},
            {1: [[1, 0, 0]], 2: [[0, 1, 0]], 3: [[top, runner_up, 0]]},
            set(),
        )
        self.assertIsNotNone(labels[3])
        self.assertAlmostEqual(details[3]["gap"], gap)
