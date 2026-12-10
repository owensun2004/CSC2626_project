import unittest
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

from latact.motion_distance import (align_actuators, balanced_reference_samples, complete_chunks,
                                    nearest_distances, run, TASKS, trajectory_means, trajectory_split)


class MotionDistanceTests(unittest.TestCase):
    def test_name_alignment_preserves_shared_normalization(self):
        names = [f'hand_{i}' for i in range(24)]
        canonical = dict(names=names, ctrlrange=[[-i-1., i+1.] for i in range(24)],
                         gear=[[1., 0, 0, 0, 0, 0]] * 24)
        other = dict(names=['extra'] + names[::-1], ctrlrange=[[-2., 2.]] + canonical['ctrlrange'][::-1],
                     gear=canonical['gear'] + [[1., 0, 0, 0, 0, 0]])
        result = align_actuators(dict(pen=canonical, other=other))
        self.assertEqual(result['tasks']['other']['indices'], list(range(24, 0, -1)))
        self.assertEqual(result['normalized_bounds'], [-1., 1.])
        changed = dict(other, ctrlrange=other['ctrlrange'][:-1] + [[-2., 2.]])
        with self.assertRaisesRegex(ValueError, 'bounds differ'):
            align_actuators(dict(pen=canonical, other=changed))

    def test_chunks_are_consecutive_without_padding_or_crossing(self):
        actions = np.arange(9 * 24).reshape(9, 24).astype(np.float32)
        episodes = np.array([0] * 5 + [1] * 4)
        times = np.r_[np.arange(5), np.arange(4)]
        chunks, ids, rows, starts = complete_chunks(actions, episodes, times)
        self.assertEqual(chunks.shape, (3, 96))
        np.testing.assert_array_equal(rows, [0, 1, 5])
        np.testing.assert_array_equal(ids, [0, 0, 1])
        np.testing.assert_array_equal(starts, [0, 1, 0])
        for chunk, start in zip(chunks, rows):
            np.testing.assert_array_equal(chunk, actions[start:start+4].reshape(-1))
        gapped = times.copy(); gapped[3:] += 1
        with self.assertRaisesRegex(ValueError, 'nonconsecutive'):
            complete_chunks(actions, episodes, gapped)
        with self.assertRaisesRegex(ValueError, 'fewer than 4'):
            complete_chunks(actions[:3], episodes[:3], times[:3])

    def test_split_and_reference_samples_are_disjoint_balanced_reproducible(self):
        episodes = np.repeat(np.arange(8), np.arange(5, 13))
        train, held = trajectory_split(episodes, heldout=2, seed=0)
        self.assertTrue(set(train).isdisjoint(held))
        self.assertEqual(set(train) | set(held), set(range(8)))
        source_episodes = episodes[np.isin(episodes, train)]
        samples = balanced_reference_samples(source_episodes, 20, [0, 1, 2])
        np.testing.assert_array_equal(samples, balanced_reference_samples(source_episodes, 20, [0, 1, 2]))
        self.assertTrue(any(not np.array_equal(samples[0], row) for row in samples[1:]))
        for sample in samples:
            self.assertEqual(len(sample), 20)
            self.assertEqual(len(np.unique(sample)), 20)
            ids, counts = np.unique(source_episodes[sample], return_counts=True)
            self.assertEqual(set(ids), set(train))
            self.assertTrue(set(ids).isdisjoint(held))
            self.assertLessEqual(counts.max() - counts.min(), 1)
        with self.assertRaises(ValueError): balanced_reference_samples(source_episodes, 1000, [0])

    def test_blocked_distance_matches_brute_force_divided_by_96(self):
        rng = np.random.RandomState(2)
        queries, references = rng.uniform(-1, 1, (7, 96)), rng.uniform(-1, 1, (13, 96))
        samples = np.array([[1, 4, 5, 8, 11], [0, 1, 2, 3, 12], [2, 4, 5, 7, 8]])
        brute = np.stack([((queries[:, None] - references[sample][None]) ** 2).mean(-1).min(-1)
                          for sample in samples])
        actual = nearest_distances(queries, references, samples, query_block=2, reference_block=3)
        np.testing.assert_allclose(actual, brute, rtol=1e-14, atol=1e-14)
        np.testing.assert_array_equal(actual, nearest_distances(queries, references, samples,
                                                               query_block=10, reference_block=100))
        opposite = nearest_distances(np.ones((1, 96)), -np.ones((1, 96)), np.array([[0]]))
        self.assertEqual(opposite[0, 0], 4.)

    def test_trajectory_weighting_and_asymmetry(self):
        # Three near chunks in a long trajectory and one distant chunk in a short
        # trajectory must weigh 50/50, not 75/25.
        source = np.zeros((1, 96))
        target = np.r_[np.zeros((3, 96)), np.ones((1, 96))]
        forward = nearest_distances(target, source, np.array([[0]]))
        ids, each, overall = trajectory_means(forward, np.array([1, 1, 1, 2]))
        np.testing.assert_array_equal(ids, [1, 2])
        np.testing.assert_array_equal(each, [[0., 1.]])
        self.assertEqual(overall[0], .5)
        self.assertEqual(forward.mean(), .25)
        reverse = nearest_distances(source, target, np.array([[0, 1, 2, 3]]))
        self.assertEqual(reverse[0, 0], 0.)
        self.assertNotEqual(overall[0], reverse[0, 0])
        # Disjoint trajectory IDs do not require positive values: identical
        # actions can match exactly. The diagonal is computed, never set to zero.
        diagonal = nearest_distances(np.ones((1, 96)), np.zeros((1, 96)), np.array([[0]]))
        self.assertEqual(diagonal[0, 0], 1.)

    def test_all_demo_protocol_uses_every_trajectory_and_sets_diagonal_by_convention(self):
        mapping = dict(tasks={task: dict(indices=list(range(24))) for task in TASKS})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for i, task in enumerate(TASKS):
                np.savez(root / f'{task}_human.npz', actions=np.full((125, 24), i * .2, np.float32),
                         episode=np.repeat(np.arange(25), 5), t=np.tile(np.arange(5), 25))
            with patch('latact.motion_distance.simulator_alignment', return_value=mapping), \
                    patch('latact.motion_distance.plot_matrix'), \
                    patch('latact.motion_distance.nearest_distances', wraps=nearest_distances) as nn:
                result = run(root, root / 'result', 25, [0, 1], 5, 0, 16, 16)
            self.assertEqual(nn.call_count, 12)  # Diagonals are explicit placeholders, not measurements.
            self.assertFalse(result['diagonal_computed'])
            self.assertFalse(result['reference_query_trajectories_disjoint'])
            self.assertEqual(result['config']['heldout_trajectories'], 0)
            np.testing.assert_array_equal(np.diag(result['matrix_mean']), np.zeros(4))
            np.testing.assert_array_equal(np.diag(result['matrix_std']), np.zeros(4))
            for cell in result['cells']:
                self.assertEqual(cell['target_trajectories'], 25)
                self.assertEqual(cell['target_query_chunks'], 50)
                self.assertEqual(cell['diagonal_fixed_zero'], cell['source'] == cell['target'])
                if cell['source'] != cell['target']: self.assertGreater(cell['mean'], 0)
            pools = json.loads((root / 'result/splits.json').read_text())
            with np.load(root / 'result/reference_samples.npz') as draws:
                for task in TASKS:
                    self.assertEqual(pools[task]['reference_trajectories'], list(range(25)))
                    self.assertEqual(pools[task]['query_trajectories'], list(range(25)))
                    for sample in draws[task + '_episode']:
                        np.testing.assert_array_equal(np.sort(sample), np.arange(25))


if __name__ == '__main__': unittest.main()
