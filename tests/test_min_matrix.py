import numpy as np
from numpy.testing import assert_array_equal

from clic.utils.min_matrix import align_batches, make_line, make_slice, score_align


def test_score_align_applies_permutation_and_ignores_unclassified_particles():
    batch = np.array([[1, 0], [0, 1], [0, 0]])
    aligned = np.array([[[0, 1], [1, 0], [1, 0]]])

    assert score_align(batch, aligned, (1, 0)) == 2


def test_make_slice_omits_classes_below_frequency_threshold():
    labels = [0] * 18 + [1, 2]
    batch_ids = list(range(20))

    result = make_slice(labels, batch_ids, (1, 20, 3))

    expected = np.zeros((20, 3), dtype=int)
    expected[:18, 0] = 1
    assert_array_equal(result, expected)


def test_make_line_returns_consensus_and_marks_unclassified_particles():
    aligned = np.array(
        [
            [[1, 0], [0, 1], [0, 0], [1, 0]],
            [[1, 0], [1, 0], [0, 0], [0, 1]],
        ]
    )

    assert make_line(aligned) == [0, 0, -1, 0]


def test_align_batches_reorders_labels_to_match_first_batch():
    matrix = np.array(
        [
            [[1, 0], [0, 1], [0, 0]],
            [[0, 1], [1, 0], [0, 0]],
        ]
    )

    result = align_batches(matrix)

    assert_array_equal(result[0], matrix[0])
    assert_array_equal(result[1], matrix[0])


def test_align_batches_preserves_single_batch_shape():
    matrix = np.array([[[1, 0], [0, 1]]])

    assert_array_equal(align_batches(matrix), matrix)
