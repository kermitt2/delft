"""
Tests for shared preprocessing utilities in delft/utilities/preprocess.py
"""

import logging

import numpy as np
import pytest

from delft.utilities.preprocess import (
    PAD,
    UNK,
    BERTPreprocessor,
    FeaturesPreprocessor,
    _map_feature_row,
    case_index,
    dense_to_one_hot,
    get_casing,
    lower,
    normalize_num,
    pad_sequences,
)

LOGGER = logging.getLogger(__name__)


class TestConstants:
    """Test that constants are properly defined."""

    def test_unk_constant(self):
        assert UNK == "<UNK>"

    def test_pad_constant(self):
        assert PAD == "<PAD>"

    def test_case_index_contains_expected_keys(self):
        expected_keys = {
            "<PAD>",
            "numeric",
            "allLower",
            "allUpper",
            "initialUpper",
            "other",
            "mainly_numeric",
            "contains_digit",
        }
        assert set(case_index.keys()) == expected_keys


class TestPadSequences:
    """Tests for pad_sequences function."""

    def test_pad_sequences_single_level(self):
        sequences = [[1, 2], [3, 4, 5]]
        padded, lengths = pad_sequences(sequences, pad_tok=0, nlevels=1)
        assert len(padded) == 2
        assert len(padded[0]) == 3  # Max length is 3
        assert len(padded[1]) == 3
        assert padded[0] == [1, 2, 0]
        assert padded[1] == [3, 4, 5]
        assert lengths == [2, 3]

    def test_pad_sequences_two_level(self):
        # Char-level sequences: [[chars for word1], [chars for word2]]
        sequences = [[[1, 2], [3]], [[4, 5, 6]]]
        padded, lengths = pad_sequences(sequences, pad_tok=0, nlevels=2, max_char_length=4)
        assert len(padded) == 2
        # Check padding is applied
        assert len(padded[0]) == 2  # Two words in first sentence (max sentence length)
        assert len(padded[0][0]) == 4  # Max char length


class TestDenseToOneHot:
    """Tests for dense_to_one_hot function."""

    def test_one_hot_single_level(self):
        labels = np.array([0, 1, 2])
        one_hot = dense_to_one_hot(labels, num_classes=3, nlevels=1)
        expected = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        assert np.array_equal(one_hot, expected)

    def test_one_hot_two_level(self):
        labels = np.array([[0, 1], [2, 0]])
        one_hot = dense_to_one_hot(labels, num_classes=3, nlevels=2)
        assert one_hot.shape == (2, 2, 3)
        # First sample, first label = 0
        assert one_hot[0, 0, 0] == 1
        # First sample, second label = 1
        assert one_hot[0, 1, 1] == 1


class TestGetCasing:
    """Tests for get_casing function."""

    def test_numeric(self):
        assert get_casing("12345") == case_index["numeric"]

    def test_all_lower(self):
        assert get_casing("hello") == case_index["allLower"]

    def test_all_upper(self):
        assert get_casing("HELLO") == case_index["allUpper"]

    def test_initial_upper(self):
        assert get_casing("Hello") == case_index["initialUpper"]

    def test_mainly_numeric(self):
        # More than 50% digits
        assert get_casing("12a") == case_index["mainly_numeric"]

    def test_contains_digit(self):
        # Words with some digits but doesn't match other patterns
        # Must not be: numeric, allLower, allUpper, initialUpper, mainly_numeric
        # "aB1c" is mixed case with digit - should be "contains_digit"
        result = get_casing("aB1c")
        assert result == case_index["contains_digit"]

    def test_other(self):
        assert get_casing("---") == case_index["other"]


class TestLowerAndNormalizeNum:
    """Tests for lowercase and number normalization."""

    def test_lower(self):
        assert lower("HeLLo") == "hello"

    def test_normalize_num(self):
        assert normalize_num("abc123") == "abc000"
        assert normalize_num("２０２３") == "0000"  # Full-width digits


class TestFeaturesPreprocessor:
    """Tests for FeaturesPreprocessor class."""

    def test_instantiate_with_defaults(self):
        fp = FeaturesPreprocessor()
        assert fp.features_vocabulary_size == 12

    def test_fit_empty(self):
        fp = FeaturesPreprocessor()
        fp.fit([])
        # Should not raise

    def test_fit_and_transform(self):
        fp = FeaturesPreprocessor()
        features = [[["a", "b"], ["c", "d"]]]
        transformed = fp.fit_transform(features)
        assert transformed is not None
        assert len(transformed) == 1

    def test_empty_features_vector(self):
        fp = FeaturesPreprocessor(features_indices=[0, 1])
        fp.features_indices = [0, 1]
        empty = fp.empty_features_vector()
        assert empty == [0, 0]


MAP_TO_INDEX = {1: {"x": 3, "y": 4}, 2: {"p": 5}, 3: {}}


def _reference_row(value_list, features_indices, features_map_to_index):
    """
    The straightforward reading of the per-token mapping.

    ``_map_feature_row`` hoists the index resolution out of this loop because
    it runs for every token of every tagged sequence; this pins the two forms
    to the same output. A selected position past the end of the row is an
    unseen value: the row keeps one entry per selected position.
    """
    return [
        features_map_to_index.get(index, {}).get(value_list[index], 0) if index < len(value_list) else 0
        for index in sorted(set(features_indices))
    ]


class TestMapFeatureRow:
    @pytest.mark.parametrize(
        "indices",
        [
            [1, 2],  # the ordinary case
            [3, 1, 2],  # unsorted: output order still follows position order
            [0, 1, 2, 3],  # a position whose mapping is empty
            [1, 2, 7],  # a position past the end of the row
            [],  # nothing selected
        ],
    )
    @pytest.mark.parametrize(
        "value_list",
        [
            ["a", "x", "p", "q"],
            ["b", "y", "z", "w"],
            ["c", "unknown", "p"],  # shorter than the widest row
            [],
        ],
    )
    def test_matches_the_plain_form(self, indices, value_list):
        fp = FeaturesPreprocessor(features_indices=indices, features_map_to_index=MAP_TO_INDEX)
        lookups = [(i, fp.features_map_to_index.get(i) or {}) for i in sorted(set(indices))]
        assert _map_feature_row(value_list, lookups) == _reference_row(value_list, indices, MAP_TO_INDEX)

    def test_unknown_values_map_to_zero(self):
        assert _map_feature_row(["a", "nope", "p"], [(1, MAP_TO_INDEX[1]), (2, MAP_TO_INDEX[2])]) == [0, 5]


class TestFeaturesPreprocessorTransform:
    def test_transforms_a_padded_batch(self):
        fp = FeaturesPreprocessor(features_indices=[1, 2], features_map_to_index=MAP_TO_INDEX)
        X = [[["a", "x", "p"], ["b", "y", "p"]], [["c", "x", "p"]]]
        # the shorter document is padded up with an all-zero token row
        assert fp.transform(X).tolist() == [[[3, 5], [4, 5]], [[3, 5], [0, 0]]]


class TestBERTPreprocessor:
    """Tests for BERTPreprocessor class."""

    def test_infer_bpe_sp_roberta(self):
        class MockTokenizer:
            pass

        mock = MockTokenizer()
        mock.__class__.__name__ = "RobertaTokenizer"

        bp = BERTPreprocessor(mock)
        assert bp.is_BPE_SP is True

    def test_infer_bpe_sp_bert(self):
        class MockTokenizer:
            pass

        mock = MockTokenizer()
        mock.__class__.__name__ = "BertTokenizer"

        bp = BERTPreprocessor(mock)
        assert bp.is_BPE_SP is False


def test_cardinality_of_features_given_as_an_array():
    """Sequences of the same length, a file with a single one for instance, come from the
    readers as one array: its rows have no truth value, which the width check asked for."""
    import numpy as np

    from delft.utilities.preprocess import calculate_cardinality

    features = np.array([[["a", "UP"], ["b", "LOW"]], [["c", "UP"], ["d", "UP"]]], dtype=object)
    assert features.ndim == 3
    assert [(index, sorted(values)) for index, values in calculate_cardinality(features)] == [
        (0, ["a", "b", "c", "d"]),
        (1, ["LOW", "UP"]),
    ]
    assert FeaturesPreprocessor(features_indices=[1]).fit(features).features_indices == [1]


def _documents(nb_tokens=20):
    """Column 0 is the token (as many values as tokens), column 1 has 2 values, column 2 has 5."""
    return [[[f"token{i}", "AB"[i % 2], "VWXYZ"[i % 5]] for i in range(nb_tokens)]]


class TestFeaturesPreprocessorColumns:
    def test_without_indices_the_columns_with_too_many_values_are_left_out(self, capsys):
        fp = FeaturesPreprocessor(features_vocabulary_size=4).fit(_documents())
        assert fp.features_indices == [1]
        output = capsys.readouterr().out
        assert "using columns [1]" in output
        assert "left out columns [0, 2]" in output and "more than 4 distinct values" in output

    def test_requested_columns_are_the_ones_used(self, capsys):
        fp = FeaturesPreprocessor(features_indices=[2], features_vocabulary_size=5).fit(_documents())
        assert fp.features_indices == [2]
        assert "left out" not in capsys.readouterr().out
        assert fp.transform(_documents(3)).tolist() == [[[1], [2], [3]]]

    def test_a_requested_column_with_too_many_values_is_an_error(self):
        with pytest.raises(ValueError, match="column 2 has 5") as error:
            FeaturesPreprocessor(features_indices=[1, 2], features_vocabulary_size=4).fit(_documents())
        assert "features_vocabulary_size (4)" in str(error.value)
        assert "column 1" not in str(error.value)

    def test_a_larger_vocabulary_keeps_the_values_of_each_column_apart(self):
        fp = FeaturesPreprocessor(features_indices=[1, 2], features_vocabulary_size=5).fit(_documents())
        indices = [index for mapping in fp.features_map_to_index.values() for index in mapping.values()]
        assert sorted(indices) == [1, 2, 6, 7, 8, 9, 10]
