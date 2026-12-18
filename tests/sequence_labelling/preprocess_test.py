import logging
import os

import numpy as np

# derived from https://github.com/elifesciences/sciencebeam-trainer-delft/tree/develop/tests
from delft.sequenceLabelling.preprocess import (
    FeaturesPreprocessor,
    Preprocessor,
    to_vector_single,
)
from delft.utilities import preprocess as utilities_preprocess

LOGGER = logging.getLogger(__name__)

FEATURE_VALUE_1 = "feature1"
FEATURE_VALUE_2 = "feature2"
FEATURE_VALUE_3 = "feature3"
FEATURE_VALUE_4 = "feature4"


class TestWordPreprocessor:
    def test_should_be_able_to_instantiate_with_default_values(self):
        Preprocessor()

    def test_should_fit_empty_dataset(self):
        preprocessor = Preprocessor()
        preprocessor.fit([], [])

    def test_should_fit_single_word_dataset(self):
        preprocessor = Preprocessor()
        X = [["Word1"]]
        y = [["label1"]]
        X_transformed, y_transformed = preprocessor.fit_transform(X, y)
        LOGGER.debug("vocab_char: %s", preprocessor.vocab_char)
        LOGGER.debug("vocab_case: %s", preprocessor.vocab_case)
        LOGGER.debug("vocab_tag: %s", preprocessor.vocab_tag)
        LOGGER.debug("X_transformed: %s", X_transformed)
        LOGGER.debug("y_transformed: %s", y_transformed)
        for c in "Word1":
            assert c in preprocessor.vocab_char
        for case in {"numeric", "allLower", "allUpper", "initialUpper"}:
            assert case in preprocessor.vocab_case
        assert "label1" in preprocessor.vocab_tag
        assert len(X_transformed) == 1
        assert len(y_transformed) == 1

    def test_should_be_able_to_inverse_transform_label(self):
        preprocessor = Preprocessor()
        X = [["Word1"]]
        y = [["label1"]]
        _, y_transformed = preprocessor.fit_transform(X, y)
        y_inverse = preprocessor.inverse_transform(y_transformed[0])
        assert y_inverse == y[0]

    def test_should_transform_unseen_label(self):
        preprocessor = Preprocessor(return_lengths=False, padding=False)
        X_train = [["Word1"]]
        y_train = [["label1"]]
        X_test = [["Word1", "Word1"]]
        y_test = [["label1", "label2"]]
        p = preprocessor.fit(X_train, y_train)
        _, y_transformed = p.transform(X_test, y_test)
        assert y_transformed == [[1, 0]]

    def test_load_example(self, preprocessor1):
        p = Preprocessor.load(preprocessor1)

        assert len(p.vocab_char) == 70

    def test_load_withUmmappedVariable_shouldIgnore(self, preprocessor2: str):
        p = Preprocessor.load(preprocessor2)

        assert len(p.vocab_char) == 70


class TestToVectorSingle:
    def test_returns_zero_width_array_when_embeddings_is_none(self):
        result = to_vector_single(["foo", "bar"], embeddings=None, maxlen=5)
        assert result.shape == (5, 0)
        assert result.dtype == np.float32

    def test_handles_empty_token_list_when_embeddings_is_none(self):
        result = to_vector_single([], embeddings=None, maxlen=3)
        assert result.shape == (3, 0)

    def test_keeps_the_vectors_in_float32(self):
        """
        The store holds float32 and the model consumes float32, so the buffer
        must not widen to the numpy default in between — that only bought a
        widening plus a narrowing, and twice the memory traffic, per token.
        """

        class FakeEmbeddings:
            embed_size = 4

            def get_word_vector(self, word):
                return np.full(4, len(word), dtype=np.float32)

        result = to_vector_single(["ab", "cde"], FakeEmbeddings(), maxlen=3, num_norm=False)
        assert result.dtype == np.float32
        assert result.tolist() == [[2.0] * 4, [3.0] * 4, [0.0] * 4]


class TestEffectiveNumWorkers:
    def test_returns_zero_when_requested_zero(self):
        from delft.sequenceLabelling.data_loader import _effective_num_workers

        assert _effective_num_workers(0, dataset_size=1000, batch_size=16) == 0

    def test_caps_to_half_the_batches(self):
        from delft.sequenceLabelling.data_loader import _effective_num_workers

        # 100 / 10 = 10 batches, half = 5; requested 11 -> capped to 5
        assert _effective_num_workers(11, dataset_size=100, batch_size=10) == 5

    def test_returns_zero_for_tiny_dataset(self):
        from delft.sequenceLabelling.data_loader import _effective_num_workers

        # 9 batches, half = 4; but with 1 batch, half = 0 -> 0 workers
        assert _effective_num_workers(11, dataset_size=10, batch_size=20) == 0

    def test_does_not_exceed_requested(self):
        from delft.sequenceLabelling.data_loader import _effective_num_workers

        # plenty of batches but only 2 requested -> stay at 2
        assert _effective_num_workers(2, dataset_size=10000, batch_size=16) == 2

    def test_handles_zero_dataset_size(self):
        from delft.sequenceLabelling.data_loader import _effective_num_workers

        assert _effective_num_workers(8, dataset_size=0, batch_size=16) == 0


def _to_dense(a: np.array):
    try:
        return a.todense()
    except AttributeError:
        return a


def all_close(a: np.array, b: np.array):
    return np.allclose(_to_dense(a), _to_dense(b))


class TestFeaturesPreprocessor:
    def test_should_be_able_to_instantiate_with_default_values(self):
        FeaturesPreprocessor()

    def test_should_fit_empty_dataset(self):
        preprocessor = FeaturesPreprocessor()
        preprocessor.fit([])

    def test_should_fit_single_value_feature(self):
        preprocessor = FeaturesPreprocessor()
        features_batch = [[[FEATURE_VALUE_1]]]
        features_transformed = preprocessor.fit_transform(features_batch)
        features_length = len(preprocessor.features_indices)
        assert features_length == 1
        assert all_close(features_transformed, [[[1]]])

    def test_should_fit_single_multiple_value_features(self):
        preprocessor = FeaturesPreprocessor()
        features_batch = [[[FEATURE_VALUE_1], [FEATURE_VALUE_2]]]
        features_transformed = preprocessor.fit_transform(features_batch)
        features_length = len(preprocessor.features_indices)
        assert features_length == 1
        assert len(features_transformed[0]) == 2
        assert np.array_equal(features_transformed, np.asarray([[[1], [2]]]))

    def test_should_fit_multiple_single_value_features(self):
        preprocessor = FeaturesPreprocessor()
        features_batch = [[[FEATURE_VALUE_1, FEATURE_VALUE_2]]]
        features_transformed = preprocessor.fit_transform(features_batch)
        features_length = len(preprocessor.features_indices)
        assert features_length == 2
        assert all_close(features_transformed, [[[1, 13]]])

    def test_should_transform_unseen_to_zero(self):
        preprocessor = FeaturesPreprocessor()
        features_batch = [[[FEATURE_VALUE_1]]]
        preprocessor.fit(features_batch)
        features_transformed = preprocessor.transform([[[FEATURE_VALUE_2]]])
        assert all_close(features_transformed, [[[0]]])

    def test_should_select_features(self):
        preprocessor = FeaturesPreprocessor(features_indices=[1])
        features_batch = [
            [
                [FEATURE_VALUE_1, FEATURE_VALUE_2],
                [FEATURE_VALUE_1, FEATURE_VALUE_3],
                [FEATURE_VALUE_1, FEATURE_VALUE_4],
            ]
        ]
        features_transformed = preprocessor.fit_transform(features_batch)
        features_length = len(preprocessor.features_indices)
        assert features_length == 1
        assert all_close(features_transformed, [[[1], [2], [3]]])

    def test_should_keep_the_columns_of_rows_narrower_than_the_fitted_ones(self):
        # a row without the last fitted column, as in the files of an older GROBID feature schema:
        # the missing column is an unseen value, and the vector keeps one entry per fitted column
        preprocessor = FeaturesPreprocessor(features_indices=[0, 1, 2])
        preprocessor.fit([[[FEATURE_VALUE_1, FEATURE_VALUE_2, FEATURE_VALUE_3]]])
        features_transformed = preprocessor.transform([[[FEATURE_VALUE_1, FEATURE_VALUE_2]]])
        assert features_transformed.shape == (1, 1, 3)
        assert features_transformed.tolist() == [[[1, 13, 0]]]

    def test_should_transform_a_document_mixing_row_widths(self):
        preprocessor = FeaturesPreprocessor(features_indices=[0, 1, 2])
        preprocessor.fit([[[FEATURE_VALUE_1, FEATURE_VALUE_2, FEATURE_VALUE_3]]])
        features_transformed = preprocessor.transform(
            [[[FEATURE_VALUE_1, FEATURE_VALUE_2, FEATURE_VALUE_3], [FEATURE_VALUE_1, FEATURE_VALUE_2]]]
        )
        assert features_transformed.tolist() == [[[1, 13, 25], [1, 13, 0]]]

    def test_should_warn_about_rows_narrower_than_the_fitted_columns(self, caplog, monkeypatch):
        monkeypatch.setattr(utilities_preprocess, "_NARROWER_ROWS_WARNED", set())
        preprocessor = FeaturesPreprocessor(features_indices=[0, 1, 2])
        preprocessor.fit([[[FEATURE_VALUE_1, FEATURE_VALUE_2, FEATURE_VALUE_3]]])
        with caplog.at_level(logging.WARNING):
            preprocessor.transform([[[FEATURE_VALUE_1, FEATURE_VALUE_2], [FEATURE_VALUE_1]]])
        warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "2 of 2 rows" in warnings[0].getMessage()

    def test_should_warn_about_narrower_rows_once_not_for_every_sequence(self, caplog, monkeypatch):
        # the data loader transforms the features a sequence at a time
        monkeypatch.setattr(utilities_preprocess, "_NARROWER_ROWS_WARNED", set())
        preprocessor = FeaturesPreprocessor(features_indices=[0, 1, 2])
        preprocessor.fit([[[FEATURE_VALUE_1, FEATURE_VALUE_2, FEATURE_VALUE_3]]])
        with caplog.at_level(logging.WARNING):
            for _ in range(3):
                preprocessor.transform([[[FEATURE_VALUE_1, FEATURE_VALUE_2]]])
        assert len([record for record in caplog.records if record.levelno == logging.WARNING]) == 1

    def test_should_not_save_whether_it_warned(self, tmp_path, monkeypatch):
        monkeypatch.setattr(utilities_preprocess, "_NARROWER_ROWS_WARNED", set())
        preprocessor = FeaturesPreprocessor(features_indices=[0, 1, 2])
        preprocessor.fit([[[FEATURE_VALUE_1, FEATURE_VALUE_2, FEATURE_VALUE_3]]])
        before = dict(vars(preprocessor))
        preprocessor.transform([[[FEATURE_VALUE_1, FEATURE_VALUE_2]]])
        assert vars(preprocessor).keys() == before.keys()

    def test_serialize_to_json(self, tmp_path):
        preprocessor = FeaturesPreprocessor(features_indices=[1])
        features_batch = [
            [
                [FEATURE_VALUE_1, FEATURE_VALUE_2],
                [FEATURE_VALUE_1, FEATURE_VALUE_3],
                [FEATURE_VALUE_1, FEATURE_VALUE_4],
            ]
        ]
        X_train = [["Word1"]]
        y_train = [["label1"]]
        preprocessor.fit(features_batch)
        word_preprocessor = Preprocessor(feature_preprocessor=preprocessor)
        word_preprocessor.fit(X_train, y_train)

        serialised_file_path = os.path.join(str(tmp_path), "serialised.json")
        word_preprocessor.save(file_path=serialised_file_path)

        back = Preprocessor.load(serialised_file_path)

        assert back is not None
        assert back.feature_preprocessor is not None
        original_as_dict = word_preprocessor.__dict__
        back_as_dict = back.__dict__
        for key in back_as_dict.keys():
            if key == "feature_preprocessor":
                for sub_key in back_as_dict[key].__dict__.keys():
                    assert back_as_dict[key].__dict__[sub_key] == original_as_dict[key].__dict__[sub_key]
            else:
                assert back_as_dict[key] == original_as_dict[key]
