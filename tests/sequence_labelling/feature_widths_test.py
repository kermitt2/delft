import numpy as np
import pytest

from delft.sequenceLabelling.feature_widths import (
    ACCEPT,
    DROP,
    FAIL,
    InconsistentFeatureWidthsError,
    check_feature_widths,
    document_width,
    format_width_counts,
    keep_documents,
    majority_width,
    model_read_columns,
    read_columns,
    width_counts,
)


def document(width, nb_rows=2):
    return [[f"v{column}" for column in range(width)] for _ in range(nb_rows)]


WIDE = document(4)
NARROW = document(3)
MIXED = [["a", "b", "c", "d"], ["a", "b", "c"]]


class TestWidths:
    def test_document_width(self):
        assert document_width(WIDE) == (4, 4)
        assert document_width(MIXED) == (3, 4)
        assert document_width([]) is None

    def test_counts_the_documents_of_each_width_in_order_of_appearance(self):
        counts = width_counts([document_width(d) for d in [NARROW, WIDE, WIDE, MIXED, []]])
        assert list(counts.items()) == [(3, 1), (4, 2), (None, 1)]

    def test_formats_the_counts(self):
        assert format_width_counts({4: 2, 3: 1, None: 1}) == (
            "4 columns: 2 documents, 3 columns: 1 document, rows of different widths: 1 document"
        )

    def test_majority_width_breaks_ties_by_order_of_appearance(self):
        assert majority_width({3: 2, 4: 2}) == 3
        assert majority_width({3: 1, 4: 2}) == 4
        assert majority_width({None: 3}) is None


class TestReadColumns:
    def test_features_architecture_without_indices_reads_every_column(self):
        assert read_columns("BidLSTM_CRF_FEATURES") is None

    def test_features_architecture_reads_its_categorical_continuous_and_text_columns(self):
        assert read_columns("BidLSTM_CRF_FEATURES", [1, 2], [5], [0]) == {0, 1, 2, 5}

    def test_other_architectures_read_only_the_text_columns(self):
        assert read_columns("BidLSTM_CRF", [1, 2], [5], [0, 1]) == {0, 1}
        assert read_columns("BidLSTM_CRF") == set()

    def test_model_reads_the_columns_its_preprocessor_was_fitted_on(self):
        class Config:
            architecture = "BidLSTM_CRF_FEATURES"
            text_features_indices = None

        class FeaturePreprocessor:
            features_indices = [2, 3]
            continuous_features_indices = [7]

        class Preprocessor:
            feature_preprocessor = FeaturePreprocessor()

        assert model_read_columns(Config(), Preprocessor()) == {2, 3, 7}


class TestAccept:
    def test_keeps_every_document_and_says_what_differs(self, capsys):
        assert check_feature_widths([WIDE, NARROW], None, mode=ACCEPT) is None
        assert "4 columns: 1 document, 3 columns: 1 document" in capsys.readouterr().out

    def test_says_nothing_when_the_widths_agree(self, capsys):
        assert check_feature_widths([WIDE, WIDE], None, mode=ACCEPT) is None
        assert capsys.readouterr().out == ""

    def test_says_how_many_documents_lack_columns_read(self, capsys):
        assert check_feature_widths([WIDE, NARROW], {3}, mode=ACCEPT) is None
        assert "1 of the 2 documents have rows with fewer than the 4 feature columns read" in capsys.readouterr().out


class TestFail:
    def test_fails_naming_the_widths(self):
        with pytest.raises(InconsistentFeatureWidthsError, match="4 columns: 1 document, 3 columns: 1 document"):
            check_feature_widths([WIDE, NARROW], None, mode=FAIL)

    def test_fails_on_rows_of_different_widths_within_a_document(self):
        with pytest.raises(InconsistentFeatureWidthsError, match="rows of different widths: 1 document"):
            check_feature_widths([MIXED], {0}, mode=FAIL)

    def test_fails_when_a_document_lacks_a_column_read(self):
        with pytest.raises(InconsistentFeatureWidthsError, match="1 of the 2 documents"):
            check_feature_widths([WIDE, NARROW], {3}, mode=FAIL)

    def test_passes_documents_of_one_width(self):
        assert check_feature_widths([WIDE, WIDE], None, mode=FAIL) is None

    def test_ignores_the_widths_when_no_column_is_read(self):
        assert check_feature_widths([WIDE, NARROW], set(), mode=FAIL) is None

    def test_ignores_missing_features(self):
        assert check_feature_widths(None, None, mode=FAIL) is None


class TestDrop:
    def test_drops_the_documents_lacking_a_column_read(self, capsys):
        assert check_feature_widths([WIDE, NARROW, MIXED], {3}, mode=DROP) == [True, False, False]
        assert "dropping 2 of the 3 documents" in capsys.readouterr().out

    def test_keeps_the_documents_holding_the_columns_read_whatever_their_width(self):
        assert check_feature_widths([WIDE, NARROW, MIXED], {0, 2}, mode=DROP) is None

    def test_reading_every_column_keeps_the_width_most_documents_have(self):
        assert check_feature_widths([NARROW, WIDE, WIDE, MIXED], None, mode=DROP) == [False, True, True, False]

    def test_fails_when_nothing_would_be_left(self):
        with pytest.raises(InconsistentFeatureWidthsError, match="none would be left"):
            check_feature_widths([NARROW, NARROW], {3}, mode=DROP)

    def test_keeps_everything_when_the_widths_agree(self):
        assert check_feature_widths([WIDE, WIDE], None, mode=DROP) is None


def test_rejects_an_unknown_mode():
    with pytest.raises(ValueError):
        check_feature_widths([WIDE], None, mode="ignore")


class TestKeepDocuments:
    def test_keeps_arrays_of_objects_as_arrays(self):
        # as load_data_and_labels_crf_file returns them
        x = np.asarray([["a"], ["b", "c"], ["d"]], dtype=object)
        kept_x, kept_y, kept_f = keep_documents([True, False, True], x, [1, 2, 3], None)
        assert isinstance(kept_x, np.ndarray)
        assert list(kept_x) == [["a"], ["d"]]
        assert kept_y == [1, 3]
        assert kept_f is None

    def test_keeps_everything_without_a_mask(self):
        x = [1, 2]
        assert keep_documents(None, x) == (x,)
