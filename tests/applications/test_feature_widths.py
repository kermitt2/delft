"""
grobidTagger applies ``--on-inconsistent-feature-widths`` to the documents it loads: the
training ones against the feature columns asked for, the evaluation ones against the
columns the model was trained on.
"""

import importlib
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from delft.sequenceLabelling.feature_widths import DROP, FAIL, InconsistentFeatureWidthsError

app = importlib.import_module("delft.applications.grobidTagger")

NB_WIDE = 18
NB_NARROW = 2


def crf_data():
    """Documents of 4 feature columns, and a few of 3, as from an older feature schema."""
    widths = [4] * NB_WIDE + [3] * NB_NARROW
    x = np.empty(len(widths), dtype=object)
    y = np.empty(len(widths), dtype=object)
    f = np.empty(len(widths), dtype=object)
    for i, width in enumerate(widths):
        x[i] = ["token", "other"]
        y[i] = ["O", "B-date"]
        f[i] = [[f"v{column}" for column in range(width)] for _ in range(2)]
    return x, y, f


class FakeSequence:
    """Records the documents it is given to train and to evaluate on, and trains nothing."""

    built = []

    def __init__(self, model_name, **kwargs):
        self.model_name = model_name
        self.trained_on = None
        self.evaluated_on = None
        # a trained model reading feature column 3
        self.model_config = SimpleNamespace(architecture="BidLSTM_CRF_FEATURES", text_features_indices=None)
        self.p = SimpleNamespace(
            feature_preprocessor=SimpleNamespace(features_indices=[3], continuous_features_indices=[])
        )
        FakeSequence.built.append(self)

    def train(self, x_train, y_train, f_train, x_valid, y_valid, f_valid, **kwargs):
        self.trained_on = list(f_train) + list(f_valid)

    def eval(self, x, y, features=None):
        self.evaluated_on = list(features)

    def load(self, *args, **kwargs):
        pass

    def save(self, *args, **kwargs):
        pass


@pytest.fixture
def fake_sequence(monkeypatch):
    FakeSequence.built = []
    monkeypatch.setattr(app, "Sequence", FakeSequence)
    monkeypatch.setattr(app, "load_data_and_labels_crf_file", lambda path: crf_data())
    return FakeSequence


def train(mode, **kwargs):
    app.train(
        "date",
        architecture="BidLSTM_CRF_FEATURES",
        input_path="date.train",
        features_indices=[3],
        seed=1,
        feature_widths_mode=mode,
        **kwargs,
    )


def test_training_drops_the_documents_without_a_column_asked_for(fake_sequence):
    train(DROP)
    (model,) = fake_sequence.built
    assert len(model.trained_on) == NB_WIDE
    assert all(len(row) == 4 for document in model.trained_on for row in document)


def test_training_fails_on_documents_of_different_widths(fake_sequence):
    with pytest.raises(InconsistentFeatureWidthsError, match="4 columns: 18 documents, 3 columns: 2 documents"):
        train(FAIL)


def test_training_keeps_every_document_by_default(fake_sequence):
    app.train("date", architecture="BidLSTM_CRF_FEATURES", input_path="date.train", features_indices=[3], seed=1)
    (model,) = fake_sequence.built
    assert len(model.trained_on) == NB_WIDE + NB_NARROW


def test_train_eval_drops_before_splitting(fake_sequence):
    app.train_eval(
        "date",
        architecture="BidLSTM_CRF_FEATURES",
        input_path="date.train",
        features_indices=[3],
        seed=1,
        feature_widths_mode=DROP,
    )
    (model,) = fake_sequence.built
    kept = model.trained_on + model.evaluated_on
    assert len(kept) == NB_WIDE
    assert all(len(row) == 4 for document in kept for row in document)


def test_evaluation_is_held_to_the_columns_the_model_was_trained_on(fake_sequence):
    with pytest.raises(InconsistentFeatureWidthsError, match="2 of the 20 evaluation documents"):
        app.eval_("date", input_path="date.test", architecture="BidLSTM_CRF_FEATURES", feature_widths_mode=FAIL)


def test_evaluation_drops_the_documents_without_a_column_the_model_reads(fake_sequence):
    app.eval_("date", input_path="date.test", architecture="BidLSTM_CRF_FEATURES", feature_widths_mode=DROP)
    (model,) = fake_sequence.built
    assert len(model.evaluated_on) == NB_WIDE


def test_an_unknown_mode_is_an_error(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [app.__file__, "date", "train", "--architecture", "BidLSTM_CRF", "--on-inconsistent-feature-widths", "nope"],
    )
    with pytest.raises(SystemExit) as exited:
        runpy.run_path(app.__file__, run_name="__main__")
    assert exited.value.code == 2
