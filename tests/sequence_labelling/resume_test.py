"""A training asked to be resumable goes on, when run again, from where the previous run of it left off."""

import os
import runpy
import sys
from importlib import import_module

import numpy as np
import pytest
import torch

from delft.sequenceLabelling.trainer import ModelCheckpoint
from delft.sequenceLabelling.training_state import (
    TrainingState,
    TrainingStateMismatchError,
    data_fingerprint,
    training_state_dir,
)
from delft.sequenceLabelling.wrapper import Sequence
from delft.utilities.Utilities import set_random_seed

WORDS = ["Jim", "Henson", "was", "a", "puppeteer", "in", "Mississippi", "today"]
LABELS = ["B-per", "I-per", "O", "O", "O", "O", "B-loc", "O"]
X = np.array([WORDS, WORDS[:3], WORDS[2:], WORDS[:5]], dtype=object)
Y = np.array([LABELS, LABELS[:3], LABELS[2:], LABELS[:5]], dtype=object)
X_VALID = np.array([WORDS[1:6], WORDS[:4]], dtype=object)
Y_VALID = np.array([LABELS[1:6], LABELS[:4]], dtype=object)

MODEL_NAME = "test-model"


def _sequence(max_epoch, architecture="BidLSTM_CRF", **kwargs):
    options = {
        "batch_size": 2,
        "early_stop": False,
        "nb_workers": 0,
        "device": "cpu",
        "max_epoch": max_epoch,
    }
    options.update(kwargs)
    return Sequence(MODEL_NAME, architecture=architecture, embeddings_name=None, **options)


def _train(sequence, x_valid=X_VALID, y_valid=Y_VALID, **kwargs):
    sequence.train(X, Y, x_valid=x_valid, y_valid=y_valid, resume=True, **kwargs)


def _state_dir(tmp_path):
    return training_state_dir(str(tmp_path / "data" / "models" / "sequenceLabelling" / MODEL_NAME), MODEL_NAME)


def _weights(sequence):
    return {name: tensor.clone() for name, tensor in sequence.model.state_dict().items()}


def _assert_same_weights(first, second):
    assert first.keys() == second.keys()
    for name in first:
        assert torch.equal(first[name], second[name]), name


@pytest.fixture(autouse=True)
def _in_tmp_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


class TestResuming:
    @pytest.mark.parametrize("early_stop", [False, True])
    def test_a_resumed_training_ends_as_the_training_that_was_not_interrupted(self, tmp_path, early_stop):
        set_random_seed(3)
        uninterrupted = _sequence(4, early_stop=early_stop, patience=2)
        uninterrupted.train(X, Y, x_valid=X_VALID, y_valid=Y_VALID)
        expected = _weights(uninterrupted)

        # the same training, run for two epochs, then run again for the four it was meant to have
        set_random_seed(3)
        _train(_sequence(2, early_stop=early_stop, patience=2))
        set_random_seed(99)  # what the second run starts with does not matter: the state is put back
        resumed = _sequence(4, early_stop=early_stop, patience=2)
        epochs = []
        _train(resumed, callbacks=[lambda epoch, logs: epochs.append(epoch)])

        assert epochs == [3, 4]
        _assert_same_weights(_weights(resumed), expected)

    def test_without_a_state_the_training_starts_from_scratch(self, tmp_path):
        epochs = []
        _train(_sequence(2), callbacks=[lambda epoch, logs: epochs.append(epoch)])
        assert epochs == [1, 2]

    def test_the_learning_rate_goes_on_from_the_one_reached(self, tmp_path):
        sequence = _sequence(2)
        _train(sequence)
        state = TrainingState(_state_dir(tmp_path)).load()
        state["optimizer"]["param_groups"][0]["lr"] = 0.0001
        TrainingState(_state_dir(tmp_path), state["data_fingerprint"]).save(state)

        rates = []
        _train(_sequence(3), callbacks=[lambda epoch, logs: rates.append(logs["learning_rate"])])
        assert rates == [pytest.approx(0.0001)]

    def test_a_training_stopped_early_is_not_trained_again(self, tmp_path):
        _train(_sequence(2))
        state = TrainingState(_state_dir(tmp_path)).load()
        state["stopped"] = True
        TrainingState(_state_dir(tmp_path), state["data_fingerprint"]).save(state)

        epochs = []
        sequence = _sequence(10)
        _train(sequence, callbacks=[lambda epoch, logs: epochs.append(epoch)])
        assert epochs == []
        sequence.save()
        assert not os.path.exists(_state_dir(tmp_path))

    def test_the_best_epoch_of_the_whole_training_is_put_back(self, tmp_path):
        _train(_sequence(2))
        state_dir = _state_dir(tmp_path)
        best = torch.load(os.path.join(state_dir, "best_weights.pt"))
        # no epoch of the second run can beat the best of the first
        state = TrainingState(state_dir).load()
        state["best_score"] = 2.0
        TrainingState(state_dir, state["data_fingerprint"]).save(state)

        sequence = _sequence(3)
        _train(sequence)
        _assert_same_weights(_weights(sequence), best)


class TestState:
    def test_kept_until_the_model_is_saved(self, tmp_path):
        sequence = _sequence(1)
        _train(sequence)
        state_dir = _state_dir(tmp_path)
        assert sorted(os.listdir(state_dir)) == [
            "best_weights.pt",
            "config.json",
            "preprocessor.json",
            "training_state.pt",
        ]
        sequence.save()
        assert not os.path.exists(state_dir)
        assert os.path.isfile(tmp_path / "data" / "models" / "sequenceLabelling" / MODEL_NAME / "config.json")

    def test_not_kept_by_a_training_that_is_not_resumable(self, tmp_path):
        _sequence(1).train(X, Y, x_valid=X_VALID, y_valid=Y_VALID)
        assert not os.path.exists(_state_dir(tmp_path))

    def test_in_the_log_directory_when_there_is_one(self, tmp_path):
        _train(_sequence(1, log_dir=str(tmp_path / "logs")))
        assert os.path.isfile(os.path.join(training_state_dir(str(tmp_path / "logs"), MODEL_NAME), "training_state.pt"))

    def test_of_a_training_on_other_data_is_refused(self, tmp_path):
        _train(_sequence(1))
        with pytest.raises(TrainingStateMismatchError, match="other data"):
            _train(_sequence(2), x_valid=X_VALID[:1], y_valid=Y_VALID[:1])

    def test_of_a_training_with_another_architecture_is_refused(self, tmp_path):
        _train(_sequence(1))
        with pytest.raises(TrainingStateMismatchError, match="architecture"):
            _train(_sequence(2, architecture="BidGRU_CRF"))

    def test_of_another_version_is_refused(self, tmp_path):
        _train(_sequence(1))
        state = TrainingState(_state_dir(tmp_path)).load()
        torch.save(dict(state, version=0), os.path.join(_state_dir(tmp_path), "training_state.pt"))
        with pytest.raises(TrainingStateMismatchError, match="version"):
            _train(_sequence(2))


class TestDataFingerprint:
    def test_the_same_for_the_same_sets(self):
        assert data_fingerprint(X, Y, X_VALID, Y_VALID) == data_fingerprint(list(X), list(Y), X_VALID, Y_VALID)

    def test_changes_with_the_split(self):
        assert data_fingerprint(X[1:], Y[1:], X_VALID, Y_VALID) != data_fingerprint(X, Y, X_VALID, Y_VALID)
        # a sequence moved from one set to the other
        assert data_fingerprint(X[:3], Y[:3], X[3:], Y[3:]) != data_fingerprint(X[:2], Y[:2], X[2:], Y[2:])

    def test_tells_a_missing_set_from_an_empty_one(self):
        assert data_fingerprint(X, Y, None, None) != data_fingerprint(X, Y, [], [])


class TestModelCheckpoint:
    def test_leaves_no_temporary_file(self, tmp_path):
        path = str(tmp_path / "best.pt")
        ModelCheckpoint(path)(torch.nn.Linear(2, 2), 0.5)
        assert os.listdir(tmp_path) == ["best.pt"]


class TestCommandLine:
    @staticmethod
    def _run(arguments, monkeypatch):
        path = import_module("delft.applications.grobidTagger").__file__
        monkeypatch.setattr(sys, "argv", [path, "date", *arguments, "--architecture", "BidLSTM_CRF"])
        with pytest.raises(SystemExit) as exited:
            runpy.run_path(path, run_name="__main__")
        return exited.value.code

    def test_needs_a_seed(self, monkeypatch, capsys):
        assert self._run(["train", "--resume"], monkeypatch) == 2
        assert "--resume needs --seed" in capsys.readouterr().err

    def test_not_for_n_fold_training(self, monkeypatch, capsys):
        assert self._run(["train_eval", "--resume", "--seed", "1", "--fold-count", "3"], monkeypatch) == 2
        assert "n-fold" in capsys.readouterr().err

    def test_only_for_a_training(self, monkeypatch, capsys):
        assert self._run(["eval", "--resume", "--seed", "1"], monkeypatch) == 2
        assert "applies to a training" in capsys.readouterr().err
