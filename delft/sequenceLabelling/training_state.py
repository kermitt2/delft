"""
The state of a sequence labelling training, kept so that an interrupted training goes on where it was.

A training asked to be resumable writes, in a directory of its own named after the model:

- ``config.json`` and ``preprocessor.json``, once, before its first epoch: the model it builds depends on
  the vocabularies its preprocessor took from the data, and a resumed training has to build the same one;
- ``training_state.pt``, at the end of every epoch: the weights of the model, the states of the optimizer
  and of the learning rate scheduler, the counters of early stopping, the history of the metrics, the
  states of the random number generators and the number of epochs done;
- ``best_weights.pt``, the weights of the best epoch so far, which the training puts back at its end.

Run again with the same arguments, the training finds the directory and goes on from the epoch after the
last one done, with the same optimizer, learning rate and patience, rather than from scratch. The directory
is removed once the trained model is saved: what is left of it after that is a training that did not end.
"""

import hashlib
import os
import random
import shutil
from typing import Any, Dict, Optional

import numpy as np
import torch

TRAINING_STATE_FILE_NAME = "training_state.pt"
BEST_WEIGHTS_FILE_NAME = "best_weights.pt"
CONFIG_FILE_NAME = "config.json"
PROCESSOR_FILE_NAME = "preprocessor.json"

# changed whenever what training_state.pt holds changes in a way an older file cannot be read with
TRAINING_STATE_VERSION = 1


def training_state_dir(directory: str, model_name: str) -> str:
    """The directory of the training state of ``model_name``, in the checkpoint directory ``directory``."""
    return os.path.join(directory or ".", f"{model_name}-training-state")


def data_fingerprint(*sets) -> str:
    """
    A digest of the tokens and labels of the sets of a training, in their order.

    A training resumed on other data would go on with the weights of one split and the validation set of
    another, which nothing would show: the split of a training file is random unless it is seeded. The
    features are left out, the tokens and labels being enough to tell two splits apart.
    """
    digest = hashlib.sha256()
    for sequences in sets:
        if sequences is None:
            digest.update(b"\x00")
            continue
        digest.update(b"\x01%d" % len(sequences))
        for sequence in sequences:
            digest.update("\x1f".join(str(item) for item in sequence).encode("utf-8"))
            digest.update(b"\x1e")
    return digest.hexdigest()


def get_rng_states() -> Dict[str, Any]:
    states = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state_all()
    return states


def set_rng_states(states: Dict[str, Any]):
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    if "cuda" in states and torch.cuda.is_available() and len(states["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(states["cuda"])


class TrainingStateMismatchError(ValueError):
    """The training state found is not one this training can go on from."""


class TrainingState:
    """
    The training state directory of one training.

    Args:
        directory: the directory of the state, see ``training_state_dir``
        fingerprint: the ``data_fingerprint`` of the sets of this training, checked against the one of
            the state it resumes
    """

    def __init__(self, directory: str, fingerprint: Optional[str] = None):
        self.directory = directory
        self.fingerprint = fingerprint

    @property
    def state_path(self) -> str:
        return os.path.join(self.directory, TRAINING_STATE_FILE_NAME)

    @property
    def best_weights_path(self) -> str:
        return os.path.join(self.directory, BEST_WEIGHTS_FILE_NAME)

    @property
    def config_path(self) -> str:
        return os.path.join(self.directory, CONFIG_FILE_NAME)

    @property
    def preprocessor_path(self) -> str:
        return os.path.join(self.directory, PROCESSOR_FILE_NAME)

    def exists(self) -> bool:
        """Whether there is a training to go on from: one that got through an epoch at least."""
        return os.path.isfile(self.state_path)

    def has_model_files(self) -> bool:
        return os.path.isfile(self.config_path) and os.path.isfile(self.preprocessor_path)

    def save_model_files(self, config, preprocessor):
        """Write what the model of the training is built from, before its first epoch."""
        os.makedirs(self.directory, exist_ok=True)
        config.save(self.config_path)
        preprocessor.save(self.preprocessor_path)

    def save(self, state: Dict[str, Any]):
        """
        Write the state at the end of an epoch. It replaces the previous one in one step, so that a
        training killed while writing it leaves the state of the epoch before rather than a broken file.
        """
        os.makedirs(self.directory, exist_ok=True)
        state = dict(state, version=TRAINING_STATE_VERSION, data_fingerprint=self.fingerprint)
        temporary_path = self.state_path + ".tmp"
        torch.save(state, temporary_path)
        os.replace(temporary_path, self.state_path)

    def load(self, map_location=None) -> Dict[str, Any]:
        # not weights_only: the state holds the states of the random number generators, which are not
        # tensors. The file is one this training wrote itself.
        state = torch.load(self.state_path, map_location=map_location, weights_only=False)
        version = state.get("version")
        if version != TRAINING_STATE_VERSION:
            raise TrainingStateMismatchError(
                f"The training state in {self.directory} is of version {version}, which this version of DeLFT "
                f"cannot resume ({TRAINING_STATE_VERSION}): remove the directory to train from scratch"
            )
        saved_fingerprint = state.get("data_fingerprint")
        if self.fingerprint is not None and saved_fingerprint is not None and saved_fingerprint != self.fingerprint:
            raise TrainingStateMismatchError(
                f"The training state in {self.directory} is the one of a training on other data: the training "
                "and validation sets are not the ones it was trained with. A training file is split at random "
                "unless --seed is given, so a training is resumed with the --seed it was started with; remove "
                "the directory to train from scratch"
            )
        return state

    def remove(self):
        shutil.rmtree(self.directory, ignore_errors=True)
