"""
Weight files of the models, in one of three formats told apart by the file extension:

- safetensors (``model.safetensors``), the format written by default. It holds tensors
  and nothing else;
- a pickled torch state dict (``model_weights.pt``, ``model_weights.pth`` for text
  classification), the format DeLFT wrote up to 1.1.0. Unpickling a file runs whatever
  code it contains, which is why the Hugging Face Hub flags such weights as unsafe;
- the HDF5 of Keras (``model_weights.hdf5``), the format of DeLFT 0.x, which trained with
  TensorFlow. It is read, see ``delft.utilities.keras_weights``, and never written.
"""

import os
import re

import torch

from delft.utilities.keras_weights import is_keras_weights, load_keras_weights

SAFETENSORS_WEIGHT_FILE_NAME = "model.safetensors"
SAFETENSORS_EXTENSION = ".safetensors"

# The loss of a model is an attribute of it (``loss_fn``), so what it holds comes with the
# state of the model. A text classifier trained with class weights keeps them in its loss
# (``loss_fn.weight``): they were saved with the model, which then could not be loaded
# again, the model built to receive the weights having a loss without any. They are
# training settings, given again by the training configuration, and no part of the model.
LOSS_PREFIX = "loss_fn."

# the names the wrappers give to the weights of a model
WEIGHT_FILE_NAMES = (SAFETENSORS_WEIGHT_FILE_NAME, "model_weights.pt", "model_weights.pth")
PICKLED_WEIGHTS_EXTENSIONS = (".pt", ".pth")
# the weights of the models of DeLFT 0.x, which used TensorFlow
TENSORFLOW_WEIGHT_FILE_NAME = "model_weights.hdf5"
# those of the model of a fold of a text classifier of DeLFT 0.x
TENSORFLOW_FOLD_WEIGHT_FILE_NAME = "model{fold}_weights.hdf5"

# the weights of the model of a fold, of a text classifier trained over several folds
FOLD_WEIGHT_FILE_PATTERN = re.compile(r"(?P<stem>.+)_fold(?P<fold>\d+)(?P<extension>\.[A-Za-z]+)")


def is_safetensors(path):
    return str(path).endswith(SAFETENSORS_EXTENSION)


def is_loss_tensor(name):
    """Whether a tensor of a state dict belongs to the loss of the model rather than to the model."""
    return name.startswith(LOSS_PREFIX)


def save_weights(model, path):
    """Save the weights of ``model`` in the format the extension of ``path`` tells."""
    # without the tensors of its loss: see LOSS_PREFIX
    state = {name: tensor for name, tensor in model.state_dict().items() if not is_loss_tensor(name)}
    if is_safetensors(path):
        from safetensors.torch import save_file

        # Every tensor is written from a storage of its own. safetensors refuses tensors
        # that share a storage unless one of them covers it whole, and on a GPU cuDNN
        # flattens all the weights of an LSTM into one buffer that none of them covers:
        # save_model raised on every model trained there, after the training. Tied
        # parameters (embeddings shared with an output layer) are written twice and load
        # back into the same tensor.
        # The copy is also made contiguous, which safetensors requires and its save_model
        # did: the weights of some transformers are not as they come from the Hub
        # (SciBERT, converted from TensorFlow, holds transposed ones), and such a model
        # could not be saved after its training.
        state = {
            name: tensor.detach().clone(memory_format=torch.contiguous_format).cpu() for name, tensor in state.items()
        }
        save_file(state, str(path), metadata={"format": "pt"})
    else:
        torch.save(state, path)


def fold_weight_file(weight_file, fold_id):
    """The name of the weights of the model of fold ``fold_id``: model.safetensors gives model_fold0.safetensors."""
    stem, extension = os.path.splitext(weight_file)
    return f"{stem}_fold{fold_id}{extension}"


def remove_other_weights(model_path, weight_file):
    """
    Remove from the directory ``model_path`` the weights the wrappers saved under another
    name than ``weight_file``, which was just written. Saving a model again in another
    format would otherwise leave the weights of the previous training next to the new
    ones, for whatever reads that file to load without a complaint.
    """
    for name in WEIGHT_FILE_NAMES:
        path = os.path.join(model_path, name)
        if name != weight_file and os.path.isfile(path):
            os.remove(path)


def load_weights(model, path, device=None):
    """Load into ``model`` the weights saved at ``path`` by ``save_weights``, or by DeLFT 0.x."""
    if is_keras_weights(path):
        load_keras_weights(model, path, device=device)
        return
    if is_safetensors(path):
        from safetensors.torch import load_file

        # not load_model: it refuses a tied parameter written under both its names, as
        # save_weights does, and inspects the shared storages of the model, which raises
        # on an LSTM flattened by cuDNN
        state = load_file(str(path), device="cpu" if device is None else str(device))
    else:
        state = torch.load(path, map_location=device)

    # the tensors of a loss are left out, from the files that hold some (see LOSS_PREFIX)
    # and of the model: its loss keeps what it has
    state = {name: tensor for name, tensor in state.items() if not is_loss_tensor(name)}
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [name for name in missing if not is_loss_tensor(name)]
    # a file written by safetensors' save_model holds a tied parameter under one
    # name only: the other names are not missing when their tensor was loaded
    model_state = model.state_dict()
    loaded = {model_state[name].data_ptr() for name in state if name in model_state}
    missing = [name for name in missing if model_state[name].data_ptr() not in loaded]
    if missing or unexpected:
        raise RuntimeError(
            f"Error(s) in loading the weights of {model.__class__.__name__} from {path}:"
            + (f"\n    Missing key(s): {sorted(missing)}" if missing else "")
            + (f"\n    Unexpected key(s): {sorted(unexpected)}" if unexpected else "")
        )


def is_tensorflow_model(model_path):
    """
    Whether the directory ``model_path`` holds a model of DeLFT 0.x, trained with TensorFlow,
    and no weights of DeLFT 1.x: such a model is read from its Keras weights.
    """
    if not os.path.isdir(model_path):
        return False
    names = os.listdir(model_path)
    if any(name.endswith((SAFETENSORS_EXTENSION, *PICKLED_WEIGHTS_EXTENSIONS)) for name in names):
        return False
    return any(is_keras_weights(name) for name in names)


def find_weight_file(model_path, weight_file):
    """
    Path of the weights of the model in the directory ``model_path``: ``weight_file``
    when it is there, else the weights in the other format, so that a model loads the
    same whichever format it was saved or published in. A model of DeLFT 0.x has Keras
    weights only, which are then the ones returned.
    """
    requested = os.path.join(model_path, weight_file)
    if os.path.isfile(requested) or not os.path.isdir(model_path):
        return requested

    if is_safetensors(weight_file):
        # the pickled weights are named differently by each wrapper
        candidates = [name for name in sorted(os.listdir(model_path)) if name.endswith(PICKLED_WEIGHTS_EXTENSIONS)]
    else:
        candidates = [SAFETENSORS_WEIGHT_FILE_NAME]

    for candidate in candidates:
        path = os.path.join(model_path, candidate)
        if os.path.isfile(path):
            return path

    tensorflow = os.path.join(model_path, TENSORFLOW_WEIGHT_FILE_NAME)
    if os.path.isfile(tensorflow):
        return tensorflow
    # let the caller fail on the file it asked for
    return requested


def find_fold_weight_file(model_path, fold_id, weight_file=SAFETENSORS_WEIGHT_FILE_NAME):
    """
    Path of the weights of the model of fold ``fold_id`` in the directory ``model_path``:
    those named after ``weight_file`` when they are there, else those named after
    another name the wrappers give to weights, else pickled weights of that fold under
    any name, else the Keras weights DeLFT 0.x saved for that fold. As
    ``find_weight_file``, for a model trained over several folds.
    """
    requested = os.path.join(model_path, fold_weight_file(weight_file, fold_id))
    if os.path.isfile(requested) or not os.path.isdir(model_path):
        return requested

    candidates = [fold_weight_file(name, fold_id) for name in WEIGHT_FILE_NAMES]
    for name in sorted(os.listdir(model_path)):
        match = FOLD_WEIGHT_FILE_PATTERN.fullmatch(name)
        if match is not None and int(match.group("fold")) == fold_id and name.endswith(PICKLED_WEIGHTS_EXTENSIONS):
            candidates.append(name)
    candidates.append(TENSORFLOW_FOLD_WEIGHT_FILE_NAME.format(fold=fold_id))

    for candidate in candidates:
        path = os.path.join(model_path, candidate)
        if os.path.isfile(path):
            return path

    return requested
