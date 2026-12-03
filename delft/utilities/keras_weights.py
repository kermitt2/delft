"""
The weights of the models of DeLFT 0.x, read into the PyTorch models of DeLFT 1.x.

DeLFT 0.x trained its models with TensorFlow and saved their weights with Keras, in HDF5
(``model_weights.hdf5``). The configuration and the preprocessor of such a model are read as
those of a model of 1.x; this module reads its weights.

The file lists the Keras layers in the order Keras built them, each with its tensors. Keras
names most layers itself (``dense_14``, ``bidirectional_18``), with a counter that depends on
what the process built before, so that the names tell nothing: Keras loads these files by
position, and so does this module. ``KERAS_LAYERS`` gives, for every architecture, the modules
of the PyTorch model in the order Keras saved their counterparts, and each module takes from
the file the tensors a layer of its kind holds. The few layers DeLFT named itself are found by
their name, wherever they are.

Reading HDF5 needs ``h5py``, which DeLFT does not depend on: ``pip install delft[tensorflow-models]``.
"""

import re
from collections import namedtuple

import numpy as np
import torch
import torch.nn as nn

KERAS_WEIGHTS_EXTENSION = ".hdf5"

# a tensor of the file: the Keras layer it belongs to, its name in that layer, its values
KerasWeight = namedtuple("KerasWeight", ["layer", "name", "values"])

# a module of the PyTorch model and, when DeLFT named its Keras counterpart, that name.
# ``inputs`` gives the parts of its input in the order Keras concatenated them, when it is
# another one than that of the PyTorch model (``PYTORCH_INPUTS``).
Layer = namedtuple("Layer", ["module", "keras_name", "inputs"], defaults=[None, None])
# the CRF of tensorflow-addons, which also projected its input on the labels: ``projection``
# is the module doing so in the PyTorch model
Crf = namedtuple("Crf", ["module", "projection"])
# the transformer, a single Keras layer holding all its tensors
Transformer = namedtuple("Transformer", ["module"])

_CHARACTERS = [Layer("char_encoder.char_embeddings"), Layer("char_encoder.bilstm")]
_CHARACTERS_CNN = [Layer("char_encoder.char_embeddings"), Layer("char_encoder.conv")]
_FEATURES = [
    Layer("features_embedding", "features_embedding_td"),
    Layer("features_lstm", "features_embedding_td_2"),
]
_CASING = [Layer("casing_embedding", "casing_embedding")]
# The models reading the casing of the words: Keras concatenated the words, their casing
# and their characters, PyTorch concatenates the words, their characters and their casing.
_CASING_BILSTM = Layer("bilstm", inputs=("word", "casing", "chars"))
PYTORCH_INPUTS = ("word", "chars", "casing")

# by the name of the class of the model, which is the name of its architecture
KERAS_LAYERS = {
    # sequence labelling
    "BidLSTM": _CHARACTERS + [Layer("bilstm"), Layer("classifier")],
    "BidLSTM_CRF": _CHARACTERS + [Layer("bilstm"), Layer("dense"), Crf("crf", "linear")],
    "BidLSTM_ChainCRF": _CHARACTERS + [Layer("bilstm"), Layer("dense1"), Layer("dense2"), Layer("crf")],
    "BidLSTM_CNN": _CHARACTERS_CNN + _CASING + [_CASING_BILSTM, Layer("classifier")],
    "BidLSTM_CNN_CRF": _CHARACTERS_CNN + [Layer("bilstm"), Layer("dense"), Crf("crf", "linear")],
    "BidGRU_CRF": _CHARACTERS + [Layer("bigru1"), Layer("bigru2"), Layer("dense"), Crf("crf", "linear")],
    "BidLSTM_CRF_FEATURES": _FEATURES + _CHARACTERS + [Layer("bilstm"), Layer("dense"), Crf("crf", "dense2")],
    "BidLSTM_ChainCRF_FEATURES": _FEATURES
    + _CHARACTERS
    + [Layer("bilstm"), Layer("dense"), Layer("dense2"), Layer("crf")],
    "BidLSTM_CRF_CASING": _CHARACTERS + _CASING + [_CASING_BILSTM, Layer("dense"), Crf("crf", "linear")],
    "BERT": [Transformer("transformer"), Layer("classifier")],
    "BERT_CRF": [Transformer("transformer"), Crf("crf", "linear")],
    "BERT_ChainCRF": [Transformer("transformer"), Layer("dense"), Layer("crf")],
    "BERT_FEATURES": _FEATURES + [Transformer("transformer"), Layer("bilstm"), Layer("classifier")],
    "BERT_CRF_FEATURES": _FEATURES
    + [Transformer("transformer"), Layer("bilstm"), Layer("dense"), Crf("crf", "dense2")],
    "BERT_ChainCRF_FEATURES": _FEATURES
    + [Transformer("transformer"), Layer("bilstm"), Layer("dense"), Layer("dense2"), Layer("crf")],
    # text classification
    "lstm": [Layer("lstm"), Layer("dense1"), Layer("dense2")],
    "bidLstm_simple": [Layer("bilstm"), Layer("dense1"), Layer("dense2")],
    "cnn": [Layer("conv1"), Layer("conv2"), Layer("conv3"), Layer("gru"), Layer("dense1"), Layer("dense2")],
    "cnn2": [Layer("conv1"), Layer("conv2"), Layer("conv3"), Layer("gru"), Layer("dense1"), Layer("dense2")],
    "cnn3": [Layer("gru"), Layer("conv1"), Layer("conv2"), Layer("conv3"), Layer("dense1"), Layer("dense2")],
    "lstm_cnn": [Layer("lstm"), Layer("conv1"), Layer("conv2"), Layer("dense1"), Layer("dense2")],
    "gru": [Layer("bigru1"), Layer("bigru2"), Layer("dense1"), Layer("dense2")],
    "gru_simple": [Layer("bigru"), Layer("dense1"), Layer("dense2")],
    "gru_lstm": [Layer("bigru"), Layer("bilstm"), Layer("dense1"), Layer("dense2")],
    "bert": [Transformer("transformer"), Layer("classifier")],
}

# the architectures of 0.x that 1.x cannot read, and why
UNSUPPORTED_ARCHITECTURES = {
    "BERT_CRF_CHAR": "DeLFT 1.x has no such architecture",
    "BERT_CRF_CHAR_FEATURES": "DeLFT 1.x has no such architecture",
    "dpcnn": "its Keras model did not use its convolutions, which the model of DeLFT 1.x does",
    # another name of dpcnn in 0.x
    "conv": "its Keras model did not use its convolutions, which the model of DeLFT 1.x does",
}

# the Keras layer of a transformer is named after its class: tf_bert_model, tfxlm_roberta_model_2
TRANSFORMER_LAYER_PATTERN = re.compile(r"tf\w*_model(_\d+)?")
# the tensors of the CRF of tensorflow-addons
CRF_TRANSITIONS, CRF_START, CRF_END = "chain_kernel", "left_boundary", "right_boundary"


class KerasWeightsError(ValueError):
    """Weights of DeLFT 0.x that cannot be read into the model."""


def is_keras_weights(path):
    return str(path).endswith(KERAS_WEIGHTS_EXTENSION)


def check_architecture(architecture):
    """Fails on an architecture of DeLFT 0.x whose models DeLFT 1.x cannot read."""
    if architecture in UNSUPPORTED_ARCHITECTURES:
        raise KerasWeightsError(
            f"a model {architecture} of DeLFT 0.x cannot be read: {UNSUPPORTED_ARCHITECTURES[architecture]}. "
            "Train it again."
        )


def prepare_config(model_config):
    """
    Prepares the configuration of a model of DeLFT 0.x, just read, for the model DeLFT 1.x builds
    from it to compute what the Keras model did. Fails on the models 1.x cannot read.
    """
    if getattr(model_config, "use_ELMo", False):
        raise KerasWeightsError(
            f"the model {model_config.model_name} of DeLFT 0.x reads ELMo embeddings, which DeLFT 1.x "
            "does not have. Train it again, with the contextual embeddings of a transformer."
        )
    check_architecture(model_config.architecture)
    if model_config.architecture == "bert":
        # the text classifier, whose head was another one: see delft.textClassification.models.bert
        model_config.tensorflow_head = True


def _text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def leaf(name):
    """The last part of the name of a Keras tensor: ``kernel`` for ``dense_1/kernel:0``."""
    return name.split("/")[-1].split(":")[0]


def read_keras_weights(path):
    """
    The tensors of the Keras weights file ``path``, in the order Keras saved them, as a list of
    ``KerasWeight``.
    """
    try:
        import h5py
    except ImportError as error:
        raise ImportError(
            f"{path} holds the weights of a model of DeLFT 0.x, in HDF5, which h5py reads: "
            "pip install delft[tensorflow-models]"
        ) from error

    with h5py.File(path, "r") as file:
        # a whole Keras model (model.save) keeps its weights in a group of their own
        root = file["model_weights"] if "layer_names" not in file.attrs and "model_weights" in file else file
        if "layer_names" not in root.attrs:
            raise KerasWeightsError(f"{path} is not a Keras weights file: it lists no layer")
        version = _text(root.attrs.get("keras_version", file.attrs.get("keras_version", "")))
        if version and int(version.split(".")[0]) < 2:
            raise KerasWeightsError(f"{path} was saved by Keras {version}, DeLFT reads the weights of Keras 2")

        weights = []
        for layer in root.attrs["layer_names"]:
            layer = _text(layer)
            group = root[layer]
            for name in group.attrs["weight_names"]:
                name = _text(name)
                weights.append(KerasWeight(layer, name, np.asarray(group[name])))
    return weights


def _remove(weights, belongs):
    """The tensors of ``weights`` that ``belongs`` tells to take, in their order, removed from it."""
    taken = [weight for weight in weights if belongs(weight)]
    weights[:] = [weight for weight in weights if not belongs(weight)]
    return taken


def _take(weights, names, module_path):
    """The first ``len(names)`` tensors of ``weights``, removed from it: they must be named ``names``."""
    found = [leaf(weight.name) for weight in weights[: len(names)]]
    if found != list(names):
        raise KerasWeightsError(
            f"the weights of {module_path} are expected to be {list(names)}, the file holds "
            f"{[weight.name for weight in weights[: len(names)]]} there"
        )
    taken = weights[: len(names)]
    del weights[: len(names)]
    return [weight.values for weight in taken]


def _recurrent(module, weights, module_path):
    """
    The state of an LSTM or a GRU from the kernel, the recurrent kernel and the bias Keras keeps
    for each direction, whose rows and columns are those of PyTorch transposed.
    """
    if module.num_layers != 1:
        raise KerasWeightsError(f"{module_path} has {module.num_layers} layers, those of DeLFT 0.x have one")
    state = {}
    for suffix in ("", "_reverse") if module.bidirectional else ("",):
        kernel, recurrent_kernel, bias = _take(weights, ["kernel", "recurrent_kernel", "bias"], module_path)
        if isinstance(module, nn.GRU):
            if bias.ndim != 2:
                raise KerasWeightsError(
                    f"the GRU {module_path} was trained with reset_after=False, which the GRU of PyTorch cannot do"
                )
            # Keras orders the gates update, reset, new: PyTorch reset, update, new
            units = module.hidden_size
            order = np.concatenate([np.arange(units, 2 * units), np.arange(units), np.arange(2 * units, 3 * units)])
            kernel, recurrent_kernel, bias = kernel[:, order], recurrent_kernel[:, order], bias[:, order]
            input_bias, recurrent_bias = bias[0], bias[1]
        else:
            # the gates are in the same order: input, forget, cell, output. Keras has one
            # bias where PyTorch adds two.
            input_bias, recurrent_bias = bias, np.zeros_like(bias)
        state["weight_ih_l0" + suffix] = kernel.T
        state["weight_hh_l0" + suffix] = recurrent_kernel.T
        state["bias_ih_l0" + suffix] = input_bias
        state["bias_hh_l0" + suffix] = recurrent_bias
    return state


def _reorder_inputs(model, entry, state):
    """
    ``state``, that of a recurrent layer reading the parts ``entry.inputs`` in that order, for
    the layer of ``model``, which reads them in the order ``PYTORCH_INPUTS``.
    """
    width = state["weight_ih_l0"].shape[1]
    sizes = {"chars": model.char_encoder.output_size, "casing": model.casing_embedding.embedding_dim}
    sizes["word"] = width - sizes["chars"] - sizes["casing"]
    starts = dict(zip(entry.inputs, np.cumsum([0] + [sizes[part] for part in entry.inputs])))
    columns = np.concatenate([np.arange(starts[part], starts[part] + sizes[part]) for part in PYTORCH_INPUTS])
    return {name: values[:, columns] if name.startswith("weight_ih") else values for name, values in state.items()}


def _linear(weights, module_path):
    kernel, bias = _take(weights, ["kernel", "bias"], module_path)
    return {"weight": kernel.T, "bias": bias}


def _layer_state(module, weights, module_path):
    """The state of ``module`` from the tensors of its Keras counterpart, taken from the head of ``weights``."""
    if isinstance(module, nn.Embedding):
        # the row of the padding too: Keras trained it where the layer did not mask it
        (embeddings,) = _take(weights, ["embeddings"], module_path)
        return {"weight": embeddings}
    if isinstance(module, (nn.LSTM, nn.GRU)):
        return _recurrent(module, weights, module_path)
    if isinstance(module, nn.Linear):
        return _linear(weights, module_path)
    if isinstance(module, nn.Conv1d):
        kernel, bias = _take(weights, ["kernel", "bias"], module_path)
        # (width, input, filters) under Keras, (filters, input, width) under PyTorch
        return {"weight": kernel.transpose(2, 1, 0), "bias": bias}
    if {"U", "b_start", "b_end"} <= {name for name, _ in module.named_parameters()}:
        # ChainCRF, whose three tensors are those of its port
        transitions, start, end = _take(weights, ["U", "b_start", "b_end"], module_path)
        return {"U": transitions, "b_start": start, "b_end": end}
    raise KerasWeightsError(f"{module_path} is a {type(module).__name__}, which no layer of DeLFT 0.x became")


def _crf_state(model, entry, weights):
    """
    The state of the CRF and of the projection before it, from the Keras layer of the CRF of
    tensorflow-addons, which held both.
    """
    layers = {weight.layer for weight in weights if leaf(weight.name) == CRF_TRANSITIONS}
    if len(layers) != 1:
        raise KerasWeightsError(f"the weights hold {len(layers)} CRF where the model has one")
    layer = layers.pop()
    own = _remove(weights, lambda weight: weight.layer == layer)

    transitions, start, end = _take(own, [CRF_TRANSITIONS, CRF_START, CRF_END], entry.module)
    projection = _linear(own, entry.projection)
    if own:
        raise KerasWeightsError(f"unexpected weights in the CRF: {[weight.name for weight in own]}")

    crf = model.get_submodule(entry.module)
    # the parameters are those of pytorch-crf, held by the CRF of DeLFT
    prefix = entry.module + (".crf." if hasattr(crf, "crf") else ".")
    state = {
        prefix + "transitions": transitions,
        prefix + "start_transitions": start,
        prefix + "end_transitions": end,
    }
    state.update({f"{entry.projection}.{name}": values for name, values in projection.items()})
    return state


def transformer_parameter_name(name):
    """
    The name the transformers library gives in PyTorch to the tensor it names ``name`` in
    TensorFlow, and whether its values are to be transposed:
    ``bert/encoder/layer_._0/output/dense/kernel:0`` is ``bert.encoder.layer.0.output.dense.weight``.
    """
    parts = name.split(":")[0].replace("_._", "/").split("/")
    transpose = parts[-1] == "kernel"
    parts[-1] = {"kernel": "weight", "embeddings": "weight", "gamma": "weight", "beta": "bias"}.get(
        parts[-1], parts[-1]
    )
    return ".".join(parts), transpose


def _transformer_state(model, entry, weights):
    """The state of the transformer from the tensors of its Keras layer."""
    own = _remove(weights, lambda weight: TRANSFORMER_LAYER_PATTERN.fullmatch(weight.name.split("/")[0]))
    if not own:
        raise KerasWeightsError("the weights hold no transformer")

    converted = {}
    for weight in own:
        # without the name of the Keras layer
        name, transpose = transformer_parameter_name(weight.name.split("/", 1)[1])
        converted[name] = weight.values.T if transpose and weight.values.ndim == 2 else weight.values

    transformer = model.get_submodule(entry.module)
    expected = dict(transformer.named_parameters())
    # TensorFlow names the tensors after the model with a head (bert/...), which the
    # transformer alone does not
    for depth in range(3):
        names = {name: name.split(".", depth)[-1] for name in converted}
        if all(short in expected for short in names.values()):
            break
    else:
        unknown = sorted(name for name in converted if name.split(".", 1)[-1] not in expected)
        raise KerasWeightsError(f"the transformer of the model has no parameter for {unknown}")
    return {f"{entry.module}.{names[name]}": values for name, values in converted.items()}


def keras_state_dict(model, weights, source="the weights"):
    """
    The state of ``model`` from ``weights``, the tensors of the Keras model of the same
    architecture, as ``read_keras_weights`` returns them.
    """
    architecture = type(model).__name__
    check_architecture(architecture)
    if architecture not in KERAS_LAYERS:
        raise KerasWeightsError(f"{source}: DeLFT 0.x had no architecture {architecture}")

    weights = list(weights)
    state = {}
    try:
        # first what is found by its name, wherever it is in the file
        in_order = []
        for entry in KERAS_LAYERS[architecture]:
            if isinstance(entry, Crf):
                state.update(_crf_state(model, entry, weights))
            elif isinstance(entry, Transformer):
                state.update(_transformer_state(model, entry, weights))
            elif entry.keras_name is not None:
                own = _remove(weights, lambda weight: weight.name.split("/")[0] == entry.keras_name)
                module_state = _layer_state(model.get_submodule(entry.module), own, entry.module)
                if own:
                    raise KerasWeightsError(f"unexpected weights for {entry.module}: {[weight.name for weight in own]}")
                state.update({f"{entry.module}.{name}": values for name, values in module_state.items()})
            else:
                in_order.append(entry)
        # then the other layers, in the order of the file
        for entry in in_order:
            module_state = _layer_state(model.get_submodule(entry.module), weights, entry.module)
            if entry.inputs is not None:
                module_state = _reorder_inputs(model, entry, module_state)
            state.update({f"{entry.module}.{name}": values for name, values in module_state.items()})
    except KerasWeightsError as error:
        raise KerasWeightsError(f"{source} are not those of a model {architecture} of DeLFT 0.x: {error}") from error
    if weights:
        raise KerasWeightsError(
            f"{source} hold tensors a model {architecture} has no use for: {[weight.name for weight in weights]}"
        )

    expected = model.state_dict()
    parameters = {name for name, _ in model.named_parameters()}
    missing = sorted(name for name in parameters if name not in state and not name.startswith("loss_fn."))
    if missing:
        raise KerasWeightsError(f"{source} hold nothing for {missing} of the model {architecture}")
    tensors = {}
    for name, values in state.items():
        if tuple(values.shape) != tuple(expected[name].shape):
            raise KerasWeightsError(
                f"{source} hold {tuple(values.shape)} for {name}, the model {architecture} built from the "
                f"configuration expects {tuple(expected[name].shape)}"
            )
        tensors[name] = torch.from_numpy(np.ascontiguousarray(values)).to(expected[name].dtype)
    return tensors


def load_keras_weights(model, path, device=None):
    """Load into ``model`` the weights its Keras counterpart saved at ``path`` with DeLFT 0.x."""
    state = keras_state_dict(model, read_keras_weights(path), source=f"the weights of {path}")
    if device is not None:
        state = {name: tensor.to(device) for name, tensor in state.items()}
    # what the file does not hold is no parameter: the buffers of a transformer
    model.load_state_dict(state, strict=False)
