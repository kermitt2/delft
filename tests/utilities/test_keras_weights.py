"""
The models of DeLFT 0.x read by DeLFT 1.x.

The fixtures under ``keras_fixtures`` are models built and saved by DeLFT 0.4.7 itself, one per
architecture, with small layers and random weights, each with some inputs and what Keras
computed from them (see ``keras_fixtures/generate.py``). Read by PyTorch, the same weights must
give the same outputs.
"""

import json
import os
import shutil
import sys

import numpy as np
import pytest
import torch

h5py = pytest.importorskip("h5py")

from delft.sequenceLabelling.config import ModelConfig as SequenceConfig  # noqa: E402
from delft.sequenceLabelling.models import MODEL_REGISTRY as SEQUENCE_MODELS  # noqa: E402
from delft.sequenceLabelling.models import get_model  # noqa: E402
from delft.sequenceLabelling.wrapper import Sequence  # noqa: E402
from delft.textClassification.config import ModelConfig as ClassifierConfig  # noqa: E402
from delft.textClassification.config import TrainingConfig  # noqa: E402
from delft.textClassification.models import MODEL_REGISTRY as CLASSIFIER_MODELS  # noqa: E402
from delft.textClassification.models import getModel  # noqa: E402
from delft.textClassification.wrapper import Classifier  # noqa: E402
from delft.utilities.convert_tensorflow_model import convert_model, main  # noqa: E402
from delft.utilities.keras_weights import (  # noqa: E402
    KERAS_LAYERS,
    UNSUPPORTED_ARCHITECTURES,
    KerasWeight,
    KerasWeightsError,
    keras_state_dict,
    load_keras_weights,
    prepare_config,
    read_keras_weights,
    transformer_parameter_name,
)
from delft.utilities.weights import is_tensorflow_model, load_weights  # noqa: E402

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keras_fixtures")
WEIGHT_FILE = "model_weights.hdf5"

# the names of the inputs: those of Keras in the fixtures, those the PyTorch models read
INPUT_NAMES = {
    "input_token": "input_ids",
    "input_token_type": "token_type_ids",
    "input_attention_mask": "attention_mask",
}

SEQUENCE_ARCHITECTURES = sorted(os.listdir(os.path.join(FIXTURES, "sequenceLabelling")))
CLASSIFIER_ARCHITECTURES = sorted(os.listdir(os.path.join(FIXTURES, "textClassification")))
# the sequence labelling architectures DeLFT 0.x did not have, of which there is no Keras model to read
SEQUENCE_ARCHITECTURES_SINCE_DELFT_1 = {"CustomBidLSTM_CRF_FEATURES"}


def sequence_fixture(architecture):
    """The model of 0.4.7 of ``architecture`` read by PyTorch, its inputs and the outputs of Keras."""
    directory = os.path.join(FIXTURES, "sequenceLabelling", architecture)
    data = np.load(os.path.join(directory, "io.npz"))
    config = SequenceConfig.load(os.path.join(directory, "config.json"))
    model = get_model(config, int(data["ntags"]), load_pretrained_weights=False, local_path=directory)
    load_keras_weights(model, os.path.join(directory, WEIGHT_FILE))
    model.eval()

    inputs = {}
    for name in data.files:
        if name.startswith("input_"):
            key = name[len("input_") :]
            values = torch.from_numpy(data[name])
            inputs[INPUT_NAMES.get(key, key)] = values.long() if values.dtype == torch.int32 else values
    outputs = {name[len("output_") :]: data[name] for name in data.files if name.startswith("output_")}
    return model, inputs, outputs


def lengths(inputs):
    """The number of positions of each sequence of the batch that are no padding."""
    if "attention_mask" in inputs:
        return inputs["attention_mask"].sum(dim=1).tolist()
    return (inputs["char_input"] != 0).any(dim=-1).sum(dim=1).tolist()


# DeLFT 0.4.x did not mask the padding in every architecture: a sequence then got other scores
# next to a longer one than alone in its batch. DeLFT 1.x masks it in these, and gives a
# sequence what 0.4.x gave it alone, whatever the batch.
MASKED_BY_DELFT_1_ONLY = {"BidLSTM_CNN", "BidLSTM_CNN_CRF"}
# Their CRF decoded the padding with the sequence, which 1.x does not: the labels are those
# of 0.4.x for a sequence alone in its batch. These models also run an LSTM over the padding,
# in 0.4.x and in 1.x: only a sequence without padding has the same labels.
CRF_OVER_THE_PADDING = {"BERT_CRF", "BERT_CRF_FEATURES"}
LSTM_OVER_THE_PADDING = {"BERT_CRF_FEATURES"}


class TestSequenceLabellingModels:
    def test_every_architecture_of_delft_1_has_a_fixture(self):
        assert set(SEQUENCE_ARCHITECTURES) == set(SEQUENCE_MODELS) - SEQUENCE_ARCHITECTURES_SINCE_DELFT_1

    @pytest.mark.parametrize("architecture", SEQUENCE_ARCHITECTURES)
    def test_scores_are_those_of_keras(self, architecture):
        model, inputs, expected = sequence_fixture(architecture)
        with torch.no_grad():
            scores = model(inputs)["logits"]
        name = "logits"
        if "probabilities" in expected:
            scores, name = torch.softmax(scores, dim=-1), "probabilities"

        for row, size in enumerate(lengths(inputs)):
            if architecture in MASKED_BY_DELFT_1_ONLY:
                reference = expected[f"alone{row}_{name}"][0]
            else:
                reference = expected[name][row]
            np.testing.assert_allclose(scores[row, :size].numpy(), reference[:size], atol=1e-5)

    @pytest.mark.parametrize("architecture", [name for name in SEQUENCE_ARCHITECTURES if SEQUENCE_MODELS[name].use_crf])
    def test_labels_are_those_of_keras(self, architecture):
        model, inputs, expected = sequence_fixture(architecture)

        decoded = model.decode(inputs)

        for row, size in enumerate(lengths(inputs)):
            if architecture in LSTM_OVER_THE_PADDING and size < inputs["input_ids"].shape[1]:
                continue
            if architecture in MASKED_BY_DELFT_1_ONLY | CRF_OVER_THE_PADDING:
                reference = expected[f"alone{row}_decoded"][0]
            else:
                reference = expected["decoded"][row]
            assert list(decoded[row][:size]) == list(reference[:size])

    @pytest.mark.parametrize("architecture", SEQUENCE_ARCHITECTURES)
    def test_a_sequence_without_padding_is_scored_as_by_keras(self, architecture):
        """Whatever the architecture does of the padding, in 0.4.x and in 1.x."""
        model, inputs, expected = sequence_fixture(architecture)
        with torch.no_grad():
            scores = model(inputs)["logits"]
        name = "logits"
        if "probabilities" in expected:
            scores, name = torch.softmax(scores, dim=-1), "probabilities"

        np.testing.assert_allclose(scores[0].numpy(), expected[name][0], atol=1e-5)
        np.testing.assert_allclose(scores[0].numpy(), expected[f"alone0_{name}"][0], atol=1e-5)


def classifier_fixture(architecture):
    directory = os.path.join(FIXTURES, "textClassification", architecture)
    data = np.load(os.path.join(directory, "io.npz"))
    config = ClassifierConfig.load(os.path.join(directory, "config.json"))
    prepare_config(config)
    model = getModel(config, TrainingConfig(learning_rate=0.001), load_pretrained_weights=False, local_path=directory)
    load_keras_weights(model, os.path.join(directory, WEIGHT_FILE))
    model.eval()
    return model, data["input"], data["output_probabilities"]


class TestTextClassifiers:
    def test_every_architecture_of_delft_1_has_a_fixture_or_is_refused(self):
        assert set(CLASSIFIER_ARCHITECTURES) | set(UNSUPPORTED_ARCHITECTURES) >= set(CLASSIFIER_MODELS)

    @pytest.mark.parametrize("architecture", [name for name in CLASSIFIER_ARCHITECTURES if name != "bert"])
    def test_probabilities_are_those_of_keras(self, architecture):
        model, inputs, expected = classifier_fixture(architecture)

        probabilities = model.predict(torch.from_numpy(inputs)).numpy()

        np.testing.assert_allclose(probabilities, expected, atol=1e-5)

    def test_probabilities_of_the_transformer_are_those_of_keras(self):
        """Its head is the one of 0.x: the pooled output, the padding attended, a softmax."""
        model, inputs, expected = classifier_fixture("bert")
        input_ids = torch.from_numpy(inputs).long()

        probabilities = model.predict({"input_ids": input_ids, "attention_mask": (input_ids != 0).long()}).numpy()

        assert model.tensorflow_head
        np.testing.assert_allclose(probabilities, expected, atol=1e-5)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)

    def test_a_transformer_of_delft_1_keeps_its_own_head(self):
        directory = os.path.join(FIXTURES, "textClassification", "bert")
        config = ClassifierConfig.load(os.path.join(directory, "config.json"))
        model = getModel(
            config, TrainingConfig(learning_rate=0.001), load_pretrained_weights=False, local_path=directory
        )
        assert not model.tensorflow_head
        np.testing.assert_allclose(model.probabilities(torch.zeros(1, 3)).numpy(), 0.5)


def write_keras_weights(path, layers, keras_version="2.17.0", group=None):
    """A Keras weights file holding ``layers``, a list of (layer, [(name of a tensor, its values)])."""
    with h5py.File(path, "w") as file:
        root = file.create_group(group) if group else file
        root.attrs["keras_version"] = keras_version
        root.attrs["backend"] = "tensorflow"
        root.attrs["layer_names"] = [layer.encode() for layer, _ in layers]
        for layer, tensors in layers:
            layer_group = root.create_group(layer)
            layer_group.attrs["weight_names"] = [name.encode() for name, _ in tensors]
            for name, values in tensors:
                layer_group[name] = values


def dense(name, inputs, outputs, value=0.0):
    return (
        name,
        [
            (f"{name}/kernel:0", np.full((inputs, outputs), value, dtype="float32")),
            (f"{name}/bias:0", np.full((outputs,), value, dtype="float32")),
        ],
    )


class Projection(torch.nn.Module):
    """A model of one dense layer, named as an architecture of DeLFT to be read."""

    def __init__(self):
        super().__init__()
        self.classifier = torch.nn.Linear(3, 2)


class TestReadingKerasWeights:
    def test_tensors_come_in_the_order_keras_saved_them(self, tmp_path):
        """Which is neither the one of their names nor the one HDF5 lists them in."""
        path = str(tmp_path / WEIGHT_FILE)
        write_keras_weights(path, [dense("dense_2", 3, 2), dense("dense_10", 2, 2), ("dropout", [])])

        weights = read_keras_weights(path)

        assert [(weight.layer, weight.name) for weight in weights] == [
            ("dense_2", "dense_2/kernel:0"),
            ("dense_2", "dense_2/bias:0"),
            ("dense_10", "dense_10/kernel:0"),
            ("dense_10", "dense_10/bias:0"),
        ]
        assert weights[0].values.shape == (3, 2)

    def test_a_whole_keras_model_is_read_too(self, tmp_path):
        """software_use_gru of 0.4.x was saved with its optimizer, its weights in a group of their own."""
        path = str(tmp_path / WEIGHT_FILE)
        write_keras_weights(path, [dense("dense", 3, 2)], group="model_weights")

        assert [weight.name for weight in read_keras_weights(path)] == ["dense/kernel:0", "dense/bias:0"]

    def test_a_file_that_is_no_keras_weights_file_is_refused(self, tmp_path):
        path = str(tmp_path / WEIGHT_FILE)
        with h5py.File(path, "w") as file:
            file["some/dataset"] = np.zeros(3)

        with pytest.raises(KerasWeightsError, match="not a Keras weights file"):
            read_keras_weights(path)

    def test_without_h5py_the_error_names_what_to_install(self, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "h5py", None)

        with pytest.raises(ImportError, match=r"delft\[tensorflow-models\]"):
            read_keras_weights(str(tmp_path / WEIGHT_FILE))

    def test_transformer_names(self):
        assert transformer_parameter_name("bert/encoder/layer_._0/output/dense/kernel:0") == (
            "bert.encoder.layer.0.output.dense.weight",
            True,
        )
        assert transformer_parameter_name("bert/embeddings/word_embeddings/weight:0") == (
            "bert.embeddings.word_embeddings.weight",
            False,
        )
        assert transformer_parameter_name("bert/embeddings/position_embeddings/embeddings:0") == (
            "bert.embeddings.position_embeddings.weight",
            False,
        )
        assert transformer_parameter_name("bert/embeddings/LayerNorm/gamma:0")[0] == "bert.embeddings.LayerNorm.weight"
        assert transformer_parameter_name("bert/embeddings/LayerNorm/beta:0")[0] == "bert.embeddings.LayerNorm.bias"


class TestKerasStateDict:
    @pytest.fixture
    def model(self, monkeypatch):
        monkeypatch.setitem(KERAS_LAYERS, "Projection", KERAS_LAYERS["BidLSTM"][-1:])
        return Projection()

    def weights(self, tmp_path, layers):
        path = str(tmp_path / WEIGHT_FILE)
        write_keras_weights(path, layers)
        return read_keras_weights(path)

    def test_a_dense_layer_is_transposed(self, tmp_path, model):
        kernel = np.arange(6, dtype="float32").reshape(3, 2)
        weights = self.weights(tmp_path, [("dense", [("dense/kernel:0", kernel), ("dense/bias:0", np.ones(2))])])

        state = keras_state_dict(model, weights)

        assert torch.equal(state["classifier.weight"], torch.from_numpy(kernel.T))
        assert state["classifier.bias"].dtype == torch.float32

    def test_tensors_the_model_has_no_use_for_are_refused(self, tmp_path, model):
        weights = self.weights(tmp_path, [dense("dense", 3, 2), dense("dense_1", 2, 2)])

        with pytest.raises(KerasWeightsError, match=r"no use for.*dense_1/kernel:0"):
            keras_state_dict(model, weights)

    def test_missing_tensors_are_refused(self, tmp_path, model):
        weights = self.weights(tmp_path, [("dropout", [])])

        with pytest.raises(KerasWeightsError, match="classifier"):
            keras_state_dict(model, weights)

    def test_tensors_of_another_kind_of_layer_are_refused(self, tmp_path, model):
        weights = self.weights(tmp_path, [("embedding", [("embedding/embeddings:0", np.zeros((3, 2)))])])

        with pytest.raises(KerasWeightsError, match=r"classifier.*\['kernel', 'bias'\]"):
            keras_state_dict(model, weights)

    def test_tensors_of_another_size_are_refused(self, tmp_path, model):
        """The model built from the configuration is not the one that was trained."""
        weights = self.weights(tmp_path, [dense("dense", 300, 2)])

        with pytest.raises(KerasWeightsError, match=r"\(2, 300\) for classifier.weight.*expects \(2, 3\)"):
            keras_state_dict(model, weights)

    def test_an_architecture_delft_0_did_not_have_is_refused(self, tmp_path):
        with pytest.raises(KerasWeightsError, match="no architecture Projection"):
            keras_state_dict(Projection(), [])

    @pytest.mark.parametrize("architecture", sorted(UNSUPPORTED_ARCHITECTURES))
    def test_architectures_that_cannot_be_read_are_refused(self, architecture):
        config = SequenceConfig(architecture=architecture)

        with pytest.raises(KerasWeightsError, match=f"{architecture} of DeLFT 0.x cannot be read"):
            prepare_config(config)

    def test_a_model_reading_elmo_is_refused(self):
        config = SequenceConfig(model_name="ner-with_ELMo")
        config.use_ELMo = True

        with pytest.raises(KerasWeightsError, match="ELMo"):
            prepare_config(config)

    def test_a_gru_trained_without_reset_after_is_refused(self, tmp_path, monkeypatch):
        """Keras before TensorFlow 2 applied the reset gate before the recurrent kernel: one bias per gate."""

        class Recurrent(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = torch.nn.GRU(3, 2, batch_first=True)

        monkeypatch.setitem(KERAS_LAYERS, "Recurrent", KERAS_LAYERS["cnn"][3:4])
        tensors = [
            ("gru/gru_cell/kernel:0", np.zeros((3, 6))),
            ("gru/gru_cell/recurrent_kernel:0", np.zeros((2, 6))),
            ("gru/gru_cell/bias:0", np.zeros(6)),
        ]

        with pytest.raises(KerasWeightsError, match="reset_after=False"):
            keras_state_dict(Recurrent(), self.weights(tmp_path, [("gru", tensors)]))

    def test_a_transformer_is_found_under_the_name_of_its_class(self, monkeypatch):
        """Keras names its layer after it, with a counter (tf_roberta_model_2), and TensorFlow its tensors after
        the model with a head (roberta/...), which the transformer alone is not."""

        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = torch.nn.ModuleList([torch.nn.Linear(2, 3)])
                self.LayerNorm = torch.nn.LayerNorm(3)

        class WithTransformer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.transformer = torch.nn.Module()
                self.transformer.encoder = Encoder()
                self.classifier = torch.nn.Linear(3, 2)

        monkeypatch.setitem(KERAS_LAYERS, "WithTransformer", KERAS_LAYERS["BERT"])
        kernel = np.arange(6, dtype="float32").reshape(2, 3)
        scope = "tf_roberta_model_2/roberta/encoder"
        weights = [
            KerasWeight("model_4", f"{scope}/layer_._0/kernel:0", kernel),
            KerasWeight("model_4", f"{scope}/layer_._0/bias:0", np.ones(3, dtype="float32")),
            KerasWeight("model_4", f"{scope}/LayerNorm/gamma:0", np.full(3, 2, dtype="float32")),
            KerasWeight("model_4", f"{scope}/LayerNorm/beta:0", np.full(3, 3, dtype="float32")),
            KerasWeight("model_4", "dense_7/kernel:0", np.zeros((3, 2), dtype="float32")),
            KerasWeight("model_4", "dense_7/bias:0", np.zeros(2, dtype="float32")),
        ]

        state = keras_state_dict(WithTransformer(), weights)

        assert torch.equal(state["transformer.encoder.layer.0.weight"], torch.from_numpy(kernel.T))
        assert state["transformer.encoder.LayerNorm.weight"].tolist() == [2, 2, 2]
        assert state["transformer.encoder.LayerNorm.bias"].tolist() == [3, 3, 3]

    def test_a_tensor_the_transformer_has_no_parameter_for_is_refused(self, monkeypatch):
        class WithTransformer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.transformer = torch.nn.Linear(2, 3)
                self.classifier = torch.nn.Linear(3, 2)

        monkeypatch.setitem(KERAS_LAYERS, "WithTransformer", KERAS_LAYERS["BERT"])
        weights = [KerasWeight("tf_bert_model", "tf_bert_model/bert/pooler/dense/kernel:0", np.zeros((2, 3)))]

        with pytest.raises(KerasWeightsError, match=r"no parameter for \['bert.pooler.dense.weight'\]"):
            keras_state_dict(WithTransformer(), weights)

    def test_the_bias_of_an_lstm_is_the_input_one(self):
        """Keras has one bias where PyTorch adds two: the other one is zero."""
        directory = os.path.join(FIXTURES, "textClassification", "lstm")
        model, _, _ = classifier_fixture("lstm")
        bias = next(w.values for w in read_keras_weights(os.path.join(directory, WEIGHT_FILE)) if "bias" in w.name)

        assert torch.equal(model.lstm.bias_ih_l0, torch.from_numpy(bias))
        assert not model.lstm.bias_hh_l0.any()

    def test_the_embedding_of_the_padding_is_read(self):
        """Keras trained it in the layers that did not mask it."""
        model, _, _ = sequence_fixture("BidLSTM_ChainCRF")

        assert model.char_encoder.char_embeddings.weight[0].abs().sum() > 0


class FakeEmbeddings:
    """Word vectors of the size of those of the fixtures, that need no download."""

    embed_size = 6

    def __init__(self, *args, **kwargs):
        pass

    def get_word_vector(self, word):
        return np.random.RandomState(sum(word.encode())).randn(self.embed_size).astype("float32")


# of the vocabularies of the fixtures
TAGS = ["B-a", "I-a", "B-b", "O"]
WORDS = ["abc", "de", "fgh", "ij"]


def model_of_delft_0(tmp_path, kind, model, name="model", **settings):
    """
    A copy of the model ``model`` of the fixtures, the directory of a model as DeLFT 0.x left
    it, with ``settings`` changed in its configuration.
    """
    directory = tmp_path / name
    shutil.copytree(os.path.join(FIXTURES, kind, model), directory)
    os.remove(directory / "io.npz")
    with open(directory / "config.json") as file:
        config = json.load(file)
    config.update(model_name=name, **settings)
    with open(directory / "config.json", "w") as file:
        json.dump(config, file)
    return directory


def same_state(first, second):
    first, second = first.state_dict(), second.state_dict()
    return first.keys() == second.keys() and all(torch.equal(first[name], second[name]) for name in first)


class TestSequenceWrapper:
    @pytest.fixture(autouse=True)
    def embeddings(self, monkeypatch):
        monkeypatch.setattr("delft.sequenceLabelling.wrapper.Embeddings", FakeEmbeddings)

    def load(self, tmp_path, name="model"):
        sequence = Sequence(name, device="cpu")
        sequence.load(str(tmp_path))
        return sequence

    @pytest.mark.parametrize("architecture", ["BidLSTM_CRF", "BidLSTM_ChainCRF"])
    def test_a_model_of_delft_0_is_loaded_and_tags(self, tmp_path, architecture):
        model_of_delft_0(tmp_path, "sequenceLabelling", architecture, embeddings_name="fake")

        sequence = self.load(tmp_path)

        expected, _, _ = sequence_fixture(architecture)
        assert same_state(sequence.model, expected)
        (tagged,) = sequence.tag([WORDS], "raw")
        assert [word for word, _ in tagged] == WORDS
        assert {label for _, label in tagged} <= set(TAGS) | {"<PAD>"}

    def test_a_model_with_a_transformer_is_loaded_with_its_tokenizer(self, tmp_path):
        model_of_delft_0(tmp_path, "sequenceLabelling", "BERT_CRF")

        sequence = self.load(tmp_path)

        expected, _, _ = sequence_fixture("BERT_CRF")
        assert same_state(sequence.model, expected)
        (tagged,) = sequence.tag([["w1", "w2", "w3"]], "raw")
        assert [word for word, _ in tagged] == ["w1", "w2", "w3"]

    def test_saved_again_it_is_a_model_of_delft_1(self, tmp_path):
        model_of_delft_0(tmp_path, "sequenceLabelling", "BidLSTM_CRF", embeddings_name="fake")
        sequence = self.load(tmp_path)

        sequence.save(str(tmp_path / "saved"))

        assert (tmp_path / "saved" / "model" / "model.safetensors").is_file()
        saved = self.load(tmp_path / "saved")
        assert same_state(saved.model, sequence.model)
        assert saved.tag([WORDS], "raw") == sequence.tag([WORDS], "raw")

    def test_an_architecture_delft_1_does_not_have_is_refused(self, tmp_path):
        model_of_delft_0(tmp_path, "sequenceLabelling", "BERT_CRF", **{"architecture": "BERT_CRF_CHAR"})

        with pytest.raises(ValueError, match="BERT_CRF_CHAR of DeLFT 0.x cannot be read"):
            self.load(tmp_path)


class TestClassifierWrapper:
    @pytest.fixture(autouse=True)
    def embeddings(self, monkeypatch):
        monkeypatch.setattr("delft.textClassification.wrapper.Embeddings", FakeEmbeddings)

    def load(self, tmp_path, name="model"):
        classifier = Classifier(name, device="cpu", nb_workers=0)
        classifier.load(str(tmp_path))
        return classifier

    def test_a_model_of_delft_0_is_loaded_and_classifies(self, tmp_path):
        model_of_delft_0(tmp_path, "textClassification", "gru", embeddings_name="fake")

        classifier = self.load(tmp_path)

        expected, _, _ = classifier_fixture("gru")
        assert same_state(classifier.model, expected)
        assert np.asarray(classifier.predict(["abc de", "fgh"], output_format="default")).shape == (2, 3)

    def test_the_json_has_the_score_of_every_class_as_delft_0_wrote_it(self, tmp_path):
        model_of_delft_0(tmp_path, "textClassification", "gru", embeddings_name="fake")
        classifier = self.load(tmp_path)
        texts = ["abc de", "fgh"]

        scores = np.asarray(classifier.predict(texts, output_format="default"))
        result = classifier.predict(texts, output_format="json")

        classes = classifier.model_config.list_classes
        assert len(classes) == 3
        for classification, row in zip(result["classifications"], scores):
            assert [classification[name] for name in classes] == pytest.approx(row.tolist())

    def test_the_models_of_the_folds_are_loaded(self, tmp_path):
        directory = model_of_delft_0(tmp_path, "textClassification", "gru", embeddings_name="fake", fold_number=2)
        for fold in range(2):
            shutil.copy(directory / WEIGHT_FILE, directory / f"model{fold}_weights.hdf5")
        os.remove(directory / WEIGHT_FILE)

        classifier = self.load(tmp_path)

        expected, _, _ = classifier_fixture("gru")
        assert len(classifier.models) == 2
        assert all(same_state(model, expected) for model in classifier.models)

    def test_a_transformer_keeps_the_head_of_delft_0_when_saved_again(self, tmp_path):
        model_of_delft_0(tmp_path, "textClassification", "bert")
        classifier = self.load(tmp_path)
        assert classifier.model.tensorflow_head
        texts = ["w1 w2 w3", "w4"]
        probabilities = np.asarray(classifier.predict(texts, output_format="default"))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)

        classifier.save(str(tmp_path / "saved"))

        saved = self.load(tmp_path / "saved")
        assert saved.model.tensorflow_head
        np.testing.assert_allclose(np.asarray(saved.predict(texts, output_format="default")), probabilities, atol=1e-6)

    def test_the_architecture_whose_keras_model_was_another_one_is_refused(self, tmp_path):
        model_of_delft_0(tmp_path, "textClassification", "gru", **{"architecture": "dpcnn"})

        with pytest.raises(ValueError, match="dpcnn of DeLFT 0.x cannot be read"):
            self.load(tmp_path)


class TestConversion:
    def test_a_sequence_labelling_model_is_converted(self, tmp_path):
        source = model_of_delft_0(tmp_path, "sequenceLabelling", "BidLSTM_CRF_FEATURES")

        written = convert_model(str(source), str(tmp_path / "converted"))

        assert written == ["model.safetensors"]
        assert sorted(os.listdir(tmp_path / "converted")) == ["config.json", "model.safetensors", "preprocessor.json"]
        expected, _, _ = sequence_fixture("BidLSTM_CRF_FEATURES")
        config = SequenceConfig.load(str(tmp_path / "converted" / "config.json"))
        converted = get_model(config, 5, load_pretrained_weights=False)
        load_weights(converted, str(tmp_path / "converted" / "model.safetensors"))
        assert same_state(converted, expected)

    def test_a_model_with_a_transformer_keeps_its_configuration_and_tokenizer(self, tmp_path):
        source = model_of_delft_0(tmp_path, "sequenceLabelling", "BERT")

        convert_model(str(source), str(tmp_path / "converted"))

        assert (tmp_path / "converted" / "transformer-config.json").is_file()
        assert (tmp_path / "converted" / "transformer-tokenizer" / "vocab.txt").is_file()
        assert not is_tensorflow_model(str(tmp_path / "converted"))

    def test_in_its_directory_the_keras_weights_are_kept(self, tmp_path):
        source = model_of_delft_0(tmp_path, "textClassification", "gru")

        convert_model(str(source))

        assert (source / WEIGHT_FILE).is_file() and (source / "model.safetensors").is_file()
        assert not is_tensorflow_model(str(source))

    def test_a_text_classifier_with_folds_is_converted(self, tmp_path):
        source = model_of_delft_0(tmp_path, "textClassification", "gru", fold_number=2)
        for fold in range(2):
            shutil.copy(source / WEIGHT_FILE, source / f"model{fold}_weights.hdf5")
        os.remove(source / WEIGHT_FILE)

        written = convert_model(str(source), str(tmp_path / "converted"))

        assert written == ["model_fold0.safetensors", "model_fold1.safetensors"]
        assert all((tmp_path / "converted" / name).is_file() for name in written)

    def test_the_head_of_a_transformer_classifier_is_recorded(self, tmp_path):
        source = model_of_delft_0(tmp_path, "textClassification", "bert")

        convert_model(str(source), str(tmp_path / "converted"))

        assert ClassifierConfig.load(str(tmp_path / "converted" / "config.json")).tensorflow_head

    def test_a_model_of_delft_1_is_not_converted(self, tmp_path):
        source = model_of_delft_0(tmp_path, "textClassification", "gru")
        convert_model(str(source))

        with pytest.raises(ValueError, match="nothing to convert"):
            convert_model(str(source))

    def test_command_line(self, tmp_path, capsys):
        source = model_of_delft_0(tmp_path, "textClassification", "gru")

        main(["--input", str(source), "--output", str(tmp_path / "converted")])

        assert (tmp_path / "converted" / "model.safetensors").is_file()
        assert "model.safetensors written" in capsys.readouterr().out
