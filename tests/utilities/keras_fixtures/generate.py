"""
Writes the fixtures of ``tests/utilities/test_keras_weights.py``: for every architecture of
DeLFT 0.4.x, a model built by DeLFT 0.4.x itself, with small layers and random weights, saved
as 0.4.x saves it, together with some inputs and what Keras computes from them.

The tests load these models with PyTorch and expect the same outputs, without TensorFlow.

It runs with DeLFT 0.4.7 and its dependencies (TensorFlow 2.17, tf_keras 2.17, tfa-nightly,
transformers 4.48), from anywhere, a checkout of the branch ``master`` being on the path:

    PYTHONPATH=<checkout of master> python tests/utilities/keras_fixtures/generate.py [--output DIR]

The fixtures are committed: this is only run again to add an architecture.
"""

import argparse
import os
import shutil

os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np

SEQUENCE_ARCHITECTURES = [
    "BidLSTM",
    "BidLSTM_CRF",
    "BidLSTM_ChainCRF",
    "BidLSTM_CNN",
    "BidLSTM_CNN_CRF",
    "BidGRU_CRF",
    "BidLSTM_CRF_FEATURES",
    "BidLSTM_ChainCRF_FEATURES",
    "BidLSTM_CRF_CASING",
    "BERT",
    "BERT_FEATURES",
    "BERT_CRF",
    "BERT_ChainCRF",
    "BERT_CRF_FEATURES",
    "BERT_ChainCRF_FEATURES",
]
CLASSIFIER_ARCHITECTURES = [
    "lstm",
    "bidLstm_simple",
    "cnn",
    "cnn2",
    "cnn3",
    "gru_lstm",
    "lstm_cnn",
    "gru",
    "gru_simple",
    "bert",
]

TAGS = ["B-a", "I-a", "B-b", "O"]
NTAGS = len(TAGS) + 1
CHARACTERS = "abcdefghij"
BATCH = 3
LENGTHS = [6, 4, 2]
MAX_CHAR_LENGTH = 7
CHAR_VOCAB_SIZE = len(CHARACTERS) + 2
WORD_EMBEDDING_SIZE = 6
FEATURES_INDICES = [0, 1, 2]
FEATURES_VOCABULARY_SIZE = 4
TRANSFORMER_VOCAB_SIZE = 30
CLASSES = ["a", "b", "c"]
MAXLEN = 12


def write_transformer(directory):
    """A BERT of two small layers, its configuration and its tokenizer saved as DeLFT saves them."""
    from transformers import BertConfig, BertTokenizer

    config = BertConfig(
        vocab_size=TRANSFORMER_VOCAB_SIZE,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=20,
        max_position_embeddings=40,
    )
    config.to_json_file(os.path.join(directory, "transformer-config.json"))
    vocab_file = os.path.join(directory, "vocab.txt")
    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    with open(vocab_file, "w") as out:
        out.write("\n".join(special + ["w%d" % i for i in range(TRANSFORMER_VOCAB_SIZE - len(special))]) + "\n")
    BertTokenizer(vocab_file).save_pretrained(os.path.join(directory, "transformer-tokenizer"))
    os.remove(vocab_file)


def randomize(keras_model, rng):
    """Random values for every weight: the biases and the boundaries of a CRF start at zero."""
    for variable in keras_model.weights:
        variable.assign(rng.normal(0.0, 0.5, size=variable.shape).astype("float32"))


def input_name(tensor):
    """The name of a Keras input: 0.4.x leaves some of its casing and length inputs unnamed."""
    name = tensor.name.split(":")[0]
    if not name.startswith("input_") or name.startswith("input_token") or name == "input_attention_mask":
        return name
    return "length_input" if tensor.shape[-1] == 1 else "casing_input"


def sequence_inputs(architecture, rng):
    """The inputs of a batch of three padded sequences, by the name of the Keras input."""
    length = max(LENGTHS)
    inputs = {}
    if architecture.startswith("BERT"):
        ids = np.zeros((BATCH, length), dtype="int32")
        mask = np.zeros((BATCH, length), dtype="int32")
        for row, size in enumerate(LENGTHS):
            ids[row, :size] = rng.integers(5, TRANSFORMER_VOCAB_SIZE, size=size)
            mask[row, :size] = 1
        inputs["input_token"] = ids
        inputs["input_token_type"] = np.zeros_like(ids)
        inputs["input_attention_mask"] = mask
    else:
        words = np.zeros((BATCH, length, WORD_EMBEDDING_SIZE), dtype="float32")
        chars = np.zeros((BATCH, length, MAX_CHAR_LENGTH), dtype="int32")
        casing = np.zeros((BATCH, length), dtype="int32")
        for row, size in enumerate(LENGTHS):
            words[row, :size] = rng.normal(size=(size, WORD_EMBEDDING_SIZE))
            casing[row, :size] = rng.integers(1, 8, size=size)
            for position in range(size):
                nb_chars = int(rng.integers(1, MAX_CHAR_LENGTH + 1))
                chars[row, position, :nb_chars] = rng.integers(1, CHAR_VOCAB_SIZE, size=nb_chars)
        inputs["word_input"] = words
        inputs["char_input"] = chars
        inputs["casing_input"] = casing
        inputs["length_input"] = np.array(LENGTHS, dtype="int32").reshape(-1, 1)
    features = np.zeros((BATCH, length, len(FEATURES_INDICES)), dtype="int32")
    for row, size in enumerate(LENGTHS):
        features[row, :size] = rng.integers(
            0, FEATURES_VOCABULARY_SIZE * len(FEATURES_INDICES) + 1, size=(size, len(FEATURES_INDICES))
        )
    inputs["features_input"] = features
    return inputs


def generate_sequence_model(architecture, directory, rng):
    import tf_keras as keras

    from delft.sequenceLabelling.config import ModelConfig
    from delft.sequenceLabelling.models import get_model
    from delft.sequenceLabelling.preprocess import FeaturesPreprocessor, Preprocessor

    with_transformer = architecture.startswith("BERT")
    if with_transformer:
        write_transformer(directory)

    config = ModelConfig(
        model_name=architecture,
        architecture=architecture,
        embeddings_name=None,
        word_embedding_size=WORD_EMBEDDING_SIZE,
        char_emb_size=5,
        char_lstm_units=3,
        max_char_length=MAX_CHAR_LENGTH,
        word_lstm_units=4,
        features_vocabulary_size=FEATURES_VOCABULARY_SIZE,
        features_indices=FEATURES_INDICES,
        features_embedding_size=3,
        features_lstm_units=2,
        transformer_name="tiny-bert" if with_transformer else None,
    )
    config.char_vocab_size = CHAR_VOCAB_SIZE
    config.case_vocab_size = 8
    preprocessor = Preprocessor(
        max_char_length=MAX_CHAR_LENGTH,
        feature_preprocessor=FeaturesPreprocessor(
            features_indices=FEATURES_INDICES, features_vocabulary_size=FEATURES_VOCABULARY_SIZE
        ),
    )
    model = get_model(
        config, preprocessor, ntags=NTAGS, load_pretrained_weights=False, local_path=directory, registry={}
    )
    keras_model = model.model

    all_inputs = sequence_inputs(architecture, rng)
    is_wrapped = hasattr(keras_model, "base_model")
    graph = keras_model.base_model if is_wrapped else keras_model
    names = [input_name(tensor) for tensor in graph.inputs]
    inputs = [all_inputs[name] for name in names]

    # a first call creates the weights of the CRF
    keras_model(inputs, training=False)
    randomize(keras_model, rng)

    def run(inputs):
        outputs = {}
        if is_wrapped:
            hidden = keras_model.base_model(inputs, training=False)
            decoded, _, sequence_length, _ = keras_model.crf_layer(hidden)
            outputs["logits"] = keras_model.crf_layer._dense_layer(hidden).numpy()
            outputs["decoded"] = decoded.numpy()
            outputs["sequence_length"] = sequence_length.numpy()
        elif config.use_chain_crf:
            before_crf = keras.Model(keras_model.inputs, keras_model.layers[-1].input)
            outputs["logits"] = before_crf(inputs, training=False).numpy()
            outputs["decoded"] = np.argmax(keras_model(inputs, training=False).numpy(), axis=-1)
        else:
            outputs["probabilities"] = keras_model(inputs, training=False).numpy()
        return outputs

    outputs = run(inputs)
    # each sequence alone in its batch, without padding: 0.4.x did not mask the padding in every
    # architecture, and a sequence then got other scores next to a longer one
    for row, size in enumerate(LENGTHS):
        alone = [
            values[row : row + 1] if values.ndim == 2 and values.shape[1] == 1 else values[row : row + 1, :size]
            for values in inputs
        ]
        for name, values in run(alone).items():
            outputs["alone%d_%s" % (row, name)] = values

    model.save(os.path.join(directory, "model_weights.hdf5"))
    config.save(os.path.join(directory, "config.json"))
    # the preprocessor as get_model set it for the architecture, with vocabularies of the sizes of the model
    preprocessor.vocab_char = {"<PAD>": 0, "<UNK>": 1, **{char: i + 2 for i, char in enumerate(CHARACTERS)}}
    preprocessor.vocab_tag = {"<PAD>": 0, **{tag: i + 1 for i, tag in enumerate(TAGS)}}
    preprocessor.indice_tag = {i: tag for tag, i in preprocessor.vocab_tag.items()}
    preprocessor.save(os.path.join(directory, "preprocessor.json"))
    np.savez(
        os.path.join(directory, "io.npz"),
        ntags=NTAGS,
        **{"input_" + name: all_inputs[name] for name in names},
        **{"output_" + name: value for name, value in outputs.items()},
    )


def generate_classifier(architecture, directory, rng):
    from delft.textClassification.config import ModelConfig
    from delft.textClassification.models import getModel

    with_transformer = architecture == "bert"
    if with_transformer:
        write_transformer(directory)

    config = ModelConfig(
        model_name=architecture,
        architecture=architecture,
        embeddings_name=None,
        list_classes=CLASSES,
        word_emb_size=WORD_EMBEDDING_SIZE,
        maxlen=MAXLEN,
        dense_size=5,
        transformer_name="tiny-bert" if with_transformer else None,
    )
    # the sizes 0.4.x takes from the configuration when it has them, its own values otherwise
    config.embed_size = WORD_EMBEDDING_SIZE
    config.recurrent_units = 4

    class TrainingConfig:
        learning_rate = 0.001

    if with_transformer:
        model = getModel(config, TrainingConfig(), load_pretrained_weights=False, local_path=directory, registry={})
        inputs = np.zeros((BATCH, MAXLEN), dtype="int32")
        for row, size in enumerate([12, 9, 5]):
            inputs[row, :size] = rng.integers(5, TRANSFORMER_VOCAB_SIZE, size=size)
    else:
        model = getModel(config, TrainingConfig())
        inputs = np.zeros((BATCH, MAXLEN, WORD_EMBEDDING_SIZE), dtype="float32")
        for row, size in enumerate([12, 9, 5]):
            inputs[row, :size] = rng.normal(size=(size, WORD_EMBEDDING_SIZE))
    keras_model = model.model
    keras_model(inputs, training=False)
    randomize(keras_model, rng)
    probabilities = keras_model(inputs, training=False).numpy()

    keras_model.save_weights(os.path.join(directory, "model_weights.hdf5"))
    config.save(os.path.join(directory, "config.json"))
    np.savez(os.path.join(directory, "io.npz"), input=inputs, output_probabilities=probabilities)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--only", nargs="*", help="the architectures to generate, all of them by default")
    args = parser.parse_args()

    rng = np.random.default_rng(20261201)
    for kind, architectures, generate in (
        ("sequenceLabelling", SEQUENCE_ARCHITECTURES, generate_sequence_model),
        ("textClassification", CLASSIFIER_ARCHITECTURES, generate_classifier),
    ):
        for architecture in architectures:
            if args.only and architecture not in args.only:
                continue
            directory = os.path.join(args.output, kind, architecture)
            shutil.rmtree(directory, ignore_errors=True)
            os.makedirs(directory)
            generate(architecture, directory, rng)
            print("written", directory)


if __name__ == "__main__":
    main()
