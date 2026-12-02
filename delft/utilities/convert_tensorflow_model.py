"""
Convert a model of DeLFT 0.x, trained with TensorFlow, into a model of DeLFT 1.x.

DeLFT 1.x reads the models of 0.x as they are (see ``delft.utilities.keras_weights``), which
needs ``h5py``. This writes the weights of such a model as safetensors once, so that the model
then loads as any model of 1.x, without ``h5py``:

    python -m delft.utilities.convert_tensorflow_model \\
        --input data/models/sequenceLabelling/grobid-date-BidLSTM_CRF_FEATURES \\
        --output converted/grobid-date-BidLSTM_CRF_FEATURES

Without ``--output``, the safetensors are written in the directory of the model, next to its
Keras weights, which are kept: DeLFT 1.x then reads the former, DeLFT 0.x the latter.

Neither the embeddings nor the transformer of the model are downloaded or read.
"""

import argparse
import os
import shutil

from delft.utilities.keras_weights import load_keras_weights, prepare_config
from delft.utilities.transformer_models import TRANSFORMER_CONFIG_FILE_NAME, TRANSFORMER_TOKENIZER_DIR
from delft.utilities.weights import (
    SAFETENSORS_WEIGHT_FILE_NAME,
    find_fold_weight_file,
    find_weight_file,
    fold_weight_file,
    is_tensorflow_model,
    save_weights,
)

CONFIG_FILE_NAME = "config.json"
PREPROCESSOR_FILE_NAME = "preprocessor.json"


def is_sequence_labelling(architecture):
    """Whether ``architecture`` is one of sequence labelling rather than of text classification."""
    from delft.sequenceLabelling.models import MODEL_REGISTRY

    return architecture in MODEL_REGISTRY or architecture.startswith(("Bid", "BERT"))


def convert_sequence_labelling_model(input_dir, output_dir):
    from delft.sequenceLabelling.config import ModelConfig
    from delft.sequenceLabelling.models import get_model
    from delft.sequenceLabelling.preprocess import Preprocessor

    config = ModelConfig.load(os.path.join(input_dir, CONFIG_FILE_NAME))
    prepare_config(config)
    preprocessor = Preprocessor.load(os.path.join(input_dir, PREPROCESSOR_FILE_NAME))
    # the size of the word vectors is the one the model was trained with, in its configuration
    model = get_model(config, len(preprocessor.vocab_tag), load_pretrained_weights=False, local_path=input_dir)
    load_keras_weights(model, find_weight_file(input_dir, SAFETENSORS_WEIGHT_FILE_NAME))

    save_weights(model, os.path.join(output_dir, SAFETENSORS_WEIGHT_FILE_NAME))
    config.save(os.path.join(output_dir, CONFIG_FILE_NAME))
    if not same_directory(input_dir, output_dir):
        preprocessor.save(os.path.join(output_dir, PREPROCESSOR_FILE_NAME))
    return [SAFETENSORS_WEIGHT_FILE_NAME]


def convert_text_classifier(input_dir, output_dir):
    from delft.textClassification.config import ModelConfig, TrainingConfig
    from delft.textClassification.models import getModel

    config = ModelConfig.load(os.path.join(input_dir, CONFIG_FILE_NAME))
    prepare_config(config)
    training_config = TrainingConfig(learning_rate=0.001)

    if config.fold_number > 1:
        # one model per fold
        sources = [find_fold_weight_file(input_dir, fold_id) for fold_id in range(config.fold_number)]
        targets = [fold_weight_file(SAFETENSORS_WEIGHT_FILE_NAME, fold_id) for fold_id in range(config.fold_number)]
    else:
        sources = [find_weight_file(input_dir, SAFETENSORS_WEIGHT_FILE_NAME)]
        targets = [SAFETENSORS_WEIGHT_FILE_NAME]
    for source, target in zip(sources, targets):
        model = getModel(config, training_config, load_pretrained_weights=False, local_path=input_dir)
        load_keras_weights(model, source)
        save_weights(model, os.path.join(output_dir, target))

    config.save(os.path.join(output_dir, CONFIG_FILE_NAME))
    return targets


def same_directory(first, second):
    return os.path.realpath(first) == os.path.realpath(second)


def convert_model(input_dir, output_dir=None):
    """
    Write in ``output_dir`` the model of DeLFT 0.x of the directory ``input_dir`` as a model of
    DeLFT 1.x, and return the names of the weight files written. ``output_dir`` is ``input_dir``
    by default: the weights are then written next to those of Keras.
    """
    import json

    output_dir = output_dir or input_dir
    if not os.path.isfile(os.path.join(input_dir, CONFIG_FILE_NAME)):
        raise ValueError(f"{input_dir} is not the directory of a model: it has no {CONFIG_FILE_NAME}")
    if not is_tensorflow_model(input_dir):
        raise ValueError(f"{input_dir} does not hold a model of DeLFT 0.x: nothing to convert")
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(input_dir, CONFIG_FILE_NAME)) as config_file:
        architecture = json.load(config_file).get("architecture", "")
    if is_sequence_labelling(architecture):
        written = convert_sequence_labelling_model(input_dir, output_dir)
    else:
        written = convert_text_classifier(input_dir, output_dir)

    if not same_directory(input_dir, output_dir):
        # what a model with a transformer loads without the Hub
        transformer_config = os.path.join(input_dir, TRANSFORMER_CONFIG_FILE_NAME)
        if os.path.isfile(transformer_config):
            shutil.copy(transformer_config, os.path.join(output_dir, TRANSFORMER_CONFIG_FILE_NAME))
        tokenizer_dir = os.path.join(input_dir, TRANSFORMER_TOKENIZER_DIR)
        if os.path.isdir(tokenizer_dir):
            shutil.copytree(tokenizer_dir, os.path.join(output_dir, TRANSFORMER_TOKENIZER_DIR), dirs_exist_ok=True)
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Convert a model of DeLFT 0.x (TensorFlow) into a model of DeLFT 1.x (PyTorch)"
    )
    parser.add_argument("--input", required=True, help="Directory of the model of DeLFT 0.x")
    parser.add_argument(
        "--output",
        help="Directory to write the model of DeLFT 1.x in (default: the one of the model, next to its Keras weights)",
    )
    args = parser.parse_args(argv)

    written = convert_model(args.input, args.output)
    print(f"{args.input} converted: {', '.join(written)} written in {args.output or args.input}")


if __name__ == "__main__":
    main()
