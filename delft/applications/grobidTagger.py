# -*- coding: utf-8 -*-

import argparse
import json
import os
import re
import time
from datetime import datetime

from sklearn.model_selection import train_test_split

from delft.sequenceLabelling import Sequence, feature_widths
from delft.sequenceLabelling.reader import load_data_and_labels_crf_file
from delft.utilities.model_names import GROBID_PREFIX, build_model_name, validate_suffix
from delft.utilities.Utilities import longest_row, parse_number_ranges, set_random_seed, t_or_f

MODEL_LIST = [
    "affiliation-address",
    "citation",
    "date",
    "header",
    "name-citation",
    "name-header",
    "software",
    "figure",
    "table",
    "reference-segmenter",
    "segmentation",
    "funding-acknowledgement",
    "patent-citation",
]


def find_latest_train_file(model: str) -> str:
    """
    Find the latest training file for the given model based on the date in the filename.

    Files are expected to have names like: {model}-YYMMDD.train or {model}-YYMMDD.train.gz
    (some Grobid models, e.g. fulltext, ship only as gzip). On ties, the plain .train
    is preferred over the .gz to avoid decompression overhead.

    Returns the path to the latest file, or None if no files found.
    """
    data_dir = f"data/sequenceLabelling/grobid/{model}"
    if not os.path.exists(data_dir):
        return None

    # Pattern: model-YYMMDD.train  or  model-YYMMDD.train.gz
    pattern = re.compile(rf"^{re.escape(model)}-(\d{{6}})\.train(\.gz)?$")

    latest_file = None
    latest_date = None
    latest_is_gz = True

    for filename in os.listdir(data_dir):
        match = pattern.match(filename)
        if match:
            date_str = match.group(1)
            is_gz = match.group(2) is not None
            try:
                date = datetime.strptime(date_str, "%y%m%d")
            except ValueError:
                continue
            if latest_date is None or date > latest_date or (date == latest_date and latest_is_gz and not is_gz):
                latest_date = date
                latest_is_gz = is_gz
                latest_file = os.path.join(data_dir, filename)

    return latest_file


def configure(
    model,
    architecture,
    output_path=None,
    max_sequence_length=-1,
    batch_size=-1,
    embeddings_name=None,
    max_epoch=-1,
    patience=-1,
    early_stop=None,
    suffix=None,
):
    """
    Set up the default parameters based on the model type.
    """
    # a model saved under --output is named after the task alone
    model_name = build_model_name(model, architecture, suffix, prefix="" if output_path else GROBID_PREFIX)

    multiprocessing = True
    o_early_stop = True

    if architecture and "BERT" in architecture:
        # architectures with some transformer layer/embeddings inside

        # non-default settings per model
        if model == "citation":
            if max_sequence_length == -1:
                max_sequence_length = 200
            if batch_size == -1:
                batch_size = 20
        elif model == "header":
            if max_sequence_length == -1:
                max_sequence_length = 512
            if batch_size == -1:
                batch_size = 6
        elif model == "date":
            if max_sequence_length == -1:
                max_sequence_length = 30
            if batch_size == -1:
                batch_size = 80
        elif model == "affiliation-address":
            if max_sequence_length == -1:
                max_sequence_length = 200
            if batch_size == -1:
                batch_size = 20
        elif model.startswith("software"):
            # class are more unbalanced, so we need to extend the batch size as much as we can
            if batch_size == -1:
                batch_size = 8
            if max_sequence_length == -1:
                max_sequence_length = 512
            o_early_stop = False
            if max_epoch == -1:
                max_epoch = 30
        elif model.startswith("funding-acknowledgement"):
            if max_sequence_length == -1:
                max_sequence_length = 512
            if batch_size == -1:
                batch_size = 8
        elif model == "patent-citation":
            if max_sequence_length == -1:
                max_sequence_length = 512
            if batch_size == -1:
                batch_size = 8

        # default when no value provided by command line or model-specific
        if batch_size == -1:
            # default
            batch_size = 20
        if max_sequence_length == -1:
            # default
            max_sequence_length = 200

        if max_sequence_length > 512:
            # 512 is the largest sequence for BERT input
            max_sequence_length = 512

        embeddings_name = None
    else:
        # RNN-only architectures
        if model == "citation":
            if max_sequence_length == -1:
                max_sequence_length = 500
            if batch_size == -1:
                batch_size = 30
        elif model == "header":
            if max_epoch == -1:
                max_epoch = 80
            if max_sequence_length == -1:
                max_sequence_length = 3500
            if batch_size == -1:
                batch_size = 9
        elif model == "date":
            if max_sequence_length == -1:
                max_sequence_length = 50
            if batch_size == -1:
                batch_size = 60
        elif model == "affiliation-address":
            if max_sequence_length == -1:
                max_sequence_length = 600
            if batch_size == -1:
                batch_size = 20
        elif model.startswith("software"):
            if batch_size == -1:
                batch_size = 20
            if max_sequence_length == -1:
                max_sequence_length = 1500
            multiprocessing = False
        elif model == "reference-segmenter":
            if batch_size == -1:
                batch_size = 5
            if max_sequence_length == -1:
                max_sequence_length = 3000
        elif model == "funding-acknowledgement":
            if batch_size == -1:
                batch_size = 30
            if max_sequence_length == -1:
                max_sequence_length = 800
        elif model == "patent-citation":
            if batch_size == -1:
                batch_size = 40
            if max_sequence_length == -1:
                max_sequence_length = 1000
        elif model == "figure":
            if batch_size == -1:
                batch_size = 3
            if max_sequence_length == -1:
                max_sequence_length = 1000
        elif model == "table":
            if batch_size == -1:
                batch_size = 3

    if batch_size == -1:
        batch_size = 20

    if max_sequence_length == -1:
        max_sequence_length = 3000

    if max_epoch == -1:
        max_epoch = 60

    if patience == -1:
        patience = 5

    if early_stop is not None:
        o_early_stop = early_stop

    return (
        batch_size,
        max_sequence_length,
        model_name,
        embeddings_name,
        max_epoch,
        multiprocessing,
        o_early_stop,
        patience,
    )


# train a GROBID model with all available data


def keep_consistent_feature_widths(
    x_all,
    y_all,
    f_all,
    architecture,
    features_indices,
    continuous_features_indices,
    text_features_indices,
    mode,
):
    """
    The training documents to use, after ``mode`` was applied to the number of their
    feature columns (see ``delft.sequenceLabelling.feature_widths``).
    """
    columns = feature_widths.read_columns(
        architecture,
        features_indices=features_indices,
        continuous_features_indices=continuous_features_indices,
        text_features_indices=text_features_indices,
    )
    keep = feature_widths.check_feature_widths(f_all, columns, mode=mode, description="training documents")
    return feature_widths.keep_documents(keep, x_all, y_all, f_all)


def train(
    model,
    embeddings_name=None,
    architecture=None,
    transformer=None,
    input_path=None,
    output_path=None,
    features_indices=None,
    features_vocabulary_size=None,
    max_sequence_length=-1,
    batch_size=-1,
    max_epoch=-1,
    incremental=False,
    input_model_path=None,
    patience=-1,
    learning_rate=None,
    early_stop=None,
    seed=None,
    multi_gpu=False,
    report_to_wandb=False,
    wandb_project=None,
    num_workers=None,
    suffix=None,
    window_stride=None,
    text_features_indices=None,
    continuous_features_indices=None,
    feature_widths_mode=feature_widths.DEFAULT_MODE,
):
    short_model_name = model
    print("Loading data...")
    if input_path is None:
        input_path = find_latest_train_file(model)
        if input_path is None:
            raise ValueError(f"No training file found for model '{model}' in data/sequenceLabelling/grobid/{model}/")
        print(f"Using latest training file: {input_path}")
    x_all, y_all, f_all = load_data_and_labels_crf_file(input_path)
    x_all, y_all, f_all = keep_consistent_feature_widths(
        x_all,
        y_all,
        f_all,
        architecture,
        features_indices,
        continuous_features_indices,
        text_features_indices,
        feature_widths_mode,
    )

    print(len(x_all), "total sequences")

    set_random_seed(seed)
    x_train, x_valid, y_train, y_valid, f_train, f_valid = train_test_split(
        x_all, y_all, f_all, test_size=0.1, shuffle=True, random_state=seed
    )

    print(len(x_train), "train sequences")
    print(len(x_valid), "validation sequences")

    print("\nmax train sequence length:", str(longest_row(x_train)))
    print("max validation sequence length:", str(longest_row(x_valid)))

    (
        batch_size,
        max_sequence_length,
        model_name,
        embeddings_name,
        max_epoch,
        multiprocessing,
        early_stop,
        patience,
    ) = configure(
        model,
        architecture,
        output_path,
        max_sequence_length,
        batch_size,
        embeddings_name,
        max_epoch,
        patience,
        early_stop,
        suffix,
    )

    model = Sequence(
        model_name,
        recurrent_dropout=0.50,
        embeddings_name=embeddings_name,
        architecture=architecture,
        transformer_name=transformer,
        batch_size=batch_size,
        max_sequence_length=max_sequence_length,
        features_indices=features_indices,
        features_vocabulary_size=features_vocabulary_size,
        max_epoch=max_epoch,
        multiprocessing=multiprocessing,
        early_stop=early_stop,
        patience=patience,
        learning_rate=learning_rate,
        report_to_wandb=report_to_wandb,
        wandb_project=wandb_project,
        nb_workers=num_workers,
        short_model_name=short_model_name,
        window_stride=window_stride,
        text_features_indices=text_features_indices,
        continuous_features_indices=continuous_features_indices,
    )

    if incremental:
        if input_model_path is not None:
            model.load(input_model_path)
        elif output_path is not None:
            model.load(output_path)
        else:
            model.load()

    start_time = time.time()
    model.train(
        x_train,
        y_train,
        f_train,
        x_valid,
        y_valid,
        f_valid,
        incremental=incremental,
        multi_gpu=multi_gpu,
    )

    runtime = round(time.time() - start_time, 3)
    print("training runtime: %s seconds " % (runtime))

    # saving the model
    if output_path:
        model.save(output_path)
    else:
        model.save()


# split data, train a GROBID model and evaluate it
def train_eval(
    model,
    embeddings_name=None,
    architecture="BidLSTM_CRF",
    transformer=None,
    input_path=None,
    output_path=None,
    fold_count=1,
    features_indices=None,
    features_vocabulary_size=None,
    max_sequence_length=-1,
    batch_size=-1,
    max_epoch=-1,
    incremental=False,
    input_model_path=None,
    patience=-1,
    learning_rate=None,
    early_stop=None,
    seed=None,
    multi_gpu=False,
    report_to_wandb=False,
    wandb_project=None,
    num_workers=None,
    suffix=None,
    window_stride=None,
    text_features_indices=None,
    continuous_features_indices=None,
    feature_widths_mode=feature_widths.DEFAULT_MODE,
):
    short_model_name = model
    print("Loading data...")
    if input_path is None:
        input_path = find_latest_train_file(model)
        if input_path is None:
            raise ValueError(f"No training file found for model '{model}' in data/sequenceLabelling/grobid/{model}/")
        print(f"Using latest training file: {input_path}")
    x_all, y_all, f_all = load_data_and_labels_crf_file(input_path)
    x_all, y_all, f_all = keep_consistent_feature_widths(
        x_all,
        y_all,
        f_all,
        architecture,
        features_indices,
        continuous_features_indices,
        text_features_indices,
        feature_widths_mode,
    )

    set_random_seed(seed)
    x_train_all, x_eval, y_train_all, y_eval, f_train_all, f_eval = train_test_split(
        x_all, y_all, f_all, test_size=0.1, shuffle=True, random_state=seed
    )
    x_train, x_valid, y_train, y_valid, f_train, f_valid = train_test_split(
        x_train_all, y_train_all, f_train_all, test_size=0.1, random_state=seed
    )

    print(len(x_train), "train sequences")
    print(len(x_valid), "validation sequences")
    print(len(x_eval), "evaluation sequences")

    print("\nmax train sequence length:", str(longest_row(x_train)))
    print("max validation sequence length:", str(longest_row(x_valid)))
    print("max evaluation sequence length:", str(longest_row(x_eval)))

    (
        batch_size,
        max_sequence_length,
        model_name,
        embeddings_name,
        max_epoch,
        multiprocessing,
        early_stop,
        patience,
    ) = configure(
        model,
        architecture,
        output_path,
        max_sequence_length,
        batch_size,
        embeddings_name,
        max_epoch,
        patience,
        early_stop,
        suffix,
    )

    model = Sequence(
        model_name,
        architecture=architecture,
        embeddings_name=embeddings_name,
        max_sequence_length=max_sequence_length,
        recurrent_dropout=0.50,
        batch_size=batch_size,
        learning_rate=learning_rate,
        max_epoch=max_epoch,
        early_stop=early_stop,
        patience=patience,
        fold_number=fold_count,
        multiprocessing=multiprocessing,
        features_indices=features_indices,
        features_vocabulary_size=features_vocabulary_size,
        transformer_name=transformer,
        report_to_wandb=report_to_wandb,
        wandb_project=wandb_project,
        nb_workers=num_workers,
        short_model_name=short_model_name,
        window_stride=window_stride,
        text_features_indices=text_features_indices,
        continuous_features_indices=continuous_features_indices,
    )

    if incremental:
        if input_model_path is not None:
            model.load(input_model_path)
        elif output_path is not None:
            model.load(output_path)
        else:
            model.load()

    start_time = time.time()

    if fold_count == 1:
        model.train(
            x_train,
            y_train,
            f_train=f_train,
            x_valid=x_valid,
            y_valid=y_valid,
            f_valid=f_valid,
            incremental=incremental,
            multi_gpu=multi_gpu,
        )
    else:
        model.train_nfold(
            x_train,
            y_train,
            f_train=f_train,
            x_valid=x_valid,
            y_valid=y_valid,
            f_valid=f_valid,
            incremental=incremental,
            multi_gpu=multi_gpu,
        )

    runtime = round(time.time() - start_time, 3)
    print("training runtime: %s seconds " % runtime)

    # evaluation
    print("\nEvaluation:")
    model.eval(x_eval, y_eval, features=f_eval)

    # saving the model (must be called after eval for multiple fold training)
    if output_path:
        model.save(output_path)
    else:
        model.save()


# split data, train a GROBID model and evaluate it
def model_name_to_load(model, architecture, suffix=None, input_model_path=None):
    """
    The name of the model eval and tag load: the GROBID one, unless the models directory they are told to
    load from holds the model under the name train gives it there, without the prefix, when saving it
    under --output.
    """
    model_name = build_model_name(model, architecture, suffix)
    if input_model_path is not None and os.path.isdir(input_model_path):
        unprefixed = build_model_name(model, architecture, suffix, prefix="")
        if not os.path.isdir(os.path.join(input_model_path, model_name)) and os.path.isdir(
            os.path.join(input_model_path, unprefixed)
        ):
            return unprefixed
    return model_name


def eval_(
    model,
    input_path=None,
    architecture="BidLSTM_CRF",
    report_to_wandb=False,
    wandb_run_id=None,
    wandb_project=None,
    suffix=None,
    input_model_path=None,
    feature_widths_mode=feature_widths.DEFAULT_MODE,
):
    print("Loading data...")
    if input_path is None:
        # it should never be the case
        print(
            "A Grobid evaluation data file must be specified for evaluating a grobid model for the eval action, use parameter --input "
        )
        return
    else:
        x_all, y_all, f_all = load_data_and_labels_crf_file(input_path)

    print(len(x_all), "evaluation sequences")

    print("max evaluation sequence length:", str(longest_row(x_all)))

    model_name = model_name_to_load(model, architecture, suffix, input_model_path)

    start_time = time.time()

    # load the model
    model = Sequence(model_name)
    if input_model_path is not None:
        model.load(input_model_path)
    else:
        model.load()

    # the evaluation documents are held to the columns the model was trained on
    keep = feature_widths.check_feature_widths(
        f_all,
        feature_widths.model_read_columns(model.model_config, model.p),
        mode=feature_widths_mode,
        description="evaluation documents",
    )
    x_all, y_all, f_all = feature_widths.keep_documents(keep, x_all, y_all, f_all)
    if keep is not None:
        print(len(x_all), "evaluation sequences kept")

    # Initialize wandb for eval if requested
    if report_to_wandb:
        model.init_wandb_for_eval(run_id=wandb_run_id, wandb_project=wandb_project)

    # evaluation
    print("\nEvaluation:")
    model.eval(x_all, y_all, features=f_all)

    runtime = round(time.time() - start_time, 3)
    print("Evaluation runtime: %s seconds " % (runtime))


# annotate a list of texts, this is relevant only of models taking only text as input
# (so not text with layout information)
def annotate_text(
    texts,
    model,
    output_format,
    architecture="BidLSTM_CRF",
    features=None,
    multi_gpu=False,
    num_workers=None,
    suffix=None,
    input_model_path=None,
):
    annotations = []

    # load model
    model_name = model_name_to_load(model, architecture, suffix, input_model_path)

    model = Sequence(model_name, nb_workers=num_workers)
    if input_model_path is not None:
        model.load(input_model_path)
    else:
        model.load()

    start_time = time.time()

    annotations = model.tag(texts, output_format, features=features, multi_gpu=multi_gpu)
    runtime = round(time.time() - start_time, 3)

    if output_format == "json":
        annotations["runtime"] = runtime
    else:
        print("runtime: %s seconds " % (runtime))

    return annotations


class Tasks:
    TRAIN = "train"
    TRAIN_EVAL = "train_eval"
    EVAL = "eval"
    TAG = "tag"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trainer for GROBID models using the DeLFT library")

    actions = [Tasks.TRAIN, Tasks.TRAIN_EVAL, Tasks.EVAL, Tasks.TAG]

    architectures_word_embeddings = [
        "BidLSTM",
        "BidLSTM_CRF",
        "BidLSTM_ChainCRF",
        "BidLSTM_CNN_CRF",
        "BidGRU_CRF",
        "BidLSTM_CNN",
        "BidLSTM_CRF_CASING",
        "BidLSTM_CRF_FEATURES",
        "BidLSTM_ChainCRF_FEATURES",
    ]

    word_embeddings_examples = [
        "glove-840B",
        "fasttext-crawl",
        "word2vec",
        "potion-base-8M",
        "scibert-contextual",
        "bert-base-cased-contextual",
    ]

    architectures_transformers_based = [
        "BERT",
        "BERT_FEATURES",
        "BERT_CRF",
        "BERT_ChainCRF",
        "BERT_CRF_FEATURES",
        "BERT_ChainCRF_FEATURES",
    ]

    architectures = architectures_word_embeddings + architectures_transformers_based

    pretrained_transformers_examples = [
        "bert-base-cased",
        "bert-large-cased",
        "allenai/scibert_scivocab_cased",
    ]

    parser.add_argument("model", help="Name of the model.")
    parser.add_argument("action", choices=actions)
    parser.add_argument(
        "--fold-count",
        type=int,
        default=1,
        help="Number of fold to use when evaluating with n-fold cross validation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed of the random number generators, to run a training again with the same split of the data, the "
        + "same initial weights and the same order of the batches. Default: not seeded, every run differs.",
    )
    parser.add_argument(
        "--architecture",
        help="Type of model architecture to be used, one of " + str(architectures),
    )

    # group_embeddings = parser.add_mutually_exclusive_group(required=False)
    parser.add_argument(
        "--embedding",
        default=None,
        help="The desired pre-trained word embeddings using their descriptions in the file. "
        + "For local loading, use delft/resources-registry.json. "
        + "Be sure to use here the same name as in the registry, e.g. "
        + str(word_embeddings_examples)
        + ". Contextual embeddings can also be given as contextual:<HuggingFace model or local path> "
        + "(the prefix is needed: a path alone is taken for a static embedding model). "
        + "Paths in the registry must be correct on your system.",
    )
    parser.add_argument(
        "--transformer",
        default=None,
        help="The desired pre-trained transformer to be used in the selected architecture. "
        + "For local loading use, delft/resources-registry.json, and be sure to use here the same name as in the registry, e.g. "
        + str(pretrained_transformers_examples)
        + " and that the path in the registry to the model path is correct on your system. "
        + "HuggingFace transformers hub will be used otherwise to fetch the model, see https://huggingface.co/models "
        + "for model names",
    )
    parser.add_argument("--output", help="Directory where to save a trained model.")
    parser.add_argument(
        "--input",
        help="Grobid data file to be used for training (train action), for training and "
        + "evaluation (train_eval action) or just for evaluation (eval action).",
    )
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="training is incremental, starting from existing model if present",
    )
    parser.add_argument(
        "--input-model",
        help="Where to take the model from, instead of the default models directory: for eval and tag, the model "
        "to use, and for incremental training, the one to start from. Either a models directory, the directory "
        "of the model, a repository or a bucket of the Hugging Face Hub (hf://owner/repository[@revision], "
        "hf://buckets/owner/bucket), where the model is looked for under its name, or the URL of an archive "
        "of the model.",
    )
    parser.add_argument(
        "--max-sequence-length",
        type=int,
        default=-1,
        help="max-sequence-length parameter to be used.",
    )
    parser.add_argument(
        "--features-indices",
        type=parse_number_ranges,
        default=None,
        help="Columns of the training file to use as features with a FEATURES architecture, the token being column "
        + "0, e.g. 9-25,28. Default: every column with at most features-vocabulary-size distinct values.",
    )
    parser.add_argument(
        "--features-vocabulary-size",
        type=int,
        default=None,
        help="Maximum number of distinct values of a feature column (default: 12).",
    )
    parser.add_argument(
        "--window-stride",
        type=int,
        default=None,
        help="Cut the training sequences longer than max-sequence-length into windows of that length, one every "
        + "window-stride (in tokens, or in sub-tokens with a transformer), instead of truncating them. A stride "
        + "smaller than max-sequence-length makes the windows overlap. The validation and evaluation sets are then "
        + "scored on whole sequences too.",
    )
    parser.add_argument(
        "--text-features-indices",
        type=parse_number_ranges,
        default=None,
        help="Columns of the training file the text of a token is taken from, the token being column 0. For the "
        + "models that label lines, 0,1 reads the first two tokens of a line rather than the first one.",
    )
    parser.add_argument(
        "--continuous-features-indices",
        type=parse_number_ranges,
        default=None,
        help="Columns of the training file that hold numbers, given to a FEATURES architecture as numbers scaled "
        + "to [0, 1] rather than as categories, the token being column 0, e.g. 20,21.",
    )
    parser.add_argument(
        feature_widths.OPTION_NAME,
        choices=feature_widths.MODES,
        default=feature_widths.DEFAULT_MODE,
        help="What to do when the documents of the input file do not all have the same number of feature columns, "
        "as when they come from different versions of the GROBID features: accept them all (the default), fail, or "
        "drop the documents without the feature columns read, or, when all of them are read, those without the "
        "number of columns most documents have. The documents evaluated are held to the columns the model was "
        "trained on.",
    )
    parser.add_argument("--batch-size", type=int, default=-1, help="batch-size parameter to be used.")
    parser.add_argument(
        "--patience",
        type=int,
        default=-1,
        help="patience, number of extra epochs to perform after the best epoch before stopping a training.",
    )
    parser.add_argument("--learning-rate", type=float, default=None, help="Initial learning rate")

    parser.add_argument(
        "--max-epoch",
        type=int,
        default=-1,
        help="Maximum number of epochs for training.",
    )
    parser.add_argument(
        "--early-stop",
        type=t_or_f,
        default=None,
        help="Force early training termination when metrics scores are not improving "
        + "after a number of epochs equals to the patience parameter.",
    )

    parser.add_argument(
        "--multi-gpu",
        default=False,
        help="Enable the support for distributed computing (the batch size needs to be set accordingly using --batch-size)",
        action="store_true",
    )

    parser.add_argument(
        "--wandb",
        default=False,
        help="Enable the logging of the training using Weights and Biases",
        action="store_true",
    )

    parser.add_argument(
        "--wandb-run-id",
        default=None,
        help="Wandb run ID to resume for eval (only valid with eval action)",
    )

    parser.add_argument(
        "--wandb-project",
        default=None,
        help="Wandb project name. If unset, falls back to the WANDB_PROJECT env var, then to wandb's default.",
    )

    parser.add_argument(
        "--suffix",
        default=None,
        help="Suffix appended to the model name, as in grobid-header-BidLSTM_CRF-<suffix>, to keep several "
        "models of the same task and architecture side by side, e.g. one per embeddings, transformer or "
        "hyper-parameter setting. Pass the same value to eval and tag to select that model.",
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Number of DataLoader worker processes. Default: min(4, cpu_count - 1) for "
        "train/eval, 0 (in-process) for tagging. Use 0 to disable multiprocessing "
        "entirely, which is what an embedding host such as GROBID needs.",
    )

    args = parser.parse_args()

    model = args.model
    action = args.action
    architecture = args.architecture
    output = args.output
    input_path = args.input
    input_model_path = args.input_model
    embeddings_name = args.embedding
    max_sequence_length = args.max_sequence_length
    batch_size = args.batch_size
    transformer = args.transformer
    incremental = args.incremental
    patience = args.patience
    learning_rate = args.learning_rate
    max_epoch = args.max_epoch
    early_stop = args.early_stop
    multi_gpu = args.multi_gpu
    wandb = args.wandb
    wandb_run_id = args.wandb_run_id
    wandb_project = args.wandb_project
    num_workers = args.num_workers
    suffix = validate_suffix(args.suffix)

    if architecture is None:
        raise ValueError("A model architecture has to be specified: " + str(architectures))
    if architecture not in architectures:
        parser.error("unknown model architecture, must be one of " + str(architectures))

    if action in (Tasks.TRAIN, Tasks.TRAIN_EVAL):
        if embeddings_name is None and not (architecture and "BERT" in architecture):
            # No word embeddings, and no transformer inside the architecture: train character-only (issue #216).
            print("No --embedding given: training without word embeddings (char-only).")
    elif transformer is not None or embeddings_name is not None:
        print(
            f"Warning: --transformer and --embedding are ignored by {action}, which uses what the "
            "configuration of the model says: the ones it was trained with."
        )

    if action == Tasks.TRAIN:
        train(
            model,
            embeddings_name=embeddings_name,
            architecture=architecture,
            transformer=transformer,
            input_path=input_path,
            output_path=output,
            features_indices=args.features_indices,
            features_vocabulary_size=args.features_vocabulary_size,
            max_sequence_length=max_sequence_length,
            batch_size=batch_size,
            incremental=incremental,
            input_model_path=input_model_path,
            patience=patience,
            learning_rate=learning_rate,
            max_epoch=max_epoch,
            early_stop=early_stop,
            seed=args.seed,
            multi_gpu=multi_gpu,
            report_to_wandb=wandb,
            wandb_project=wandb_project,
            num_workers=num_workers,
            suffix=suffix,
            window_stride=args.window_stride,
            text_features_indices=args.text_features_indices,
            continuous_features_indices=args.continuous_features_indices,
            feature_widths_mode=args.on_inconsistent_feature_widths,
        )

    if action == Tasks.EVAL:
        if args.fold_count is not None and args.fold_count > 1:
            print(
                "The argument fold-count argument will be ignored. For n-fold cross-validation, please use "
                "it in combination with " + str(Tasks.TRAIN_EVAL)
            )
        if input_path is None:
            raise ValueError(
                "A Grobid evaluation data file must be specified to evaluate a grobid model with the parameter --input"
            )
        eval_(
            model,
            input_path=input_path,
            architecture=architecture,
            report_to_wandb=wandb,
            wandb_run_id=wandb_run_id,
            wandb_project=wandb_project,
            suffix=suffix,
            input_model_path=input_model_path,
            feature_widths_mode=args.on_inconsistent_feature_widths,
        )

    if action == Tasks.TRAIN_EVAL:
        if args.fold_count < 1:
            raise ValueError("fold-count should be equal or more than 1")
        train_eval(
            model,
            embeddings_name=embeddings_name,
            architecture=architecture,
            transformer=transformer,
            input_path=input_path,
            output_path=output,
            fold_count=args.fold_count,
            features_indices=args.features_indices,
            features_vocabulary_size=args.features_vocabulary_size,
            max_sequence_length=max_sequence_length,
            batch_size=batch_size,
            incremental=incremental,
            input_model_path=input_model_path,
            patience=patience,
            learning_rate=learning_rate,
            max_epoch=max_epoch,
            early_stop=early_stop,
            seed=args.seed,
            multi_gpu=multi_gpu,
            report_to_wandb=wandb,
            wandb_project=wandb_project,
            num_workers=num_workers,
            suffix=suffix,
            window_stride=args.window_stride,
            text_features_indices=args.text_features_indices,
            continuous_features_indices=args.continuous_features_indices,
            feature_widths_mode=args.on_inconsistent_feature_widths,
        )

    if action == Tasks.TAG:
        someTexts = []

        if model == "date":
            someTexts.append("January 2006")
            someTexts.append("March the 27th, 2001")
            someTexts.append(" on  April 27, 2001. . ")
            someTexts.append("2018")
            someTexts.append("2023 July the 22nd")
        elif model == "citation":
            someTexts.append(
                r"N. Al-Dhahir and J. Cioffi, \“On the uniform ADC bit precision and clip level computation for a Gaussian signal,\” IEEE Trans. Signal Processing, pp. 434–438, Feb. 1996."
            )
            someTexts.append(
                "T. Steinherz, E. Rivlin, N. Intrator, Off-line cursive script word recognition—a survey, Int. J. Doc. Anal. Recognition 2(3) (1999) 1–33."
            )
        elif model == "name-citation":
            someTexts.append("L. Romary and L. Foppiano")
            someTexts.append("Maniscalco, S., Francica, F., Zaffino, R.L.")
        elif model == "name-header":
            someTexts.append("He-Jin Wu 1 · Zhao Jin 2 · Ai-Dong Zhu 1")
            someTexts.append("Irène Charon ⋆ and Olivier Hudry")
        elif model == "software":
            someTexts.append(
                "The column scores (the fraction of entirely correct columns) were  reported  in  addition  to Q-scores  for  BAliBASE 3.0. Wilcoxon  signed-ranks  tests  were  performed  to  calculate statistical  significance  of  comparisons  between  alignment programs,   which   include   ProbCons   (version   1.10)   (23), MAFFT (version 5.667) (11) with several options, MUSCLE (version 3.52) (10) and ClustalW (version 1.83) (7)."
            )
            someTexts.append(
                "Wilcoxon signed-ranks tests were performed to calculate statistical significance of comparisons between  alignment programs, which include ProbCons (version 1.10) (23), MAFFT (version 5.667) (11) with several options, MUSCLE (version 3.52) (10) and ClustalW (version 1.83) (7)."
            )
            someTexts.append(
                "All statistical analyses were done using computer software Prism 6 for Windows (version 6.02; GraphPad Software, San Diego, CA, USA). One-Way ANOVA was used to detect differences amongst the groups. To account for the non-normal distribution of the data, all data were sorted by rank status prior to ANOVA statistical analysis. "
            )
            someTexts.append(
                "The statistical analysis was performed using IBM SPSS Statistics v. 20 (SPSS Inc, 2003, Chicago, USA)."
            )

        if architecture.find("FEATURE") == -1:
            result = annotate_text(
                someTexts,
                model,
                "json",
                architecture=architecture,
                multi_gpu=multi_gpu,
                num_workers=num_workers,
                suffix=suffix,
                input_model_path=input_model_path,
            )
            print(json.dumps(result, sort_keys=False, indent=4, ensure_ascii=False))
        else:
            print(
                "The model " + architecture + " cannot be used without supplying features as input and it's disabled. "
                "Please supply an architecture without features. "
            )
