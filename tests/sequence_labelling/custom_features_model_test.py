"""CustomBidLSTM_CRF_FEATURES: the categorical features one-hot encoded rather than embedded."""

import json

import numpy as np
import pytest
import torch
import torch.nn as nn

from delft.sequenceLabelling.config import ModelConfig
from delft.sequenceLabelling.models import (
    MODEL_REGISTRY,
    CustomBidLSTM_CRF_FEATURES,
    nb_one_hot_features,
    to_one_hot_features,
)
from delft.sequenceLabelling.wrapper import Sequence
from delft.utilities.crf_pytorch import CRF, ChainCRF

ARCHITECTURE = "CustomBidLSTM_CRF_FEATURES"
NTAGS = 4
WORD_EMBEDDING_SIZE = 6
CHAR_LSTM_UNITS = 3
VOCABULARY_SIZE = 5

# column 0: token, 1: a category, 2: another one, 3: a number from 0 to 40
X = np.array([["Jim", "Henson", "was"], ["a", "puppeteer"]], dtype=object)
Y = np.array([["B-per", "I-per", "O"], ["O", "O"]], dtype=object)
FEATURES = np.array(
    [
        [["Jim", "UP", "x", "0"], ["Henson", "UP", "y", "10"], ["was", "LOW", "x", "40"]],
        [["a", "LOW", "y", "20"], ["puppeteer", "LOW", "x", "30"]],
    ],
    dtype=object,
)


def get_config(
    features_embedding_size=0, use_chain_crf=None, continuous_features_indices=None, features_indices=(1, 2)
):
    config = ModelConfig(
        architecture=ARCHITECTURE,
        word_embedding_size=WORD_EMBEDDING_SIZE,
        char_emb_size=4,
        char_lstm_units=CHAR_LSTM_UNITS,
        word_lstm_units=7,
        dropout=0.0,
        recurrent_dropout=0.0,
        features_vocabulary_size=VOCABULARY_SIZE,
        features_indices=list(features_indices),
        features_embedding_size=features_embedding_size,
        use_chain_crf=use_chain_crf,
        continuous_features_indices=continuous_features_indices,
    )
    config.char_vocab_size = 10
    config.case_vocab_size = 8
    return config


def get_inputs(features_input, continuous=None):
    batch_size, sequence_length = features_input.shape[:2]
    torch.manual_seed(1)
    inputs = {
        "word_input": torch.randn(batch_size, sequence_length, WORD_EMBEDDING_SIZE),
        "char_input": torch.randint(1, 10, (batch_size, sequence_length, 3)),
        "features_input": features_input,
    }
    if continuous is not None:
        inputs["continuous_features_input"] = continuous
    return inputs


# the values of the column of rank k are numbered from k * VOCABULARY_SIZE + 1, 0 being unseen
FEATURES_INPUT = torch.tensor([[[1, VOCABULARY_SIZE + 2], [3, 0]]])


class TestOneHotFeatures:
    def test_width_is_a_block_per_feature_column(self):
        assert nb_one_hot_features(get_config(features_indices=(1, 2, 5))) == 3 * VOCABULARY_SIZE

    def test_width_without_features_indices_is_one_block(self):
        assert nb_one_hot_features(get_config(features_indices=())) == VOCABULARY_SIZE

    def test_sets_the_position_of_each_value(self):
        one_hot = to_one_hot_features(FEATURES_INPUT, 2 * VOCABULARY_SIZE)
        assert one_hot.shape == (1, 2, 2 * VOCABULARY_SIZE)
        assert one_hot[0, 0].nonzero().flatten().tolist() == [0, VOCABULARY_SIZE + 1]
        assert one_hot.dtype == torch.float

    def test_an_unseen_value_leaves_its_block_zero(self):
        one_hot = to_one_hot_features(FEATURES_INPUT, 2 * VOCABULARY_SIZE)
        assert one_hot[0, 1].nonzero().flatten().tolist() == [2]
        assert one_hot[0, 1, VOCABULARY_SIZE:].sum() == 0

    def test_a_padded_token_is_all_zeros(self):
        one_hot = to_one_hot_features(torch.zeros(1, 1, 2, dtype=torch.long), 2 * VOCABULARY_SIZE)
        assert one_hot.sum() == 0


class TestModel:
    def test_is_registered(self):
        assert MODEL_REGISTRY[ARCHITECTURE] is CustomBidLSTM_CRF_FEATURES

    def test_size_0_gives_the_one_hot_vector_to_the_bilstm_unchanged(self):
        model = CustomBidLSTM_CRF_FEATURES(get_config(features_embedding_size=0), NTAGS)
        assert model.features_dense is None
        assert model.bilstm.input_size == WORD_EMBEDDING_SIZE + 2 * CHAR_LSTM_UNITS + 2 * VOCABULARY_SIZE

    def test_a_size_projects_the_one_hot_vector_down_to_it(self):
        model = CustomBidLSTM_CRF_FEATURES(get_config(features_embedding_size=3), NTAGS)
        assert isinstance(model.features_dense, nn.Linear)
        assert (model.features_dense.in_features, model.features_dense.out_features) == (2 * VOCABULARY_SIZE, 3)
        assert model.bilstm.input_size == WORD_EMBEDDING_SIZE + 2 * CHAR_LSTM_UNITS + 3

    @pytest.mark.parametrize("features_embedding_size", [0, 3])
    def test_gives_logits_and_a_loss(self, features_embedding_size):
        model = CustomBidLSTM_CRF_FEATURES(get_config(features_embedding_size=features_embedding_size), NTAGS)
        outputs = model(get_inputs(FEATURES_INPUT), labels=torch.tensor([[1, 2]]))
        assert outputs["logits"].shape == (1, 2, NTAGS)
        assert outputs["loss"].dim() == 0 and torch.isfinite(outputs["loss"])

    def test_the_continuous_features_follow_the_categorical_ones(self):
        model = CustomBidLSTM_CRF_FEATURES(get_config(continuous_features_indices=[3]), NTAGS)
        assert model.bilstm.input_size == WORD_EMBEDDING_SIZE + 2 * CHAR_LSTM_UNITS + 2 * VOCABULARY_SIZE + 1
        model.eval()
        inputs = get_inputs(FEATURES_INPUT, continuous=torch.tensor([[[0.0], [1.0]]]))
        encoded = model.encode_features(inputs)
        assert encoded[0, :, -1].tolist() == [0.0, 1.0]
        assert model(inputs)["logits"].shape == (1, 2, NTAGS)

    def test_its_crf_is_the_chain_crf_by_default_and_the_config_says_so(self):
        config = get_config()
        model = CustomBidLSTM_CRF_FEATURES(config, NTAGS)
        assert isinstance(model.crf, ChainCRF) and model.use_chain_crf
        assert config.use_chain_crf is True

    def test_the_config_can_ask_for_the_other_crf(self):
        config = get_config(use_chain_crf=False)
        model = CustomBidLSTM_CRF_FEATURES(config, NTAGS)
        assert isinstance(model.crf, CRF) and not model.use_chain_crf
        assert config.use_chain_crf is False

    @pytest.mark.parametrize("use_chain_crf", [True, False])
    def test_decodes_one_tag_per_position_with_either_crf(self, use_chain_crf):
        model = CustomBidLSTM_CRF_FEATURES(get_config(use_chain_crf=use_chain_crf), NTAGS)
        model.eval()
        inputs = get_inputs(FEATURES_INPUT)
        inputs["char_input"][0, 1] = 0  # the second token is padding
        predictions = model.decode(inputs)
        assert len(predictions[0]) == 2 and predictions[0][1] == 0
        assert all(isinstance(tag, int) for tag in predictions[0])

    def test_a_config_saved_without_a_crf_choice_loads_with_the_chain_crf(self, tmp_path):
        variables = vars(get_config())
        del variables["use_chain_crf"]
        path = tmp_path / "config.json"
        path.write_text(json.dumps(variables))
        config = ModelConfig.load(str(path))
        assert config.use_chain_crf is None
        assert isinstance(CustomBidLSTM_CRF_FEATURES(config, NTAGS).crf, ChainCRF)


def _sequence(**kwargs):
    return Sequence(
        "test-model",
        architecture=ARCHITECTURE,
        embeddings_name=None,
        max_sequence_length=10,
        max_epoch=2,
        batch_size=2,
        early_stop=False,
        nb_workers=0,
        device="cpu",
        **kwargs,
    )


class TestWrapper:
    @pytest.mark.parametrize(
        "features_embedding_size, use_chain_crf, crf_class",
        [(0, None, ChainCRF), (3, False, CRF)],
    )
    def test_trains_without_word_embeddings_and_tags_the_same_once_loaded(
        self, tmp_path, monkeypatch, features_embedding_size, use_chain_crf, crf_class
    ):
        monkeypatch.chdir(tmp_path)
        torch.manual_seed(0)
        sequence = _sequence(
            features_embedding_size=features_embedding_size,
            use_chain_crf=use_chain_crf,
            features_indices=[1, 2],
            continuous_features_indices=[3],
        )
        sequence.train(X, Y, f_train=FEATURES, x_valid=X, y_valid=Y, f_valid=FEATURES)
        assert isinstance(sequence.model.crf, crf_class)
        assert sequence.model_config.word_embedding_size == 0
        texts = [list(tokens) for tokens in X]
        features = [[list(row) for row in rows] for rows in FEATURES]
        tagged = sequence.tag(texts, "raw", features=features)
        sequence.save("models")

        loaded = _sequence()
        loaded.load("models")
        assert isinstance(loaded.model.crf, crf_class)
        assert loaded.model_config.features_embedding_size == features_embedding_size
        assert loaded.tag(texts, "raw", features=features) == tagged
        with torch.no_grad():
            for name, tensor in sequence.model.state_dict().items():
                assert torch.equal(tensor, loaded.model.state_dict()[name]), name

    def test_the_wrapper_keeps_the_default_features_embedding_size(self):
        assert _sequence().model_config.features_embedding_size == ModelConfig.DEFAULT_FEATURES_EMBEDDING_SIZE
