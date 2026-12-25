"""
PyTorch text classification models for DeLFT.

This module contains PyTorch implementations of the text classification architectures.

Model architectures implemented:
- lstm: LSTM classifier
- bidLstm_simple: Bidirectional LSTM
- cnn, cnn2, cnn3: CNN variants with GRU
- gru, gru_simple: GRU variants
- gru_lstm: Mixed GRU + LSTM
- lstm_cnn: LSTM + CNN
- dpcnn: Deep Pyramid CNN
- bert: Transformer-based
"""

import inspect
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from delft.textClassification.config import DEFAULT_TRANSFORMER_NAME
from delft.textClassification.features import features_size, features_vocabulary
from delft.utilities.recurrent import KerasDropoutGRU, KerasDropoutLSTM
from delft.utilities.transformer_models import load_transformer

# size of the word vectors when the configuration gives none, and of the word embeddings
# a model learns when it is given no pre-trained ones
DEFAULT_WORD_EMBEDDING_SIZE = 300


class BaseTextClassifier(nn.Module):
    """
    Base class for DeLFT PyTorch text classification models.

    Supports two input modes:
    1. Index mode: inputs are word indices [batch, seq_len], embedding layer converts to vectors
    2. Vector mode: inputs are pre-computed embedding vectors [batch, seq_len, embed_size]

    Args:
        model_config: Model configuration
        training_config: Training configuration
        vocab_size: Size of word vocabulary (enables index mode)
    """

    name = "BaseTextClassifier"

    # the optimizer the architecture was tuned with in Keras, and the gradient norm it
    # clipped at there; None leaves the clipping to the training configuration
    optimizer_name = "adam"
    max_grad_norm = None

    def __init__(self, model_config, training_config, vocab_size: int = None):
        super().__init__()
        self.model_config = model_config
        self.training_config = training_config
        self.nb_classes = len(model_config.list_classes)

        # Default parameters
        self.maxlen = getattr(model_config, "maxlen", 300)
        # the size of the word vectors the model reads: that of its embeddings, which was
        # taken for 300 whatever they were, so that only embeddings of that size worked
        self.embed_size = (
            getattr(model_config, "embed_size", None)
            or getattr(model_config, "word_embedding_size", None)
            or DEFAULT_WORD_EMBEDDING_SIZE
        )
        self.dropout_rate = getattr(model_config, "dropout_rate", 0.3)
        # of the recurrent layers, which drop their inputs with dropout_rate
        self.recurrent_dropout_rate = getattr(model_config, "recurrent_dropout_rate", self.dropout_rate)
        self.recurrent_units = getattr(model_config, "recurrent_units", 64)
        self.dense_size = getattr(model_config, "dense_size", 32)

        # Embedding layer for index-based inputs: of a model that learns its word embeddings,
        # whose configuration gives the size of the vocabulary
        if vocab_size is None:
            vocab_size = getattr(model_config, "vocab_size", None)
        self.vocab_size = vocab_size
        self.use_embedding_layer = vocab_size is not None
        if self.use_embedding_layer:
            self.embedding = nn.Embedding(vocab_size, self.embed_size, padding_idx=0)
        else:
            self.embedding = None

        # Features channel (see delft.textClassification.features): the embeddings of the
        # categorical values of a text and its continuous values, concatenated to its
        # pooled representation before the classifier, which takes features_size more
        self.features_size = features_size(model_config)
        self.features_embedding = None
        if self.features_size:
            self.features_embedding = nn.Embedding(
                features_vocabulary(model_config), model_config.features_embedding_size, padding_idx=0
            )

    def set_embedding_weights(self, weights: np.ndarray):
        """
        Set pretrained embedding weights.

        Args:
            weights: numpy array of shape [vocab_size, embed_size]
        """
        if self.embedding is not None:
            with torch.no_grad():
                self.embedding.weight.copy_(torch.from_numpy(weights))

    def split_inputs(self, inputs) -> Tuple[Union[torch.Tensor, Dict[str, torch.Tensor]], Optional[Dict]]:
        """
        The inputs of the text and, when the batch holds some, its features: the dataset
        gives the features under ``features`` and ``continuous_features``, next to the
        text under ``text`` for a model reading vectors or indices, next to the keys of
        the tokenizer for a transformer.
        """
        if not isinstance(inputs, dict) or not ("features" in inputs or "continuous_features" in inputs):
            return inputs, None
        features = {key: inputs[key] for key in ("features", "continuous_features") if key in inputs}
        text_inputs = {key: value for key, value in inputs.items() if key not in features}
        if list(text_inputs) == ["text"]:
            text_inputs = text_inputs["text"]
        return text_inputs, features

    def join_features(self, pooled: torch.Tensor, features: Optional[Dict[str, torch.Tensor]]) -> torch.Tensor:
        """The pooled representation of the text with its features, when the model takes some."""
        if not self.features_size:
            return pooled
        if not features:
            raise ValueError(f"The model {self.name} takes features, which the batch does not hold")
        parts = [pooled]
        if "features" in features:
            embedded = self.features_embedding(features["features"])  # [batch, columns, size]
            parts.append(embedded.reshape(embedded.size(0), -1))
        if "continuous_features" in features:
            parts.append(features["continuous_features"].to(pooled.dtype))
        return torch.cat(parts, dim=1)

    def embed_inputs(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Convert inputs to embeddings if needed.

        Args:
            inputs: Either word indices [batch, seq_len] or vectors [batch, seq_len, embed_size]

        Returns:
            Embedded tensor [batch, seq_len, embed_size]
        """
        if self.use_embedding_layer and inputs.dim() == 2:
            # Index input - lookup embeddings
            return self.embedding(inputs)
        else:
            # Already embedded
            return inputs

    def forward(self, inputs: torch.Tensor, labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            inputs: Input embeddings [batch, seq_len, embed_size] or indices [batch, seq_len]
            labels: Optional labels for training [batch, num_classes]

        Returns:
            Dictionary with 'logits' and optionally 'loss'
        """
        raise NotImplementedError

    def predict(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Get predictions.

        Args:
            inputs: Input embeddings or indices

        Returns:
            Prediction probabilities
        """
        with torch.no_grad():
            outputs = self.forward(inputs)
            return self.probabilities(outputs["logits"])

    def probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        """The probabilities of the classes from the scores the model gives them: each class on its own."""
        return torch.sigmoid(logits)

    def save(self, filepath: str):
        """Save model weights."""
        torch.save(self.state_dict(), filepath)

    def load(self, filepath: str, map_location: str = None):
        """Load model weights."""
        state_dict = torch.load(filepath, map_location=map_location)
        self.load_state_dict(state_dict)


class lstm(BaseTextClassifier):
    """
    LSTM classifier for text classification.
    """

    name = "lstm"

    def __init__(self, model_config, training_config):
        super().__init__(model_config, training_config)

        self.lstm = KerasDropoutLSTM(
            self.embed_size,
            self.recurrent_units,
            batch_first=True,
            input_dropout=self.dropout_rate,
            recurrent_dropout=self.recurrent_dropout_rate,
        )
        self.dropout = nn.Dropout(self.dropout_rate)
        self.dense1 = nn.Linear(self.recurrent_units * 2 + self.features_size, self.dense_size)
        self.dense2 = nn.Linear(self.dense_size, self.nb_classes)

        self.loss_fn = nn.BCEWithLogitsLoss()

    def forward(self, inputs: torch.Tensor, labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        inputs, features = self.split_inputs(inputs)
        x = self.embed_inputs(inputs)
        x, _ = self.lstm(x)
        x = self.dropout(x)

        # Global pooling
        x_max = x.max(dim=1)[0]
        x_avg = x.mean(dim=1)
        x = torch.cat([x_max, x_avg], dim=1)

        x = self.join_features(x, features)
        x = F.relu(self.dense1(x))
        x = self.dropout(x)
        logits = self.dense2(x)

        outputs = {"logits": logits}

        if labels is not None:
            loss = self.loss_fn(logits, labels.float())
            outputs["loss"] = loss

        return outputs


class bidLstm_simple(BaseTextClassifier):
    """
    Bidirectional LSTM classifier.
    """

    name = "bidLstm_simple"

    def __init__(self, model_config, training_config):
        super().__init__(model_config, training_config)

        recurrent_units = getattr(model_config, "recurrent_units", 300)

        self.bilstm = KerasDropoutLSTM(
            self.embed_size,
            recurrent_units,
            batch_first=True,
            bidirectional=True,
            input_dropout=self.dropout_rate,
            recurrent_dropout=self.recurrent_dropout_rate,
        )
        self.dropout = nn.Dropout(self.dropout_rate)
        self.dense1 = nn.Linear(recurrent_units * 4 + self.features_size, self.dense_size)
        self.dense2 = nn.Linear(self.dense_size, self.nb_classes)

        self.loss_fn = nn.BCEWithLogitsLoss()

    def forward(self, inputs: torch.Tensor, labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        inputs, features = self.split_inputs(inputs)
        x = self.embed_inputs(inputs)
        x, _ = self.bilstm(x)
        x = self.dropout(x)

        x_max = x.max(dim=1)[0]
        x_avg = x.mean(dim=1)
        x = torch.cat([x_max, x_avg], dim=1)

        x = self.join_features(x, features)
        x = F.relu(self.dense1(x))
        x = self.dropout(x)
        logits = self.dense2(x)

        outputs = {"logits": logits}
        if labels is not None:
            loss = self.loss_fn(logits, labels.float())
            outputs["loss"] = loss
        return outputs


class cnn(BaseTextClassifier):
    """
    CNN + GRU classifier.
    """

    name = "cnn"

    def __init__(self, model_config, training_config):
        super().__init__(model_config, training_config)

        self.dropout = nn.Dropout(self.dropout_rate)
        self.conv1 = nn.Conv1d(self.embed_size, self.recurrent_units, kernel_size=2, padding="same")
        self.conv2 = nn.Conv1d(self.recurrent_units, self.recurrent_units, kernel_size=2, padding="same")
        self.conv3 = nn.Conv1d(self.recurrent_units, self.recurrent_units, kernel_size=2, padding="same")
        self.pool = nn.MaxPool1d(2)
        self.gru = nn.GRU(self.recurrent_units, self.recurrent_units, batch_first=True)
        self.dense1 = nn.Linear(self.recurrent_units + self.features_size, self.dense_size)
        self.dense2 = nn.Linear(self.dense_size, self.nb_classes)

        self.loss_fn = nn.BCEWithLogitsLoss()

    def forward(self, inputs: torch.Tensor, labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        # Embed inputs if needed, then transpose for conv
        inputs, features = self.split_inputs(inputs)
        x = self.embed_inputs(inputs)
        x = x.transpose(1, 2)
        x = self.dropout(x)

        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = F.relu(self.conv3(x))
        x = self.pool(x)

        # Back to [batch, seq, features]
        x = x.transpose(1, 2)
        _, hidden = self.gru(x)
        x = hidden.squeeze(0)

        x = self.dropout(x)
        x = self.join_features(x, features)
        x = F.relu(self.dense1(x))
        logits = self.dense2(x)

        outputs = {"logits": logits}
        if labels is not None:
            loss = self.loss_fn(logits, labels.float())
            outputs["loss"] = loss
        return outputs


class cnn2(BaseTextClassifier):
    """
    CNN variant with GRU.
    """

    name = "cnn2"

    def __init__(self, model_config, training_config):
        super().__init__(model_config, training_config)

        self.dropout = nn.Dropout(self.dropout_rate)
        self.conv1 = nn.Conv1d(self.embed_size, self.recurrent_units, kernel_size=2, padding="same")
        self.conv2 = nn.Conv1d(self.recurrent_units, self.recurrent_units, kernel_size=2, padding="same")
        self.conv3 = nn.Conv1d(self.recurrent_units, self.recurrent_units, kernel_size=2, padding="same")
        self.gru = KerasDropoutGRU(
            self.recurrent_units,
            self.recurrent_units,
            batch_first=True,
            input_dropout=self.dropout_rate,
            recurrent_dropout=self.recurrent_dropout_rate,
        )
        self.dense1 = nn.Linear(self.recurrent_units + self.features_size, self.dense_size)
        self.dense2 = nn.Linear(self.dense_size, self.nb_classes)

        self.loss_fn = nn.BCEWithLogitsLoss()

    def forward(self, inputs: torch.Tensor, labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        inputs, features = self.split_inputs(inputs)
        x = self.embed_inputs(inputs)
        x = x.transpose(1, 2)
        x = self.dropout(x)

        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        x = x.transpose(1, 2)
        _, hidden = self.gru(x)
        x = hidden.squeeze(0)

        x = self.join_features(x, features)
        x = F.relu(self.dense1(x))
        logits = self.dense2(x)

        outputs = {"logits": logits}
        if labels is not None:
            loss = self.loss_fn(logits, labels.float())
            outputs["loss"] = loss
        return outputs


class cnn3(BaseTextClassifier):
    """
    GRU + CNN variant with pooling.
    """

    name = "cnn3"

    def __init__(self, model_config, training_config):
        super().__init__(model_config, training_config)

        self.gru = KerasDropoutGRU(
            self.embed_size,
            self.recurrent_units,
            batch_first=True,
            input_dropout=self.dropout_rate,
            recurrent_dropout=self.recurrent_dropout_rate,
        )
        self.conv1 = nn.Conv1d(self.recurrent_units, self.recurrent_units, kernel_size=2, padding="same")
        self.conv2 = nn.Conv1d(self.recurrent_units, self.recurrent_units, kernel_size=2, padding="same")
        self.conv3 = nn.Conv1d(self.recurrent_units, self.recurrent_units, kernel_size=2, padding="same")
        self.pool = nn.MaxPool1d(2)
        self.dense1 = nn.Linear(self.recurrent_units * 2 + self.features_size, self.dense_size)
        self.dense2 = nn.Linear(self.dense_size, self.nb_classes)

        self.loss_fn = nn.BCEWithLogitsLoss()

    def forward(self, inputs: torch.Tensor, labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        inputs, features = self.split_inputs(inputs)
        x = self.embed_inputs(inputs)
        x, _ = self.gru(x)

        x = x.transpose(1, 2)
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = F.relu(self.conv3(x))
        x = self.pool(x)

        x = x.transpose(1, 2)
        x_max = x.max(dim=1)[0]
        x_avg = x.mean(dim=1)
        x = torch.cat([x_max, x_avg], dim=1)

        x = self.join_features(x, features)
        x = F.relu(self.dense1(x))
        logits = self.dense2(x)

        outputs = {"logits": logits}
        if labels is not None:
            loss = self.loss_fn(logits, labels.float())
            outputs["loss"] = loss
        return outputs


class lstm_cnn(BaseTextClassifier):
    """
    LSTM + CNN classifier.
    """

    name = "lstm_cnn"

    def __init__(self, model_config, training_config):
        super().__init__(model_config, training_config)

        self.lstm = KerasDropoutLSTM(
            self.embed_size,
            self.recurrent_units,
            batch_first=True,
            input_dropout=self.dropout_rate,
            recurrent_dropout=self.recurrent_dropout_rate,
        )
        self.dropout = nn.Dropout(self.dropout_rate)
        self.conv1 = nn.Conv1d(self.recurrent_units, self.recurrent_units, kernel_size=2, padding="same")
        self.conv2 = nn.Conv1d(self.recurrent_units, 300, kernel_size=5, padding="valid")
        self.dense1 = nn.Linear(300 * 2 + self.features_size, self.dense_size)
        self.dense2 = nn.Linear(self.dense_size, self.nb_classes)

        self.loss_fn = nn.BCEWithLogitsLoss()

    def forward(self, inputs: torch.Tensor, labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        inputs, features = self.split_inputs(inputs)
        x = self.embed_inputs(inputs)
        x, _ = self.lstm(x)
        x = self.dropout(x)

        x = x.transpose(1, 2)
        x = F.relu(self.conv1(x))
        x = torch.tanh(self.conv2(x))

        x = x.transpose(1, 2)
        x_max = x.max(dim=1)[0]
        x_avg = x.mean(dim=1)
        x = torch.cat([x_max, x_avg], dim=1)

        x = self.join_features(x, features)
        x = F.relu(self.dense1(x))
        x = self.dropout(x)
        logits = self.dense2(x)

        outputs = {"logits": logits}
        if labels is not None:
            loss = self.loss_fn(logits, labels.float())
            outputs["loss"] = loss
        return outputs


class gru(BaseTextClassifier):
    """
    Two-layer Bidirectional GRU classifier.
    """

    name = "gru"
    optimizer_name = "rmsprop"
    max_grad_norm = 1.0

    def __init__(self, model_config, training_config):
        super().__init__(model_config, training_config)

        self.bigru1 = KerasDropoutGRU(
            self.embed_size,
            self.recurrent_units,
            batch_first=True,
            bidirectional=True,
            input_dropout=self.dropout_rate,
            recurrent_dropout=self.recurrent_dropout_rate,
        )
        self.bigru2 = KerasDropoutGRU(
            self.recurrent_units * 2,
            self.recurrent_units,
            batch_first=True,
            bidirectional=True,
            input_dropout=self.dropout_rate,
            recurrent_dropout=self.recurrent_dropout_rate,
        )
        self.dropout = nn.Dropout(self.dropout_rate)
        self.dense1 = nn.Linear(self.recurrent_units * 4 + self.features_size, self.dense_size)
        self.dense2 = nn.Linear(self.dense_size, self.nb_classes)

        self.loss_fn = nn.BCEWithLogitsLoss()

    def forward(self, inputs: torch.Tensor, labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        inputs, features = self.split_inputs(inputs)
        x = self.embed_inputs(inputs)
        x, _ = self.bigru1(x)
        x = self.dropout(x)
        x, _ = self.bigru2(x)

        x_max = x.max(dim=1)[0]
        x_avg = x.mean(dim=1)
        x = torch.cat([x_max, x_avg], dim=1)

        x = self.join_features(x, features)
        x = F.relu(self.dense1(x))
        logits = self.dense2(x)

        outputs = {"logits": logits}
        if labels is not None:
            loss = self.loss_fn(logits, labels.float())
            outputs["loss"] = loss
        return outputs


class gru_simple(BaseTextClassifier):
    """
    Single-layer Bidirectional GRU classifier.
    """

    name = "gru_simple"
    optimizer_name = "rmsprop"
    max_grad_norm = 1.0

    def __init__(self, model_config, training_config):
        super().__init__(model_config, training_config)

        self.bigru = KerasDropoutGRU(
            self.embed_size,
            self.recurrent_units,
            batch_first=True,
            bidirectional=True,
            input_dropout=self.dropout_rate,
            recurrent_dropout=self.recurrent_dropout_rate,
        )
        self.dense1 = nn.Linear(self.recurrent_units * 4 + self.features_size, self.dense_size)
        self.dense2 = nn.Linear(self.dense_size, self.nb_classes)

        self.loss_fn = nn.BCEWithLogitsLoss()

    def forward(self, inputs: torch.Tensor, labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        inputs, features = self.split_inputs(inputs)
        x = self.embed_inputs(inputs)
        x, _ = self.bigru(x)

        x_max = x.max(dim=1)[0]
        x_avg = x.mean(dim=1)
        x = torch.cat([x_max, x_avg], dim=1)

        x = self.join_features(x, features)
        x = F.relu(self.dense1(x))
        logits = self.dense2(x)

        outputs = {"logits": logits}
        if labels is not None:
            loss = self.loss_fn(logits, labels.float())
            outputs["loss"] = loss
        return outputs


class gru_lstm(BaseTextClassifier):
    """
    Mixed Bidirectional GRU + LSTM classifier.
    """

    name = "gru_lstm"
    optimizer_name = "rmsprop"
    max_grad_norm = 1.0

    def __init__(self, model_config, training_config):
        super().__init__(model_config, training_config)

        self.bigru = KerasDropoutGRU(
            self.embed_size,
            self.recurrent_units,
            batch_first=True,
            bidirectional=True,
            input_dropout=self.dropout_rate,
            recurrent_dropout=self.recurrent_dropout_rate,
        )
        self.bilstm = KerasDropoutLSTM(
            self.recurrent_units * 2,
            self.recurrent_units,
            batch_first=True,
            bidirectional=True,
            input_dropout=self.dropout_rate,
            recurrent_dropout=self.recurrent_dropout_rate,
        )
        self.dropout = nn.Dropout(self.dropout_rate)
        self.dense1 = nn.Linear(self.recurrent_units * 4 + self.features_size, self.dense_size)
        self.dense2 = nn.Linear(self.dense_size, self.nb_classes)

        self.loss_fn = nn.BCEWithLogitsLoss()

    def forward(self, inputs: torch.Tensor, labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        inputs, features = self.split_inputs(inputs)
        x = self.embed_inputs(inputs)
        x, _ = self.bigru(x)
        x = self.dropout(x)
        x, _ = self.bilstm(x)

        x_max = x.max(dim=1)[0]
        x_avg = x.mean(dim=1)
        x = torch.cat([x_max, x_avg], dim=1)

        x = self.join_features(x, features)
        x = F.relu(self.dense1(x))
        logits = self.dense2(x)

        outputs = {"logits": logits}
        if labels is not None:
            loss = self.loss_fn(logits, labels.float())
            outputs["loss"] = loss
        return outputs


class dpcnn(BaseTextClassifier):
    """
    Deep Pyramid CNN classifier.
    """

    name = "dpcnn"

    def __init__(self, model_config, training_config):
        super().__init__(model_config, training_config)

        # Initial projection
        self.initial_conv = nn.Conv1d(self.embed_size, self.recurrent_units, kernel_size=1)

        # Block 1
        self.conv1a = nn.Conv1d(
            self.recurrent_units,
            self.recurrent_units,
            kernel_size=2,
            stride=3,
            padding=0,
        )
        self.conv1b = nn.Conv1d(
            self.recurrent_units,
            self.recurrent_units,
            kernel_size=2,
            stride=3,
            padding=0,
        )

        # Block 2
        self.conv2a = nn.Conv1d(
            self.recurrent_units,
            self.recurrent_units,
            kernel_size=2,
            stride=3,
            padding=0,
        )
        self.conv2b = nn.Conv1d(
            self.recurrent_units,
            self.recurrent_units,
            kernel_size=2,
            stride=3,
            padding=0,
        )

        self.pool = nn.MaxPool1d(3, stride=2)
        self.adaptive_pool = nn.AdaptiveMaxPool1d(1)
        self.dense = nn.Linear(self.recurrent_units + self.features_size, self.nb_classes)

        self.loss_fn = nn.BCEWithLogitsLoss()

    def forward(self, inputs: torch.Tensor, labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        inputs, features = self.split_inputs(inputs)
        x = self.embed_inputs(inputs)
        x = x.transpose(1, 2)
        x = self.initial_conv(x)

        # Block 1
        shortcut = x
        x = F.relu(self.conv1a(x))
        x = F.relu(self.conv1b(x))

        # Adaptive residual (handle size mismatch)
        if x.size(2) < shortcut.size(2):
            shortcut = F.adaptive_max_pool1d(shortcut, x.size(2))
        x = x + shortcut
        x = self.pool(x)

        # Block 2
        shortcut = x
        x = F.relu(self.conv2a(x))
        x = F.relu(self.conv2b(x))

        if x.size(2) < shortcut.size(2):
            shortcut = F.adaptive_max_pool1d(shortcut, x.size(2))
        elif x.size(2) > shortcut.size(2):
            x = F.adaptive_max_pool1d(x, shortcut.size(2))
        x = x + shortcut

        x = self.adaptive_pool(x)
        x = x.squeeze(-1)
        x = self.join_features(x, features)
        logits = self.dense(x)

        outputs = {"logits": logits}
        if labels is not None:
            loss = self.loss_fn(logits, labels.float())
            outputs["loss"] = loss
        return outputs


class bert(BaseTextClassifier):
    """
    BERT/Transformer-based text classifier.
    """

    name = "bert"

    def __init__(
        self,
        model_config,
        training_config,
        load_pretrained_weights=True,
        local_path=None,
    ):
        super().__init__(model_config, training_config)

        transformer_name = model_config.transformer_name or DEFAULT_TRANSFORMER_NAME
        # without its pretrained weights when the weights of the trained model are loaded next, the
        # configuration of the transformer being then the one the model saved in local_path
        self.transformer = load_transformer(transformer_name, load_pretrained_weights, local_path)

        hidden_size = self.transformer.config.hidden_size

        # not every transformer takes segment ids (DistilBERT, ModernBERT)
        self.accepts_token_type_ids = "token_type_ids" in inspect.signature(self.transformer.forward).parameters

        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_size + self.features_size, self.nb_classes)

        self.loss_fn = nn.BCEWithLogitsLoss()

        # A model trained by DeLFT 0.x, with TensorFlow, which is read as it was trained: its
        # classifier takes the pooled output of the transformer (the first token through the
        # dense layer of the pooler) instead of the first token itself, its transformer was
        # given no attention mask and attends the padding of the text, and the scores of the
        # classes go through a softmax.
        self.tensorflow_head = bool(getattr(model_config, "tensorflow_head", False))

    def forward(
        self, inputs: Dict[str, torch.Tensor], labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        inputs, features = self.split_inputs(inputs)
        input_ids = inputs["input_ids"]
        attention_mask = None if self.tensorflow_head else inputs.get("attention_mask", None)
        transformer_args = {"attention_mask": attention_mask}
        if self.accepts_token_type_ids and inputs.get("token_type_ids") is not None:
            transformer_args["token_type_ids"] = inputs["token_type_ids"]

        outputs = self.transformer(input_ids, **transformer_args)

        if self.tensorflow_head:
            pooled = outputs.pooler_output
        else:
            # Use CLS token representation
            pooled = outputs.last_hidden_state[:, 0, :]
        pooled = self.dropout(pooled)
        pooled = self.join_features(pooled, features)
        logits = self.classifier(pooled)

        result = {"logits": logits}
        if labels is not None:
            if self.tensorflow_head:
                # the loss of 0.x, which continues the training of such a model
                loss = F.binary_cross_entropy(self.probabilities(logits), labels.float())
            else:
                loss = self.loss_fn(logits, labels.float())
            result["loss"] = loss
        return result

    def probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        if self.tensorflow_head:
            return torch.softmax(logits, dim=-1)
        return super().probabilities(logits)


# Model registry
MODEL_REGISTRY = {
    "lstm": lstm,
    "bidLstm_simple": bidLstm_simple,
    "cnn": cnn,
    "cnn2": cnn2,
    "cnn3": cnn3,
    "lstm_cnn": lstm_cnn,
    "gru": gru,
    "gru_simple": gru_simple,
    "gru_lstm": gru_lstm,
    "dpcnn": dpcnn,
    "bert": bert,
}

# List of available architectures for external use
architectures = list(MODEL_REGISTRY.keys())


def getModel(model_config, training_config, load_pretrained_weights=True, local_path=None):
    """
    Get a model instance by architecture name.

    Args:
        model_config: Model configuration
        training_config: Training configuration
        load_pretrained_weights: Whether to load pretrained transformer weights
        local_path: the directory of the trained model being loaded, whose saved transformer configuration is used

    Returns:
        Model instance
    """
    architecture = model_config.architecture

    if architecture not in MODEL_REGISTRY:
        raise ValueError(f"Unknown architecture: {architecture}. Available: {list(MODEL_REGISTRY.keys())}")

    model_class = MODEL_REGISTRY[architecture]

    if architecture == "bert":
        return model_class(model_config, training_config, load_pretrained_weights, local_path)
    model = model_class(model_config, training_config)
    init_like_keras(model)
    return model


def init_like_keras(model):
    """
    Initialise the dense, convolutional and recurrent layers of ``model`` as Keras does,
    with which these architectures were tuned: Glorot uniform kernels, orthogonal
    recurrent kernels, one for each gate, and zero biases. With the PyTorch defaults,
    the GRU classifiers learnt so slowly that early stopping kept a model of the first
    epochs, which predicted the most frequent classes only (license classifier).
    Embedding layers are left as they are.
    """
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.GRU, nn.LSTM)):
            gates = 3 if isinstance(module, nn.GRU) else 4
            for name, parameter in module.named_parameters():
                if name.startswith("weight_ih"):
                    for gate in parameter.data.chunk(gates, 0):
                        nn.init.xavier_uniform_(gate)
                elif name.startswith("weight_hh"):
                    for gate in parameter.data.chunk(gates, 0):
                        nn.init.orthogonal_(gate)
                else:
                    nn.init.zeros_(parameter)
