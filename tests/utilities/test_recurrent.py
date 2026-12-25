import pytest
import torch
import torch.nn as nn

from delft.sequenceLabelling.models import run_masked_lstm
from delft.utilities.recurrent import KerasDropoutGRU, KerasDropoutLSTM

LAYERS = [(KerasDropoutLSTM, nn.LSTM), (KerasDropoutGRU, nn.GRU)]


def _layer(layer_class, bidirectional=True, **dropouts):
    torch.manual_seed(0)
    return layer_class(5, 3, batch_first=True, bidirectional=bidirectional, **dropouts)


def _inputs():
    torch.manual_seed(1)
    mask = torch.tensor([[True] * 7, [True] * 4 + [False] * 3, [True] + [False] * 6])
    return torch.randn(3, 7, 5), mask


@pytest.mark.parametrize("layer_class, torch_class", LAYERS)
class TestKerasDropoutLayers:
    @pytest.mark.parametrize("bidirectional", [True, False])
    def test_should_run_the_recurrence_of_pytorch_when_nothing_is_dropped(
        self, layer_class, torch_class, bidirectional
    ):
        # a rate too small to drop anything still goes through the step by step recurrence
        layer = _layer(layer_class, bidirectional, input_dropout=1e-12, recurrent_dropout=1e-12)
        reference = torch_class(5, 3, batch_first=True, bidirectional=bidirectional)
        reference.load_state_dict(layer.state_dict())
        x, mask = _inputs()
        layer.train()
        output, state = layer(x)
        expected_output, expected_state = reference(x)
        torch.testing.assert_close(output, expected_output)
        torch.testing.assert_close(state, expected_state)
        torch.testing.assert_close(run_masked_lstm(layer, x, mask), run_masked_lstm(reference, x, mask))

    @pytest.mark.parametrize("dropout", ["input_dropout", "recurrent_dropout"])
    def test_should_drop_in_training_only(self, layer_class, torch_class, dropout):
        layer = _layer(layer_class, **{dropout: 0.5})
        x, mask = _inputs()
        layer.eval()
        expected = run_masked_lstm(layer, x, mask)
        torch.testing.assert_close(run_masked_lstm(layer, x, mask), expected)
        layer.train()
        assert not torch.allclose(run_masked_lstm(layer, x, mask), expected)

    def test_recurrent_dropout_should_leave_the_first_step_as_it_is(self, layer_class, torch_class):
        # there is no previous state to drop
        layer = _layer(layer_class, bidirectional=False, recurrent_dropout=0.5)
        x, _ = _inputs()
        dropped = layer(x)[0]
        layer.eval()
        expected = layer(x)[0]
        torch.testing.assert_close(dropped[:, 0], expected[:, 0])
        assert not torch.allclose(dropped[:, 1:], expected[:, 1:])

    def test_should_leave_the_padding_at_zero(self, layer_class, torch_class):
        layer = _layer(layer_class, input_dropout=0.5, recurrent_dropout=0.5)
        x, mask = _inputs()
        assert torch.count_nonzero(run_masked_lstm(layer, x, mask)[~mask]) == 0

    def test_should_keep_the_parameters_of_pytorch(self, layer_class, torch_class):
        reference = torch_class(5, 3, batch_first=True, bidirectional=True)
        assert list(_layer(layer_class, recurrent_dropout=0.5).state_dict()) == list(reference.state_dict())

    def test_should_refuse_stacked_layers(self, layer_class, torch_class):
        with pytest.raises(ValueError):
            layer_class(5, 3, num_layers=2, batch_first=True)
