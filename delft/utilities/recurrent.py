"""
Recurrent layers with the dropout of the Keras ones.

The ``dropout`` of the PyTorch recurrent layers only acts between stacked layers: a
single-layer one has none. Keras has two, of the inputs (``dropout``) and of the previous
hidden state (``recurrent_dropout``), on their way into the gates.
"""

import torch
import torch.nn as nn


def reverse_padded(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Reverses each sequence of ``x`` [batch, steps, size] over its first ``lengths`` steps, leaving
    the padding after them in place."""
    steps = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
    lengths = lengths.to(x.device).unsqueeze(1)
    index = torch.where(steps < lengths, lengths - 1 - steps, steps)
    return x.gather(1, index.unsqueeze(-1).expand_as(x))


class _KerasDropout:
    """
    The dropouts of Keras for a single-layer, batch-first nn.LSTM or nn.GRU.

    Each gate has its own mask of the inputs and of the previous hidden state, drawn for
    each sequence and direction and kept over all the steps. In training this runs the
    recurrence step by step to apply them; in evaluation, or with nothing to drop, it is
    the PyTorch layer, with the same parameters, so the saved weights do not change.
    """

    gates: int

    def __init__(
        self, input_size: int, hidden_size: int, input_dropout: float = 0.0, recurrent_dropout: float = 0.0, **kwargs
    ):
        super().__init__(input_size, hidden_size, **kwargs)
        if self.num_layers != 1 or not self.batch_first:
            raise ValueError(f"{type(self).__name__} supports a single batch-first layer only")
        self.input_dropout = input_dropout
        self.recurrent_dropout = recurrent_dropout

    def forward(self, input, hx=None):
        drops = 0 < self.input_dropout < 1 or 0 < self.recurrent_dropout < 1
        if not (self.training and drops) or hx is not None:
            return super().forward(input, hx)
        packed = isinstance(input, nn.utils.rnn.PackedSequence)
        if packed:
            x, lengths = nn.utils.rnn.pad_packed_sequence(input, batch_first=True)
        else:
            x = input
            lengths = torch.full((x.shape[0],), x.shape[1], dtype=torch.long)
        output, last = self._run_direction(x, lengths, "")
        outputs, lasts = [output], [last]
        if self.bidirectional:
            output, last = self._run_direction(reverse_padded(x, lengths), lengths, "_reverse")
            outputs.append(reverse_padded(output, lengths))
            lasts.append(last)
        output = torch.cat(outputs, dim=-1)
        # one tensor [directions, batch, size] for each state of the layer
        last = tuple(torch.stack(states) for states in zip(*lasts))
        if packed:
            output = nn.utils.rnn.pack_padded_sequence(output, lengths, batch_first=True, enforce_sorted=False)
        return output, self._final_state(last)

    def _masks(self, x: torch.Tensor, size: int, rate: float) -> torch.Tensor:
        """A mask [gates, batch, size], scaled to keep the expected value."""
        if not 0 < rate < 1:
            return x.new_ones(self.gates, x.shape[0], size)
        keep = 1 - rate
        return torch.bernoulli(x.new_full((self.gates, x.shape[0], size), keep)) / keep

    def _gate_inputs(self, x: torch.Tensor, suffix: str) -> torch.Tensor:
        """What the inputs bring to each gate, at every step: [batch, steps, gates * size]."""
        weight = getattr(self, "weight_ih_l0" + suffix)
        bias = getattr(self, "bias_ih_l0" + suffix)
        if not 0 < self.input_dropout < 1:
            return nn.functional.linear(x, weight, bias)
        masks = self._masks(x, self.input_size, self.input_dropout)
        gates = [
            nn.functional.linear(x * mask.unsqueeze(1), gate_weight)
            for mask, gate_weight in zip(masks, weight.chunk(self.gates, 0))
        ]
        return torch.cat(gates, dim=-1) + bias

    def _run_direction(self, x: torch.Tensor, lengths: torch.Tensor, suffix: str):
        """The outputs of one direction, zero over the padding, and its states after the last real step."""
        batch_size, steps, _ = x.shape
        size = self.hidden_size
        weight_hh = getattr(self, "weight_hh_l0" + suffix).view(self.gates, size, size).transpose(1, 2)
        bias_hh = getattr(self, "bias_hh_l0" + suffix).view(self.gates, 1, size)
        # [steps, gates, batch, size]
        inputs = self._gate_inputs(x, suffix).view(batch_size, steps, self.gates, size).permute(1, 2, 0, 3)
        masks = self._masks(x, size, self.recurrent_dropout)

        state = self._initial_state(x.new_zeros(batch_size, size))
        states = []
        for step_inputs in inputs.unbind(0):
            # the dropped previous hidden state through the recurrent weights of each gate
            recurrent = torch.baddbmm(bias_hh, state[0].unsqueeze(0) * masks, weight_hh)
            state = self._step(step_inputs, recurrent, state)
            states.append(state)

        states = [torch.stack(values, dim=1) for values in zip(*states)]
        rows = torch.arange(batch_size, device=x.device)
        last = (lengths.clamp(min=1) - 1).to(x.device)
        valid = torch.arange(steps, device=x.device).unsqueeze(0) < lengths.to(x.device).unsqueeze(1)
        output = states[0] * valid.unsqueeze(-1).to(states[0].dtype)
        return output, tuple(values[rows, last] for values in states)


class KerasDropoutLSTM(_KerasDropout, nn.LSTM):
    """A single-layer nn.LSTM with the input and recurrent dropouts of the Keras LSTM."""

    gates = 4

    def _initial_state(self, zeros):
        return zeros, zeros

    def _final_state(self, last):
        return last

    def _step(self, inputs, recurrent, state):
        input_gate, forget_gate, cell, output_gate = (inputs + recurrent).unbind(0)
        c = torch.sigmoid(forget_gate) * state[1] + torch.sigmoid(input_gate) * torch.tanh(cell)
        return torch.sigmoid(output_gate) * torch.tanh(c), c


class KerasDropoutGRU(_KerasDropout, nn.GRU):
    """
    A single-layer nn.GRU with the input and recurrent dropouts of the Keras GRU.

    The masks only act on the way into the gates: the hidden state that the update gate
    carries over to the next step is not dropped.
    """

    gates = 3

    def _initial_state(self, zeros):
        return (zeros,)

    def _final_state(self, last):
        return last[0]

    def _step(self, inputs, recurrent, state):
        reset = torch.sigmoid(inputs[0] + recurrent[0])
        update = torch.sigmoid(inputs[1] + recurrent[1])
        new = torch.tanh(inputs[2] + reset * recurrent[2])
        return (update * state[0] + (1 - update) * new,)
