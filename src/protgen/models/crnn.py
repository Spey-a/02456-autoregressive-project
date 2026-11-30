
import torch
import torch.nn as nn

from protgen.data import FAMILIES

from .base import ARModel


class ConditionalRNN(ARModel):
    """Same trunk as RNNLM, plus a family label on every step.

    `conditional = True` is how train.py knows to pass labels to forward(); the
    unconditional models leave it False and are called as before.
    """

    conditional = True

    def __init__(self, vocab_size, num_classes=len(FAMILIES), emb_dim=32, hidden=256,
                 layers=1, cell="gru", dropout=0.0, label_dropout=0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.hidden = hidden
        self.layers = layers
        self.cell = cell.lower()
        self.label_dropout = label_dropout

        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.label_emb = nn.Embedding(num_classes + 1, emb_dim)

        rnn_cls = {"gru": nn.GRU, "lstm": nn.LSTM}[self.cell]
        self.rnn = rnn_cls(
            emb_dim, hidden, num_layers=layers, batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, vocab_size)

    @property
    def null_label(self):
        """The index that means "no family given"."""
        return self.num_classes

    def _condition(self, y):
        """(B,) labels -> (B, 1, emb_dim), broadcast over the time axis.

        The dropout fires only in training mode, so sampling always gets the label it
        was handed -- including the null label, which is how the unconditional branch is
        evaluated at generation time.
        """
        if self.training and self.label_dropout > 0:
            hidden_label = torch.rand(y.shape, device=y.device) < self.label_dropout
            y = y.masked_fill(hidden_label, self.null_label)
        return self.label_emb(y).unsqueeze(1)

    def forward(self, x, y):
        """(B, T) and (B,) -> (B, T, V)."""
        h, _ = self.rnn(self.emb(x) + self._condition(y))
        return self.out(self.drop(h))

    def hidden_states(self, x, y):
        """(B, T) and (B,) -> (B, T, hidden), for a classifier head if one is wanted."""
        h, _ = self.rnn(self.emb(x) + self._condition(y))
        return h

    def step(self, state, token, y):
        """One sampling step, extending the base contract with the label.

        ARModel.step takes (state, token); a conditional model cannot, because the
        family has to enter at every step. sample_cfg.py is written against this
        signature, and sample.py -- which calls the two-argument form -- is not used for
        this model. Stacking the conditional and unconditional halves into one batch of
        2n means both branches come out of a single call.
        """
        h, new_state = self.rnn(
            self.emb(token).unsqueeze(1) + self._condition(y), state
        )
        return new_state, self.out(h.squeeze(1))
