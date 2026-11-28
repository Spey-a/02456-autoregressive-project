"""The "noisy" family predictor: p_phi(y | x_<=i).

Phase 2 needs a model that names the protein family from a PARTIAL sequence, because at
generation step i that is all there is. A classifier trained only on finished proteins has
never seen a 12-residue fragment, and its output on one is not merely inaccurate but
arbitrary -- arbitrary numbers multiplied by lambda and pushed through a softmax are worse
than no guidance at all. Hence "noisy": it must answer from prefixes of every length.

The trick that makes this cheap: a causal trunk already produces, in one forward pass, a
hidden state h_i for every position, and h_i depends on exactly x_<=i. So h_i IS a
representation of the i-th prefix. Attach a small head to all of them at once and one
95-residue protein becomes 95 labelled training examples.

The trunk is FROZEN -- its weights do not change. Two reasons:

  1. The generator and the classifier then share one representation. Guidance combines
     p_theta(x_i | x_<i) and p_phi(y | x_<=i), and they are consistent because both are
     read off the same hidden state. If the trunk drifted, they would be describing
     different models.
  2. It is Week 4's transfer-learning pattern: frozen pretrained features plus a small new
     head. Cheap to train, and it cannot damage a generator that already works.
"""

import torch.nn as nn


class FamilyHead(nn.Module):
    """Maps a trunk hidden state to logits over the protein families.

    Deliberately small. The trunk has already done the work of summarising the prefix;
    this only has to read a family out of that summary. A bigger head would mostly just
    overfit, and would make it harder to argue that what the classifier knows is what the
    GENERATOR's representation knows -- which is the point of sharing the trunk.
    """

    def __init__(self, hidden, num_classes=3, width=128, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden, width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(width, num_classes),
        )

    def forward(self, h):
        """h: (..., hidden) -> (..., num_classes).

        Shape-agnostic on purpose. In training it is handed (B, T, hidden) and returns a
        prediction for every prefix at once; in guided sampling it is handed (B*V, hidden)
        -- one row per candidate next token -- and returns one prediction each.
        """
        return self.net(h)


class GuidedGenerator(nn.Module):
    """A frozen autoregressive trunk plus a family head, kept together.

    Bundling them means one checkpoint holds everything guided sampling needs, so there is
    no way to load a head that was trained against a different generator -- a mistake that
    would produce quietly wrong guidance rather than an error.
    """

    def __init__(self, trunk, head):
        super().__init__()
        self.trunk = trunk
        self.head = head

    def freeze_trunk(self):
        for p in self.trunk.parameters():
            p.requires_grad = False
        self.trunk.eval()
        return self

    def family_logits(self, x):
        """(B, T) -> (B, T, num_classes): one family prediction per prefix."""
        return self.head(self.trunk.hidden_states(x))


def hidden_from_state(trunk, state):
    """Pull the current hidden representation out of whatever `step()` returned.

    Guided sampling needs the classifier's opinion AFTER a candidate token, which means it
    needs the hidden state that token produced. Each architecture carries a different thing
    in `state`, so this one function hides the difference and keeps sample_guided.py
    architecture-agnostic:

      GRU         state is (layers, B, H)          -> the last layer's hidden
      LSTM        state is (h, c), h as above      -> the last layer's hidden
      Transformer state is the prefix (B, t)       -> re-encode and take the last position

    Written here rather than as a method on each model so that the Phase 1 model files stay
    exactly as they were.
    """
    if isinstance(state, tuple):                 # LSTM: (h, c)
        return state[0][-1]
    if state.dim() == 3:                         # GRU: (layers, B, hidden)
        return state[-1]
    return trunk.hidden_states(state)[:, -1]     # Transformer: state is the token prefix
