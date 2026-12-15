"""CTS doubles policy and on-policy training primitives for fresh overnight runs."""
import torch
from torch import nn
from torch.nn import functional as F

CTS_VERSION = "cts-joint-ppo/1"


class CtsPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        width = 160
        self.low = nn.Embedding(128, width)
        self.high = nn.Embedding(256, width)
        self.fields = nn.Parameter(torch.empty(8, width))
        nn.init.normal_(self.fields, std=0.1)
        self.numeric = nn.Linear(18, width)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(width, 5, 640, dropout=0, activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(4)
        )
        self.value = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        self.policy = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 320),
                                    nn.GELU(), nn.Linear(320, 1))

    def embed(self, categories, numeric):
        fields = self.low(categories[..., 0]) + self.high(categories[..., 1])
        return (fields * self.fields).sum(-2) + self.numeric(numeric)

    def forward(self, state_cat, state_num, state_mask, action_cat, action_num, action_mask):
        state = self.embed(state_cat, state_num)
        for block in self.blocks:
            state = block(state, src_key_padding_mask=~state_mask)
        context = state[:, 0]
        pairs = self.embed(action_cat, action_num)
        logits = self.policy(pairs + context[:, None]).squeeze(-1)
        return self.value(context).squeeze(-1), logits.masked_fill(~action_mask, -torch.inf)


def trajectory_targets(values, terminal_score, decay=0.95):
    """GAE over consecutive decisions of one seat in one completed game."""
    advantages = [0.0] * len(values)
    following = terminal_score
    carry = 0.0
    for index in reversed(range(len(values))):
        carry = following - values[index] + decay * carry
        advantages[index] = carry
        following = values[index]
    return advantages, [v + a for v, a in zip(values, advantages)]


def ppo_loss(value_logits, logits, selected, old_log_probability, advantage, target):
    policy = torch.distributions.Categorical(logits=logits)
    ratio = (policy.log_prob(selected) - old_log_probability).exp()
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
    value_loss = F.mse_loss(value_logits.sigmoid(), target)
    return -surrogate.mean() + 0.5 * value_loss - 0.01 * policy.entropy().mean()
