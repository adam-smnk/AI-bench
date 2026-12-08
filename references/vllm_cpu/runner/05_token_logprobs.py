"""Log-probabilities of selected tokens of every row, in f32."""

import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, logits, token_ids):
        logprobs = torch.log_softmax(logits, dim=-1, dtype=torch.float32)
        return logprobs.gather(-1, token_ids)
