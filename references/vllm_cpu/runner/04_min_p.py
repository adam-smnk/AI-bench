"""Min-p filter: drop tokens far less likely than the best one, in place.

A token stays if its probability is at least min_p times that of the row's most
likely token, so if its logit is at least max + log(min_p). Others become -inf.
idx_mapping holds the state slot of every row; min_p 0 keeps the whole row.
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, logits, idx_mapping, min_p):
        threshold = logits.amax(dim=-1) + torch.log(min_p[idx_mapping])
        return logits.masked_fill_(logits < threshold[:, None], float("-inf"))
