import torch
import torch.nn as nn
import math


class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, h, dropout):
        super().__init__()

        assert d_model % h == 0

        self.d_model = d_model
        self.h = h
        self.d_k = d_model // h

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def attention(query, key, value, mask, dropout):

        d_k = query.shape[-1]

        attention_scores = (query @ key.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, torch.finfo(attention_scores.dtype).min)

        attention_scores = attention_scores.softmax(dim=-1)

        if dropout is not None:
            attention_scores = dropout(attention_scores)

        output = attention_scores @ value

        return output, attention_scores

    def forward(self, q, k, v, mask):

        query = self.w_q(q)
        key = self.w_k(k)
        value = self.w_v(v)

        query = query.view(
            query.shape[0],
            query.shape[1],
            self.h,
            self.d_k
        ).transpose(1, 2)

        key = key.view(
            key.shape[0],
            key.shape[1],
            self.h,
            self.d_k
        ).transpose(1, 2)

        value = value.view(
            value.shape[0],
            value.shape[1],
            self.h,
            self.d_k
        ).transpose(1, 2)

        x, self.attention_scores = MultiHeadAttention.attention(
            query,
            key,
            value,
            mask,
            self.dropout
        )

        x = x.transpose(1, 2)

        x = x.contiguous().view(
            x.shape[0],
            x.shape[1],
            self.h * self.d_k
        )

        return self.w_o(x)