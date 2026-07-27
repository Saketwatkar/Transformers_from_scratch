import torch.nn as nn

from attention import MultiHeadAttention
from feed_forward import FeedForwardBlock
from residual_connection import ResidualConnection


class EncoderBlock(nn.Module):

    def __init__(
        self,
        attention_block,
        feed_forward_block,
        dropout
    ):
        super().__init__()

        self.attention_block = attention_block
        self.feed_forward_block = feed_forward_block

        self.residual_connections = nn.ModuleList(
            [
                ResidualConnection(dropout),
                ResidualConnection(dropout)
            ]
        )

    def forward(self, x, src_mask):

        x = self.residual_connections[0](
            x,
            lambda x: self.attention_block(
                x,
                x,
                x,
                src_mask
            )
        )

        x = self.residual_connections[1](
            x,
            self.feed_forward_block
        )

        return x