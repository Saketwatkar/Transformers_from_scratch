import torch.nn as nn

from layer_norm import LayerNormalization


class Decoder(nn.Module):

    def __init__(self, layers, norm):
        super().__init__()

        self.layers = nn.ModuleList(layers)
        self.norm = norm

    def forward(
        self,
        x,
        encoder_output,
        src_mask,
        tgt_mask
    ):

        for layer in self.layers:
            x = layer(
                x,
                encoder_output,
                src_mask,
                tgt_mask
            )

        return self.norm(x)