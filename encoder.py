import torch.nn as nn

from layer_norm import LayerNormalization


class Encoder(nn.Module):

    def __init__(self, layers, norm):
        super().__init__()

        self.layers = nn.ModuleList(layers)
        self.norm = norm

    def forward(self, x, mask):

        for layer in self.layers:
            x = layer(x, mask)

        return self.norm(x)