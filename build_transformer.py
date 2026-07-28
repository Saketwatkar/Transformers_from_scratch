from attention import MultiHeadAttention
from decoder import Decoder
from decoder_block import DecoderBlock
from embeddings import InputEmbeddings
from encoder import Encoder
from encoder_block import EncoderBlock
from feed_forward import FeedForwardBlock
from layer_norm import LayerNormalization
from positional_encoding import PositionalEncoding
from transformer import Transformer

import config
import torch.nn as nn


def build_transformer(
    src_vocab_size=None,
    tgt_vocab_size=None,
    src_seq_len=None,
    tgt_seq_len=None,
):
    # Fall back to config defaults, but callers should pass the *real*
    # vocab sizes coming from the trained tokenizers (config's values are
    # just placeholders).
    src_vocab_size = src_vocab_size or config.SRC_VOCAB_SIZE
    tgt_vocab_size = tgt_vocab_size or config.TGT_VOCAB_SIZE
    src_seq_len = src_seq_len or config.MAX_SEQ_LEN
    tgt_seq_len = tgt_seq_len or config.MAX_SEQ_LEN

    src_embed = InputEmbeddings(
        config.D_MODEL,
        src_vocab_size
    )

    tgt_embed = InputEmbeddings(
        config.D_MODEL,
        tgt_vocab_size
    )

    src_pos = PositionalEncoding(
        config.D_MODEL,
        src_seq_len,
        config.DROPOUT
    )

    tgt_pos = PositionalEncoding(
        config.D_MODEL,
        tgt_seq_len,
        config.DROPOUT
    )

    encoder_blocks = []

    for _ in range(config.NUM_ENCODER_LAYERS):

        attention = MultiHeadAttention(
            config.D_MODEL,
            config.NUM_HEADS,
            config.DROPOUT
        )

        ff = FeedForwardBlock(
            config.D_MODEL,
            config.D_FF,
            config.DROPOUT
        )

        encoder_blocks.append(
            EncoderBlock(
                attention,
                ff,
                config.DROPOUT
            )
        )

    decoder_blocks = []

    for _ in range(config.NUM_DECODER_LAYERS):

        self_attention = MultiHeadAttention(
            config.D_MODEL,
            config.NUM_HEADS,
            config.DROPOUT
        )

        cross_attention = MultiHeadAttention(
            config.D_MODEL,
            config.NUM_HEADS,
            config.DROPOUT
        )

        ff = FeedForwardBlock(
            config.D_MODEL,
            config.D_FF,
            config.DROPOUT
        )

        decoder_blocks.append(
            DecoderBlock(
                self_attention,
                cross_attention,
                ff,
                config.DROPOUT
            )
        )

    encoder = Encoder(
        nn.ModuleList(encoder_blocks),
        LayerNormalization()
    )

    decoder = Decoder(
        nn.ModuleList(decoder_blocks),
        LayerNormalization()
    )

    projection = nn.Linear(
        config.D_MODEL,
        tgt_vocab_size
    )

    model = Transformer(
        encoder,
        decoder,
        src_embed,
        tgt_embed,
        src_pos,
        tgt_pos,
        projection
    )

    # Xavier init for all params with more than 1 dim, as in the original paper
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    return model