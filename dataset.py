import torch
from torch.utils.data import Dataset

from mask_utils import causal_mask


class BilingualDataset(Dataset):

    def __init__(self, dataset, tokenizer_src, tokenizer_tgt, seq_len):
        self.dataset = dataset
        self.tokenizer_src = tokenizer_src
        self.tokenizer_tgt = tokenizer_tgt
        self.seq_len = seq_len

        self.sos_token = torch.tensor([tokenizer_tgt.token_to_id("[SOS]")], dtype=torch.int64)
        self.eos_token = torch.tensor([tokenizer_tgt.token_to_id("[EOS]")], dtype=torch.int64)
        self.pad_token = torch.tensor([tokenizer_tgt.token_to_id("[PAD]")], dtype=torch.int64)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):

        sample = self.dataset[index]

        src_text = sample["translation"]["en"]
        tgt_text = sample["translation"]["de"]

        src_tokens = self.tokenizer_src.encode(src_text).ids
        tgt_tokens = self.tokenizer_tgt.encode(tgt_text).ids

        # -2 for SOS and EOS, -1 for SOS only (decoder input has no EOS, label has no SOS)
        enc_num_padding_tokens = self.seq_len - len(src_tokens) - 2
        dec_num_padding_tokens = self.seq_len - len(tgt_tokens) - 1

        if enc_num_padding_tokens < 0 or dec_num_padding_tokens < 0:
            raise ValueError(
                f"Sentence too long for seq_len={self.seq_len} "
                f"(src_tokens={len(src_tokens)}, tgt_tokens={len(tgt_tokens)}). "
                "Either increase seq_len or filter out long sentences."
            )

        encoder_input = torch.cat(
            [
                self.sos_token,
                torch.tensor(src_tokens, dtype=torch.int64),
                self.eos_token,
                torch.tensor([self.pad_token] * enc_num_padding_tokens, dtype=torch.int64),
            ]
        )

        decoder_input = torch.cat(
            [
                self.sos_token,
                torch.tensor(tgt_tokens, dtype=torch.int64),
                torch.tensor([self.pad_token] * dec_num_padding_tokens, dtype=torch.int64),
            ]
        )

        label = torch.cat(
            [
                torch.tensor(tgt_tokens, dtype=torch.int64),
                self.eos_token,
                torch.tensor([self.pad_token] * dec_num_padding_tokens, dtype=torch.int64),
            ]
        )

        assert encoder_input.size(0) == self.seq_len
        assert decoder_input.size(0) == self.seq_len
        assert label.size(0) == self.seq_len

        # (1, 1, seq_len) -> broadcasts over (batch, heads, seq_len, seq_len)
        encoder_mask = (encoder_input != self.pad_token).unsqueeze(0).unsqueeze(0).int()

        # (1, seq_len, seq_len): padding mask AND causal mask combined
        decoder_mask = (decoder_input != self.pad_token).unsqueeze(0).int() & causal_mask(self.seq_len)

        return {
            "encoder_input": encoder_input,
            "decoder_input": decoder_input,
            "encoder_mask": encoder_mask,
            "decoder_mask": decoder_mask,
            "label": label,
            "src_text": src_text,
            "tgt_text": tgt_text,
        }
