import sys
import torch
from tokenizers import Tokenizer

import config
from build_transformer import build_transformer
from mask_utils import causal_mask


def translate(sentence, checkpoint_epoch=None):
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    tokenizer_src = Tokenizer.from_file(config.TOKENIZER_FILE.format(config.LANG_SRC))
    tokenizer_tgt = Tokenizer.from_file(config.TOKENIZER_FILE.format(config.LANG_TGT))

    model = build_transformer(
        src_vocab_size=tokenizer_src.get_vocab_size(),
        tgt_vocab_size=tokenizer_tgt.get_vocab_size(),
        src_seq_len=config.SEQ_LEN,
        tgt_seq_len=config.SEQ_LEN,
    ).to(device)

    if checkpoint_epoch is None:
        # default to the last epoch trained
        checkpoint_epoch = f"{config.NUM_EPOCHS - 1:02d}"
    model_filename = config.get_weights_file_path(checkpoint_epoch)
    state = torch.load(model_filename, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    sos_idx = tokenizer_tgt.token_to_id("[SOS]")
    eos_idx = tokenizer_tgt.token_to_id("[EOS]")
    pad_idx = tokenizer_src.token_to_id("[PAD]")

    with torch.no_grad():
        src_tokens = tokenizer_src.encode(sentence).ids

        enc_num_padding_tokens = config.SEQ_LEN - len(src_tokens) - 2
        if enc_num_padding_tokens < 0:
            raise ValueError(f"Sentence too long for seq_len={config.SEQ_LEN}")

        encoder_input = torch.cat(
            [
                torch.tensor([sos_idx], dtype=torch.int64),
                torch.tensor(src_tokens, dtype=torch.int64),
                torch.tensor([eos_idx], dtype=torch.int64),
                torch.tensor([pad_idx] * enc_num_padding_tokens, dtype=torch.int64),
            ]
        ).unsqueeze(0).to(device)

        encoder_mask = (encoder_input != pad_idx).unsqueeze(0).unsqueeze(0).int().to(device)

        encoder_output = model.encode(encoder_input, encoder_mask)
        decoder_input = torch.empty(1, 1).fill_(sos_idx).type_as(encoder_input).to(device)

        while decoder_input.size(1) < config.SEQ_LEN:
            decoder_mask = causal_mask(decoder_input.size(1)).type_as(encoder_mask).to(device)

            out = model.decode(decoder_input, encoder_output, encoder_mask, decoder_mask)
            prob = model.project(out[:, -1])
            _, next_word = torch.max(prob, dim=1)

            decoder_input = torch.cat(
                [decoder_input, torch.empty(1, 1).type_as(encoder_input).fill_(next_word.item()).to(device)],
                dim=1,
            )

            if next_word.item() == eos_idx:
                break

        output_tokens = decoder_input.squeeze(0).detach().cpu().numpy()
        return tokenizer_tgt.decode(output_tokens)


if __name__ == "__main__":
    text = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "Hello, how are you?"
    print(f"SOURCE:    {text}")
    print(f"PREDICTED: {translate(text)}")
