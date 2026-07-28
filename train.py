import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from pathlib import Path
from tqdm import tqdm

from datasets import load_dataset

import config
from tokenizer import build_tokenizer
from dataset import BilingualDataset
from build_transformer import build_transformer


def get_or_build_tokenizer(dataset, lang):
    tokenizer_path = Path(config.TOKENIZER_FILE.format(lang))
    if tokenizer_path.exists():
        from tokenizers import Tokenizer
        return Tokenizer.from_file(str(tokenizer_path))
    return build_tokenizer(dataset, lang)


def get_dataset():
    raw_dataset = load_dataset(
        config.DATASET_NAME,
        config.DATASET_CONFIG,
        split="train",
    )

    tokenizer_src = get_or_build_tokenizer(raw_dataset, config.LANG_SRC)
    tokenizer_tgt = get_or_build_tokenizer(raw_dataset, config.LANG_TGT)

    # Drop sentence pairs that don't fit in seq_len (leaves room for SOS/EOS)
    def fits(item):
        src_len = len(tokenizer_src.encode(item["translation"][config.LANG_SRC]).ids)
        tgt_len = len(tokenizer_tgt.encode(item["translation"][config.LANG_TGT]).ids)
        return src_len <= config.SEQ_LEN - 2 and tgt_len <= config.SEQ_LEN - 1

    raw_dataset = raw_dataset.filter(fits)
    raw_dataset = raw_dataset.select(range(min(config.MAX_EXAMPLES, len(raw_dataset))))
    print(f"Dataset size after length filtering: {len(raw_dataset)}")

    # 90/10 train/val split
    train_size = int(0.9 * len(raw_dataset))
    val_size = len(raw_dataset) - train_size
    train_raw, val_raw = random_split(raw_dataset, [train_size, val_size])

    train_ds = BilingualDataset(train_raw, tokenizer_src, tokenizer_tgt, config.SEQ_LEN)
    val_ds = BilingualDataset(val_raw, tokenizer_src, tokenizer_tgt, config.SEQ_LEN)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    return train_loader, val_loader, tokenizer_src, tokenizer_tgt


def greedy_decode(model, encoder_input, encoder_mask, tokenizer_tgt, max_len, device):
    sos_idx = tokenizer_tgt.token_to_id("[SOS]")
    eos_idx = tokenizer_tgt.token_to_id("[EOS]")

    encoder_output = model.encode(encoder_input, encoder_mask)
    decoder_input = torch.empty(1, 1).fill_(sos_idx).type_as(encoder_input).to(device)

    while decoder_input.size(1) < max_len:
        from mask_utils import causal_mask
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

    return decoder_input.squeeze(0)


def run_validation(model, val_loader, tokenizer_tgt, max_len, device, num_examples=2):
    model.eval()
    count = 0
    with torch.no_grad():
        for batch in val_loader:
            count += 1
            encoder_input = batch["encoder_input"].to(device)
            encoder_mask = batch["encoder_mask"].to(device)

            assert encoder_input.size(0) == 1, "Validation batch size must be 1"

            model_out = greedy_decode(model, encoder_input, encoder_mask, tokenizer_tgt, max_len, device)
            model_out_text = tokenizer_tgt.decode(model_out.detach().cpu().numpy())

            print(f"\n{'SOURCE:':>12} {batch['src_text'][0]}")
            print(f"{'TARGET:':>12} {batch['tgt_text'][0]}")
            print(f"{'PREDICTED:':>12} {model_out_text}")

            if count >= num_examples:
                break
    model.train()


def train_model():
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Using device: {device}")

    Path(config.MODEL_FOLDER).mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, tokenizer_src, tokenizer_tgt = get_dataset()

    model = build_transformer(
        src_vocab_size=tokenizer_src.get_vocab_size(),
        tgt_vocab_size=tokenizer_tgt.get_vocab_size(),
        src_seq_len=config.SEQ_LEN,
        tgt_seq_len=config.SEQ_LEN,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.LR, eps=1e-9)

    initial_epoch = 0
    global_step = 0

    if config.PRELOAD is not None:
        model_filename = config.get_weights_file_path(config.PRELOAD)
        print(f"Preloading model {model_filename}")
        state = torch.load(model_filename, map_location=device)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        initial_epoch = state["epoch"] + 1
        global_step = state["global_step"]

    pad_idx = tokenizer_tgt.token_to_id("[PAD]")
    loss_fn = nn.CrossEntropyLoss(ignore_index=pad_idx, label_smoothing=0.1).to(device)

    for epoch in range(initial_epoch, config.NUM_EPOCHS):
        model.train()
        batch_iterator = tqdm(train_loader, desc=f"Epoch {epoch:02d}")

        for batch in batch_iterator:
            encoder_input = batch["encoder_input"].to(device)
            decoder_input = batch["decoder_input"].to(device)
            encoder_mask = batch["encoder_mask"].to(device)
            decoder_mask = batch["decoder_mask"].to(device)
            label = batch["label"].to(device)

            encoder_output = model.encode(encoder_input, encoder_mask)
            decoder_output = model.decode(decoder_input, encoder_output, encoder_mask, decoder_mask)
            proj_output = model.project(decoder_output)

            loss = loss_fn(
                proj_output.view(-1, tokenizer_tgt.get_vocab_size()),
                label.view(-1),
            )
            batch_iterator.set_postfix({"loss": f"{loss.item():6.3f}"})

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            global_step += 1

        run_validation(model, val_loader, tokenizer_tgt, config.SEQ_LEN, device)

        model_filename = config.get_weights_file_path(f"{epoch:02d}")
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "global_step": global_step,
            },
            model_filename,
        )


if __name__ == "__main__":
    train_model()
