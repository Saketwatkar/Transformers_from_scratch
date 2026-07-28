from pathlib import Path

# Model Configuration
# NOTE: SRC_VOCAB_SIZE / TGT_VOCAB_SIZE are placeholders. train.py overwrites
# these at runtime with tokenizer.get_vocab_size() once the tokenizers are
# built, since the real vocab size depends on your training data.
SRC_VOCAB_SIZE = 10000
TGT_VOCAB_SIZE = 10000

D_MODEL = 512
NUM_HEADS = 8

NUM_ENCODER_LAYERS = 6
NUM_DECODER_LAYERS = 6

D_FF = 2048
DROPOUT = 0.1

SEQ_LEN = 100
MAX_SEQ_LEN = SEQ_LEN

# Data
LANG_SRC = "en"
LANG_TGT = "de"
DATASET_NAME = "opus_books"
DATASET_CONFIG = "de-en"
TOKENIZER_FILE = "tokenizer_{0}.json"

# Training
BATCH_SIZE = 32
NUM_EPOCHS = 1
MAX_EXAMPLES = 500  # cap dataset size for a fast test run; raise this for real training
LR = 1e-4
PAD_TOKEN = "[PAD]"

# Checkpointing
MODEL_FOLDER = "weights"
MODEL_BASENAME = "tmodel_"
PRELOAD = None  # set to an epoch string e.g. "05" to resume from a checkpoint


def get_weights_file_path(epoch):
    model_folder = MODEL_FOLDER
    model_filename = f"{MODEL_BASENAME}{epoch}.pt"
    Path(model_folder).mkdir(parents=True, exist_ok=True)
    return str(Path(model_folder) / model_filename)
