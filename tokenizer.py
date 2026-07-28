from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer


def build_tokenizer(dataset, lang):

    tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))

    tokenizer.pre_tokenizer = Whitespace()

    trainer = WordLevelTrainer(
        special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"]
    )

    tokenizer.train_from_iterator(
        (item["translation"][lang] for item in dataset),
        trainer=trainer
    )

    tokenizer.save(f"tokenizer_{lang}.json")

    return tokenizer