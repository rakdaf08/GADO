"""Shared IndoBART tokenization and generation for train/evaluate/predict.

The upstream tokenizer uses SentencePiece ids directly, unlike mBART's
standard tokenizer. Do not replace it with AutoTokenizer or MBartTokenizer.
Source: indobenchmark/indobenchmark-toolkit, src/indobenchmark/tokenization_indonlg.py.
"""

import os
import shutil
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import sentencepiece as spm
import torch
from transformers import PreTrainedTokenizer

MODEL = "indobenchmark/indobart-v2"
LANG_TOKENS = {"jav": "[javanese]", "sun": "[sundanese]", "min": "[minangkabau]"}


class MTTokenizer(PreTrainedTokenizer):
    """Modern HF adapter preserving IndoNLG's native SentencePiece ids.

    Pretraining provides tags only for jav/sun/ind. Minang receives id 40004,
    immediately after the original vocabulary; its embedding is initialized
    when model.resize_token_embeddings() runs, and learned during fine-tuning.
    The old toolkit depends on removed HF private APIs; this small adapter
    uses public interfaces so Python 3.13/modern tokenizers wheels work.
    """

    vocab_files_names = {"vocab_file": "sentencepiece.bpe.model"}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, vocab_file, **kwargs):
        self.vocab_file = str(vocab_file)
        self.sp_model = spm.SentencePieceProcessor(model_file=self.vocab_file)
        self.special_tokens_to_ids = {"[javanese]": 40000, "[sundanese]": 40001,
                                     "[indonesian]": 40002, "<mask>": 40003, "[minangkabau]": 40004}
        self.special_ids_to_tokens = {v: k for k, v in self.special_tokens_to_ids.items()}
        self.indonesian_token_id = 40002
        # Ignore obsolete toolkit constructor options in older saved tokenizers.
        kwargs.pop("decode_special_token", None)
        extra = kwargs.pop("additional_special_tokens", [])
        defaults = dict(bos_token="<s>", eos_token="</s>", unk_token="<unk>",
                        pad_token="<pad>", mask_token="<mask>", clean_up_tokenization_spaces=False)
        defaults.update(kwargs)
        super().__init__(additional_special_tokens=list(dict.fromkeys(
            [str(t) for t in extra] + list(self.special_tokens_to_ids))), **defaults)

    @property
    def vocab_size(self):
        return max(self.sp_model.get_piece_size(), max(self.special_ids_to_tokens) + 1)

    def get_vocab(self):
        vocab = {self.sp_model.id_to_piece(i): i for i in range(self.sp_model.get_piece_size())}
        vocab.update(self.special_tokens_to_ids)
        vocab.update(self.added_tokens_encoder)
        return vocab

    def _tokenize(self, text):
        return self.sp_model.encode(text.lower(), out_type=str)

    def _convert_token_to_id(self, token):
        return self.special_tokens_to_ids.get(token, self.sp_model.piece_to_id(token))

    def _convert_id_to_token(self, index):
        return self.special_ids_to_tokens[index] if index in self.special_ids_to_tokens else self.sp_model.id_to_piece(index)

    def convert_tokens_to_string(self, tokens):
        parts, pieces = [], []
        for token in tokens:
            if token in self.all_special_tokens:
                if pieces:
                    parts.append(self.sp_model.decode(pieces))
                    pieces = []
                parts.append(token)
            else:
                pieces.append(token)
        if pieces:
            parts.append(self.sp_model.decode(pieces))
        return " ".join(parts)

    def save_vocabulary(self, save_directory, filename_prefix=None):
        out = Path(save_directory) / ((filename_prefix + "-" if filename_prefix else "") + "sentencepiece.bpe.model")
        out.parent.mkdir(parents=True, exist_ok=True)
        if Path(self.vocab_file).resolve() != out.resolve():
            shutil.copyfile(self.vocab_file, out)
        return (str(out),)


def load_tokenizer(model_name_or_path=MODEL, **kwargs):
    return MTTokenizer.from_pretrained(str(model_name_or_path), **kwargs)


def encode_source(tokenizer, text: str, lang: str, max_length: int) -> list[int]:
    if lang not in LANG_TOKENS:
        raise ValueError(f"Unsupported language: {lang}")
    if max_length < 4:
        raise ValueError("max_length must be at least 4")
    content = tokenizer.encode(text, add_special_tokens=False)[:max_length - 3]
    return [tokenizer.bos_token_id] + content + [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids(LANG_TOKENS[lang])]


def encode_target(tokenizer, text: str, max_length: int) -> list[int]:
    content = tokenizer.encode(text, add_special_tokens=False)[:max_length - 2]
    return [tokenizer.bos_token_id] + content + [tokenizer.eos_token_id]


def configure_model(model, tokenizer, beam=5, max_length=128):
    from transformers import GenerationConfig
    model.resize_token_embeddings(len(tokenizer))
    start = tokenizer.indonesian_token_id
    model.config.decoder_start_token_id = start
    model.config.pad_token_id = tokenizer.pad_token_id
    # Store decoding settings in GenerationConfig, not legacy architecture fields.
    # This prevents HF from reconstructing old summarization constraints on reload.
    model.config.forced_bos_token_id = None
    model.config.forced_eos_token_id = None
    model.config.num_beams = 1
    model.config.early_stopping = False
    model.config.no_repeat_ngram_size = 0
    model.generation_config = GenerationConfig(
        decoder_start_token_id=start, bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        forced_bos_token_id=tokenizer.bos_token_id, forced_eos_token_id=tokenizer.eos_token_id,
        num_beams=beam, max_length=max_length, min_length=0,
        no_repeat_ngram_size=0, early_stopping=beam > 1,
    )


class PairDataset(torch.utils.data.Dataset):
    def __init__(self, frame, tokenizer, max_length=128):
        self.examples = []
        for row in frame.itertuples(index=False):
            source = encode_source(tokenizer, row.source, row.lang, max_length)
            labels = encode_target(tokenizer, row.target, max_length)
            self.examples.append({"input_ids": source, "attention_mask": [1] * len(source),
                                  "labels": labels})

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


class MTCollator:
    """Dynamic padding and explicit Indonesian decoder start (no mBART shift)."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        pad = self.tokenizer.pad_token_id
        size = max(len(x["input_ids"]) for x in features)
        target_size = max(len(x["labels"]) for x in features)
        ids, masks, labels, decoders, decoder_masks = [], [], [], [], []
        for x in features:
            ids.append(x["input_ids"] + [pad] * (size - len(x["input_ids"])))
            masks.append(x["attention_mask"] + [0] * (size - len(x["input_ids"])))
            n = len(x["labels"])
            labels.append(x["labels"] + [-100] * (target_size - n))
            decoders.append([self.tokenizer.indonesian_token_id] + x["labels"][:-1] + [pad] * (target_size - n))
            decoder_masks.append([1] * n + [0] * (target_size - n))
        return {k: torch.tensor(v, dtype=torch.long) for k, v in
                {"input_ids": ids, "attention_mask": masks, "labels": labels,
                 "decoder_input_ids": decoders, "decoder_attention_mask": decoder_masks}.items()}


def decode_ids(tokenizer, sequences):
    # Upstream .decode() doesn't accept modern batch_decode keyword arguments.
    return [tokenizer.decode([int(t) for t in row if int(t) >= 0], skip_special_tokens=True).strip()
            for row in sequences]


def generate_texts(texts, lang, tokenizer, model, batch_size=16, beam=5, max_length=128):
    if batch_size < 1 or beam < 1:
        raise ValueError("batch_size and beam must be positive")
    device = next(model.parameters()).device
    outputs = []
    model.eval()
    for start in range(0, len(texts), batch_size):
        rows = [encode_source(tokenizer, text, lang, max_length) for text in texts[start:start + batch_size]]
        size = max(map(len, rows))
        ids = torch.tensor([r + [tokenizer.pad_token_id] * (size - len(r)) for r in rows], device=device)
        masks = torch.tensor([[1] * len(r) + [0] * (size - len(r)) for r in rows], device=device)
        with torch.inference_mode():
            pred = model.generate(input_ids=ids, attention_mask=masks, num_beams=beam,
                                  max_length=max_length, early_stopping=beam > 1)
        outputs.extend(decode_ids(tokenizer, pred.cpu().tolist()))
    return outputs
