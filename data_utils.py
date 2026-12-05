# XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
# ! This is the file for dataset and preprocessing objects.
# !
# !     Do not make any changes in Dataset class!
# !     You need to update Preprocessor and Tokenizer 
# !     classes.
# !
# !     You can add another class or method as needed.
# !     You can also add required parameters to the methods.
# !     You can also implement additional methods as required.
# !     You can also use additional packages in this file.
# !
# ! Make sure that the final implementation is compatible with the
# !     other classes and its methods. Be careful about the
# !     input and output types of the methods.
# XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX

from torch.utils.data import TensorDataset, DataLoader
import torch

from typing import Dict, List, Optional, Tuple
import json
import os
import re
import unicodedata
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, PreTrainedTokenizerFast


class Dataset:
    def __init__(self, path, preprocessor, batch_size, shuffle):
        self.path = path
        self.preprocessor = preprocessor
        self.batch_size = batch_size
        self.shuffle = shuffle

    def load_data(self):
        data = pd.read_csv(self.path)
        return data

    def prepare_data(self):
        data = self.load_data()
        X, y = self.preprocessor.apply_preprocess(data)

        dataset = TensorDataset(torch.Tensor(X), torch.Tensor(y))
        dataset = DataLoader(dataset, batch_size=self.batch_size, shuffle=self.shuffle)
        return dataset


class Preprocessor:
    def __init__(self, feature_columns: List, label_column: str, tokenizer, **kwargs):
        self.feature_columns = feature_columns
        self.label_column = label_column
        self.use_language_pair = kwargs.pop("use_language_pair", False)
        self.max_length = kwargs.pop("max_length", None)
        self.tokenizer = tokenizer.from_pretrained()

        self.__dict__.update(kwargs)

    def apply_preprocess(self, data):
        X = self.select_features(data)
        X = self.preprocess_features(X)

        y = self.prepare_labels(data)

        return X, y

    def select_features(self, data: pd.DataFrame) -> np.ndarray:
        return data[self.feature_columns].values

    @staticmethod
    def clean_text(text) -> str:
        """Normalize Unicode and whitespace while preserving casing and punctuation
        (both are essential cues for grammatical/linguistic acceptability)."""
        if text is None or (isinstance(text, float) and np.isnan(text)):
            return ""
        cleaned = unicodedata.normalize("NFC", str(text))
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    ##########################################################################
    # ! Update Preprocessor functions (preprocess_feature and select_labels)
    ##########################################################################
    def preprocess_features(self, data) -> np.ndarray:
        sentences: List[str] = []
        languages: Optional[List[str]] = [] if self.use_language_pair else None

        if isinstance(data, np.ndarray) and data.ndim == 2 and data.shape[1] >= 2:
            for row in data:
                lang = self.clean_text(row[0]).lower()
                sent = self.clean_text(row[1])
                sentences.append(sent)
                if languages is not None:
                    languages.append(lang)
        else:
            flat = data.reshape(-1) if isinstance(data, np.ndarray) else data
            for item in flat:
                sentences.append(self.clean_text(item))
            languages = None

        max_len = self.max_length if self.max_length is not None else self.tokenizer.max_length
        encoded = self.tokenizer.tokenize_batch(
            sentences,
            text_pairs=languages,
            max_length=max_len,
        )
        return np.asarray(encoded["input_ids"], dtype=np.int64)

    def prepare_labels(self, data: pd.DataFrame) -> np.ndarray:
        labels = data[self.label_column].values.astype(np.int64)
        num_classes = 2
        one_hot = np.eye(num_classes, dtype=np.float32)[labels]
        return one_hot


##########################################################################
# ! Update Tokenizer functions (train, tokenize, from_pretrained)
##########################################################################
class Tokenizer:
    def __init__(
        self,
        pretrained_path: str = "./saved_objects/tokenizer",
        model_name: str = "microsoft/mdeberta-v3-base",
        max_length: int = 96,
        **kwargs,
    ):
        super().__init__()
        self.pretrained_path = pretrained_path
        self.model_name = model_name
        self.max_length = max_length
        self._tokenizer: Optional[PreTrainedTokenizerFast] = None
        self.vocab_size: int = 0
        self.pad_token_id: int = 0
        self.__dict__.update(kwargs)

        if self.pretrained_path and os.path.exists(
            os.path.join(self.pretrained_path, "tokenizer.json")
        ):
            self.from_pretrained()

    @staticmethod
    def _extract_token(val):
        if isinstance(val, dict):
            return val.get("content")
        return val

    def train(self, texts: Optional[List[str]] = None):
        """Prepare and persist the fast tokenizer artifacts (tokenizer.json and
        tokenizer_config.json) to self.pretrained_path."""
        os.makedirs(self.pretrained_path, exist_ok=True)

        if self.model_name is not None:
            hf_tok = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
            hf_tok.save_pretrained(self.pretrained_path)
            # Keep only tokenizer.json and tokenizer_config.json per submission spec
            for fname in os.listdir(self.pretrained_path):
                if fname not in ("tokenizer.json", "tokenizer_config.json"):
                    fpath = os.path.join(self.pretrained_path, fname)
                    if os.path.isfile(fpath):
                        os.remove(fpath)
            return self.from_pretrained()

        # Fallback: train a custom WordLevel/BPE tokenizer from raw texts if model_name is None
        from tokenizers import Tokenizer as HFTokenizer, models, trainers, pre_tokenizers, decoders, processors

        if not texts:
            raise ValueError("texts must be provided when model_name is None.")

        backend = HFTokenizer(models.BPE(unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
        backend.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=getattr(self, "target_vocab_size", 16000),
            min_frequency=2,
            special_tokens=["[PAD]", "[CLS]", "[SEP]", "[UNK]", "[MASK]"],
        )
        backend.train_from_iterator(texts, trainer=trainer)
        cls_id = backend.token_to_id("[CLS]")
        sep_id = backend.token_to_id("[SEP]")
        backend.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]",
            pair="[CLS] $A [SEP] $B:1 [SEP]:1",
            special_tokens=[("[CLS]", cls_id), ("[SEP]", sep_id)],
        )
        fast_tok = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            pad_token="[PAD]",
            cls_token="[CLS]",
            sep_token="[SEP]",
            unk_token="[UNK]",
            mask_token="[MASK]",
        )
        fast_tok.save_pretrained(self.pretrained_path)
        for fname in os.listdir(self.pretrained_path):
            if fname not in ("tokenizer.json", "tokenizer_config.json"):
                fpath = os.path.join(self.pretrained_path, fname)
                if os.path.isfile(fpath):
                    os.remove(fpath)
        return self.from_pretrained()

    def tokenize(
        self,
        text: str,
        text_pair: Optional[str] = None,
        max_length: Optional[int] = None,
    ) -> Dict:
        if self._tokenizer is None:
            self.from_pretrained()
        eff_max_len = max_length if max_length is not None else self.max_length
        encoded = self._tokenizer(
            text,
            text_pair=text_pair,
            padding="max_length",
            truncation=True,
            max_length=eff_max_len,
            return_attention_mask=True,
            return_token_type_ids=False,
        )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
        }

    def tokenize_batch(
        self,
        texts: List[str],
        text_pairs: Optional[List[str]] = None,
        max_length: Optional[int] = None,
    ) -> Dict:
        if self._tokenizer is None:
            self.from_pretrained()
        eff_max_len = max_length if max_length is not None else self.max_length
        encoded = self._tokenizer(
            texts,
            text_pair=text_pairs,
            padding="max_length",
            truncation=True,
            max_length=eff_max_len,
            return_attention_mask=True,
            return_token_type_ids=False,
        )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
        }

    def from_pretrained(self):
        tokenizer_json = os.path.join(self.pretrained_path, "tokenizer.json")
        config_json = os.path.join(self.pretrained_path, "tokenizer_config.json")

        if not os.path.exists(tokenizer_json):
            raise FileNotFoundError(
                f"Tokenizer file not found at '{tokenizer_json}'. "
                "Run tokenizer.train() first to save tokenizer artifacts."
            )

        special_kwargs: Dict[str, str] = {}
        if os.path.exists(config_json):
            with open(config_json, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            for key in (
                "pad_token",
                "cls_token",
                "sep_token",
                "unk_token",
                "mask_token",
                "bos_token",
                "eos_token",
            ):
                tok_val = self._extract_token(cfg.get(key))
                if tok_val is not None:
                    special_kwargs[key] = tok_val
            if "assignment_max_length" in cfg:
                self.max_length = int(cfg["assignment_max_length"])

        self._tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=tokenizer_json,
            **special_kwargs,
        )
        self.vocab_size = self._tokenizer.vocab_size
        self.pad_token_id = (
            self._tokenizer.pad_token_id
            if self._tokenizer.pad_token_id is not None
            else 0
        )
        return self
