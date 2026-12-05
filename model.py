# XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
# ! This is the file for the model class.
# !     You need to implement the init_model and forward pass functions.
# !     You can also use additional packages in this file.
# !     If necessary, you can also add another functions as required.
# !
# ! Make sure that the final implementation is compatible with the
# !     other classes. Be careful about the input and output types of
# !     the methods.
# XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX

from typing import List, Dict
import os

import numpy as np
import torch
import torch.nn as nn
from transformers import (
    AutoModel,
    DebertaV2Config,
    DebertaV2Model,
    XLMRobertaConfig,
    XLMRobertaModel,
)


def _build_offline_backbone(backbone_type: str):
    """Build transformer backbone strictly from offline configuration so evaluation
    (run_test.py) requires zero internet access or external hub downloads."""
    if backbone_type == "mdeberta-v3-base":
        cfg = DebertaV2Config(
            vocab_size=251000,
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            hidden_act="gelu",
            hidden_dropout_prob=0.1,
            attention_probs_dropout_prob=0.1,
            max_position_embeddings=512,
            type_vocab_size=0,
            initializer_range=0.02,
            layer_norm_eps=1e-7,
            relative_attention=True,
            max_relative_positions=-1,
            pad_token_id=0,
            position_biased_input=False,
            pos_att_type=["p2c", "c2p"],
            share_att_key=True,
            position_buckets=256,
            norm_rel_ebd="layer_norm",
        )
        return DebertaV2Model(cfg), 768, 0

    if backbone_type == "xlm-roberta-base":
        cfg = XLMRobertaConfig(
            vocab_size=250002,
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            hidden_act="gelu",
            hidden_dropout_prob=0.1,
            attention_probs_dropout_prob=0.1,
            max_position_embeddings=514,
            type_vocab_size=1,
            initializer_range=0.02,
            layer_norm_eps=1e-5,
            pad_token_id=1,
            bos_token_id=0,
            eos_token_id=2,
        )
        return XLMRobertaModel(cfg), 768, 1

    if backbone_type == "mminilm-l12":
        cfg = XLMRobertaConfig(
            vocab_size=250002,
            hidden_size=384,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=1536,
            hidden_act="gelu",
            hidden_dropout_prob=0.1,
            attention_probs_dropout_prob=0.1,
            max_position_embeddings=514,
            type_vocab_size=1,
            initializer_range=0.02,
            layer_norm_eps=1e-5,
            pad_token_id=1,
            bos_token_id=0,
            eos_token_id=2,
        )
        return XLMRobertaModel(cfg), 384, 1

    raise ValueError(f"Unsupported backbone_type: {backbone_type}")


_BACKBONE_TO_HF_ID = {
    "mdeberta-v3-base": "microsoft/mdeberta-v3-base",
    "xlm-roberta-base": "FacebookAI/xlm-roberta-base",
    "mminilm-l12": "nreimers/mMiniLMv2-L12-H384-distilled-from-XLMR-Large",
}


class Model(torch.nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        device: str = "cuda",
        pretrained_path: str = None,
        **kwargs,
    ):
        super(Model, self).__init__()

        self.pretrained_path = pretrained_path
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.device = device

        # Configurable architecture hyperparameters (defaults match the best saved model)
        self.backbone_type: str = kwargs.pop("backbone_type", "mdeberta-v3-base")
        self.pooling_type: str = kwargs.pop("pooling_type", "weighted_attn")
        self.num_pool_layers: int = kwargs.pop("num_pool_layers", 4)
        self.dropout: float = kwargs.pop("dropout", 0.25)
        self.num_msd: int = kwargs.pop("num_msd", 5)
        self.__dict__.update(kwargs)

        # Initialize self.model object
        self.init_model()

        # Load model if pretrained model is available
        if pretrained_path is not None:
            state_dict = torch.load(
                self.pretrained_path,
                map_location=self.device,
                weights_only=True,
            )
            self.load_state_dict(state_dict)
            self.eval()

        self.float().to(self.device)

    def save(self, path: str, fp16: bool = True):
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        state = self.state_dict()
        if fp16:
            state = {
                k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
                for k, v in state.items()
            }
        else:
            state = {k: v.detach().cpu() for k, v in state.items()}
        torch.save(state, path)

    ##########################################################################
    # ! Update Model functions (init_model and forward)
    ##########################################################################
    def init_model(self):
        if self.pretrained_path is not None:
            # Evaluation mode: construct offline from config, then load saved weights
            self.encoder, hidden_size, pad_id = _build_offline_backbone(self.backbone_type)
        else:
            # Training mode: load pretrained transformer weights in fp32 master precision
            hf_id = _BACKBONE_TO_HF_ID[self.backbone_type]
            self.encoder = AutoModel.from_pretrained(hf_id).float()
            hidden_size = self.encoder.config.hidden_size
            pad_id = (
                self.encoder.config.pad_token_id
                if self.encoder.config.pad_token_id is not None
                else 0
            )

        self.hidden_size = hidden_size
        self.pad_token_id = pad_id

        if self.pooling_type == "weighted_attn":
            # Learnable weighted pooling over the last K transformer layers
            self.layer_weights = nn.Parameter(torch.zeros(self.num_pool_layers))
            # Token-level attention pooling to pinpoint grammatical violations
            self.attn_pool = nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.Tanh(),
                nn.Linear(hidden_size // 2, 1),
            )
            # Combine [CLS] global representation and attention-pooled token representation
            self.head_proj = nn.Sequential(
                nn.LayerNorm(hidden_size * 2),
                nn.Dropout(self.dropout),
                nn.Linear(hidden_size * 2, hidden_size),
                nn.GELU(),
                nn.LayerNorm(hidden_size),
            )
            self.msd_dropouts = nn.ModuleList(
                [nn.Dropout(self.dropout) for _ in range(self.num_msd)]
            )
            self.classifier = nn.Linear(hidden_size, self.output_dim)

        elif self.pooling_type == "mean_cls":
            self.head_proj = nn.Sequential(
                nn.LayerNorm(hidden_size * 2),
                nn.Dropout(self.dropout),
                nn.Linear(hidden_size * 2, hidden_size),
                nn.GELU(),
                nn.LayerNorm(hidden_size),
            )
            self.msd_dropouts = nn.ModuleList(
                [nn.Dropout(self.dropout) for _ in range(self.num_msd)]
            )
            self.classifier = nn.Linear(hidden_size, self.output_dim)

        elif self.pooling_type == "cls":
            self.head_norm = nn.LayerNorm(hidden_size)
            self.head_dropout = nn.Dropout(self.dropout)
            self.classifier = nn.Linear(hidden_size, self.output_dim)

        else:
            raise ValueError(f"Unsupported pooling_type: {self.pooling_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_ids = x.long()
        attention_mask = (input_ids != self.pad_token_id).long()

        # Dynamically trim trailing all-padding columns (mathematically identical, ~3-4x faster)
        non_pad_cols = attention_mask.any(dim=0)
        if non_pad_cols.any():
            max_batch_len = int(non_pad_cols.nonzero(as_tuple=False)[-1].item()) + 1
            input_ids = input_ids[:, :max_batch_len]
            attention_mask = attention_mask[:, :max_batch_len]

        need_hidden = self.pooling_type == "weighted_attn"
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=need_hidden,
        )

        if self.pooling_type == "weighted_attn":
            hidden_stack = torch.stack(outputs.hidden_states[-self.num_pool_layers:], dim=0)
            weights = torch.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
            seq_output = (hidden_stack * weights).sum(dim=0)

            cls_repr = seq_output[:, 0, :]

            attn_scores = self.attn_pool(seq_output).squeeze(-1)
            attn_weights = torch.softmax(
                attn_scores.float().masked_fill(attention_mask == 0, -1e9),
                dim=-1,
            ).to(seq_output.dtype)
            attn_repr = torch.bmm(attn_weights.unsqueeze(1), seq_output).squeeze(1)

            feat = self.head_proj(torch.cat([cls_repr, attn_repr], dim=-1))
            if self.training:
                logits = sum(self.classifier(drop(feat)) for drop in self.msd_dropouts) / len(
                    self.msd_dropouts
                )
            else:
                logits = self.classifier(feat)
            return logits

        if self.pooling_type == "mean_cls":
            seq_output = outputs.last_hidden_state
            cls_repr = seq_output[:, 0, :]
            mask_f = attention_mask.unsqueeze(-1).to(seq_output.dtype)
            mean_repr = (seq_output * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-6)
            feat = self.head_proj(torch.cat([cls_repr, mean_repr], dim=-1))
            if self.training:
                logits = sum(self.classifier(drop(feat)) for drop in self.msd_dropouts) / len(
                    self.msd_dropouts
                )
            else:
                logits = self.classifier(feat)
            return logits

        # Standard CLS pooling
        cls_repr = self.head_norm(outputs.last_hidden_state[:, 0, :])
        return self.classifier(self.head_dropout(cls_repr))
