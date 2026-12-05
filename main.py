# XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
# ! This is a sample file for your experiments. You can change
# !     this file as you wish.
# XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
import argparse
import json
import math
import os
import random
import shutil
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, matthews_corrcoef, classification_report

from data_utils import Dataset, Preprocessor, Tokenizer
from model import Model, _BACKBONE_TO_HF_ID
from trainer_utils import Trainer


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_optimizer_with_llrd(
    model: Model,
    base_lr: float = 2e-5,
    head_lr_mult: float = 5.0,
    llrd: float = 0.95,
    weight_decay: float = 0.01,
):
    """Build AdamW optimizer with Layer-wise Learning Rate Decay (LLRD) and
    no weight decay on biases / LayerNorm parameters."""
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "layer_norm.weight", "layer_norm.bias")
    num_layers = model.encoder.config.num_hidden_layers

    param_groups = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay

        if not name.startswith("encoder."):
            lr = base_lr * head_lr_mult
            group_key = ("head", lr, wd)
        elif "embeddings" in name:
            lr = base_lr * (llrd ** (num_layers + 1))
            group_key = ("embeddings", lr, wd)
        elif "encoder.layer." in name:
            parts = name.split("encoder.layer.")[1].split(".")
            layer_idx = int(parts[0])
            depth = num_layers - layer_idx
            lr = base_lr * (llrd ** depth)
            group_key = (f"layer_{layer_idx}", lr, wd)
        else:
            # rel_embeddings, LayerNorm after encoder, pooler, etc.
            lr = base_lr
            group_key = ("encoder_other", lr, wd)

        if group_key not in param_groups:
            param_groups[group_key] = {"params": [], "lr": lr, "weight_decay": wd}
        param_groups[group_key]["params"].append(param)

    use_fused = torch.cuda.is_available()
    return torch.optim.AdamW(list(param_groups.values()), eps=1e-6, fused=use_fused)


def build_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.05,
):
    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def evaluate_detailed(model: Model, val_loader, val_csv_path: str, device: str) -> Dict:
    model.eval()
    all_preds = []
    all_targets = []
    batch_f1_sum = 0.0

    with torch.no_grad():
        for X, y in val_loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            y_true = np.argmax(y.cpu().numpy(), axis=1)
            y_pred = np.argmax(logits.float().cpu().numpy(), axis=1)
            all_targets.append(y_true)
            all_preds.append(y_pred)
            batch_f1_sum += f1_score(y_true, y_pred, average="macro")

    y_true_all = np.concatenate(all_targets)
    y_pred_all = np.concatenate(all_preds)
    val_df = pd.read_csv(val_csv_path)

    per_lang = {}
    for lang in sorted(val_df["language"].unique()):
        mask = (val_df["language"].values == lang)
        per_lang[lang] = float(f1_score(y_true_all[mask], y_pred_all[mask], average="macro"))

    return {
        "macro_f1": float(f1_score(y_true_all, y_pred_all, average="macro")),
        "batch_macro_f1": float(batch_f1_sum / len(val_loader)),
        "mcc": float(matthews_corrcoef(y_true_all, y_pred_all)),
        "per_lang_f1": per_lang,
        "report": classification_report(y_true_all, y_pred_all, digits=4),
    }


def run_experiment(cfg: Dict, save_as_final: bool = False) -> Dict:
    set_seed(cfg.get("seed", 42))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    backbone_type = cfg["backbone_type"]
    hf_model_name = _BACKBONE_TO_HF_ID[backbone_type]
    max_length = cfg.get("max_length", 96)
    use_language_pair = cfg.get("use_language_pair", True)
    batch_size = cfg.get("batch_size", 32)
    grad_accum_steps = cfg.get("grad_accum_steps", 1)
    epochs = cfg.get("epochs", 7)
    lr = cfg.get("lr", 2e-5)
    head_lr_mult = cfg.get("head_lr_mult", 5.0)
    llrd = cfg.get("llrd", 0.95)
    weight_decay = cfg.get("weight_decay", 0.01)
    warmup_ratio = cfg.get("warmup_ratio", 0.1)
    class_weight_0 = cfg.get("class_weight_0", 1.35)
    label_smoothing = cfg.get("label_smoothing", 0.0)
    pooling_type = cfg.get("pooling_type", "weighted_attn")
    num_pool_layers = cfg.get("num_pool_layers", 4)
    dropout = cfg.get("dropout", 0.2)
    rdrop_alpha = cfg.get("rdrop_alpha", 0.0)
    ema_decay = cfg.get("ema_decay", 0.0)
    freeze_word_embeddings = cfg.get("freeze_word_embeddings", True)
    run_name = cfg["run_name"]
    project_name = cfg.get("project_name", "cmpe460_assignment02")
    wandb_mode = cfg.get("wandb_mode", os.environ.get("WANDB_MODE", "offline"))

    print("\n" + "=" * 78)
    print(f"Running experiment: {run_name}")
    print(json.dumps(cfg, indent=2))
    print("=" * 78, flush=True)

    # Prepare tokenizer for this backbone
    tok_dir = "./saved_objects/tokenizer" if save_as_final else f"./saved_objects/_exp_tok_{backbone_type}"
    tokenizer = Tokenizer(
        pretrained_path=tok_dir,
        model_name=hf_model_name,
        max_length=max_length,
    )
    if not os.path.exists(os.path.join(tok_dir, "tokenizer.json")):
        tokenizer.train()

    features = ["language", "sentence"]
    preprocessor = Preprocessor(
        feature_columns=features,
        label_column="label",
        tokenizer=tokenizer,
        use_language_pair=use_language_pair,
        max_length=max_length,
    )

    training_dataset = Dataset(
        "./data/train.csv", preprocessor, batch_size=batch_size, shuffle=True
    ).prepare_data()
    validation_dataset = Dataset(
        "./data/validation.csv", preprocessor, batch_size=32, shuffle=False
    ).prepare_data()

    model = Model(
        input_dim=tokenizer.vocab_size,
        output_dim=2,
        device=device,
        pretrained_path=None,
        backbone_type=backbone_type,
        pooling_type=pooling_type,
        num_pool_layers=num_pool_layers,
        dropout=dropout,
    )

    if freeze_word_embeddings:
        for name, param in model.named_parameters():
            if "word_embeddings" in name:
                param.requires_grad = False

    class_weights = torch.tensor([class_weight_0, 1.0], dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    optimizer = build_optimizer_with_llrd(
        model,
        base_lr=lr,
        head_lr_mult=head_lr_mult,
        llrd=llrd,
        weight_decay=weight_decay,
    )

    steps_per_epoch = math.ceil(len(training_dataset) / grad_accum_steps)
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = build_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    ckpt_path = "./saved_objects/model.pt" if save_as_final else f"./saved_objects/_exp_{run_name}.pt"
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        project_name=project_name,
        device=device,
        scheduler=scheduler,
        max_grad_norm=1.0,
        rdrop_alpha=rdrop_alpha,
        use_amp=True,
        ema_decay=ema_decay,
        early_stopping_patience=cfg.get("patience", 4),
        best_model_path=ckpt_path,
        run_name=run_name,
        config=cfg,
        wandb_mode=wandb_mode,
        grad_accum_steps=grad_accum_steps,
    )

    trainer.train(training_dataset, validation_dataset, epochs=epochs)

    detailed = evaluate_detailed(model, validation_dataset, "./data/validation.csv", device)
    print(f"\n--- Best Checkpoint Detailed Validation ({run_name}) ---")
    print(
        f"Best Epoch: {trainer.best_epoch} | "
        f"Macro F1: {detailed['macro_f1']:.6f} | "
        f"Batch Macro F1 (run_test metric): {detailed['batch_macro_f1']:.6f} | "
        f"MCC: {detailed['mcc']:.6f}"
    )
    print("Per-language Macro F1:", {k: round(v, 4) for k, v in detailed["per_lang_f1"].items()})
    print(detailed["report"], flush=True)

    # Free GPU memory cleanly between experiments
    del model, optimizer, scheduler, trainer
    torch.cuda.empty_cache()

    return {
        "run_name": run_name,
        "ckpt_path": ckpt_path,
        "tok_dir": tok_dir,
        "config": cfg,
        "macro_f1": detailed["macro_f1"],
        "batch_macro_f1": detailed["batch_macro_f1"],
        "mcc": detailed["mcc"],
        "per_lang_f1": detailed["per_lang_f1"],
    }


BEST_CONFIG = {
    "run_name": "mdeberta_v3_weighted_attn_rdrop_best",
    "backbone_type": "mdeberta-v3-base",
    "pooling_type": "weighted_attn",
    "num_pool_layers": 4,
    "dropout": 0.25,
    "use_language_pair": False,
    "max_length": 96,
    "batch_size": 32,
    "grad_accum_steps": 1,
    "epochs": 8,
    "lr": 2.0e-5,
    "head_lr_mult": 5.0,
    "llrd": 0.92,
    "weight_decay": 0.05,
    "warmup_ratio": 0.1,
    "class_weight_0": 1.60,
    "label_smoothing": 0.05,
    "rdrop_alpha": 0.5,
    "ema_decay": 0.96,
    "freeze_word_embeddings": True,
    "patience": 4,
    "seed": 42,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CMPE 460 Assignment 02 Training Script")
    parser.add_argument("--wandb-mode", type=str, default=os.environ.get("WANDB_MODE", "offline"))
    args = parser.parse_args()

    cfg = dict(BEST_CONFIG)
    cfg["wandb_mode"] = args.wandb_mode
    run_experiment(cfg, save_as_final=True)
