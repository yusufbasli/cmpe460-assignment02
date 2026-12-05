# XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
# ! This is the file for the trainer object that would be used for
# !     training the given model using the given optimizer and loss
# !     function.
# !
# !     You need to implement the train_loop and eval_loop functions.
# !     You can also use additional packages in this file.
# !     If necessary, you can also add another functions as required.
# !
# ! Make sure that the final implementation is compatible with the
# !     other classes.
# XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX

from torch.utils.data import DataLoader
import torch
import torch.nn.functional as F

from typing import Dict, Optional
import copy
import os
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, matthews_corrcoef
import wandb


class ModelEMA:
    """Exponential Moving Average of model parameters (stored on CPU to save GPU VRAM)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995):
        self.decay = decay
        self.shadow = {
            name: param.detach().cpu().float().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        self.backup = {}

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name].mul_(self.decay).add_(
                    param.detach().cpu().float(), alpha=1.0 - self.decay
                )

    def apply_shadow(self, model: torch.nn.Module):
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.detach().cpu().clone()
                param.data.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))

    def restore(self, model: torch.nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data.copy_(self.backup[name].to(device=param.device, dtype=param.dtype))
        self.backup = {}


class Trainer:
    def __init__(self, model, optimizer, loss_fn, project_name, device, **kwargs):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.project_name = project_name
        self.device = device

        # Optional training / regularization hyperparameters
        self.scheduler = kwargs.pop("scheduler", None)
        self.max_grad_norm: float = kwargs.pop("max_grad_norm", 1.0)
        self.rdrop_alpha: float = kwargs.pop("rdrop_alpha", 0.0)
        self.use_amp: bool = kwargs.pop("use_amp", True)
        self.ema_decay: float = kwargs.pop("ema_decay", 0.0)
        self.ema_update_every: int = kwargs.pop("ema_update_every", 8)
        self.early_stopping_patience: int = kwargs.pop("early_stopping_patience", 5)
        self.best_model_path: Optional[str] = kwargs.pop("best_model_path", None)
        self.run_name: Optional[str] = kwargs.pop("run_name", None)
        self.config: Dict = kwargs.pop("config", {})
        self.wandb_mode: str = kwargs.pop(
            "wandb_mode", os.environ.get("WANDB_MODE", "offline")
        )
        self.grad_accum_steps: int = kwargs.pop("grad_accum_steps", 1)

        self.__dict__.update(kwargs)
        self.model = self.model.to(self.device)
        self.ema: Optional[ModelEMA] = (
            ModelEMA(self.model, decay=self.ema_decay) if self.ema_decay > 0 else None
        )
        self.best_val_f1: float = -1.0
        self.best_batch_f1: float = -1.0
        self.best_epoch: int = -1
        self.best_state_dict: Optional[Dict] = None

    def _compute_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.ndim == 2:
            class_targets = targets.argmax(dim=1).long()
        else:
            class_targets = targets.long()
        return self.loss_fn(logits, class_targets)

    @staticmethod
    def _kl_symmetric(logits1: torch.Tensor, logits2: torch.Tensor) -> torch.Tensor:
        p = F.log_softmax(logits1.float(), dim=-1)
        q = F.log_softmax(logits2.float(), dim=-1)
        p_prob = p.exp()
        q_prob = q.exp()
        kl_pq = F.kl_div(p, q_prob, reduction="batchmean")
        kl_qp = F.kl_div(q, p_prob, reduction="batchmean")
        return 0.5 * (kl_pq + kl_qp)

    # You can update the following train function to apply regulation during the training process
    def train(self, training_data: DataLoader, validation_data: DataLoader, epochs: int):
        init_kwargs = {
            "project": self.project_name,
            "config": self.config,
            "mode": self.wandb_mode,
        }
        if self.run_name is not None:
            init_kwargs["name"] = self.run_name

        no_improve = 0
        history = []

        with wandb.init(**init_kwargs) as run:
            for epoch in range(epochs):
                train_result = self.train_loop(training_data)

                # Evaluate standard weights
                eval_result = self.eval_loop(validation_data)

                # Optionally also evaluate EMA weights and pick the stronger one for checkpointing
                use_ema_for_ckpt = False
                if self.ema is not None:
                    self.ema.apply_shadow(self.model)
                    ema_eval = self.eval_loop(validation_data)
                    self.ema.restore(self.model)
                    eval_result["ema_macro_f1"] = ema_eval["macro_f1"]
                    eval_result["ema_batch_macro_f1"] = ema_eval["batch_macro_f1"]
                    if ema_eval["macro_f1"] > eval_result["macro_f1"]:
                        eval_result["effective_macro_f1"] = ema_eval["macro_f1"]
                        eval_result["effective_batch_macro_f1"] = ema_eval["batch_macro_f1"]
                        use_ema_for_ckpt = True
                    else:
                        eval_result["effective_macro_f1"] = eval_result["macro_f1"]
                        eval_result["effective_batch_macro_f1"] = eval_result["batch_macro_f1"]
                else:
                    eval_result["effective_macro_f1"] = eval_result["macro_f1"]
                    eval_result["effective_batch_macro_f1"] = eval_result["batch_macro_f1"]

                self.log_wandb(run, epoch, train_result, eval_result)
                history.append({"epoch": epoch + 1, "train": train_result, "val": eval_result})

                score = eval_result["effective_macro_f1"]
                batch_score = eval_result["effective_batch_macro_f1"]
                print(
                    f"[Epoch {epoch + 1:02d}/{epochs:02d}] "
                    f"train_loss={train_result['loss']:.4f} train_f1={train_result['macro_f1']:.4f} | "
                    f"val_loss={eval_result['loss']:.4f} val_f1={eval_result['macro_f1']:.4f} "
                    f"val_batch_f1={eval_result['batch_macro_f1']:.4f} val_mcc={eval_result['mcc']:.4f}"
                    + (f" (ema_f1={eval_result['ema_macro_f1']:.4f})" if self.ema is not None else ""),
                    flush=True,
                )

                if score > self.best_val_f1:
                    self.best_val_f1 = score
                    self.best_batch_f1 = batch_score
                    self.best_epoch = epoch + 1
                    no_improve = 0
                    if use_ema_for_ckpt and self.ema is not None:
                        self.ema.apply_shadow(self.model)
                        self.best_state_dict = {
                            k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                        }
                        if self.best_model_path is not None:
                            self.model.save(self.best_model_path)
                        self.ema.restore(self.model)
                    else:
                        self.best_state_dict = {
                            k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                        }
                        if self.best_model_path is not None:
                            self.model.save(self.best_model_path)
                else:
                    no_improve += 1
                    if no_improve >= self.early_stopping_patience:
                        print(
                            f"Early stopping triggered at epoch {epoch + 1} "
                            f"(best val_f1={self.best_val_f1:.4f} at epoch {self.best_epoch}).",
                            flush=True,
                        )
                        break

            run.summary["best_val_macro_f1"] = self.best_val_f1
            run.summary["best_val_batch_macro_f1"] = self.best_batch_f1
            run.summary["best_epoch"] = self.best_epoch

        # Restore best weights into self.model after training completes
        if self.best_state_dict is not None:
            self.model.load_state_dict(self.best_state_dict)

        return history

    ######################################################################################
    # ! Update Trainer functions (train_loop, eval_loop and log_wandb)
    ######################################################################################
    # Make sure that your output of this function is a dictionary presenting the results of
    # performance metrics for single training loop
    def train_loop(self, data: DataLoader) -> Dict:
        self.model.train()
        total_loss = 0.0
        all_preds = []
        all_targets = []
        batch_f1_sum = 0.0

        amp_enabled = self.use_amp and str(self.device).startswith("cuda")
        use_bf16 = amp_enabled and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and not use_bf16))

        self.optimizer.zero_grad(set_to_none=True)

        for step, (X, y) in enumerate(data):
            X, y = X.to(self.device), y.to(self.device)

            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
                logits1 = self.model(X)
                if self.rdrop_alpha > 0.0:
                    logits2 = self.model(X)
                    ce_loss = 0.5 * (
                        self._compute_loss(logits1, y) + self._compute_loss(logits2, y)
                    )
                    kl_loss = self._kl_symmetric(logits1, logits2)
                    loss = ce_loss + self.rdrop_alpha * kl_loss
                    logits = 0.5 * (logits1 + logits2)
                else:
                    loss = self._compute_loss(logits1, y)
                    logits = logits1

                scaled_loss = loss / self.grad_accum_steps

            scaler.scale(scaled_loss).backward()

            if (step + 1) % self.grad_accum_steps == 0 or (step + 1) == len(data):
                if self.max_grad_norm is not None and self.max_grad_norm > 0:
                    scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                scaler.step(self.optimizer)
                scaler.update()
                if self.scheduler is not None:
                    self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                if self.ema is not None and ((step + 1) // self.grad_accum_steps) % self.ema_update_every == 0:
                    self.ema.update(self.model)

            total_loss += loss.item()
            y_true = np.argmax(y.detach().cpu().numpy(), axis=1)
            y_pred = np.argmax(logits.detach().float().cpu().numpy(), axis=1)
            all_targets.append(y_true)
            all_preds.append(y_pred)
            batch_f1_sum += f1_score(y_true, y_pred, average="macro")

        y_true_all = np.concatenate(all_targets)
        y_pred_all = np.concatenate(all_preds)
        current_lr = self.optimizer.param_groups[0]["lr"]

        return {
            "loss": total_loss / len(data),
            "macro_f1": float(f1_score(y_true_all, y_pred_all, average="macro")),
            "batch_macro_f1": float(batch_f1_sum / len(data)),
            "accuracy": float(accuracy_score(y_true_all, y_pred_all)),
            "mcc": float(matthews_corrcoef(y_true_all, y_pred_all)),
            "lr": float(current_lr),
        }

    # Make sure that your output of this function is a dictionary presenting the results of
    # performance metrics for single evaluation loop
    def eval_loop(self, data: DataLoader) -> Dict:
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_targets = []
        batch_f1_sum = 0.0

        amp_enabled = self.use_amp and str(self.device).startswith("cuda")
        amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16

        with torch.no_grad():
            for X, y in data:
                X, y = X.to(self.device), y.to(self.device)
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
                    logits = self.model(X)
                    loss = self._compute_loss(logits, y)

                total_loss += loss.item()
                y_true = np.argmax(y.detach().cpu().numpy(), axis=1)
                y_pred = np.argmax(logits.detach().float().cpu().numpy(), axis=1)
                all_targets.append(y_true)
                all_preds.append(y_pred)
                batch_f1_sum += f1_score(y_true, y_pred, average="macro")

        y_true_all = np.concatenate(all_targets)
        y_pred_all = np.concatenate(all_preds)
        per_class_f1 = f1_score(y_true_all, y_pred_all, average=None, labels=[0, 1])

        return {
            "loss": total_loss / len(data),
            "macro_f1": float(f1_score(y_true_all, y_pred_all, average="macro")),
            "batch_macro_f1": float(batch_f1_sum / len(data)),
            "accuracy": float(accuracy_score(y_true_all, y_pred_all)),
            "mcc": float(matthews_corrcoef(y_true_all, y_pred_all)),
            "f1_class0": float(per_class_f1[0]),
            "f1_class1": float(per_class_f1[1]),
        }

    def log_wandb(self, run, epoch, training_result, eval_result):
        log_dict = {"epoch": epoch + 1}
        for k, v in training_result.items():
            log_dict[f"train/{k}"] = v
        for k, v in eval_result.items():
            log_dict[f"val/{k}"] = v
        run.log(log_dict, step=epoch + 1)
