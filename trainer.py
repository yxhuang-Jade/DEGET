import json
import logging
import math
import os
from collections import defaultdict
from pathlib import Path

import torch
from accelerate import Accelerator
from torch.optim import AdamW
from tqdm import tqdm
from transformers import (
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from evaluator import Evaluator
from utils import safe_torch_load


def _to_tracker_hparam(value):

    if value is None:
        return "null"

    if isinstance(value, (bool, int, float, str)):
        return value

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()

        value = value.detach().cpu().tolist()

    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
    except (TypeError, ValueError):
        return str(value)


def _tracker_config(config):

    return {
        str(key): _to_tracker_hparam(value)
        for key, value in config.items()
    }


class Trainer:
    def __init__(self, config, model, tokenizer):
        self.config = config
        self.model = model
        self.tokenizer = tokenizer
        self.evaluator = Evaluator(config, tokenizer)

        self.accelerator = Accelerator(
            gradient_accumulation_steps=int(
                config.get("gradient_accumulation_steps", 1)
            ),
            log_with="tensorboard",
            project_dir=str(config["tensorboard_log_dir"]),
        )

        self.logger = logging.getLogger()

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=float(config["lr"]),
            weight_decay=float(config["weight_decay"]),
        )

        self.best_score = -1.0
        self.best_epoch = 0
        self.best_path = None

    def _scheduler(self, num_batches):
        accumulation = int(
            self.config.get("gradient_accumulation_steps", 1)
        )

        updates_per_epoch = int(
            math.ceil(float(num_batches) / float(accumulation))
        )

        total_steps = (
            updates_per_epoch
            * int(self.config["epochs"])
        )

        if self.config.get("warmup_ratio") is not None:
            warmup = int(
                total_steps
                * float(self.config["warmup_ratio"])
            )
        else:
            warmup = int(
                self.config.get("warmup_steps", 0)
            )

        scheduler_name = str(
            self.config.get("scheduler_type", "cosine")
        ).lower()

        if scheduler_name == "linear":
            return get_linear_schedule_with_warmup(
                self.optimizer,
                warmup,
                total_steps,
            )

        return get_cosine_schedule_with_warmup(
            self.optimizer,
            warmup,
            total_steps,
        )

    def save(self, epoch, path):
        if not self.accelerator.is_main_process:
            return

        model = self.accelerator.unwrap_model(self.model)

        Path(path).parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        torch.save(
            {
                "model_state": model.state_dict(),
                "epoch": int(epoch),
                "config": self.config,
                "sid_file": self.config["sid_file"],
                "sid_fingerprint": self.tokenizer.sid_fingerprint,
                "codebook_size": list(
                    self.tokenizer.n_codebook
                ),
                "n_codebooks": int(
                    self.tokenizer.n_digit
                ),
            },
            path,
        )

    def load(self, path):
        checkpoint = safe_torch_load(
            path,
            map_location="cpu",
        )

        expected = (
            checkpoint.get("sid_fingerprint")
            if isinstance(checkpoint, dict)
            else None
        )

        if (
            expected is not None
            and str(expected)
            != str(self.tokenizer.sid_fingerprint)
        ):
            raise ValueError(
                "Checkpoint SID fingerprint does not match "
                "the active tokenizer: %s != %s"
                % (
                    expected,
                    self.tokenizer.sid_fingerprint,
                )
            )

        state = checkpoint.get(
            "model_state",
            checkpoint,
        )

        self.accelerator.unwrap_model(
            self.model
        ).load_state_dict(
            state,
            strict=True,
        )

    def fit(
        self,
        train_loader,
        valid_loader,
        test_loader=None,
    ):
        scheduler = self._scheduler(
            len(train_loader)
        )

        (
            self.model,
            self.optimizer,
            train_loader,
            valid_loader,
            scheduler,
        ) = self.accelerator.prepare(
            self.model,
            self.optimizer,
            train_loader,
            valid_loader,
            scheduler,
        )

        if test_loader is not None:
            test_loader = self.accelerator.prepare(
                test_loader
            )






        tracker_config = _tracker_config(
            self.config
        )

        self.accelerator.init_trackers(
            str(self.config["model_name"]),
            config=tracker_config,
        )

        patience = int(
            self.config.get("patience", 20)
        )

        eval_interval = int(
            self.config.get("eval_interval", 1)
        )

        val_delay = int(
            self.config.get("val_delay", 0)
        )

        stage = str(self.config.get("rlp_train_stage", "single_stage")).lower()
        relation_pretrain = stage in {"relation_pretrain", "onehop_pretrain"}
        evaluate_next = not (
            relation_pretrain
            and not bool(self.config.get("relation_pretrain_eval_next", False))
        )

        if relation_pretrain and not evaluate_next and self.accelerator.is_main_process:
            self.logger.info(
                "Relation pretraining stage: next-item validation/test "
                "is disabled; final checkpoint will be saved as best.pth."
            )

        for epoch in range(
            1,
            int(self.config["epochs"]) + 1,
        ):
            self.model.train()

            total_loss = 0.0

            progress = tqdm(
                train_loader,
                disable=not self.accelerator.is_main_process,
                desc="Train epoch %d" % epoch,
            )

            for batch in progress:
                with self.accelerator.accumulate(
                    self.model
                ):
                    outputs = self.model(batch)

                    self.accelerator.backward(
                        outputs.loss
                    )

                    if (
                        self.accelerator.sync_gradients
                        and self.config.get(
                            "max_grad_norm"
                        )
                        is not None
                    ):
                        self.accelerator.clip_grad_norm_(
                            self.model.parameters(),
                            float(
                                self.config[
                                    "max_grad_norm"
                                ]
                            ),
                        )

                    self.optimizer.step()
                    scheduler.step()

                    self.optimizer.zero_grad(
                        set_to_none=True
                    )

                batch_loss = float(
                    outputs.loss.detach().item()
                )

                total_loss += batch_loss

                progress.set_postfix(
                    loss=batch_loss,
                    lr=scheduler.get_last_lr()[0],
                )

            mean_loss = (
                total_loss
                / max(len(train_loader), 1)
            )

            logs = {
                "Loss/train": mean_loss,
                "LearningRate": (
                    scheduler.get_last_lr()[0]
                ),
            }

            self.accelerator.log(
                logs,
                step=epoch,
            )

            if self.accelerator.is_main_process:
                self.logger.info(
                    "[Epoch %d] train statistics: %s",
                    epoch,
                    logs,
                )

            if (
                evaluate_next
                and epoch > val_delay
                and epoch % eval_interval == 0
            ):
                metrics = self.evaluate(
                    valid_loader
                )

                if self.accelerator.is_main_process:
                    self.logger.info(
                        "[Epoch %d] Val: %s",
                        epoch,
                        metrics,
                    )

                score = float(
                    metrics[
                        self.config["val_metric"]
                    ]
                )

                if score > self.best_score:
                    self.best_score = score
                    self.best_epoch = epoch

                    self.best_path = os.path.join(
                        self.config["ckpt_dir"],
                        "best.pth",
                    )

                    self.save(
                        epoch,
                        self.best_path,
                    )

                if (
                    epoch - self.best_epoch
                    >= patience
                ):
                    if (
                        self.accelerator.is_main_process
                    ):
                        self.logger.info(
                            "Early stopping at epoch %d",
                            epoch,
                        )

                    break

            save_interval = int(
                self.config.get(
                    "save_interval",
                    0,
                )
            )

            if (
                save_interval > 0
                and epoch % save_interval == 0
            ):
                self.save(
                    epoch,
                    os.path.join(
                        self.config["ckpt_dir"],
                        "epoch_%d.pth" % epoch,
                    ),
                )

            self.accelerator.wait_for_everyone()

        if self.best_path is None:
            self.best_path = os.path.join(
                self.config["ckpt_dir"],
                "best.pth",
            )

            self.save(
                epoch,
                self.best_path,
            )

        self.accelerator.wait_for_everyone()

        self.load(
            self.best_path
        )

        evaluate_test = bool(evaluate_next) and not (
            relation_pretrain
            and not bool(self.config.get("relation_pretrain_eval_test", False))
        )

        if test_loader is not None and evaluate_test:
            metrics = self.evaluate(
                test_loader
            )

            if self.accelerator.is_main_process:
                self.logger.info(
                    "Test results: %s",
                    metrics,
                )

                Path(
                    self.config["results_dir"]
                ).mkdir(
                    parents=True,
                    exist_ok=True,
                )

                result_path = os.path.join(
                    self.config["results_dir"],
                    "final_test_results.json",
                )

                with open(
                    result_path,
                    "w",
                    encoding="utf-8",
                ) as handle:
                    json.dump(
                        {
                            "best_epoch": (
                                self.best_epoch
                            ),
                            "best_val_score": (
                                self.best_score
                            ),
                            "test_metrics": metrics,
                        },
                        handle,
                        indent=2,
                    )

        self.accelerator.end_training()

    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()

        collected = defaultdict(list)

        for batch in tqdm(
            loader,
            disable=not self.accelerator.is_main_process,
            desc="Evaluate",
        ):
            model = self.accelerator.unwrap_model(
                self.model
            )

            predictions, _ = model.generate(
                batch,
                self.evaluator.maxk,
            )

            values = self.evaluator.batch_metrics(
                predictions,
                batch.get("target_tokens", batch["labels"]),
            )

            for key, tensor in values.items():
                gathered = (
                    self.accelerator
                    .gather_for_metrics(tensor)
                )

                collected[key].append(
                    gathered.detach().cpu()
                )

        return self.evaluator.reduce(
            collected
        )