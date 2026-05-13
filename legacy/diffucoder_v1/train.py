
from __future__ import annotations

import json
import logging
import os
import random
import shutil
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.optim import AdamW
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup


def _make_optimizer(params):
    if CFG.training.use_8bit_optimizer:
        try:
            import bitsandbytes as bnb
            return bnb.optim.PagedAdamW8bit(
                params,
                lr=CFG.training.learning_rate,
                weight_decay=CFG.training.weight_decay,
                betas=(0.9, 0.999),
                eps=1e-8,
            )
        except Exception as e:
            log_msg = "8-bit optimizer unavailable (%s) — falling back to AdamW"
            logging.getLogger("slim_did.train").warning(log_msg, e)
    return AdamW(
        params,
        lr=CFG.training.learning_rate,
        weight_decay=CFG.training.weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8,
    )

from config import CFG
from dataset import (
    load_json, split_records, make_dataloader,
    get_mask_token_id,
)
from loss import sample_noise_level, apply_infill_masking, diffusion_infill_loss
from inference import quick_eval

log = logging.getLogger("slim_did.train")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_speed_knobs():
    if not torch.cuda.is_available():
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    torch.set_grad_enabled(True)
    log.info("Speed knobs: TF32=on  cudnn.benchmark=on  matmul=high")


def _ckpt_dir(output_dir: str, step: int) -> Path:
    return Path(output_dir) / f"step_{step:06d}"


def _existing_ckpts(output_dir: str) -> list[Path]:
    od = Path(output_dir)
    if not od.exists():
        return []
    return sorted(
        [p for p in od.iterdir() if p.is_dir() and p.name.startswith("step_")],
        key=lambda p: int(p.name.split("_")[1]),
    )


def latest_checkpoint(output_dir: str) -> Optional[Path]:
    cps = _existing_ckpts(output_dir)
    return cps[-1] if cps else None


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    *,
    step: int,
    epoch: int,
    best_metric: float,
    output_dir: str,
    is_best: bool = False,
):
    d = _ckpt_dir(output_dir, step)
    d.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(str(d))
    torch.save(optimizer.state_dict(), d / "optimizer.pt")
    torch.save(scheduler.state_dict(), d / "scheduler.pt")
    torch.save(
        {
            "python": random.getstate(),
            "numpy":  np.random.get_state(),
            "torch":  torch.get_rng_state(),
            "cuda":   torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        },
        d / "rng_states.pt",
    )
    state = {
        "step":         step,
        "epoch":        epoch,
        "best_metric":  best_metric,
        "timestamp":    time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (d / "training_state.json").write_text(json.dumps(state, indent=2))


    cps = [p for p in _existing_ckpts(output_dir) if p != d]
    while len(cps) >= CFG.training.keep_last_n_checkpoints:
        old = cps.pop(0)
        try:
            shutil.rmtree(old)
        except Exception:
            pass


    if is_best:
        best_link = Path(output_dir) / "best"
        if best_link.exists() or best_link.is_symlink():
            try:
                if best_link.is_symlink() or best_link.is_file():
                    best_link.unlink()
                else:
                    shutil.rmtree(best_link)
            except Exception:
                pass
        try:
            best_link.symlink_to(d.resolve())
        except OSError:

            shutil.copytree(str(d), str(best_link), dirs_exist_ok=True)

    log.info("Saved checkpoint: %s%s", d, "  [BEST]" if is_best else "")


def maybe_resume(model, optimizer, scheduler, output_dir: str):
    cp = latest_checkpoint(output_dir)
    if cp is None:
        return 0, 0, -1.0

    log.info("Resuming from %s", cp)
    state = json.loads((cp / "training_state.json").read_text())


    model.load_adapter(str(cp), adapter_name="default")

    if (cp / "optimizer.pt").exists():
        optimizer.load_state_dict(torch.load(cp / "optimizer.pt", map_location="cpu"))
    if (cp / "scheduler.pt").exists():
        scheduler.load_state_dict(torch.load(cp / "scheduler.pt", map_location="cpu"))
    if (cp / "rng_states.pt").exists():
        rng = torch.load(cp / "rng_states.pt", map_location="cpu")
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if torch.cuda.is_available() and rng["cuda"]:
            try:
                torch.cuda.set_rng_state_all(rng["cuda"])
            except Exception:
                pass

    return state["step"], state["epoch"], state.get("best_metric", -1.0)


def train(json_path: str, output_dir: str):
    set_seed(CFG.seed)
    configure_speed_knobs()
    Path(output_dir).mkdir(parents=True, exist_ok=True)


    log.info("Loading dataset from %s ...", json_path)
    records = load_json(json_path)
    splits  = split_records(records)
    train_recs = splits["train"]
    val_recs   = splits["validation"]


    from model import load_model_for_training
    model, tokenizer = load_model_for_training()
    mask_token_id = get_mask_token_id(tokenizer)
    device = torch.device(CFG.device)


    train_loader = make_dataloader(
        train_recs, tokenizer,
        shuffle=True, batch_size=CFG.training.batch_size,
    )
    log.info("Batches/epoch: %d  (eff. batch %d)",
             len(train_loader), CFG.training.batch_size * CFG.training.gradient_accumulation_steps)


    optimizer = _make_optimizer(
        [p for p in model.parameters() if p.requires_grad]
    )
    log.info("Optimizer: %s", type(optimizer).__name__)
    total_optim_steps = max(
        1,
        len(train_loader) // CFG.training.gradient_accumulation_steps
        * CFG.training.num_epochs,
    )
    warmup_steps = max(1, int(total_optim_steps * CFG.training.warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optim_steps,
    )
    log.info("Total optim steps: %d  warmup: %d", total_optim_steps, warmup_steps)


    start_step, start_epoch, best_metric = maybe_resume(model, optimizer, scheduler, output_dir)
    no_improve = 0
    global_step = start_step


    epoch_bar = tqdm(
        range(start_epoch, CFG.training.num_epochs),
        desc="Epochs", unit="ep",
    )
    for epoch in epoch_bar:
        model.train()
        optimizer.zero_grad()

        running = {"loss": 0.0, "tok_acc": 0.0, "n": 0}

        batch_bar = tqdm(
            train_loader, desc=f"Epoch {epoch+1}", unit="batch", leave=False,
        )
        for batch_idx, batch in enumerate(batch_bar):
            input_ids   = batch["input_ids"].to(device, non_blocking=True)

            attn_mask   = batch["attention_mask"].to(device, non_blocking=True).to(torch.bool)
            target_mask = batch["target_mask"].to(device, non_blocking=True)
            mask_start  = batch["mask_start"].to(device, non_blocking=True)
            mask_end    = batch["mask_end"].to(device, non_blocking=True)
            B = input_ids.shape[0]


            t = sample_noise_level(B, device)
            noisy_ids, is_masked_full = apply_infill_masking(
                input_ids, mask_start, mask_end, target_mask, t, mask_token_id,
            )


            out = model(input_ids=noisy_ids, attention_mask=attn_mask)
            logits = out.logits if hasattr(out, "logits") else out[0]


            loss, stats = diffusion_infill_loss(
                logits, input_ids, is_masked_full, t,
            )
            loss = loss / CFG.training.gradient_accumulation_steps
            loss.backward()

            running["loss"]    += stats["loss"]
            running["tok_acc"] += stats["token_accuracy"]
            running["n"]       += 1


            if (batch_idx + 1) % CFG.training.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), CFG.training.max_grad_norm,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                avg_loss = running["loss"]    / max(running["n"], 1)
                avg_acc  = running["tok_acc"] / max(running["n"], 1)
                lr = scheduler.get_last_lr()[0]
                batch_bar.set_postfix(
                    loss=f"{avg_loss:.4f}",
                    tok_acc=f"{avg_acc:.3f}",
                    lr=f"{lr:.2e}",
                    t=f"{stats['mean_t']:.2f}",
                )


                if global_step % CFG.training.eval_every_n_steps == 0:
                    metrics = quick_eval(
                        model, tokenizer, val_recs,
                        n=CFG.training.quick_eval_n,
                    )
                    metric = metrics.get("execution_pass_rate", 0.0)
                    is_best = metric > best_metric
                    if is_best:
                        best_metric = metric
                        no_improve = 0
                    else:
                        no_improve += 1

                    log.info(
                        "[EVAL step=%d]  exec=%.4f  em=%.4f  best=%.4f  patience=%d/%d",
                        global_step,
                        metrics.get("execution_pass_rate", 0.0),
                        metrics.get("exact_match_rate", 0.0),
                        best_metric, no_improve, CFG.training.early_stopping_patience,
                    )
                    model.train()
                    save_checkpoint(
                        model, optimizer, scheduler,
                        step=global_step, epoch=epoch,
                        best_metric=best_metric,
                        output_dir=output_dir, is_best=is_best,
                    )

                    if no_improve >= CFG.training.early_stopping_patience:
                        log.info("Early-stopping at step %d", global_step)
                        return

                elif global_step % CFG.training.save_every_n_steps == 0:
                    save_checkpoint(
                        model, optimizer, scheduler,
                        step=global_step, epoch=epoch,
                        best_metric=best_metric,
                        output_dir=output_dir, is_best=False,
                    )


                running = {"loss": 0.0, "tok_acc": 0.0, "n": 0}

        epoch_bar.set_postfix(step=global_step, best=f"{best_metric:.4f}")


    save_checkpoint(
        model, optimizer, scheduler,
        step=global_step,
        epoch=CFG.training.num_epochs - 1,
        best_metric=best_metric,
        output_dir=output_dir,
        is_best=False,
    )
    log.info("Training complete.  Best execution_pass_rate: %.4f", best_metric)
    log.info("Best checkpoint: %s/best", output_dir)
