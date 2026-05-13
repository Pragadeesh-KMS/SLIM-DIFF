
from __future__ import annotations

import logging
import os

import torch
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
from peft import (
    LoraConfig, get_peft_model, PeftModel, prepare_model_for_kbit_training,
)

from config import CFG

log = logging.getLogger("slim_did.model")


def load_tokenizer() -> AutoTokenizer:
    tok = AutoTokenizer.from_pretrained(
        CFG.model.model_path,
        trust_remote_code=CFG.model.trust_remote_code,
        use_fast=True,
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    tok.padding_side = "right"
    return tok


def _resolve_attn_impl() -> str:
    want = CFG.model.attn_implementation
    if want == "flash_attention_2":
        try:
            import flash_attn
            return "flash_attention_2"
        except ImportError:
            log.warning("flash_attn requested but not installed → falling back to sdpa")
            return "sdpa"
    return want


def _is_low_vram() -> bool:
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_properties(0).total_memory / 1e9 < 16.0


def load_model_for_training():
    tokenizer = load_tokenizer()
    attn = _resolve_attn_impl()

    bnb = BitsAndBytesConfig(
        load_in_4bit=CFG.model.load_in_4bit,
        bnb_4bit_quant_type=CFG.model.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=CFG.model.bnb_4bit_use_double_quant,
    )


    device_map = {"": 0} if torch.cuda.is_available() else "auto"

    log.info("Loading DiffuCoder-7B-Instruct (4-bit, attn=%s, device_map=%s)...", attn, device_map)
    model = AutoModel.from_pretrained(
        CFG.model.model_path,
        quantization_config=bnb,
        torch_dtype=torch.bfloat16,
        trust_remote_code=CFG.model.trust_remote_code,
        attn_implementation=attn,
        device_map=device_map,
    )


    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=CFG.training.gradient_checkpointing,
        gradient_checkpointing_kwargs=(
            {"use_reentrant": False} if CFG.training.gradient_checkpointing else None
        ),
    )

    lora_cfg = LoraConfig(
        r=CFG.model.lora_r,
        lora_alpha=CFG.model.lora_alpha,
        lora_dropout=CFG.model.lora_dropout,
        target_modules=CFG.model.lora_target_modules,
        bias=CFG.model.lora_bias,

    )
    model = get_peft_model(model, lora_cfg)

    if CFG.training.gradient_checkpointing:

        model.enable_input_require_grads()

    model.print_trainable_parameters()
    log.info("Training model ready.")
    return model, tokenizer


def load_model_for_inference(adapter_path: str | None = None):
    tokenizer = load_tokenizer()
    attn = _resolve_attn_impl()

    use_4bit = _is_low_vram()
    log.info("Inference VRAM-aware load: 4-bit=%s  attn=%s", use_4bit, attn)

    kwargs = dict(
        torch_dtype=torch.bfloat16,
        trust_remote_code=CFG.model.trust_remote_code,
        attn_implementation=attn,
        device_map="auto",
    )
    if use_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    base = AutoModel.from_pretrained(CFG.model.model_path, **kwargs)

    if adapter_path:
        ad_safe = os.path.join(adapter_path, "adapter_model.safetensors")
        ad_bin  = os.path.join(adapter_path, "adapter_model.bin")
        if os.path.exists(ad_safe) or os.path.exists(ad_bin):
            log.info("Loading LoRA adapter from %s", adapter_path)
            model = PeftModel.from_pretrained(base, adapter_path)
            if not use_4bit:

                model = model.merge_and_unload()
                log.info("LoRA merged into base.")
        else:
            log.warning("No adapter at %s → using BASE model (zero-shot baseline).",
                        adapter_path)
            model = base
    else:
        model = base

    model.eval()
    return model, tokenizer
