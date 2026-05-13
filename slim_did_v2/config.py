
from dataclasses import dataclass, field
from typing import List


@dataclass
class ModelConfig:
    model_path: str = "ByteDance-Seed/Stable-DiffCoder-8B-Instruct"
    trust_remote_code: bool = True

    attn_implementation: str = "sdpa"


    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True


    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
    ])
    lora_bias: str = "none"


@dataclass
class DataConfig:
    json_path: str = "data/leetcode_with_errors.json"

    train_ratio: float = 0.80
    val_ratio:   float = 0.10


    max_total_tokens_train: int = 640
    max_total_tokens_infer: int = 1024
    max_line_tokens:        int = 64


    mask_len_multiplier_train: float = 1.2
    mask_len_multiplier_infer: float = 1.4
    mask_len_buffer:    int = 4
    mask_len_min:       int = 12


    content_max_chars:    int = 800
    error_msg_max_chars:  int = 240


    require_clean_pairs: bool = True


@dataclass
class TrainingConfig:
    output_dir: str = "slim_did_v2_ckpts"
    results_dir: str = "eval/compare_runs"


    num_epochs:                  int   = 2
    batch_size:                  int   = 1
    gradient_accumulation_steps: int   = 4
    learning_rate:               float = 1e-4
    weight_decay:                float = 0.01
    max_grad_norm:               float = 1.0
    warmup_ratio:                float = 0.05
    lr_scheduler:                str   = "cosine"

    gradient_checkpointing:  bool = True
    use_8bit_optimizer:      bool = True
    dataloader_num_workers:  int  = 0


    t_min: float = 0.30
    t_max: float = 1.00


    save_every_n_steps:        int = 200
    eval_every_n_steps:        int = 200
    keep_last_n_checkpoints:   int = 3


    early_stopping_patience:   int = 9999


    quick_eval_n: int = 32


    infer_steps:        int   = 12
    infer_block_length: int   = 8
    infer_temperature:  float = 0.0
    infer_top_p:        float = 1.0
    infer_alg_temp:     float = 0.0
    train_eval_steps:   int   = 8


@dataclass
class SlimDidV2Config:
    model:    ModelConfig    = field(default_factory=ModelConfig)
    data:     DataConfig     = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    device: str = "cuda"
    seed:   int = 42


CFG = SlimDidV2Config()
