
from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import PreTrainedTokenizer

from .config import CFG

log = logging.getLogger("slim_did_v2.data")


SYSTEM_PROMPT = (
    "You are a Python single-line bug fixer. "
    "The user will show you a LeetCode problem, the SyntaxError its buggy "
    "solution produced, and the buggy code itself with exactly ONE broken "
    "line replaced by mask tokens. "
    "Your job is to fill the masked positions with the corrected line, "
    "preserving the same indentation as the surrounding code. "
    "Do not modify any other line. "
    "If your corrected line is shorter than the masked region, fill the "
    "remaining positions with spaces."
)


def _user_message(rec: "Record") -> str:
    return (
        "PROBLEM:\n"
        f"{_truncate_content(rec.content)}\n\n"
        "SYNTAX ERROR:\n"
        f"{_truncate_error(rec.buggy_error)}\n\n"
        "Below is the buggy program.  Its broken line is replaced by mask "
        "tokens.  Replace those mask tokens with the corrected line."
    )


def _truncate_error(msg: str) -> str:
    msg = (msg or "").strip()
    cap = CFG.data.error_msg_max_chars
    if len(msg) <= cap:
        return msg
    return "...\n" + msg[-cap:]


def _truncate_content(text: str) -> str:
    text = (text or "").strip()
    cap = CFG.data.content_max_chars
    if len(text) <= cap:
        return text
    return text[:cap].rstrip() + " ..."


@dataclass
class Record:
    code_num: int
    content: str
    original_code: str
    original_line: str
    buggy_line: str
    buggy_code: str
    buggy_error: str
    split: str = "train"


def load_json(json_path: str) -> list[Record]:
    p = Path(json_path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {json_path}")

    with open(p, encoding="utf-8") as f:
        raw = json.load(f)

    out, skipped = [], 0
    for i, item in enumerate(raw):
        if CFG.data.require_clean_pairs:
            if item.get("original_result") != "success":
                skipped += 1; continue
            if item.get("buggy_result") != "fail":
                skipped += 1; continue

        original_line = (item.get("original_line") or "")
        buggy_line    = (item.get("buggy_line")    or "")
        buggy_code    = (item.get("buggy_code")    or "")

        if not original_line.strip() or not buggy_line.strip() or not buggy_code.strip():
            skipped += 1; continue
        if original_line.strip() == buggy_line.strip():
            skipped += 1; continue

        if buggy_line not in buggy_code:
            located = False
            for code_line in buggy_code.split("\n"):
                if code_line.strip() == buggy_line.strip():
                    buggy_line = code_line
                    located = True
                    break
            if not located:
                skipped += 1; continue

        out.append(Record(
            code_num      = item.get("code_num", i + 1),
            content       = (item.get("content") or "").strip(),
            original_code = (item.get("original_code") or "").strip(),
            original_line = original_line,
            buggy_line    = buggy_line,
            buggy_code    = buggy_code.strip(),
            buggy_error   = (item.get("buggy_error") or "").strip(),
        ))

    log.info("Loaded %d records (skipped %d)", len(out), skipped)
    return out


def split_records(records: list[Record]) -> dict[str, list[Record]]:
    rng = random.Random(CFG.seed)
    shuffled = records[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(CFG.data.train_ratio * n)
    n_val   = int(CFG.data.val_ratio * n)
    splits = {
        "train":      shuffled[:n_train],
        "validation": shuffled[n_train:n_train + n_val],
        "test":       shuffled[n_train + n_val:],
    }
    for name, recs in splits.items():
        for r in recs:
            r.split = name
    log.info("Split — train: %d  val: %d  test: %d",
             len(splits["train"]), len(splits["validation"]), len(splits["test"]))
    return splits


def get_mask_token_id(tok: PreTrainedTokenizer) -> int:
    if getattr(tok, "mask_token_id", None) is not None:
        return tok.mask_token_id
    for cand in ("<[MASK_TOKEN]>", "<|mask|>", "<mask>", "[MASK]"):
        mid = tok.convert_tokens_to_ids(cand)
        if isinstance(mid, int) and mid not in (None, getattr(tok, "unk_token_id", None), 0):
            return mid
    raise RuntimeError("Could not locate a mask token id on this tokenizer.")


def get_pad_token_id(tok: PreTrainedTokenizer) -> int:
    if tok.pad_token_id is not None:
        return tok.pad_token_id
    return tok.eos_token_id


def get_space_token_id(tok: PreTrainedTokenizer) -> int:
    ids = tok(" ", add_special_tokens=False)["input_ids"]
    if not ids:

        return get_pad_token_id(tok)
    return int(ids[0])


def build_chat_prefix(rec: Record, tokenizer) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": _user_message(rec)},
    ]
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False,
    )


def _find_char_span(code: str, line: str) -> Optional[tuple[int, int]]:
    i = code.find(line)
    if i != -1:
        return i, i + len(line)
    for cl in code.split("\n"):
        if cl.strip() == line.strip():
            i = code.find(cl)
            if i != -1:
                return i, i + len(cl)
    return None


def split_code_around_line(
    tokenizer, code: str, line: str,
) -> Optional[dict]:
    span = _find_char_span(code, line)
    if span is None:
        return None
    cs, ce = span
    return {
        "code_before_ids": list(tokenizer(code[:cs], add_special_tokens=False)["input_ids"]),
        "code_after_ids":  list(tokenizer(code[ce:], add_special_tokens=False)["input_ids"]),
        "buggy_len_tok":   len(tokenizer(code[cs:ce], add_special_tokens=False)["input_ids"]),
        "char_start":      cs,
        "char_end":        ce,
    }


def compute_mask_length(buggy_full_len: int, target_full_len: int,
                        *, for_training: bool) -> int:
    base = max(buggy_full_len, target_full_len)
    mult = (
        CFG.data.mask_len_multiplier_train if for_training
        else CFG.data.mask_len_multiplier_infer
    )
    L = int(round(base * mult)) + CFG.data.mask_len_buffer
    L = max(L, CFG.data.mask_len_min, target_full_len + 1, buggy_full_len + 1)
    L = min(L, CFG.data.max_line_tokens)
    return L


def build_infill_item(
    rec: Record,
    tokenizer,
    mask_token_id: int,
    space_token_id: int,
    *,
    for_training: bool,
) -> Optional[dict]:
    chat_prefix = build_chat_prefix(rec, tokenizer)
    prefix_ids  = tokenizer(chat_prefix, add_special_tokens=False)["input_ids"]

    split = split_code_around_line(tokenizer, rec.buggy_code, rec.buggy_line)
    if split is None:
        return None
    code_before     = split["code_before_ids"]
    code_after      = split["code_after_ids"]
    buggy_full_len  = split["buggy_len_tok"]


    if for_training:
        target_full_ids = tokenizer(rec.original_line,
                                     add_special_tokens=False)["input_ids"]
        if not target_full_ids:
            return None
        target_len = len(target_full_ids)
    else:
        target_full_ids = []
        target_len = 0

    L = compute_mask_length(buggy_full_len, target_len, for_training=for_training)

    if for_training:
        target_seq = list(target_full_ids[:L])
        if len(target_seq) < L:
            target_seq = target_seq + [space_token_id] * (L - len(target_seq))
    else:
        target_seq = None

    if for_training:
        body = list(code_before) + list(target_seq) + list(code_after)
    else:
        body = list(code_before) + [mask_token_id] * L + list(code_after)

    input_ids = list(prefix_ids) + body

    max_total = (
        CFG.data.max_total_tokens_train if for_training
        else CFG.data.max_total_tokens_infer
    )
    if len(input_ids) > max_total:
        return None

    mask_start = len(prefix_ids) + len(code_before)
    mask_end   = mask_start + L

    return {
        "input_ids":          input_ids,
        "target_ids":         target_seq,
        "mask_start":         mask_start,
        "mask_end":           mask_end,
        "n_prompt_toks":      len(prefix_ids),
        "code_section_start": len(prefix_ids),
        "buggy_line":         rec.buggy_line,
        "meta": {
            "code_num":      rec.code_num,
            "content":       rec.content,
            "original_code": rec.original_code,
            "original_line": rec.original_line,
            "buggy_line":    rec.buggy_line,
            "buggy_code":    rec.buggy_code,
            "buggy_error":   rec.buggy_error,
        },
    }


class InfillDataset(Dataset):
    def __init__(
        self,
        records: list[Record],
        tokenizer: PreTrainedTokenizer,
        mask_token_id: int,
        space_token_id: int,
    ):
        self.items: list[dict] = []
        skipped = 0
        for rec in tqdm(records, desc="Tokenising", unit="rec", leave=False):
            it = build_infill_item(
                rec, tokenizer, mask_token_id, space_token_id, for_training=True,
            )
            if it is None:
                skipped += 1
            else:
                self.items.append(it)
        log.info("InfillDataset: %d items (skipped %d, too long / locate-fail)",
                 len(self.items), skipped)

    def __len__(self):  return len(self.items)
    def __getitem__(self, i):  return self.items[i]


def make_collate_fn(pad_token_id: int):
    def _collate(batch: list[dict]) -> dict:
        B = len(batch)
        max_L_total = max(len(it["input_ids"]) for it in batch)
        max_L_mask  = max(it["mask_end"] - it["mask_start"] for it in batch)

        input_ids   = torch.full((B, max_L_total), pad_token_id, dtype=torch.long)
        attn_mask   = torch.zeros(B, max_L_total, dtype=torch.long)
        target_ids  = torch.full((B, max_L_mask), pad_token_id, dtype=torch.long)
        target_mask = torch.zeros(B, max_L_mask, dtype=torch.long)
        mask_start  = torch.zeros(B, dtype=torch.long)
        mask_end    = torch.zeros(B, dtype=torch.long)

        meta_list = []
        for i, it in enumerate(batch):
            ids = it["input_ids"]
            input_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            attn_mask[i, :len(ids)] = 1
            ms, me = it["mask_start"], it["mask_end"]
            mask_start[i] = ms
            mask_end[i]   = me
            tgt = it["target_ids"]
            target_ids[i, :len(tgt)] = torch.tensor(tgt, dtype=torch.long)
            target_mask[i, :len(tgt)] = 1
            meta_list.append(it["meta"])

        return {
            "input_ids":      input_ids,
            "attention_mask": attn_mask,
            "target_ids":     target_ids,
            "target_mask":    target_mask,
            "mask_start":     mask_start,
            "mask_end":       mask_end,
            "meta":           meta_list,
        }
    return _collate


def make_dataloader(
    records: list[Record],
    tokenizer: PreTrainedTokenizer,
    *,
    shuffle: bool,
    batch_size: int,
) -> DataLoader:
    mask_id  = get_mask_token_id(tokenizer)
    space_id = get_space_token_id(tokenizer)
    pad_id   = get_pad_token_id(tokenizer)
    ds = InfillDataset(records, tokenizer, mask_id, space_id)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=CFG.training.dataloader_num_workers,
        collate_fn=make_collate_fn(pad_id),
        drop_last=False,
        pin_memory=torch.cuda.is_available(),
    )
