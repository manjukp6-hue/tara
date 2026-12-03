#!/usr/bin/env python3
"""
TARA Standalone Supervised Fine-Tuning (SFT) Engine
=============================================================================
Dual environment support: Google Colab & Kaggle GPU acceleration.
Features:
- Prompt-Target masking (-100 on user tokens, backpropagation on assistant tokens).
- 14-domain JIT streaming & dynamic ShardLedger deduplication.
- Dynamic checkpointing with automatic best milestone tracking & GDrive sync.
- Live generation probes across Kannada, Reasoning, Code, and Science.
=============================================================================
"""

import argparse
import copy
import json
import math
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Add repository root and tara_training to sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAINING_DIR = os.path.dirname(SCRIPT_DIR)
REPO_ROOT = os.path.dirname(TRAINING_DIR)

for p in (REPO_ROOT, TRAINING_DIR, SCRIPT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from model_dataset import TaraForCausalLM, TaraNativeTokenizer
from gdrive_sync import (
    is_checkpoint_loss_healthy,
    extract_checkpoint_loss_health,
    save_safetensors_sharded,
    resolve_max_shard_size_bytes,
)
from sft_dataset import (
    CANONICAL_DOMAINS,
    MultiDomainSftDataset,
    SftShardLedger,
    format_chat_prompt,
    normalize_domain,
    parse_domain_weights,
    discover_sft_shards,
    list_hf_sft_shards,
    jit_download_single_sft_shard,
)


def detect_cloud_environment() -> Dict[str, Any]:
    """Detects whether running on Google Colab, Kaggle, or Standalone GPU host."""
    env_info = {
        "is_colab": os.path.exists("/content"),
        "is_kaggle": os.path.exists("/kaggle/working"),
        "platform_name": "Standalone Host",
        "default_output_dir": "storage/models/sft_checkpoints",
        "default_data_dir": "storage/datasets",
        "gdrive_supported": False,
    }

    if env_info["is_kaggle"]:
        env_info["platform_name"] = "Kaggle Environment"
        env_info["default_output_dir"] = "/kaggle/working/sft_checkpoints"
        env_info["default_data_dir"] = "/kaggle/working/datasets"
    elif env_info["is_colab"]:
        env_info["platform_name"] = "Google Colab Environment"
        env_info["default_output_dir"] = "/content/sft_checkpoints"
        env_info["default_data_dir"] = "/content/datasets"
        env_info["gdrive_supported"] = True

    return env_info


def mount_gdrive_if_colab() -> Optional[str]:
    """Mounts Google Drive on Google Colab and returns backup destination path."""
    if not os.path.exists("/content"):
        return None
    try:
        from google.colab import drive

        drive_mount = "/content/drive"
        if not os.path.exists(f"{drive_mount}/MyDrive"):
            print("[GDrive] Mounting Google Drive in Colab...", flush=True)
            drive.mount(drive_mount)
        backup_dir = f"{drive_mount}/MyDrive/tara_sft_checkpoints"
        os.makedirs(backup_dir, exist_ok=True)
        print(f"[GDrive] Backup persistence active -> {backup_dir}", flush=True)
        return backup_dir
    except Exception as e:
        print(f"[GDrive Notice] Google Drive mounting skipped or unavailable: {e}", flush=True)
        return None


def sync_to_gdrive(source_dir: str, gdrive_dir: Optional[str]):
    """Mirror checkpoint artifacts to Google Drive for disaster recovery."""
    if not gdrive_dir or not os.path.exists(gdrive_dir):
        return
    try:
        for item in os.listdir(source_dir):
            if item.endswith((".safetensors", ".json", ".pt", "COMMITTED")):
                s_path = os.path.join(source_dir, item)
                d_path = os.path.join(gdrive_dir, item)
                if os.path.isfile(s_path):
                    shutil.copy2(s_path, d_path)
        print(f"[GDrive Sync] Checkpoint mirrored to {gdrive_dir}", flush=True)
    except Exception as e:
        print(f"[GDrive Sync Warning] Failed to mirror checkpoint: {e}", flush=True)


def upload_sft_checkpoint_to_hf(
    source_dir: str,
    hf_repo: Optional[str],
    hf_token: Optional[str],
    step: int,
    is_best: bool = False,
):
    """Safely mirrors SFT checkpoint artifacts to Hugging Face model repository."""
    if not hf_repo or not hf_token:
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=hf_token)
        prefix = "sft_checkpoints/best_milestone" if is_best else f"sft_checkpoints/step_{step:04d}"
        print(f"[HF Upload] Uploading SFT checkpoint to {hf_repo}:{prefix}...", flush=True)
        api.upload_folder(
            folder_path=source_dir,
            repo_id=hf_repo,
            repo_type="model",
            path_in_repo=prefix,
            token=hf_token,
        )
        print(f"[HF Upload Complete] SFT checkpoint synchronized to {hf_repo}:{prefix}", flush=True)
    except Exception as e:
        print(f"[HF Upload Notice] Could not upload checkpoint to Hugging Face: {e}", flush=True)


def resolve_highest_base_checkpoint(
    local_dirs: Optional[List[str]] = None,
    gdrive_mount: Optional[str] = None,
    hf_repo: Optional[str] = "manjukp6/tara",
    hf_token: Optional[str] = None,
    target_work_dir: str = ".",
) -> Tuple[int, str]:
    """
    Dynamically scans Local TPU/GPU folders, Google Drive, and Hugging Face repositories
    to select and optionally download the absolute highest base model checkpoint dynamically
    without requiring any hardcoded step numbers or hardcoded paths.
    """
    highest_step = -1
    best_source = None
    best_type = None

    if local_dirs is None:
        local_dirs = [
            "tara_checkpoints_tpu/normal_checkpoint",
            "tara_checkpoints_tpu/best_milestone",
            "checkpoints_tpu",
            "storage/models/checkpoints_tpu",
            "tara_checkpoints/normal_checkpoint",
            "tara_checkpoints/best_milestone",
            "storage/models",
            "storage/models/tara_candidate_v1",
            "storage/models/promoted_tpu_stage0_pretraining",
            "storage/models/base",
            "neural_model_v1",
        ]

    # 1. Local Filesystem Scan
    for root_dir in local_dirs:
        if not os.path.exists(root_dir):
            continue
        if os.path.exists(os.path.join(root_dir, "config.json")):
            m = re.search(r"step_(\d+)", root_dir)
            s = int(m.group(1)) if m else 0
            if s > highest_step:
                highest_step = s
                best_source = root_dir
                best_type = "local"
        if os.path.isdir(root_dir):
            for item in os.listdir(root_dir):
                candidate = os.path.join(root_dir, item)
                if os.path.isdir(candidate) and os.path.exists(os.path.join(candidate, "config.json")):
                    m = re.search(r"step_(\d+)", item)
                    s = int(m.group(1)) if m else 0
                    if s > highest_step:
                        highest_step = s
                        best_source = candidate
                        best_type = "local"

    # 2. Google Drive Scan
    gdrive_base = gdrive_mount or "/content/drive/MyDrive"
    if os.path.exists(gdrive_base):
        g_candidates = [
            os.path.join(gdrive_base, "tara_checkpoints_tpu/normal_checkpoint"),
            os.path.join(gdrive_base, "tara_checkpoints_tpu/best_milestone"),
            os.path.join(gdrive_base, "tara_checkpoints/normal_checkpoint"),
            os.path.join(gdrive_base, "tara_checkpoints/best_milestone"),
            os.path.join(gdrive_base, "tara_models"),
        ]
        for g_root in g_candidates:
            if not os.path.exists(g_root):
                continue
            for item in os.listdir(g_root):
                candidate = os.path.join(g_root, item)
                if os.path.isdir(candidate) and os.path.exists(os.path.join(candidate, "config.json")):
                    m = re.search(r"step_(\d+)", item)
                    s = int(m.group(1)) if m else 0
                    if s > highest_step:
                        highest_step = s
                        best_source = candidate
                        best_type = "gdrive"

    # 3. Hugging Face Repository Scan
    if hf_repo:
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=hf_token)
            files = api.list_repo_files(hf_repo, repo_type="model")
            hf_steps = []
            for f in files:
                m = re.search(r"step_(\d+)", f)
                if m and ("normal_checkpoint" in f or "best_milestone" in f or "checkpoints" in f):
                    hf_steps.append((int(m.group(1)), f))
            if hf_steps:
                max_hf_step, max_f = max(hf_steps, key=lambda x: x[0])
                if max_hf_step > highest_step:
                    highest_step = max_hf_step
                    pattern_prefix = max_f.split("/step_")[0] + f"/step_{highest_step}"
                    best_source = pattern_prefix
                    best_type = "hf"
        except Exception as e:
            print(f"[Base Resolver Notice] Hugging Face scan skipped: {e}", flush=True)

    # If Hugging Face is the highest or local not yet downloaded
    if best_type == "hf" and best_source:
        print(f"[Base Resolver] Discovered highest Step {highest_step} on Hugging Face ({best_source}). Downloading...", flush=True)
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=hf_repo,
            repo_type="model",
            local_dir=target_work_dir,
            allow_patterns=[f"{best_source}/*"],
            token=hf_token,
            max_workers=4,
        )
        resolved_path = os.path.join(target_work_dir, best_source)
        if os.path.exists(resolved_path):
            return highest_step, resolved_path

    if best_source:
        return highest_step, best_source

    fallback = "storage/models/tara_candidate_v1"
    return 0, fallback


def verify_sft_checkpoint_strict(
    checkpoint_dir: str,
    require_optimizer: bool = True,
    is_tpu: bool = False,
) -> Tuple[bool, str]:
    """
    Performs rigorous 100% fail-closed verification of an SFT checkpoint prior to resumption:
    1. Directory existence and COMMITTED verification marker.
    2. config.json validity, parsability, and essential architectural dimensions.
    3. tokenizer.json existence and non-zero size.
    4. Model weights (model.safetensors) existence, non-empty, and safetensors deserialization check.
    5. Optimizer state existence and integrity (optimizer_state.pt for GPU, optimizer_state.safetensors for TPU).
    6. sft_checkpoint_state.json existence, valid JSON, step > 0, finite loss.
    7. Loss health audit (finite, non-NaN, non-infinite).
    Returns (True, "") if 100% verified, or (False, error_reason) on ANY failure.
    """
    if not os.path.isdir(checkpoint_dir):
        return False, f"Directory does not exist: {checkpoint_dir}"

    committed_path = os.path.join(checkpoint_dir, "COMMITTED")
    if not os.path.isfile(committed_path):
        return False, f"Missing atomic COMMITTED marker in {checkpoint_dir}"

    cfg_path = os.path.join(checkpoint_dir, "config.json")
    if not os.path.isfile(cfg_path):
        return False, f"Missing config.json in {checkpoint_dir}"
    try:
        with open(cfg_path, "r", encoding="utf-8") as cf:
            cfg = json.load(cf)
        for req_k in ("vocab_size", "hidden_size", "num_hidden_layers"):
            if req_k not in cfg or not isinstance(cfg[req_k], int) or cfg[req_k] <= 0:
                return False, f"config.json invalid or missing '{req_k}' in {checkpoint_dir}"
    except Exception as e:
        return False, f"Corrupted config.json: {e}"

    tok_path = os.path.join(checkpoint_dir, "tokenizer.json")
    if not (os.path.isfile(tok_path) and os.path.getsize(tok_path) > 0):
        return False, f"Missing or empty tokenizer.json in {checkpoint_dir}"

    sf_path = os.path.join(checkpoint_dir, "model.safetensors")
    idx_path = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    has_valid_weights = False

    if os.path.isfile(idx_path) and os.path.getsize(idx_path) > 0:
        try:
            with open(idx_path, "r", encoding="utf-8") as idxf:
                idx_data = json.load(idxf)
            wmap = idx_data.get("weight_map", {})
            if not wmap:
                return False, f"Empty weight_map in {idx_path}"
            unique_shards = sorted(set(wmap.values()))
            if not unique_shards:
                return False, f"No shard files specified in {idx_path}"
            for sf_name in unique_shards:
                s_path = os.path.join(checkpoint_dir, sf_name)
                if not (os.path.isfile(s_path) and os.path.getsize(s_path) > 0):
                    return False, f"Missing or empty sharded safetensors file: {s_path}"
                if is_tpu:
                    from safetensors.numpy import load_file
                    shard_t = load_file(s_path)
                else:
                    from safetensors.torch import load_file
                    shard_t = load_file(s_path, device="cpu")
                if not shard_t:
                    return False, f"Empty tensor dictionary in shard {s_path}"
            has_valid_weights = True
        except Exception as e:
            return False, f"Corrupted sharded safetensors index or shards in {checkpoint_dir}: {e}"
    elif os.path.isfile(sf_path) and os.path.getsize(sf_path) > 0:
        try:
            if is_tpu:
                from safetensors.numpy import load_file
                st = load_file(sf_path)
            else:
                from safetensors.torch import load_file
                st = load_file(sf_path, device="cpu")
            if not st:
                return False, f"Empty model weights dictionary in {sf_path}"
            has_valid_weights = True
        except Exception as e:
            return False, f"Corrupted model.safetensors deserialization failed: {e}"

    if not has_valid_weights:
        return False, f"Missing valid model weights (neither model.safetensors nor verified sharded index/shards found): {checkpoint_dir}"

    state_path = os.path.join(checkpoint_dir, "sft_checkpoint_state.json")
    if not os.path.isfile(state_path):
        return False, f"Missing sft_checkpoint_state.json in {checkpoint_dir}"
    try:
        with open(state_path, "r", encoding="utf-8") as sf:
            sdata = json.load(sf)
        step = int(sdata.get("step", -1))
        loss = float(sdata.get("loss", float("nan")))
        if step <= 0:
            return False, f"Invalid step {step} in {state_path}"
        if not math.isfinite(loss) or loss <= 0.0:
            return False, f"Non-finite or invalid loss {loss} in {state_path}"
    except Exception as e:
        return False, f"Corrupted sft_checkpoint_state.json: {e}"

    if require_optimizer:
        if is_tpu:
            opt_path = os.path.join(checkpoint_dir, "optimizer_state.safetensors")
            if not (os.path.isfile(opt_path) and os.path.getsize(opt_path) > 0):
                return False, f"Missing or empty optimizer_state.safetensors in {checkpoint_dir}"
            try:
                from safetensors.numpy import load_file
                opt_flat = load_file(opt_path)
                if not opt_flat:
                    return False, f"Empty optimizer state in {opt_path}"
            except Exception as e:
                return False, f"Corrupted optimizer_state.safetensors: {e}"
        else:
            opt_path = os.path.join(checkpoint_dir, "optimizer_state.pt")
            if not (os.path.isfile(opt_path) and os.path.getsize(opt_path) > 0):
                return False, f"Missing or empty optimizer_state.pt in {checkpoint_dir}"
            try:
                import zipfile
                if zipfile.is_zipfile(opt_path):
                    with zipfile.ZipFile(opt_path, "r") as zf:
                        if zf.testzip() is not None:
                            return False, f"Corrupted zip in {opt_path}"
                opt_payload = torch.load(opt_path, map_location="cpu")
                if not isinstance(opt_payload, dict) or not ("optimizer_state_dict" in opt_payload or "optimizer" in opt_payload):
                    return False, f"optimizer_state.pt missing optimizer_state_dict or optimizer in {checkpoint_dir}"
            except Exception as e:
                return False, f"Corrupted optimizer_state.pt: {e}"

    return True, ""


def resolve_highest_sft_checkpoint(
    local_output_dir: str,
    gdrive_dir: Optional[str] = None,
    hf_repo: Optional[str] = None,
    hf_token: Optional[str] = None,
    require_optimizer: bool = True,
) -> Tuple[int, Optional[str]]:
    """
    Scans local output directory, Google Drive, and Hugging Face repository
    to automatically identify the highest step SFT checkpoint and select it for resumption.
    Applies 100% Strict Verification:
    - Rejects any candidate failing structural or deserialization audit.
    - If a candidate checkpoint has diverged loss (> 1.5x best loss), it is rejected.
    - Audits previous normal checkpoint backups.
    - If all normal checkpoints are diverged, safely falls back to verified best_sft_milestone.
    """
    candidates: List[Tuple[int, float, str]] = []
    ref_best_loss = float("inf")
    bm_source: Optional[str] = None
    bm_step: int = -1

    # Helper to check a candidate folder
    def check_candidate(candidate_dir: str):
        nonlocal ref_best_loss, bm_source, bm_step
        if not os.path.isdir(candidate_dir):
            return

        # 100% Strict Fail-Closed Verification
        ok, reason = verify_sft_checkpoint_strict(candidate_dir, require_optimizer=require_optimizer, is_tpu=False)
        if not ok:
            return

        s, l, bl = extract_checkpoint_loss_health(candidate_dir)
        is_bm = "best_sft_milestone" in candidate_dir or "best_milestone" in candidate_dir
        if math.isfinite(l) and l > 0.0:
            if is_bm:
                ref_best_loss = min(ref_best_loss, l)
        if math.isfinite(bl) and bl > 0.0:
            ref_best_loss = min(ref_best_loss, bl)

        if s >= 0:
            if is_bm:
                if s > bm_step:
                    bm_step = s
                    bm_source = candidate_dir
            else:
                candidates.append((s, l, candidate_dir))

    # 1. Scan Local Directory & Subfolders
    if os.path.exists(local_output_dir):
        check_candidate(local_output_dir)
        for item in os.listdir(local_output_dir):
            check_candidate(os.path.join(local_output_dir, item))

    # 2. Scan Google Drive Backup Directory & Subfolders
    if gdrive_dir and os.path.exists(gdrive_dir):
        check_candidate(gdrive_dir)
        for item in os.listdir(gdrive_dir):
            check_candidate(os.path.join(gdrive_dir, item))

    # 3. Scan Hugging Face Repository
    if hf_repo:
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=hf_token)
            files = api.list_repo_files(hf_repo)
            hf_steps = []
            for f in files:
                m = re.search(r"sft_checkpoints/step_(\d+)", f)
                if m:
                    hf_steps.append((int(m.group(1)), f))
            if hf_steps:
                max_hf_step, _ = max(hf_steps, key=lambda x: x[0])
                from huggingface_hub import snapshot_download

                dl_dir = os.path.join(local_output_dir, f"hf_step_{max_hf_step}")
                snapshot_download(
                    repo_id=hf_repo,
                    repo_type="model",
                    local_dir=dl_dir,
                    allow_patterns=[f"sft_checkpoints/step_{max_hf_step:04d}/*"],
                    token=hf_token,
                )
                sub = os.path.join(dl_dir, f"sft_checkpoints/step_{max_hf_step:04d}")
                cand_sub = sub if os.path.isdir(sub) else dl_dir
                check_candidate(cand_sub)
        except Exception as e:
            print(f"[Auto-Resume HF Notice] Hugging Face scan skipped: {e}", flush=True)

    # Sort candidates descending by step (highest step first)
    candidates.sort(key=lambda x: x[0], reverse=True)

    highest_step = 0
    best_source = None

    for s_cand, l_cand, dir_cand in candidates:
        if is_checkpoint_loss_healthy(l_cand, ref_best_loss=ref_best_loss):
            highest_step = s_cand
            best_source = dir_cand
            if candidates and s_cand < candidates[0][0]:
                print(f"[SFT Resume Loss Audit] Selected healthy normal checkpoint backup at Step {s_cand} (Loss {l_cand:.4f} <= {ref_best_loss * 1.5:.4f}) after newer candidate(s) diverged!", flush=True)
            break
        else:
            print(f"[SFT Resume Loss Audit] Checkpoint at Step {s_cand} ({os.path.basename(dir_cand)}) rejected: Loss {l_cand:.4f} diverged (> {ref_best_loss * 1.5:.4f}). Auditing older normal backup...", flush=True)

    if highest_step <= 0 and bm_step > 0 and bm_source:
        highest_step = bm_step
        best_source = bm_source
        print(f"[SFT Resume Safe Fallback] All normal SFT checkpoints diverged. Falling back to best_sft_milestone at Step {bm_step} ({bm_source})", flush=True)

    return highest_step, best_source


def discover_sft_shards(data_dir: str, include_test_splits: bool = False) -> Dict[str, List[str]]:
    """Discovers training shards mapped across the 14 canonical domains, filtering benchmark splits."""
    domain_files: Dict[str, List[str]] = {d: [] for d in CANONICAL_DOMAINS}
    valid_exts = (
        ".jsonl", ".json", ".parquet", ".csv", ".tsv", ".txt",
        ".jsonl.gz", ".json.gz", ".csv.gz", ".tsv.gz", ".txt.gz",
        ".jsonl.bz2", ".json.bz2", ".csv.bz2", ".tsv.bz2", ".txt.bz2",
        ".zip", ".tar.gz", ".tgz", ".tar", ".tar.bz2",
    )

    if not os.path.exists(data_dir):
        return domain_files

    for root, _, files in os.walk(data_dir):
        has_train_shards = any(f.lower().startswith("train") for f in files)
        for f in files:
            if any(f.endswith(ext) for ext in valid_exts):
                full_path = os.path.join(root, f)
                # Exclude possible_answer companion shards (dynamically linked during question processing)
                if "possible_answer" in full_path.replace("\\", "/"):
                    continue
                # Exclude test/validation benchmark splits only if training splits exist in the same folder
                if not include_test_splits and has_train_shards:
                    f_low = f.lower()
                    if f_low.startswith(("test-", "test.", "test_", "val-", "val.", "val_", "dev-", "dev.", "dev_", "validation-", "validation.")):
                        continue
                rel_parts = os.path.relpath(full_path, data_dir).split(os.sep)
                assigned_domain = "sft"
                for p in rel_parts:
                    norm = normalize_domain(p)
                    if norm != "sft":
                        assigned_domain = norm
                        break
                domain_files[assigned_domain].append(full_path)

    for d in domain_files:
        domain_files[d].sort()

    return domain_files


class SftBenchmarkProbe:
    """Canonical evaluation probe for SFT benchmark scoring."""

    def __init__(
        self,
        domain: str,
        name: str,
        prompt: str,
        expected_completion: str,
        target_answer: Optional[str] = None,
        is_numeric_gsm8k: bool = False,
    ):
        self.domain = domain
        self.name = name
        self.prompt = prompt
        self.expected_completion = expected_completion
        self.target_answer = target_answer
        self.is_numeric_gsm8k = is_numeric_gsm8k


def build_canonical_sft_benchmark_suite(external_file: Optional[str] = None) -> List[SftBenchmarkProbe]:
    """
    Constructs the official TARA multi-domain scoring benchmark suite across:
    - 01 GSM8K Multi-Step Math Arithmetic
    - 02 Code Syntax & Algorithmic Logic (Python & Rust)
    - 04 Kannada Multilingual QA (Science, CS & Literature)
    - 12 Reasoning & Formal Deductive Logic
    - 03 STEM & Natural Sciences
    - 08 Robotics Kinematics & Causal World Model
    """
    probes: List[SftBenchmarkProbe] = [
        # 1. GSM8K Multi-Step Math
        SftBenchmarkProbe(
            domain="01_gsm8k_math",
            name="gsm8k_pencils_janet",
            prompt="Question: Janet buys 3 packs of 12 pencils each. She gives 10 pencils to her brother. How many pencils does Janet have left?\nAnswer: Let's calculate step by step:\n",
            expected_completion="1. Janet starts with 3 packs of 12 pencils: 3 * 12 = 36 pencils.\n2. She gives 10 pencils to her brother: 36 - 10 = 26 pencils.\nTherefore, Janet has 26 pencils left.",
            target_answer="26",
            is_numeric_gsm8k=True,
        ),
        SftBenchmarkProbe(
            domain="01_gsm8k_math",
            name="gsm8k_bakery_bread",
            prompt="Question: A bakery bakes 40 loaves of bread in the morning and 30 loaves in the afternoon. If they sell 55 loaves during the day, how many loaves remain unsold?\nAnswer: Let's solve step by step:\n",
            expected_completion="1. Total loaves baked = 40 + 30 = 70 loaves.\n2. Loaves sold = 55.\n3. Remaining loaves = 70 - 55 = 15 loaves.\nTherefore, 15 loaves remain unsold.",
            target_answer="15",
            is_numeric_gsm8k=True,
        ),
        SftBenchmarkProbe(
            domain="01_gsm8k_math",
            name="gsm8k_apples_orchard",
            prompt="Question: An orchard has 4 apple trees with 15 apples each. If a storm knocks down 8 apples, how many apples are still on the trees?\nAnswer: Let's calculate step by step:\n",
            expected_completion="1. Total apples on trees = 4 * 15 = 60 apples.\n2. Storm knocks down 8 apples: 60 - 8 = 52 apples.\nTherefore, 52 apples are still on the trees.",
            target_answer="52",
            is_numeric_gsm8k=True,
        ),

        # 2. Code Generation & Algorithmic Logic (Python & Rust)
        SftBenchmarkProbe(
            domain="02_code_algorithms",
            name="code_py_euclidean",
            prompt="Question: Write a Python function euclidean_distance(x1, y1, x2, y2) that calculates 2D Euclidean distance.\nAnswer: Here is the implementation:\n",
            expected_completion="import math\n\ndef euclidean_distance(x1: float, y1: float, x2: float, y2: float) -> float:\n    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)",
            target_answer="euclidean_distance",
        ),
        SftBenchmarkProbe(
            domain="02_code_algorithms",
            name="code_py_filter_squares",
            prompt="Question: Write a Python function filter_even_squares(numbers) that returns the squares of even numbers in order.\nAnswer: Here is the implementation:\n",
            expected_completion="def filter_even_squares(numbers: list[int]) -> list[int]:\n    return [n * n for n in numbers if n % 2 == 0]",
            target_answer="filter_even_squares",
        ),
        SftBenchmarkProbe(
            domain="02_code_algorithms",
            name="code_rust_parse_positive",
            prompt="Question: Write an idiomatic Rust function parse_positive_i32(s: &str) -> Result<i32, String>.\nAnswer: Here is the implementation:\n",
            expected_completion="pub fn parse_positive_i32(s: &str) -> Result<i32, String> {\n    let val = s.trim().parse::<i32>().map_err(|e| e.to_string())?;\n    if val > 0 {\n        Ok(val)\n    } else {\n        Err(\"Value must be strictly positive\".to_string())\n    }\n}",
            target_answer="parse_positive_i32",
        ),

        # 3. Kannada Multilingual QA (Science, CS & Literature)
        SftBenchmarkProbe(
            domain="04_kannada_qa",
            name="kannada_sunlight_time",
            prompt="ಪ್ರಶ್ನೆ: ಸೂರ್ಯನ ಬೆಳಕು ಭೂಮಿಗೆ ತಲುಪಲು ಸುಮಾರು ಎಷ್ಟು ಸಮಯ ಬೇಕಾಗುತ್ತದೆ?\nಉತ್ತರ:",
            expected_completion="ಸೂರ್ಯನ ಬೆಳಕು ಭೂಮಿಗೆ ತಲುಪಲು ಸುಮಾರು ೮ ನಿಮಿಷ ೨೦ ಸೆಕೆಂಡುಗಳು (8 minutes 20 seconds) ಬೇಕಾಗುತ್ತದೆ.",
            target_answer="8",
        ),
        SftBenchmarkProbe(
            domain="04_kannada_qa",
            name="kannada_binary_digits",
            prompt="ಪ್ರಶ್ನೆ: ಕಂಪ್ಯೂಟರ್ ಪ್ರೋಗ್ರಾಮಿಂಗ್‌ನಲ್ಲಿ ಬೈನರಿ ಸಂಖ್ಯಾ ವ್ಯವಸ್ಥೆ ಯಾವ ಎರಡು ಅಂಕೆಗಳನ್ನು ಬಳಸುತ್ತದೆ?\nಉತ್ತರ:",
            expected_completion="ಬೈನರಿ ಸಂಖ್ಯಾ ವ್ಯವಸ್ಥೆಯು ೦ ಮತ್ತು ೧ (0 ಮತ್ತು 1) ಅಂಕೆಗಳನ್ನು ಬಳಸುತ್ತದೆ.",
            target_answer="0",
        ),
        SftBenchmarkProbe(
            domain="04_kannada_qa",
            name="kannada_jnanpith_first",
            prompt="ಪ್ರಶ್ನೆ: ಜ್ಞಾನಪೀಠ ಪ್ರಶಸ್ತಿ ಪಡೆದ ಮೊದಲ ಕನ್ನಡಿಗ ಯಾರು?\nಉತ್ತರ:",
            expected_completion="ಜ್ಞಾನಪೀಠ ಪ್ರಶಸ್ತಿ ಪಡೆದ ಮೊದಲ ಕನ್ನಡಿಗ ರಾಷ್ಟ್ರಕವಿ ಕುವೆಂಪು (ಕೆ. ವಿ. ಪುಟ್ಟಪ್ಪ).",
            target_answer="ಕುವೆಂಪು",
        ),

        # 4. Reasoning & Deductive Logic
        SftBenchmarkProbe(
            domain="12_reasoning_logic",
            name="reasoning_syllogism_chimpanzee",
            prompt="Premise 1: All primates are mammals.\nPremise 2: A chimpanzee is a primate.\nConclusion: Therefore, a chimpanzee is a",
            expected_completion=" mammal.",
            target_answer="mammal",
        ),
        SftBenchmarkProbe(
            domain="12_reasoning_logic",
            name="reasoning_ev_distance",
            prompt="Question: If an electric vehicle travels at an average speed of 60 km/h for 2.5 hours, what total distance in kilometers does it cover?\nAnswer:",
            expected_completion="Distance = speed * time = 60 * 2.5 = 150 kilometers.",
            target_answer="150",
            is_numeric_gsm8k=True,
        ),
        SftBenchmarkProbe(
            domain="12_reasoning_logic",
            name="reasoning_ice_density",
            prompt="Question: Why does solid ice float on liquid water?\nAnswer:",
            expected_completion="Solid ice floats because water expands when freezing into a crystalline lattice, making ice less dense than liquid water.",
            target_answer="less dense",
        ),

        # 5. STEM & Natural Sciences
        SftBenchmarkProbe(
            domain="03_stem_science",
            name="stem_photosynthesis_products",
            prompt="Question: What does photosynthesis produce from carbon dioxide, water, and sunlight?\nAnswer:",
            expected_completion="Photosynthesis converts carbon dioxide and water into glucose and oxygen.",
            target_answer="glucose",
        ),
        SftBenchmarkProbe(
            domain="03_stem_science",
            name="stem_inclined_friction_force",
            prompt="Causal Physics: A 5kg mass slides on an inclined plane of angle theta with friction coefficient mu. Net force parallel to surface:",
            expected_completion="F_net = m * g * sin(theta) - mu * m * g * cos(theta)",
            target_answer="sin(theta)",
        ),

        # 6. Robotics Kinematics & Causal World Model
        SftBenchmarkProbe(
            domain="08_robotics_causal",
            name="robotics_go2_pitch_recovery",
            prompt="State: Quadruped Unitree Go2 trot gait at velocity 1.2 m/s.\nAction: Front left contact lost, pitch angle increased by +0.08 rad.\nExpected stabilization corrective response:",
            expected_completion="Increase rear leg damping and apply downward pitch recovery torque to stabilize body frame.",
            target_answer="torque",
        ),
    ]

    # Ingest external probes if custom benchmark file is provided
    if external_file and os.path.exists(external_file):
        try:
            with open(external_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        p = SftBenchmarkProbe(
                            domain=obj.get("domain", "custom_benchmark"),
                            name=obj.get("name", f"probe_{len(probes)+1}"),
                            prompt=obj.get("prompt", ""),
                            expected_completion=obj.get("expected_completion", ""),
                            target_answer=obj.get("target_answer"),
                            is_numeric_gsm8k=obj.get("is_numeric_gsm8k", False),
                        )
                        if p.prompt and p.expected_completion:
                            probes.append(p)
                    except Exception:
                        continue
            print(f"[Benchmark] Loaded {len(probes)} total probes (including external: {external_file})", flush=True)
        except Exception as e:
            print(f"[Benchmark Warning] Could not load external probes: {e}", flush=True)

    return probes


def run_sft_scoring_benchmark(
    model: nn.Module,
    tokenizer: Any,
    device: torch.device,
    step: int,
    output_dir: Optional[str] = None,
    external_benchmark_file: Optional[str] = None,
    no_repeat_ngram_size: int = 3,
    repetition_penalty: float = 1.15,
) -> Dict[str, Any]:
    """
    Executes official GSM8K Math + Code + Kannada + Reasoning + STEM Scoring Benchmark directly
    inside the training loop, computing:
    - Teacher-forcing Cross-Entropy Loss & Perplexity (PPL) on target tokens
    - Top-1 Token Accuracy (%)
    - Exact Match / GSM8K Numerical Answer Accuracy (%)
    - Live greedy generation outputs across all domains
    """
    probes = build_canonical_sft_benchmark_suite(external_benchmark_file)
    model.eval()
    im_end_id = getattr(tokenizer, "im_end_id", 2)

    domain_stats: Dict[str, Dict[str, Any]] = {}
    sample_generations: List[Dict[str, str]] = []

    total_probes = len(probes)
    sum_top1_acc = 0.0
    sum_loss = 0.0
    sum_ppl = 0.0
    total_matches = 0

    with torch.no_grad():
        for probe in probes:
            dom = probe.domain
            if dom not in domain_stats:
                domain_stats[dom] = {
                    "count": 0,
                    "top1_acc_sum": 0.0,
                    "loss_sum": 0.0,
                    "ppl_sum": 0.0,
                    "matches": 0,
                }

            prompt_str, target_str = format_chat_prompt(probe.prompt, probe.expected_completion)
            enc_p = tokenizer.encode(prompt_str)
            p_ids = enc_p.ids if hasattr(enc_p, "ids") else list(enc_p)

            enc_t = tokenizer.encode(target_str)
            t_ids = enc_t.ids if hasattr(enc_t, "ids") else list(enc_t)

            # 1. Teacher-Forced Loss & Top-1 Token Accuracy
            full_ids = p_ids + t_ids
            inp_t = torch.tensor([full_ids], dtype=torch.long, device=device)
            out = model(input_ids=inp_t)

            logits = out.logits
            p_len = len(p_ids)
            t_len = len(t_ids)

            shift_logits = logits[0, p_len - 1 : p_len + t_len - 1, :].clone()
            target_t = torch.tensor(t_ids, dtype=torch.long, device=device)

            probe_loss = F.cross_entropy(shift_logits, target_t).item()
            probe_ppl = math.exp(min(probe_loss, 20.0))
            pred_ids = torch.argmax(shift_logits, dim=-1)
            probe_acc = (pred_ids == target_t).float().mean().item() * 100.0

            # 2. Live Greedy Generation & Answer Verification
            gen_input = torch.tensor([p_ids], dtype=torch.long, device=device)
            generated = list(p_ids)
            max_new = 48

            for _ in range(max_new):
                out_g = model(input_ids=gen_input)
                next_logits = out_g.logits[0, -1, :].clone()

                # N-gram repetition blocking
                if no_repeat_ngram_size > 0 and len(generated) >= no_repeat_ngram_size - 1:
                    n = no_repeat_ngram_size
                    prefix_len = n - 1
                    curr_pfx = generated[-prefix_len:]
                    for w_idx in range(len(generated) - n + 1):
                        if generated[w_idx : w_idx + prefix_len] == curr_pfx:
                            banned = generated[w_idx + prefix_len]
                            next_logits[banned] = -1e9

                # Repetition penalty
                if repetition_penalty > 1.0:
                    for uid in set(generated):
                        if next_logits[uid] > 0:
                            next_logits[uid] /= repetition_penalty
                        else:
                            next_logits[uid] *= repetition_penalty

                next_id = int(torch.argmax(next_logits).item())
                if next_id == im_end_id:
                    break

                generated.append(next_id)
                gen_input = torch.tensor([generated], dtype=torch.long, device=device)

            gen_only = generated[len(p_ids) :]
            decoded_resp = tokenizer.decode(gen_only).strip()

            # Target answer matching logic
            is_match = False
            if probe.is_numeric_gsm8k and probe.target_answer:
                nums = re.findall(r'-?\d+(?:\.\d+)?', decoded_resp)
                if nums and (nums[-1] == probe.target_answer or probe.target_answer in nums):
                    is_match = True
            elif probe.target_answer:
                if probe.target_answer.lower() in decoded_resp.lower():
                    is_match = True
            else:
                if probe.expected_completion.strip().lower() in decoded_resp.lower():
                    is_match = True

            # Record stats
            domain_stats[dom]["count"] += 1
            domain_stats[dom]["top1_acc_sum"] += probe_acc
            domain_stats[dom]["loss_sum"] += probe_loss
            domain_stats[dom]["ppl_sum"] += probe_ppl
            if is_match:
                domain_stats[dom]["matches"] += 1

            sum_top1_acc += probe_acc
            sum_loss += probe_loss
            sum_ppl += probe_ppl
            if is_match:
                total_matches += 1

            if len(sample_generations) < 6:
                sample_generations.append({
                    "domain": dom,
                    "name": probe.name,
                    "target": probe.target_answer or probe.expected_completion[:20],
                    "generated": decoded_resp.replace("\n", " ")[:60],
                    "match": "PASS" if is_match else "FAIL",
                })

    model.train()

    # Compute Averages
    overall_acc = sum_top1_acc / max(1, total_probes)
    overall_loss = sum_loss / max(1, total_probes)
    overall_ppl = sum_ppl / max(1, total_probes)
    overall_match_rate = (total_matches / max(1, total_probes)) * 100.0

    # Print Formatted Benchmark Table
    print(f"\n{'=' * 95}", flush=True)
    print(f"  TARA SFT COMPREHENSIVE BENCHMARK EVALUATION (Step {step:04d})", flush=True)
    print(f"{'=' * 95}", flush=True)
    print(f"  {'Domain':<26} | {'Probes':<6} | {'Top-1 Acc':<9} | {'Match Rate':<10} | {'Avg Loss':<8} | {'Avg PPL':<7}", flush=True)
    print(f"  {'-' * 26}-+-{'-' * 6}-+-{'-' * 9}-+-{'-' * 10}-+-{'-' * 8}-+-{'-' * 7}", flush=True)

    summary_records = {}
    for d_name in sorted(domain_stats.keys()):
        d_data = domain_stats[d_name]
        c = max(1, d_data["count"])
        d_acc = d_data["top1_acc_sum"] / c
        d_loss = d_data["loss_sum"] / c
        d_ppl = d_data["ppl_sum"] / c
        d_match = (d_data["matches"] / c) * 100.0

        summary_records[d_name] = {
            "probes": c,
            "top1_acc": round(d_acc, 2),
            "match_rate": round(d_match, 2),
            "avg_loss": round(d_loss, 4),
            "avg_ppl": round(d_ppl, 2),
        }
        print(f"  {d_name:<26} | {c:<6} | {d_acc:>7.1f}% | {d_match:>9.1f}% | {d_loss:>8.4f} | {d_ppl:>7.2f}", flush=True)

    print(f"  {'-' * 91}", flush=True)
    print(f"  OVERALL BENCHMARK SCORE : {overall_acc:.1f}% Top-1 Acc | Match: {overall_match_rate:.1f}% | PPL: {overall_ppl:.2f}", flush=True)
    print(f"{'=' * 95}", flush=True)

    # Print Live Samples
    print("  [Live Benchmark Probes Sample Generations]:", flush=True)
    for smp in sample_generations:
        print(f"   * [{smp['domain']:<18}] [{smp['match']:<4}] Gen: \"{smp['generated']}\"", flush=True)
    print(f"{'=' * 95}\n", flush=True)

    report = {
        "step": step,
        "overall_top1_accuracy": round(overall_acc, 2),
        "overall_match_rate": round(overall_match_rate, 2),
        "overall_loss": round(overall_loss, 4),
        "overall_perplexity": round(overall_ppl, 2),
        "total_probes": total_probes,
        "domains": summary_records,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        report_path = os.path.join(output_dir, "sft_benchmark_report.json")
        try:
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
        except Exception:
            pass

    return report


def run_sft_generation_probe(
    model: nn.Module,
    tokenizer: Any,
    device: torch.device,
    step: int,
    no_repeat_ngram_size: int = 3,
    repetition_penalty: float = 1.15,
):
    """Backwards-compatible wrapper that invokes the full Scoring Benchmark Suite."""
    return run_sft_scoring_benchmark(
        model=model,
        tokenizer=tokenizer,
        device=device,
        step=step,
        no_repeat_ngram_size=no_repeat_ngram_size,
        repetition_penalty=repetition_penalty,
    )


def save_sft_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    config: Dict[str, Any],
    tokenizer_path: str,
    output_dir: str,
    step: int,
    loss: float,
    best_loss: float,
    consumed_samples: int = 0,
    is_best: bool = False,
    gdrive_backup_dir: Optional[str] = None,
    hf_repo: Optional[str] = None,
    hf_token: Optional[str] = None,
    ledger_path: Optional[str] = None,
    max_shard_mb: int = 480,
):
    """Atomically commits full SFT checkpoint artifacts and metadata with part-wise sharding and compact optimizer."""
    os.makedirs(output_dir, exist_ok=True)
    tmp_dir = f"{output_dir}.tmp.{os.getpid()}"
    os.makedirs(tmp_dir, exist_ok=True)

    try:
        raw_model = getattr(model, "module", model)
        clean_state = {k: v.clone().contiguous().to("cpu") for k, v in raw_model.state_dict().items() if not k.startswith("module.")}
        max_shard_bytes = resolve_max_shard_size_bytes(max_shard_mb)
        save_safetensors_sharded(clean_state, tmp_dir, max_shard_size_bytes=max_shard_bytes, prefix="model")
    except Exception as e:
        print(f"[Checkpoint Notice] Sharded safetensors save failed: {e}. Falling back to pytorch_model.bin.", flush=True)
        raw_model = getattr(model, "module", model)
        torch.save(raw_model.state_dict(), os.path.join(tmp_dir, "pytorch_model.bin"))

    with open(os.path.join(tmp_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    if os.path.exists(tokenizer_path):
        shutil.copy2(tokenizer_path, os.path.join(tmp_dir, "tokenizer.json"))
        tok_dir = os.path.dirname(os.path.abspath(tokenizer_path))
        for aux_name in ("tokenizer_config.json", "special_tokens_map.json"):
            aux_src = os.path.join(tok_dir, aux_name)
            if os.path.isfile(aux_src):
                shutil.copy2(aux_src, os.path.join(tmp_dir, aux_name))

    meta = {
        "step": step,
        "consumed_samples": consumed_samples,
        "loss": float(loss),
        "best_loss": float(best_loss),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "is_best": is_best,
        "task": "supervised_fine_tuning",
    }
    with open(os.path.join(tmp_dir, "sft_checkpoint_state.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    stage_meta = {
        "step": step,
        "loss": float(loss),
        "best_loss": float(best_loss),
        "status": "BEST_MILESTONE" if is_best else "NORMAL_CHECKPOINT",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "task": "supervised_fine_tuning",
    }
    with open(os.path.join(tmp_dir, "STAGE_METADATA.json"), "w", encoding="utf-8") as f:
        json.dump(stage_meta, f, indent=2)

    if ledger_path and os.path.exists(ledger_path):
        shutil.copy2(ledger_path, os.path.join(tmp_dir, "sft_shard_ledger.json"))

    # Compact optimizer state matching pretraining
    raw_opt_sd = optimizer.state_dict()
    cpu_opt_state = {}
    for k, v in raw_opt_sd.items():
        if k == "state":
            cpu_opt_state[k] = {}
            for pid, pdata in v.items():
                cpu_opt_state[k][pid] = {
                    sk: (sv if sv.device.type == "cpu" else sv.cpu()) if isinstance(sv, torch.Tensor) else sv
                    for sk, sv in pdata.items()
                }
        else:
            cpu_opt_state[k] = v

    is_8bit_opt = ("8bit" in optimizer.__class__.__name__.lower() or hasattr(optimizer, "is_paged"))
    if not is_8bit_opt and "state" in cpu_opt_state:
        try:
            from tpu_config import quantize_optimizer_state_to_bnb8bit
            cpu_opt_state = quantize_optimizer_state_to_bnb8bit(cpu_opt_state)
        except Exception:
            for p_state in cpu_opt_state["state"].values():
                if isinstance(p_state, dict):
                    for sk in ("exp_avg", "exp_avg_sq"):
                        if sk in p_state and isinstance(p_state[sk], torch.Tensor) and p_state[sk].dtype in (torch.float32, torch.float64):
                            p_state[sk] = p_state[sk].half()

    torch.save(
        {
            "step": step,
            "optimizer_state_dict": cpu_opt_state,
            "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else None,
            "loss": loss,
            "best_loss": best_loss,
        },
        os.path.join(tmp_dir, "optimizer_state.pt"),
        _use_new_zipfile_serialization=True,
    )

    with open(os.path.join(tmp_dir, "COMMITTED"), "w", encoding="utf-8") as f:
        f.write(f"SFT_STEP_{step:08d}\n")

    for f_name in os.listdir(tmp_dir):
        s_file = os.path.join(tmp_dir, f_name)
        d_file = os.path.join(output_dir, f_name)
        if os.path.exists(d_file):
            os.remove(d_file)
        shutil.move(s_file, d_file)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"[Checkpoint Committed] SFT Step {step:04d} -> {output_dir} (Loss: {loss:.4f})", flush=True)

    if is_best and gdrive_backup_dir:
        sync_to_gdrive(output_dir, gdrive_backup_dir)

    if hf_repo and hf_token and (is_best or step % 200 == 0):
        upload_sft_checkpoint_to_hf(output_dir, hf_repo, hf_token, step, is_best=is_best)


def promote_sft_checkpoint(
    source_checkpoint_dir: str,
    promoted_dir: str,
    stage_id: str = "sft_stage1",
    hf_repo: Optional[str] = None,
    hf_token: Optional[str] = None,
    step: int = 0,
) -> str:
    """
    Promotes the verified SFT checkpoint into a clean inference model ready for native Rust serving:
    - Atomically creates clean promoted_dir.
    - Copies: model.safetensors, config.json, tokenizer.json, STAGE_METADATA.json, PROMOTION_METADATA.json, COMMITTED.
    - Preserves world_model.safetensors if present.
    - Excludes bulky training optimizer state.
    - Synchronizes promoted model to Hugging Face under 'promoted_sft/'.
    """
    os.makedirs(promoted_dir, exist_ok=True)
    tmp_promo = f"{promoted_dir}.tmp.{os.getpid()}_{int(time.time())}"
    os.makedirs(tmp_promo, exist_ok=True)

    artifacts = [
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "STAGE_METADATA.json",
        "world_model.safetensors",
    ]
    import glob
    for sf in glob.glob(os.path.join(source_checkpoint_dir, "*.safetensors*")):
        bname = os.path.basename(sf)
        if bname not in artifacts and "optimizer" not in bname.lower():
            artifacts.append(bname)

    for art in artifacts:
        src = os.path.join(source_checkpoint_dir, art)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(tmp_promo, art))

    promo_meta = {
        "promoted_step": step,
        "source_checkpoint": source_checkpoint_dir,
        "stage": stage_id,
        "task": "supervised_fine_tuning",
        "promoted_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PROMOTED_FOR_INFERENCE",
    }
    with open(os.path.join(tmp_promo, "PROMOTION_METADATA.json"), "w", encoding="utf-8") as f:
        json.dump(promo_meta, f, indent=2)

    with open(os.path.join(tmp_promo, "COMMITTED"), "w", encoding="utf-8") as f:
        f.write(f"PROMOTED_SFT_STEP_{step:08d}\n")

    for f_name in os.listdir(tmp_promo):
        s_file = os.path.join(tmp_promo, f_name)
        d_file = os.path.join(promoted_dir, f_name)
        if os.path.exists(d_file):
            os.remove(d_file)
        shutil.move(s_file, d_file)
    shutil.rmtree(tmp_promo, ignore_errors=True)

    print(f"\n{'='*70}", flush=True)
    print(f"  >>> SFT MODEL PROMOTION COMPLETE (Step {step}) <<<", flush=True)
    print(f"  Promoted Deployment Model: {promoted_dir}", flush=True)
    print(f"{'='*70}\n", flush=True)

    if hf_repo and hf_token:
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=hf_token)
            print(f"[HF Promotion] Uploading promoted SFT model to {hf_repo}:promoted_sft...", flush=True)
            api.upload_folder(
                folder_path=promoted_dir,
                repo_id=hf_repo,
                repo_type="model",
                path_in_repo="promoted_sft",
                token=hf_token,
            )
            print(f"[HF Promotion Complete] Promoted model synchronized to {hf_repo}:promoted_sft", flush=True)
        except Exception as e:
            print(f"[HF Promotion Warning] Could not upload promoted model to HF: {e}", flush=True)

    return promoted_dir


def main():
    parser = argparse.ArgumentParser(description="TARA Autonomous Supervised Fine-Tuning (SFT) Runner")
    env = detect_cloud_environment()

    parser.add_argument("--model-dir", type=str, required=True, help="Base pretrained checkpoint directory")
    parser.add_argument("--data-dir", type=str, default=env["default_data_dir"], help="Multi-domain SFT dataset root")
    parser.add_argument("--output-dir", type=str, default=env["default_output_dir"], help="SFT output checkpoints dir")
    parser.add_argument("--batch-size", type=int, default=4, help="Micro-batch size per optimization step")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate for SFT adapter/full updates")
    parser.add_argument("--max-steps", type=int, default=15000, help="Total SFT training steps (default: 15000)")
    parser.add_argument("--max-seq-len", type=int, default=1024, help="Maximum sequence context length")
    parser.add_argument("--max-shard-mb", type=int, default=int(os.environ.get("SFT_MAX_SHARD_MB", "480")), help="Max megabytes per model safetensors shard (default: 480)")
    parser.add_argument("--checkpoint-interval", type=int, default=100, help="Checkpoint frequency in steps")
    parser.add_argument("--probe-interval", type=int, default=50, help="Live generation probe frequency")
    parser.add_argument("--benchmark-interval", type=int, default=50, help="Benchmark evaluation frequency in steps (default: 50)")
    parser.add_argument("--benchmark-file", type=str, default=None, help="Optional external JSONL file containing custom benchmark evaluation probes")
    parser.add_argument("--domain-weights", type=str, default="", help="Domain weight specifications")
    parser.add_argument("--gradient-checkpointing", action="store_true", default=True, help="Enable activation gradient checkpointing (default: True)")
    parser.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false", help="Disable activation gradient checkpointing")
    parser.add_argument("--optimizer", type=str, default="auto", choices=["auto", "adamw", "adamw8bit"], help="Optimizer choice ('auto' selects 8-bit AdamW on <=16.5GB VRAM)")
    parser.add_argument("--hf-repo", type=str, default=os.environ.get("HF_REPO", "manjukp6/tara"), help="Hugging Face repo for checkpoint upload/resume")
    parser.add_argument("--hf-dataset-repo", type=str, default=os.environ.get("HF_DATASET_REPO", "manjukp6/tara_sft_v1"), help="Hugging Face dataset repo for JIT streaming")
    parser.add_argument("--hf-token", type=str, default=os.environ.get("HF_TOKEN", None), help="Hugging Face API token")
    parser.add_argument("--include-test-splits", action="store_true", default=False, help="Include test/val benchmark splits in training (default: False to prevent benchmark contamination)")
    parser.add_argument("--resume", action="store_true", default=False, help="Resume training from latest checkpoint")
    parser.add_argument("--promoted-dir", type=str, default=os.environ.get("SFT_PROMOTED_DIR", "storage/models/tara_promoted_sft_v1"), help="Directory for promoted clean deployment model")
    parser.add_argument("--promote-interval", type=int, default=int(os.environ.get("SFT_PROMOTE_INTERVAL", 0)), help="Steps between periodic model promotion (0 to promote only upon stage completion)")
    parser.add_argument("--continue-sft", action="store_true", default=False, help="Allow continuing SFT training dynamically beyond stage target")
    args = parser.parse_args()

    print("=" * 80, flush=True)
    print(f"  TARA STANDALONE SFT ENGINE — {env['platform_name'].upper()}", flush=True)
    print("=" * 80, flush=True)
    print(f"  Base Model Dir : {args.model_dir}", flush=True)
    print(f"  Data Directory : {args.data_dir}", flush=True)
    if args.hf_dataset_repo:
        print(f"  HF Dataset Repo: {args.hf_dataset_repo}", flush=True)
    print(f"  Output Dir     : {args.output_dir}", flush=True)
    if args.hf_repo:
        print(f"  HF Repository  : {args.hf_repo}", flush=True)
    print(f"  Batch Config   : Batch Size {args.batch_size} (Grad Accum: {args.grad_accum})", flush=True)
    print(f"  Learning Rate  : {args.lr:.2e} | Max Steps: {args.max_steps}", flush=True)
    print("=" * 80, flush=True)

    # Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024 * 1024)
        print(f"[Device] Acceleration: {gpu_name} ({gpu_mem:.2f} GB VRAM)", flush=True)
    else:
        print("[Device Warning] CUDA GPU not found. Operating on CPU backend.", flush=True)

    # Colab GDrive persistence setup
    gdrive_dir = mount_gdrive_if_colab() if env["gdrive_supported"] else None

    # Check resume folders first for highest SFT checkpoint
    start_step = 0
    skip_samples = 0
    best_loss = float("inf")
    resume_source = None

    if args.resume:
        resume_step, resume_dir = resolve_highest_sft_checkpoint(
            local_output_dir=args.output_dir,
            gdrive_dir=gdrive_dir,
            hf_repo=args.hf_repo,
            hf_token=args.hf_token,
            require_optimizer=True,
        )
        if resume_step > 0 and resume_dir and os.path.exists(resume_dir):
            start_step = resume_step
            resume_source = resume_dir
            print(f"[Checkpoint Priority] Verified SFT resume checkpoint found at Step {start_step} ({resume_source}). Resuming from SFT checkpoint (pretraining folders bypassed).", flush=True)
        else:
            raise RuntimeError(
                f"[STRICT SFT RESUME AUDIT FAILED] Resumption was explicitly requested (--resume), "
                f"but zero valid checkpoints passed 100% strict verification (including optimizer state, weights, and metadata) "
                f"in '{args.output_dir}' or remote backups. Refusing to cold-start or bypass resume. Training stopped."
            )

    # Determine Model Config and Tokenizer path
    if resume_source and os.path.exists(os.path.join(resume_source, "config.json")):
        config_dir = resume_source
    elif os.path.exists(os.path.join(args.output_dir, "config.json")):
        config_dir = args.output_dir
    elif os.path.exists(os.path.join(args.model_dir, "config.json")):
        config_dir = args.model_dir
    else:
        # Only when starting training fresh (no resume checkpoint), check pretraining folders
        print("[Checkpoint Priority] Fresh training start: dynamically scanning pretraining folders for highest/best base checkpoint...", flush=True)
        _, resolved_dir = resolve_highest_base_checkpoint(
            hf_repo=args.hf_repo or "manjukp6/tara",
            hf_token=args.hf_token,
            target_work_dir=os.path.dirname(os.path.abspath(args.output_dir)),
        )
        if os.path.exists(os.path.join(resolved_dir, "config.json")):
            args.model_dir = resolved_dir
            config_dir = args.model_dir
            print(f"[Model Init] Resolved base pretraining checkpoint: {args.model_dir}", flush=True)
        else:
            raise FileNotFoundError(f"Model config not found at {os.path.join(args.model_dir, 'config.json')}")

    config_file = os.path.join(config_dir, "config.json")
    with open(config_file, "r", encoding="utf-8") as f:
        config = json.load(f)

    # Load Tokenizer
    tok_file = os.path.join(config_dir, "tokenizer.json")
    if not os.path.exists(tok_file):
        tok_file = os.path.join(args.model_dir, "tokenizer.json")
    if not os.path.exists(tok_file):
        raise FileNotFoundError(f"tokenizer.json not found at {tok_file}")
    tokenizer = TaraNativeTokenizer.from_file(tok_file)
    print(f"[Tokenizer] Loaded TARA Tokenizer ({len(tokenizer.token_to_id):,} tokens)", flush=True)

    # Instantiate Model
    print(f"[Model] Instantiating TaraForCausalLM (gradient_checkpointing={args.gradient_checkpointing})...", flush=True)
    model = TaraForCausalLM(config, gradient_checkpointing=args.gradient_checkpointing).to(device)

    # Load Weights: from SFT resume checkpoint if resuming, else from pretraining checkpoint
    from safetensors.torch import load_file
    if resume_source:
        index_path = os.path.join(resume_source, "model.safetensors.index.json")
        safetensors_path = os.path.join(resume_source, "model.safetensors")
        print(f"[Model] Loading model weights from SFT resume checkpoint: {resume_source}", flush=True)
        try:
            if os.path.isfile(index_path):
                with open(index_path, "r", encoding="utf-8") as idxf:
                    idx_data = json.load(idxf)
                weight_map = idx_data.get("weight_map", {})
                unique_shards = sorted(set(weight_map.values()))
                merged_state = {}
                for sh in unique_shards:
                    sh_path = os.path.join(resume_source, sh)
                    if not os.path.isfile(sh_path):
                        raise RuntimeError(f"Missing shard '{sh}' referenced by index.json in {resume_source}")
                    merged_state.update(load_file(sh_path, device="cpu"))
                model.load_state_dict(merged_state, strict=False)
            elif os.path.isfile(safetensors_path):
                state = load_file(safetensors_path, device="cpu")
                model.load_state_dict(state, strict=False)
            else:
                raise RuntimeError(f"No readable weights in {resume_source}")
            print("[Model] SFT resume weights restored successfully!", flush=True)
        except Exception as me:
            raise RuntimeError(f"[STRICT SFT RESUME AUDIT FAILED] Could not load safetensors from {resume_source}: {me}. Refusing to cold-start. Training stopped.")

        state_file = os.path.join(resume_source, "sft_checkpoint_state.json")
        if os.path.exists(state_file):
            try:
                with open(state_file, "r", encoding="utf-8") as f:
                    saved_meta = json.load(f)
                start_step = saved_meta.get("step", start_step)
                best_loss = saved_meta.get("best_loss", float("inf"))
                skip_samples = saved_meta.get("consumed_samples", start_step * args.grad_accum)
            except Exception:
                pass
    else:
        print(f"[Model] Fresh training start: loading base weights from pretraining checkpoint: {args.model_dir}", flush=True)
        safetensors_path = os.path.join(args.model_dir, "model.safetensors")
        index_path = os.path.join(args.model_dir, "model.safetensors.index.json")
        try:
            if os.path.exists(safetensors_path):
                state = load_file(safetensors_path, device="cpu")
                model.load_state_dict(state, strict=False)
            elif os.path.exists(index_path):
                with open(index_path, "r", encoding="utf-8") as f:
                    index_data = json.load(f)
                weight_map = index_data.get("weight_map", {})
                unique_shards = set(weight_map.values())
                merged_state = {}
                for sh in unique_shards:
                    sh_path = os.path.join(args.model_dir, sh)
                    if os.path.exists(sh_path):
                        merged_state.update(load_file(sh_path, device="cpu"))
                model.load_state_dict(merged_state, strict=False)
            print("[Model] Base weights initialized cleanly!", flush=True)
        except Exception as e:
            print(f"[Model Notice] Loading weights via fallback mechanism: {e}", flush=True)

    # VRAM Inspection & Optimizer Configuration
    total_vram_gb = 0.0
    if device.type == "cuda":
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024 * 1024)
    is_vram_constrained = device.type == "cuda" and total_vram_gb <= 16.5

    use_8bit = False
    if args.optimizer == "adamw8bit":
        use_8bit = True
    elif args.optimizer == "auto" and is_vram_constrained:
        try:
            import bitsandbytes as bnb
            use_8bit = True
            print(f"[VRAM Guard] Tesla/constrained GPU ({total_vram_gb:.1f} GB) detected. Enabling 8-bit AdamW to save ~5.5GB VRAM.", flush=True)
        except ImportError:
            print("[VRAM Guard Warning] bitsandbytes not installed; falling back to standard AdamW.", flush=True)

    # Decouple weight decay: apply 0.01 only to 2D projections/MLP weights; exclude 1D norms/biases & embeddings
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() < 2 or "norm" in name.lower() or "bias" in name.lower() or "embed" in name.lower():
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optim_groups = [
        {"params": decay_params, "weight_decay": 0.01},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    if use_8bit:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(optim_groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-5)
        print("[Optimizer] Initialized 8-bit AdamW with decoupled weight decay (saving ~5.5GB VRAM)", flush=True)
    else:
        fused = hasattr(torch.optim.AdamW, "fused") and device.type == "cuda"
        try:
            optimizer = torch.optim.AdamW(optim_groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-5, fused=fused)
        except Exception:
            optimizer = torch.optim.AdamW(optim_groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-5)
        print(f"[Optimizer] Initialized standard AdamW with decoupled weight decay (fused={fused})", flush=True)

    use_amp = device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_dir = os.path.join(args.output_dir, "best_sft_milestone")

    # Restore optimizer state if resuming from SFT checkpoint
    if resume_source:
        opt_state_file = os.path.join(resume_source, "optimizer_state.pt")
        if not (os.path.isfile(opt_state_file) and os.path.getsize(opt_state_file) > 0):
            raise RuntimeError(f"[STRICT SFT RESUME AUDIT FAILED] Missing or empty optimizer state file in {resume_source}. Refusing to cold-start. Training stopped.")
        try:
            opt_payload = torch.load(opt_state_file, map_location="cpu")
            raw_opt_sd = opt_payload.get("optimizer_state_dict") or opt_payload.get("optimizer", opt_payload)
            is_8bit_opt = ("8bit" in optimizer.__class__.__name__.lower() or hasattr(optimizer, "is_paged"))
            if is_8bit_opt and "state" in raw_opt_sd:
                for p_state in raw_opt_sd["state"].values():
                    if isinstance(p_state, dict):
                        if "__bnb_optimizer_quant_state__" in p_state:
                            pass
                        elif "exp_avg" in p_state or "exp_avg_sq" in p_state:
                            p_state.pop("exp_avg", None)
                            p_state.pop("exp_avg_sq", None)
            elif not is_8bit_opt and "state" in raw_opt_sd:
                for p_state in raw_opt_sd["state"].values():
                    if isinstance(p_state, dict) and "__bnb_optimizer_quant_state__" in p_state:
                        bnb = p_state.pop("__bnb_optimizer_quant_state__")
                        s1 = bnb.get("state1")
                        s2 = bnb.get("state2")
                        if s1 is not None:
                            if "qmap1" in bnb and "absmax1" in bnb:
                                qm1, abs1 = bnb["qmap1"], bnb["absmax1"]
                                bsz1 = s1.numel() // max(1, abs1.numel())
                                p_state["exp_avg"] = (qm1[s1.long()].view(-1, bsz1) * abs1.view(-1, 1)).view(s1.shape)
                            else:
                                p_state["exp_avg"] = s1.float() if hasattr(s1, "float") else s1
                        if s2 is not None:
                            if "qmap2" in bnb and "absmax2" in bnb:
                                qm2, abs2 = bnb["qmap2"], bnb["absmax2"]
                                bsz2 = s2.numel() // max(1, abs2.numel())
                                p_state["exp_avg_sq"] = (qm2[s2.long()].view(-1, bsz2) * abs2.view(-1, 1)).view(s2.shape)
                            else:
                                p_state["exp_avg_sq"] = s2.float() if hasattr(s2, "float") else s2
                    if isinstance(p_state, dict):
                        for sk in ("exp_avg", "exp_avg_sq"):
                            if sk in p_state and isinstance(p_state[sk], torch.Tensor) and p_state[sk].dtype in (torch.float16, torch.bfloat16):
                                p_state[sk] = p_state[sk].float()

            optimizer.load_state_dict(raw_opt_sd)
            target_device = next(model.parameters()).device if hasattr(model, "parameters") else "cpu"
            for state in optimizer.state.values():
                for sk, sv in state.items():
                    if isinstance(sv, torch.Tensor):
                        state[sk] = sv.to(target_device)
            if opt_payload.get("scaler_state_dict") and scaler.is_enabled():
                scaler.load_state_dict(opt_payload["scaler_state_dict"])
            print("[Optimizer] 100% warm resumed from saved state.", flush=True)
        except Exception as re:
            raise RuntimeError(f"[STRICT SFT RESUME AUDIT FAILED] Could not restore optimizer state from {opt_state_file}: {re}. Refusing to cold-start. Training stopped.")
        print(f"[Resume] Successfully resumed SFT from Step {start_step} (Best Loss: {best_loss:.4f}) from {resume_source}", flush=True)
        if skip_samples > 0:
            print(f"[Resume] Fast-forwarding dataset past {skip_samples:,} already trained samples (Zero-Repeat Guarantee)", flush=True)

    # Setup Ledger and Dataset (Instantiated with skip_samples for exact zero-repeat continuation)
    ledger_path = os.path.join(args.output_dir, "sft_shard_ledger.json")
    ledger = SftShardLedger(ledger_path)

    # Setup Ledger and Multi-Domain JIT Dataset
    domain_weights = parse_domain_weights(args.domain_weights)
    shards_map = discover_sft_shards(args.data_dir, include_test_splits=args.include_test_splits)
    total_local_shards = sum(len(v) for v in shards_map.values())

    if total_local_shards == 0 and args.hf_dataset_repo:
        print(f"[Dataset] No local shards in {args.data_dir}. Initializing JIT Streaming directly from {args.hf_dataset_repo}...", flush=True)
        shards_map = list_hf_sft_shards(args.hf_dataset_repo, hf_token=args.hf_token, include_test_splits=args.include_test_splits)
        total_remote_shards = sum(len(v) for v in shards_map.values())
        print(f"[Dataset] Remote HF Shards Discovered: {total_remote_shards} shards across 14 canonical domains", flush=True)
    else:
        print(f"[Dataset] Multi-Domain JIT Streaming active from {args.data_dir} ({total_local_shards} shards)", flush=True)

    dataset = MultiDomainSftDataset(
        tokenizer=tokenizer,
        data_files=shards_map,
        ledger=ledger,
        domain_weights=domain_weights,
        max_seq_len=args.max_seq_len,
        skip_samples=skip_samples,
        hf_dataset_repo=args.hf_dataset_repo,
        hf_token=args.hf_token,
        shard_cache_dir=os.path.join(args.output_dir, "shard_cache"),
    )

    model.train()
    step = start_step
    accum_loss = 0.0
    accum_tokens = 0
    micro_step = start_step * args.grad_accum
    ema_loss = None
    ema_alpha = 0.05
    t_start = time.time()
    epoch = 0

    print("[Training] Entering SFT optimization loop...", flush=True)

    while step < args.max_steps:
        epoch += 1
        if epoch > 1:
            print(f"[Epoch {epoch}] Iterating active shards at step {step}/{args.max_steps}...", flush=True)
            ledger.reset_epoch_completed_shards()
        for sample in dataset:
            if step >= args.max_steps:
                break

            input_ids = sample.input_ids.unsqueeze(0).to(device)
            labels = sample.labels.unsqueeze(0).to(device)

            valid_targets = (labels[..., 1:] != -100).sum().item()
            if valid_targets == 0:
                continue

            autocast_ctx = torch.amp.autocast("cuda", enabled=use_amp) if hasattr(torch, "amp") and hasattr(torch.amp, "autocast") else torch.cuda.amp.autocast(enabled=use_amp)
            with autocast_ctx:
                # Memory-Efficient Chunked Cross-Entropy Loss via native TaraForCausalLM
                # Computes loss in 1024-token chunks without materializing the massive full vocab logits tensor.
                out = model(input_ids=input_ids, labels=labels)
                loss = out.ce_loss if getattr(out, "ce_loss", None) is not None else out.loss

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"[Safety Guard] NaN/Inf loss encountered. Skipping micro-step.", flush=True)
                continue

            if ema_loss is not None and step > 10 and loss.item() > 4.0 * ema_loss:
                print(f"[Safety Guard] Loss spike detected ({loss.item():.4f} vs EMA {ema_loss:.4f}). Skipping micro-step.", flush=True)
                continue

            loss_scaled = loss / args.grad_accum
            scaler.scale(loss_scaled).backward()

            accum_loss += loss.item()
            accum_tokens += valid_targets
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                step += 1
                cur_loss = accum_loss / args.grad_accum
                if ema_loss is None:
                    ema_loss = cur_loss
                else:
                    ema_loss = (1.0 - ema_alpha) * ema_loss + ema_alpha * cur_loss

                ppl = math.exp(min(cur_loss, 20.0))
                step_dur = max(time.time() - t_start, 1e-4)
                tok_speed = accum_tokens / step_dur
                t_start = time.time()

                print(
                    f"[SFT | Step {step:04d}/{args.max_steps}] "
                    f"Domain: [{sample.domain}] "
                    f"Loss: {cur_loss:.4f} | "
                    f"PPL: {ppl:.2f} | "
                    f"Speed: {tok_speed:.0f} tok/s | "
                    f"Targets: {accum_tokens} | "
                    f"Shard: {sample.shard}",
                    flush=True,
                )

                accum_loss = 0.0
                accum_tokens = 0

                # Best Milestone Tracking
                if cur_loss < best_loss and (best_loss - cur_loss >= 0.005 or step >= args.max_steps):
                    best_loss = cur_loss
                    print(f"[Milestone] >>> Committing Best SFT Checkpoint: {best_loss:.4f} <<<", flush=True)
                    save_sft_checkpoint(
                        model=model,
                        optimizer=optimizer,
                        scaler=scaler,
                        config=config,
                        tokenizer_path=tok_file,
                        output_dir=best_dir,
                        step=step,
                        loss=cur_loss,
                        best_loss=best_loss,
                        consumed_samples=step * args.grad_accum,
                        is_best=True,
                        gdrive_backup_dir=gdrive_dir,
                        hf_repo=args.hf_repo,
                        hf_token=args.hf_token,
                        ledger_path=ledger_path,
                        max_shard_mb=args.max_shard_mb,
                    )

                # Regular Checkpoint Interval with Loss Spike Guard
                if step % args.checkpoint_interval == 0 or step >= args.max_steps:
                    if best_loss < float("inf") and not is_checkpoint_loss_healthy(cur_loss, ref_best_loss=best_loss):
                        print(
                            f"[SFT Loss Spike Guard] Step {step:04d}: Current loss {cur_loss:.4f} is diverged (vs best {best_loss:.4f}). "
                            f"Skipping regular checkpoint save to protect normal backups from divergence pollution!",
                            flush=True,
                        )
                    else:
                        save_sft_checkpoint(
                            model=model,
                            optimizer=optimizer,
                            scaler=scaler,
                            config=config,
                            tokenizer_path=tok_file,
                            output_dir=args.output_dir,
                            step=step,
                            loss=cur_loss,
                            best_loss=best_loss,
                            consumed_samples=step * args.grad_accum,
                            is_best=False,
                            gdrive_backup_dir=gdrive_dir,
                            hf_repo=args.hf_repo,
                            hf_token=args.hf_token,
                            ledger_path=ledger_path,
                            max_shard_mb=args.max_shard_mb,
                        )
                    ledger.save()

                # Periodic SFT Model Promotion
                if getattr(args, "promote_interval", 0) > 0 and step % args.promote_interval == 0:
                    promoted_target = args.promoted_dir if getattr(args, "promoted_dir", None) else os.path.join("storage/models", "tara_promoted_sft_v1")
                    best_cand = best_dir if (os.path.exists(os.path.join(best_dir, "model.safetensors")) or os.path.exists(os.path.join(best_dir, "model.safetensors.index.json"))) else args.output_dir
                    promote_sft_checkpoint(
                        source_checkpoint_dir=best_cand,
                        promoted_dir=promoted_target,
                        stage_id="sft_stage1",
                        hf_repo=args.hf_repo,
                        hf_token=args.hf_token,
                        step=step,
                    )

                # Live Multi-Domain Scoring Benchmark (GSM8K Math + Code + Kannada + Reasoning + STEM)
                if step % args.benchmark_interval == 0 or step % args.probe_interval == 0 or step == 1 or step >= args.max_steps:
                    run_sft_scoring_benchmark(
                        model=model,
                        tokenizer=tokenizer,
                        device=device,
                        step=step,
                        output_dir=args.output_dir,
                        external_benchmark_file=args.benchmark_file,
                    )

    # Final Checkpoint Save
    save_sft_checkpoint(
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        config=config,
        tokenizer_path=tok_file,
        output_dir=args.output_dir,
        step=step,
        loss=cur_loss if "cur_loss" in locals() else 0.0,
        best_loss=best_loss,
        consumed_samples=step * args.grad_accum,
        is_best=False,
        gdrive_backup_dir=gdrive_dir,
        hf_repo=args.hf_repo,
        hf_token=args.hf_token,
        ledger_path=ledger_path,
        max_shard_mb=args.max_shard_mb,
    )
    ledger.save()

    # Final Multi-Domain Benchmark Scoring Execution
    run_sft_scoring_benchmark(
        model=model,
        tokenizer=tokenizer,
        device=device,
        step=step,
        output_dir=args.output_dir,
        external_benchmark_file=args.benchmark_file,
    )

    # Final SFT Model Promotion
    promoted_target = args.promoted_dir if getattr(args, "promoted_dir", None) else os.path.join("storage/models", "tara_promoted_sft_v1")
    best_cand = best_dir if (os.path.exists(os.path.join(best_dir, "model.safetensors")) or os.path.exists(os.path.join(best_dir, "model.safetensors.index.json"))) else args.output_dir
    promote_sft_checkpoint(
        source_checkpoint_dir=best_cand,
        promoted_dir=promoted_target,
        stage_id="sft_stage1",
        hf_repo=args.hf_repo,
        hf_token=args.hf_token,
        step=step,
    )

    print("=" * 80, flush=True)
    print(f"[SFT Complete & Promoted] Finished {step} steps. Best SFT Loss: {best_loss:.4f}", flush=True)
    print(f"[Deployment Model] Ready at: {promoted_target}", flush=True)
    print(f"[Continuation Ready] Full training state, optimizer, and shard ledgers preserved in {args.output_dir}.", flush=True)
    print(f"[Dynamic SFT Continuation] To continue training dynamically beyond {step} steps, expand --max-steps or set SFT_MAX_STEPS.", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
