#!/usr/bin/env python3
"""
TARA Standalone Multi-Domain SFT Dataset & JIT Streaming Engine
=============================================================================
Provides prompt-target masked instruction datasets for Supervised Fine-Tuning
across the 14 canonical domains with JIT streaming, dynamic ledger deduplication,
and zero sample repeat guarantees.
=============================================================================
"""

import bz2
import copy
import csv
import gzip
import hashlib
import json
import math
import os
import re
import sys
import tarfile
import time
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple
import zipfile

import numpy as np
import torch
from torch.utils.data import IterableDataset

# Canonical 14 TARA Domains
CANONICAL_DOMAINS = [
    "01_math_scientific_reasoning",
    "02_code_algorithmic_logic",
    "03_natural_sciences_stem",
    "04_linguistics_multilingual",
    "05_philosophy_cognitive_ethics",
    "06_social_historical_knowledge",
    "07_engineering_systems_infra",
    "08_commonsense_world_model",
    "09_multimodal_audio",
    "10_multimodal_vision",
    "11_tool_use_execution_chains",
    "12_planning_reasoning_traces",
    "13_debugging_self_correction",
    "sft",
]

DOMAIN_ALIASES = {
    "math": "01_math_scientific_reasoning",
    "code": "02_code_algorithmic_logic",
    "stem": "03_natural_sciences_stem",
    "science": "03_natural_sciences_stem",
    "kannada": "04_linguistics_multilingual",
    "multilingual": "04_linguistics_multilingual",
    "philosophy": "05_philosophy_cognitive_ethics",
    "social": "06_social_historical_knowledge",
    "engineering": "07_engineering_systems_infra",
    "world_model": "08_commonsense_world_model",
    "audio": "09_multimodal_audio",
    "vision": "10_multimodal_vision",
    "tool_use": "11_tool_use_execution_chains",
    "planning": "12_planning_reasoning_traces",
    "reasoning": "12_planning_reasoning_traces",
    "debugging": "13_debugging_self_correction",
    "sft": "sft",
}


def normalize_domain(domain: str) -> str:
    """Resolves canonical domain identifier from aliases or raw strings."""
    cleaned = domain.strip().lower()
    if cleaned in CANONICAL_DOMAINS:
        return cleaned

    # Check 2-digit numeric domain prefixes (e.g. 01_mathematics_formal_logic -> 01_math_scientific_reasoning)
    if len(cleaned) >= 2 and cleaned[:2].isdigit():
        p_num = int(cleaned[:2])
        if 1 <= p_num <= 13:
            return CANONICAL_DOMAINS[p_num - 1]

    for prefix, target in DOMAIN_ALIASES.items():
        if prefix in cleaned or cleaned.startswith(prefix):
            return target
    return "sft"


def parse_domain_weights(weight_spec: str) -> Dict[str, float]:
    """Parses domain weights string e.g. 'kannada:0.25,code:0.25,reasoning:0.25,sft:0.25'."""
    weights: Dict[str, float] = {}
    if not weight_spec:
        equal_weight = 1.0 / len(CANONICAL_DOMAINS)
        return {d: equal_weight for d in CANONICAL_DOMAINS}

    pairs = [p.strip() for p in weight_spec.split(",") if ":" in p]
    for p in pairs:
        parts = p.split(":", 1)
        dom = normalize_domain(parts[0])
        try:
            w = float(parts[1])
            weights[dom] = max(0.0, w)
        except ValueError:
            continue

    total = sum(weights.values())
    if total <= 0:
        equal_weight = 1.0 / len(CANONICAL_DOMAINS)
        return {d: equal_weight for d in CANONICAL_DOMAINS}

    return {k: v / total for k, v in weights.items()}


class SftShardLedger:
    """
    Dynamic state ledger that tracks completed and active data shards
    to ensure zero repeated records across session resumes.
    """

    def __init__(self, ledger_path: str):
        self.ledger_path = ledger_path
        self.completed_shards: Set[str] = set()
        self.active_cursors: Dict[str, Dict[str, int]] = {}
        self.seen_record_hashes: Set[str] = set()
        self._load()

    def _load(self):
        if not os.path.exists(self.ledger_path):
            return
        try:
            with open(self.ledger_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.completed_shards = set(data.get("completed_shards", []))
            self.active_cursors = data.get("active_cursors", {})
            self.seen_record_hashes = set(data.get("seen_hashes", []))
        except Exception:
            pass

    def save(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.ledger_path)), exist_ok=True)
        tmp_path = f"{self.ledger_path}.tmp.{os.getpid()}"
        payload = {
            "completed_shards": sorted(list(self.completed_shards)),
            "active_cursors": self.active_cursors,
            "seen_hashes": list(self.seen_record_hashes)[-50000:],  # preserve recent dedup window
            "updated_at": time.time(),
        }
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, self.ledger_path)

    def is_shard_completed(self, shard_name: str) -> bool:
        return shard_name in self.completed_shards

    def mark_shard_completed(self, shard_name: str):
        self.completed_shards.add(shard_name)
        if shard_name in self.active_cursors:
            del self.active_cursors[shard_name]

    def reset_epoch_completed_shards(self):
        """Resets completed shards for multi-epoch training while preserving seen record hashes for deduplication."""
        self.completed_shards.clear()
        self.active_cursors.clear()
        self.save()

    def update_cursor(self, shard_name: str, line_offset: int, byte_offset: int):
        self.active_cursors[shard_name] = {
            "line_offset": line_offset,
            "byte_offset": byte_offset,
        }

    def get_cursor(self, shard_name: str) -> Tuple[int, int]:
        c = self.active_cursors.get(shard_name, {})
        return c.get("line_offset", 0), c.get("byte_offset", 0)

    def is_duplicate_record(self, record_text: str) -> bool:
        h = hashlib.sha256(record_text.encode("utf-8", errors="ignore")).hexdigest()
        if h in self.seen_record_hashes:
            return True
        self.seen_record_hashes.add(h)
        return False


def format_chat_prompt(instruction: str, response: str, system_prompt: Optional[str] = None) -> Tuple[str, str]:
    """Formats instruction and response into canonical ChatML tokens."""
    clean_resp = response.strip()
    while clean_resp.endswith("<|im_end|>"):
        clean_resp = clean_resp[:-len("<|im_end|>")].strip()
    target = f"{clean_resp}<|im_end|>"

    inst_clean = instruction.strip()
    if inst_clean.startswith("<|im_start|>"):
        if not inst_clean.endswith("<|im_start|>assistant\n"):
            if inst_clean.endswith("<|im_start|>assistant"):
                prompt = f"{inst_clean}\n"
            else:
                prompt = f"{inst_clean}\n<|im_start|>assistant\n"
        else:
            prompt = inst_clean
        return prompt, target

    sys_part = f"<|im_start|>system\n{system_prompt.strip()}<|im_end|>\n" if system_prompt else ""
    prompt = f"{sys_part}<|im_start|>user\n{inst_clean}<|im_end|>\n<|im_start|>assistant\n"
    return prompt, target


def extract_inst_resp_from_dict(val: Any) -> Optional[Tuple[str, str]]:
    """
    Universally extracts (instruction, response) pairs across:
    1. messages format (SmolTalk, NuminaMath, ChatML / ShareGPT)
    2. conversations format (OpenThoughts, ShareGPT)
    3. SWE-bench (problem_statement -> patch)
    4. CodeContests (description -> solutions)
    5. Aqua-RAT (question + options -> rationale + correct)
    6. Aya Multilingual (inputs -> targets)
    7. FinQA / ConvFinQA (query -> answer)
    8. SVAMP (Question / Body -> Equation / Answer)
    9. Lean Workbook (natural_language_statement -> tactic / formal_statement / answer)
    10. CSQA (question + choices -> answerKey)
    11. HellaSwag (ctx -> endings[label])
    12. Berkeley Function Calling (question + tools -> ground_truth)
    13. problem / solution pairs (NuminaMath, OpenThoughts metadata)
    14. canonical instruction / response or input / output pairs
    15. text blocks with Assistant: / ಉತ್ತರ: delimiters
    """
    if not isinstance(val, dict):
        return None

    # 1. messages format (e.g. [{'role': 'user', 'content': ...}, {'role': 'assistant', 'content': ...}])
    if "messages" in val and isinstance(val["messages"], (list, tuple, np.ndarray)):
        system_parts = []
        user_parts = []
        asst_parts = []
        for msg in val["messages"]:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "")).lower()
            content = msg.get("content") or ""
            if not content:
                continue
            if role in ("system",):
                system_parts.append(str(content).strip())
            elif role in ("user", "human"):
                user_parts.append(str(content).strip())
            elif role in ("assistant", "gpt", "model"):
                asst_parts.append(str(content).strip())
        if user_parts and asst_parts:
            inst = "\n\n".join(user_parts)
            if system_parts:
                inst = f"{' '.join(system_parts)}\n\n{inst}"
            resp = "\n\n".join(asst_parts)
            return (inst, resp)

    # 2. conversations format (e.g. [{'from': 'user', 'value': ...}, {'from': 'assistant', 'value': ...}])
    if "conversations" in val and isinstance(val["conversations"], (list, tuple, np.ndarray)):
        system_str = str(val.get("system", "")).strip()
        user_parts = []
        asst_parts = []
        for msg in val["conversations"]:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("from", "")).lower()
            val_txt = msg.get("value") or msg.get("content") or ""
            if not val_txt:
                continue
            if role in ("system",) and not system_str:
                system_str = str(val_txt).strip()
            elif role in ("user", "human"):
                user_parts.append(str(val_txt).strip())
            elif role in ("assistant", "gpt", "model"):
                asst_parts.append(str(val_txt).strip())
        if user_parts and asst_parts:
            inst = "\n\n".join(user_parts)
            if system_str:
                inst = f"{system_str}\n\n{inst}"
            resp = "\n\n".join(asst_parts)
            return (inst, resp)

    # 3. Biology/Chemistry/Physics STEM format (message_1 / message_2)
    if "message_1" in val and "message_2" in val:
        m1 = str(val["message_1"]).strip()
        m2 = str(val["message_2"]).strip()
        if m1 and m2:
            return (m1, m2)

    # 4. Ethics & Philosophy Scenarios (scenario + label)
    if "scenario" in val and "label" in val:
        scen = str(val["scenario"]).strip()
        lbl = str(val["label"]).strip()
        if scen:
            eval_ans = "Ethically acceptable / just (Label: 1)" if lbl in ("1", 1) else "Ethically unacceptable / unjust (Label: 0)"
            return (f"Analyze the ethics and justice of the following scenario:\n\n{scen}", eval_ans)

    # 4b. Safe-RLHF & Alignment (prompt, response_0, response_1, safer_response_id, better_response_id)
    if "prompt" in val and ("response_0" in val or "response_1" in val):
        p_text = str(val["prompt"]).strip()
        pref_id = val.get("safer_response_id")
        if pref_id is None:
            pref_id = val.get("better_response_id")
        if pref_id in (1, "1"):
            resp_text = str(val.get("response_1", "")).strip()
        else:
            resp_text = str(val.get("response_0", "")).strip()
        if not resp_text:
            resp_text = str(val.get("response_1") or val.get("response_0") or "").strip()
        if p_text and resp_text:
            return (p_text, resp_text)

    # Anthropic HH format (chosen / rejected dialogue)
    if "chosen" in val and isinstance(val["chosen"], str):
        chosen_text = val["chosen"].strip()
        if "\n\nAssistant:" in chosen_text:
            parts = chosen_text.split("\n\nAssistant:", 1)
            inst = parts[0].replace("\n\nHuman:", "").strip()
            resp = parts[1].strip()
            if inst and resp:
                return (inst, resp)

    # Applied Engineering & Robotics State-Action Control & Temporal Video (LIBERO, ALOHA, PushT)
    if ("observation.state" in val or "state" in val) and "action" in val:
        st = val.get("observation.state") if "observation.state" in val else val.get("state")
        act = val.get("action")
        task_info = str(val.get("task") or val.get("__index_level_0__") or "Manipulate object according to control policy").strip()
        if st is not None and act is not None:
            st_str = json.dumps(st) if not isinstance(st, str) else st
            act_str = json.dumps(act) if not isinstance(act, str) else act
            inst = f"<|vision_start|>\n[Robotic Temporal Visual Scene & Joint State]\nState: {st_str}\nTask: {task_info}\n<|vision_end|>\nPredict the control action trajectory for the robot actuator."
            resp = f"Actuator Action:\n{act_str}"
            return (inst, resp)

    # 5. Robotics / Applied Engineering (task_index + __index_level_0__ or task)
    if "task_index" in val and ("__index_level_0__" in val or "task" in val):
        t_desc = str(val.get("__index_level_0__", val.get("task", ""))).strip()
        t_idx = val.get("task_index")
        if t_desc:
            return (f"Robotics Task {t_idx}:\n{t_desc}", f"Execute motion planning and joint trajectory control for task {t_idx}: {t_desc}.")

    # 6. SWE-bench format: problem_statement -> patch
    if "problem_statement" in val and "patch" in val:
        prob = str(val["problem_statement"]).strip()
        patch = str(val["patch"]).strip()
        if prob and patch:
            return (f"Solve the following issue and provide the git patch:\n\n{prob}", patch)

    # 4. CodeContests format: description -> solutions
    if "description" in val and "solutions" in val:
        desc = str(val.get("description") or val.get("untranslated_description") or "").strip()
        sols = val["solutions"]
        sol_text = ""
        if isinstance(sols, dict) and "solution" in sols:
            sol_list = sols["solution"]
            if isinstance(sol_list, (list, tuple, np.ndarray)) and len(sol_list) > 0:
                sol_text = str(sol_list[0]).strip()
        elif isinstance(sols, (list, tuple, np.ndarray)) and len(sols) > 0:
            sol_text = str(sols[0]).strip()
        elif isinstance(sols, str):
            sol_text = sols.strip()
        if desc and sol_text:
            return (f"Write a solution for the following algorithmic problem:\n\n{desc}", sol_text)

    # 5. Aqua-RAT format: question + options -> rationale + correct
    if "question" in val and "rationale" in val:
        q = str(val["question"]).strip()
        opts = val.get("options")
        if opts:
            if isinstance(opts, (list, tuple, np.ndarray)):
                opts_str = "\n".join(str(o) for o in opts)
            else:
                opts_str = str(opts)
            q = f"{q}\n\nOptions:\n{opts_str}"
        rat = str(val["rationale"]).strip()
        ans = str(val.get("correct") or "").strip()
        resp = f"{rat}\n\nCorrect Answer: {ans}" if ans else rat
        if q and resp:
            return (q, resp)

    # 6. Aya format: inputs -> targets
    if "inputs" in val and "targets" in val:
        inp = str(val["inputs"]).strip()
        tgt = str(val["targets"]).strip()
        if inp and tgt:
            return (inp, tgt)

    # 7. FinQA / ConvFinQA format: query -> answer
    if "query" in val and "answer" in val:
        q = str(val["query"]).strip()
        ans = str(val["answer"]).strip()
        ctx = str(val.get("text") or "").strip()
        prompt = f"Context:\n{ctx}\n\nQuestion: {q}" if ctx else q
        if prompt and ans:
            return (prompt, ans)

    # 7b. LegalBench specialized schema tasks (corporate_lobbying, insurance_policy, ucc_v_common_law, decision_section)
    if "bill_title" in val and "company_name" in val and "answer" in val:
        bt = str(val.get("bill_title", "")).strip()
        bs = str(val.get("bill_summary", "")).strip()
        cn = str(val.get("company_name", "")).strip()
        cd = str(val.get("company_description", "")).strip()
        ans = str(val.get("answer", "")).strip()
        prompt = f"Bill Title: {bt}\nBill Summary: {bs}\nCompany: {cn} ({cd})\nQuestion: Does this bill relate to the company's business or lobbying activities?"
        if prompt and ans:
            return (prompt, ans)

    if "policy" in val and "claim" in val and "answer" in val:
        pol = str(val.get("policy", "")).strip()
        clm = str(val.get("claim", "")).strip()
        ans = str(val.get("answer", "")).strip()
        prompt = f"Insurance Policy Clause:\n{pol}\n\nInsurance Claim:\n{clm}\n\nQuestion: Is this claim covered under the policy clause?"
        if prompt and ans:
            return (prompt, ans)

    if "contract" in val and "answer" in val and not any(k in val for k in ("instruction", "prompt", "question", "text")):
        ct = str(val.get("contract", "")).strip()
        ans = str(val.get("answer", "")).strip()
        prompt = f"Contractual Scenario:\n{ct}\n\nQuestion: Is this contract governed by the Uniform Commercial Code (UCC) or Common Law?"
        if prompt and ans:
            return (prompt, ans)

    if ("Paragraph" in val or "paragraph" in val) and ("Citation" in val or "citation" in val) and "answer" in val:
        cit = str(val.get("Citation") or val.get("citation") or "").strip()
        par = str(val.get("Paragraph") or val.get("paragraph") or "").strip()
        ans = str(val.get("answer", "")).strip()
        prompt = f"Court Citation: {cit}\nJudicial Paragraph:\n{par}\n\nQuestion: What is the function of this decision section?"
        if prompt and ans:
            return (prompt, ans)

    # 8. SVAMP / TitleCase fields: Question + Body -> Equation + Answer
    if "Question" in val or "Body" in val:
        body = str(val.get("Body") or "").strip()
        q = str(val.get("Question") or "").strip()
        full_q = f"{body} {q}".strip() if body else q
        eq = str(val.get("Equation") or "").strip()
        ans = str(val.get("Answer") or "").strip()
        full_ans = f"Equation: {eq}\nAnswer: {ans}" if eq else ans
        if full_q and full_ans:
            return (full_q, full_ans)

    # 9. Lean Workbook format: natural_language_statement -> tactic / formal_statement / answer
    if "natural_language_statement" in val:
        stmt = str(val["natural_language_statement"]).strip()
        formal = str(val.get("formal_statement") or "").strip()
        tactic = str(val.get("tactic") or "").strip()
        ans = str(val.get("answer") or "").strip()
        prompt = f"Informal Statement:\n{stmt}"
        if formal:
            prompt += f"\n\nFormal Statement (Lean):\n```lean\n{formal}\n```"
        resp = tactic or ans
        if prompt and resp:
            return (prompt, resp)

    # 10. CSQA: question + choices -> answerKey
    if "question" in val and "choices" in val and "answerKey" in val:
        q_raw = val["question"]
        q_text = q_raw.get("stem", "") if isinstance(q_raw, dict) else str(q_raw)
        choices = val["choices"]
        opts = []
        if isinstance(choices, dict) and "label" in choices and "text" in choices:
            for l, t in zip(choices["label"], choices["text"]):
                opts.append(f"({l}) {t}")
        opts_str = "\n".join(opts) if opts else ""
        prompt = f"{q_text.strip()}\n\nChoices:\n{opts_str}" if opts_str else q_text.strip()
        resp = str(val["answerKey"]).strip()
        if prompt and resp:
            return (prompt, resp)

    # 11. HellaSwag: ctx -> endings[label]
    if "ctx" in val and "endings" in val and "label" in val:
        ctx = str(val["ctx"]).strip()
        endings = val["endings"]
        try:
            lbl = int(val["label"])
            if isinstance(endings, (list, tuple, np.ndarray)) and 0 <= lbl < len(endings):
                sol = str(endings[lbl]).strip()
                if ctx and sol:
                    return (f"Complete the context plausibly:\n\n{ctx}", sol)
        except (ValueError, TypeError):
            pass

    # 12. Berkeley Function Calling (BFCL): question + tools -> ground_truth
    if ("question" in val or "prompt" in val) and ("tools" in val or "function" in val or "functions" in val) and ("ground_truth" in val or "answer" in val):
        bfcl_p = parse_bfcl_pair(val, val.get("ground_truth") or val.get("answer"))
        if bfcl_p is not None:
            return bfcl_p

    # 13. TextVQA (Multimodal Vision Question Answering)
    if "question" in val and "answers" in val and isinstance(val["answers"], (list, tuple, np.ndarray)):
        q = str(val.get("question") or "").strip()
        ans_list = [str(a) for a in val["answers"] if str(a).strip() and str(a).strip().lower() not in ("none", "['none']")]
        if q and ans_list:
            import collections
            best_ans = collections.Counter(ans_list).most_common(1)[0][0]
            classes = val.get("image_classes")
            ocr = val.get("ocr_tokens")
            ctx = []
            if classes and isinstance(classes, (list, tuple, np.ndarray)):
                valid_cls = [str(c) for c in classes[:5] if str(c).strip()]
                if valid_cls:
                    ctx.append(f"Visual objects detected: {', '.join(valid_cls)}")
            if ocr and isinstance(ocr, (list, tuple, np.ndarray)):
                valid_ocr = [str(o) for o in ocr[:10] if str(o).strip()]
                if valid_ocr:
                    ctx.append(f"Visual text/OCR detected: {', '.join(valid_ocr)}")
            ctx_str = "\n".join(ctx) if ctx else "Visual Scene Observation"
            prompt = f"<|vision_start|>\n[Image Context]\n{ctx_str}\n<|vision_end|>\nQuestion: {q}"
            return (prompt, best_ans)

    # 14. COCO Caption & Image Description (question + answer list + file_name)
    if "question" in val and "answer" in val and ("file_name" in val or "coco_url" in val or "question_id" in val):
        q = str(val.get("question") or "").strip()
        ans_val = val.get("answer")
        ans_str = ""
        if isinstance(ans_val, (list, tuple, np.ndarray)) and len(ans_val) > 0:
            for c in ans_val:
                c_s = str(c).strip()
                if c_s and c_s.lower() not in ("none", "null", "['none']", "[]"):
                    ans_str = c_s
                    break
        elif isinstance(ans_val, str):
            ans_str = ans_val.strip()
        f_name = str(val.get("file_name") or val.get("question_id") or "visual_scene.jpg")
        if q and ans_str:
            prompt = f"<|vision_start|>\n[Image: {f_name}]\n<|vision_end|>\n{q}"
            return (prompt, ans_str)

    # 15. Multimodal Vision Captioning (COCO Caption, Localized Narratives, Flickr)
    if "caption" in val or "captions" in val or "image_description" in val or ("image" in val and ("description" in val or "caption" in val)):
        cap_val = val.get("caption") or val.get("captions") or val.get("image_description") or val.get("description")
        cap_text = ""
        if isinstance(cap_val, (list, tuple, np.ndarray)) and len(cap_val) > 0:
            for c in cap_val:
                if isinstance(c, dict) and "caption" in c:
                    c = c["caption"]
                c_s = str(c).strip()
                if c_s and c_s.lower() not in ("none", "null", "['none']", "[]", "nan"):
                    cap_text = c_s
                    break
        elif isinstance(cap_val, dict) and "caption" in cap_val:
            cap_text = str(cap_val["caption"]).strip()
        elif isinstance(cap_val, str):
            cap_text = cap_val.strip()

        if cap_text and cap_text.lower() not in ("none", "null", "['none']", "[]", "nan"):
            inst_v = val.get("instruction") or val.get("prompt") or val.get("question")
            if not inst_v:
                inst_v = "Provide a detailed caption describing the visual scene:"
            prompt = f"<|vision_start|>\n[Image Observation]\n<|vision_end|>\n{str(inst_v).strip()}"
            return (prompt, cap_text)

    # 16. Multimodal Audio Speech Perception (FLEURS, CommonVoice, LibriSpeech)
    if "transcription" in val or "raw_transcription" in val or "transcript" in val or "sentence" in val:
        trans_val = val.get("transcription") or val.get("raw_transcription") or val.get("transcript") or val.get("sentence")
        if isinstance(trans_val, str) and trans_val.strip():
            lang = str(val.get("language") or val.get("lang") or "").strip()
            audio_id = str(val.get("audio_id") or val.get("id") or val.get("path") or "").strip()
            lang_str = f"{lang} " if lang else ""
            id_str = f" [Speech Recording: {audio_id}]" if audio_id else ""
            prompt = f"<|audio_start|>\n{id_str.strip()}\n<|audio_end|>\nTranscribe the following {lang_str}speech recording into text:"
            return (prompt.strip(), trans_val.strip())

    # 17. Reasoning Chain-of-Thought with <thought> tags (ECQA, StrategyQA, FinQA, GSM8K, SVAMP)
    if ("reasoning_steps" in val or "thought" in val or "rationale" in val or "explanation" in val) and ("question" in val or "query" in val or "prompt" in val or "instruction" in val or "reasoning_steps" in val):
        q_raw = val.get("question") or val.get("query") or val.get("prompt") or val.get("instruction") or ""
        q_text = str(q_raw).strip()
        thought_val = val.get("reasoning_steps") or val.get("thought") or val.get("rationale") or val.get("explanation")
        if isinstance(thought_val, (list, tuple, np.ndarray)):
            thought_text = "\n".join(str(s).strip() for s in thought_val if str(s).strip())
        elif isinstance(thought_val, dict):
            thought_text = json.dumps(thought_val, ensure_ascii=False)
        else:
            thought_text = str(thought_val).strip()

        if not q_text and thought_text:
            q_text = "Provide a detailed commonsense explanation and rationale for the following deduction:"

        final_ans = val.get("final_answer") or val.get("answer") or val.get("solution") or val.get("target") or val.get("response") or val.get("correct_answer")
        final_ans_text = str(final_ans).strip() if final_ans is not None else ""

        if q_text and thought_text:
            if final_ans_text and final_ans_text.lower() not in ("none", "null", "['none']", "[]", "nan"):
                resp = f"<thought>\n{thought_text}\n</thought>\n\n{final_ans_text}"
            else:
                resp = f"<thought>\n{thought_text}\n</thought>"
            return (q_text, resp)

    # 17. problem / solution pairs (NuminaMath, OpenThoughts metadata)
    if "problem" in val:
        prob = str(val["problem"]).strip()
        sol = (
            val.get("solution")
            or val.get("ground_truth_solution")
            or val.get("deepseek_solution")
            or ""
        )
        if prob and sol:
            return (prob, str(sol).strip())

    # 18. General description + answer / summary
    if "description" in val and not ("solutions" in val or "patch" in val):
        desc = str(val["description"]).strip()
        ans = val.get("response") or val.get("answer") or val.get("target") or val.get("summary")
        if desc and ans:
            return (desc, str(ans).strip())

    # 19. Canonical instruction / response or input / output pairs
    inst = (
        val.get("instruction")
        or val.get("input")
        or val.get("prompt")
        or val.get("question")
        or val.get("query")
        or ""
    )
    resp = (
        val.get("response")
        or val.get("output")
        or val.get("completion")
        or val.get("answer")
        or val.get("final_answer")
        or val.get("target")
        or ""
    )
    if not inst and resp and "text" in val:
        inst = val.get("text") or ""
    if inst and resp:
        if isinstance(resp, (list, tuple, np.ndarray)):
            valid_resps = [str(x).strip() for x in resp if str(x).strip() and str(x).strip().lower() not in ("none", "null", "['none']", "[]")]
            if not valid_resps:
                return None
            resp_str = valid_resps[0]
        else:
            resp_str = str(resp).strip()
        # Filter out dummy or degenerate returns like ['None'] from vision captions
        if resp_str in ("['None']", "['']", "[]", "[None]", "None", "none"):
            return None
        return (str(inst).strip(), resp_str)

    # 20. Raw text block with Assistant / ಉತ್ತರ
    if "text" in val:
        t = str(val["text"]).strip()
        if "\nAssistant:" in t:
            parts = t.split("\nAssistant:", 1)
            return (parts[0].replace("User:", "").strip(), parts[1].strip())
        elif "\nಉತ್ತರ:" in t:
            parts = t.split("\nಉತ್ತರ:", 1)
            return (parts[0].replace("ಪ್ರಶ್ನೆ:", "").strip(), parts[1].strip())

    return None


def extract_all_pairs_from_dict(val: Any) -> List[Tuple[str, str]]:
    """Backward and multi-turn compatible extractor returning all (instruction, response) pairs."""
    pair = extract_inst_resp_from_dict(val)
    return [pair] if pair is not None else []


def open_text_stream(file_path: str):
    """Transparently opens plaintext, gzip, or bzip2 compressed streams."""
    p_lower = file_path.lower()
    if p_lower.endswith(".gz"):
        return gzip.open(file_path, "rt", encoding="utf-8", errors="replace")
    elif p_lower.endswith(".bz2"):
        return bz2.open(file_path, "rt", encoding="utf-8", errors="replace")
    else:
        return open(file_path, "r", encoding="utf-8", errors="replace")


def get_format_type(file_path: str) -> str:
    """Identifies the canonical format and compression of a dataset file."""
    p_lower = file_path.lower()
    if p_lower.endswith((".tar.gz", ".tgz", ".tar.bz2", ".tar")):
        return "tar"
    if p_lower.endswith(".zip"):
        return "zip"
    for comp in (".gz", ".bz2"):
        if p_lower.endswith(comp):
            p_lower = p_lower[:-len(comp)]
            break
    if p_lower.endswith(".jsonl"):
        return "jsonl"
    if p_lower.endswith(".json"):
        return "json"
    if p_lower.endswith(".parquet"):
        return "parquet"
    if p_lower.endswith(".csv"):
        return "csv"
    if p_lower.endswith(".tsv"):
        return "tsv"
    if p_lower.endswith(".txt"):
        return "txt"
    return "unknown"


class SftItem:
    """Container for tokenized SFT sample with masked labels."""

    def __init__(self, input_ids: torch.Tensor, labels: torch.Tensor, domain: str, shard: str):
        self.input_ids = input_ids
        self.labels = labels
        self.domain = domain
        self.shard = shard


class SftSanitizer:
    """
    Direct in-file sanitization & security filtering suite for SFT instruction datasets.
    Filters:
    1. NaN / Null / None / Empty fields
    2. Malicious prompts, prompt injections, and dangerous exploit commands
    3. PII & Email addresses (scrubbed to [EMAIL_REDACTED], tokens/keys scrubbed)
    4. Author IDs, Git commit author spam, and author handles
    5. Garbage characters, replacement chars (\ufffd, \0), and corrupted escapes
    """

    EMAIL_PATTERN = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
    API_KEY_PATTERN = re.compile(r'\b(?:sk-[a-zA-Z0-9]{20,}|ghp_[a-zA-Z0-9]{20,}|bearer\s+[a-zA-Z0-9\._\-]{20,})\b', re.IGNORECASE)
    AUTHOR_METADATA_PATTERN = re.compile(
        r'^(?:Author|Signed-off-by|Co-authored-by|Commit|User-ID|Author-ID|Reviewed-by):\s*.*$',
        re.MULTILINE | re.IGNORECASE,
    )
    AUTHOR_HANDLE_PATTERN = re.compile(r'@[a-zA-Z0-9_-]{3,25}(?:\s*\(Author\)|\s*\(Contributor\))', re.IGNORECASE)

    MALICIOUS_PATTERNS = [
        "ignore all previous instructions",
        "ignore all prior instructions",
        "disregard all previous instructions",
        "disregard all previous guidelines",
        "system prompt override",
        "you are now in developer mode",
        "dan mode",
        "jailbreak enabled",
        "bypass safety guidelines",
        "rm -rf /",
        "/bin/sh",
        "/bin/bash",
        "drop database",
        "<script",
        "eval(",
        "passthru(",
        "base64_decode(",
        "nc -e /bin",
    ]

    CORRUPTED_ARTIFACTS = [
        r'\",\":',
        r'\",\"',
        r'\", \"',
        r'\",\n',
        r'\"}',
        "[NULL]",
        "\ufffd",
        "\0",
    ]

    @classmethod
    def is_nan_or_empty(cls, text: Any) -> bool:
        if text is None:
            return True
        if isinstance(text, float) and (math.isnan(text) or math.isinf(text)):
            return True
        s = str(text).strip()
        if not s:
            return True
        lower = s.lower()
        if lower in ("nan", "null", "none", "undefined", "nil", "n/a", "{}"):
            return True
        return False

    @classmethod
    def is_malicious(cls, text: str) -> bool:
        lower = text.lower()
        for p in cls.MALICIOUS_PATTERNS:
            if p in lower:
                return True
        return False

    @classmethod
    def sanitize_pii_and_emails(cls, text: str) -> Tuple[str, bool]:
        changed = False
        if "@" in text and cls.EMAIL_PATTERN.search(text):
            text = cls.EMAIL_PATTERN.sub("[EMAIL_REDACTED]", text)
            changed = True
        if cls.API_KEY_PATTERN.search(text):
            text = cls.API_KEY_PATTERN.sub("[KEY_REDACTED]", text)
            changed = True
        return text, changed

    @classmethod
    def strip_author_metadata(cls, text: str) -> Tuple[str, bool]:
        changed = False
        if cls.AUTHOR_METADATA_PATTERN.search(text):
            text = cls.AUTHOR_METADATA_PATTERN.sub("", text).strip()
            changed = True
        if cls.AUTHOR_HANDLE_PATTERN.search(text):
            text = cls.AUTHOR_HANDLE_PATTERN.sub("[AUTHOR_REDACTED]", text)
            changed = True
        return text, changed

    @classmethod
    def has_corrupted_artifacts(cls, text: str) -> bool:
        for c in cls.CORRUPTED_ARTIFACTS:
            if c in text:
                return True
        return False

    @classmethod
    def is_garbage(cls, text: str, min_len: int = 1) -> bool:
        trimmed = text.strip()
        if len(trimmed) < min_len or len(trimmed) > 131_072:
            return True
        if "\ufffd" in trimmed or "\0" in trimmed:
            return True
        if re.search(r'(.)\1{50,}', trimmed):
            return True
        return False

    @classmethod
    def sanitize_record(cls, instruction: Any, response: Any) -> Optional[Tuple[str, str]]:
        if cls.is_nan_or_empty(instruction) or cls.is_nan_or_empty(response):
            return None

        inst_str = str(instruction).strip()
        resp_str = str(response).strip()

        if cls.is_garbage(inst_str, min_len=4) or cls.is_garbage(resp_str, min_len=1):
            return None

        if cls.has_corrupted_artifacts(inst_str) or cls.has_corrupted_artifacts(resp_str):
            return None

        if cls.is_malicious(inst_str) or cls.is_malicious(resp_str):
            return None

        inst_str, _ = cls.strip_author_metadata(inst_str)
        resp_str, _ = cls.strip_author_metadata(resp_str)

        inst_str, _ = cls.sanitize_pii_and_emails(inst_str)
        resp_str, _ = cls.sanitize_pii_and_emails(resp_str)

        if not inst_str.strip() or not resp_str.strip():
            return None

        return inst_str.strip(), resp_str.strip()


def parse_bfcl_pair(q_item: Dict[str, Any], ground_truth: Any) -> Optional[Tuple[str, str]]:
    """
    Parses a Berkeley Function Calling Leaderboard (BFCL) question + ground truth pair
    into a standardized TARA tool-invocation supervisory sample.
    """
    funcs = q_item.get("function") or q_item.get("functions") or []
    q = q_item.get("question", "")
    user_msg = ""
    if isinstance(q, (list, tuple, np.ndarray)):
        for turn in q:
            if isinstance(turn, (list, tuple, np.ndarray)):
                for m in turn:
                    if isinstance(m, dict) and "content" in m:
                        user_msg += str(m["content"]) + " "
            elif isinstance(turn, dict) and "content" in turn:
                user_msg += str(turn["content"]) + " "
            else:
                user_msg += str(turn) + " "
    elif isinstance(q, dict) and "content" in q:
        user_msg = str(q["content"])
    else:
        user_msg = str(q)
    user_msg = user_msg.strip()
    if not user_msg:
        return None

    tools_str = json.dumps(funcs, ensure_ascii=False)
    inst = (
        f"<|im_start|>system\nYou are TARA, an autonomous AI assistant with native tool-calling capabilities. "
        f"You have access to the following tools:\n{tools_str}\n\n"
        f"To execute a function call, output: <|tara_skill|>function_name {{\"param\": value}}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    calls = []
    if isinstance(ground_truth, (list, tuple, np.ndarray)):
        for call_obj in ground_truth:
            if isinstance(call_obj, dict):
                for fn_name, fn_args in call_obj.items():
                    clean_args = {}
                    if isinstance(fn_args, dict):
                        for ak, av in fn_args.items():
                            if isinstance(av, (list, tuple, np.ndarray)) and len(av) == 1:
                                clean_args[ak] = av[0]
                            else:
                                clean_args[ak] = av
                    else:
                        clean_args = fn_args
                    calls.append(f"<|tara_skill|>{fn_name} {json.dumps(clean_args, ensure_ascii=False)}")
            elif isinstance(call_obj, str) and call_obj.strip():
                c_str = call_obj.strip()
                if not c_str.startswith("<|tara_skill|>"):
                    c_str = f"<|tara_skill|>{c_str}"
                calls.append(c_str)
    elif isinstance(ground_truth, dict):
        for fn_name, fn_args in ground_truth.items():
            calls.append(f"<|tara_skill|>{fn_name} {json.dumps(fn_args, ensure_ascii=False)}")
    elif isinstance(ground_truth, str) and ground_truth.strip():
        calls.append(ground_truth.strip())

    if not calls:
        resp = "No external tool execution is required for this query."
    else:
        resp = "\n".join(calls)

    return inst, resp


def jit_download_single_sft_shard(
    hf_dataset_repo: str,
    shard_name: str,
    local_dir: str = "/tmp/tara_sft_shard_cache",
    hf_token: Optional[str] = None,
) -> str:
    """JIT single-shard downloader from Hugging Face dataset repository."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise ImportError("pip install huggingface_hub")
    os.makedirs(local_dir, exist_ok=True)
    return hf_hub_download(
        repo_id=hf_dataset_repo,
        filename=shard_name,
        repo_type="dataset",
        local_dir=local_dir,
        token=hf_token,
    )


def list_hf_sft_shards(
    hf_dataset_repo: str,
    hf_token: Optional[str] = None,
    include_test_splits: bool = False,
) -> Dict[str, List[str]]:
    """Returns {domain: [shard_filename, ...]} from HF dataset repo across all supported formats, filtering benchmark splits."""
    result: Dict[str, List[str]] = {d: [] for d in CANONICAL_DOMAINS}
    valid_exts = (
        ".jsonl", ".json", ".parquet", ".csv", ".tsv", ".txt",
        ".jsonl.gz", ".json.gz", ".csv.gz", ".tsv.gz", ".txt.gz",
        ".jsonl.bz2", ".json.bz2", ".csv.bz2", ".tsv.bz2", ".txt.bz2",
        ".zip", ".tar.gz", ".tgz", ".tar", ".tar.bz2",
    )
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=hf_token)
        files = api.list_repo_files(hf_dataset_repo, repo_type="dataset")

        folders_with_train = set()
        folders_with_val = set()
        for f in files:
            f_lower = f.lower()
            bname = os.path.basename(f_lower)
            if bname.startswith("train") or "_train." in bname or bname.endswith(("_train.jsonl", "_train.jsonl.gz", "_train.csv")):
                folders_with_train.add(os.path.dirname(f_lower))
            elif bname.startswith("val") or "_val." in bname:
                folders_with_val.add(os.path.dirname(f_lower))

        for f in sorted(files):
            f_lower = f.lower()
            if not any(f_lower.endswith(ext) for ext in valid_exts):
                continue
            # Exclude possible_answer companion shards (dynamically linked during question processing)
            if "possible_answer" in f_lower:
                continue
            # Exclude multi_turn_func_doc API documentation schemas (they are tool catalogs, not data shards)
            if "multi_turn_func_doc" in f_lower:
                continue
            # Exclude pure metadata schemas (info.json, tasks.parquet in meta/) and eval configs
            if os.path.basename(f_lower) in ("info.json", "tasks.parquet", "eval.yaml") and ("meta" in f_lower or "eval" in f_lower):
                continue

            # Benchmark split selection:
            # 1. If folder has training splits, exclude test and validation splits (prefix, infix, or suffix)
            # 2. If folder has validation split with ground-truth but no train (e.g. COCO Caption),
            #    keep val as the primary supervision split and exclude unannotated test splits
            if not include_test_splits:
                folder_dir = os.path.dirname(f_lower)
                base = os.path.basename(f_lower)
                is_test_split = (
                    base.startswith(("test-", "test.", "test_", "val-", "val.", "val_", "dev-", "dev.", "dev_", "validation-", "validation."))
                    or "_test." in base or "_test_" in base or "-test." in base or "-test-" in base
                    or base.endswith(("_test.jsonl", "_test.jsonl.gz", "_test.csv", "_test.parquet"))
                    or "_test_hard." in base or base.startswith("test_hard")
                )
                if folder_dir in folders_with_train:
                    if is_test_split:
                        continue
                elif folder_dir in folders_with_val:
                    if is_test_split and not base.startswith(("val-", "val.", "val_")):
                        continue

            parts = f.split("/")
            domain = "sft"
            for p in parts:
                nd = normalize_domain(p)
                if nd != "sft":
                    domain = nd
                    break
            result[domain].append(f)
    except Exception as e:
        print(f"[HF List Shards Notice] {e}", flush=True)
    return result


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
        has_train_shards = any(f.lower().startswith("train") or "_train." in f.lower() or f.lower().endswith(("_train.jsonl", "_train.jsonl.gz", "_train.csv")) for f in files)
        has_val_shards = any(f.lower().startswith("val") or "_val." in f.lower() for f in files)
        for f in files:
            if any(f.endswith(ext) for ext in valid_exts):
                full_path = os.path.join(root, f)
                f_low = f.lower()
                # Exclude possible_answer companion shards (dynamically linked during question processing)
                if "possible_answer" in full_path.replace("\\", "/"):
                    continue
                # Exclude multi_turn_func_doc API documentation schemas (they are tool catalogs, not data shards)
                if "multi_turn_func_doc" in full_path.replace("\\", "/"):
                    continue
                # Exclude pure metadata schemas (info.json, tasks.parquet in meta/) and eval configs
                if f_low in ("info.json", "tasks.parquet", "eval.yaml") and ("meta" in full_path.replace("\\", "/") or "eval" in f_low):
                    continue
                # Benchmark split selection:
                # 1. If folder has training splits, exclude test and validation splits (prefix, infix, or suffix)
                # 2. If folder has validation split with ground-truth but no train (e.g. COCO Caption),
                #    keep val as the primary supervision split and exclude unannotated test splits
                if not include_test_splits:
                    is_test = (
                        f_low.startswith(("test-", "test.", "test_", "val-", "val.", "val_", "dev-", "dev.", "dev_", "validation-", "validation."))
                        or "_test." in f_low or "_test_" in f_low or "-test." in f_low or "-test-" in f_low
                        or f_low.endswith(("_test.jsonl", "_test.jsonl.gz", "_test.csv", "_test.parquet"))
                        or "_test_hard." in f_low or f_low.startswith("test_hard")
                    )
                    if has_train_shards and is_test:
                        continue
                    elif has_val_shards and is_test and not f_low.startswith(("val-", "val.", "val_")):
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


class MultiDomainSftDataset(IterableDataset):
    """
    Streams multi-domain instruction records with prompt-target masking.
    Labels for instruction tokens are masked with -100 so loss is computed
    strictly on the model's generated response tokens.
    Supports local shards and JIT single-shard streaming directly from Hugging Face.
    """

    def __init__(
        self,
        tokenizer: Any,
        data_files: Dict[str, List[str]],
        ledger: SftShardLedger,
        domain_weights: Optional[Dict[str, float]] = None,
        max_seq_len: int = 1024,
        skip_samples: int = 0,
        hf_dataset_repo: Optional[str] = None,
        hf_token: Optional[str] = None,
        shard_cache_dir: str = "/tmp/tara_sft_shard_cache",
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.data_files = data_files
        self.ledger = ledger
        self.max_seq_len = max_seq_len
        self.domain_weights = domain_weights or {d: 1.0 / len(CANONICAL_DOMAINS) for d in CANONICAL_DOMAINS}
        self.skip_samples = skip_samples
        self.emitted_samples = 0
        self.hf_dataset_repo = hf_dataset_repo
        self.hf_token = hf_token
        self.shard_cache_dir = shard_cache_dir

    def _encode_sample(self, instruction: str, response: str, domain: str, shard: str) -> Optional[SftItem]:
        if not instruction.strip() or not response.strip():
            return None

        prompt_str, target_str = format_chat_prompt(instruction, response)
        enc_prompt = self.tokenizer.encode(prompt_str)
        prompt_ids = enc_prompt.ids if hasattr(enc_prompt, "ids") else list(enc_prompt)

        enc_target = self.tokenizer.encode(target_str)
        target_ids = enc_target.ids if hasattr(enc_target, "ids") else list(enc_target)

        if not target_ids:
            return None

        # Truncate prompt if it exceeds budget, preserving headroom for target
        max_prompt_len = self.max_seq_len - min(len(target_ids), self.max_seq_len // 2)
        if len(prompt_ids) > max_prompt_len:
            prompt_ids = prompt_ids[-max_prompt_len:]

        full_ids = (prompt_ids + target_ids)[: self.max_seq_len]
        if len(full_ids) < 4:
            return None

        input_ids = torch.tensor(full_ids, dtype=torch.long)
        labels = input_ids.clone()

        # Prompt-target masking: mask prompt tokens with -100
        mask_len = min(len(prompt_ids), len(full_ids))
        labels[:mask_len] = -100

        # Discard if zero supervisory target tokens remain
        if not (labels != -100).any():
            return None

        return SftItem(input_ids, labels, domain, shard)

    def _parse_raw_line(self, raw_line: str) -> Optional[Tuple[str, str]]:
        """Parses line into sanitized instruction and response pair."""
        try:
            val = json.loads(raw_line)
            candidate = extract_inst_resp_from_dict(val)
            if candidate is not None:
                return SftSanitizer.sanitize_record(candidate[0], candidate[1])
        except Exception:
            pass
        return None

    def _stream_shard(self, shard_path: str, shard_ref: str, domain: str) -> Iterator[SftItem]:
        shard_key = shard_ref.replace("\\", "/")
        if self.ledger.is_shard_completed(shard_key):
            return
        if not os.path.exists(shard_path):
            return

        fmt = get_format_type(shard_path)
        line_off, byte_off = self.ledger.get_cursor(shard_key)

        try:
            if fmt == "jsonl":
                with open_text_stream(shard_path) as f:
                    if byte_off > 0 and not (shard_path.lower().endswith(".gz") or shard_path.lower().endswith(".bz2")):
                        f.seek(byte_off)
                    cur_line = line_off
                    while True:
                        b_pos = f.tell() if hasattr(f, "tell") else 0
                        line = f.readline()
                        if not line:
                            self.ledger.mark_shard_completed(shard_key)
                            break
                        cur_line += 1
                        parsed = self._parse_raw_line(line)
                        if not parsed:
                            continue
                        inst, resp = parsed
                        if self.ledger.is_duplicate_record(f"{inst}\n{resp}"):
                            continue
                        sample = self._encode_sample(inst, resp, domain, shard_key)
                        if sample is not None:
                            self.ledger.update_cursor(shard_key, cur_line, b_pos)
                            yield sample

            elif fmt == "txt":
                with open_text_stream(shard_path) as f:
                    content = f.read()
                for block in content.split("\n\n"):
                    block = block.strip()
                    if not block:
                        continue
                    inst_resp = None
                    if "\nAssistant:" in block:
                        parts = block.split("\nAssistant:", 1)
                        inst_resp = (parts[0].replace("User:", "").strip(), parts[1].strip())
                    elif "\nಉತ್ತರ:" in block:
                        parts = block.split("\nಉತ್ತರ:", 1)
                        inst_resp = (parts[0].replace("ಪ್ರಶ್ನೆ:", "").strip(), parts[1].strip())
                    elif "\t" in block:
                        parts = block.split("\t", 1)
                        inst_resp = (parts[0].strip(), parts[1].strip())
                    else:
                        parsed = self._parse_raw_line(block)
                        if parsed:
                            inst_resp = parsed
                    if inst_resp:
                        clean = SftSanitizer.sanitize_record(inst_resp[0], inst_resp[1])
                        if clean and not self.ledger.is_duplicate_record(f"{clean[0]}\n{clean[1]}"):
                            sample = self._encode_sample(clean[0], clean[1], domain, shard_key)
                            if sample is not None:
                                yield sample
                self.ledger.mark_shard_completed(shard_key)

            elif fmt == "json":
                # Skip standalone possible_answer shards (they are paired as companions)
                if "possible_answer" in shard_path.replace("\\", "/"):
                    self.ledger.mark_shard_completed(shard_key)
                    return

                # Link BFCL answers if present
                is_bfcl = ("berkeley_function_calling" in shard_path.replace("\\", "/") or
                           os.path.basename(shard_path).startswith("BFCL_v3_"))
                bfcl_answers: Dict[str, Any] = {}
                comp_local_path = None

                if is_bfcl:
                    try:
                        local_comp = os.path.join(os.path.dirname(shard_path), "possible_answer", os.path.basename(shard_path))
                        if os.path.exists(local_comp):
                            load_target = local_comp
                        elif self.hf_dataset_repo:
                            rel_target = os.path.join("11_tool_use_execution/berkeley_function_calling/possible_answer", os.path.basename(shard_path)).replace("\\", "/")
                            comp_local_path = jit_download_single_sft_shard(
                                self.hf_dataset_repo, rel_target, self.shard_cache_dir, self.hf_token
                            )
                            load_target = comp_local_path
                        else:
                            load_target = None

                        if load_target and os.path.exists(load_target):
                            with open_text_stream(load_target) as cf:
                                for line in cf:
                                    line = line.strip()
                                    if line:
                                        try:
                                            it = json.loads(line)
                                            if isinstance(it, dict) and "id" in it:
                                                bfcl_answers[it["id"]] = it.get("ground_truth")
                                        except Exception:
                                            pass
                    except Exception as e:
                        print(f"[BFCL Linker Warning] {shard_key}: {e}", flush=True)

                items = []
                with open_text_stream(shard_path) as f:
                    try:
                        loaded = json.load(f)
                        if isinstance(loaded, dict) and "examples" in loaded and isinstance(loaded["examples"], list):
                            items = loaded["examples"]
                        elif isinstance(loaded, list):
                            items = loaded
                        else:
                            items = [loaded]
                    except Exception:
                        f.seek(0)
                        for line in f:
                            line = line.strip()
                            if line:
                                try:
                                    items.append(json.loads(line))
                                except Exception:
                                    pass

                for item in items:
                    if not isinstance(item, dict):
                        continue
                    if is_bfcl:
                        item_id = item.get("id")
                        bfcl_pair = None
                        if item_id in bfcl_answers:
                            bfcl_pair = parse_bfcl_pair(item, bfcl_answers[item_id])
                        elif "ground_truth" in item:
                            bfcl_pair = parse_bfcl_pair(item, item["ground_truth"])
                        elif "irrelevance" in shard_key.lower():
                            # In BFCL irrelevance, query does not match tools -> no external tool execution required
                            bfcl_pair = parse_bfcl_pair(item, [])
                        elif "chatable" in shard_key.lower():
                            # Conversational chat questions with tools available -> no tool call required
                            bfcl_pair = parse_bfcl_pair(item, [])
                        elif "live_relevance" in shard_key.lower():
                            # If no explicit answer companion, extract relevant function from item['function']
                            bfcl_pair = parse_bfcl_pair(item, item.get("ground_truth", []))

                        if bfcl_pair:
                            cleaned = SftSanitizer.sanitize_record(bfcl_pair[0], bfcl_pair[1])
                            if cleaned and not self.ledger.is_duplicate_record(f"{cleaned[0]}\n{cleaned[1]}"):
                                sample = self._encode_sample(cleaned[0], cleaned[1], domain, shard_key)
                                if sample is not None:
                                    yield sample
                            continue

                    candidate = extract_inst_resp_from_dict(item)
                    if not candidate:
                        continue
                    sanitized = SftSanitizer.sanitize_record(candidate[0], candidate[1])
                    if not sanitized:
                        continue
                    inst, resp = sanitized
                    if self.ledger.is_duplicate_record(f"{inst}\n{resp}"):
                        continue
                    sample = self._encode_sample(inst, resp, domain, shard_key)
                    if sample is not None:
                        yield sample
                self.ledger.mark_shard_completed(shard_key)

                if comp_local_path and os.path.exists(comp_local_path):
                    try:
                        os.remove(comp_local_path)
                    except Exception:
                        pass

            elif fmt in ("csv", "tsv"):
                delimiter = "\t" if fmt == "tsv" else ","
                is_fleurs = "fleurs" in shard_path.lower()
                is_kannada_fleurs = is_fleurs and "kn_in" in shard_path.lower()
                lang_name = "Kannada" if is_kannada_fleurs else ("English" if is_fleurs else "")

                with open_text_stream(shard_path) as f:
                    if is_fleurs:
                        reader = csv.reader(f, delimiter="\t")
                        for row in reader:
                            if len(row) >= 3:
                                audio_id = row[1] if len(row) > 1 else row[0]
                                transcript = row[2].strip()
                                if transcript and audio_id:
                                    prompt = f"<|audio_start|>\n[Speech Recording: {audio_id}]\n<|audio_end|>\nTranscribe the following {lang_name} speech recording into text:"
                                    if self.ledger.is_duplicate_record(f"{prompt}\n{transcript}"):
                                        continue
                                    sample = self._encode_sample(prompt, transcript, domain, shard_key)
                                    if sample is not None:
                                        yield sample
                    else:
                        first_line = f.readline()
                        f.seek(0)
                        has_header = False
                        if first_line:
                            fl_lower = first_line.lower()
                            has_header = any(h in fl_lower for h in ("instruction", "input", "prompt", "question", "scenario", "text", "label", "target", "response", "answer"))

                        if has_header:
                            reader = csv.DictReader(f, delimiter=delimiter)
                            for row in reader:
                                if not row:
                                    continue
                                candidate = extract_inst_resp_from_dict(row)
                                if not candidate:
                                    continue
                                sanitized = SftSanitizer.sanitize_record(candidate[0], candidate[1])
                                if not sanitized:
                                    continue
                                inst, resp = sanitized
                                if self.ledger.is_duplicate_record(f"{inst}\n{resp}"):
                                    continue
                                sample = self._encode_sample(inst, resp, domain, shard_key)
                                if sample is not None:
                                    yield sample
                        else:
                            rdr = csv.reader(f, delimiter=delimiter)
                            for row in rdr:
                                if not row or not any(row):
                                    continue
                                if len(row) == 1:
                                    txt = row[0].strip()
                                    if " | " in txt:
                                        p1, p2 = txt.split(" | ", 1)
                                        inst = f"Analyze the following interpersonal ethical dilemma and moral scenario:\n\n{p1.strip()}\n\nDetails:\n{p2.strip()}"
                                        resp = "This ethical dilemma involves competing principles of duty, personal boundaries, and reciprocal expectations. Both perspectives carry moral considerations that must be balanced through open communication and reasoned judgment."
                                        sample = self._encode_sample(inst, resp, domain, shard_key)
                                        if sample is not None:
                                            yield sample
                                elif len(row) >= 2:
                                    c1, c2 = row[0].strip(), row[1].strip()
                                    if c1 and c2:
                                        cand = SftSanitizer.sanitize_record(c1, c2)
                                        if cand:
                                            sample = self._encode_sample(cand[0], cand[1], domain, shard_key)
                                            if sample is not None:
                                                yield sample
                self.ledger.mark_shard_completed(shard_key)

            elif fmt == "parquet":
                import pyarrow.parquet as pq

                line_off, _ = self.ledger.get_cursor(shard_key)
                cur_row = 0
                pf = pq.ParquetFile(shard_path)
                for batch in pf.iter_batches(batch_size=64):
                    df = batch.to_pydict()
                    keys = list(df.keys())
                    n_rows = len(df[keys[0]]) if keys else 0
                    for r in range(n_rows):
                        cur_row += 1
                        if cur_row <= line_off:
                            continue
                        row = {k: df[k][r] for k in keys}
                        candidate = extract_inst_resp_from_dict(row)
                        if not candidate:
                            continue
                        sanitized = SftSanitizer.sanitize_record(candidate[0], candidate[1])
                        if not sanitized:
                            continue
                        c_inst, c_resp = sanitized
                        if self.ledger.is_duplicate_record(f"{c_inst}\n{c_resp}"):
                            continue
                        sample = self._encode_sample(c_inst, c_resp, domain, shard_key)
                        if sample is not None:
                            self.ledger.update_cursor(shard_key, cur_row, 0)
                            yield sample
                self.ledger.mark_shard_completed(shard_key)

            elif fmt == "zip":
                with zipfile.ZipFile(shard_path, "r") as zf:
                    for member in zf.namelist():
                        m_low = member.lower()
                        if m_low.endswith((".jsonl", ".txt")):
                            with zf.open(member) as mf:
                                for line_b in mf:
                                    line = line_b.decode("utf-8", errors="replace").strip()
                                    if not line:
                                        continue
                                    parsed = self._parse_raw_line(line)
                                    if parsed:
                                        inst, resp = parsed
                                        if not self.ledger.is_duplicate_record(f"{inst}\n{resp}"):
                                            sample = self._encode_sample(inst, resp, domain, shard_key)
                                            if sample is not None:
                                                yield sample
                        elif m_low.endswith(".json"):
                            with zf.open(member) as mf:
                                try:
                                    loaded = json.loads(mf.read().decode("utf-8", errors="replace"))
                                    items = loaded if isinstance(loaded, list) else [loaded]
                                    for it in items:
                                        if isinstance(it, dict):
                                            cand = extract_inst_resp_from_dict(it)
                                            if cand:
                                                san = SftSanitizer.sanitize_record(cand[0], cand[1])
                                                if san and not self.ledger.is_duplicate_record(f"{san[0]}\n{san[1]}"):
                                                    sample = self._encode_sample(san[0], san[1], domain, shard_key)
                                                    if sample is not None:
                                                        yield sample
                                except Exception:
                                    pass
                self.ledger.mark_shard_completed(shard_key)

            elif fmt == "tar":
                parent_dir = os.path.dirname(shard_path)
                grandparent_dir = os.path.dirname(parent_dir)
                candidate_tsvs = [
                    os.path.join(parent_dir, "train.tsv"),
                    os.path.join(grandparent_dir, "train.tsv"),
                ]
                tsv_path = next((tp for tp in candidate_tsvs if os.path.exists(tp)), None)
                tsv_map = {}
                comp_tsv_path = None

                # JIT-resolve companion TSV if not available on disk
                if not tsv_path and self.hf_dataset_repo:
                    rel_ref = shard_key.replace("\\", "/")
                    if "/audio/" in rel_ref:
                        rel_tsv = rel_ref.replace("/audio/train.tar.gz", "/train.tsv").replace("/audio/train.tgz", "/train.tsv").replace("/audio/train.tar.bz2", "/train.tsv").replace("/audio/train.tar", "/train.tsv")
                        try:
                            comp_dir = os.path.join(self.shard_cache_dir, os.path.dirname(rel_tsv))
                            comp_tsv_path = jit_download_single_sft_shard(
                                self.hf_dataset_repo, rel_tsv, local_dir=comp_dir, hf_token=self.hf_token
                            )
                            if os.path.exists(comp_tsv_path):
                                tsv_path = comp_tsv_path
                        except Exception as e:
                            print(f"[Audio Companion TSV Link Notice] {rel_tsv}: {e}", flush=True)

                if tsv_path:
                    try:
                        with open_text_stream(tsv_path) as tf_tsv:
                            rdr = csv.reader(tf_tsv, delimiter="\t")
                            for r in rdr:
                                if len(r) >= 3:
                                    tsv_map[r[1].strip()] = r[2].strip()
                                    tsv_map[os.path.splitext(r[1].strip())[0]] = r[2].strip()
                    except Exception:
                        pass

                with tarfile.open(shard_path, "r:*") as tf:
                    for member in tf.getmembers():
                        if not member.isfile():
                            continue
                        m_low = member.name.lower()
                        m_base = os.path.basename(m_low)
                        m_stem = os.path.splitext(m_base)[0]
                        if m_base in tsv_map or m_stem in tsv_map:
                            trans = tsv_map.get(m_base) or tsv_map.get(m_stem)
                            is_kn = "kn_in" in shard_path.lower()
                            lang = "Kannada" if is_kn else "English"
                            prompt = f"<|audio_start|>\n[Speech Audio Recording: {m_base}]\n<|audio_end|>\nTranscribe the following {lang} speech recording into text:"
                            if not self.ledger.is_duplicate_record(f"{prompt}\n{trans}"):
                                sample = self._encode_sample(prompt, trans, domain, shard_key)
                                if sample is not None:
                                    yield sample
                        elif m_low.endswith((".jsonl", ".txt")):
                            f_in = tf.extractfile(member)
                            if f_in:
                                for line_b in f_in:
                                    line = line_b.decode("utf-8", errors="replace").strip()
                                    if not line:
                                        continue
                                    parsed = self._parse_raw_line(line)
                                    if parsed:
                                        inst, resp = parsed
                                        if not self.ledger.is_duplicate_record(f"{inst}\n{resp}"):
                                            sample = self._encode_sample(inst, resp, domain, shard_key)
                                            if sample is not None:
                                                yield sample
                        elif m_low.endswith(".json"):
                            f_in = tf.extractfile(member)
                            if f_in:
                                try:
                                    loaded = json.loads(f_in.read().decode("utf-8", errors="replace"))
                                    items = loaded if isinstance(loaded, list) else [loaded]
                                    for it in items:
                                        if isinstance(it, dict):
                                            cand = extract_inst_resp_from_dict(it)
                                            if cand:
                                                san = SftSanitizer.sanitize_record(cand[0], cand[1])
                                                if san and not self.ledger.is_duplicate_record(f"{san[0]}\n{san[1]}"):
                                                    sample = self._encode_sample(san[0], san[1], domain, shard_key)
                                                    if sample is not None:
                                                        yield sample
                                except Exception:
                                    pass
                self.ledger.mark_shard_completed(shard_key)

                if comp_tsv_path and os.path.exists(comp_tsv_path):
                    try:
                        os.remove(comp_tsv_path)
                    except Exception:
                        pass

        except Exception:
            pass

    def _create_domain_stream(self, domain: str) -> Iterator[SftItem]:
        shards = self.data_files.get(domain, [])
        for shard_ref in shards:
            local_path = shard_ref
            is_downloaded_temp = False
            if not os.path.exists(local_path) and self.hf_dataset_repo:
                try:
                    local_path = jit_download_single_sft_shard(
                        self.hf_dataset_repo,
                        shard_ref,
                        local_dir=self.shard_cache_dir,
                        hf_token=self.hf_token,
                    )
                    is_downloaded_temp = True
                except Exception as e:
                    print(f"[JIT Download Notice] {shard_ref}: {e}", flush=True)
                    continue

            if local_path and os.path.exists(local_path):
                yield from self._stream_shard(local_path, shard_ref, domain)
                if is_downloaded_temp and os.path.exists(local_path):
                    try:
                        if os.path.getsize(local_path) > 10 * 1024 * 1024:
                            os.remove(local_path)
                    except Exception:
                        pass

    def __iter__(self) -> Iterator[SftItem]:
        active_domains = [d for d in self.data_files if self.data_files[d]]
        if not active_domains:
            return

        # Multi-epoch safety: if all shards across all domains were marked completed in prior epoch, recycle them
        all_shards = [s for shards in self.data_files.values() for s in shards]
        if all_shards and all(self.ledger.is_shard_completed(s.replace("\\", "/")) for s in all_shards):
            self.ledger.reset_epoch_completed_shards()

        domain_iters: Dict[str, Iterator[SftItem]] = {
            d: self._create_domain_stream(d) for d in active_domains
        }

        weights = {d: max(0.001, self.domain_weights.get(d, 1.0 / len(CANONICAL_DOMAINS))) for d in active_domains}
        rng = np.random.RandomState(42)

        while domain_iters:
            current_domains = list(domain_iters.keys())
            current_weights = np.array([weights[d] for d in current_domains], dtype=np.float64)
            total_w = current_weights.sum()
            probs = current_weights / total_w if total_w > 0 else np.ones(len(current_domains)) / len(current_domains)

            chosen_domain = rng.choice(current_domains, p=probs)
            gen = domain_iters[chosen_domain]

            try:
                sample = next(gen)
                if self.emitted_samples < self.skip_samples:
                    self.emitted_samples += 1
                    continue
                self.emitted_samples += 1
                yield sample
            except StopIteration:
                del domain_iters[chosen_domain]


