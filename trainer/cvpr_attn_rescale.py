"""
CVPR Attention Rescaling — Monkey-Patch Implementation.
Supports Qwen2.5-VL and Qwen3-VL model families.
"""

import json
import math
import os
import numpy as np
from tqdm import tqdm
from tabulate import tabulate

import types
import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoProcessor
from mathruler.grader import grade_answer, extract_boxed_content
from .model_utils import (
    detect_model_type, get_model_class, get_modeling_module,
    get_rope_fn, get_attention_class_name, has_qk_norm,
)


def batched(lst, batch_size):
    for i in range(0, len(lst), batch_size):
        yield lst[i:i + batch_size]


def evaluate_math(predicts, gts):
    scores = []
    for pred, gt in zip(predicts, gts):
        pred_ans = extract_boxed_content(pred)
        if isinstance(gt, list):
            r = any(grade_answer(pred_ans, g) for g in gt)
        else:
            r = grade_answer(pred_ans, gt)
        scores.append(r)
    return scores


# ── Per-sample visual token range detection ───────────────────────


def _load_completed_set(save_path):
    completed = set()
    if not os.path.exists(save_path):
        return completed
    with open(save_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                completed.add(record.get("question", ""))
            except json.JSONDecodeError:
                continue
    return completed


def find_vis_ranges(input_ids, processor):
    vision_start_id = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    vision_end_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    ranges = []
    for i in range(input_ids.shape[0]):
        ids = input_ids[i]
        vs = (ids == vision_start_id).nonzero(as_tuple=True)[0]
        ve = (ids == vision_end_id).nonzero(as_tuple=True)[0]
        if len(vs) > 0 and len(ve) > 0:
            ranges.append((vs[-1].item() + 1, ve[-1].item()))
        else:
            ranges.append((0, 0))
    return ranges


# ── CVPR Attention Patch ──────────────────────────────────────────

_PATCHED_STATE = {
    "vis_ranges": [],
    "hyperparams": {},
    "originals": {},
    "patched_modules": [],
}


def _make_cvpr_forward_qwen25(layer_idx):
    """CVPR forward for Qwen2.5-VL Attention (uses apply_multimodal_rotary_pos_emb)."""

    def cvpr_forward(self, hidden_states, attention_mask=None, position_ids=None,
                     past_key_values=None, output_attentions=False, use_cache=False,
                     cache_position=None, position_embeddings=None, **kwargs):
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb
        query_states, key_states = apply_multimodal_rotary_pos_emb(
            query_states, key_states, cos, sin, self.rope_scaling["mrope_section"]
        )

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import eager_attention_forward
        attn_output, attn_weights = eager_attention_forward(
            self, query_states, key_states, value_states, attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling, **kwargs,
        )

        # ── CVPR Intervention ──────────────────────────────────────
        attn_output = _apply_cvpr_scaling(attn_output, attn_weights, bsz, q_len, layer_idx)

        attn_output = attn_output.reshape(bsz, q_len, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    return cvpr_forward


def _make_cvpr_forward_qwen3(layer_idx):
    """CVPR forward for Qwen3-VL TextAttention (uses apply_rotary_pos_emb, q_norm/k_norm)."""

    def cvpr_forward(self, hidden_states, position_embeddings, attention_mask=None,
                     past_key_values=None, cache_position=None, **kwargs):
        bsz, q_len, _ = hidden_states.size()
        input_shape = (bsz, q_len)
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        from transformers.models.qwen3_vl.modeling_qwen3_vl import eager_attention_forward
        attn_output, attn_weights = eager_attention_forward(
            self, query_states, key_states, value_states, attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling, **kwargs,
        )

        # ── CVPR Intervention ──────────────────────────────────────
        attn_output = _apply_cvpr_scaling(attn_output, attn_weights, bsz, q_len, layer_idx)

        attn_output = attn_output.reshape(bsz, q_len, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    return cvpr_forward


def _apply_cvpr_scaling(attn_output, attn_weights, B, q_len, layer_idx):
    """Apply CVPR attention rescaling (shared by both model types)."""
    if attn_weights is None:
        return attn_output
    B_h, H_qw, q_len_a, kv_len = attn_weights.shape

    hp = _PATCHED_STATE["hyperparams"]
    LAYER_PERCEPT = hp.get("LAYER_PERCEPT", 7)
    LAYER_REASON = hp.get("LAYER_REASON", 3)
    THRE_PERCEPT = hp.get("THRE_PERCEPT", 0.22)
    THRE_REASON = hp.get("THRE_REASON", 0.01)
    ALPHA_PERCEPT = hp.get("ALPHA_PERCEPT", 1.16)
    ALPHA_REASON = hp.get("ALPHA_REASON", 1.3)

    final_scaling = torch.ones(B, H_qw, q_len_a, device=attn_output.device, dtype=attn_output.dtype)
    vis_ranges = _PATCHED_STATE["vis_ranges"]

    for b in range(B):
        if b >= len(vis_ranges):
            continue
        vis_start, vis_end = vis_ranges[b]
        if vis_end <= vis_start:
            continue
        actual_ve = min(vis_end, kv_len)
        if actual_ve <= vis_start:
            continue

        vis_attn = attn_weights[b, :, :, vis_start:actual_ve]
        vis_sum = vis_attn.sum(dim=-1)
        total_sum = attn_weights[b, :, :, :].sum(dim=-1)
        vis_ratio = vis_sum / (total_sum + 1e-8)

        if layer_idx < LAYER_PERCEPT:
            mask = vis_ratio > THRE_PERCEPT
            final_scaling[b] = torch.where(
                mask, torch.full_like(final_scaling[b], ALPHA_PERCEPT), final_scaling[b]
            )

        if layer_idx > LAYER_REASON:
            mask = vis_ratio < THRE_REASON
            final_scaling[b] = torch.where(
                mask, torch.full_like(final_scaling[b], ALPHA_REASON), final_scaling[b]
            )

    attn_output = attn_output * final_scaling.permute(0, 2, 1).unsqueeze(-1)
    return attn_output


def _make_cvpr_forward(layer_idx, model_type):
    if model_type == "qwen3_vl":
        return _make_cvpr_forward_qwen3(layer_idx)
    return _make_cvpr_forward_qwen25(layer_idx)


def patch_attention_modules(model, vis_ranges, hyperparams, model_type="qwen2_5_vl"):
    _PATCHED_STATE["vis_ranges"] = vis_ranges
    _PATCHED_STATE["hyperparams"] = hyperparams
    _PATCHED_STATE["originals"] = {}
    _PATCHED_STATE["patched_modules"] = []

    target_cls_name = get_attention_class_name(model_type)

    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Module):
            continue
        clsname = mod.__class__.__name__
        if clsname != target_cls_name:
            continue
        if 'visual' in name:
            continue

        layer_idx = getattr(mod, 'layer_idx', None)
        if layer_idx is None:
            parts = name.split(".")
            for i, p in enumerate(parts):
                if p == "layers" and i + 1 < len(parts):
                    try:
                        layer_idx = int(parts[i + 1])
                    except ValueError:
                        pass
                    break
        if layer_idx is None:
            continue

        _PATCHED_STATE["originals"][layer_idx] = mod.forward
        mod.forward = types.MethodType(_make_cvpr_forward(layer_idx, model_type), mod)
        _PATCHED_STATE["patched_modules"].append((mod, layer_idx))


def unpatch_attention_modules():
    for mod, layer_idx in _PATCHED_STATE["patched_modules"]:
        if layer_idx in _PATCHED_STATE["originals"]:
            mod.forward = _PATCHED_STATE["originals"][layer_idx]
    _PATCHED_STATE["patched_modules"] = []
    _PATCHED_STATE["originals"] = {}


# ── Prompt builders ─────────────────────────────────────────────────

def build_messages(item):
    question = item["prompt"]
    image = item.get("image")
    msgs = [{"role": "user", "content": []}]
    if image is not None:
        msgs[0]["content"].append({
            "type": "image",
            "image": image,
            "min_pixels": 512 * 512,
            "max_pixels": 512 * 512,
        })
    msgs[0]["content"].append({"type": "text", "text": question})
    return msgs



# ── Batched generation ────────────────────────────────────────────

def batched_generate(model, processor, messages_list, max_tokens, temperature, top_p):
    if not messages_list:
        return []
    texts = []
    images = []
    for msgs in messages_list:
        texts.append(processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        ))
        img = None
        for msg in msgs:
            for c in msg.get("content", []):
                if isinstance(c, dict) and c.get("type") == "image":
                    img = c["image"]
                    break
        images.append(img)

    has_images = any(img is not None for img in images)
    if has_images:
        inputs = processor(text=texts, images=images, return_tensors="pt", padding=True)
    else:
        inputs = processor(text=texts, return_tensors="pt", padding=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        gen = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=processor.tokenizer.eos_token_id,
            eos_token_id=processor.tokenizer.eos_token_id,
        )
    return processor.batch_decode(
        gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )


# ── Trainer ────────────────────────────────────────────────────────

class CVPRTrainer:
    """Standalone CVPR attention rescaling — monkey-patches attention forward()."""

    def __init__(self, config, dataset, model_type=None):
        self.config = config
        self.dataset = dataset
        self.model_type = model_type or detect_model_type(config.vllm.reasoning_model)

        model_path = config.vllm.reasoning_model
        self.processor = AutoProcessor.from_pretrained(
            model_path, min_pixels=512 * 512, max_pixels=512 * 512
        )
        self.processor.tokenizer.padding_side = "left"

        ModelClass = get_model_class(self.model_type)
        self.model = ModelClass.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            attn_implementation="eager",
            trust_remote_code=True,
        )
        self.model.eval()

        self.max_tokens = getattr(config.vllm, "max_response_tokens", 2048)
        self.temp = getattr(config.vllm, "temperature", 0.9)
        self.top_p = getattr(config.vllm, "top_p", 0.9)

        hp = getattr(config, "cvpr_params", {}) or {}
        self.hyperparams = {
            "LAYER_REASON": hp.get("LAYER_REASON", 3),
            "THRE_REASON": hp.get("THRE_REASON", 0.01),
            "ALPHA_REASON": hp.get("ALPHA_REASON", 1.3),
            "LAYER_PERCEPT": hp.get("LAYER_PERCEPT", 7),
            "THRE_PERCEPT": hp.get("THRE_PERCEPT", 0.22),
            "ALPHA_PERCEPT": hp.get("ALPHA_PERCEPT", 1.16),
        }

        self.save_path = os.path.join("Run", config.task, config.experiment_name, "predictions.jsonl")
        self.completed_set = _load_completed_set(self.save_path)
        if self.completed_set:
            print(f"[R{self.config.rank}] Found {len(self.completed_set)} already completed samples, will skip", flush=True)
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)

    def _batch_inputs(self, msgs_list):
        texts = []
        images = []
        for msgs in msgs_list:
            texts.append(self.processor.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            ))
            img = None
            for msg in msgs:
                for c in msg.get("content", []):
                    if isinstance(c, dict) and c.get("type") == "image":
                        img = c["image"]
                        break
            images.append(img)

        has_images = any(img is not None for img in images)
        if has_images:
            inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True)
        else:
            inputs = self.processor(text=texts, return_tensors="pt", padding=True)
        return {k: v.to(self.model.device) for k, v in inputs.items()}

    def forward_batch(self, chunk):
        gts = [x["answer"] for x in chunk]
        msgs_list = [build_messages(item) for item in chunk]

        # CVPR attention rescaling
        inputs = self._batch_inputs(msgs_list)
        vis_ranges = find_vis_ranges(inputs["input_ids"], self.processor)

        patch_attention_modules(self.model, vis_ranges, self.hyperparams, self.model_type)

        try:
            with torch.no_grad():
                gen = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_tokens,
                    do_sample=False,
                    temperature=self.temp,
                    top_p=self.top_p,
                    pad_token_id=self.processor.tokenizer.eos_token_id,
                    eos_token_id=self.processor.tokenizer.eos_token_id,
                )
        finally:
            unpatch_attention_modules()

        cvpr_responses = self.processor.batch_decode(
            gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )

        cvpr_scores = evaluate_math(cvpr_responses, gts)

        with open(self.save_path, "a") as f:
            for i, item in enumerate(chunk):
                record = {
                    "question": item["prompt"],
                    "ground_truth": item["answer"],
                    "cvpr_response": cvpr_responses[i] if i < len(cvpr_responses) else "",
                    "cvpr_correct": bool(cvpr_scores[i]) if i < len(cvpr_scores) else False,
                }
                f.write(json.dumps(record) + "\n")

        score_cvpr = np.mean(cvpr_scores)
        return {"score_cvpr": score_cvpr, "hyperparams": str(self.hyperparams)}

    def fit(self):

        bs = getattr(self.config.vllm, "inference_bs", 1)

        remaining = [item for item in self.dataset if item["prompt"] not in self.completed_set]
        skipped = len(self.dataset) - len(remaining)
        if skipped > 0:
            print(f"[R{self.config.rank}] Skipping {skipped}/{len(self.dataset)} already completed samples", flush=True)
        num_batches = math.ceil(len(remaining) / bs)
        agg = {}
        pbar = tqdm(total=num_batches, desc=f"CVPR-patch R{self.config.rank}", position=0)

        for chunk in batched(remaining, bs):
            res = self.forward_batch(chunk)
            for k, v in res.items():
                agg.setdefault(k, []).append(v)
            pbar.update(1)
        pbar.close()

        info = {"dataset": self.config.dataset.dataset_type,
                "model": self.config.vllm.reasoning_model}
        for k in agg:
            if isinstance(agg[k][0], (int, float, np.floating, np.integer)):
                info[k] = round(np.mean(agg[k]), 6)
            else:
                info[k] = agg[k][0]
        print(tabulate([[k, v] for k, v in info.items()],
                    headers=["Experiment Result", "Value"], tablefmt="grid"))
        return info
