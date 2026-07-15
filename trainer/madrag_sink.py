"""
Sharp Attention Mixing (SAM): MAD-RAG with temperature-sharpened Q_I attention.

Core idea:
  MAD-RAG mixes Q_I's attention into Q_C's attention using a fixed α=0.5.
  But Q_I's attention to visual tokens is often diffuse (spread across many
  tokens), making it a poor guide. SAM sharpens Q_I's softmax with a lower
  temperature T < 1, so Q_I focuses on the most relevant visual regions.

  Sharpened Q_I attention → cleaner signal for Q_C → better accuracy.

Algorithm:
  1. Build dual inputs [I, Q_I, Caption, Q_C] (same as MAD-RAG)
  2. Compute Q_I → I attention with temperature T_SHARP < 1.0 (sharper)
  3. Mix sharpened Q_I → I into Q_C → I as usual
  4. No extra forward pass needed — pure attention-side change
"""

import json
import math
import os
import types
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoProcessor
from TTA.trainer.model_utils import MODEL_REGISTRY, detect_model_type, get_model_class
from mathruler.grader import grade_answer, extract_boxed_content
from TTA.trainer.mad_rag_cap import (
    _MADRAG_STATE, find_vis_ranges, batched, evaluate_math, MADRagCapTrainer
)


# ═══════════════════════════════════════════════════════════════════
#  SAM Attention Mixing (sharpened Q_I before mixing into Q_C)
# ═══════════════════════════════════════════════════════════════════

def _apply_sam_to_batch(attn_weights, value_states_expanded, bsz, q_len, layer_idx,
                         query_states, key_states, value_states, self_module):
    """SAM attention mixing: MAD-RAG with sharpened Q_I attention."""
    hp = _MADRAG_STATE["hyperparams"]
    ALPHA_MIX = hp.get("ALPHA_MIX", 0.5)
    T_SHARP = hp.get("T_SHARP", 0.5)  # temperature for Q_I sharpening (< 1 = sharper)
    ENABLED_LAYERS_START = hp.get("ENABLED_LAYERS_START", 0)
    ENABLED_LAYERS_END = hp.get("ENABLED_LAYERS_END", 36)

    vis_ranges = _MADRAG_STATE["vis_ranges"]
    token_groups = _MADRAG_STATE["token_groups"]
    kv_len = value_states_expanded.shape[2]

    def _output(aw):
        aw = nn.functional.softmax(aw, dim=-1, dtype=torch.float32).to(query_states.dtype)
        aw = nn.functional.dropout(
            aw, p=0.0 if not self_module.training else self_module.attention_dropout,
            training=self_module.training)
        ao = torch.matmul(aw, value_states_expanded)
        ao = ao.transpose(1, 2).contiguous()
        ao = ao.reshape(bsz, q_len, -1).contiguous()
        ao = self_module.o_proj(ao)
        return ao, aw

    if not (ENABLED_LAYERS_START <= layer_idx < ENABLED_LAYERS_END):
        return _output(attn_weights)

    is_prefill = (q_len > 1)

    if is_prefill:
        for b in range(bsz):
            if b >= len(vis_ranges) or b >= len(token_groups):
                continue
            vis_start, vis_end = vis_ranges[b]
            if vis_end <= vis_start:
                continue
            actual_ve = min(vis_end, kv_len)
            if actual_ve <= vis_start:
                continue
            n_vis = actual_ve - vis_start

            groups = token_groups[b]
            qi_s, qi_e = max(0, groups["q_i"][0]), min(q_len, groups["q_i"][1])
            qc_s, qc_e = max(0, groups["q_c"][0]), min(q_len, groups["q_c"][1])

            # ── Q_I → I: sharpened attention ──
            qi_vis_avg = None
            if qi_e > qi_s and n_vis > 0:
                # Sharpened softmax: lower temperature = more focused
                qi_vis_sharp = nn.functional.softmax(
                    attn_weights[b, :, qi_s:qi_e, vis_start:actual_ve].float() / T_SHARP,
                    dim=-1)
                qi_vis_avg = qi_vis_sharp.mean(dim=1)  # [H, N_V]

            # ── Q_C → I: attention mixing (MAD-RAG formula) ──
            if qc_e > qc_s and n_vis > 0 and qi_vis_avg is not None:
                qc_vis_prob = nn.functional.softmax(
                    attn_weights[b, :, qc_s:qc_e, vis_start:actual_ve].float(), dim=-1)
                qi_vis_prob = nn.functional.softmax(
                    qi_vis_avg.unsqueeze(1), dim=-1).float()

                mixed_prob = ALPHA_MIX * qi_vis_prob + (1 - ALPHA_MIX) * qc_vis_prob

                qc_vis_log = nn.functional.log_softmax(
                    attn_weights[b, :, qc_s:qc_e, vis_start:actual_ve].float(), dim=-1)
                mixed_log = torch.log(mixed_prob.clamp(min=1e-8))
                attn_weights[b, :, qc_s:qc_e, vis_start:actual_ve] += (mixed_log - qc_vis_log)

        return _output(attn_weights)
    else:
        return _output(attn_weights)


# ═══════════════════════════════════════════════════════════════════
#  Forward function factories (call _apply_sam_to_batch)
# ═══════════════════════════════════════════════════════════════════

def _make_sam_forward(layer_idx, model_type):
    if "qwen2_5" in model_type:
        return _make_sam_forward_qwen25(layer_idx)
    elif "qwen3" in model_type:
        return _make_sam_forward_qwen3(layer_idx)
    raise ValueError(f"Unsupported model type: {model_type}")


def _make_sam_forward_qwen3(layer_idx):
    def sam_forward(self, hidden_states, position_embeddings, attention_mask=None,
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
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.layer_idx, cache_kwargs)
        from transformers.models.qwen3_vl.modeling_qwen3_vl import repeat_kv
        key_states_expanded = repeat_kv(key_states, self.num_key_value_groups)
        value_states_expanded = repeat_kv(value_states, self.num_key_value_groups)
        kv_len = key_states_expanded.shape[2]
        attn_weights = torch.matmul(query_states, key_states_expanded.transpose(2, 3)) * self.scaling
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, :kv_len]
            attn_weights = attn_weights + causal_mask
        return _apply_sam_to_batch(
            attn_weights, value_states_expanded, bsz, q_len, layer_idx,
            query_states, key_states, value_states, self)
    return sam_forward


def _make_sam_forward_qwen25(layer_idx):
    def sam_forward(self, hidden_states, attention_mask=None, position_ids=None,
                     past_key_values=None, output_attentions=False, use_cache=False,
                     cache_position=None, position_embeddings=None, **kwargs):
        bsz, q_len, _ = hidden_states.size()
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)
        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        cos, sin = position_embeddings
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb
        query_states, key_states = apply_multimodal_rotary_pos_emb(
            query_states, key_states, cos, sin, self.rope_scaling["mrope_section"])
        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.layer_idx, cache_kwargs)
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import repeat_kv
        key_states_expanded = repeat_kv(key_states, self.num_key_value_groups)
        value_states_expanded = repeat_kv(value_states, self.num_key_value_groups)
        kv_len = key_states_expanded.shape[2]
        attn_weights = torch.matmul(query_states, key_states_expanded.transpose(2, 3)) * self.scaling
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, :kv_len]
            attn_weights = attn_weights + causal_mask
        return _apply_sam_to_batch(
            attn_weights, value_states_expanded, bsz, q_len, layer_idx,
            query_states, key_states, value_states, self)
    return sam_forward


# ═══════════════════════════════════════════════════════════════════
#  SAM Trainer (sharpened attention version)
# ═══════════════════════════════════════════════════════════════════

class MADRagSinkTrainer(MADRagCapTrainer):
    """Sharp Attention Mixing: MAD-RAG dual-question + temperature-sharpened Q_I.

    Pipeline (simpler than v1 — no sink extraction needed):
      1. vLLM batch-generates captions (same as MAD-RAG)
      2. For each batch:
         a. Build dual inputs [I, Q_I, Caption, Q_C]
         b. Patch attention with SAM (sharpened Q_I → I)
         c. Generate with HF model
         d. Unpatch attention
    """

    def __init__(self, config, dataset, model_type=None):
        super().__init__(config, dataset, model_type)
        hp = getattr(config, "madrag_params", {}) or {}
        self.hyperparams["T_SHARP"] = hp.get("T_SHARP", 0.5)
        print(f"[R{self.config.rank}] SAM: T_SHARP={self.hyperparams['T_SHARP']}, "
              f"ALPHA_MIX={self.hyperparams.get('ALPHA_MIX', 0.5)}", flush=True)

    # ── SAM Attention Patching ──────────────────────────────────

    def _patch_sam_attention(self):
        """Patch all text attention layers with SAM forward functions."""
        model = self._hf_model
        model_type = self.model_type
        attn_cls = MODEL_REGISTRY[model_type]["attention_class"]

        _MADRAG_STATE["patched_modules"] = []
        _MADRAG_STATE["originals"] = {}

        for name, mod in model.named_modules():
            clsname = mod.__class__.__name__
            if 'Attention' not in clsname or attn_cls not in clsname:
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
            _MADRAG_STATE["originals"][layer_idx] = mod.forward
            new_forward = _make_sam_forward(layer_idx, model_type)
            mod.forward = types.MethodType(new_forward, mod)
            _MADRAG_STATE["patched_modules"].append((mod, layer_idx))

        n = len(_MADRAG_STATE["patched_modules"])
        if n > 0:
            print(f"[R{self.config.rank}] SAM: Patched {n} layers", flush=True)

    def _unpatch_sam_attention(self):
        """Restore original attention forward functions."""
        for mod, layer_idx in _MADRAG_STATE["patched_modules"]:
            orig = _MADRAG_STATE["originals"].get(layer_idx)
            if orig:
                mod.forward = orig
        _MADRAG_STATE["patched_modules"] = []
        _MADRAG_STATE["originals"] = {}

    # ── Forward / Fit ───────────────────────────────────────────

    def forward_batch(self, batch_items, batch_captions):
        """Build dual inputs, patch, generate, unpatch (no sink extraction)."""
        inputs, vis_ranges, token_groups = self._build_dual_inputs(batch_items, batch_captions)

        # Patch with SAM and set state
        self._patch_sam_attention()
        _MADRAG_STATE["vis_ranges"] = vis_ranges
        _MADRAG_STATE["token_groups"] = token_groups
        _MADRAG_STATE["hyperparams"] = self.hyperparams

        # Generate
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")
        pixel_values = inputs.get("pixel_values")
        image_grid_thw = inputs.get("image_grid_thw")

        generate_kwargs = {}
        if pixel_values is not None:
            generate_kwargs["pixel_values"] = pixel_values
        if image_grid_thw is not None:
            generate_kwargs["image_grid_thw"] = image_grid_thw

        try:
            with torch.no_grad():
                output_ids = self._hf_model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=self.max_tokens,
                    do_sample=(self.temp > 0),
                    temperature=self.temp if self.temp > 0 else None,
                    top_p=self.top_p if self.temp > 0 else None,
                    pad_token_id=self.processor.tokenizer.pad_token_id,
                    eos_token_id=self.processor.tokenizer.eos_token_id,
                    **generate_kwargs,
                )
        finally:
            self._unpatch_sam_attention()

        # Decode and evaluate
        prompt_len = input_ids.shape[1]
        responses = self.processor.tokenizer.batch_decode(
            output_ids[:, prompt_len:], skip_special_tokens=True)

        ground_truths = [item.get("answer", item.get("ground_truth", "")) for item in batch_items]
        questions = [item.get("question", item.get("prompt", "")) for item in batch_items]

        batch_results = []
        for q, resp, gt in zip(questions, responses, ground_truths):
            pred_ans = extract_boxed_content(resp) or resp.strip()
            if isinstance(gt, list):
                correct = any(grade_answer(pred_ans, g) for g in gt)
            else:
                correct = grade_answer(pred_ans, gt)
            batch_results.append({
                "question": q,
                "ground_truth": gt if isinstance(gt, str) else str(gt),
                "response": resp,
                "correct": correct,
            })

        return batch_results

    def fit(self):
        """Override fit to manage SAM patching per-batch (no global patch)."""
        if not self.dataset:
            return {"score_madrag": 0.0, "len": 0}

        items = [item for item in self.dataset
                 if item.get("question", item.get("prompt", "")) not in self.completed_set]
        if not items:
            print(f"[R{self.config.rank}] All {len(self.dataset)} already completed, skipping", flush=True)
            return None

        print(f"[R{self.config.rank}] SAM: Processing {len(items)}/{len(self.dataset)} samples", flush=True)

        # Phase 1: Captions via vLLM (same as parent)
        captions = self._generate_captions_vllm(items)

        # Phase 2: HF generate with SAM patching per batch
        self._load_hf_model()

        results = []
        bs = self.config.vllm.inference_bs
        batches = list(batched(items, bs))
        cap_batches = list(batched(captions, bs))

        for batch_items, batch_captions in zip(
            tqdm(batches, desc=f"R{self.config.rank} SAM", disable=self.config.rank > 0),
            cap_batches
        ):
            try:
                batch_results = self.forward_batch(batch_items, batch_captions)
                results.extend(batch_results)
            except RuntimeError as e:
                print(f"[R{self.config.rank}] Batch error: {e}", flush=True)
                if len(batch_items) > 1:
                    half = max(1, len(batch_items) // 2)
                    for i in range(0, len(batch_items), half):
                        sub_items = batch_items[i:i + half]
                        sub_caps = batch_captions[i:i + half]
                        try:
                            r = self.forward_batch(sub_items, sub_caps)
                            results.extend(r)
                        except RuntimeError as e2:
                            print(f"[R{self.config.rank}] Sub-batch error: {e2}", flush=True)
                            for item in sub_items:
                                results.append({
                                    "question": item.get("question", item.get("prompt", "")),
                                    "correct": False,
                                    "response": "",
                                    "error": str(e2),
                                })
                else:
                    results.append({
                        "question": batch_items[0].get("question", batch_items[0].get("prompt", "")),
                        "correct": False,
                        "response": "",
                        "error": str(e),
                    })

            with open(self.save_path, "a") as f:
                for r in results[-len(batch_items):]:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

        correct = sum(1 for r in results if r.get("correct") is True)
        total = len(results)
        score = correct / total if total > 0 else 0.0
        print(f"[R{self.config.rank}] SAM score: {score*100:.2f}% ({correct}/{total})", flush=True)

        return {"score_madrag": score, "len": total}
