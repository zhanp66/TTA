"""
ALFAR Attention Reallocation — Visual-Only Adaptation (standalone, HF transformers).
Adapted from ALFAR paper code:
  - Replaces RAG context mechanism with visual token relevance
  - Monkey-patches Qwen2_5_VLAttention.forward() for per-step attention redistribution
  - Supports BS=8 with per-sample visual token ranges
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
from TTA.trainer.model_utils import MODEL_REGISTRY, detect_model_type, get_model_class, get_modeling_module, has_qk_norm
from mathruler.grader import grade_answer, extract_boxed_content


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
    """Load set of completed question prompts from existing predictions file."""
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


# ── ALFAR Attention Reallocation Patch ────────────────────────────

_ALFAR_STATE = {
    "vis_ranges": [],
    "hyperparams": {},
    "originals": {},
    "patched_modules": [],
    "cached_relevance": None,  # [B, max_N_vis] — cached from prefill
}


def _make_alfar_forward_qwen25(layer_idx):
    """ALFAR forward for Qwen2.5-VL Attention (apply_multimodal_rotary_pos_emb)."""

    def alfar_forward(self, hidden_states, attention_mask=None, position_ids=None,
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

        # ── ALFAR: explicit attention computation (not using eager_attention_forward) ──
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import repeat_kv
        key_states_expanded = repeat_kv(key_states, self.num_key_value_groups)
        value_states_expanded = repeat_kv(value_states, self.num_key_value_groups)

        kv_len = key_states_expanded.shape[2]
        attn_weights = torch.matmul(query_states, key_states_expanded.transpose(2, 3)) * self.scaling

        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, :kv_len]
            attn_weights = attn_weights + causal_mask

        hp = _ALFAR_STATE["hyperparams"]
        ALPHA_BOOST = hp.get("ALPHA_BOOST", 0.3)
        ALPHA_REDUCE = hp.get("ALPHA_REDUCE", 0.2)
        TOP_K_FRAC = hp.get("TOP_K_FRAC", 0.3)
        BOT_K_FRAC = hp.get("BOT_K_FRAC", 0.5)
        ENABLED_LAYERS_START = hp.get("ENABLED_LAYERS_START", 0)
        ENABLED_LAYERS_END = hp.get("ENABLED_LAYERS_END", 36)

        vis_ranges = _ALFAR_STATE["vis_ranges"]

        if ENABLED_LAYERS_START <= layer_idx < ENABLED_LAYERS_END:
            for b in range(bsz):
                if b >= len(vis_ranges):
                    continue
                vis_start, vis_end = vis_ranges[b]
                if vis_end <= vis_start:
                    continue
                actual_ve = min(vis_end, kv_len)
                if actual_ve <= vis_start:
                    continue

                n_vis = actual_ve - vis_start
                top_k = max(1, int(n_vis * TOP_K_FRAC))
                bot_k = max(1, int(n_vis * BOT_K_FRAC))

                # Compute visual relevance:
                #   Prefill (q_len > 1): mean attention from all query tokens to each visual token → cache it
                #   Decode  (q_len == 1): reuse cached relevance from prefill
                if _ALFAR_STATE["cached_relevance"] is None or _ALFAR_STATE["cached_relevance"] == []:
                    # First prefill: compute and cache visual relevance
                    aw = nn.functional.softmax(attn_weights[b].float(), dim=-1)
                    q2v = aw[:, :, vis_start:actual_ve]  # [H, Q, N_V]
                    vis_relevance = q2v.mean(dim=0).mean(dim=0)  # [N_V]
                    # Initialize cache
                    if _ALFAR_STATE["cached_relevance"] is None:
                        max_vis = max((r[1]-r[0]) for r in vis_ranges if r[1] > r[0]) if vis_ranges else 0
                        if max_vis > 0:
                            _ALFAR_STATE["cached_relevance"] = [
                                torch.zeros(max_vis, device=attn_weights.device, dtype=torch.float32)
                                for _ in range(len(vis_ranges))
                            ]
                        else:
                            _ALFAR_STATE["cached_relevance"] = []
                    if b < len(_ALFAR_STATE["cached_relevance"]) and n_vis > 0:
                        _ALFAR_STATE["cached_relevance"][b][:n_vis] = vis_relevance.float()
                else:
                    cr = _ALFAR_STATE["cached_relevance"]
                    if b < len(cr) and n_vis > 0:
                        vis_relevance = cr[b][:n_vis].to(device=attn_weights.device, dtype=attn_weights.dtype)
                    else:
                        continue

                if vis_relevance.numel() == 0:
                    continue

                _, top_idx = torch.topk(vis_relevance, k=min(top_k, n_vis))
                _, bot_idx = torch.topk(vis_relevance, k=min(bot_k, n_vis), largest=False)

                # Boost top-k relevant visual tokens at every query position
                attn_weights[b, :, :, vis_start + top_idx] += math.log(1 + ALPHA_BOOST)
                # Reduce bottom-k irrelevant visual tokens
                attn_weights[b, :, :, vis_start + bot_idx] -= math.log(1 + ALPHA_REDUCE)

        # Softmax (re-normalizes with boosted/reduced logits)
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)

        # Dropout
        attn_weights = nn.functional.dropout(
            attn_weights, p=0.0 if not self.training else self.attention_dropout, training=self.training
        )

        # Value matmul + reshape
        attn_output = torch.matmul(attn_weights, value_states_expanded)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, -1).contiguous()
        attn_output = self.o_proj(attn_output)

        return attn_output, attn_weights

    return alfar_forward



def _make_alfar_forward_qwen3(layer_idx):
    """ALFAR forward for Qwen3-VL TextAttention (apply_rotary_pos_emb, q_norm/k_norm)."""

    def alfar_forward(self, hidden_states, position_embeddings, attention_mask=None,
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

        from transformers.models.qwen3_vl.modeling_qwen3_vl import repeat_kv
        key_states_expanded = repeat_kv(key_states, self.num_key_value_groups)
        value_states_expanded = repeat_kv(value_states, self.num_key_value_groups)

        kv_len = key_states_expanded.shape[2]
        attn_weights = torch.matmul(query_states, key_states_expanded.transpose(2, 3)) * self.scaling

        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, :kv_len]
            attn_weights = attn_weights + causal_mask

        hp = _ALFAR_STATE["hyperparams"]
        ALPHA_BOOST = hp.get("ALPHA_BOOST", 0.3)
        ALPHA_REDUCE = hp.get("ALPHA_REDUCE", 0.2)
        TOP_K_FRAC = hp.get("TOP_K_FRAC", 0.3)
        BOT_K_FRAC = hp.get("BOT_K_FRAC", 0.5)
        ENABLED_LAYERS_START = hp.get("ENABLED_LAYERS_START", 0)
        ENABLED_LAYERS_END = hp.get("ENABLED_LAYERS_END", 36)

        vis_ranges = _ALFAR_STATE["vis_ranges"]

        if ENABLED_LAYERS_START <= layer_idx < ENABLED_LAYERS_END:
            for b in range(bsz):
                if b >= len(vis_ranges):
                    continue
                vis_start, vis_end = vis_ranges[b]
                if vis_end <= vis_start:
                    continue
                actual_ve = min(vis_end, kv_len)
                if actual_ve <= vis_start:
                    continue

                n_vis = actual_ve - vis_start
                top_k = max(1, int(n_vis * TOP_K_FRAC))
                bot_k = max(1, int(n_vis * BOT_K_FRAC))

                if _ALFAR_STATE["cached_relevance"] is None or _ALFAR_STATE["cached_relevance"] == []:
                    aw = nn.functional.softmax(attn_weights[b].float(), dim=-1)
                    q2v = aw[:, :, vis_start:actual_ve]
                    vis_relevance = q2v.mean(dim=0).mean(dim=0)
                    if _ALFAR_STATE["cached_relevance"] is None:
                        max_vis = max((r[1]-r[0]) for r in vis_ranges if r[1] > r[0]) if vis_ranges else 0
                        if max_vis > 0:
                            _ALFAR_STATE["cached_relevance"] = [
                                torch.zeros(max_vis, device=attn_weights.device, dtype=torch.float32)
                                for _ in range(len(vis_ranges))
                            ]
                        else:
                            _ALFAR_STATE["cached_relevance"] = []
                    if b < len(_ALFAR_STATE["cached_relevance"]) and n_vis > 0:
                        _ALFAR_STATE["cached_relevance"][b][:n_vis] = vis_relevance.float()
                else:
                    cr = _ALFAR_STATE["cached_relevance"]
                    if b < len(cr) and n_vis > 0:
                        vis_relevance = cr[b][:n_vis].to(device=attn_weights.device, dtype=attn_weights.dtype)
                    else:
                        continue

                if vis_relevance.numel() == 0:
                    continue

                _, top_idx = torch.topk(vis_relevance, k=min(top_k, n_vis))
                _, bot_idx = torch.topk(vis_relevance, k=min(bot_k, n_vis), largest=False)

                attn_weights[b, :, :, vis_start + top_idx] += math.log(1 + ALPHA_BOOST)
                attn_weights[b, :, :, vis_start + bot_idx] -= math.log(1 + ALPHA_REDUCE)

        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(
            attn_weights, p=0.0 if not self.training else self.attention_dropout, training=self.training
        )

        attn_output = torch.matmul(attn_weights, value_states_expanded)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, -1).contiguous()
        attn_output = self.o_proj(attn_output)

        return attn_output, attn_weights

    return alfar_forward


def patch_alfar_attention(model, vis_ranges, hyperparams, model_type="qwen2_5_vl"):
    _ALFAR_STATE["vis_ranges"] = vis_ranges
    _ALFAR_STATE["hyperparams"] = hyperparams
    _ALFAR_STATE["originals"] = {}
    _ALFAR_STATE["patched_modules"] = []
    _ALFAR_STATE["cached_relevance"] = None  # Reset cache

    for name, mod in model.named_modules():
        clsname = mod.__class__.__name__
        attn_cls = MODEL_REGISTRY[model_type]["attention_class"]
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

        _ALFAR_STATE["originals"][layer_idx] = mod.forward
        if model_type == "qwen3_vl":
            mod.forward = types.MethodType(_make_alfar_forward_qwen3(layer_idx), mod)
        else:
            mod.forward = types.MethodType(_make_alfar_forward_qwen25(layer_idx), mod)
        _ALFAR_STATE["patched_modules"].append((mod, layer_idx))


def unpatch_alfar_attention():
    for mod, layer_idx in _ALFAR_STATE["patched_modules"]:
        if layer_idx in _ALFAR_STATE["originals"]:
            mod.forward = _ALFAR_STATE["originals"][layer_idx]
    _ALFAR_STATE["patched_modules"] = []
    _ALFAR_STATE["originals"] = {}
    _ALFAR_STATE["cached_relevance"] = None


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

class ALFARAttnTrainer:
    """ALFAR attention reallocation — visual-only adaptation."""

    def __init__(self, config, dataset, model_type=None):
        self.config = config
        self.dataset = dataset

        model_path = config.vllm.reasoning_model
        self.model_type = model_type or detect_model_type(model_path)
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

        hp = getattr(config, "alfar_params", {}) or {}
        self.hyperparams = {
            "ALPHA_BOOST": hp.get("ALPHA_BOOST", 0.3),
            "ALPHA_REDUCE": hp.get("ALPHA_REDUCE", 0.2),
            "TOP_K_FRAC": hp.get("TOP_K_FRAC", 0.3),
            "BOT_K_FRAC": hp.get("BOT_K_FRAC", 0.5),
            "ENABLED_LAYERS_START": hp.get("ENABLED_LAYERS_START", 0),
            "ENABLED_LAYERS_END": hp.get("ENABLED_LAYERS_END", 36),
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

        # Visual baseline (no patches)
        vis_responses = batched_generate(
            self.model, self.processor, msgs_list,
            self.max_tokens, self.temp, self.top_p
        )

        # ALFAR attention reallocation pass
        inputs = self._batch_inputs(msgs_list)
        vis_ranges = find_vis_ranges(inputs["input_ids"], self.processor)

        patch_alfar_attention(self.model, vis_ranges, self.hyperparams, self.model_type)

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
            unpatch_alfar_attention()

        alfar_responses = self.processor.batch_decode(
            gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )

        vis_scores = evaluate_math(vis_responses, gts)
        alfar_scores = evaluate_math(alfar_responses, gts)

        with open(self.save_path, "a") as f:
            for i, item in enumerate(chunk):
                record = {
                    "question": item["prompt"],
                    "ground_truth": item["answer"],
                    "visual_response": vis_responses[i] if i < len(vis_responses) else "",
                    "visual_correct": bool(vis_scores[i]) if i < len(vis_scores) else False,
                    "alfar_response": alfar_responses[i] if i < len(alfar_responses) else "",
                    "alfar_correct": bool(alfar_scores[i]) if i < len(alfar_scores) else False,
                }
                f.write(json.dumps(record) + "\n")

        score_vis = np.mean(vis_scores)
        score_alfar = np.mean(alfar_scores)
        return {"score_visual": score_vis, "score_alfar": score_alfar, "hyperparams": str(self.hyperparams)}

    def fit(self):

        bs = getattr(self.config.vllm, "inference_bs", 1)

        # Filter out already completed samples (resume support)
        remaining = [item for item in self.dataset if item["prompt"] not in self.completed_set]
        skipped = len(self.dataset) - len(remaining)
        if skipped > 0:
            print(f"[R{self.config.rank}] Skipping {skipped}/{len(self.dataset)} already completed samples", flush=True)
        num_batches = math.ceil(len(remaining) / bs)
        agg = {}
        pbar = tqdm(total=num_batches, desc=f"ALFAR-attn R{self.config.rank}", position=0)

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
