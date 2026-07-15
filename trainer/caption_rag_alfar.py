"""
Caption-RAG-ALFAR — caption as RAG relevance signal + ALFAR attention reallocation.

Combines CGA's vLLM caption generation with ALFAR's boost/suppress mechanism.
Instead of using query->visual attention as relevance (native ALFAR), uses
caption->visual attention from an externally generated caption (like RAG in ALFAR paper).

Input format: [Image, Caption, Question] — standard single-question format.
Phase 1: vLLM batch captions (from CGA).
Phase 2: HF generate with ALFAR-style boost/suppress using caption->visual relevance.
"""

import json
import math
import os
import types
import numpy as np
from tqdm import tqdm
from tabulate import tabulate
from itertools import islice

def batched(iterable, n):
    it = iter(iterable)
    while True:
        batch = list(islice(it, n))
        if not batch:
            return
        yield batch

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoProcessor
from TTA.trainer.sourceonly_hf import build_messages, evaluate_math
from TTA.trainer.model_utils import detect_model_type, get_model_class, get_modeling_module, MODEL_REGISTRY

# ── Global patch state ──
_PATCH_STATE = {
    "vis_ranges": [],
    "caption_ranges": [],
    "hyperparams": {},
    "originals": {},
    "patched_modules": [],
    "cached_relevance": None,
}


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


def _load_completed_set(save_path):
    if not os.path.exists(save_path):
        return set()
    completed = set()
    with open(save_path) as f:
        for line in f:
            try:
                d = json.loads(line)
                if "question" in d:
                    completed.add(d["question"])
            except Exception:
                continue
    return completed


def _apply_caption_boost_suppress(attn_weights, value_states_expanded, bsz, q_len, layer_idx,
                                   query_states, key_states, value_states, self_module):
    hp = _PATCH_STATE["hyperparams"]
    ALPHA_BOOST = hp.get("ALPHA_BOOST", 0.3)
    ALPHA_REDUCE = hp.get("ALPHA_REDUCE", 0.2)
    TOP_K_FRAC = hp.get("TOP_K_FRAC", 0.3)
    BOT_K_FRAC = hp.get("BOT_K_FRAC", 0.5)
    ENABLED_LAYERS_START = hp.get("ENABLED_LAYERS_START", 0)
    ENABLED_LAYERS_END = hp.get("ENABLED_LAYERS_END", 36)

    vis_ranges = _PATCH_STATE["vis_ranges"]
    caption_ranges = _PATCH_STATE["caption_ranges"]
    kv_len = value_states_expanded.shape[2]

    def _output(aw):
        aw = F.softmax(aw, dim=-1, dtype=torch.float32).to(query_states.dtype)
        aw = F.dropout(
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

    if is_prefill and _PATCH_STATE["cached_relevance"] is None:
        max_vis = max((r[1] - r[0]) for r in vis_ranges if r[1] > r[0]) if vis_ranges else 0
        if max_vis > 0:
            _PATCH_STATE["cached_relevance"] = [
                torch.zeros(max_vis, device=attn_weights.device, dtype=torch.float32)
                for _ in range(len(vis_ranges))
            ]
        else:
            _PATCH_STATE["cached_relevance"] = []

    if is_prefill:
        for b in range(bsz):
            if b >= len(vis_ranges) or b >= len(caption_ranges):
                continue
            vis_start, vis_end = vis_ranges[b]
            if vis_end <= vis_start:
                continue
            actual_ve = min(vis_end, kv_len)
            if actual_ve <= vis_start:
                continue
            n_vis = actual_ve - vis_start

            cap_s, cap_e = caption_ranges[b]
            cap_s = max(0, cap_s)
            cap_e = min(q_len, cap_e)
            if cap_e <= cap_s or n_vis == 0:
                continue

            aw_cap = F.softmax(attn_weights[b, :, cap_s:cap_e, :].float(), dim=-1)
            cap2v = aw_cap[:, :, vis_start:actual_ve]
            vis_relevance = cap2v.mean(dim=0).mean(dim=0)
            if b < len(_PATCH_STATE["cached_relevance"]):
                _PATCH_STATE["cached_relevance"][b][:n_vis] = vis_relevance.float()

    cached = _PATCH_STATE["cached_relevance"]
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

        if cached is not None and b < len(cached) and cached[b].numel() >= n_vis and n_vis > 0:
            vis_rel = cached[b][:n_vis].to(device=attn_weights.device, dtype=attn_weights.dtype)
            if vis_rel.numel() == 0:
                continue

            top_k = max(1, int(n_vis * TOP_K_FRAC))
            bot_k = max(1, int(n_vis * BOT_K_FRAC))
            _, top_idx = torch.topk(vis_rel, k=min(top_k, n_vis))
            _, bot_idx = torch.topk(vis_rel, k=min(bot_k, n_vis), largest=False)

            attn_weights[b, :, :, vis_start + top_idx] += math.log(1 + ALPHA_BOOST)
            attn_weights[b, :, :, vis_start + bot_idx] -= math.log(1 + ALPHA_REDUCE)

    return _output(attn_weights)


def _make_forward_qwen3(layer_idx):
    def forward(self, hidden_states, position_embeddings, attention_mask=None,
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
                key_states, value_states, self.layer_idx, cache_kwargs
            )
        from transformers.models.qwen3_vl.modeling_qwen3_vl import repeat_kv
        key_states_expanded = repeat_kv(key_states, self.num_key_value_groups)
        value_states_expanded = repeat_kv(value_states, self.num_key_value_groups)

        kv_len = key_states_expanded.shape[2]
        attn_weights = torch.matmul(query_states, key_states_expanded.transpose(2, 3)) * self.scaling
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, :kv_len]
            attn_weights = attn_weights + causal_mask

        return _apply_caption_boost_suppress(
            attn_weights, value_states_expanded, bsz, q_len, layer_idx,
            query_states, key_states, value_states, self_module=self
        )
    return forward


def _make_forward_qwen25(layer_idx):
    def forward(self, hidden_states, attention_mask=None, position_ids=None,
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
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import repeat_kv
        key_states_expanded = repeat_kv(key_states, self.num_key_value_groups)
        value_states_expanded = repeat_kv(value_states, self.num_key_value_groups)

        kv_len = key_states_expanded.shape[2]
        attn_weights = torch.matmul(query_states, key_states_expanded.transpose(2, 3)) * self.scaling
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, :kv_len]
            attn_weights = attn_weights + causal_mask

        return _apply_caption_boost_suppress(
            attn_weights, value_states_expanded, bsz, q_len, layer_idx,
            query_states, key_states, value_states, self_module=self
        )
    return forward


def patch_attention(model, vis_ranges, caption_ranges, hyperparams, model_type="qwen2_5_vl"):
    _PATCH_STATE["vis_ranges"] = vis_ranges
    _PATCH_STATE["caption_ranges"] = caption_ranges
    _PATCH_STATE["hyperparams"] = hyperparams
    _PATCH_STATE["cached_relevance"] = None
    _PATCH_STATE["originals"] = {}
    _PATCH_STATE["patched_modules"] = []

    attn_cls_name = MODEL_REGISTRY[model_type]["attention_class"]
    attn_cls = getattr(get_modeling_module(model_type), attn_cls_name)
    for name, mod in model.named_modules():
        if isinstance(mod, attn_cls):
            _PATCH_STATE["originals"][name] = mod.forward
            layer_idx = getattr(mod, "layer_idx", len(_PATCH_STATE["originals"]) - 1)
            if model_type == "qwen3_vl":
                mod.forward = types.MethodType(_make_forward_qwen3(layer_idx), mod)
            else:
                mod.forward = types.MethodType(_make_forward_qwen25(layer_idx), mod)
            _PATCH_STATE["patched_modules"].append(name)


def unpatch_attention():
    for name in _PATCH_STATE["patched_modules"]:
        orig = _PATCH_STATE["originals"].get(name)
        if orig is not None:
            pass
    _PATCH_STATE["cached_relevance"] = None
    _PATCH_STATE["patched_modules"] = []


class CaptionRAGALFARTrainer:
    """Caption-as-RAG + ALFAR attention reallocation."""

    def __init__(self, config, dataset, model_type=None):
        self.config = config
        self.dataset = dataset
        self.model_type = model_type or detect_model_type(config.vllm.reasoning_model)
        self.processor = AutoProcessor.from_pretrained(
            config.vllm.reasoning_model,
            min_pixels=512 * 512,
            max_pixels=512 * 512,
        )
        self.processor.tokenizer.padding_side = "left"

        hp = getattr(config, "captions_alfar_params", {}) or {}
        self.hyperparams = {
            "ALPHA_BOOST": hp.get("ALPHA_BOOST", 0.3),
            "ALPHA_REDUCE": hp.get("ALPHA_REDUCE", 0.2),
            "TOP_K_FRAC": hp.get("TOP_K_FRAC", 0.3),
            "BOT_K_FRAC": hp.get("BOT_K_FRAC", 0.5),
            "ENABLED_LAYERS_START": hp.get("ENABLED_LAYERS_START", 0),
            "ENABLED_LAYERS_END": hp.get("ENABLED_LAYERS_END", 36),
        }

        self.caption_prompt = hp.get(
            "CAPTION_PROMPT",
            "Generate an extremely detailed caption for this image, describing every visible element with precision."
        )
        self.vllm_gpu_mem = hp.get("VLLM_GPU_MEM", 0.35)
        self.caption_max_tokens = hp.get("CAPTION_MAX_TOKENS", 256)

        self.max_tokens = getattr(config.vllm, "max_response_tokens", 2048)
        self.temp = getattr(config.vllm, "temperature", 0.9)
        self.top_p = getattr(config.vllm, "top_p", 0.9)

        self.save_path = os.path.join("Run", config.task, config.experiment_name, "predictions.jsonl")
        self.completed_set = _load_completed_set(self.save_path)
        if self.completed_set:
            print(f"[R{self.config.rank}] Found {len(self.completed_set)} already completed samples, will skip",
                  flush=True)
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)

        self._hf_model = None
        self._baseline_model = None

    def _load_hf_model(self):
        if self._hf_model is not None:
            return
        ModelClass = get_model_class(self.model_type)
        self._hf_model = ModelClass.from_pretrained(
            self.config.vllm.reasoning_model,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            attn_implementation="eager",
            trust_remote_code=True,
        )
        self._hf_model.eval()
        print(f"[R{self.config.rank}] HF model loaded", flush=True)

    def _load_baseline_model(self):
        if self._baseline_model is not None:
            return
        ModelClass = get_model_class(self.model_type)
        self._baseline_model = ModelClass.from_pretrained(
            self.config.vllm.reasoning_model,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            attn_implementation="eager",
            trust_remote_code=True,
        )
        self._baseline_model.eval()
        print(f"[R{self.config.rank}] Baseline model loaded", flush=True)

    def _generate_captions_vllm(self, items):
        from vllm import LLM, SamplingParams
        from qwen_vl_utils import process_vision_info
        model_path = self.config.vllm.reasoning_model

        vllm_inputs = []
        for item in items:
            msgs = build_messages(item)
            for msg in msgs:
                for c in msg.get("content", []):
                    if isinstance(c, dict) and c.get("type") == "text":
                        c["text"] = self.caption_prompt
            prompt_str = self.processor.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)
            image_inputs, _ = process_vision_info(msgs)
            vllm_inputs.append({
                "prompt": prompt_str,
                "multi_modal_data": {"image": image_inputs},
            })

        print(f"[R{self.config.rank}] vLLM caption: loading model for {len(items)} items...", flush=True)
        vllm = LLM(
            model=model_path,
            gpu_memory_utilization=self.vllm_gpu_mem,
            max_model_len=min(8192, self.config.vllm.max_model_len),
            trust_remote_code=True,
            dtype="bfloat16",
            limit_mm_per_prompt={"image": 1},
        )
        sampling_params = SamplingParams(max_tokens=self.caption_max_tokens, temperature=0.0)
        outputs = vllm.generate(vllm_inputs, sampling_params, use_tqdm=True)
        captions = [o.outputs[0].text for o in outputs]
        if hasattr(vllm, 'llm_engine') and hasattr(vllm.llm_engine, 'engine_core'):
            try:
                vllm.llm_engine.engine_core.shutdown()
            except Exception as e:
                print(f"[R{self.config.rank}] vLLM shutdown warning: {e}", flush=True)
        del vllm
        import gc; gc.collect()
        torch.cuda.empty_cache()
        print(f"[R{self.config.rank}] vLLM caption: generated {len(captions)} captions", flush=True)
        return captions

    def _build_caption_inputs(self, items, captions):
        texts = []
        images = []
        for item, caption in zip(items, captions):
            msgs = build_messages(item)
            img = None
            for msg in msgs:
                for c in msg.get("content", []):
                    if isinstance(c, dict):
                        if c.get("type") == "image":
                            img = c["image"]
                        elif c.get("type") == "text":
                            orig = c["text"]; c["text"] = f"[Caption]: {caption}\n\n{orig}"
            images.append(img)
            texts.append(self.processor.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            ))

        has_images = any(img is not None for img in images)
        if has_images:
            inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True)
        else:
            inputs = self.processor(text=texts, return_tensors="pt", padding=True)
        inputs = {k: v.to(self._hf_model.device) for k, v in inputs.items()}

        vis_ranges = find_vis_ranges(inputs["input_ids"], self.processor)

        caption_ranges = []
        for b, item in enumerate(items):
            vs, ve = vis_ranges[b] if b < len(vis_ranges) else (0, 0)
            if ve <= vs:
                caption_ranges.append((0, 0))
                continue

            caption_prefix = f"[Caption]: {captions[b]}\n\n"
            caption_prefix_ids = self.processor.tokenizer.encode(
                caption_prefix, add_special_tokens=False
            )
            cap_start = ve + 1
            cap_end = cap_start + len(caption_prefix_ids)
            caption_ranges.append((cap_start, cap_end))

        return inputs, vis_ranges, caption_ranges

    def forward_batch(self, chunk, captions):
        gts = [x["answer"] for x in chunk]
        msgs_list = [build_messages(item) for item in chunk]

        # Baseline: standard HF generate (no patches)
        self._load_baseline_model()
        baseline_model = self._baseline_model
        images = []
        for msgs in msgs_list:
            for c in msgs[1]["content"]:
                if isinstance(c, dict) and c.get("type") == "image":
                    images.append(c["image"])
                    break
        baseline_texts = [self.processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        ) for msgs in msgs_list]
        baseline_inputs = self.processor(
            text=baseline_texts, images=images, return_tensors="pt", padding=True
        ).to(baseline_model.device)

        with torch.no_grad():
            gen = baseline_model.generate(
                **baseline_inputs,
                max_new_tokens=self.max_tokens,
                do_sample=False,
                pad_token_id=self.processor.tokenizer.eos_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
            )
        baseline_responses = self.processor.batch_decode(
            gen[:, baseline_inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        # baseline_model is cached, no need to delete

        self._load_hf_model()
        inputs, vis_ranges, caption_ranges = self._build_caption_inputs(chunk, captions)
        patch_attention(self._hf_model, vis_ranges, caption_ranges, self.hyperparams, self.model_type)

        try:
            with torch.no_grad():
                gen = self._hf_model.generate(
                    **inputs,
                    max_new_tokens=self.max_tokens,
                    do_sample=False,
                    pad_token_id=self.processor.tokenizer.eos_token_id,
                    eos_token_id=self.processor.tokenizer.eos_token_id,
                )
        finally:
            for name in _PATCH_STATE["patched_modules"]:
                orig = _PATCH_STATE["originals"].get(name)
                if orig is not None:
                    for m_name, mod in self._hf_model.named_modules():
                        if m_name == name:
                            mod.forward = orig
                            break
            _PATCH_STATE["cached_relevance"] = None
            _PATCH_STATE["patched_modules"] = []

        model_responses = self.processor.batch_decode(
            gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )

        baseline_scores = evaluate_math(baseline_responses, gts)
        model_scores = evaluate_math(model_responses, gts)

        with open(self.save_path, "a") as f:
            for i, item in enumerate(chunk):
                record = {
                    "question": item["prompt"],
                    "ground_truth": item["answer"],
                    "baseline_response": baseline_responses[i] if i < len(baseline_responses) else "",
                    "baseline_correct": bool(baseline_scores[i]) if i < len(baseline_scores) else False,
                    "model_response": model_responses[i] if i < len(model_responses) else "",
                    "model_correct": bool(model_scores[i]) if i < len(model_scores) else False,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        return {"score_baseline": np.mean(baseline_scores), "score_model": np.mean(model_scores)}

    def fit(self):
        bs = getattr(self.config.vllm, "inference_bs", 1)
        remaining = [item for item in self.dataset if item["prompt"] not in self.completed_set]
        skipped = len(self.dataset) - len(remaining)
        if skipped > 0:
            print(f"[R{self.config.rank}] Skipping {skipped}/{len(self.dataset)} already completed samples",
                  flush=True)

        if not remaining:
            print(f"[R{self.config.rank}] All samples already completed", flush=True)
            return {"dataset": self.config.dataset.dataset_type, "score_model": 0.0}

        captions = self._generate_captions_vllm(remaining)

        num_batches = math.ceil(len(remaining) / bs)
        agg = {}
        pbar = tqdm(total=num_batches, desc=f"CapRAG-ALFAR R{self.config.rank}", position=0)

        for idx, chunk in enumerate(batched(remaining, bs)):
            chunk_captions = captions[idx * bs:(idx + 1) * bs]
            res = self.forward_batch(chunk, chunk_captions)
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
