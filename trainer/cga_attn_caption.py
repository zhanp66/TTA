"""
CGA — Caption-Guided Attention (vLLM caption + single HF generate).
Phase 1: vLLM batch-generates captions for all samples (fast).
Phase 2: HF generate with dual-question [I, Q_I, Caption, Q_C] + monkey-patched attention.
  - Q_I (near image): clean visual grounding
  - Caption (real generated description): provides semantic info + I-attention gives relevance
  - Q_C (near output): final answer; gets attention mixing from Q_I + CGA boost/suppress
Speed: vLLM caption (fast batch) + 1x HF generate.
Supports Qwen2.5-VL and Qwen3-VL.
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
from TTA.trainer.model_utils import MODEL_REGISTRY, detect_model_type, get_model_class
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


# ── CGA Attention Patch State ────────────────────────────

_CGA_STATE = {
    "vis_ranges": [],
    "hyperparams": {},
    "originals": {},
    "patched_modules": [],
    "token_groups": [],           # per-sample: {"q_i":(s,e), "caption":(s,e), "q_c":(s,e)}
    "cached_relevance": None,     # [B, max_N_vis] from Caption→I
}


def _apply_cga_to_batch(attn_weights, value_states_expanded, bsz, q_len, layer_idx,
                        query_states, key_states, value_states, self_module):
    hp = _CGA_STATE["hyperparams"]
    ALPHA_BOOST = hp.get("ALPHA_BOOST", 0.3)
    ALPHA_REDUCE = hp.get("ALPHA_REDUCE", 0.2)
    TOP_K_FRAC = hp.get("TOP_K_FRAC", 0.3)
    BOT_K_FRAC = hp.get("BOT_K_FRAC", 0.5)
    ENABLED_LAYERS_START = hp.get("ENABLED_LAYERS_START", 0)
    ENABLED_LAYERS_END = hp.get("ENABLED_LAYERS_END", 36)
    ALPHA_MIX = hp.get("ALPHA_MIX", 0.5)

    vis_ranges = _CGA_STATE["vis_ranges"]
    token_groups = _CGA_STATE["token_groups"]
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

    # Lazy-init caches on first prefill layer
    if is_prefill and _CGA_STATE["cached_relevance"] is None:
        max_vis = max((r[1]-r[0]) for r in vis_ranges if r[1] > r[0]) if vis_ranges else 0
        if max_vis > 0:
            _CGA_STATE["cached_relevance"] = [
                torch.zeros(max_vis, device=attn_weights.device, dtype=torch.float32)
                for _ in range(len(vis_ranges))]
        else:
            _CGA_STATE["cached_relevance"] = []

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
            cap_s, cap_e = max(0, groups["caption"][0]), min(q_len, groups["caption"][1])
            qc_s, qc_e = max(0, groups["q_c"][0]), min(q_len, groups["q_c"][1])

            # ── 1. Caption → I: compute visual relevance ──
            if cap_e > cap_s and n_vis > 0:
                aw = nn.functional.softmax(attn_weights[b, :, cap_s:cap_e, :].float(), dim=-1)
                cap2v = aw[:, :, vis_start:actual_ve]  # [H, cap_len, N_V]
                vis_relevance = cap2v.mean(dim=0).mean(dim=0)  # [N_V]
                if b < len(_CGA_STATE["cached_relevance"]):
                    _CGA_STATE["cached_relevance"][b][:n_vis] = vis_relevance.float()

            # ── 2. Q_I → I attention for mixing ──
            qi_vis_avg = None
            if qi_e > qi_s and n_vis > 0:
                aw_qi = nn.functional.softmax(
                    attn_weights[b, :, qi_s:qi_e, :].float(), dim=-1)
                qi2v = aw_qi[:, :, vis_start:actual_ve]  # [H, qi_len, N_V]
                # Average over Q_I tokens → per-head visual attention distribution
                qi_vis_avg = qi2v.mean(dim=1)  # [H, N_V]

            # ── 3. Q_C → I: mixing + boost/suppress ──
            if qc_e > qc_s and n_vis > 0:
                aw_qc_vis = attn_weights[b, :, qc_s:qc_e, vis_start:actual_ve]  # [H, qc_len, N_V]

                # ---- 3a. Attention mixing ----
                if qi_vis_avg is not None:
                    qc_vis_prob = nn.functional.softmax(aw_qc_vis.float(), dim=-1)  # [H, qc_len, N_V]
                    qi_vis_prob = nn.functional.softmax(
                        attn_weights[b, :, qi_s:qi_e, vis_start:actual_ve].float(), dim=-1
                    ).mean(dim=1)  # [H, N_V]

                    # Mix in probability space then convert back to log-space offset
                    mixed_prob = ALPHA_MIX * qi_vis_prob.unsqueeze(1) + (1 - ALPHA_MIX) * qc_vis_prob
                    qc_vis_log = nn.functional.log_softmax(aw_qc_vis.float(), dim=-1)
                    mixed_log = torch.log(mixed_prob.clamp(min=1e-8))
                    # Replace pre-softmax with offset that produces mixed distribution
                    attn_weights[b, :, qc_s:qc_e, vis_start:actual_ve] += (mixed_log - qc_vis_log)

                # ---- 3b. CGA boost/suppress ----
                cached = _CGA_STATE["cached_relevance"]
                if cached is not None and b < len(cached) and cached[b].numel() >= n_vis:
                    vis_rel = cached[b][:n_vis].to(device=attn_weights.device, dtype=attn_weights.dtype)
                    if vis_rel.numel() > 0:
                        top_k = max(1, int(n_vis * TOP_K_FRAC))
                        bot_k = max(1, int(n_vis * BOT_K_FRAC))
                        _, top_idx = torch.topk(vis_rel, k=min(top_k, n_vis))
                        _, bot_idx = torch.topk(vis_rel, k=min(bot_k, n_vis), largest=False)
                        attn_weights[b, :, qc_s:qc_e, vis_start + top_idx] += math.log(1 + ALPHA_BOOST)
                        attn_weights[b, :, qc_s:qc_e, vis_start + bot_idx] -= math.log(1 + ALPHA_REDUCE)

        return _output(attn_weights)

    else:
        # ── Decode: use cached relevance for boost/suppress ──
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

            cached = _CGA_STATE["cached_relevance"]
            if cached is not None and b < len(cached) and cached[b].numel() >= n_vis:
                vis_rel = cached[b][:n_vis].to(device=attn_weights.device, dtype=attn_weights.dtype)
                if vis_rel.numel() > 0:
                    top_k = max(1, int(n_vis * TOP_K_FRAC))
                    bot_k = max(1, int(n_vis * BOT_K_FRAC))
                    _, top_idx = torch.topk(vis_rel, k=min(top_k, n_vis))
                    _, bot_idx = torch.topk(vis_rel, k=min(bot_k, n_vis), largest=False)
                    attn_weights[b, :, :, vis_start + top_idx] += math.log(1 + ALPHA_BOOST)
                    attn_weights[b, :, :, vis_start + bot_idx] -= math.log(1 + ALPHA_REDUCE)

        return _output(attn_weights)


def _make_cga_forward_qwen25(layer_idx):
    def cga_forward(self, hidden_states, attention_mask=None, position_ids=None,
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
            query_states, key_states, cos, sin, self.rope_scaling["mrope_section"])
        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import repeat_kv
        key_states_expanded = repeat_kv(key_states, self.num_key_value_groups)
        value_states_expanded = repeat_kv(value_states, self.num_key_value_groups)
        kv_len = key_states_expanded.shape[2]
        attn_weights = torch.matmul(query_states, key_states_expanded.transpose(2, 3)) * self.scaling
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, :kv_len]
            attn_weights = attn_weights + causal_mask
        return _apply_cga_to_batch(
            attn_weights, value_states_expanded, bsz, q_len, layer_idx,
            query_states, key_states, value_states, self)
    return cga_forward


def _make_cga_forward_qwen3(layer_idx):
    def cga_forward(self, hidden_states, position_embeddings, attention_mask=None,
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
        return _apply_cga_to_batch(
            attn_weights, value_states_expanded, bsz, q_len, layer_idx,
            query_states, key_states, value_states, self)
    return cga_forward


def patch_cga_attention(model, vis_ranges, token_groups, hyperparams, model_type="qwen2_5_vl"):
    _CGA_STATE["vis_ranges"] = vis_ranges
    _CGA_STATE["token_groups"] = token_groups
    _CGA_STATE["hyperparams"] = hyperparams
    _CGA_STATE["originals"] = {}
    _CGA_STATE["patched_modules"] = []
    _CGA_STATE["cached_relevance"] = None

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
                    try: layer_idx = int(parts[i + 1])
                    except ValueError: pass
                    break
        if layer_idx is None:
            continue
        _CGA_STATE["originals"][layer_idx] = mod.forward
        if model_type == "qwen3_vl":
            mod.forward = types.MethodType(_make_cga_forward_qwen3(layer_idx), mod)
        else:
            mod.forward = types.MethodType(_make_cga_forward_qwen25(layer_idx), mod)
        _CGA_STATE["patched_modules"].append((mod, layer_idx))


def unpatch_cga_attention():
    for mod, layer_idx in _CGA_STATE["patched_modules"]:
        if layer_idx in _CGA_STATE["originals"]:
            mod.forward = _CGA_STATE["originals"][layer_idx]
    _CGA_STATE["patched_modules"] = []
    _CGA_STATE["originals"] = {}
    _CGA_STATE["cached_relevance"] = None
    _CGA_STATE["token_groups"] = []


# ── Trainer ────────────────────────────────────────────────────────

class CGATrainer:
    """CGA — vLLM captions + single HF generate with dual-question + attention mixing."""

    def __init__(self, config, dataset, model_type=None):
        self.config = config
        self.dataset = dataset
        model_path = config.vllm.reasoning_model
        self.model_type = model_type or detect_model_type(model_path)

        hp = getattr(config, "cga_params", {}) or {}
        self.caption_prompt = hp.get("CAPTION_PROMPT",
            "Generate an extremely detailed caption for this image, describing every visible element with precision. "
            "Include: All objects (e.g. bottle, phone, animals, ...) Exact text (e.g. content, font style, size, color, orientation,) "
            "Spatial layout (e.g. distances between objects, depth ordering, angles) Lighting (e.g. direction, intensity, shadow details,"
            " reflections) Subtle details (e.g. brand logos, wear patterns, texture specifics) or any other important elements "
            "you think are important. It doesn't have to be long or complicated. Be accurate and sufficient. Don't add information "
            "that isn't in the image.")

        self.save_path = os.path.join("Run", config.task, config.experiment_name, "predictions.jsonl")
        self.completed_set = _load_completed_set(self.save_path)
        if self.completed_set:
            print(f"[R{self.config.rank}] Found {len(self.completed_set)} already completed samples, will skip", flush=True)
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)

        # HF processor (used later for CGA generation)
        self.processor = AutoProcessor.from_pretrained(
            model_path, min_pixels=512 * 512, max_pixels=512 * 512)
        self.processor.tokenizer.padding_side = "left"

        # vLLM settings for caption generation
        self.vllm_gpu_mem = hp.get("VLLM_GPU_MEM", 0.35)
        self.caption_max_tokens = hp.get("CAPTION_MAX_TOKENS", 512)

        # HF settings for CGA generation
        self.max_tokens = getattr(config.vllm, "max_response_tokens", 2048)
        self.temp = getattr(config.vllm, "temperature", 0.9)
        self.top_p = getattr(config.vllm, "top_p", 0.9)

        num_layers = None  # filled after HF model load
        self.hyperparams = {
            "ALPHA_BOOST": hp.get("ALPHA_BOOST", 0.3),
            "ALPHA_REDUCE": hp.get("ALPHA_REDUCE", 0.2),
            "TOP_K_FRAC": hp.get("TOP_K_FRAC", 0.3),
            "BOT_K_FRAC": hp.get("BOT_K_FRAC", 0.5),
            "ENABLED_LAYERS_START": hp.get("ENABLED_LAYERS_START", 0),
            "ENABLED_LAYERS_END": hp.get("ENABLED_LAYERS_END", 36),  # overwritten after HF load
            "ALPHA_MIX": hp.get("ALPHA_MIX", 0.5),
        }
        self._hf_model = None  # loaded lazily after vLLM captions

    def _load_hf_model(self):
        """Load HF model (called after vLLM is released)."""
        if self._hf_model is not None:
            return
        model_path = self.config.vllm.reasoning_model
        ModelClass = get_model_class(self.model_type)
        self._hf_model = ModelClass.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map={"": 0},
            attn_implementation="eager", trust_remote_code=True)
        self._hf_model.eval()

        num_layers = self._hf_model.config.text_config.num_hidden_layers
        if self.hyperparams["ENABLED_LAYERS_END"] > num_layers:
            self.hyperparams["ENABLED_LAYERS_END"] = num_layers
        print(f"[R{self.config.rank}] CGA v3: num_layers={num_layers}, "
              f"boost_layers=[{self.hyperparams['ENABLED_LAYERS_START']},{self.hyperparams['ENABLED_LAYERS_END']}), "
              f"alpha_mix={self.hyperparams['ALPHA_MIX']}", flush=True)

    def _generate_captions_vllm(self, items):
        """Phase 1: batch-generate captions for all items using vLLM."""
        from vllm import LLM, SamplingParams
        from qwen_vl_utils import process_vision_info

        model_path = self.config.vllm.reasoning_model

        # Build vLLM inputs
        vllm_inputs = []
        for item in items:
            image = item.get("image")
            msgs = [{"role": "user", "content": []}]
            if image is not None:
                msgs[0]["content"].append({
                    "type": "image", "image": image,
                    "min_pixels": 224 * 224, "max_pixels": 512 * 512,
                })
            msgs[0]["content"].append({"type": "text", "text": self.caption_prompt})
            prompt_str = self.processor.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)
            img_inputs, _ = process_vision_info(msgs)
            vllm_inputs.append({
                "prompt": prompt_str,
                "multi_modal_data": {"image": img_inputs},
            })

        print(f"[R{self.config.rank}] vLLM caption: loading model for {len(items)} items...", flush=True)
        vllm = LLM(
            model=model_path,
            tensor_parallel_size=1,
            gpu_memory_utilization=self.vllm_gpu_mem,
            max_model_len=min(8192, self.config.vllm.max_model_len),
            enforce_eager=True,
            limit_mm_per_prompt={"image": 3},
        )
        sampling_params = SamplingParams(
            max_tokens=self.caption_max_tokens,
            temperature=0.3, top_p=0.9,
        )

        outputs = vllm.generate(vllm_inputs, sampling_params, use_tqdm=True)
        captions = [o.outputs[0].text for o in outputs]

        # Release vLLM to free GPU memory for HF model
        del vllm
        torch.cuda.empty_cache()

        print(f"[R{self.config.rank}] vLLM caption: generated {len(captions)} captions", flush=True)
        return captions

    def _build_dual_inputs(self, items, captions):
        """Build [I, Q_I, Caption, Q_C] inputs with token group tracking.

        Token boundaries are computed from raw-text token counts + vis_end position.
        The Qwen3-VL template uses {%- ... %} (whitespace-stripping), so there is
        no separator token between <|vision_end|> and the text content.
        """
        texts = []
        images = []
        q_lens = []
        cap_lens = []

        for item, caption_text in zip(items, captions):
            question = item["prompt"]
            image = item.get("image")
            msgs = [{"role": "user", "content": []}]
            if image is not None:
                msgs[0]["content"].append({
                    "type": "image", "image": image,
                    "min_pixels": 512 * 512, "max_pixels": 512 * 512,
                })
            msgs[0]["content"].append({"type": "text", "text": question})       # Q_I
            msgs[0]["content"].append({"type": "text", "text": caption_text})   # Caption
            msgs[0]["content"].append({"type": "text", "text": question})       # Q_C

            texts.append(self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            images.append(image)

            q_enc = self.processor.tokenizer.encode(question, add_special_tokens=False)
            cap_enc = self.processor.tokenizer.encode(caption_text, add_special_tokens=False)
            q_lens.append(len(q_enc))
            cap_lens.append(len(cap_enc))

        has_images = any(img is not None for img in images)
        if has_images:
            inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True)
        else:
            inputs = self.processor(text=texts, return_tensors="pt", padding=True)
        inputs = {k: v.to(self._hf_model.device) for k, v in inputs.items()}

        vis_ranges = find_vis_ranges(inputs["input_ids"], self.processor)
        token_groups = []
        for i in range(len(items)):
            vis_start, vis_end = vis_ranges[i]
            if vis_end > vis_start:
                qi_s = vis_end + 1
                qi_e = qi_s + q_lens[i]
                cap_s = qi_e
                cap_e = cap_s + cap_lens[i]
                qc_s = cap_e
                qc_e = qc_s + q_lens[i]
            else:
                qi_s = qi_e = cap_s = cap_e = qc_s = qc_e = 0
            token_groups.append({"q_i": (qi_s, qi_e), "caption": (cap_s, cap_e), "q_c": (qc_s, qc_e)})

        return inputs, vis_ranges, token_groups

    def forward_batch(self, chunk, captions):
        gts = [x["answer"] for x in chunk]
        inputs, vis_ranges, token_groups = self._build_dual_inputs(chunk, captions)

        patch_cga_attention(self._hf_model, vis_ranges, token_groups, self.hyperparams, self.model_type)
        try:
            with torch.no_grad():
                gen = self._hf_model.generate(
                    **inputs,
                    max_new_tokens=self.max_tokens,
                    do_sample=False,
                    temperature=self.temp, top_p=self.top_p,
                    pad_token_id=self.processor.tokenizer.eos_token_id,
                    eos_token_id=self.processor.tokenizer.eos_token_id,
                )
        finally:
            unpatch_cga_attention()

        cga_responses = self.processor.batch_decode(
            gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        cga_scores = evaluate_math(cga_responses, gts)

        with open(self.save_path, "a") as f:
            for i, item in enumerate(chunk):
                record = {
                    "question": item["prompt"],
                    "ground_truth": item["answer"],
                    "cga_response": cga_responses[i] if i < len(cga_responses) else "",
                    "cga_correct": bool(cga_scores[i]) if i < len(cga_scores) else False,
                }
                f.write(json.dumps(record) + "\n")

        score_cga = np.mean(cga_scores)
        return {"score_cga": score_cga, "hyperparams": str(self.hyperparams)}

    def fit(self):
        bs = getattr(self.config.vllm, "inference_bs", 1)
        remaining = [item for item in self.dataset if item["prompt"] not in self.completed_set]
        skipped = len(self.dataset) - len(remaining)
        if skipped > 0:
            print(f"[R{self.config.rank}] Skipping {skipped}/{len(self.dataset)} already completed samples", flush=True)

        if not remaining:
            print(f"[R{self.config.rank}] All samples already completed", flush=True)
            return {"dataset": self.config.dataset.dataset_type, "score_cga": 0.0}

        # ── Phase 1: vLLM caption generation ──
        captions = self._generate_captions_vllm(remaining)

        # ── Phase 2: HF model + CGA generation ──
        self._load_hf_model()

        num_batches = math.ceil(len(remaining) / bs)
        agg = {}
        pbar = tqdm(total=num_batches, desc=f"CGA-attn R{self.config.rank}", position=0)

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
