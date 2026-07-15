"""
MAD-RAG + Caption — Attention Mixing with Caption as Context.

Based on: "When RAG Hurts: Diagnosing and Mitigating Attention Distraction
           in Retrieval-Augmented LVLMs" (MAD-RAG, arXiv:2602.00344)

Core idea:
  RAG context can suppress visual attention (Attention Distraction). MAD-RAG
  mitigates this via dual-question + attention mixing. Here we replace RAG
  context with an image caption.

Pipeline:
  Phase 1 (vLLM): Batch-generate captions for all samples.
  Phase 2 (HF):   Dual-question generate [I, Q_I, Caption, Q_C] with
                  monkey-patched attention mixing.

Attention mixing formula (per layer):
  Â(Q_C, All) = α · [A(Q_I, I), 0_Q_I, 0_C] + (1-α) · A(Q_C, [I, Q_I, C])

  where A(Q_I, I) is Q_I's clean visual attention (undistracted by context),
  and A(Q_C, All) is Q_C's full attention (potentially distracted).

  α = ALPHA_MIX (default 0.5) controls the mixing strength.

Key difference from CGA:
  - CGA: caption relevance → boost/suppress visual tokens
  - MAD-RAG: caption as context, only attention mixing (no relevance reweighting)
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


def find_vis_ranges(input_ids, processor):
    """Locate visual token ranges in tokenized inputs."""
    if hasattr(processor, "tokenizer") and hasattr(processor.tokenizer, "vision_token_id"):
        img_token_id = processor.tokenizer.vision_token_id
    else:
        img_token_id = getattr(processor, "image_token_id", 151655)
    ranges = []
    for seq in input_ids:
        vs = (seq == img_token_id).nonzero(as_tuple=True)[0]
        if vs.numel() > 0:
            ve = vs[-1].item() + 1
            vs = vs[0].item()
            ranges.append((vs, ve))
        else:
            ranges.append((0, 0))
    return ranges


# ── MAD-RAG Attention Patch State ─────────────────────────

_MADRAG_STATE = {
    "vis_ranges": [],
    "hyperparams": {},
    "originals": {},
    "patched_modules": [],
    "token_groups": [],
}


def _apply_madrag_to_batch(attn_weights, value_states_expanded, bsz, q_len, layer_idx,
                           query_states, key_states, value_states, self_module):
    """MAD-RAG attention mixing: only mixing Q_I→I into Q_C→I, no boost/suppress."""
    hp = _MADRAG_STATE["hyperparams"]
    ALPHA_MIX = hp.get("ALPHA_MIX", 0.5)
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

            # ── Q_I → I: extract clean visual attention ──
            qi_vis_avg = None
            if qi_e > qi_s and n_vis > 0:
                aw_qi = nn.functional.softmax(
                    attn_weights[b, :, qi_s:qi_e, :].float(), dim=-1)
                qi2v = aw_qi[:, :, vis_start:actual_ve]
                qi_vis_avg = qi2v.mean(dim=1)

            # ── Q_C → I: attention mixing (MAD-RAG formula) ──
            if qc_e > qc_s and n_vis > 0 and qi_vis_avg is not None:
                qc_vis_prob = nn.functional.softmax(
                    attn_weights[b, :, qc_s:qc_e, vis_start:actual_ve].float(), dim=-1)
                qi_vis_prob = nn.functional.softmax(qi_vis_avg.unsqueeze(1), dim=-1).float()

                mixed_prob = ALPHA_MIX * qi_vis_prob + (1 - ALPHA_MIX) * qc_vis_prob

                qc_vis_log = nn.functional.log_softmax(
                    attn_weights[b, :, qc_s:qc_e, vis_start:actual_ve].float(), dim=-1)
                mixed_log = torch.log(mixed_prob.clamp(min=1e-8))
                attn_weights[b, :, qc_s:qc_e, vis_start:actual_ve] += (mixed_log - qc_vis_log)

        return _output(attn_weights)
    else:
        return _output(attn_weights)


def _make_madrag_forward(layer_idx, model_type):
    if "qwen2_5" in model_type:
        return _make_madrag_forward_qwen25(layer_idx)
    elif "qwen3" in model_type:
        return _make_madrag_forward_qwen3(layer_idx)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")


def _make_madrag_forward_qwen25(layer_idx):
    def madrag_forward(self, hidden_states, attention_mask=None, position_ids=None,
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
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import repeat_kv
        key_states_expanded = repeat_kv(key_states, self.num_key_value_groups)
        value_states_expanded = repeat_kv(value_states, self.num_key_value_groups)
        kv_len = key_states_expanded.shape[2]
        attn_weights = torch.matmul(query_states, key_states_expanded.transpose(2, 3)) * self.scaling
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, :kv_len]
            attn_weights = attn_weights + causal_mask
        return _apply_madrag_to_batch(
            attn_weights, value_states_expanded, bsz, q_len, layer_idx,
            query_states, key_states, value_states, self)
    return madrag_forward


def _make_madrag_forward_qwen3(layer_idx):
    def madrag_forward(self, hidden_states, position_embeddings, attention_mask=None,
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
        return _apply_madrag_to_batch(
            attn_weights, value_states_expanded, bsz, q_len, layer_idx,
            query_states, key_states, value_states, self)
    return madrag_forward


class MADRagCapTrainer:
    """MAD-RAG + Caption: vLLM captions + single HF generate with dual-question + attention mixing only.

    Pipeline:
      1. vLLM batch-generates captions for all samples (fast, then released).
      2. HF generate with [I, Q_I, Caption, Q_C] format + monkey-patched attention mixing.

    Attention intervention:
      - Q_I (near image): clean visual grounding (no context distraction)
      - Caption: serves as "context" (replaces RAG text from original paper)
      - Q_C (near output): final answer; gets attention mixing from Q_I to prevent
        caption-induced suppression of visual attention

    Formula (MAD-RAG, Eq.3):
      Â(Q_C, All) = α · [A(Q_I, I), 0_Q_I, 0_C] + (1-α) · A(Q_C, [I, Q_I, C])

    Key difference from CGA:
      No caption relevance computation or boost/suppress — pure attention mixing only.
    """

    def __init__(self, config, dataset, model_type=None):
        self.config = config
        self.dataset = dataset
        model_path = config.vllm.reasoning_model
        self.model_type = model_type or detect_model_type(model_path)

        hp = getattr(config, "madrag_params", {}) or {}
        self.caption_prompt = hp.get("CAPTION_PROMPT",
            "Generate an extremely detailed caption for this image, describing every visible element with precision. "
            "Include: All objects (e.g. bottle, phone, animals, ...) Exact text (e.g. content, font style, size, color, orientation,) "
            "Spatial layout (e.g. distances between objects, depth ordering, angles) Lighting (e.g. direction, intensity, shadow details,"
            " reflections) Subtle details (e.g. brand logos, wear patterns, texture specifics) or any other important elements "
            "you think are important. It doesn't have to be long or complicated. Be accurate and sufficient. Don't add information "
            "that isn't in the image.")

        self.save_path = os.path.join("Run", config.task, config.experiment_name, "predictions.jsonl")
        self.completed_set = self._load_completed_set(self.save_path)
        if self.completed_set:
            print(f"[R{self.config.rank}] Found {len(self.completed_set)} already completed samples, will skip", flush=True)
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)

        # HF processor (used for both vLLM caption and HF generation)
        self.processor = AutoProcessor.from_pretrained(
            model_path, min_pixels=512 * 512, max_pixels=512 * 512, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"

        # vLLM settings for caption generation
        self.vllm_gpu_mem = hp.get("VLLM_GPU_MEM", 0.35)
        self.caption_max_tokens = hp.get("CAPTION_MAX_TOKENS", 512)

        # HF settings for generation
        self.max_tokens = getattr(config.vllm, "max_response_tokens", 2048)
        self.temp = getattr(config.vllm, "temperature", 0.9)
        self.top_p = getattr(config.vllm, "top_p", 0.9)

        self.hyperparams = {
            "ALPHA_MIX": hp.get("ALPHA_MIX", 0.5),
            "ENABLED_LAYERS_START": hp.get("ENABLED_LAYERS_START", 0),
            "ENABLED_LAYERS_END": hp.get("ENABLED_LAYERS_END", 36),
        }
        self._hf_model = None

    def _load_completed_set(self, save_path):
        completed = set()
        if not os.path.exists(save_path):
            return completed
        with open(save_path) as f:
            for line in f:
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                q = d.get("question", d.get("prompt", ""))
                if q:
                    completed.add(q)
        return completed

    def _load_hf_model(self):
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
        print(f"[R{self.config.rank}] MAD-RAG: num_layers={num_layers}, "
              f"mix_layers=[{self.hyperparams['ENABLED_LAYERS_START']},{self.hyperparams['ENABLED_LAYERS_END']}), "
              f"alpha_mix={self.hyperparams['ALPHA_MIX']}", flush=True)

    def _generate_captions_vllm(self, items):
        api_url = os.environ.get("VLLM_API_URL", "").strip()
        if api_url:
            from TTA.trainer.model_utils import generate_captions_via_api
            captions = generate_captions_via_api(
                items, self.caption_prompt, api_url,
                max_tokens=self.caption_max_tokens, rank=self.config.rank)
            print(f"[R{self.config.rank}] Caption API: generated {len(captions)} captions", flush=True)
            return captions

        os.environ["VLLM_USE_V1"] = "0"
        from vllm import LLM, SamplingParams
        from qwen_vl_utils import process_vision_info

        model_path = self.config.vllm.reasoning_model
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
            prompt_str = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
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

        del vllm
        torch.cuda.empty_cache()

        print(f"[R{self.config.rank}] vLLM caption: generated {len(captions)} captions", flush=True)
        return captions

    def _build_dual_inputs(self, items, captions):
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

            token_groups.append({
                "q_i": (qi_s, qi_e),
                "caption": (cap_s, cap_e),
                "q_c": (qc_s, qc_e),
            })

        return inputs, vis_ranges, token_groups

    def _patch_attention(self):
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
            new_forward = _make_madrag_forward(layer_idx, model_type)
            mod.forward = types.MethodType(new_forward, mod)
            _MADRAG_STATE["patched_modules"].append((mod, layer_idx))

        print(f"[R{self.config.rank}] Patched {len(_MADRAG_STATE['patched_modules'])} attention layers", flush=True)

    def _unpatch_attention(self):
        for mod, layer_idx in _MADRAG_STATE["patched_modules"]:
            orig = _MADRAG_STATE["originals"].get(layer_idx)
            if orig:
                mod.forward = orig
        _MADRAG_STATE["patched_modules"] = []
        _MADRAG_STATE["originals"] = {}

    def fit(self):
        if not self.dataset:
            return {"score_madrag": 0.0, "len": 0}

        items = [item for item in self.dataset
                 if item.get("question", item.get("prompt", "")) not in self.completed_set]
        if not items:
            print(f"[R{self.config.rank}] All {len(self.dataset)} already completed, skipping", flush=True)
            return None

        print(f"[R{self.config.rank}] Processing {len(items)}/{len(self.dataset)} samples", flush=True)

        captions = self._generate_captions_vllm(items)

        self._load_hf_model()
        self._patch_attention()

        results = []
        bs = self.config.vllm.inference_bs
        for batch_items, batch_captions in zip(
            tqdm(list(batched(items, bs)), desc=f"R{self.config.rank} MAD-RAG",
                 disable=self.config.rank > 0),
            batched(captions, bs)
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

        self._unpatch_attention()

        correct = sum(1 for r in results if r.get("correct") is True)
        total = len(results)
        score = correct / total if total > 0 else 0.0
        print(f"[R{self.config.rank}] score_madrag: {score*100:.2f}%", flush=True)

        return {"score_madrag": score, "len": total}

    def forward_batch(self, batch_items, batch_captions):
        inputs, vis_ranges, token_groups = self._build_dual_inputs(batch_items, batch_captions)

        _MADRAG_STATE["vis_ranges"] = vis_ranges
        _MADRAG_STATE["token_groups"] = token_groups
        _MADRAG_STATE["hyperparams"] = self.hyperparams

        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")
        pixel_values = inputs.get("pixel_values")
        image_grid_thw = inputs.get("image_grid_thw")

        generate_kwargs = {}
        if pixel_values is not None:
            generate_kwargs["pixel_values"] = pixel_values
        if image_grid_thw is not None:
            generate_kwargs["image_grid_thw"] = image_grid_thw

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
                "ground_truth": gt,
                "response": resp,
                "correct": correct,
            })

        return batch_results
