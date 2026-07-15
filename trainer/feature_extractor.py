"""
Feature Extractor — SourceOnly forward with hooks to collect hidden state signals.

Purpose: extract per-sample features needed for method selection, WITHOUT
applying any attention intervention. Just run normal inference, collect signals.

Collected features per sample:
  -- Attention Distribution --
  - vis_ratio per layer: how much attention goes to visual tokens
  - attention entropy per layer: how focused/diffuse is the attention
  - head divergence per layer: how much heads disagree

  -- Hidden State Dynamics --
  - visual token norm trajectory (across layers)
  - text token norm trajectory (across layers)
  - sink token scores (tokens that attract attention regardless of query)

  -- Model Internals --
  - early vs late layer behavior differences

Save path: Run/Analysis/{model}/{dataset}/features.jsonl

These features are the input signals for ALL attention methods:
  - CVPR uses vis_ratio thresholds
  - ALFAR uses Q->V relevance (derived from attention)
  - LoT uses sink scores + attention bbox
  - CGA/MAD-RAG use attention mixing based on Q_I->V distribution
"""

import json
import os
import math
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from collections import defaultdict
from transformers import AutoProcessor
from TTA.trainer.model_utils import (
    detect_model_type, get_model_class, MODEL_REGISTRY
)
from mathruler.grader import grade_answer, extract_boxed_content

# Known constants
# Qwen3-VL uses 151655, Qwen2.5-VL uses vision_start/vision_end tokens
IMAGE_TOKEN_ID_QWEN3 = 151655


def find_vis_token_range(input_ids, processor=None):
    """Find visual token range for each sample in batch.

    Handles both Qwen3-VL (single IMAGE_TOKEN_ID) and
    Qwen2.5-VL (<|vision_start|> / <|vision_end|> tokens).
    """
    batch_ranges = []

    # Try Qwen2.5-VL style first (vision_start / vision_end tokens)
    try:
        vision_start_id = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        vision_end_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
        has_v2_tokens = vision_start_id != processor.tokenizer.unk_token_id
    except Exception:
        has_v2_tokens = False

    for batch_idx in range(input_ids.shape[0]):
        ids = input_ids[batch_idx]

        if has_v2_tokens:
            vs = (ids == vision_start_id).nonzero(as_tuple=True)[0]
            ve = (ids == vision_end_id).nonzero(as_tuple=True)[0]
            if len(vs) > 0 and len(ve) > 0:
                batch_ranges.append((vs[-1].item() + 1, ve[-1].item()))
                continue

        # Fallback to single image token ID (Qwen3-VL style)
        vis_positions = torch.where(ids == IMAGE_TOKEN_ID_QWEN3)[0]
        if len(vis_positions) > 0:
            start = vis_positions[0].item()
            end = vis_positions[-1].item() + 1
            batch_ranges.append((start, end))
        else:
            batch_ranges.append((0, 0))

    return batch_ranges


class HiddenStateHook:
    """
    Register forward hooks on transformer layers and attention modules
    to capture hidden states, attention weights, and norms.
    """

    def __init__(self, model, model_type, layer_subsample=2):
        self.model = model
        self.model_type = model_type
        self.layer_subsample = layer_subsample
        self.hooks = []
        self.data = defaultdict(list)

        attn_cls = MODEL_REGISTRY[model_type]["attention_class"]
        decoder_cls = MODEL_REGISTRY[model_type]["decoder_layer_class"]

        for name, mod in model.named_modules():
            clsname = mod.__class__.__name__

            # Hook attention modules to capture attention weights
            if attn_cls in clsname and 'visual' not in name:
                layer_idx = self._get_layer_idx(name)
                if layer_idx is not None and layer_idx % layer_subsample == 0:
                    hook = mod.register_forward_hook(
                        self._make_attn_hook(layer_idx))
                    self.hooks.append(hook)

            # Hook decoder layers to capture hidden state norms
            if decoder_cls in clsname:
                layer_idx = self._get_layer_idx(name)
                if layer_idx is not None and layer_idx % layer_subsample == 0:
                    hook = mod.register_forward_hook(
                        self._make_hidden_hook(layer_idx))
                    self.hooks.append(hook)

    def _get_layer_idx(self, name):
        parts = name.split(".")
        for i, p in enumerate(parts):
            if p == "layers" and i + 1 < len(parts):
                try:
                    return int(parts[i + 1])
                except ValueError:
                    pass
        return None

    def _make_attn_hook(self, layer_idx):
        def hook(module, input, output):
            if not (isinstance(output, tuple) and len(output) == 2):
                return
            attn_w = output[1]  # attention weights
            if attn_w is None or attn_w.dim() != 4:
                return
            self.data["attn_weights"].append({
                "layer": layer_idx,
                "weights": attn_w.detach().float().cpu(),
            })
        return hook

    def _make_hidden_hook(self, layer_idx):
        def hook(module, input, output):
            # output[0] is hidden_states
            if isinstance(output, tuple):
                hs = output[0]
            else:
                hs = output
            if hs is None or hs.dim() != 3:
                return
            self.data["hidden_states"].append({
                "layer": layer_idx,
                "norm": hs.norm(dim=-1).detach().float().cpu(),
            })
        return hook

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()

    def clear(self):
        self.data.clear()


# __file__ is TTA/trainer/feature_extractor.py → go up 3 levels to project root
PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SAVE_BASE = os.path.join(PROJ_ROOT, "Run", "Analysis")




class FeatureExtractor:
    """
    Extract per-sample hidden state features from a single SourceOnly forward.

    Save path: Run/Analysis/{model_name}/{dataset_name}/features.jsonl
    """

    def __init__(self, config, dataset, model_type=None):
        self.config = config
        self.dataset = dataset

        model_path = config.vllm.reasoning_model
        self.model_type = model_type or detect_model_type(model_path)

        # Determine model short name
        self.model_name = model_path.rstrip("/").split("/")[-1].replace("-Instruct", "")

        # Save path: Run/Analysis/{model_name}/{dataset_name}/
        self.save_dir = os.path.join(SAVE_BASE, self.model_name, config.dataset.dataset_type)
        os.makedirs(self.save_dir, exist_ok=True)

        self.processor = AutoProcessor.from_pretrained(
            model_path, min_pixels=512*512, max_pixels=512*512)
        self.processor.tokenizer.padding_side = "left"

        ModelClass = get_model_class(self.model_type)
        self.model = ModelClass.from_pretrained(
            model_path, torch_dtype=torch.bfloat16,
            device_map={"": 0}, attn_implementation="eager")
        self.model.eval()

        self.max_tokens = getattr(config.vllm, "max_response_tokens", 2048)
        self.hooker = None

    @property
    def save_path(self):
        rank = getattr(self.config, "rank", None)
        if rank is not None and getattr(self.config, "dp_size", 1) > 1:
            return os.path.join(self.save_dir, f"features_rank{rank}.jsonl")
        return os.path.join(self.save_dir, "features.jsonl")

    @property
    def merged_path(self):
        return os.path.join(self.save_dir, "features.jsonl")

    def save_features(self, features_list):
        """Save features to Run/Analysis/{model}/{dataset}/features.jsonl"""
        with open(self.save_path, "w") as f:
            for feat in features_list:
                # Convert torch tensors to serializable format
                clean = {}
                for k, v in feat.items():
                    if isinstance(v, dict):
                        clean[k] = {
                            sk: sv.tolist() if isinstance(sv, torch.Tensor) else sv
                            for sk, sv in v.items()
                        }
                    elif isinstance(v, torch.Tensor):
                        clean[k] = v.tolist()
                    else:
                        clean[k] = v
                    # Remove None values
                    if clean[k] is None:
                        clean[k] = ""
                f.write(json.dumps(clean, ensure_ascii=False) + "\n")
        print(f"[Save] {len(features_list)} features -> {self.save_path}")

    def _process_batch_input(self, items):
        """Build batched input tensors."""
        texts = []
        images = []
        for item in items:
            question = item["prompt"]
            image = item.get("image")
            msgs = [{"role": "user", "content": []}]
            if image is not None:
                msgs[0]["content"].append({
                    "type": "image", "image": image,
                    "min_pixels": 512*512, "max_pixels": 512*512,
                })
            msgs[0]["content"].append({"type": "text", "text": question})
            texts.append(self.processor.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True))
            images.append(image)

        has_images = any(img is not None for img in images)
        if has_images:
            inputs = self.processor(text=texts, images=images,
                                    return_tensors="pt", padding=True)
        else:
            inputs = self.processor(text=texts, return_tensors="pt", padding=True)
        return {k: v.to(self.model.device) for k, v in inputs.items()}

    def extract_sample_features(self, items, batch_size=4):
        """
        Extract hidden state features from each sample.
        Saves incrementally to features.jsonl (append per batch).
        Skips already-completed questions (resume support).
        """
        # Load completed set from existing file
        completed = set()
        if os.path.exists(self.save_path):
            with open(self.save_path) as f:
                for line in f:
                    try:
                        d = json.loads(line)
                        q = d.get("question", "").strip()
                        if q:
                            completed.add(q)
                    except:
                        pass
            print(f"[FeatureExtractor] Found {len(completed)} already completed samples")

        remaining = [item for item in items if item["prompt"] not in completed]
        skipped = len(items) - len(remaining)
        if skipped > 0:
            print(f"[FeatureExtractor] Skipping {skipped}/{len(items)} completed samples")

        if not remaining:
            print("[FeatureExtractor] All samples already completed")
            return []

        n_batches = math.ceil(len(remaining) / batch_size)
        for idx in tqdm(range(0, len(remaining), batch_size),
                        desc="Extracting hidden features",
                        total=n_batches):
            chunk = remaining[idx:idx + batch_size]
            try:
                batch_features = self._extract_batch(chunk)
                # Append to file immediately
                if batch_features:
                    with open(self.save_path, "a") as f:
                        for feat in batch_features:
                            clean = {}
                            for k, v in feat.items():
                                if isinstance(v, dict):
                                    clean[k] = {
                                        sk: sv.tolist() if isinstance(sv, torch.Tensor) else sv
                                        for sk, sv in v.items()
                                    }
                                elif isinstance(v, torch.Tensor):
                                    clean[k] = v.tolist()
                                else:
                                    clean[k] = v
                                if clean[k] is None:
                                    clean[k] = ""
                            f.write(json.dumps(clean, ensure_ascii=False) + "\n")
            except Exception as e:
                print(f"[FeatureExtractor] Batch error: {e}")
                continue

        n_total = 0
        if os.path.exists(self.save_path):
            with open(self.save_path) as f:
                n_total = sum(1 for _ in f)
        print(f"[FeatureExtractor] Saved {n_total} features to {self.save_path}")
        return []

    def _extract_batch(self, chunk):
        """Extract features for one batch."""
        self.hooker = HiddenStateHook(self.model, self.model_type)
        self.hooker.clear()

        inputs = self._process_batch_input(chunk)
        vis_ranges = find_vis_token_range(inputs["input_ids"], self.processor)

        # Forward pass with hooks collecting data
        with torch.no_grad():
            outputs = self.model(
                **inputs, output_attentions=True)

        # Collect hidden states from hooker and remove hooks BEFORE generate
        # to prevent generate() from contaminating attention data
        attn_data = self.hooker.data.get("attn_weights", [])
        hidden_data = self.hooker.data.get("hidden_states", [])
        self.hooker.remove()

        # Generate responses (no hooks active, clean)
        gen = self.model.generate(
            **inputs, max_new_tokens=self.max_tokens, do_sample=False,
            pad_token_id=self.processor.tokenizer.eos_token_id,
        )
        prompt_len = inputs["input_ids"].shape[1]
        responses = self.processor.batch_decode(
            gen[:, prompt_len:], skip_special_tokens=True)

        # Build per-sample features
        batch_features = []
        for b in range(len(chunk)):
            vis_start, vis_end = vis_ranges[b]
            n_vis = vis_end - vis_start if vis_end > vis_start else 0
            kv_len = inputs["input_ids"].shape[1]

            f = {
                "question": chunk[b]["prompt"],
                "ground_truth": chunk[b]["answer"],
                "response": responses[b] if b < len(responses) else "",
                "vis_token_start": vis_start,
                "vis_token_end": vis_end,
                "n_vis_tokens": n_vis,
            }

            # --- 1. Per-layer attention features ---
            layer_vis_ratios = {}
            layer_entropies = {}
            layer_sink_scores = {}

            for entry in attn_data:
                layer = entry["layer"]
                w = entry["weights"]  # [batch, heads, q_len, kv_len]

                if b >= w.shape[0]:
                    continue
                attn = w[b].float()  # [heads, q_len, kv_len]
                n_heads, q_len, kv = attn.shape

                # Only use prefill (q_len > 1)
                if q_len <= 1:
                    continue

                actual_kv = min(kv, n_vis + vis_start)
                if actual_kv <= vis_start or n_vis == 0:
                    continue

                # -- vis_ratio: attention to visual region / total --
                vis_attn = attn[:, :, vis_start:actual_kv].sum(dim=-1)  # [heads, q_len]
                total_attn = attn.sum(dim=-1)  # [heads, q_len]
                per_head_vis_ratio = (vis_attn / (total_attn + 1e-8)).mean(dim=-1)  # [heads]
                layer_vis_ratios[layer] = {
                    "mean": per_head_vis_ratio.mean().item(),
                    "per_head": per_head_vis_ratio.tolist(),
                    "min": per_head_vis_ratio.min().item(),
                    "max": per_head_vis_ratio.max().item(),
                    "std": per_head_vis_ratio.std().item(),
                }

                # -- attention entropy: how focused is attention --
                attn_prob = attn / (attn.sum(dim=-1, keepdim=True) + 1e-8)
                entropy = -(attn_prob * torch.log(attn_prob.clamp(min=1e-10))).sum(dim=-1)  # [heads, q_len]
                 # Normalize by log(kv_len) for [0,1] range
                norm_entropy = entropy / math.log(max(kv, 2))
                layer_entropies[layer] = {
                    "mean": norm_entropy.mean().item(),
                    "per_head": norm_entropy.mean(dim=-1).tolist(),
                }

                # -- sink scores: tokens that get attention from many queries --
                # Sink = columns with high total attention mass
                col_attn = attn.sum(dim=0).sum(dim=0)  # [kv_len]
                col_attn = col_attn / (col_attn.sum() + 1e-8)
                # Focus on visual region
                if n_vis > 0:
                    vis_col_attn = col_attn[vis_start:actual_kv]
                    if vis_col_attn.numel() > 0:
                        layer_sink_scores[layer] = {
                            "sink_max": vis_col_attn.max().item(),
                            "sink_mean": vis_col_attn.mean().item(),
                            "sink_std": vis_col_attn.std().item(),
                            "sink_top5_mean": vis_col_attn.topk(min(5, vis_col_attn.numel())).values.mean().item(),
                        }

                    # -- ALFAR relevance: per-visual-token attention distribution --
                    # ALFAR computes: vis_relevance = q2v.mean(dim=0).mean(dim=0)  # [N_V]
                    # Then boosts top-k, suppresses bottom-k.
                    # We need: is relevance concentrated or uniform?
                    # q2v = softmax(attn)[:, :, vis_start:actual_ve]  # [H, q_len, N_V]
                    attn_prob = nn.functional.softmax(attn.float(), dim=-1)
                    q2v = attn_prob[:, :, vis_start:actual_kv]  # [H, q_len, n_vis]
                    vis_relevance = q2v.mean(dim=(0, 1))  # [N_V] — same as ALFAR
                    if vis_relevance.numel() > 0:
                        vis_relevance = vis_relevance / (vis_relevance.sum() + 1e-8)
                        n_v = vis_relevance.numel()
                        sorted_rel, _ = torch.sort(vis_relevance, descending=True)
                        # Skew metrics
                        top3 = sorted_rel[:min(3, n_v)].sum().item()
                        top10pct = sorted_rel[:max(1, n_v // 10)].sum().item()
                        bot50pct = sorted_rel[-max(1, n_v // 2):].sum().item()
                        gini_num = 2 * sum((i + 1) * sorted_rel[i].item() for i in range(n_v))
                        gini_denom = n_v * sum(sorted_rel).item()
                        layer_sink_scores[layer].update({
                            "relevance_top3_frac": top3,
                            "relevance_top10pct_frac": top10pct,
                            "relevance_bot50pct_frac": bot50pct,
                            "relevance_gini": (1 + 1/n_v - gini_num / (gini_denom + 1e-8)) if gini_denom > 0 else 0.0,
                        })

            f["vis_ratio_by_layer"] = layer_vis_ratios
            f["entropy_by_layer"] = layer_entropies
            f["sink_by_layer"] = layer_sink_scores

            # Aggregated attention stats
            if layer_vis_ratios:
                ratios = [v["mean"] for v in layer_vis_ratios.values()]
                f["vis_ratio_avg_all"] = float(np.mean(ratios))
                f["vis_ratio_early"] = float(np.mean([
                    v["mean"] for k, v in layer_vis_ratios.items() if k < 7]))
                f["vis_ratio_mid"] = float(np.mean([
                    v["mean"] for k, v in layer_vis_ratios.items() if 7 <= k < 20]))
                f["vis_ratio_late"] = float(np.mean([
                    v["mean"] for k, v in layer_vis_ratios.items() if k >= 20]))
                f["vis_ratio_std_across_layers"] = float(np.std(ratios))
                f["head_divergence_vis_ratio"] = float(np.mean([
                    v["std"] for v in layer_vis_ratios.values()]))

            if layer_entropies:
                entropies = [v["mean"] for v in layer_entropies.values()]
                f["entropy_avg_all"] = float(np.mean(entropies))
                f["entropy_early"] = float(np.mean([
                    v["mean"] for k, v in layer_entropies.items() if k < 7]))
                f["entropy_late"] = float(np.mean([
                    v["mean"] for k, v in layer_entropies.items() if k >= 20]))

                # LoT proxy: min entropy across heads (most focused head)
                per_head_means = [v.get("per_head", []) for v in layer_entropies.values()
                                  if isinstance(v.get("per_head"), list)]
                if per_head_means:
                    all_head_vals = [h for heads in per_head_means for h in heads]
                    f["entropy_min_head"] = float(min(all_head_vals)) if all_head_vals else 0.0
                    f["entropy_head_span"] = float(max(all_head_vals) - min(all_head_vals)) if all_head_vals else 0.0

            if layer_sink_scores:
                sink_maxes = [v["sink_max"] for v in layer_sink_scores.values()]
                f["sink_max_avg"] = float(np.mean(sink_maxes))
                f["sink_max_peak"] = float(max(sink_maxes))

                # ALFAR relevance skew (across layers)
                if "relevance_top3_frac" in next(iter(layer_sink_scores.values()), {}):
                    top3s = [v["relevance_top3_frac"] for v in layer_sink_scores.values()]
                    top10s = [v["relevance_top10pct_frac"] for v in layer_sink_scores.values()]
                    ginis = [v["relevance_gini"] for v in layer_sink_scores.values()]
                    f["relevance_top3_avg"] = float(np.mean(top3s))
                    f["relevance_top10pct_avg"] = float(np.mean(top10s))
                    f["relevance_gini_avg"] = float(np.mean(ginis))

                    # Early vs late layer relevance
                    early_layers = [v for k, v in layer_sink_scores.items() if k < 7]
                    late_layers = [v for k, v in layer_sink_scores.items() if k >= 20]
                    if early_layers:
                        f["relevance_gini_early"] = float(np.mean([v["relevance_gini"] for v in early_layers]))
                    if late_layers:
                        f["relevance_gini_late"] = float(np.mean([v["relevance_gini"] for v in late_layers]))

            # --- 2. Hidden state norm trajectory ---
            layer_norms = {}
            for entry in hidden_data:
                layer = entry["layer"]
                norms = entry["norm"]  # [batch, seq_len]
                if b >= norms.shape[0]:
                    continue
                n = norms[b]  # [seq_len]

                if n_vis > 0 and vis_end <= len(n):
                    vis_norm = n[vis_start:vis_end]
                    text_norm = torch.cat([n[:vis_start], n[vis_end:]])
                    layer_norms[layer] = {
                        "vis_mean": vis_norm.mean().item(),
                        "vis_std": vis_norm.std().item(),
                        "text_mean": text_norm.mean().item() if text_norm.numel() > 0 else 0.0,
                        "vis_text_ratio": (vis_norm.mean() / (text_norm.mean() + 1e-8)).item(),
                    }

            f["hidden_norms_by_layer"] = layer_norms

            if layer_norms:
                vis_means = [v["vis_mean"] for v in layer_norms.values()]
                text_means = [v["text_mean"] for v in layer_norms.values()]
                f["vis_norm_early"] = float(np.mean(vis_means[:3])) if len(vis_means) >= 3 else 0.0
                f["vis_norm_late"] = float(np.mean(vis_means[-3:])) if len(vis_means) >= 3 else 0.0
                f["vis_norm_trend"] = float(
                    (vis_means[-1] - vis_means[0]) / (vis_means[0] + 1e-8)
                ) if len(vis_means) >= 2 else 0.0
                f["text_norm_early"] = float(np.mean(text_means[:3])) if len(text_means) >= 3 else 0.0
                f["text_norm_late"] = float(np.mean(text_means[-3:])) if len(text_means) >= 3 else 0.0
                f["vis_text_ratio_early"] = float(np.mean([
                    v["vis_text_ratio"] for k, v in layer_norms.items() if k < 7
                ])) if any(k < 7 for k in layer_norms) else 0.0
                f["vis_text_ratio_late"] = float(np.mean([
                    v["vis_text_ratio"] for k, v in layer_norms.items() if k >= 20
                ])) if any(k >= 20 for k in layer_norms) else 0.0

            # --- 3. Response features ---
            resp = f["response"]
            f["response_len"] = len(resp.split())
            f["has_boxed"] = "\\boxed" in resp
            f["n_boxed"] = resp.count("\\boxed")

            # --- 4. Correctness (evaluate) ---
            pred_ans = extract_boxed_content(resp)
            gt = chunk[b]["answer"]
            if isinstance(gt, list):
                f["correct"] = any(grade_answer(pred_ans, g) for g in gt)
            else:
                f["correct"] = grade_answer(pred_ans, gt)

            batch_features.append(f)

        return batch_features


    def fit(self):
        """Unified interface for main_dp.py."""
        bs = getattr(self.config.vllm, "inference_bs", 4)
        self.extract_sample_features(self.dataset, batch_size=bs)
        rank = getattr(self.config, "rank", 0)
        dp = getattr(self.config, "dp_size", 1)

        # Count local features
        n = 0
        if os.path.exists(self.save_path):
            with open(self.save_path) as f:
                n = sum(1 for _ in f)

        # Rank 0: merge all rank files into one features.jsonl
        if rank == 0 and dp > 1:
            merged = []
            for r in range(dp):
                rf = os.path.join(self.save_dir, f"features_rank{r}.jsonl")
                if os.path.exists(rf):
                    with open(rf) as f:
                        merged.extend(f.readlines())
            if merged:
                with open(self.merged_path, "w") as f:
                    f.writelines(merged)
                print(f"[Rank 0] Merged {len(merged)} features -> {self.merged_path}")

        return {'dataset': self.config.dataset.dataset_type, 'n_features': n}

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
