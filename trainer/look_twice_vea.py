"""
Look Twice — Reimplementation matching original paper.
Reference: https://arxiv.org/abs/2604.01280
Code: /mnt/cfair_dataset_2T_0/cht_project/.../LoT/src/retrieval_module/retrieval.py

Key differences from v1 (look_twice_vea.py):
  - Sink computed from hidden state SINK_DIMS (not attention column mass)
  - All heads averaged (not best head selected)
  - Border tokens explicitly marked as sinks
  - Grid reshape uses image_grid_thw (not sqrt approximation)
"""
import json
import math
import os
import numpy as np
import torch
from tqdm import tqdm
from mathruler.grader import grade_answer, extract_boxed_content

LOT_VIS_START, LOT_VIS_END = 20, 30
LOT_SINK_PERCENTILE = 25
LOT_BBOX_BETA = 2.0
REASONING_TAIL = "Please reason step by step, and put your final answer within \boxed{}."

# ── SINK_DIMS from original paper (retrieval.py:64-78) ─────────────────
SINK_DIMS_MAP = {
    "Qwen3-VL-2B-Instruct":  [1793, 1999, 1401],
    "Qwen3-VL-4B-Instruct":  [0],
    "Qwen3-VL-8B-Instruct":  [1838],
    "Qwen2.5-VL-3B-Instruct":  [318, 1874, 1819],
    "Qwen2.5-VL-7B-Instruct":  [458, 2570],
}


def find_vis_token_range(input_ids, processor):
    """Find visual token range using tokenizer (not hardcoded IDs).

    Supports both Qwen3-VL (<|image_pad|>) and Qwen2.5-VL
    (<|vision_start|> / <|vision_end|>) token formats.
    """
    tokenizer = processor.tokenizer
    batch_ranges = []

    # Try Qwen2.5 style: <|vision_start|> / <|vision_end|>
    try:
        vs_id = tokenizer.convert_tokens_to_ids("<|vision_start|>")
        ve_id = tokenizer.convert_tokens_to_ids("<|vision_end|>")
    except Exception:
        vs_id, ve_id = None, None

    # Try Qwen3 style: <|image_pad|>
    try:
        img_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    except Exception:
        img_pad_id = None

    for batch_idx in range(input_ids.shape[0]):
        ids = input_ids[batch_idx]

        # Strategy 1: Qwen2.5 style with vision_start/vision_end bookends
        if vs_id is not None and ve_id is not None:
            vs_pos = (ids == vs_id).nonzero(as_tuple=True)[0]
            ve_pos = (ids == ve_id).nonzero(as_tuple=True)[0]
            if len(vs_pos) > 0 and len(ve_pos) > 0:
                batch_ranges.append((vs_pos[-1].item() + 1, ve_pos[-1].item()))
                continue

        # Strategy 2: Qwen3 style with <|image_pad|> tokens
        if img_pad_id is not None:
            pad_pos = (ids == img_pad_id).nonzero(as_tuple=True)[0]
            if len(pad_pos) > 0:
                batch_ranges.append((pad_pos[0].item(), pad_pos[-1].item() + 1))
                continue

        # Fallback: no visual tokens found
        batch_ranges.append((0, 0))

    return batch_ranges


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


def extract_bbox_weighted_centroid(attn_map, std_multiplier=2.0):
    """
    Weighted centroid bbox — original paper method (retrieval.py:85-108).
    attn_map: [H, W] numpy array, already sink-filtered and normalized.
    Returns: (x1, y1, x2, y2) in normalized coordinates [0, 1].
    """
    attn_norm = attn_map / (attn_map.sum() + 1e-8)
    h, w = attn_map.shape
    y_coords, x_coords = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    cx = np.sum(x_coords * attn_norm)
    cy = np.sum(y_coords * attn_norm)
    std_x = np.sqrt(np.sum(((x_coords - cx) ** 2) * attn_norm))
    std_y = np.sqrt(np.sum(((y_coords - cy) ** 2) * attn_norm))
    x1 = max(0, cx - std_multiplier * std_x)
    y1 = max(0, cy - std_multiplier * std_y)
    x2 = min(w - 1, cx + std_multiplier * std_x)
    y2 = min(h - 1, cy + std_multiplier * std_y)
    # Normalize to [0, 1]
    return (x1 / w, y1 / h, x2 / w, y2 / h)


def build_msgs(item, bbox_info=None):
    """Build messages for LoT inference."""
    messages = [{"role": "user", "content": [{"type": "image", "image": item["image"]}]}]
    text = ""
    if bbox_info is not None:
        x1, y1, x2, y2 = bbox_info
        text += (
            f"<IMPORTANT_REGION> The image region "
            f"[{x1:.2f}, {y1:.2f}, {x2:.2f}, {y2:.2f}] "
            f"(normalized coordinates) is most relevant. "
            f"Focus your attention on this area. </IMPORTANT_REGION>\n\n"
        )
    text += f'{item["prompt"]}\n{REASONING_TAIL}'
    messages[0]["content"].append({"type": "text", "text": text})
    return messages


class VisAttentionExtractor:
    """
    Extract attention + sink scores from one forward pass.
    Matches original LoT (retrieval.py:1096-1449).
    """

    def __init__(self, model, processor, sink_dims, model_type="qwen2_5_vl"):
        self.model = model
        self.processor = processor
        self.sink_dims = sink_dims  # pre-computed SINK_DIMS for this model
        self.model_type = model_type
        from TTA.trainer.model_utils import MODEL_REGISTRY
        self._attn_class = MODEL_REGISTRY[model_type]["attention_class"]
        self._decoder_class = MODEL_REGISTRY[model_type]["decoder_layer_class"]
        self.vis_ranges = []
        self._hooks = []

    def _find_layer_idx(self, module_name):
        parts = module_name.split(".")
        for i, p in enumerate(parts):
            if p == "layers" and i + 1 < len(parts):
                try:
                    return int(parts[i + 1])
                except ValueError:
                    pass
        return -1

    def register(self, input_ids):
        """Register hooks on attention and decoder layers."""
        batch_size = input_ids.size(0)
        device = next(self.model.parameters()).device
        self.vis_ranges = find_vis_token_range(input_ids, self.processor)
        # Convert (0,0) to None for no-vis-token samples
        self.vis_ranges = [
            vr if vr != (0, 0) else None for vr in self.vis_ranges
        ]

        # Per-batch accumulators
        self.attn_sum = [None for _ in range(batch_size)]
        self.attn_count = [0 for _ in range(batch_size)]
        self.sink_sum = [None for _ in range(batch_size)]
        self.sink_count = [0 for _ in range(batch_size)]
        self.hidden_norms_sum = [None for _ in range(batch_size)]
        self.hidden_norms_count = [0 for _ in range(batch_size)]

        self._hooks = []
        for name, mod in self.model.named_modules():
            cls = mod.__class__.__name__
            idx = self._find_layer_idx(name)
            if self._attn_class in cls and idx is not None and 20 <= idx < 30:
                self._hooks.append(mod.register_forward_hook(self._make_attn_hook(idx, device)))
            if self._decoder_class in cls and idx is not None and 20 <= idx < 30:
                self._hooks.append(mod.register_forward_hook(self._make_sink_hook(idx, device)))

    def _make_attn_hook(self, layer_idx, device):
        """Hook to collect attention from LAST query token to visual tokens.

        Original paper (retrieval.py:1236-1249):
          entity_to_vision = att_tensor[0, :, :, vis_start+1:vis_end]
          per_head = entity_to_vision.mean(dim=1)   # average over query tokens
          mean = per_head.mean(dim=0)                # average over heads → [N_vis]
        """
        def hook(module, input, output):
            if not (isinstance(output, tuple) and len(output) == 2):
                return
            attn_w = output[1]
            if attn_w is None or attn_w.dim() != 4 or attn_w.shape[2] <= 1:
                return
            for i, vr in enumerate(self.vis_ranges):
                if vr is None:
                    continue
                vis_start, vis_end = vr
                if attn_w.shape[3] < vis_end:
                    continue
                # Use last query token → visual tokens (like original: entity indexes)
                # Original uses entity token range; we use last query position
                # Use last query token → visual tokens
                # Original paper uses entity tokens; fallback is last token (-1)
                q_end = attn_w.shape[2]
                q_start = max(vis_end, q_end - 1)
                if q_end <= q_start:
                    continue
                try:
                    # Extract: query_tokens → visual_tokens attention
                    q_to_vis = attn_w[i, :, q_start:q_end, vis_start:vis_end]  # [H, q_len, N_vis]
                    # Average over query tokens → [H, N_vis], then over heads → [N_vis]
                    per_head = q_to_vis.mean(dim=1)    # [H, N_vis] (original line 1244)
                    mean_over_heads = per_head.mean(dim=0)  # [N_vis] (original line 1245)
                    if self.attn_sum[i] is None:
                        self.attn_sum[i] = mean_over_heads
                    else:
                        self.attn_sum[i] = self.attn_sum[i] + mean_over_heads
                    self.attn_count[i] += 1
                except RuntimeError:
                    pass
        return hook

    def _make_sink_hook(self, layer_idx, device):
        """Hook to collect sink scores from hidden states.

        Original paper (retrieval.py:1251-1270):
          sink_vals = vis_hidden[:, sink_dims_list]
          max_sink_val = sink_vals.abs().max(dim=1).values
          sink_score = max_sink_val / (rms + 1e-6)

        Note: Qwen3 decoder layer returns raw Tensor (not tuple),
              Qwen2.5 may return tuple. Handle both.
        """
        def hook(module, input, output):
            if isinstance(output, tuple):
                hs = output[0]
            else:
                hs = output  # Qwen3: decoder layer returns Tensor directly
            if hs.size(1) <= 1:
                return
            for i, vr in enumerate(self.vis_ranges):
                if vr is None:
                    continue
                vis_start, vis_end = vr
                if hs.size(1) < vis_end:
                    continue
                vis_h = hs[i, vis_start:vis_end, :]  # [N_vis, hidden_dim]

                # Original LoT sink (retrieval.py:1262-1265):
                if self.sink_dims and len(self.sink_dims) > 0:
                    dims_t = torch.tensor(self.sink_dims, device=hs.device, dtype=torch.long)
                    valid_dims = dims_t[dims_t < vis_h.size(1)]
                    if len(valid_dims) > 0:
                        sink_vals = vis_h[:, valid_dims]          # [N_vis, n_dims]
                        max_sink_val = sink_vals.abs().max(dim=-1).values  # [N_vis]
                    else:
                        max_sink_val = torch.zeros(vis_h.size(0), device=hs.device)
                else:
                    max_sink_val = torch.zeros(vis_h.size(0), device=hs.device)
                rms = torch.sqrt(vis_h.pow(2).mean(dim=-1))      # [N_vis]
                sink_score = max_sink_val / (rms + 1e-6)         # [N_vis]

                if self.sink_sum[i] is None:
                    self.sink_sum[i] = sink_score
                else:
                    self.sink_sum[i] = self.sink_sum[i] + sink_score
                self.sink_count[i] += 1

                # Also collect hidden state norms
                norms = torch.norm(vis_h, dim=-1) / math.sqrt(vis_h.size(-1))
                if self.hidden_norms_sum[i] is None:
                    self.hidden_norms_sum[i] = norms
                else:
                    self.hidden_norms_sum[i] = self.hidden_norms_sum[i] + norms
                self.hidden_norms_count[i] += 1
        return hook

    def unregister(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    @torch.no_grad()
    def extract(self, inputs):
        self.unregister()
        self.register(inputs["input_ids"])
        self.model(**inputs, output_attentions=True)
        self.unregister()

    def get_per_sample_data(self, input_ids, batch_size, grid_thw=None):
        """Get per-sample attention + sink data.

        Returns list of dicts with keys:
          - attn_map: [N_vis] normalized attention (after sink filter)
          - sink_scores: [N_vis] sink scores
          - vis_start, vis_end: token boundaries
        """
        results = []
        for i in range(batch_size):
            vr = self.vis_ranges[i]
            if vr is None:
                results.append(None)
                continue
            vis_start, vis_end = vr
            num_vis = vis_end - vis_start

            # Aggregate attention over layers
            attn = self.attn_sum[i]
            if attn is not None and self.attn_count[i] > 0:
                attn = attn / self.attn_count[i]
            else:
                results.append(None)
                continue

            # Aggregate sink scores over layers
            sink_scores = self.sink_sum[i]
            if sink_scores is not None and self.sink_count[i] > 0:
                sink_scores = sink_scores / self.sink_count[i]
            else:
                sink_scores = torch.zeros(num_vis, device=attn.device)

            # Aggregate hidden norms
            hidden_norms = self.hidden_norms_sum[i]
            if hidden_norms is not None and self.hidden_norms_count[i] > 0:
                hidden_norms = hidden_norms / self.hidden_norms_count[i]
            else:
                hidden_norms = torch.ones(num_vis, device=attn.device)

            results.append({
                "attn": attn.detach().cpu().float().numpy(),
                "sink_scores": sink_scores.detach().cpu().float().numpy(),
                "hidden_norms": hidden_norms.detach().cpu().float().numpy(),
                "vis_start": vis_start,
                "vis_end": vis_end,
                "num_vis": num_vis,
            })
        return results


def compute_bbox(data, image_size, grid_thw=None, tau_pct=25, beta=2.0):
    """Compute bbox from attention map with sink filtering.

    Matches original paper (retrieval.py:1307-1449):
    1. Reshape attention to grid
    2. Filter sink tokens by percentile
    3. Mark border tokens as sinks
    4. Normalize, resize to image, compute weighted centroid bbox
    """
    if data is None:
        return None
    attn = data["attn"]
    sink_scores = data["sink_scores"]
    num_vis = data["num_vis"]

    if attn.sum() < 1e-8:
        return None

    # Determine grid shape — matching original paper (retrieval.py:1317-1339)
    if grid_thw is not None:
        # image_grid_thw gives (tiled_height, tiled_width) before patch merging
        # Actual visual tokens may differ due to patch merging (e.g., 32x32 grid → 16x16 after 2x2 patches)
        h_thw, w_thw = int(grid_thw[1]), int(grid_thw[2])
        expected_total = h_thw * w_thw
        if num_vis * 4 == expected_total:
            h_grid, w_grid = h_thw // 2, w_thw // 2   # 2x2 patch merge
        elif num_vis * 2 == expected_total:
            h_grid, w_grid = h_thw, w_thw // 2         # 1x2 patch merge
        elif num_vis == expected_total:
            h_grid, w_grid = h_thw, w_thw              # 1x1 (no merge)
        else:
            # Fallback: sqrt approximation
            side = int(math.sqrt(num_vis))
            h_grid, w_grid = side, side
            while h_grid * w_grid != num_vis and h_grid > 0:
                h_grid -= 1
                w_grid = num_vis // h_grid
            if h_grid <= 0:
                return None
    else:
        # sqrt approximation (no grid_thw available)
        gw = int(math.sqrt(num_vis))
        gh = num_vis // gw
        while gh * gw != num_vis and gh > 0:
            gh -= 1
            gw = num_vis // gh
        if gh <= 0:
            return None
        h_grid, w_grid = gh, gw

    try:
        attn_map = attn.reshape(h_grid, w_grid)
        if sink_scores is not None and len(sink_scores) == num_vis:
            sink_map = sink_scores.reshape(h_grid, w_grid)
        else:
            sink_map = np.zeros((h_grid, w_grid))
    except ValueError:
        return None

    # ── Sink filtering (retrieval.py:1344-1362) ──
    # 1. Threshold by percentile
    actual_threshold = np.percentile(sink_map, tau_pct)
    is_sink = sink_map >= actual_threshold

    # 2. Mark border tokens as sinks (first/last 2 rows and columns)
    if is_sink.shape[0] > 4 and is_sink.shape[1] > 4:
        is_sink[0:2, :] = True
        is_sink[-2:, :] = True
        is_sink[:, 0:2] = True
        is_sink[:, -2:] = True

    # Zero out sink tokens
    attn_map_filtered = attn_map.copy()
    attn_map_filtered[is_sink] = 0.0
    if attn_map_filtered.max() > 0:
        attn_map_filtered = attn_map_filtered / attn_map_filtered.max()
    else:
        return None  # all tokens are sinks, can't compute bbox

    # Resize to image dimensions (original paper: cv2.resize)
    import cv2
    target_size = (image_size[0], image_size[1])
    attn_map_resized = cv2.resize(attn_map_filtered, target_size, interpolation=cv2.INTER_CUBIC)

    # Weighted centroid bbox (retrieval.py:1370-1376)
    bbox = extract_bbox_weighted_centroid(attn_map_resized, std_multiplier=beta)

    return {
        "bbox": bbox,
        "attn_map_raw": attn_map,
        "attn_map_filtered": attn_map_filtered,
        "is_sink": is_sink,
    }


class LoTTrainer:
    """LoT trainer matching original paper implementation."""

    def __init__(self, config, dataset, model_type=None):
        self.config = config
        self.dataset = dataset

        from transformers import AutoProcessor
        from TTA.trainer.model_utils import detect_model_type, get_model_class

        model_path = config.vllm.reasoning_model
        self.processor = AutoProcessor.from_pretrained(
            model_path, dtype=torch.bfloat16)
        self.processor.tokenizer.padding_side = "left"
        self.model_type = model_type or detect_model_type(model_path)
        ModelClass = get_model_class(self.model_type)
        self.model = ModelClass.from_pretrained(
            model_path, dtype=torch.bfloat16,
            device_map={"": 0}, output_attentions=True,
            attn_implementation="eager")
        self.model.eval()
        # Force output_attentions at config level (ensures attention returned)
        self.model.config.output_attentions = True

        # Get model short name for SINK_DIMS lookup
        model_short = model_path.rstrip("/").split("/")[-1]
        self.sink_dims = SINK_DIMS_MAP.get(model_short, [0])
        print(f"[LoT] SINK_DIMS for {model_short}: {self.sink_dims}")

        self.max_tokens = config.vllm.max_response_tokens
        self.extractor = VisAttentionExtractor(
            self.model, self.processor, self.sink_dims, self.model_type)
        self.save_path = os.path.join(
            "Run", config.task, config.experiment_name, "predictions.jsonl")
        self.completed_set = set()
        if os.path.exists(self.save_path):
            with open(self.save_path) as f:
                for line in f:
                    try:
                        d = json.loads(line)
                        if "question" in d:
                            self.completed_set.add(d["question"])
                    except:
                        pass
            print(f"[LoT] Found {len(self.completed_set)} already completed samples")

    def _process_inputs(self, msgs, images_pil):
        texts = [self.processor.apply_chat_template(
            m, tokenize=False, add_generation_prompt=True) for m in msgs]
        has_images = any(img is not None for img in images_pil)
        if has_images:
            inputs = self.processor(
                text=texts, images=images_pil, return_tensors="pt", padding=True)
        else:
            inputs = self.processor(text=texts, return_tensors="pt", padding=True)
        return {k: v.to(self.model.device) for k, v in inputs.items()}

    def forward_batch(self, chunk):
        """One batch: extract attention → compute bbox → generate with bbox."""
        gts = [x["answer"] for x in chunk]
        images_pil = [item.get("image") for item in chunk]
        image_sizes = [img.size for img in images_pil if img is not None]

        # ── Step 1: First forward — collect attention + sink scores ──
        msgs_plain = [build_msgs(item) for item in chunk]
        inputs1 = self._process_inputs(msgs_plain, images_pil)
        grid_thw = inputs1.get("image_grid_thw")

        self.extractor.extract(inputs1)
        per_sample = self.extractor.get_per_sample_data(
            inputs1["input_ids"], len(chunk), grid_thw)

        # ── Step 2: Compute bbox from attention ──
        bboxes = []
        for i in range(len(chunk)):
            img_size = image_sizes[i] if i < len(image_sizes) else (512, 512)
            g_thw = grid_thw[i] if grid_thw is not None else None
            result = compute_bbox(
                per_sample[i], img_size,
                grid_thw=g_thw, tau_pct=LOT_SINK_PERCENTILE, beta=LOT_BBOX_BETA)
            bboxes.append(result)

        # ── Step 3: Second forward with bbox prompt ──
        msgs_h = [build_msgs(item, bb["bbox"] if bb else None)
                  for item, bb in zip(chunk, bboxes)]
        inputs2 = self._process_inputs(msgs_h, images_pil)

        with torch.no_grad():
            gen = self.model.generate(
                **inputs2, max_new_tokens=self.max_tokens, do_sample=False,
                pad_token_id=self.processor.tokenizer.eos_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id)

        responses = self.processor.batch_decode(
            gen[:, inputs2["input_ids"].shape[1]:], skip_special_tokens=True)
        scores = evaluate_math(responses, gts)

        with open(self.save_path, "a") as f:
            for i, item in enumerate(chunk):
                record = {
                    "question": item["prompt"],
                    "ground_truth": item["answer"],
                    "response": responses[i] if i < len(responses) else "",
                    "correct": bool(scores[i]) if i < len(scores) else False,
                    "bbox": bboxes[i]["bbox"] if bboxes[i] is not None else None,
                    "n_sink_tokens": int(per_sample[i]["sink_scores"].sum()) if per_sample[i] is not None else 0,
                }
                f.write(json.dumps(record) + "\n")

        return {"score_lot": np.mean(scores)}

    def fit(self):
        bs = getattr(self.config.vllm, "inference_bs", 1)
        remaining = [item for item in self.dataset
                     if item["prompt"] not in self.completed_set]
        chunks = [remaining[i:i+bs] for i in range(0, len(remaining), bs)]
        pbar = tqdm(chunks, desc=f"LoT R{getattr(self.config, 'rank', 0)}")
        all_scores = []
        for chunk in chunks:
            try:
                result = self.forward_batch(chunk)
                all_scores.append(result["score_lot"])
                pbar.update(1)
                pbar.set_postfix(
                    {"acc": f"{np.mean(all_scores):.3f}" if all_scores else 0})
            except torch.cuda.OutOfMemoryError as e:
                print(f"OOM: {e}")
                torch.cuda.empty_cache()
                continue
            except Exception as e:
                print(f"Error: {e}")
                continue
        pbar.close()
        final_score = np.mean(all_scores) if all_scores else 0.0
        print(f"[LoT] Final score: {final_score:.4f}")
        return {"score_lot": float(final_score)}
