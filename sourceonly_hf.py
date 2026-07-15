"""HF generate-based sourceonly trainer — matches vLLM sourceonly settings.

Key fixes vs old CVPR baseline (7.89%):
  1. padding_side='left' — critical for batch autoregressive generation
  2. system message "You are a helpful assistant."
  3. Image resolution constrained: min_pixels=224*224, max_pixels=512*512
"""

import torch
import math
import numpy as np
import os, json
from tqdm import tqdm
from tabulate import tabulate
from transformers import AutoProcessor
from TTA.trainer.model_utils import get_model_class, detect_model_type
from mathruler.grader import grade_answer, extract_boxed_content


def build_messages(item):
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": [
            {"type": "image", "image": item["image"],
             "min_pixels": 224 * 224, "max_pixels": 512 * 512},
            {"type": "text", "text": item["prompt"]},
        ]},
    ]
    return messages


def batched(lst, batch_size):
    for i in range(0, len(lst), batch_size):
        yield lst[i:i + batch_size]


def evaluate_math(predicts, gts):
    scores = []
    for pred, gt in zip(predicts, gts):
        pred_ans = extract_boxed_content(pred)
        if isinstance(gt, list):
            r = any(grade_answer(pred_ans, single_gt) for single_gt in gt)
        else:
            r = grade_answer(pred_ans, gt)
        scores.append(r)
    return scores


class HFSourceonlyTrainer:
    """HF generate baseline matching vLLM sourceonly settings."""

    def __init__(self, config, dataset, model_type=None):
        self.config = config
        self.dataset = dataset

        model_path = config.vllm.reasoning_model
        self.model_type = model_type or detect_model_type(model_path)
        self.processor = AutoProcessor.from_pretrained(model_path, max_pixels=1204224)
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

        self.save_path = os.path.join("logs", "predictions",
                                      f"{config.experiment_name}_predictions.jsonl")
        self.completed_set = _load_completed_set(self.save_path)
        if self.completed_set:
            print(f"[R{self.config.rank}] Found {len(self.completed_set)} already completed samples, will skip", flush=True)
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)

    def _batch_inputs(self, msgs_list):
        texts = [self.processor.apply_chat_template(
            m, tokenize=False, add_generation_prompt=True) for m in msgs_list]
        images = []
        for msgs in msgs_list:
            img = None
            for c in msgs[-1]["content"]:
                if isinstance(c, dict) and c.get("type") == "image":
                    img = c["image"]
                    break
            images.append(img)
        inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True)
        return {k: v.to(self.model.device) for k, v in inputs.items()}

    def forward_batch(self, chunk):
        msgs_list = [build_messages(item) for item in chunk]
        inputs = self._batch_inputs(msgs_list)

        with torch.no_grad():
            gen = self.model.generate(
                **inputs,
                max_new_tokens=self.max_tokens,
                do_sample=False,
                pad_token_id=self.processor.tokenizer.eos_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
            )

        responses = self.processor.batch_decode(
            gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )

        gts = [x["answer"] for x in chunk]
        scores = evaluate_math(responses, gts)

        with open(self.save_path, "a") as f:
            for i, item in enumerate(chunk):
                record = {
                    "question": item["prompt"],
                    "ground_truth": item["answer"],
                    "response": responses[i] if i < len(responses) else "",
                    "correct": bool(scores[i]) if i < len(scores) else False,
                }
                f.write(json.dumps(record) + "\n")

        return {"score": np.mean(scores)}

    def fit(self):

        bs = getattr(self.config.vllm, "inference_bs", 1)

        # Filter out already completed samples (resume support)
        remaining = [item for item in self.dataset if item["prompt"] not in self.completed_set]
        skipped = len(self.dataset) - len(remaining)
        if skipped > 0:
            print(f"[R{self.config.rank}] Skipping {skipped}/{len(self.dataset)} already completed samples", flush=True)
        num_batches = math.ceil(len(remaining) / bs)
        agg = {}
        pbar = tqdm(total=num_batches, desc=f"HF-sourceonly R{self.config.rank}", position=0)

        for chunk in batched(remaining, bs):
            res = self.forward_batch(chunk)
            for k, v in res.items():
                agg.setdefault(k, []).append(v)
            pbar.update(1)
        pbar.close()

        info = {"dataset": self.config.dataset.dataset_type,
                "model": self.config.vllm.reasoning_model,
                "Score:": round(np.mean(agg["score"]), 6),
                "LenDataset": len(self.dataset)}
        print(tabulate([[k, v] for k, v in info.items()],
                    headers=["Experiment Result", "Value"], tablefmt="grid"))
        return info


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

