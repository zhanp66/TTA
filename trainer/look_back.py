"""
Look-Back — standalone trainer (vLLM).

"Implicit Visual Re-focusing in MLLM Reasoning"

Uses trained Look-Back models (or base models with Look-Back prompt format).
The full user prompt is provided by TTA.data_utils.

Two modes:
  - "back": standard Look-Back prompt
  - "semantic": semantic-level visual re-focusing variant
  - "solution": solution-level visual re-focusing variant

Reference: https://arxiv.org/abs/2507.03019
"""

import math
import os
import numpy as np
from tqdm import tqdm
from tabulate import tabulate
from vllm import LLM, SamplingParams
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info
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


def build_back_prompt(question, processor, image=None, mode="back"):
    """Build Look-Back prompt from the dataset-provided full prompt."""
    if image is not None:
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image,
                        "min_pixels": 224 * 224,
                        "max_pixels": 512 * 512,
                    },
                    {"type": "text", "text": question},
                ],
            },
        ]
        prompt_str = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, _ = process_vision_info(messages)
        return {"prompt": prompt_str, "multi_modal_data": {"image": image_inputs}}
    else:
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": question},
        ]
        return processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


class LookBackTrainer:
    """Standalone Look-Back trainer using vLLM with back-mode prompt format.

    Config options:
        lookback_model: optional path to trained Look-Back model
        lookback_mode: "back" (default), "semantic", "solution"
    """

    def __init__(self, config, dataset):
        self.config = config
        self.dataset = dataset

        model_path = getattr(config, "lookback_model", None) or config.vllm.reasoning_model
        self.mode = getattr(config, "lookback_mode", "back")

        gpu_mem = getattr(config.vllm, "gpu_memory_utilization", 0.8)
        tp = config.vllm.tensor_parallel_size

        # vLLM internally spawns engine processes; ensure spawn mode
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

        self.model = LLM(
            model=model_path,
            tensor_parallel_size=tp,
            gpu_memory_utilization=gpu_mem,
            trust_remote_code=True,
            max_model_len=config.vllm.max_model_len,
            limit_mm_per_prompt={"image": 3},
        )
        self.processor = AutoProcessor.from_pretrained(model_path, max_pixels=1204224)

    def forward_batch(self, chunk):
        sampling_params = SamplingParams(
            max_tokens=self.config.vllm.max_response_tokens,
            temperature=self.config.vllm.temperature,
            top_p=self.config.vllm.top_p,
            n=self.config.vllm.n,
        )
        llm_inputs = [
            build_back_prompt(x["prompt"], self.processor, x.get("image"), self.mode)
            for x in chunk
        ]
        outputs = self.model.generate(llm_inputs, sampling_params, use_tqdm=False)
        responses = [o.outputs[0].text for o in outputs]
        gts = [x["answer"] for x in chunk]
        return evaluate_math(responses, gts), responses

    def fit(self):
        bs = self.config.vllm.inference_bs
        num_batches = math.ceil(len(self.dataset) / bs)
        all_scores = []

        pbar = tqdm(total=num_batches, desc=f"LookBack R{self.config.rank}", position=0)
        for chunk in batched(self.dataset, bs):
            batch_scores, _ = self.forward_batch(chunk)
            all_scores.extend(batch_scores)
            pbar.update(1)
        pbar.close()

        final_score = round(np.mean(all_scores), 6)
        info = {
            "dataset": self.config.dataset.dataset_type,
            "model": self.config.vllm.reasoning_model,
            "LenDataset": len(all_scores),
            "score_look_back": final_score,
            "mode": self.mode,
        }
        print(tabulate([[k, v] for k, v in info.items()],
                       headers=["Experiment Result", "Value"], tablefmt="grid"))
        return info
