"""HF generate-based sourceonly trainer — matches vLLM sourceonly settings.
Key fixes vs old CVPR baseline (7.89%):
  1. padding_side='left' — critical for batch autoregressive generation
  2. system message "You are a helpful assistant."
  3. Image resolution constrained: min_pixels=224*224, max_pixels=512*512
新增功能：提取输入编码阶段的所有层 hidden states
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
                output_hidden_states=True,       # 开启 hidden states 返回
                return_dict_in_generate=True,   
            )

        generated_ids = gen.sequences
        prompt_len = inputs["input_ids"].shape[1]

        # ── 保存编码阶段（prefill）的 hidden states ──
        # gen.hidden_states[0] = 第一个 decode step 时各层的 hidden states
        # gen.hidden_states[0][-1] = 最后层在预填完成后的输出，形状 (batch, seq_len, hidden_dim)
        prefill_hs = gen.hidden_states[0]   # Last Hidden State（最终隐藏层）
        pooling_l = gen.hidden_states[1]    #Pooler Output（池化层输出）
        all_l = gen.hidden_states[2]    #Hidden States（全部隐藏层）
        print("\n" + "=" * 60)
        print(f"[Hidden States] batch_size={len(chunk)}, 模型总层数={len(prefill_hs)}")
        for layer_idx in [0, 1, 2, -1]:  # 只打几层示例
            tag = "embed" if layer_idx == 0 else f"layer {layer_idx}"
            if layer_idx >= len(prefill_hs):
                continue
            s = prefill_hs[layer_idx].shape
            print(f"  {tag:>10s}: {list(s)}  (batch, seq_len, hidden_dim)")
        print(f"  输入 prompt token 数: {prompt_len}")
        print("=" * 60 + "\n")

        # ── 保存 .pt 文件（第一层的 hidden states，全量 or 简单保存） ──
        save_dir = f"logs/hidden_states/{self.config.experiment_name}"
        os.makedirs(save_dir, exist_ok=True)
        for sample_idx in range(min(len(chunk), 5)):  # 只存前5条
            # 保存所有层的 per-sample hidden states
            per_sample_hs = [prefill_hs[layer][sample_idx:sample_idx+1].cpu()  # (1, seq_len, hidden_dim)
                             for layer in range(len(prefill_hs))]
            pt_path = os.path.join(save_dir, f"sample_{sample_idx}_prefill_hs.pt")
            torch.save(per_sample_hs, pt_path)

        responses = self.processor.batch_decode(
            generated_ids[:, prompt_len:], skip_special_tokens=True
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
                # hidden states 不参与平均统计，只统计数值类指标
                if k != "all_hidden_states":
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