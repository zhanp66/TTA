import json
import os
from vllm import LLM, SamplingParams
from transformers import AutoProcessor # Tokenizer + Image Processor + Feature Aligner 的组合体
from qwen_vl_utils import process_vision_info
from tqdm import tqdm
import math
import numpy as np
from tabulate import tabulate
from mathruler.grader import grade_answer, extract_boxed_content



Caption_prompt = '''
Generate an extremely detailed caption for this image, describing every visible element with precision. ' \
'Include: All objects (e.g. bottle, phone, animals, ...) Exact text (e.g. content, font style, size, color, orientation,) ' \
'Spatial layout (e.g. distances between objects, depth ordering, angles) Lighting (e.g. direction, intensity, shadow details,' \
' reflections) Subtle details (e.g. brand logos, wear patterns, texture specifics) or any other important elements ' \
'you think are important. It doesn’t have to be long or complicated. Be accurate and sufficient. Don’t add information ' \
'that isn’t in the image. ' \
'''


def build_vllm_input(
    question: str,
    processor,
    image=None,        # 也可以传 PIL.Image；取决于你 process_image_vqa 支持啥
    caption=None,      # 纯文本推理时可传 caption（比如上一阶段生成的）
    caption_prompt=None,
):
    """
    返回：
      - 有 image: Dict[str, Any]  (vLLM multimodal request)
      - 无 image: str             (纯文本 prompt)
    """

    # ---- 1) 组装 user 文本内容（统一：caption + question + instruction）
    if caption is not None and caption != "":
        user_text = (
            f"Image description:\n{caption}\n\n"
            f"Question:\n{question}"
        )
    else:
        user_text = question

    # ---- 2) 按是否有 image 构造 messages
    if image is not None:
        # 多模态：image + text（这里你原来写死 caption_prompt，我保留参数让你可控）
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image,  # 已有函数：path -> PIL.Image 等
                        "min_pixels": 224 * 224,
                        "max_pixels": 512*512,
                    },
                    {"type": "text", "text": caption_prompt if caption_prompt is not None else user_text},
                ],
            },
        ]

        prompt_str = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        # 把图像从 messages 里解析成 vLLM 需要的 multi_modal_data
        image_inputs, _ = process_vision_info(messages)
        # print(prompt_str)
        # print('-' * 100, image_inputs)
        return {
            "prompt": prompt_str,
            "multi_modal_data": {"image": image_inputs},
        }

    else:
        # 纯文本：不要用 [{"type":"text"}]，直接字符串最稳
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": user_text},
        ]
        # print(messages)
        # print('-' * 100)
        prompt_str = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        return prompt_str
    

def load_model(model_path, max_model_len, tensor_parallel_size):
    vllm = LLM(
        model=model_path, 
        tensor_parallel_size=tensor_parallel_size,   # 先单卡跑，吞吐通常更好
        gpu_memory_utilization=0.8,
        trust_remote_code=True,
        max_model_len=max_model_len,
        enforce_eager=True,
        limit_mm_per_prompt={"image": 3}
    )
    processor = AutoProcessor.from_pretrained(model_path, max_pixels = 1204224)
    return vllm, processor


def batched(lst, batch_size: int):
    for i in range(0, len(lst), batch_size):
        yield lst[i:i + batch_size] # bs=1，返回也是一个list


def evaluation_math_vqa(predicts, gts):
    scores = []
    for pred, gt in zip(predicts, gts):
        pred_ans = extract_boxed_content(pred)

        if isinstance(gt, list):
            r = any(grade_answer(pred_ans, single_gt) for single_gt in gt)
        else:
            r = grade_answer(pred_ans, gt)

        scores.append(r)
    return scores



class InferenceOnlyTrainer:
    def __init__(self, config, dataset, model_type=None):
        self.config = config
        self.dataset = dataset
        self.model_reasoning, self.processor_reasoning = load_model(
            config.vllm.reasoning_model, config.vllm.max_model_len, 
            tensor_parallel_size=config.vllm.tensor_parallel_size)
        self.global_step = 0
        model_short = config.vllm.reasoning_model.rstrip("/").split("/")[-1].replace("-Instruct", "")
        self.save_path = os.path.join("Run", config.task, model_short, config.dataset.dataset_type, "predictions.jsonl")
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
            print(f"[SourceOnly] Found {len(self.completed_set)} already completed samples", flush=True)
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)

    def forward_inference(self, chunk):
        sampling_params = SamplingParams(
        max_tokens=self.config.vllm.max_response_tokens,      # ← 输出硬上限
        temperature=self.config.vllm.temperature,
        top_p=self.config.vllm.top_p,
        n=self.config.vllm.n
        )

        llm_inputs = [build_vllm_input(
            question=x['prompt'],
            processor=self.processor_reasoning,
            image=x['image'],
            caption=None,
            caption_prompt=None,
        ) for x in chunk]

        outputs = self.model_reasoning.generate(llm_inputs, sampling_params, use_tqdm=False)
        responses = [o.outputs[0].text for o in outputs]
        return responses
    def fit(self):
        dataset = self.dataset
        bs = self.config.vllm.inference_bs

        remaining = [item for item in dataset if item["prompt"] not in self.completed_set]
        skipped = len(dataset) - len(remaining)
        if skipped > 0:
            print(f"[SourceOnly] Skipping {skipped}/{len(dataset)} already completed samples", flush=True)
        if not remaining:
            print("[SourceOnly] All samples already completed", flush=True)
            existing_scores = []
            with open(self.save_path) as sf:
                for line in sf:
                    try:
                        d = json.loads(line)
                        if "correct" in d:
                            existing_scores.append(1.0 if d["correct"] else 0.0)
                    except:
                        pass
            if existing_scores:
                final = np.mean(existing_scores)
                print(f"[SourceOnly] Computed score from {len(existing_scores)} existing predictions: {final:.4f}", flush=True)
                return {"dataset": self.config.dataset.dataset_type, "accuracy": final}
            else:
                return {"dataset": self.config.dataset.dataset_type, "accuracy": 0.0}

        num_batches = math.ceil(len(remaining) / bs)

        main_tqdm = tqdm(
            total=num_batches,
            desc=f"Rank {self.config.rank} {self.config.experiment_name}",
            position=self.config.rank,
            dynamic_ncols=True,
            leave=True,
            disable=(self.config.rank != 0),
        )
        print("Dataset: {}, Samples: {}, BS: {}".format(
            self.config.dataset.dataset_type, len(remaining), bs), flush=True)

        scores = []
        for chunk in batched(remaining, bs):
            responses = self.forward_inference(chunk)
            gts = [x["answer"] for x in chunk]
            score = evaluation_math_vqa(responses, gts)
            scores.extend(score)
            self.global_step += len(chunk)
            main_tqdm.update(1)

            with open(self.save_path, "a") as f:
                for i in range(len(chunk)):
                    record = {
                        "question": chunk[i]["prompt"],
                        "ground_truth": chunk[i]["answer"],
                        "response": responses[i] if i < len(responses) else "",
                        "correct": bool(score[i]) if i < len(score) else False,
                    }
                    f.write(json.dumps(record) + "\n")

        final_result = np.mean(scores)
        train_infos = {
            "dataset": self.config.dataset.dataset_type,
            "reasoning_model": self.config.vllm.reasoning_model,
            "LenDataset": len(scores),
            "Score_sourceonly": final_result,
        }

        main_tqdm.close()

        return train_infos
