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
'you think are important. It doesn't have to be long or complicated. Be accurate and sufficient. Don't add information ' \
'that isn't in the image. ' \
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

    print(f"  [DEBUG build_vllm_input] question (前100字): {str(question)[:100]}")
    print(f"  [DEBUG build_vllm_input] caption 有无: {'有' if caption else '无'}")
    print(f"  [DEBUG build_vllm_input] image 有无: {'有' if image is not None else '无'}")
    print(f"  [DEBUG build_vllm_input] user_text (前100字): {user_text[:100]}")

    # ---- 2) 按是否有 image 构造 messages
    if image is not None:
        # 多模态：image + text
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

        print(f"  [DEBUG build_vllm_input] messages 结构: system + user(1个image + 1个text)")
        print(f"  [DEBUG build_vllm_input] image 的类型: {type(image)}")
        if hasattr(image, 'mode'):
            print(f"  [DEBUG build_vllm_input] image size: {image.size}, mode: {image.mode}")
        elif isinstance(image, str):
            print(f"  [DEBUG build_vllm_input] image path: {image[:80]}")

        prompt_str = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        print(f"  [DEBUG build_vllm_input] apply_chat_template 后 prompt_str (前150字): {prompt_str[:150]}")
        print(f"  [DEBUG build_vllm_input] prompt_str 总长度: {len(prompt_str)}")

        # 把图像从 messages 里解析成 vLLM 需要的 multi_modal_data
        image_inputs, _ = process_vision_info(messages)
        print(f"  [DEBUG build_vllm_input] image_inputs 类型: {type(image_inputs)}, 长度: {len(image_inputs) if isinstance(image_inputs, list) else 'N/A'}")
        return {
            "prompt": prompt_str,
            "multi_modal_data": {"image": image_inputs},
        }

    else:
        # 纯文本
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": user_text},
        ]
        print(f"  [DEBUG build_vllm_input] 纯文本模式，messages: {messages}")

        prompt_str = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        print(f"  [DEBUG build_vllm_input] 纯文本 prompt_str (前150字): {prompt_str[:150]}")
        return prompt_str


def load_model(model_path, max_model_len, tensor_parallel_size):
    print(f"\n{'='*60}")
    print(f"[DEBUG load_model] 开始加载模型...")
    print(f"[DEBUG load_model] model_path: {model_path}")
    print(f"[DEBUG load_model] max_model_len: {max_model_len}")
    print(f"[DEBUG load_model] tensor_parallel_size: {tensor_parallel_size}")
    print(f"{'='*60}")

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

    print(f"[DEBUG load_model] 模型加载完成！")
    print(f"[DEBUG load_model] processor 类型: {type(processor).__name__}")
    print(f"{'='*60}\n")
    return vllm, processor


def batched(lst, batch_size: int):
    for i in range(0, len(lst), batch_size):
        yield lst[i:i + batch_size]


def evaluation_math_vqa(predicts, gts):
    print(f"\n  [DEBUG evaluation_math_vqa] 开始评测...")
    print(f"  [DEBUG evaluation_math_vqa] 预测数量: {len(predicts)}, 答案数量: {len(gts)}")

    scores = []
    for i, (pred, gt) in enumerate(zip(predicts, gts)):
        pred_ans = extract_boxed_content(pred)

        print(f"\n  [DEBUG evaluation_math_vqa] === 第{i}条评测 ===")
        print(f"  [DEBUG] 模型原始输出(前200字): {pred[:200]}")
        print(f"  [DEBUG] extract_boxed_content 提取的答案: '{pred_ans}'")
        print(f"  [DEBUG] 标准答案: {gt}")

        if isinstance(gt, list):
            r = any(grade_answer(pred_ans, single_gt) for single_gt in gt)
        else:
            r = grade_answer(pred_ans, gt)

        print(f"  [DEBUG] 评分结果: {'✓ 正确' if r else '✗ 错误'}")
        scores.append(r)

    correct_count = sum(scores)
    print(f"\n  [DEBUG evaluation_math_vqa] 本 batch 正确率: {correct_count}/{len(scores)} = {correct_count/len(scores)*100:.1f}%")
    return scores



class InferenceOnlyTrainer:
    def __init__(self, config, dataset, model_type=None):
        print(f"\n{'#'*60}")
        print(f"# [Trainer __init__] 开始初始化 Trainer")
        print(f"{'#'*60}")
        print(f"[__init__] config.task: {config.task}")
        print(f"[__init__] config.dataset.dataset_type: {config.dataset.dataset_type}")
        print(f"[__init__] config.vllm.reasoning_model: {config.vllm.reasoning_model}")
        print(f"[__init__] config.vllm.inference_bs: {config.vllm.inference_bs}")

        self.config = config
        self.dataset = dataset

        print(f"[__init__] 输入数据 dataset 类型: {type(dataset)}")
        print(f"[__init__] 输入数据 dataset 长度: {len(dataset)} 条")
        if len(dataset) > 0:
            print(f"[__init__] 第 1 条样本的 keys: {list(dataset[0].keys())}")
            print(f"[__init__] 第 1 条样本的 'prompt' (前150字): {str(dataset[0].get('prompt', 'N/A'))[:150]}")
            print(f"[__init__] 第 1 条样本的 'answer': {dataset[0].get('answer', 'N/A')}")
            print(f"[__init__] 第 1 条样本的 'image' 类型: {type(dataset[0].get('image', 'N/A'))}")
            if hasattr(dataset[0].get('image'), 'mode'):
                print(f"[__init__] 第 1 条样本的 image size: {dataset[0]['image'].size}, mode: {dataset[0]['image'].mode}")

        self.model_reasoning, self.processor_reasoning = load_model(
            config.vllm.reasoning_model, config.vllm.max_model_len,
            tensor_parallel_size=config.vllm.tensor_parallel_size)
        self.global_step = 0

        model_short = config.vllm.reasoning_model.rstrip("/").split("/")[-1].replace("-Instruct", "")
        print(f"[__init__] 模型短名: {model_short}")

        self.save_path = os.path.join("Run", config.task, model_short, config.dataset.dataset_type, "predictions.jsonl")
        print(f"[__init__] 预测结果保存路径: {self.save_path}")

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
            print(f"[__init__] 已完成的样本数: {len(self.completed_set)}", flush=True)
        else:
            print(f"[__init__] 无已有预测记录，从头开始")
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)

        print(f"[__init__] Trainer 初始化完成！\n")

    def forward_inference(self, chunk):
        print(f"\n  {'~'*50}")
        print(f"  [forward_inference] 收到一个 chunk, 包含 {len(chunk)} 条样本")
        print(f"  [forward_inference] chunk[0]['prompt'] (前100字): {str(chunk[0]['prompt'])[:100]}")
        print(f"  [forward_inference] chunk[0]['answer']: {chunk[0].get('answer', 'N/A')}")
        print(f"  {'~'*50}")

        sampling_params = SamplingParams(
        max_tokens=self.config.vllm.max_response_tokens,      # ← 输出硬上限
        temperature=self.config.vllm.temperature,
        top_p=self.config.vllm.top_p,
        n=self.config.vllm.n
        )

        print(f"  [forward_inference] SamplingParams: max_tokens={sampling_params.max_tokens}, "
              f"temperature={sampling_params.temperature}, top_p={sampling_params.top_p}")

        print(f"  [forward_inference] 开始构建 vLLM 输入...")
        llm_inputs = [build_vllm_input(
            question=x['prompt'],
            processor=self.processor_reasoning,
            image=x['image'],
            caption=None,
            caption_prompt=None,
        ) for x in chunk]

        print(f"  [forward_inference] llm_inputs 构建完成，共 {len(llm_inputs)} 条")
        print(f"  [forward_inference] llm_inputs[0] 的 keys: {list(llm_inputs[0].keys())}")
        print(f"  [forward_inference] llm_inputs[0]['prompt'] (前200字): {llm_inputs[0]['prompt'][:200]}")
        print(f"  [forward_inference] llm_inputs[0]['multi_modal_data'] 的 keys: {list(llm_inputs[0]['multi_modal_data'].keys())}")
        img_data = llm_inputs[0]['multi_modal_data']['image']
        print(f"  [forward_inference] image 数据信息: type={type(img_data)}, len={len(img_data) if isinstance(img_data, (list, tuple)) else 'N/A'}")

        print(f"  [forward_inference] 调用 vLLM model.generate() 进行推理...")
        outputs = self.model_reasoning.generate(llm_inputs, sampling_params, use_tqdm=False)

        print(f"  [forward_inference] vLLM 推理完成，共 {len(outputs)} 条输出")
        for i, o in enumerate(outputs):
            print(f"  [forward_inference]   output[{i}] 文本(前150字): {o.outputs[0].text[:150]}")
            print(f"  [forward_inference]   output[{i}] 长度: {len(o.outputs[0].text)} 字符, "
                  f"finish_reason: {o.outputs[0].finish_reason}")

        responses = [o.outputs[0].text for o in outputs]
        return responses

    def fit(self):
        print(f"\n{'#'*60}")
        print(f"# [Trainer fit] 开始执行 fit()")
        print(f"{'#'*60}")

        dataset = self.dataset
        bs = self.config.vllm.inference_bs

        print(f"[fit] 数据集总量: {len(dataset)} 条")
        print(f"[fit] Batch size: {bs}")

        remaining = [item for item in dataset if item["prompt"] not in self.completed_set]
        skipped = len(dataset) - len(remaining)
        if skipped > 0:
            print(f"[fit] 跳过 {skipped}/{len(dataset)} 条已完成的样本", flush=True)
        print(f"[fit] 实际需要处理的样本数: {len(remaining)} 条")

        if not remaining:
            print("[fit] 所有样本已完成，从已有记录计算得分", flush=True)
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
                print(f"[fit] 从 {len(existing_scores)} 条已有记录计算的得分: {final:.4f}", flush=True)
                return {"dataset": self.config.dataset.dataset_type, "accuracy": final}
            else:
                print(f"[fit] 无有效记录，返回 0.0", flush=True)
                return {"dataset": self.config.dataset.dataset_type, "accuracy": 0.0}

        num_batches = math.ceil(len(remaining) / bs)
        print(f"[fit] 总 batch 数: {num_batches} (每batch {bs} 条, 最后一批可能不足)")

        main_tqdm = tqdm(
            total=num_batches,
            desc=f"Rank {self.config.rank} {self.config.experiment_name}",
            position=self.config.rank,
            dynamic_ncols=True,
            leave=True,
            disable=(self.config.rank != 0),
        )
        print(f"[fit] 开始遍历 batch 进行推理...")

        scores = []
        for batch_idx, chunk in enumerate(batched(remaining, bs)):
            print(f"\n{'='*40}")
            print(f"[fit] Batch {batch_idx+1}/{num_batches}")
            print(f"[fit] 当前 chunk 大小: {len(chunk)} 条")
            print(f"{'='*40}")

            responses = self.forward_inference(chunk)

            gts = [x["answer"] for x in chunk]
            print(f"[fit] 准备评测，共 {len(gts)} 条标准答案")
            print(f"[fit] 标准答案列表: {gts}")

            score = evaluation_math_vqa(responses, gts)
            scores.extend(score)

            self.global_step += len(chunk)
            main_tqdm.update(1)

            # 保存当前 batch 的预测结果
            print(f"[fit] 保存第 {batch_idx+1} 个 batch 的预测结果到文件...")
            with open(self.save_path, "a") as f:
                for i in range(len(chunk)):
                    record = {
                        "question": chunk[i]["prompt"],
                        "ground_truth": chunk[i]["answer"],
                        "response": responses[i] if i < len(responses) else "",
                        "correct": bool(score[i]) if i < len(score) else False,
                    }
                    f.write(json.dumps(record) + "\n")
                    if i == 0:
                        print(f"[fit]   保存的记录 sample: question(前80字)={record['question'][:80]}, "
                              f"ground_truth={record['ground_truth']}, correct={record['correct']}")

        final_result = np.mean(scores)
        print(f"\n{'#'*60}")
        print(f"[fit] 所有 batch 处理完成!")
        print(f"[fit] 总样本数: {len(scores)}")
        print(f"[fit] 正确数: {sum(scores)}")
        print(f"[fit] 最终准确率: {final_result*100:.2f}%")
        print(f"{'#'*60}")

        train_infos = {
            "dataset": self.config.dataset.dataset_type,
            "reasoning_model": self.config.vllm.reasoning_model,
            "LenDataset": len(scores),
            "Score_sourceonly": final_result,
        }

        main_tqdm.close()

        print(f"\n[fit] 返回结果: {train_infos}")
        return train_infos
