import json
import os
from vllm import LLM, SamplingParams
from mathruler.grader import (
    grade_answer,
    extract_boxed_content,
)  # reward function这里后面再修改，如果是其他任务的话
import numpy as np
import math
from tabulate import tabulate
from .sourceonly import (
    InferenceOnlyTrainer,
    build_vllm_input,
    Caption_prompt,
    batched,
    evaluation_math_vqa,
)


def calculage_logit(token_logprobs, mode="average"):
    """
    token_logprobs:
        List over samples, each is a list over decoding steps,
        each step is a dict {token_id: Logprob}

    mode:
        "average" → 平均 token logprob（推荐用于confidence）
        "sum"     → 总 logprob
    """
    seq_scores = []

    for sample in token_logprobs:
        step_vals = []

        for step in sample:
            if step is None or len(step) == 0:
                continue
            # vLLM logprobs=1 → 每一步只有一个token
            lp = list(step.values())[0].logprob
            step_vals.append(lp)

        if len(step_vals) == 0:
            seq_scores.append(float("-inf"))
        else:
            if mode == "average":
                seq_scores.append(float(np.mean(step_vals)))
            elif mode == "sum":
                seq_scores.append(float(np.sum(step_vals)))
            else:
                raise ValueError("mode must be average or sum")

    return seq_scores


def refine_result(responses_vllm, logits_vllm, responses_caption, logits_caption, gts):
    """
    返回四个 list，每个元素是 0/1：
      score_vllm_list
      score_caption_list
      score_logits_low_list
      score_logits_high_list
    """
    n = len(gts)
    assert len(responses_vllm) == n and len(responses_caption) == n
    assert len(logits_vllm) == n and len(logits_caption) == n

    score_vllm_list = []
    score_caption_list = []
    score_logits_low_list = []
    score_logits_high_list = []

    for i in range(n):
        v_ans = extract_boxed_content(responses_vllm[i])
        c_ans = extract_boxed_content(responses_caption[i])

        if isinstance(gts[i], list):
            sv = int(any(grade_answer(v_ans, single_gt) for single_gt in gts[i]))
            sc = int(any(grade_answer(c_ans, single_gt) for single_gt in gts[i]))
        else:
            sv = int(grade_answer(v_ans, gts[i]))
            sc = int(grade_answer(c_ans, gts[i]))

        score_vllm_list.append(sv)
        score_caption_list.append(sc)

        # 两路同答案：高/低都一样，直接用该答案分数
        if v_ans == c_ans:
            score_logits_low_list.append(sv)  # == sc
            score_logits_high_list.append(sv)  # == sc
        else:
            # 两路不同答案：按 logit 大小选择
            if logits_vllm[i] >= logits_caption[i]:
                score_logits_high_list.append(sv)  # 选 vllm
                score_logits_low_list.append(sc)  # 选 caption
            else:
                score_logits_high_list.append(sc)  # 选 caption
                score_logits_low_list.append(sv)  # 选 vllm

    return (
        score_vllm_list,
        score_caption_list,
        score_logits_low_list,
        score_logits_high_list,
    )


class STIRTrainer(InferenceOnlyTrainer):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)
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
            print(f"[STIR] Found {len(self.completed_set)} already completed samples", flush=True)
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)

    def generate_llm_result(self, responses_vllm, responses_caption, chunk):

        sampling_params = SamplingParams(
            max_tokens=1024,  # ← 输出硬上限
            temperature=self.config.vllm.temperature,
            top_p=self.config.vllm.top_p,
            n=self.config.vllm.n,
        )
        prompts = []
        for i in range(len(responses_vllm)):
            # messages_format = [
            #     {
            #         "role": "system",
            #         "content": "You are a strict judge. You will compare two reasoning processes for the same question.\n"
            #         "Your job is to SELECT the better reasoning internally, then output the FINAL ANSWER to the question.\n"
            #         "IMPORTANT OUTPUT RULE: Output ONLY one line in the exact format: \\boxed{final_answer}\n"
            #         "Do NOT output which path is better.",
            #     },
            #     {
            #         "role": "user",
            #         "content": f"Question:\n{chunk[i]['prompt']}\n\n"
            #         f"Reasoning A:\n{responses_vllm[i]}\n\n"
            #         f"Reasoning B:\n{responses_caption[i]}\n\n"
            #         "Return ONLY the final answer to the Question. Your output must be in the format \boxed{final_answer}. Do NOT mention which reasoning is better ",
            #     },
            # ]

            messages_format = [
                {
                    "role": "system",
                    "content": "You are a strict reasoning judge. You will compare two reasoning processes that attempt to solve the same question.\n"
                    "First, carefully analyze both reasoning paths and determine which one is more logically correct and reliable.\n"
                    "Then, use ONLY the better reasoning to produce the final answer.\n\n"
                    "IMPORTANT RULES:\n"
                    "1. You must internally decide which reasoning is better before answering.\n"
                    "2. Do NOT explain your comparison.\n"
                    "3. Do NOT mention Reasoning A or B in your output.\n"
                    "4. Output EXACTLY two lines in the following format:\n"
                    "WINNER: <A|B>\n"
                    "\\boxed{final_answer}\n",
                    # "No extra text.",
                },
                {
                    "role": "user",
                    "content": f"Question:\n{chunk[i]['prompt']}\n\n"
                    f"Reasoning A:\n{responses_vllm[i]}\n\n"
                    f"Reasoning B:\n{responses_caption[i]}\n\n"
                    "Select the better reasoning and give the final answer in the format \boxed{final_answer}.",
                },
            ]

            prompt = self.processor_reasoning.apply_chat_template(
                messages_format, tokenize=False, add_generation_prompt=True
            )
            prompts.append(prompt)

        outputs = self.model_reasoning.generate(
            prompts, sampling_params, use_tqdm=False
        )
        responses = [o.outputs[0].text for o in outputs]
        # print(responses[0])
        return responses

    def generate_vllm_response(self, chunk):
        sampling_params = SamplingParams(
            max_tokens=2048,  # ← 输出硬上限
            temperature=self.config.vllm.temperature,
            top_p=self.config.vllm.top_p,
            n=self.config.vllm.n,
            logprobs=1,
        )
        llm_inputs = [
            build_vllm_input(
                question=x["prompt"],
                processor=self.processor_reasoning,
                image=x["image"],
                caption=None,
                caption_prompt=None,
            )
            for x in chunk
        ]

        outputs = self.model_reasoning.generate(
            llm_inputs, sampling_params, use_tqdm=False
        )
        responses = []
        token_logprobs = []
        for out in outputs:
            responses.append(out.outputs[0].text)
            token_logprobs.append(out.outputs[0].logprobs)  # 每个token一个dict
        token_logits = calculage_logit(token_logprobs, mode="average")
        return responses, token_logits

    def generate_caption_response(self, chunk):
        sampling_params = SamplingParams(
            max_tokens=2048,  # ← 输出硬上限
            temperature=self.config.vllm.temperature,
            top_p=self.config.vllm.top_p,
            n=self.config.vllm.n,
            logprobs=1,
        )
        # ------------------generate caption
        llm_inputs = [
            build_vllm_input(
                question=x["prompt"],
                processor=self.processor_reasoning,
                image=x["image"],
                caption=None,
                caption_prompt=Caption_prompt,
            )
            for x in chunk
        ]
        outputs = self.model_reasoning.generate(
            llm_inputs, sampling_params, use_tqdm=False
        )
        captions = [o.outputs[0].text for o in outputs]

        # ------------------generate response based on caption
        llm_inputs = []
        for i in range(len(captions)):
            llm_input = build_vllm_input(
                question=chunk[i]["prompt"],
                processor=self.processor_reasoning,
                image=None,
                caption=captions[i],
            )
            llm_inputs.append(llm_input)

        outputs = self.model_reasoning.generate(
            llm_inputs, sampling_params, use_tqdm=False
        )
        responses = []
        token_logprobs = []
        for out in outputs:
            responses.append(out.outputs[0].text)
            token_logprobs.append(out.outputs[0].logprobs)  # 每个token一个dict
        token_logits = calculage_logit(token_logprobs, mode="average")
        return responses, token_logits

    def forward_batch(self, chunk):
        gts = [x["answer"] for x in chunk]
        responses_vllm, logits_vllm = self.generate_vllm_response(chunk)
        responses_caption, logits_caption = self.generate_caption_response(chunk)
        llm_judge_response = self.generate_llm_result(
            responses_vllm, responses_caption, chunk
        )

        # refine result
        (
            score_vllm_list,
            score_caption_list,
            score_logits_low_list,
            score_logits_high_list,
        ) = refine_result(
            responses_vllm, logits_vllm, responses_caption, logits_caption, gts
        )

        llm_Judge_score = evaluation_math_vqa(llm_judge_response, gts)

        result_dict = {
            "score_vllm": score_vllm_list,
            "score_caption": score_caption_list,
            "score_logits_low": score_logits_low_list,
            "score_logits_high": score_logits_high_list,
            "llm_judge_score": llm_Judge_score,
        }
        # Save per-sample predictions
        with open(self.save_path, "a") as f:
            for j in range(len(chunk)):
                record = {
                    "question": chunk[j]["prompt"],
                    "ground_truth": chunk[j]["answer"],
                    "vllm_response": responses_vllm[j] if j < len(responses_vllm) else "",
                    "vllm_correct": bool(score_vllm_list[j]) if j < len(score_vllm_list) else False,
                    "caption_response": responses_caption[j] if j < len(responses_caption) else "",
                    "caption_correct": bool(score_caption_list[j]) if j < len(score_caption_list) else False,
                    "llm_judge_response": llm_judge_response[j] if j < len(llm_judge_response) else "",
                    "llm_judge_correct": bool(llm_Judge_score[j]) if j < len(llm_Judge_score) else False,
                    "score_logits_low": bool(score_logits_low_list[j]) if j < len(score_logits_low_list) else False,
                    "score_logits_high": bool(score_logits_high_list[j]) if j < len(score_logits_high_list) else False,
                }
                f.write(json.dumps(record) + "\n")

        return result_dict

    def fit(self):
        self.global_step = 0
        dataset = self.dataset
        bs = self.config.vllm.inference_bs

        num_batches = math.ceil(len(dataset) / bs)
        self.num_batches = num_batches

        main_tqdm = tqdm(
            total=num_batches,
            desc="Inference Only! (STIR)",
            position=0,
            dynamic_ncols=True,
        )

        result_dict_lst = {}

        # Filter completed
        remaining = [item for item in dataset if item["prompt"] not in self.completed_set]
        skipped = len(dataset) - len(remaining)
        if skipped > 0:
            print(f"[STIR] Skipping {skipped}/{len(dataset)} already completed samples", flush=True)
        if not remaining:
            print("[STIR] All samples already completed", flush=True)
            return {"dataset": self.config.dataset.dataset_type, "accuracy": 0.0}
        num_batches = math.ceil(len(remaining) / bs)
        self.num_batches = num_batches

        for i in range(num_batches):
            chunk = remaining[i * bs : (i + 1) * bs]
            result_dict = self.forward_batch(chunk)
            for key in result_dict.keys():
                if key not in result_dict_lst:
                    result_dict_lst[key] = []
                result_dict_lst[key].extend(result_dict[key])

            self.global_step += 1
            main_tqdm.update(1)

        main_tqdm.close()
        # process final result
        train_infos = {
            "dataset": self.config.dataset.dataset_type,
            "model": self.config.vllm.reasoning_model,
        }
        for k in result_dict_lst.keys():
            train_infos[k] = np.mean(result_dict_lst[k])
        table_data = [[k, v] for k, v in train_infos.items()]
        print(
            tabulate(
                table_data, headers=["Experiments Result", "Value"], tablefmt="grid"
            )
        )
        return train_infos
    
        
