"""
Model-type dispatch for CVPR/ALFAR/LoT trainers.
Supports Qwen2.5-VL and Qwen3-VL model families.
"""
import importlib

MODEL_REGISTRY = {
    "qwen2_5_vl": {
        "model_class_name": "Qwen2_5_VLForConditionalGeneration",
        "model_module": "transformers",
        "modeling_module": "transformers.models.qwen2_5_vl.modeling_qwen2_5_vl",
        "attention_class": "Qwen2_5_VLAttention",
        "decoder_layer_class": "Qwen2_5_VLDecoderLayer",
        "rope_fn": "apply_multimodal_rotary_pos_emb",
        "has_qk_norm": False,
        "has_eager_attention_forward": True,
    },
    "qwen3_vl": {
        "model_class_name": "Qwen3VLForConditionalGeneration",
        "model_module": "transformers",
        "modeling_module": "transformers.models.qwen3_vl.modeling_qwen3_vl",
        "attention_class": "Qwen3VLTextAttention",
        "decoder_layer_class": "Qwen3VLTextDecoderLayer",
        "rope_fn": "apply_rotary_pos_emb",
        "has_qk_norm": True,
        "has_eager_attention_forward": True,
    },
}


def detect_model_type(model_path):
    if "Qwen3-VL" in model_path:
        return "qwen3_vl"
    return "qwen2_5_vl"


def get_model_class(model_type):
    info = MODEL_REGISTRY[model_type]
    mod = importlib.import_module(info["model_module"])
    return getattr(mod, info["model_class_name"])


def get_modeling_module(model_type):
    info = MODEL_REGISTRY[model_type]
    return importlib.import_module(info["modeling_module"])


def get_rope_fn(model_type):
    mod = get_modeling_module(model_type)
    info = MODEL_REGISTRY[model_type]
    return getattr(mod, info["rope_fn"])


def get_eager_attention_forward(model_type):
    mod = get_modeling_module(model_type)
    return mod.eager_attention_forward


def get_attention_class_name(model_type):
    return MODEL_REGISTRY[model_type]["attention_class"]


def get_decoder_layer_class_name(model_type):
    return MODEL_REGISTRY[model_type]["decoder_layer_class"]


def has_qk_norm(model_type):
    return MODEL_REGISTRY[model_type]["has_qk_norm"]

def generate_captions_via_api(items, caption_prompt, api_url, max_tokens=512, temperature=0.3, top_p=0.9, rank=0):
    """Generate captions via shared vLLM API server instead of per-rank local vLLM."""
    from openai import OpenAI
    import base64
    from io import BytesIO
    from tqdm import tqdm

    client = OpenAI(base_url=api_url, api_key="none")
    captions = []
    disable_tqdm = rank > 0

    for item in tqdm(items, desc=f"R{rank} Caption", disable=disable_tqdm):
        msgs = [{"role": "user", "content": []}]
        image = item.get("image")
        if image is not None:
            buffered = BytesIO()
            image.save(buffered, format="PNG")
            img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
            msgs[0]["content"].append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{img_b64}"}
            })
        msgs[0]["content"].append({"type": "text", "text": caption_prompt})

        response = client.chat.completions.create(
            model="default",
            messages=msgs,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        captions.append(response.choices[0].message.content)

    return captions
