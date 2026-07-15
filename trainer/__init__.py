from .sourceonly import InferenceOnlyTrainer
try:
    from .mad_rag_cap import MADRagCapTrainer
except Exception as e:
    MADRagCapTrainer = None
    print(f"mad_rag_cap import warning: {e}")

# Optional imports — some require specific dependencies
try:
    from .cvpr_attn_rescale import CVPRTrainer
except Exception:
    CVPRTrainer = None

try:
    from .look_back import LookBackTrainer
except Exception:
    LookBackTrainer = None

try:
    from .look_twice_attn import LookTwiceAttnTrainer
except Exception:
    LookTwiceAttnTrainer = None
