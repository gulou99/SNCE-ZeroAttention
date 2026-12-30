"""Schema-Native Cognitive Engine (SNCE): Zero-Attention Sequence Modeling + JEPA + Free-Energy System 2."""

from .matrix_fhrr import RMSNorm, MatrixFHRRMixer, chunked_delta_fhrr
from .delta_product import DeltaProductMixer, chunked_delta_rule_decoupled
from .hybrid_block import MLACausalAttention
from .kernels import HAS_TRITON, fused_chunk_state_recurrence, triton_available
from .fisher_schema_bank import SparseSchemaChannelBank, GatedDualSchemaBank
from .model import SNCEMatrixModel, SNCESchemaIsoModel
from .jepa import (
    SIGRegLoss,
    ChunkJEPAPredictor,
    DualViewJEPALoss,
    measure_representation_geometry,
)
from .multi_domain_bank import (
    causal_running_stats,
    DomainExpertBank,
    MultiDomainSchemaBank,
    SNCEJEPAModel,
)
from .free_energy_system2 import (
    FreeEnergyVerifier,
    RecurrentThinkCell,
    FreeEnergySystem2,
    SNCEFreeEnergyModel,
)
from .cognitive_learning import (
    OnlineDomainDiscoveryController,
    SEALSelfEditEngine,
    SleepConsolidationEngine,
)
from .live_evolve import (
    OnPolicyExperienceBuffer,
    OnPolicyRLVREngine,
    OnlineSEALKnowledgeEngine,
    VerifiedRolloutPair,
    encode_prompt_response_pair,
)
from .fast_memory import (
    EpisodicSpanStore,
    InSessionFastWeightTTT,
)
from .qwen3_zero_attn import (
    Qwen3DeltaProductMixer,
    SNCEQwen3Config,
    SNCEQwen3ZeroAttnModel,
)
from .quant_w4a16 import (
    CPUOffloadEmbedding,
    W4A16Linear,
    attach_w4a16_grad_from_checkpoint_,
    chunked_w4a16_cross_entropy,
    detach_w4a16_grad_,
    load_w4a16_weights_into_model_,
    quantize_module_w4a16_,
    save_w4a16_checkpoint,
)
from .continual_9b import (
    DomainGeoPrototype,
    FrozenSemanticSchemaRouter,
    SNCE9BContinualEngine,
)
from .free_energy_think_9b import (
    ProbePoint,
    SNCE9BProcessFreeEnergyPRM,
    SNCEFreeEnergyThinkController,
    ThinkRolloutResult,
    canonicalize_math_answer,
    compute_binary_auroc,
    extract_boxed_answer,
    extract_final_answer,
    math_answers_equal,
    train_process_free_energy_prm,
)
from .latent_jepa_thinker import (
    LatentEvalOutput,
    SNCELatentJEPAEngine,
    SNCELatentThinkerHead,
    ToggleLoRALinear,
    attach_toggle_lora_,
)
from .jepa_understand import (
    AttentionPool,
    SNCEJEPAUnderstandModel,
    parse_choice_letter,
)
from .schema_cognition import (
    CONFLICT_LABELS,
    SOURCE_LABELS,
    SNCESchemaJEPAEngine,
)
from .jepa_brain import (
    PROVENANCE_NAMES,
    BrainResponse,
    HolographicRFFKeyBinder,
    NativeManifoldSlotExtractor,
    OrthogonalDeltaMemory,
    SNCEJEPABrainModel,
)
from .native_vl_jepa import (
    EPISTEMIC_LABELS,
    MultimodalTransformerBaseline,
    NativeDecisionOutput,
    SNCEVLJEPANativeModel,
)
from .qwen35_zero_attn import (
    LongContextEpisodicIndex,
    Qwen35GatedDeltaNet,
    Qwen35SlidingWindowAttention,
    Qwen35TeacherAttention,
    SNCECudaGraphDecoder,
    SNCEQwen35Config,
    SNCEQwen35State,
    SNCEQwen35ZeroAttnModel,
    chunked_kl_ce_loss,
)

__all__ = [
    "RMSNorm",
    "MatrixFHRRMixer",
    "chunked_delta_fhrr",
    "DeltaProductMixer",
    "chunked_delta_rule_decoupled",
    "MLACausalAttention",
    "HAS_TRITON",
    "fused_chunk_state_recurrence",
    "triton_available",
    "SparseSchemaChannelBank",
    "GatedDualSchemaBank",
    "SNCEMatrixModel",
    "SNCESchemaIsoModel",
    "SIGRegLoss",
    "ChunkJEPAPredictor",
    "DualViewJEPALoss",
    "measure_representation_geometry",
    "causal_running_stats",
    "DomainExpertBank",
    "MultiDomainSchemaBank",
    "SNCEJEPAModel",
    "FreeEnergyVerifier",
    "RecurrentThinkCell",
    "FreeEnergySystem2",
    "SNCEFreeEnergyModel",
    "OnlineDomainDiscoveryController",
    "SEALSelfEditEngine",
    "SleepConsolidationEngine",
    "OnPolicyExperienceBuffer",
    "OnPolicyRLVREngine",
    "OnlineSEALKnowledgeEngine",
    "VerifiedRolloutPair",
    "encode_prompt_response_pair",
    "InSessionFastWeightTTT",
    "EpisodicSpanStore",
    "SNCEQwen3Config",
    "Qwen3DeltaProductMixer",
    "SNCEQwen3ZeroAttnModel",
    "CPUOffloadEmbedding",
    "W4A16Linear",
    "quantize_module_w4a16_",
    "save_w4a16_checkpoint",
    "load_w4a16_weights_into_model_",
    "attach_w4a16_grad_from_checkpoint_",
    "detach_w4a16_grad_",
    "chunked_w4a16_cross_entropy",
    "DomainGeoPrototype",
    "FrozenSemanticSchemaRouter",
    "SNCE9BContinualEngine",
    "ProbePoint",
    "ThinkRolloutResult",
    "SNCE9BProcessFreeEnergyPRM",
    "SNCEFreeEnergyThinkController",
    "extract_boxed_answer",
    "extract_final_answer",
    "canonicalize_math_answer",
    "math_answers_equal",
    "compute_binary_auroc",
    "train_process_free_energy_prm",
    "LatentEvalOutput",
    "ToggleLoRALinear",
    "SNCELatentThinkerHead",
    "SNCELatentJEPAEngine",
    "attach_toggle_lora_",
    "AttentionPool",
    "SNCEJEPAUnderstandModel",
    "PROVENANCE_NAMES",
    "BrainResponse",
    "HolographicRFFKeyBinder",
    "NativeManifoldSlotExtractor",
    "OrthogonalDeltaMemory",
    "SNCEJEPABrainModel",
    "EPISTEMIC_LABELS",
    "NativeDecisionOutput",
    "SNCEVLJEPANativeModel",
    "MultimodalTransformerBaseline",
    "SNCEQwen35Config",
    "SNCEQwen35State",
    "SNCECudaGraphDecoder",
    "Qwen35GatedDeltaNet",
    "Qwen35SlidingWindowAttention",
    "Qwen35TeacherAttention",
    "LongContextEpisodicIndex",
    "SNCEQwen35ZeroAttnModel",
    "chunked_kl_ce_loss",
]
