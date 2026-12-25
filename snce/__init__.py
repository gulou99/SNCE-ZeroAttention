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
]
