"""Optional fused Triton GPU kernels for SNCE with automatic PyTorch fallback."""

from .triton_delta_product import HAS_TRITON, fused_chunk_state_recurrence, triton_available

__all__ = ["HAS_TRITON", "fused_chunk_state_recurrence", "triton_available"]
