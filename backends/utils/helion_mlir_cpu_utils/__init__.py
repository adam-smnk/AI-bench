"""Helper utilities for AI-bench Helion MLIR CPU kernels."""

from __future__ import annotations

from .conv import ConvCache
from .conv import conv_layer
from .conv import conv_nd
from .conv import correlation
from .conv import pack_taps
from .conv import stack_taps
from .conv import tap_product
from .conv import taps_layout
from .conv_transposed import conv_transpose_nd
from .conv_transposed import conv_transposed
from .conv_transposed import supports_conv_transposed
from .depthwise import depthwise_nd
from .depthwise import supports_depthwise
from .elementwise import gated_activation
from .elementwise import leaky_relu
from .elementwise import relu
from .elementwise import scalar_mul
from .kernels import per_config
from .linear import CACHE_PREPACKED_WEIGHTS_ENV
from .linear import AffineLinearCache
from .linear import LinearCache
from .linear import cache_prepacked_weights
from .linear import linear
from .linear import linear_affine
from .matmul import bmm
from .matmul import identity_epilogue
from .matmul import matmul
from .matmul import matmul_prepacked_b
from .matmul import matmul_prepacked_b_affine
from .matmul import pack_a_blocked
from .matmul import pack_a_blocked_t
from .matmul import pack_b_blocked
from .matmul import pack_b_blocked_t
from .matmul import pack_b_blocked_vnni
from .matmul import pack_b_blocked_vnni_t
from .matmul import pack_b_vnni_t
from .matmul import supports
from .matmul import tall_output_tiles
from .normalization import group_norm
from .normalization import softmax
from .pooling import avg_pool_nd
from .pooling import max_pool_nd
from .pooling import supports_pooling
from .reduction import column_sum
from .reduction import matvec
from .reduction import pair_sum
from .reduction import reduce_dim
from .reduction import row_dot
from .reduction import row_sum
from .reduction import supports_matvec
from .reduction import supports_pair_sum
from .reduction import supports_reduce_dim
from .scan import cumprod
from .scan import cumsum
from .scan import supports_scan
from .window import in_format_of
from .window import pad_nd

__all__ = [
    "CACHE_PREPACKED_WEIGHTS_ENV",
    "AffineLinearCache",
    "ConvCache",
    "LinearCache",
    "avg_pool_nd",
    "bmm",
    "cache_prepacked_weights",
    "column_sum",
    "conv_layer",
    "conv_nd",
    "conv_transpose_nd",
    "conv_transposed",
    "correlation",
    "cumprod",
    "cumsum",
    "depthwise_nd",
    "gated_activation",
    "group_norm",
    "identity_epilogue",
    "in_format_of",
    "leaky_relu",
    "linear",
    "linear_affine",
    "matmul",
    "matmul_prepacked_b",
    "matmul_prepacked_b_affine",
    "matvec",
    "max_pool_nd",
    "pack_a_blocked",
    "pack_a_blocked_t",
    "pack_b_blocked",
    "pack_b_blocked_t",
    "pack_b_blocked_vnni",
    "pack_b_blocked_vnni_t",
    "pack_b_vnni_t",
    "pack_taps",
    "pad_nd",
    "pair_sum",
    "per_config",
    "reduce_dim",
    "relu",
    "row_dot",
    "row_sum",
    "scalar_mul",
    "softmax",
    "stack_taps",
    "supports",
    "supports_conv_transposed",
    "supports_depthwise",
    "supports_matvec",
    "supports_pair_sum",
    "supports_pooling",
    "supports_reduce_dim",
    "supports_scan",
    "tall_output_tiles",
    "tap_product",
    "taps_layout",
]
