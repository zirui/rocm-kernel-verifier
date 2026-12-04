"""Dedicated aligned BF16 copy oracle: compare payload bits, not floating values."""

import torch

from rocm_kernel_verifier.correctness import compare_outputs


def check_copy(candidate, x):
    if x.dtype != torch.bfloat16 or not x.is_contiguous() or x.numel() == 0 or x.data_ptr() % 16:
        raise ValueError("requires nonempty contiguous 16-byte aligned BF16 input")
    expected = x.view(torch.int16).clone()
    y = candidate(x)
    if not isinstance(y, torch.Tensor) or y.dtype != x.dtype or y.device != x.device or not y.is_contiguous():
        raise ValueError("invalid copy output ABI")
    if x.untyped_storage().data_ptr() == y.untyped_storage().data_ptr() or y.data_ptr() % 16:
        raise ValueError("copy output must be distinct and 16-byte aligned")
    return compare_outputs((x.view(torch.int16), y.view(torch.int16)), (expected, expected), atol=0, rtol=0)
