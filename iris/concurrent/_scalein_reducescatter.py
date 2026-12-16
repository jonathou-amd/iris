# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
Triton port of ``iris.ccl.triton.reduce_scatter.persistent_reduce_scatter_two_shot`` for several LOGICAL ranks in one
dispatch (the reduce-scatter counterpart of ``_scalein_allgather``).

One process / one GPU runs ``world_size`` logical reduce-scatters. Workgroup ``pid`` is logical rank ``r``; logical
rank ``r`` owns heap ``r``, holding its full ``M x N`` input and its output at the same offsets in every heap. It reduces
the tiles assigned to it by loading each tile from EVERY logical rank's heap (pull model, own heap included), summing in
fp32 and storing the result at the same position in its own output (no broadcast), exactly like the reference kernel.

Workgroup ids are interleaved across logical ranks in waves (``WG_WAVE``), see ``_scalein_allgather``. Differences from the
reference kernel: the tile shape must divide ``(M, N)`` evenly (no masked path), the store has no ``.wt`` cache modifier,
and ``input`` / ``output`` are this process's (physical rank ``phys_rank``) views, shifted into heap ``r`` by the
heap-base difference.
"""

import triton
import triton.language as tl

import iris


@triton.jit()
def scalein_reducescatter(
    heap_bases,
    input_ptr,
    output_ptr,
    M,
    N,
    stride_in_m,
    stride_in_n,
    stride_out_m,
    stride_out_n,
    phys_rank: tl.constexpr,
    world_size: tl.constexpr,
    WGS_PER_RS: tl.constexpr,
    WG_WAVE: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    DISTRIBUTION: tl.constexpr,
    ORDER: tl.constexpr,
    ONLY_GPU0: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    wave = pid // (world_size * WG_WAVE)
    group_rank = (pid // WG_WAVE) % world_size  # logical rank of this workgroup
    if ONLY_GPU0 and group_rank != 0:  # GPU0-only variant: grid unchanged, other logical GPUs' workgroups exit at once
        return
    lpid = pid % WG_WAVE + wave * WG_WAVE  # index among this logical rank's WGS_PER_RS workgroups

    # This logical rank's views of the symmetric buffers: same offsets, inside heap `group_rank`.
    shift = tl.load(heap_bases + group_rank) - tl.load(heap_bases + phys_rank)
    input_ptr = tl.cast(tl.cast(input_ptr, tl.pointer_type(tl.int8)) + shift, input_ptr.dtype)
    output_ptr = tl.cast(tl.cast(output_ptr, tl.pointer_type(tl.int8)) + shift, output_ptr.dtype)

    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    total_tiles = num_pid_m * num_pid_n

    acc_dtype = tl.float32 if output_ptr.type.element_ty != tl.int8 else tl.int32

    # Which tiles this logical rank reduces (same as the reference kernel).
    tiles_per_rank = tl.cdiv(total_tiles, world_size)
    if DISTRIBUTION == 0:
        start_tile = group_rank
        stride = world_size
        remaining = total_tiles - start_tile
        remaining = tl.maximum(remaining, 0)
        max_tile_offset = tl.cdiv(remaining, stride)
    else:
        start_tile = group_rank * tiles_per_rank
        stride = 1
        remaining = total_tiles - start_tile
        remaining = tl.maximum(remaining, 0)
        max_tile_offset = tl.minimum(tiles_per_rank, remaining)

    for tile_offset in range(lpid, max_tile_offset, WGS_PER_RS):
        tile_id = start_tile + tile_offset * stride

        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = tile_id // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((tile_id % num_pid_in_group) % group_size_m)
        pid_n = (tile_id % num_pid_in_group) // group_size_m

        tl.assume(pid_m >= 0)
        tl.assume(pid_n >= 0)

        rm_base = pid_m * BLOCK_SIZE_M
        rn_base = pid_n * BLOCK_SIZE_N
        rm = rm_base + tl.arange(0, BLOCK_SIZE_M)
        rn = rn_base + tl.arange(0, BLOCK_SIZE_N)
        rm = tl.max_contiguous(tl.multiple_of(rm, BLOCK_SIZE_M), BLOCK_SIZE_M)
        rn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_SIZE_N), BLOCK_SIZE_N)

        input_offset = rm[:, None] * stride_in_m + rn[None, :] * stride_in_n
        output_offset = rm[:, None] * stride_out_m + rn[None, :] * stride_out_n
        base_ptr = input_ptr + input_offset
        out_ptr = output_ptr + output_offset
        # The heap-base shift hides the buffer's alignment from the compiler; restore it so the store is 128-bit
        # (the reference kernel gets this from the 16 B-aligned kernel argument).
        out_ptr = tl.multiple_of(out_ptr, (BLOCK_SIZE_M, BLOCK_SIZE_N))

        # Pull the tile from every logical rank's heap. Like the reference, the first rank read depends on the workgroup
        # (not on the owner), so concurrent workgroups of one logical rank start on different heaps.
        # ORDER 0 (stagger): every workgroup of logical rank r reads r, r+1, r+2, r+3 (own heap first);
        # ORDER 1 (wg): workgroup lpid starts at heap lpid % world_size, then +1, +2, +3 (the reference behaviour).
        if ORDER == 0:
            start_rank_idx = group_rank
        else:
            start_rank_idx = lpid % world_size
        acc = iris.load(base_ptr, group_rank, start_rank_idx, heap_bases, hint=(1, BLOCK_SIZE_N)).to(acc_dtype)
        for i in tl.static_range(1, world_size):
            remote_rank = (start_rank_idx + i) % world_size
            acc += iris.load(base_ptr, group_rank, remote_rank, heap_bases, hint=(1, BLOCK_SIZE_N)).to(acc_dtype)

        # Store only to the own heap (no broadcast), no cache modifier.
        tl.store(out_ptr, acc.to(output_ptr.type.element_ty))


def launch_scalein_reducescatter(
    comm_src,
    comm_dst,
    heap_bases,
    *,
    wgs_per_rs,
    comm_block,
    group_m=4,
    distribution=1,
    num_warps=4,
    phys_rank=0,
    wg_wave=None,
    order=1,
    only_gpu0=False,
):
    """Launch the Triton logical reduce-scatters. ``heap_bases``: int64 device tensor, one base per logical rank."""
    world_size = heap_bases.numel()
    M, N = comm_src.shape
    bm, bn = comm_block
    wg_wave = min(wg_wave or wgs_per_rs, wgs_per_rs)
    if wgs_per_rs % wg_wave:
        raise ValueError(f"wgs_per_rs {wgs_per_rs} must be a multiple of wg_wave {wg_wave}")
    if M % bm or N % bn:
        raise ValueError(f"comm_block {comm_block} must tile ({M}, {N}) evenly")
    scalein_reducescatter[(world_size * wgs_per_rs,)](
        heap_bases,
        comm_src,
        comm_dst,
        M,
        N,
        comm_src.stride(0),
        comm_src.stride(1),
        comm_dst.stride(0),
        comm_dst.stride(1),
        phys_rank,
        world_size,
        wgs_per_rs,
        wg_wave,
        bm,
        bn,
        group_m,
        distribution,
        order,
        int(only_gpu0),
        num_warps=num_warps,
    )
    return comm_dst
