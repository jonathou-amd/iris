# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
Triton port of ``iris.ccl.triton.all_gather.persistent_all_gather`` for several LOGICAL ranks in one dispatch.

One process / one GPU runs ``world_size`` logical all-gathers. Workgroup ``pid`` is logical rank
``r = pid // WGS_PER_AG``; logical rank ``r`` owns heap ``r``: it reads its source block from heap ``r`` and writes it
into rows ``[r*M : (r+1)*M]`` of every logical rank's ``output`` (its own heap first, then the others, staggered).

The tile code is the reference kernel's (same masks, ``tl.multiple_of`` / ``max_contiguous`` hints and
``iris.store(..., hint=(1, BLOCK_N))`` on the remote stores, which is what gives 128-bit stores). Note that the reference
writes destinations in absolute order 0, 1, 2, 3 on every rank; this port offers ``ORDER`` 0 (stagger by logical rank) and
1 (spread over the workgroups of a logical rank) instead. Other differences:
the local store has no ``.wt`` cache modifier (it adds a wait after every store), tiles are statically strided
over the workgroups of one logical rank (no queue / atomics), and ``input`` / ``output`` are this process's (physical
rank ``phys_rank``) views, shifted into heap ``r`` by the heap-base difference.
"""

import triton
import triton.language as tl

import iris


@triton.jit()
def scalein_allgather(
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
    WGS_PER_AG: tl.constexpr,
    WG_WAVE: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    ORDER: tl.constexpr,
    ONLY_GPU0: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    # Wave-interleaved assignment: workgroup ids are issued in waves of world_size * WG_WAVE; within a wave logical rank r
    # owns ids [r*WG_WAVE, (r+1)*WG_WAVE). Wave 0 therefore gives every logical rank its first WG_WAVE workgroups, wave 1
    # the next WG_WAVE, ... so all logical ranks start together. WG_WAVE == WGS_PER_AG is the contiguous layout.
    wave = pid // (world_size * WG_WAVE)
    group_rank = (pid // WG_WAVE) % world_size  # logical rank of this workgroup
    if ONLY_GPU0 and group_rank != 0:  # GPU0-only variant: grid unchanged, other logical GPUs' workgroups exit at once
        return
    lpid = pid % WG_WAVE + wave * WG_WAVE  # index among this logical rank's WGS_PER_AG workgroups

    # This logical rank's views of the symmetric buffers: same offsets, inside heap `group_rank`.
    shift = tl.load(heap_bases + group_rank) - tl.load(heap_bases + phys_rank)
    input_ptr = tl.cast(tl.cast(input_ptr, tl.pointer_type(tl.int8)) + shift, input_ptr.dtype)
    output_ptr = tl.cast(tl.cast(output_ptr, tl.pointer_type(tl.int8)) + shift, output_ptr.dtype)

    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    total_tiles = num_pid_m * num_pid_n
    tl.assume(total_tiles > 0)
    for tile_id in range(lpid, total_tiles, WGS_PER_AG):
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = tile_id // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((tile_id % num_pid_in_group) % group_size_m)
        pid_n = (tile_id % num_pid_in_group) // group_size_m

        tl.assume(pid_m >= 0)
        tl.assume(pid_n >= 0)
        tl.assume(tile_id >= 0)
        tl.assume(stride_in_m >= 0)
        tl.assume(stride_in_n >= 0)
        tl.assume(stride_out_m >= 0)
        tl.assume(stride_out_n >= 0)

        rm_base = pid_m * BLOCK_SIZE_M
        rn_base = pid_n * BLOCK_SIZE_N
        rm_input = rm_base + tl.arange(0, BLOCK_SIZE_M)
        rn = rn_base + tl.arange(0, BLOCK_SIZE_N)
        rm_input = tl.max_contiguous(tl.multiple_of(rm_input, BLOCK_SIZE_M), BLOCK_SIZE_M)
        rn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_SIZE_N), BLOCK_SIZE_N)

        input_mask = (rm_input[:, None] < M) & (rn[None, :] < N)

        input_offset = rm_input[:, None] * stride_in_m + rn[None, :] * stride_in_n
        input_ptr_source = input_ptr + input_offset
        input_ptr_source = tl.multiple_of(input_ptr_source, (BLOCK_SIZE_M, BLOCK_SIZE_N))

        data = tl.load(input_ptr_source, mask=input_mask, other=0.0)

        # Send this logical rank's block to every logical rank. ORDER selects the destination order:
        #   0 (stagger): every workgroup of logical rank r writes r, r+1, r+2, r+3 (own heap first, plain store);
        #   1 (wg):      workgroup lpid starts at heap lpid % world_size, then +1, +2, +3, so the workgroups of one
        #                logical rank are spread over the heaps (all four stores go through iris.store, a heap's own
        #                translation being the identity).
        for i in tl.static_range(world_size):
            if ORDER == 0:
                target_rank = (group_rank + i) % world_size
            else:
                target_rank = (lpid % world_size + i) % world_size

            rm_output = rm_input + group_rank * M
            output_mask = (rm_output[:, None] < (group_rank + 1) * M) & (rn[None, :] < N)
            combined_mask = input_mask & output_mask

            output_offset = rm_output[:, None] * stride_out_m + rn[None, :] * stride_out_n
            output_ptr_target = output_ptr + output_offset
            output_ptr_target = tl.multiple_of(output_ptr_target, (BLOCK_SIZE_M, BLOCK_SIZE_N))

            if ORDER == 0:
                if i == 0:
                    # own heap (local to this logical rank): direct store, no cache modifier
                    tl.store(output_ptr_target, data, mask=combined_mask)
                else:
                    iris.store(
                        output_ptr_target,
                        data,
                        group_rank,
                        target_rank,
                        heap_bases,
                        mask=combined_mask,
                        hint=(1, BLOCK_SIZE_N),
                    )
            else:
                iris.store(
                    output_ptr_target,
                    data,
                    group_rank,
                    target_rank,
                    heap_bases,
                    mask=combined_mask,
                    hint=(1, BLOCK_SIZE_N),
                )


def launch_scalein_allgather(
    comm_src,
    comm_dst,
    heap_bases,
    *,
    wgs_per_ag,
    comm_block,
    group_m=8,
    num_warps=4,
    phys_rank=0,
    wg_wave=None,
    order=0,
    only_gpu0=False,
):
    """Launch the Triton logical all-gathers. ``heap_bases``: int64 device tensor, one base per logical rank."""
    world_size = heap_bases.numel()
    M, N = comm_src.shape
    bm, bn = comm_block
    wg_wave = min(wg_wave or wgs_per_ag, wgs_per_ag)
    if wgs_per_ag % wg_wave:
        raise ValueError(f"wgs_per_ag {wgs_per_ag} must be a multiple of wg_wave {wg_wave}")
    if M % bm or N % bn:
        raise ValueError(f"comm_block {comm_block} must tile ({M}, {N}) evenly")
    scalein_allgather[(world_size * wgs_per_ag,)](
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
        wgs_per_ag,
        wg_wave,
        bm,
        bn,
        group_m,
        order,
        int(only_gpu0),
        num_warps=num_warps,
    )
    return comm_dst
