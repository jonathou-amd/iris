#!/usr/bin/env python3
"""Capture driver: independent GEMM + all-gather via iris.concurrent.gemm.all_gather (default tritonblas GEMM), or
``--mode ag4``: several logical all-gathers (one heap each, no GEMM) in one dispatch on one GPU."""

import argparse
import os

import numpy as np
import torch
import torch.distributed as dist

import iris
import iris.concurrent.gemm as cg


def run_ag4(a):
    """ONE process, ``a.logical`` logical all-gathers in one dispatch (no GEMM); see iris.concurrent._triton_ag4.

    Each logical rank owns its own heap (a separate ``a.heap_size`` allocation) holding its source block and its
    gathered output at the same offsets. Group ``r`` reads heap ``r`` and writes row block ``r`` of every heap's output.
    The 4-rank ``heap_bases.json`` is written here because Iris (one heap per process) is not used.
    """
    import json

    torch.cuda.set_device(0)
    dt, ws, Mc, Nc = (torch.float32 if a.dtype == "fp32" else torch.float16), a.logical, a.comm_m, a.comm_n
    src_bytes = Mc * Nc * torch.empty(0, dtype=dt).element_size()
    dst_bytes = ws * src_bytes
    if src_bytes + dst_bytes > a.heap_size:
        raise ValueError("heap_size too small for source + gathered output")
    heaps = [torch.zeros(a.heap_size, dtype=torch.uint8, device="cuda") for _ in range(ws)]
    srcs = [h[:src_bytes].view(dt).view(Mc, Nc) for h in heaps]
    dsts = [h[src_bytes : src_bytes + dst_bytes].view(dt).view(ws * Mc, Nc) for h in heaps]
    for k in range(ws):
        srcs[k].copy_(torch.randn(Mc, Nc, generator=torch.Generator().manual_seed(77 + k)).to(dt))
    ptrs = [h.data_ptr() for h in heaps]
    prefix = os.environ.get("IRIS_HEAP_BASES_PREFIX", "iris")
    with open(f"{prefix}_rank_0_heap_bases.json", "w") as f:
        json.dump({"rank": 0, "num_ranks": ws, "heap_bases": [hex(b) for b in ptrs]}, f, indent=2)
    bases = torch.tensor(np.array([p if not a.selfcheck else ptrs[0] for p in ptrs], dtype=np.int64), device="cpu")
    bases = bases.to("cuda")
    torch.cuda.synchronize()
    cm, cn = a.comm_block_m or 8, a.comm_block_n or 256
    from iris.concurrent._triton_ag4 import launch_ag4_triton

    launch_ag4_triton(
        srcs[0],
        dsts[0],
        bases,
        wgs_per_ag=a.wgs_per_ag,
        comm_block=(cm, cn),
        num_warps=a.num_warps,
        wg_wave=a.wg_wave,
    )
    torch.cuda.synchronize()
    msg = f"AG4 logical={ws} wgs_per_ag={a.wgs_per_ag} wg_wave={a.wg_wave} heap_bases={[hex(b) for b in ptrs]}"
    if a.selfcheck:  # every logical rank aliases heap 0: its output holds the source of logical rank 0 in every block
        d = dsts[0].cpu()
        ok = all(torch.equal(d[k * Mc : (k + 1) * Mc], srcs[0].cpu()) for k in range(ws))
    else:  # real layout: every heap's output block j must equal logical rank j's source (peer writes land in-process)
        ss = [s.cpu() for s in srcs]
        ok = all(torch.equal(dsts[k].cpu()[j * Mc : (j + 1) * Mc], ss[j]) for k in range(ws) for j in range(ws))
    print(msg + f" gather_ok={ok}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["fused", "concurrent", "gemm_only", "ag4"], required=True)
    p.add_argument("--wgs_per_ag", type=int, default=64, help="ag4: workgroups per logical all-gather")
    p.add_argument(
        "--wg_wave",
        type=int,
        default=64,
        help="ag4 (triton): workgroups per logical all-gather per dispatch wave; ids are interleaved across logical "
        "GPUs in waves of logical*wg_wave (>= wgs_per_ag: contiguous)",
    )
    p.add_argument(
        "--selfcheck",
        action="store_true",
        help="ag4: point every logical heap base at the local heap and check comm_dst (tile arithmetic)",
    )
    p.add_argument("--gemm_m", type=int, default=512)
    p.add_argument("--gemm_n", type=int, default=256)
    p.add_argument("--gemm_k", type=int, default=512)
    p.add_argument("--comm_m", type=int, default=2048)
    p.add_argument("--comm_n", type=int, default=2048)
    p.add_argument("--gemm_wgs", type=int, default=128)
    p.add_argument("--comm_wgs", type=int, default=128)
    p.add_argument("--num_warps", type=int, default=8)
    p.add_argument("--backend", choices=["triton", "gluon"], default="triton")
    p.add_argument("--comm_block_m", type=int, default=None)
    p.add_argument("--comm_block_n", type=int, default=None)
    p.add_argument("--gemm_block", type=int, nargs=3, default=None)
    p.add_argument("--check", action="store_true", help="compare C and this rank's comm_dst slice against CPU refs")
    p.add_argument("--no_gemm_steals_comm", action="store_true", help="fused: GEMM workgroups never take comm tiles")
    p.add_argument("--no_comm_steals_gemm", action="store_true", help="fused: comm workgroups never take GEMM tiles")
    p.add_argument(
        "--role_block",
        type=int,
        default=0,
        help="fused: alternate GEMM/comm workgroup ids in blocks of N (0 = contiguous split)",
    )
    p.add_argument(
        "--no_comm", action="store_true", help="fused: launch no all-gather work (same grid, buffers and role map)"
    )
    p.add_argument("--no_gemm", action="store_true", help="fused: launch no GEMM work")
    p.add_argument("--no_steal", action="store_true", help="both of the above")
    p.add_argument("--num_stages", type=int, default=2)
    p.add_argument("--heap_size", type=int, default=1 << 30)
    p.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16", help="ag4: element type")
    p.add_argument("--logical", type=int, default=4, help="ag4: number of logical all-gathers / heaps")
    a = p.parse_args()

    if a.mode == "ag4":
        a.heap_size = min(a.heap_size, 512 << 20)  # one heap (<= 512 MiB) per logical rank
        run_ag4(a)
        return
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group(backend="gloo")
    shmem = iris.iris(a.heap_size)
    dt = torch.float16
    # FFM's device RNG returns constants (all ones), which makes a GEMM check blind to indexing bugs, so fill
    # from a seeded host RNG instead (same values on every rank for A/B; per-rank for the all-gather source).
    g = torch.Generator().manual_seed(1234)
    A = shmem.zeros(a.gemm_m, a.gemm_k, device="cuda", dtype=dt)
    A.copy_(torch.randn(a.gemm_m, a.gemm_k, generator=g).to(dt))
    Bt = shmem.zeros(a.gemm_n, a.gemm_k, device="cuda", dtype=dt)
    Bt.copy_(torch.randn(a.gemm_n, a.gemm_k, generator=g).to(dt))
    B = Bt.T
    src = shmem.zeros(a.comm_m, a.comm_n, device="cuda", dtype=dt)
    src.copy_(torch.randn(a.comm_m, a.comm_n, generator=torch.Generator().manual_seed(77 + shmem.get_rank())).to(dt))
    shmem.barrier()
    kw = {}
    if a.backend == "gluon":
        kw["backend"] = "gluon"
        kw["role_block"] = a.role_block
        kw["run_comm"] = not a.no_comm
        kw["run_gemm"] = not a.no_gemm
        kw["gemm_steals_comm"] = not (a.no_steal or a.no_gemm_steals_comm)
        kw["comm_steals_gemm"] = not (a.no_steal or a.no_comm_steals_gemm)
        kw["comm_block"] = (a.comm_block_m or 8, a.comm_block_n or 256)
    elif a.comm_block_m:
        kw["comm_block"] = (a.comm_block_m, a.comm_block_n)
    if a.gemm_block:
        kw["gemm_block"] = tuple(a.gemm_block)
    num_wgs = a.gemm_wgs + a.comm_wgs if a.mode == "fused" else None
    C, dst = cg.all_gather(
        shmem,
        A,
        B,
        src,
        mode=a.mode,
        num_wgs=num_wgs,
        gemm_wgs=a.gemm_wgs,
        comm_wgs=a.comm_wgs,
        num_warps=a.num_warps,
        num_stages=a.num_stages,
        **kw,
    )
    torch.cuda.synchronize()
    shmem.barrier()
    if a.check:
        ref = A.cpu().float() @ B.cpu().float()
        err = (C.cpu().float() - ref).abs().max().item() / max(ref.abs().max().item(), 1e-6)
        if a.no_gemm:
            err = 0.0  # no GEMM work was launched; C is untouched
        r = shmem.get_rank()
        own = True
        if not (a.mode == "gemm_only" or a.no_comm):
            own = torch.equal(dst[r * a.comm_m : (r + 1) * a.comm_m].cpu(), src.cpu())
        if a.mode == "fused" and a.backend == "gluon":
            # counters[0] / [1] = total grabs on the GEMM / comm queue (the last grab of every worker fails).
            ctr = cg._counters(A.device)[:2].cpu().tolist()
            gm_, gn_, _ = kw.get("gemm_block", (256, 64, 64))
            cm_, cn_ = kw.get("comm_block", (8, 256))
            g_tot = -(-a.gemm_m // gm_) * -(-a.gemm_n // gn_)
            c_tot = -(-a.comm_m // cm_) * -(-a.comm_n // cn_)
            g_home, c_home = a.gemm_wgs, a.gemm_wgs + a.comm_wgs - a.gemm_wgs
            g_tot = g_tot if kw["run_gemm"] else 0
            c_tot = c_tot if kw["run_comm"] else 0
            exp = [g_tot + g_home, c_tot + c_home]
            if kw["gemm_steals_comm"] or kw["comm_steals_gemm"]:
                print(
                    f"STEAL rank{r} gemm_steals_comm={kw['gemm_steals_comm']} comm_steals_gemm={kw['comm_steals_gemm']} "
                    f"counters={ctr} (no-steal would be {exp})",
                    flush=True,
                )
            else:
                print(
                    f"STEAL rank{r} OFF counters={ctr} expected={exp} {'OK' if ctr == exp else 'MISMATCH'}", flush=True
                )
        print(
            f"CHECK rank{r} backend={a.backend} gemm_rel_err={err:.3e} own_slice_ok={own} A_absmax={A.abs().max().item():.3f} B_absmax={B.abs().max().item():.3f} ref_absmax={ref.abs().max().item():.3f} src_absmax={src.abs().max().item():.3f}",
            flush=True,
        )
    if dist.is_initialized():
        dist.barrier()


if __name__ == "__main__":
    main()
