// Copyright (C) Mihai Preda and George Woltman

// -use COOP_GRID:  fftMiddleIn, tailSquare and fftMiddleOut of one data type fused into a single kernel, with a grid-wide barrier
// (grid_sync) where the kernel boundaries were.  This saves two of the three launches, and the blocks stay resident between the passes.
// The host launches it with CUDA's cooperative launch, which guarantees that all blocks are resident at once, and uses the three
// separate kernels when that is not possible (see Gpu::coopBlocks).
//
// The passes are not rewritten here:  their files are included with KERNEL_CAP, KERNEL_LDS, get_group_id and get_local_id redefined, so
// that each kernel becomes a function that does the work of one of its workgroups, whichever block it is called from.
// * The passes have different workgroup sizes.  A block has COOP_T threads, the larger of the two, and runs COOP_T / COOP_WG workgroups of
//   the current pass side by side, called a unit below.  Each has a region of the block's local memory to itself.
// * The blocks take the units of a pass round robin.  With at least as many blocks as units (COOP_GRID=1) that is one unit per block, as
//   in the separate kernels.  With fewer (COOP_GRID=2) a block does several units, one after the other.
//
// Needs in place FFTs (all three passes work in the same buffer), the default double-wide tailSquare in one kernel (TAIL_KERNELS=2), no
// L2_STRIPING and no MSPLIT.  Gpu.cpp checks this.
//
// COOP_TYPE is the data type:  1 = FP64 or FP32, 2 = GF31, 3 = GF61

#if L2_STRIPING || MSPLIT
#error COOP_GRID needs L2_STRIPING=0 and MSPLIT=0
#endif

// Only a kernel boundary needs dependent launches.  The sub-workgroup barriers count sub-workgroups within a workgroup, not a block.
#undef PDL
#define PDL 0
#undef ENABLE_SUBBARRIER
#define ENABLE_SUBBARRIER 0

#include "base.cl"

#if !INPLACE
#error COOP_GRID needs an in place FFT
#endif

// Sharing the shuffle memory needs barriers over part of a workgroup
#if LDSMUL_H > 1
#error COOP_GRID needs LDSMUL_H=1
#endif

// LOADS type 5 (ld.global.nc) is for data that nothing writes while the kernel runs.  Here the passes read what the previous pass wrote.
#if FFTLOAD_TYPE == 5
#undef FFTLOAD
#define FFTLOAD LOAD
#endif

// The block's own ids, before the redefinitions
u32 coopBlock(void)   { return get_group_id(0); }
u32 coopBlocks(void)  { return get_num_groups(0); }
u32 coopThread(void)  { return get_local_id(0); }

#if !CUDA_BACKEND
// The CUDA build has this in opencl_compat.cuh.  This one is for testing the fused kernel without an nVidia GPU:  OpenCL does not
// promise that workgroups run concurrently, so with more than one workgroup it may hang.
void grid_sync(global u32 *state) {
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  if (get_local_id(0) == 0) {
    volatile global atomic_uint *count = (volatile global atomic_uint *) state;
    volatile global atomic_uint *sense = count + 1;
    u32 before = atomic_load_explicit(sense, memory_order_acquire, memory_scope_device);
    if (atomic_fetch_add_explicit(count, 1, memory_order_acq_rel, memory_scope_device) == get_num_groups(0) - 1) {
      atomic_store_explicit(count, 0, memory_order_relaxed, memory_scope_device);
      atomic_store_explicit(sense, before ^ 1, memory_order_release, memory_scope_device);
    } else {
      while (atomic_load_explicit(sense, memory_order_acquire, memory_scope_device) == before) { }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
}
#endif

#undef KERNEL_CAP
#if CUDA_BACKEND
#define KERNEL_CAP(x) __forceinline__ void
#else
#define KERNEL_CAP(x) void
#endif
#undef KERNEL_LDS
#define KERNEL_LDS(type, name, n) local type *name = (local type *) coopLds + coopThread() / COOP_WG * (n)
#undef COOP_PARAMS
#define COOP_PARAMS u32 coopGroup, local int4 *coopLds,
#undef COOP_ARGS
#define COOP_ARGS coopGroup, coopLds,
#undef get_group_id
#define get_group_id(d) coopGroup
#undef get_local_id
#define get_local_id(d) (coopThread() % COOP_WG)

// The middle passes

#if COOP_TYPE == 3 || (COOP_TYPE == 1 && FFT_FP64)
#define COOP_ELEM   16                        // Bytes per element
#define COOP_MID_WG (TILE64 * TILE64)
#else
#define COOP_ELEM   8
#define COOP_MID_WG (TILE32 * TILE32)
#endif

#define COOP_WG COOP_MID_WG
#include "fftmiddlein.cl"
#define COOP_HAVE_MIDDLE 1
#include "fftmiddleout.cl"

// The tail

#define COOP_TAIL_WG (G_H * 2)
#undef COOP_WG
#define COOP_WG COOP_TAIL_WG
#include "tailsquare.cl"

#if SINGLE_WIDE || !SINGLE_KERNEL
#error COOP_GRID needs TAIL_KERNELS=2
#endif

#if COOP_MID_WG > COOP_TAIL_WG
#define COOP_T COOP_MID_WG
#else
#define COOP_T COOP_TAIL_WG
#endif

// The units of each pass.  A thread does MIDDLE elements in the middle passes, NH in the tail
#define COOP_MID_UNITS  (ND / MIDDLE / COOP_T)
#define COOP_TAIL_UNITS (ND / NH / COOP_T)
#if COOP_T % COOP_MID_WG || COOP_T % COOP_TAIL_WG || ND / MIDDLE % COOP_T || ND / NH % COOP_T
#error COOP_GRID: the workgroups of the passes do not fill the blocks
#endif

// The passes use the block's local memory one after the other
#define COOP_MID_LDS    (COOP_T * COOP_ELEM)
#define COOP_TAIL_LDS   (COOP_T / COOP_TAIL_WG * LDS_BYTES(2))
#define COOP_LDS        (COOP_MID_LDS > COOP_TAIL_LDS ? COOP_MID_LDS : COOP_TAIL_LDS)

#if COOP_TYPE == 1
#define COOP_NAME coopBottom
#define COOP_IN   fftMiddleIn
#define COOP_TAIL tailSquare
#define COOP_OUT  fftMiddleOut
#elif COOP_TYPE == 2
#define COOP_NAME coopBottomGF31
#define COOP_IN   fftMiddleInGF31
#define COOP_TAIL tailSquareGF31
#define COOP_OUT  fftMiddleOutGF31
#elif COOP_TYPE == 3
#define COOP_NAME coopBottomGF61
#define COOP_IN   fftMiddleInGF61
#define COOP_TAIL tailSquareGF61
#define COOP_OUT  fftMiddleOutGF61
#else
#error COOP_TYPE must be 1, 2 or 3
#endif

// io is not restrict, and may not be:  each pass reads what other blocks wrote in the pass before
KERNEL(COOP_T) COOP_NAME(global T2 *io, global u32 *gridSync, Trig midTrig, Trig tailTrig) {
  local int4 coopLds[(COOP_LDS + 15) / 16];

  u32 block = coopBlock(), blocks = coopBlocks(), me = coopThread();

  for (u32 unit = block; unit < COOP_MID_UNITS; unit += blocks) {
    COOP_IN(unit * (COOP_T / COOP_MID_WG) + me / COOP_MID_WG, coopLds, io, io, 0, midTrig);
    bar();            // the next unit reuses the local memory
  }

  grid_sync(gridSync);

  for (u32 unit = block; unit < COOP_TAIL_UNITS; unit += blocks) {
    COOP_TAIL(unit * (COOP_T / COOP_TAIL_WG) + me / COOP_TAIL_WG, coopLds, io, io, 0, tailTrig);
    bar();
  }

  grid_sync(gridSync);

  for (u32 unit = block; unit < COOP_MID_UNITS; unit += blocks) {
    COOP_OUT(unit * (COOP_T / COOP_MID_WG) + me / COOP_MID_WG, coopLds, io, io, 0, midTrig);
    bar();
  }
}
