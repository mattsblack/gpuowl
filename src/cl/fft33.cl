// Copyright (C) Mihai Preda and George Woltman

#pragma once

#include "fft3.cl"
#include "fft11.cl"

// Radix-33 DFT, y_k = sum_n u_n w^(nk) in natural order, as 3 x 11 Good-Thomas (see fftpfa2body.cl):  inputs n = 11 n1 + 3 n2,
// outputs k = 22 k1 + 12 k2 (mod 33).  Only the radix-PFA of a MIDDLE=33 PFA middle uses it.  11 radix-3 + 3 radix-11 DFTs.
// Not for FP64:  trigCoefs (Trig.cpp) has no table for an odd factor 33, so the types with FP64 have no MIDDLE 33.

#define PFA2_NAME fft33
#define PFA2_N1 3
#define PFA2_N2 11
#define PFA2_F1 fft3
#define PFA2_F2 fft11
#define PFA2_K1 22
#define PFA2_K2 12

#if FFT_FP32
#define PFA2_T F2
#include "fftpfa2body.cl"
#endif

#if NTT_GF31
#if PFA == 33 && PFA_W31 != 392483048u
#error PFA_W31 does not match the root fft3.cl and fft11.cl assume (w^11 and w^3, pfaRootOfUnity in TrigBufCache.cpp)
#endif
#define PFA2_T GF31
#include "fftpfa2body.cl"
#endif

#if NTT_GF61
#if PFA == 33 && PFA_W61 != 148397494762984903u
#error PFA_W61 does not match the root fft3.cl and fft11.cl assume (w^11 and w^3, pfaRootOfUnity in TrigBufCache.cpp)
#endif
#define PFA2_T GF61
#include "fftpfa2body.cl"
#endif

#undef PFA2_NAME
#undef PFA2_N1
#undef PFA2_N2
#undef PFA2_F1
#undef PFA2_F2
#undef PFA2_K1
#undef PFA2_K2
