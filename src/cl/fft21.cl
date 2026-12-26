// Copyright (C) Mihai Preda and George Woltman

#pragma once

#include "fft3.cl"
#include "fft7.cl"

// Radix-21 DFT, y_k = sum_n u_n w^(nk) in natural order, as 3 x 7 Good-Thomas (see fftpfa2body.cl):  inputs n = 7 n1 + 3 n2,
// outputs k = 7 k1 + 15 k2 (mod 21).  Only the radix-PFA of a MIDDLE=21 PFA middle uses it.  7 radix-3 + 3 radix-7 DFTs.

#define PFA2_NAME fft21
#define PFA2_N1 3
#define PFA2_N2 7
#define PFA2_F1 fft3
#define PFA2_F2 fft7
#define PFA2_K1 7
#define PFA2_K2 15

#if FFT_FP64
#define PFA2_T T2
#include "fftpfa2body.cl"
#endif

#if FFT_FP32
#define PFA2_T F2
#include "fftpfa2body.cl"
#endif

#if NTT_GF31
#if PFA == 21 && PFA_W31 != 1295308677u
#error PFA_W31 does not match the root fft3.cl and fft7.cl assume (w^7 and w^3, pfaRootOfUnity in TrigBufCache.cpp)
#endif
#define PFA2_T GF31
#include "fftpfa2body.cl"
#endif

#if NTT_GF61
#if PFA == 21 && PFA_W61 != 712608377804628304u
#error PFA_W61 does not match the root fft3.cl and fft7.cl assume (w^7 and w^3, pfaRootOfUnity in TrigBufCache.cpp)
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
