// Copyright (C) Mihai Preda and George Woltman

// No #pragma once:  fft21.cl and fft33.cl include this once per data type, with
//   PFA2_T     the element type (T2, F2, GF31 or GF61)
//   PFA2_NAME  the function to define, e.g. fft21
//   PFA2_N1, PFA2_N2  the coprime factors, N = N1 * N2
//   PFA2_F1, PFA2_F2  the natural-order radix-N1 and radix-N2 DFTs of that type
//   PFA2_K1, PFA2_K2  the output CRT multipliers:  K1 = N2 * (N2^-1 mod N1), K2 = N1 * (N1^-1 mod N2)
//
// Radix-N DFT, y_k = sum_n u_n w^(nk), as an N1 x N2 Good-Thomas transform, which needs no twiddles:  inputs n = N2 n1 + N1 n2,
// outputs k = K1 k1 + K2 k2 (mod N), i.e. k = k1 mod N1 and k = k2 mod N2.  Then w^(nk) = (w^N2)^(n1 k1) (w^N1)^(n2 k2):  the radix-N1
// DFTs use the root w^N2 and the radix-N2 ones w^N1.  For the FP types w = e^(2 pi i / N), so those are e^(2 pi i / N1) and
// e^(2 pi i / N2), the roots of the hand-tuned fftN.  For GF31 and GF61 w = g^((p-1)/N) (pfaRootOfUnity), so they are g^((p-1)/N1) and
// g^((p-1)/N2), the roots hardwired in fft3.cl, fft7.cl and fft11.cl.  Each DFT runs on a small gathered array, as fft15(GF61).
// The GF DFTs take canonical (reduced) inputs and return canonical outputs, so they chain without extra reductions.

void OVERLOAD PFA2_NAME(PFA2_T *u) {
  PFA2_T b[PFA2_N1 * PFA2_N2];
  #pragma unroll
  for (u32 n2 = 0; n2 < PFA2_N2; ++n2) {
    PFA2_T t[PFA2_N1];
    #pragma unroll
    for (u32 n1 = 0; n1 < PFA2_N1; ++n1) { t[n1] = u[(PFA2_N2 * n1 + PFA2_N1 * n2) % (PFA2_N1 * PFA2_N2)]; }
    PFA2_F1(t);
    #pragma unroll
    for (u32 k1 = 0; k1 < PFA2_N1; ++k1) { b[PFA2_N1 * n2 + k1] = t[k1]; }
  }
  #pragma unroll
  for (u32 k1 = 0; k1 < PFA2_N1; ++k1) {
    PFA2_T t[PFA2_N2];
    #pragma unroll
    for (u32 n2 = 0; n2 < PFA2_N2; ++n2) { t[n2] = b[PFA2_N1 * n2 + k1]; }
    PFA2_F2(t);
    #pragma unroll
    for (u32 k2 = 0; k2 < PFA2_N2; ++k2) { u[(PFA2_K1 * k1 + PFA2_K2 * k2) % (PFA2_N1 * PFA2_N2)] = t[k2]; }
  }
}

#undef PFA2_T
