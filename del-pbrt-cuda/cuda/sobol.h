#pragma once
#include <cstdint>

#include "rng.h"

/// The first two dimensions of the Sobol sequence, as 32-bit fixed point numbers
__device__ inline uint32_t sobol2(uint32_t index, uint32_t i_axis) {
  if (i_axis == 0) {
    return __brev(index);
  }
  uint32_t y = 0;
  for (uint32_t column = 1u << 31; index != 0; index >>= 1) {
    if (index & 1) {
      y ^= column;
    }
    column ^= column >> 1;
  }
  return y;
}

/// Flip each bit depending on the seed and the bits higher than it
__device__ inline uint32_t owen_scramble(uint32_t v, uint32_t seed) {
  v = __brev(v);
  v ^= v * 0x3d20adeau;
  v += seed;
  v *= (seed >> 16) | 1u;
  v ^= v * 0x05526c56u;
  v ^= v * 0x53a22864u;
  return __brev(v);
}

/// Padded Sobol sampler with the Owen scrambling.
/// It gives the same numbers as `del_pbrt_cpu::sobol::SobolRng`, see it for the
/// details.
struct SobolRng {
  uint64_t seed;
  uint64_t seed_vertex;
  uint32_t i_sample;
  uint32_t i_dim;

  /// The dimensions until the first `start_vertex` are for the camera
  __device__ SobolRng(uint32_t i_pix, uint32_t i_sample)
      : seed(mix64(i_pix)),
        seed_vertex(mix64(seed)),
        i_sample(i_sample),
        i_dim(0) {}

  /// called at every vertex of a path before drawing the numbers for it
  __device__ void start_vertex(uint32_t i_vertex) {
    seed_vertex = mix64(seed ^ (1ULL + i_vertex));
    i_dim = 0;
  }

  /// the next dimension of the sample in [0, 1)
  __device__ float uniform() {
    const uint32_t i_pair = i_dim / 2;
    const uint32_t i_axis = i_dim % 2;
    ++i_dim;
    const uint64_t seed_pair = mix64(seed_vertex ^ i_pair);
    const uint32_t index =
        owen_scramble(i_sample, static_cast<uint32_t>(seed_pair));
    const uint64_t seed_dim = mix64(seed_pair ^ (1ULL + i_axis));
    const uint32_t v =
        owen_scramble(sobol2(index, i_axis), static_cast<uint32_t>(seed_dim));
    return static_cast<float>(v >> 8) * 0x1p-24f;
  }
};
