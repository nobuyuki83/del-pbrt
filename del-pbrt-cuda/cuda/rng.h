#pragma once
#include <cstdint>

/// the finalizer of SplitMix64
__device__ inline uint64_t mix64(uint64_t v) {
  uint64_t z = v + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

/// PCG32 random number generator (<https://www.pcg-random.org>)
struct Rng {
  uint64_t state;

  /// every pair of the pixel and the sample has its own sequence, so the image
  /// does not depend on how the samples are divided into the kernel launches
  __device__ Rng(uint32_t i_pix, uint32_t i_sample) {
    state = mix64((static_cast<uint64_t>(i_sample) << 32) | i_pix);
  }

  /// independent random numbers do not need the correspondence of the dimensions
  __device__ void start_vertex(uint32_t) {}

  /// uniform random number in [0, 1)
  __device__ float uniform() {
    const uint64_t s = state;
    state = s * 6364136223846793005ULL + 1442695040888963407ULL;
    const uint32_t x = static_cast<uint32_t>(((s >> 18) ^ s) >> 27);
    const uint32_t r = static_cast<uint32_t>(s >> 59);
    const uint32_t v = (x >> r) | (x << ((32 - r) & 31));
    return static_cast<float>(v >> 8) * 0x1p-24f;
  }
};
