#pragma once
#include "del_geo/hemisphere.h"
#include "scene.h"

/// Lambertian diffuse. See `del_pbrt_cpu::material::diffuse`
namespace diffuse {

struct Sample {
  V3f wo;
  V3f brdf;
  float pdf;
  float cos;  // cosine between `wo` and the normal
};

__device__ auto eval_brdf(const float *reflectance) -> V3f {
  return vec3::scale(reflectance, 0.318309886183791f);
}

template <typename RNG>
__device__ auto sample_brdf(const float *reflectance, const V3f &nrm, RNG &rng)
    -> Sample {
  const float r0 = rng.uniform();
  const float r1 = rng.uniform();
  const V3f wo = hemisphere::sample_cos_weighted(nrm.data(), r0, r1);
  const float cos = fmaxf(vec3::dot(wo.data(), nrm.data()), FLT_EPSILON);
  return Sample{wo, eval_brdf(reflectance), hemisphere::pdf_cos_weighted(cos),
                cos};
}

}  // namespace diffuse
