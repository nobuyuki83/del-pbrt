#include <cuda_runtime.h>

#include "camera.h"
#include "material.h"
#include "rng.h"
#include "scene.h"
#include "sobol.h"

/// The same values as `Integrator` in "path_tracer.rs"
enum class Integrator : uint32_t {
  PathTracing = 0,
  NextEventEstimation = 1,
  Mis = 2,
};

/// The same values as `Sampler` in "path_tracer.rs"
enum class Sampler : uint32_t {
  Independent = 0,
  Sobol = 1,
};

/// offset of the ray origin from the surface
constexpr float RAY_OFFSET = 1.0e-3f;

/// `rad += throughput * brdf * light * w`
__device__ void accumulate(V3f &rad, const V3f &throughput, const V3f &brdf,
                           const V3f &light, float w) {
  for (int i = 0; i < 3; ++i) {
    rad[i] += throughput[i] * brdf[i] * light[i] * w;
  }
}

/// `radiance_pt`, `radiance_nee`, and `radiance_mis` in
/// `del_pbrt_cpu::integrator`. They are different only in the way to find the
/// direct light, so they are merged here.
template <Integrator INTEGRATOR, typename RNG>
__device__ auto radiance(const Ray &ray0, const Scene &scene,
                         uint32_t max_depth, RNG &rng) -> V3f {
  V3f rad = {0.f, 0.f, 0.f};
  V3f throughput = {1.f, 1.f, 1.f};
  Ray ray = ray0;
  for (uint32_t i_depth = 0; i_depth < max_depth; ++i_depth) {
    rng.start_vertex(i_depth);
    SurfacePoint sp;
    if (!scene.intersect(ray.org, ray.dir, sp)) {
      break;
    }
    if (INTEGRATOR == Integrator::PathTracing || i_depth == 0) {
      vec3::add_inplace(rad.data(), mult(sp.emission, throughput).data());
    }
    const float *reflectance = scene.material2reflectance + sp.i_material * 3;
    const V3f org_next = vec3::axpy(RAY_OFFSET, sp.nrm.data(), sp.pos.data());
    if (INTEGRATOR != Integrator::PathTracing && !sp.is_emissive()) {
      // sample the light
      const float r0 = rng.uniform();
      const float r1 = rng.uniform();
      const LightSample ls = scene.sample_light(org_next, sp.nrm, r0, r1);
      if (ls.is_valid) {
        const float cos = vec3::dot(ls.uvec.data(), sp.nrm.data());
        float w = cos / ls.pdf;
        if (INTEGRATOR == Integrator::Mis) {
          w *= ls.pdf / (ls.pdf + hemisphere::pdf_cos_weighted(cos));
        }
        accumulate(rad, throughput, diffuse::eval_brdf(reflectance),
                   ls.radiance, w);
      }
    }
    if (INTEGRATOR == Integrator::Mis && !sp.is_emissive()) {
      // sample the material to find the light
      const auto bs = diffuse::sample_brdf(reflectance, sp.nrm, rng);
      SurfacePoint sl;
      if (scene.intersect(org_next, bs.wo, sl) && sl.is_emissive()) {
        const float pdf_light = scene.pdf_light(org_next, sl.pos, sl.nrm);
        accumulate(rad, throughput, bs.brdf, sl.emission,
                   bs.cos / (bs.pdf + pdf_light));
      }
    }
    if (i_depth + 1 == max_depth) {
      break;
    }
    const auto bs = diffuse::sample_brdf(reflectance, sp.nrm, rng);
    throughput = mult(throughput, vec3::scale(bs.brdf.data(), bs.cos / bs.pdf));
    // russian roulette
    const float prob = fminf(
        fmaxf(throughput[0], fmaxf(throughput[1], throughput[2])), 1.f);
    if (rng.uniform() >= prob) {
      break;
    }
    throughput = vec3::scale(throughput.data(), 1.f / prob);
    ray = Ray{org_next, bs.wo};
  }
  return rad;
}

template <Integrator INTEGRATOR, typename RNG>
__device__ void render_pixel(uint32_t i_pix, float *pix2rgb,
                             uint32_t i_sample_begin, uint32_t i_sample_end,
                             uint32_t max_depth, const Camera &camera,
                             const Scene &scene) {
  V3f sum = {0.f, 0.f, 0.f};
  for (uint32_t i_sample = i_sample_begin; i_sample < i_sample_end;
       ++i_sample) {
    RNG rng(i_pix, i_sample);
    const float dx = tent(rng.uniform());
    const float dy = tent(rng.uniform());
    const Ray ray = camera.ray(i_pix, dx, dy);
    const V3f rad = radiance<INTEGRATOR>(ray, scene, max_depth, rng);
    vec3::add_inplace(sum.data(), rad.data());
  }
  vec3::add_inplace(pix2rgb + i_pix * 3, sum.data());
}

template <typename RNG>
__device__ void render_pixel(Integrator integrator, uint32_t i_pix,
                             float *pix2rgb, uint32_t i_sample_begin,
                             uint32_t i_sample_end, uint32_t max_depth,
                             const Camera &camera, const Scene &scene) {
  switch (integrator) {
    case Integrator::PathTracing:
      render_pixel<Integrator::PathTracing, RNG>(
          i_pix, pix2rgb, i_sample_begin, i_sample_end, max_depth, camera,
          scene);
      break;
    case Integrator::NextEventEstimation:
      render_pixel<Integrator::NextEventEstimation, RNG>(
          i_pix, pix2rgb, i_sample_begin, i_sample_end, max_depth, camera,
          scene);
      break;
    case Integrator::Mis:
      render_pixel<Integrator::Mis, RNG>(i_pix, pix2rgb, i_sample_begin,
                                         i_sample_end, max_depth, camera,
                                         scene);
      break;
  }
}

extern "C" {

/// Add the radiance of the samples in `[i_sample_begin, i_sample_end)`
__global__ void add_radiance(float *pix2rgb, uint32_t i_sample_begin,
                             uint32_t i_sample_end, uint32_t max_depth,
                             uint32_t integrator, uint32_t sampler,
                             Camera camera, Scene scene) {
  const uint32_t i_pix = blockIdx.x * blockDim.x + threadIdx.x;
  if (i_pix >= camera.img_w * camera.img_h) {
    return;
  }
  const auto integrator_ = static_cast<Integrator>(integrator);
  switch (static_cast<Sampler>(sampler)) {
    case Sampler::Independent:
      render_pixel<Rng>(integrator_, i_pix, pix2rgb, i_sample_begin,
                        i_sample_end, max_depth, camera, scene);
      break;
    case Sampler::Sobol:
      render_pixel<SobolRng>(integrator_, i_pix, pix2rgb, i_sample_begin,
                             i_sample_end, max_depth, camera, scene);
      break;
  }
}

/// The numbers of `SobolRng`, to compare them with the CPU version.
/// Each thread is a sample, which draws `num_dim` numbers for the camera and
/// for each of the `num_vertex` vertices.
__global__ void sobol_numbers(float *out, uint32_t num_sample, uint32_t seed,
                              uint32_t num_vertex, uint32_t num_dim) {
  const uint32_t i_sample = blockIdx.x * blockDim.x + threadIdx.x;
  if (i_sample >= num_sample) {
    return;
  }
  out += i_sample * (num_vertex + 1) * num_dim;
  SobolRng rng(seed, i_sample);
  for (uint32_t i = 0; i <= num_vertex; ++i) {
    if (i > 0) {
      rng.start_vertex(i - 1);
    }
    for (uint32_t i_dim = 0; i_dim < num_dim; ++i_dim) {
      *out++ = rng.uniform();
    }
  }
}

/// The first hit of the rays through the pixel centers.
/// The values are zero if there is no hit.
__global__ void first_hit(float *pix2depth, float *pix2reflectance,
                          Camera camera, Scene scene) {
  const uint32_t i_pix = blockIdx.x * blockDim.x + threadIdx.x;
  if (i_pix >= camera.img_w * camera.img_h) {
    return;
  }
  const Ray ray = camera.ray(i_pix, 0.f, 0.f);
  uint32_t i_tri;
  float t;
  scene.first_hit(ray.org.data(), ray.dir.data(), i_tri, t);
  const bool is_hit = i_tri != Scene::INVALID;
  pix2depth[i_pix] = is_hit ? t : 0.f;
  for (int i = 0; i < 3; ++i) {
    pix2reflectance[i_pix * 3 + i] =
        is_hit ? scene.material2reflectance[scene.tri2material[i_tri] * 3 + i]
               : 0.f;
  }
}

}  // extern "C"
