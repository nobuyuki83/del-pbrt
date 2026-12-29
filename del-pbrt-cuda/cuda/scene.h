#pragma once
#include <cfloat>
#include <cstdint>

#include "del_geo/aabb.h"
#include "del_geo/tri3.h"
#include "del_geo/vec3.h"

using V3f = cuda::std::array<float, 3>;

__device__ auto normalize(const V3f &a) -> V3f {
  return vec3::scale(a.data(), 1.f / vec3::norm(a.data()));
}

__device__ auto mult(const V3f &a, const V3f &b) -> V3f {
  return {a[0] * b[0], a[1] * b[1], a[2] * b[2]};
}

/// surface point hit by a ray
struct SurfacePoint {
  V3f pos;
  V3f nrm;       // unit normal facing the origin of the ray
  V3f emission;  // radiance toward the origin of the ray
  uint32_t i_material;

  __device__ bool is_emissive() const {
    return emission[0] != 0.f || emission[1] != 0.f || emission[2] != 0.f;
  }
};

struct LightSample {
  bool is_valid;
  V3f radiance;
  V3f uvec;   // unit direction to the light
  float pdf;  // w.r.t. the solid angle
};

/// Triangles in the world coordinates with a BVH.
/// The same memory layout as `SceneView` in "scene.rs"
struct Scene {
  static constexpr uint32_t INVALID = UINT32_MAX;
  static constexpr int STACK_SIZE = 64;  // `MAX_BVH_DEPTH` in "scene.rs"

  const float *tri2xyz;            // 9 values for each triangle
  const uint32_t *tri2material;
  const uint32_t *tri2light;       // `INVALID` if it does not emit light
  const uint32_t *node2tri_btree;  // [parent, left, right] or [parent, i_tri, INVALID]
  const float *node2aabb;
  const float *material2reflectance;
  const float *light2radiance;
  const uint32_t *light2twosided;
  const uint32_t *emitter2tri;  // triangles that emit light
  const float *emitter2cumsumarea;
  uint32_t num_emitter;

  /// Call `leaf(i_tri, t)` for the triangles hit by the ray at `0 < t < t_max`.
  /// * `leaf` - returns the new upper bound of `t`
  template <typename Leaf>
  __device__ void traverse(const float *ray_org, const float *ray_dir,
                           float t_max, Leaf leaf) const {
    struct Entry {
      uint32_t i_node;
      float t_enter;
    };
    Entry stack[STACK_SIZE];
    int n = 0;
    {
      const auto r =
          aabb::intersections_against_ray<3>(node2aabb, ray_org, ray_dir);
      if (!r) {
        return;
      }
      stack[n++] = {0, (*r)[0]};
    }
    while (n > 0) {
      const Entry e = stack[--n];
      if (e.t_enter >= t_max) {
        continue;
      }
      const uint32_t *node = node2tri_btree + e.i_node * 3;
      if (node[2] == INVALID) {
        const float *p = tri2xyz + node[1] * 9;
        const auto hit =
            tri3::intersection_against_ray(p, p + 3, p + 6, ray_org, ray_dir);
        if (hit && hit->ray_coeff > 0.f && hit->ray_coeff < t_max) {
          t_max = leaf(node[1], hit->ray_coeff);
        }
        continue;
      }
      const auto r0 = aabb::intersections_against_ray<3>(
          node2aabb + node[1] * 6, ray_org, ray_dir);
      const auto r1 = aabb::intersections_against_ray<3>(
          node2aabb + node[2] * 6, ray_org, ray_dir);
      // the nearer child is pushed last so that it is visited first
      const bool is_1_first = r0 && r1 && (*r1)[0] < (*r0)[0];
      if (is_1_first) {
        stack[n++] = {node[1], (*r0)[0]};
        stack[n++] = {node[2], (*r1)[0]};
      } else {
        if (r1) {
          stack[n++] = {node[2], (*r1)[0]};
        }
        if (r0) {
          stack[n++] = {node[1], (*r0)[0]};
        }
      }
    }
  }

  /// the closest triangle. `i_tri` is `INVALID` if there is no hit
  __device__ void first_hit(const float *ray_org, const float *ray_dir,
                            uint32_t &i_tri, float &t) const {
    i_tri = INVALID;
    t = FLT_MAX;
    traverse(ray_org, ray_dir, FLT_MAX, [&](uint32_t i, float t_hit) {
      i_tri = i;
      t = t_hit;
      return t_hit;
    });
  }

  /// if there is any triangle at `0 < t < t_max`
  __device__ bool is_occluded(const float *ray_org, const float *ray_dir,
                              float t_max) const {
    bool is_hit = false;
    traverse(ray_org, ray_dir, t_max, [&](uint32_t, float) {
      is_hit = true;
      return -FLT_MAX;  // terminate the traversal
    });
    return is_hit;
  }

  __device__ bool intersect(const V3f &ray_org, const V3f &ray_dir,
                            SurfacePoint &sp) const {
    uint32_t i_tri;
    float t;
    first_hit(ray_org.data(), ray_dir.data(), i_tri, t);
    if (i_tri == INVALID) {
      return false;
    }
    const float *p = tri2xyz + i_tri * 9;
    sp.pos = vec3::axpy(t, ray_dir.data(), ray_org.data());
    sp.nrm = normalize(tri3::normal(p, p + 3, p + 6));
    sp.emission = {0.f, 0.f, 0.f};
    sp.i_material = tri2material[i_tri];
    const bool is_front = vec3::dot(sp.nrm.data(), ray_dir.data()) < 0.f;
    const uint32_t i_light = tri2light[i_tri];
    if (i_light != INVALID && (is_front || light2twosided[i_light] != 0)) {
      const float *l = light2radiance + i_light * 3;
      sp.emission = {l[0], l[1], l[2]};
    }
    if (!is_front) {
      sp.nrm = {-sp.nrm[0], -sp.nrm[1], -sp.nrm[2]};
    }
    return true;
  }

  __device__ float area_emitters() const {
    return emitter2cumsumarea[num_emitter - 1];
  }

  /// Sample a point on the emitters uniformly, and cast a shadow ray.
  /// * `nrm_obs` - normal at `pos_obs`. The light behind it is ignored.
  __device__ auto sample_light(const V3f &pos_obs, const V3f &nrm_obs, float r0,
                               float r1) const -> LightSample {
    LightSample ls;
    ls.is_valid = false;
    if (num_emitter == 0) {
      return ls;
    }
    const float val = r0 * area_emitters();
    // the first emitter whose cumulative area is larger than `val`
    uint32_t i0 = 0, i1 = num_emitter - 1;
    while (i0 < i1) {
      const uint32_t im = (i0 + i1) / 2;
      if (emitter2cumsumarea[im] > val) {
        i1 = im;
      } else {
        i0 = im + 1;
      }
    }
    const float area0 = i0 == 0 ? 0.f : emitter2cumsumarea[i0 - 1];
    // reuse the random number
    float u = (val - area0) / (emitter2cumsumarea[i0] - area0);
    float v = r1;
    if (u + v > 1.f) {
      u = 1.f - u;
      v = 1.f - v;
    }
    const float bc[3] = {1.f - u - v, u, v};
    const uint32_t i_tri = emitter2tri[i0];
    const float *p = tri2xyz + i_tri * 9;
    const V3f pos_light =
        tri3::position_from_barycentric_coord(p, p + 3, p + 6, bc);
    const V3f nrm_light = normalize(tri3::normal(p, p + 3, p + 6));
    const V3f vec = vec3::sub(pos_light.data(), pos_obs.data());
    ls.uvec = normalize(vec);
    const float cos_light = -vec3::dot(nrm_light.data(), ls.uvec.data());
    if (cos_light <= 0.f || vec3::dot(ls.uvec.data(), nrm_obs.data()) <= 0.f) {
      return ls;
    }
    // `vec` reaches the light at t = 1
    if (is_occluded(pos_obs.data(), vec.data(), 1.f - 1.0e-3f)) {
      return ls;
    }
    const float *l = light2radiance + tri2light[i_tri] * 3;
    ls.radiance = {l[0], l[1], l[2]};
    ls.pdf = pdf_light(pos_obs, pos_light, nrm_light);
    ls.is_valid = true;
    return ls;
  }

  /// pdf (w.r.t. the solid angle at `pos_obs`) of `sample_light`
  __device__ float pdf_light(const V3f &pos_obs, const V3f &pos_light,
                             const V3f &nrm_light) const {
    const V3f vec = vec3::sub(pos_light.data(), pos_obs.data());
    const float r2 = vec3::dot(vec.data(), vec.data());
    const float cos_light =
        fabsf(vec3::dot(nrm_light.data(), vec.data())) / sqrtf(r2);
    return r2 / (cos_light * area_emitters());
  }
};
