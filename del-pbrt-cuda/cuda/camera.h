#pragma once
#include <cstdint>

#include "del_geo/mat4_col_major.h"

struct Ray {
  cuda::std::array<float, 3> org;
  cuda::std::array<float, 3> dir;  // not normalized
};

/// perspective camera looking at the +z direction.
/// The same memory layout as `CameraView` in "camera.rs"
struct Camera {
  float transform_camlcl2world[16];
  float focal_dis;
  uint32_t img_w;
  uint32_t img_h;

  /// See `del_pbrt_cpu::camera::cast_ray_plus_z`
  /// * `dx`, `dy` - offset from the pixel center
  __device__ auto ray(uint32_t i_pix, float dx, float dy) const -> Ray {
    const float w = static_cast<float>(img_w);
    const float h = static_cast<float>(img_h);
    const float screen_w = img_w > img_h ? w / h : 1.f;
    const float screen_h = img_w > img_h ? 1.f : h / w;
    const float ix = static_cast<float>(i_pix % img_w);
    const float iy = static_cast<float>(i_pix / img_w);
    const float x = ((ix + 0.5f + dx) / w - 0.5f) * screen_w;
    const float y = (0.5f - (iy + 0.5f + dy) / h) * screen_h;
    const float z = focal_dis;
    const float *m = transform_camlcl2world;
    const float zero[3] = {0.f, 0.f, 0.f};
    return Ray{mat4_col_major::transform_homogeneous(m, zero),
               {m[0] * x + m[4] * y + m[8] * z, m[1] * x + m[5] * y + m[9] * z,
                m[2] * x + m[6] * y + m[10] * z}};
  }
};

/// tent filter (-1 .. +1)
__device__ float tent(float r0) {
  const float r1 = 2.f * r0;
  return r1 < 1.f ? sqrtf(r1) - 1.f : 1.f - sqrtf(2.f - r1);
}
