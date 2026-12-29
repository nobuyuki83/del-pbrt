pub struct AreaLight {
    pub spectrum_rgb: Option<[f32; 3]>,
    pub two_sided: bool,
}

/// Environment map in the equal-area octahedral mapping (the same as pbrt-v4)
pub struct EnvironmentLight {
    /// number of the pixels in the horizontal and the vertical directions
    img_shape: (usize, usize),
    /// radiance of each pixel. The first row is for `v = 0`.
    pix2rgb: Vec<[f32; 3]>,
    pix2brightness: Vec<f32>,
    /// cumulative sum of the brightness up to and including each pixel.
    /// `f64` is necessary for the accuracy, because there are millions of pixels.
    pix2cumsum: Vec<f64>,
    transform_lcl2world: [f32; 16],
    transform_world2lcl: [f32; 16],
}

impl EnvironmentLight {
    /// * `transform_lcl2world` - rotation (reflection can be included)
    pub fn new(
        img_shape: (usize, usize),
        pix2rgb: Vec<[f32; 3]>,
        transform_lcl2world: [f32; 16],
    ) -> Self {
        assert_eq!(img_shape.0 * img_shape.1, pix2rgb.len());
        let pix2brightness: Vec<f32> = pix2rgb
            .iter()
            .map(|c| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])
            .collect();
        let pix2cumsum: Vec<f64> = pix2brightness
            .iter()
            .scan(0f64, |sum, &v| {
                *sum += v as f64;
                Some(*sum)
            })
            .collect();
        assert!(*pix2cumsum.last().unwrap() > 0., "the light is black");
        EnvironmentLight {
            img_shape,
            pix2rgb,
            pix2cumsum,
            pix2brightness,
            transform_lcl2world,
            transform_world2lcl: del_geo_core::mat4_col_major::try_inverse_with_pivot(
                &transform_lcl2world,
            )
            .unwrap(),
        }
    }

    /// the same radiance from all the directions
    pub fn new_uniform(rgb: [f32; 3]) -> Self {
        let identity = del_geo_core::mat4_col_major::from_identity();
        Self::new((1, 1), vec![rgb], identity)
    }

    fn pixel_at(&self, uvec: &[f32; 3]) -> usize {
        let d = del_geo_core::mat4_col_major::transform_direction(&self.transform_world2lcl, uvec);
        let d = del_geo_core::vec3::normalize(&d).map(|v| v.clamp(-1., 1.));
        let [u, v] = del_geo_core::uvec3::map_to_unit2_equal_area(&d);
        let (w, h) = self.img_shape;
        let ix = ((u * w as f32) as usize).min(w - 1);
        let iy = ((v * h as f32) as usize).min(h - 1);
        iy * w + ix
    }

    fn pdf_pixel(&self, i_pix: usize) -> f32 {
        let num_pix = self.pix2rgb.len() as f64;
        let prob = self.pix2brightness[i_pix] as f64 / self.pix2cumsum.last().unwrap();
        (prob * num_pix / (4. * std::f64::consts::PI)) as f32
    }

    /// # Return
    /// (radiance: [f32;3], pdf: f32) where `pdf` is the density of `sample` w.r.t. the solid angle
    /// * `uvec` - unit direction toward the light
    pub fn radiance_and_pdf(&self, uvec: &[f32; 3]) -> ([f32; 3], f32) {
        let i_pix = self.pixel_at(uvec);
        (self.pix2rgb[i_pix], self.pdf_pixel(i_pix))
    }

    /// sample a direction in proportion to the brightness
    /// # Return
    /// (uvec: [f32;3], radiance: [f32;3], pdf: f32)
    pub fn sample<RNG: rand::Rng>(&self, rng: &mut RNG) -> ([f32; 3], [f32; 3], f32) {
        use rand::RngExt;
        let r = rng.random::<f64>() * self.pix2cumsum.last().unwrap();
        let i_pix = self.pix2cumsum.partition_point(|&sum| sum <= r);
        let i_pix = i_pix.min(self.pix2rgb.len() - 1);
        let (w, h) = self.img_shape;
        let u = ((i_pix % w) as f32 + rng.random::<f32>()) / w as f32;
        let v = ((i_pix / w) as f32 + rng.random::<f32>()) / h as f32;
        let d = del_geo_core::unit2::to_uvec3_equal_area(&[u.min(1.), v.min(1.)]);
        let d = del_geo_core::mat4_col_major::transform_direction(&self.transform_lcl2world, &d);
        let uvec = del_geo_core::vec3::normalize(&d);
        (uvec, self.pix2rgb[i_pix], self.pdf_pixel(i_pix))
    }
}

pub fn sample_trimesh_light(
    tri2cumsumarea: &[f32],
    r2: [f32; 2],
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[f32; 3]],
    vtx2nrm: &[[f32; 3]],
) -> ([f32; 3], [f32; 3]) {
    let point = del_msh_cpu::trimesh::sample_uniformly(tri2cumsumarea, r2[0], r2[1]);
    let light_pos = point.position(tri2vtx, vtx2xyz);
    let light_nrm =
        crate::shape::triangle_mesh_normal_at(tri2vtx, vtx2xyz, vtx2nrm, &light_pos, point.i_tri);
    let light_pos = del_geo_core::vec3::axpy(1.0e-3, &light_nrm, &light_pos);
    (light_pos, light_nrm)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// the sampling agrees with the lookup, and the pdf is normalized
    #[test]
    fn test_environment_light() {
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
        let (w, h) = (4, 4);
        let pix2rgb: Vec<[f32; 3]> = (0..w * h)
            .map(|i| [1. + i as f32, 2., (i % 3) as f32])
            .collect();
        // average over the sphere, since the areas of the pixels are equal
        let expected: [f32; 3] =
            std::array::from_fn(|i| pix2rgb.iter().map(|c| c[i]).sum::<f32>() / (w * h) as f32);
        let rotation = [
            0., 0., 1., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 1.,
        ];
        let light = EnvironmentLight::new((w, h), pix2rgb, rotation);
        let (num_sample, mut num_mismatch) = (100_000, 0);
        let mut sum = [[0f64; 3]; 2];
        for _ in 0..num_sample {
            let (uvec, rgb, pdf) = light.sample(&mut rng);
            // mismatch can happen only on the pixel boundaries
            num_mismatch += (light.radiance_and_pdf(&uvec) != (rgb, pdf)) as usize;
            use rand::RngExt;
            let uvec = del_geo_core::sphere::sample_surface_uniform(&[rng.random(), rng.random()]);
            let (rgb1, _) = light.radiance_and_pdf(&uvec);
            for i in 0..3 {
                sum[0][i] += (rgb[i] / pdf) as f64 / (4. * std::f64::consts::PI);
                sum[1][i] += rgb1[i] as f64;
            }
        }
        assert!(num_mismatch < 10, "{num_mismatch}");
        for i in 0..3 {
            for s in sum {
                let v = (s[i] / num_sample as f64) as f32;
                assert!(
                    (v - expected[i]).abs() < 0.02 * expected[i],
                    "{v} {}",
                    expected[i]
                );
            }
        }
    }
}
