//! Lambertian diffuse (pbrt-v4's "diffuse")

use rand::RngExt;

#[derive(Debug)]
pub struct Diffuse {
    pub reflectance: [f32; 3],
    pub reflectance_texture: usize, // valid if != usize:MAX
}

pub fn sample_brdf<RNG>(reflectance: &[f32; 3], rng: &mut RNG) -> ([f32; 3], [f32; 3], f32)
where
    RNG: rand::Rng,
{
    let wo = del_geo_core::hemisphere::sample_zup_cos_weighted(&[
        rng.random::<f32>(),
        rng.random::<f32>(),
    ]);
    use del_geo_core::vec3::Vec3;
    let brdf = reflectance.scale(std::f32::consts::FRAC_1_PI);
    let cos_hit = wo[2].clamp(f32::EPSILON, 1f32);
    let pdf = cos_hit * std::f32::consts::FRAC_1_PI;
    (wo, brdf, pdf)
}

pub fn eval_brdf(reflectance: &[f32; 3]) -> [f32; 3] {
    del_geo_core::vec3::scale(reflectance, 1. / std::f32::consts::PI)
}

/// pdf (w.r.t. the solid angle) of `sample_brdf` to sample `wo`
pub fn pdf_brdf(wo: &[f32; 3]) -> f32 {
    wo[2].max(0.) * std::f32::consts::FRAC_1_PI
}
