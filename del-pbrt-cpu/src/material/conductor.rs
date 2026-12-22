//! rough conductor with the Beckmann distribution (pbrt-v4's "conductor")

use super::fresnel;
use super::microfacet::beckmann;
use rand::RngExt;

#[derive(Debug)]
pub struct Conductor {
    pub uroughness: f32,
    pub vroughness: f32,
    pub reflectance: [f32; 3],
    pub k: [f32; 3],
    pub eta: [f32; 3],
}

pub fn sample_brdf<RNG>(
    wi: &[f32; 3],
    reflectance: &[f32; 3],
    eta: &[f32; 3],
    k: &[f32; 3],
    roughness: f32,
    rng: &mut RNG,
) -> Option<([f32; 3], [f32; 3], f32)>
where
    RNG: rand::Rng,
{
    use del_geo_core::vec3::Vec3;
    if wi[2] < 0f32 {
        return None;
    }
    let sample_roughness: f32 = roughness;
    let alpha = beckmann::roughness_to_alpha(roughness);
    let sample_alpha = beckmann::roughness_to_alpha(sample_roughness);
    // sampling microfacet normal
    let m = beckmann::sample(sample_alpha, &[rng.random::<f32>(), rng.random::<f32>()]);
    assert!(!m[0].is_nan() && !m[1].is_nan() && !m[2].is_nan());
    // microfacet normal PDF
    let m_pdf = beckmann::pdf(sample_alpha, &m);
    assert!(!m_pdf.is_nan());
    //
    let wi_dot_m = wi.dot(&m);
    let wo = m.scale(2f32 * wi_dot_m).sub(wi);
    if wi_dot_m <= 0f32 || wo[2] <= 0f32 {
        return None;
    }
    // the masking shadow function
    let g = beckmann::g(alpha, wi, &wo, &m);
    assert!(!g.is_nan());
    let d = beckmann::d(alpha, &m);
    assert!(!d.is_nan());
    let pdf = m_pdf * 0.25f32 / wi_dot_m; // compute `pdf of wo` from `pdf of m`
    let f = fresnel::conductor_rgb(eta, k, wi_dot_m);
    let brdf = f
        .scale(g * d * 0.25f32 / (wi[2] * wo[2]))
        .element_wise_mult(reflectance); // 0.00281
    Some((wo, brdf, pdf))
}

pub fn eval_brdf(
    wi: &[f32; 3],
    wo: &[f32; 3],
    reflectance: &[f32; 3],
    eta: &[f32; 3],
    k: &[f32; 3],
    roughness: f32,
) -> [f32; 3] {
    use del_geo_core::vec3::Vec3;
    if wi[2] <= 0f32 || wo[2] <= 0f32 {
        return [0f32; 3];
    }
    let alpha = beckmann::roughness_to_alpha(roughness);
    let m = wi.add(wo).normalize();
    let wi_dot_m = wi.dot(&m);
    // the masking shadow function
    let g = beckmann::g(alpha, wi, wo, &m);
    let d = beckmann::d(alpha, &m);
    let f = fresnel::conductor_rgb(eta, k, wi_dot_m);
    f.scale(g * d * 0.25f32 / (wi[2] * wo[2]))
        .element_wise_mult(reflectance)
}

/// pdf (w.r.t. the solid angle) of `conductor::sample_brdf` to sample `wo`
pub fn pdf_brdf(wi: &[f32; 3], wo: &[f32; 3], roughness: f32) -> f32 {
    use del_geo_core::vec3::Vec3;
    if wi[2] < 0f32 || wo[2] <= 0f32 {
        return 0f32;
    }
    let alpha = beckmann::roughness_to_alpha(roughness);
    let m = wi.add(wo).normalize();
    let wi_dot_m = wi.dot(&m);
    if wi_dot_m <= 0f32 {
        return 0f32;
    }
    beckmann::pdf(alpha, &m) * 0.25f32 / wi_dot_m
}
