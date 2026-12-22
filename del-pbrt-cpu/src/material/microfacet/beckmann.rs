//! Beckmann microfacet distribution

pub fn roughness_to_alpha(roughness: f32) -> f32 {
    roughness
}

pub fn sample(alpha: f32, xi: &[f32; 2]) -> [f32; 3] {
    let phi = xi[1] * std::f32::consts::PI * 2f32;
    let tan_theta_sq = -alpha * alpha * (1f32 - xi[0]).ln();
    let cos_theta = 1f32 / (1f32 + tan_theta_sq).sqrt();
    let r = (1f32 - cos_theta * cos_theta).max(0f32).sqrt();
    [phi.cos() * r, phi.sin() * r, cos_theta]
}

pub fn g1(alpha: f32, v: &[f32; 3], m: &[f32; 3]) -> f32 {
    use del_geo_core::vec3;
    if vec3::dot(v, m) * v[2] <= 0f32 {
        return 0f32;
    }
    let cos_theta_sq = v[2] * v[2];
    let tan_theta = ((1f32 - cos_theta_sq).max(0f32).sqrt() / v[2]).abs();
    let a = 1f32 / (alpha * tan_theta);
    if a < 1.6f32 {
        (3.535f32 * a + 2.181f32 * a * a) / (1f32 + 2.276f32 * a + 2.577f32 * a * a)
    } else {
        1f32
    }
}

pub fn g(alpha: f32, wi: &[f32; 3], wo: &[f32; 3], m: &[f32; 3]) -> f32 {
    let g1i = g1(alpha, wi, m);
    let g1o = g1(alpha, wo, m);
    g1i * g1o
}

pub fn d(alpha: f32, m: &[f32; 3]) -> f32 {
    if m[2] <= 0f32 {
        return 0f32;
    }
    let alpha_sq = alpha * alpha;
    let cos_theta_sq = m[2] * m[2];
    let tan_theta_sq = (1f32 - cos_theta_sq).max(0f32) / cos_theta_sq;
    let cos_theta_qu = cos_theta_sq * cos_theta_sq;
    let d =
        std::f32::consts::FRAC_1_PI * (-tan_theta_sq / alpha_sq).exp() / (alpha_sq * cos_theta_qu);
    if d < f32::EPSILON {
        0f32
    } else {
        d
    }
}

/// the pdf of microfacet normal `m`
pub fn pdf(alpha: f32, m: &[f32; 3]) -> f32 {
    d(alpha, m) * m[2]
}
