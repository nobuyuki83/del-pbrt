//! Trowbridge-Reitz (GGX) microfacet distribution

/// pbrt-v4's `TrowbridgeReitzDistribution::RoughnessToAlpha` when `remap` is true
pub fn roughness_to_alpha(roughness: f32, remap: bool) -> f32 {
    if remap {
        roughness.max(0.).sqrt()
    } else {
        roughness
    }
}

/// normal distribution `D(m)` of the anisotropic GGX (`alpha = [alpha_x, alpha_y]`)
pub fn d(alpha: &[f32; 2], m: &[f32; 3]) -> f32 {
    if m[2] <= 0. {
        return 0.;
    }
    let x = m[0] / alpha[0];
    let y = m[1] / alpha[1];
    let a = x * x + y * y + m[2] * m[2];
    1. / (std::f32::consts::PI * alpha[0] * alpha[1] * a * a)
}

/// Smith's `Lambda(w)` of the anisotropic GGX
pub fn lambda(alpha: &[f32; 2], w: &[f32; 3]) -> f32 {
    let cos2 = w[2] * w[2];
    if cos2 == 0. {
        return f32::INFINITY;
    }
    let a2tan2 = (w[0] * w[0] * alpha[0] * alpha[0] + w[1] * w[1] * alpha[1] * alpha[1]) / cos2;
    ((1. + a2tan2).sqrt() - 1.) * 0.5
}

/// Smith's masking function `G1(w)`
pub fn g1(alpha: &[f32; 2], w: &[f32; 3]) -> f32 {
    1. / (1. + lambda(alpha, w))
}

/// height-correlated masking-shadowing function `G(wi, wo)`
pub fn g(alpha: &[f32; 2], wi: &[f32; 3], wo: &[f32; 3]) -> f32 {
    1. / (1. + lambda(alpha, wi) + lambda(alpha, wo))
}

/// sample the microfacet normal from the distribution of visible normals `D_wi(m)`
/// (E. Heitz, "Sampling the GGX Distribution of Visible Normals", JCGT 2018).
/// `wi` should be in the upper hemisphere.
pub fn sample_visible_normal(alpha: &[f32; 2], wi: &[f32; 3], u: &[f32; 2]) -> [f32; 3] {
    use del_geo_core::vec3;
    // stretch the view vector to the hemisphere configuration
    let vh = vec3::normalize(&[alpha[0] * wi[0], alpha[1] * wi[1], wi[2]]);
    let lensq = vh[0] * vh[0] + vh[1] * vh[1];
    let t1 = if lensq > 0. {
        let inv = 1. / lensq.sqrt();
        [-vh[1] * inv, vh[0] * inv, 0.]
    } else {
        [1., 0., 0.]
    };
    let t2 = vec3::cross(&vh, &t1);
    // sample the projected area
    let r = u[0].sqrt();
    let phi = 2. * std::f32::consts::PI * u[1];
    let p1 = r * phi.cos();
    let s = 0.5 * (1. + vh[2]);
    let p2 = (1. - s) * (1. - p1 * p1).max(0.).sqrt() + s * r * phi.sin();
    let p3 = (1. - p1 * p1 - p2 * p2).max(0.).sqrt();
    let nh = [
        p1 * t1[0] + p2 * t2[0] + p3 * vh[0],
        p1 * t1[1] + p2 * t2[1] + p3 * vh[1],
        p1 * t1[2] + p2 * t2[2] + p3 * vh[2],
    ];
    // unstretch
    vec3::normalize(&[alpha[0] * nh[0], alpha[1] * nh[1], nh[2].max(1.0e-6)])
}
