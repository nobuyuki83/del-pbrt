//! pbrt-v4's "coateddiffuse": a diffuse base under a (rough) dielectric coating

use super::fresnel;
use super::microfacet::ggx;
use rand::RngExt;

#[derive(Debug)]
pub struct CoatedDiffuse {
    pub uroughness: f32,
    pub vroughness: f32,
    pub reflectance: [f32; 3],
    pub remaproughness: bool,
    /// index of refraction of the coating (pbrt's default is 1.5)
    pub eta: f32,
}

fn alpha(mat: &CoatedDiffuse, min_roughness: f32) -> [f32; 2] {
    // keep a tiny roughness to avoid the singularity of the perfect mirror
    let to_alpha = |r: f32| ggx::roughness_to_alpha(r.max(min_roughness), mat.remaproughness);
    [
        to_alpha(mat.uroughness).max(1.0e-3),
        to_alpha(mat.vroughness).max(1.0e-3),
    ]
}

/// BRDF of the coated diffuse: specular reflection at the rough dielectric coating (GGX)
/// plus the diffuse base seen through the coating,
///
/// `f = F(wi.m) D(m) G(wi,wo) / (4 cos_i cos_o)
///    + (1 - F(cos_i)) (1 - F(cos_o)) R / (pi eta^2 (1 - R Fdr_int))`,
///
/// where `Fdr_int` is the hemispherical Fresnel reflectance inside the coating,
/// which accounts for the light bouncing between the base and the coating.
/// The same model as Mitsuba's "roughplastic" (the transmission through the rough coating
/// is approximated by the smooth Fresnel term). Unlike pbrt-v4's stochastic `LayeredBxDF`,
/// this is deterministic, and the absorption in the coating ("thickness") is ignored.
///
/// `wi`, `wo`: unit vectors in the local frame (z-up), facing outward
pub fn eval_brdf(
    wi: &[f32; 3],
    wo: &[f32; 3],
    mat: &CoatedDiffuse,
    min_roughness: f32,
) -> [f32; 3] {
    if wi[2] <= 0. || wo[2] <= 0. {
        return [0f32; 3];
    }
    let alpha = alpha(mat, min_roughness);
    // specular lobe of the coating
    let spec = {
        let h = [wi[0] + wo[0], wi[1] + wo[1], wi[2] + wo[2]];
        let m = del_geo_core::vec3::normalize(&h);
        let f = fresnel::dielectric(del_geo_core::vec3::dot(wi, &m), mat.eta);
        f * ggx::d(&alpha, &m) * ggx::g(&alpha, wi, wo) / (4. * wi[2] * wo[2])
    };
    // diffuse base seen through the coating
    let t = (1. - fresnel::dielectric(wi[2], mat.eta)) * (1. - fresnel::dielectric(wo[2], mat.eta));
    let fdr_int = fresnel::diffuse_reflectance(1. / mat.eta);
    let scale = t / (std::f32::consts::PI * mat.eta * mat.eta);
    mat.reflectance
        .map(|r| spec + scale * r / (1. - r * fdr_int))
}

/// probability to sample the specular lobe
fn prob_specular(wi: &[f32; 3], mat: &CoatedDiffuse) -> f32 {
    let f = fresnel::dielectric(wi[2], mat.eta);
    let r = (mat.reflectance[0] + mat.reflectance[1] + mat.reflectance[2]) / 3.;
    let w_spec = f;
    let w_diff = (1. - f) * r;
    if w_spec + w_diff <= 0. {
        return 1.;
    }
    // sample the highlight often enough even when the base is bright
    (w_spec / (w_spec + w_diff)).clamp(0.25, 1.0)
}

/// pdf (w.r.t. the solid angle) of `coated_diffuse::sample_brdf` to sample `wo`
pub fn pdf_brdf(wi: &[f32; 3], wo: &[f32; 3], mat: &CoatedDiffuse, min_roughness: f32) -> f32 {
    if wi[2] <= 0. || wo[2] <= 0. {
        return 0.;
    }
    let alpha = alpha(mat, min_roughness);
    let h = [wi[0] + wo[0], wi[1] + wo[1], wi[2] + wo[2]];
    let m = del_geo_core::vec3::normalize(&h);
    // D_wi(m) / (4 wi.m) with D_wi(m) = G1(wi) max(0, wi.m) D(m) / wi.z
    let pdf_spec = ggx::g1(&alpha, wi) * ggx::d(&alpha, &m) / (4. * wi[2]);
    let pdf_diff = wo[2] * std::f32::consts::FRAC_1_PI;
    let p_spec = prob_specular(wi, mat);
    p_spec * pdf_spec + (1. - p_spec) * pdf_diff
}

/// sample the outgoing direction from the mixture of the specular lobe (visible normal sampling)
/// and the cosine-weighted hemisphere.
/// # Return
/// `Some((wo, brdf, pdf))` in the local frame (z-up), or `None` if the sample is rejected
pub fn sample_brdf<RNG>(
    wi: &[f32; 3],
    mat: &CoatedDiffuse,
    min_roughness: f32,
    rng: &mut RNG,
) -> Option<([f32; 3], [f32; 3], f32)>
where
    RNG: rand::Rng,
{
    if wi[2] <= 0. {
        return None;
    }
    let p_spec = prob_specular(wi, mat);
    let u = [rng.random::<f32>(), rng.random::<f32>()];
    let wo = if rng.random::<f32>() < p_spec {
        let alpha = alpha(mat, min_roughness);
        let m = ggx::sample_visible_normal(&alpha, wi, &u);
        let wi_dot_m = del_geo_core::vec3::dot(wi, &m);
        [
            2. * wi_dot_m * m[0] - wi[0],
            2. * wi_dot_m * m[1] - wi[1],
            2. * wi_dot_m * m[2] - wi[2],
        ]
    } else {
        del_geo_core::hemisphere::sample_zup_cos_weighted(&u)
    };
    if wo[2] <= 0. {
        return None;
    }
    let wo = del_geo_core::vec3::normalize(&wo);
    let pdf = pdf_brdf(wi, &wo, mat, min_roughness);
    if pdf <= 0. || !pdf.is_finite() {
        return None;
    }
    let brdf = eval_brdf(wi, &wo, mat, min_roughness);
    Some((wo, brdf, pdf))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    fn mat(roughness: f32, reflectance: [f32; 3]) -> CoatedDiffuse {
        CoatedDiffuse {
            uroughness: roughness,
            vroughness: roughness,
            reflectance,
            remaproughness: true,
            eta: 1.5,
        }
    }

    fn dir(theta_deg: f32, phi_deg: f32) -> [f32; 3] {
        let (t, p) = (theta_deg.to_radians(), phi_deg.to_radians());
        [t.sin() * p.cos(), t.sin() * p.sin(), t.cos()]
    }

    /// uniform sampling of the upper hemisphere (pdf = 1 / 2pi)
    fn uniform_hemisphere(rng: &mut rand_chacha::ChaChaRng) -> [f32; 3] {
        let z: f32 = rng.random();
        let phi = 2. * std::f32::consts::PI * rng.random::<f32>();
        let r = (1. - z * z).max(0.).sqrt();
        [r * phi.cos(), r * phi.sin(), z]
    }

    #[test]
    fn test_fresnel_diffuse_reflectance_fit() {
        // compare the polynomial fit with the numerical integration 2 int F(mu) mu dmu
        for eta in [1.5f32, 1. / 1.5, 1.33, 1. / 1.33] {
            let n = 100_000;
            let num = (0..n)
                .map(|i| {
                    let mu = (i as f32 + 0.5) / n as f32;
                    2. * fresnel::dielectric(mu, eta) * mu / n as f32
                })
                .sum::<f32>();
            let fit = fresnel::diffuse_reflectance(eta);
            assert!((num - fit).abs() < 5.0e-3, "{} {} {}", eta, num, fit);
        }
    }

    #[test]
    fn test_reciprocity() {
        for roughness in [0.01, 0.1, 0.5] {
            let m = mat(roughness, [0.4, 0.5, 0.6]);
            for (wi, wo) in [
                (dir(10., 0.), dir(60., 120.)),
                (dir(45., 30.), dir(45., 210.)),
                (dir(80., 0.), dir(5., 90.)),
            ] {
                let a = eval_brdf(&wi, &wo, &m, 0.);
                let b = eval_brdf(&wo, &wi, &m, 0.);
                for k in 0..3 {
                    assert!((a[k] - b[k]).abs() <= 1.0e-5 * a[k].max(1.), "{a:?} {b:?}");
                }
            }
        }
    }

    #[test]
    fn test_sampling_is_consistent_with_eval_and_pdf() {
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
        for roughness in [0.025, 0.15, 0.6] {
            let m = mat(roughness, [0.4, 0.2, 0.2]);
            for theta in [0f32, 30., 60., 85.] {
                let wi = dir(theta, 20.);
                // estimate the albedo int f cos dwo in two ways
                let n = 400_000;
                let mut albedo_is = [0f32; 3]; // importance sampling
                let mut albedo_uni = [0f32; 3]; // uniform sampling
                let mut pdf_integral = 0f32;
                for _ in 0..n {
                    if let Some((wo, f, pdf)) = sample_brdf(&wi, &m, 0., &mut rng) {
                        // returned values agree with eval / pdf functions
                        let f1 = eval_brdf(&wi, &wo, &m, 0.);
                        let pdf1 = pdf_brdf(&wi, &wo, &m, 0.);
                        assert!((pdf - pdf1).abs() <= 1.0e-4 * pdf);
                        assert!((f[0] - f1[0]).abs() <= 1.0e-4 * f[0]);
                        for k in 0..3 {
                            albedo_is[k] += f[k] * wo[2] / pdf / n as f32;
                        }
                    }
                    let wo = uniform_hemisphere(&mut rng);
                    let f = eval_brdf(&wi, &wo, &m, 0.);
                    let scale = 2. * std::f32::consts::PI / n as f32;
                    for k in 0..3 {
                        albedo_uni[k] += f[k] * wo[2] * scale;
                    }
                    pdf_integral += pdf_brdf(&wi, &wo, &m, 0.) * scale;
                }
                // the pdf integrates to one, minus the specular samples below the horizon
                assert!(pdf_integral < 1.02 && pdf_integral > 0.85, "{pdf_integral}");
                // uniform sampling of a sharp peak is noisy; compare the diffuse-dominated channel loosely
                for k in 0..3 {
                    let tol = if roughness < 0.1 { 0.1 } else { 0.03 };
                    assert!(
                        (albedo_is[k] - albedo_uni[k]).abs() < tol * albedo_is[k].max(0.1),
                        "roughness {roughness} theta {theta}: {albedo_is:?} {albedo_uni:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_energy_conservation() {
        // white furnace: with a white base the albedo must not exceed one
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(1);
        for roughness in [0.01, 0.15, 0.6] {
            let m = mat(roughness, [1., 1., 1.]);
            for theta in [0f32, 45., 75.] {
                let wi = dir(theta, 0.);
                let n = 200_000;
                let mut albedo = 0f32;
                for _ in 0..n {
                    if let Some((wo, f, pdf)) = sample_brdf(&wi, &m, 0., &mut rng) {
                        albedo += f[0] * wo[2] / pdf / n as f32;
                    }
                }
                assert!(
                    albedo < 1.01,
                    "roughness {roughness} theta {theta}: {albedo}"
                );
                // smooth coating at normal incidence loses almost nothing
                if roughness < 0.1 && theta == 0. {
                    assert!(albedo > 0.95, "{albedo}");
                }
            }
        }
        // a black base reflects only at the coating: about 4% at normal incidence
        let m = mat(0.01, [0., 0., 0.]);
        let mut albedo = 0f32;
        let n = 100_000;
        for _ in 0..n {
            if let Some((wo, f, pdf)) = sample_brdf(&dir(0., 0.), &m, 0., &mut rng) {
                albedo += f[0] * wo[2] / pdf / n as f32;
            }
        }
        assert!((albedo - 0.04).abs() < 0.005, "{albedo}");
    }
}
