use rand::RngExt;
#[derive(Debug)]
pub enum Material {
    None,
    Diff(DiffuseMaterial),
    Cond(ConductorMaterial),
    CoaDiff(CoatedDiffuse),
}

#[derive(Debug)]
pub struct DiffuseMaterial {
    pub reflectance: [f32; 3],
    pub reflectance_texture: usize, // valid if != usize:MAX
}

#[derive(Debug)]
pub struct ConductorMaterial {
    pub uroughness: f32,
    pub vroughness: f32,
    pub reflectance: [f32; 3],
    pub k: [f32; 3],
    pub eta: [f32; 3],
}

#[derive(Debug)]
pub struct DielectricMaterial {
    pub uroughness: f32,
    pub vroughness: f32,
    pub remaproughness: bool,
    pub eta: [f32; 3],
}

/// pbrt-v4's "coateddiffuse": a diffuse base under a (rough) dielectric coating
#[derive(Debug)]
pub struct CoatedDiffuse {
    pub uroughness: f32,
    pub vroughness: f32,
    pub reflectance: [f32; 3],
    pub remaproughness: bool,
    /// index of refraction of the coating (pbrt's default is 1.5)
    pub eta: f32,
}

pub fn sample_brdf_diffuse<RNG>(reflectance: &[f32; 3], rng: &mut RNG) -> ([f32; 3], [f32; 3], f32)
where
    RNG: rand::Rng,
{
    let ray_dir_next =
        crate::sampling::hemisphere_zup_cos_weighted(&[rng.random::<f32>(), rng.random::<f32>()]);
    use del_geo_core::vec3::Vec3;
    let brdf = reflectance.scale(std::f32::consts::FRAC_1_PI);
    let cos_hit = ray_dir_next[2].clamp(f32::EPSILON, 1f32);
    let pdf = cos_hit * std::f32::consts::FRAC_1_PI;
    (ray_dir_next, brdf, pdf)
}

pub fn eval_brdf_diffuse(reflectance: &[f32; 3]) -> [f32; 3] {
    del_geo_core::vec3::scale(reflectance, 1. / std::f32::consts::PI)
}

// --------------------------

pub fn microfacet_beckmann_roughness_to_alpha(roughness: f32) -> f32 {
    roughness
}

pub fn microfacet_beckmann_sample(alpha: f32, xi: &[f32; 2]) -> [f32; 3] {
    let phi = xi[1] * std::f32::consts::PI * 2f32;
    let tan_theta_sq = -alpha * alpha * (1f32 - xi[0]).ln();
    let cos_theta = 1f32 / (1f32 + tan_theta_sq).sqrt();
    let r = (1f32 - cos_theta * cos_theta).max(0f32).sqrt();
    [phi.cos() * r, phi.sin() * r, cos_theta]
}

pub fn microfacet_beckman_g1(alpha: f32, v: &[f32; 3], m: &[f32; 3]) -> f32 {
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

pub fn microfacet_distribution_g(alpha: f32, i: &[f32; 3], o: &[f32; 3], m: &[f32; 3]) -> f32 {
    let g1i = microfacet_beckman_g1(alpha, i, m);
    let g1o = microfacet_beckman_g1(alpha, o, m);
    g1i * g1o
}

fn microfacet_beckmann_d(alpha: f32, m: &[f32; 3]) -> f32 {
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
pub fn microfacet_beckmann_pdf(alpha: f32, m: &[f32; 3]) -> f32 {
    microfacet_beckmann_d(alpha, m) * m[2]
}

/// From "PHYSICALLY BASED LIGHTING CALCULATIONS FOR COMPUTER GRAPHICS" by Peter Shirley
/// <http://www.cs.virginia.edu/~jdl/bib/globillum/shirley_thesis.pdf>
pub fn fresnel_conductor_reflectance(eta: f32, k: f32, cos_theta_i: f32) -> f32 {
    let cos_theta_isq = cos_theta_i * cos_theta_i;
    let sin_theta_isq = (1f32 - cos_theta_isq).max(0f32);
    let sin_theta_iqu = sin_theta_isq * sin_theta_isq;

    let inner_term = eta * eta - k * k - sin_theta_isq;
    let a_sq_plus_bsq = (inner_term * inner_term + 4f32 * eta * eta * k * k)
        .max(0f32)
        .sqrt();
    let a = ((a_sq_plus_bsq + inner_term) * 0.5f32).max(0f32).sqrt();

    let rs = ((a_sq_plus_bsq + cos_theta_isq) - (2f32 * a * cos_theta_i))
        / ((a_sq_plus_bsq + cos_theta_isq) + (2f32 * a * cos_theta_i));
    let rp = ((cos_theta_isq * a_sq_plus_bsq + sin_theta_iqu)
        - (2f32 * a * cos_theta_i * sin_theta_isq))
        / ((cos_theta_isq * a_sq_plus_bsq + sin_theta_iqu)
            + (2f32 * a * cos_theta_i * sin_theta_isq));
    0.5f32 * (rs + rs * rp)
}

fn fresnel_conductor_reflectance_rgb(eta: &[f32; 3], k: &[f32; 3], cos_theta_i: f32) -> [f32; 3] {
    [
        fresnel_conductor_reflectance(eta[0], k[0], cos_theta_i),
        fresnel_conductor_reflectance(eta[1], k[1], cos_theta_i),
        fresnel_conductor_reflectance(eta[2], k[2], cos_theta_i),
    ]
}

pub fn sample_brdf_rough_conductor<RNG>(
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
    let alpha = microfacet_beckmann_roughness_to_alpha(roughness);
    let sample_alpha = microfacet_beckmann_roughness_to_alpha(sample_roughness);
    // sampling microfacet normal
    let m = microfacet_beckmann_sample(sample_alpha, &[rng.random::<f32>(), rng.random::<f32>()]);
    assert!(!m[0].is_nan() && !m[1].is_nan() && !m[2].is_nan());
    // microfacet normal PDF
    let m_pdf = microfacet_beckmann_pdf(sample_alpha, &m);
    assert!(!m_pdf.is_nan());
    //
    let wi_dot_m = wi.dot(&m);
    let wo = m.scale(2f32 * wi_dot_m).sub(wi);
    if wi_dot_m <= 0f32 || wo[2] <= 0f32 {
        return None;
    }
    // the masking shadow function
    let g = microfacet_distribution_g(alpha, wi, &wo, &m);
    assert!(!g.is_nan());
    let d = microfacet_beckmann_d(alpha, &m);
    assert!(!d.is_nan());
    let pdf = m_pdf * 0.25f32 / wi_dot_m; // compute `pdf of wo` from `pdf of m`
    let f = fresnel_conductor_reflectance_rgb(eta, k, wi_dot_m);
    let brdf = f
        .scale(g * d * 0.25f32 / (wi[2] * wo[2]))
        .element_wise_mult(reflectance); // 0.00281
    Some((wo, brdf, pdf))
}

pub fn eval_brdf_rough_conductor(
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
    let alpha = microfacet_beckmann_roughness_to_alpha(roughness);
    let m = wi.add(wo).normalize();
    let wi_dot_m = wi.dot(&m);
    // the masking shadow function
    let g = microfacet_distribution_g(alpha, wi, wo, &m);
    let d = microfacet_beckmann_d(alpha, &m);
    let f = fresnel_conductor_reflectance_rgb(eta, k, wi_dot_m);
    f.scale(g * d * 0.25f32 / (wi[2] * wo[2]))
        .element_wise_mult(reflectance)
}

/// pdf (w.r.t. the solid angle) of `sample_brdf_rough_conductor` to sample `wo`
pub fn pdf_brdf_rough_conductor(wi: &[f32; 3], wo: &[f32; 3], roughness: f32) -> f32 {
    use del_geo_core::vec3::Vec3;
    if wi[2] < 0f32 || wo[2] <= 0f32 {
        return 0f32;
    }
    let alpha = microfacet_beckmann_roughness_to_alpha(roughness);
    let m = wi.add(wo).normalize();
    let wi_dot_m = wi.dot(&m);
    if wi_dot_m <= 0f32 {
        return 0f32;
    }
    microfacet_beckmann_pdf(alpha, &m) * 0.25f32 / wi_dot_m
}

#[allow(unused_variables)]
pub fn sample_brdf_dielectric<RNG>(
    wi: &[f32; 3],
    reflectance: &[f32; 3],
    eta: &[f32; 3],
    uroughness: f32,
    vroughness: f32,
    rng: &mut RNG,
) -> Option<([f32; 3], [f32; 3], f32)>
where
    RNG: rand::Rng,
{
    let smooth = |x: f32, y: f32| x.max(y) < 1e-3;
    // specular
    if eta.iter().all(|&x| x == 1.) || (smooth(uroughness, vroughness)) {
        let cos_theta_i = wi[2];
        // reflectance
        let r = fresnel_dielectric_reflectance_rgb(eta, cos_theta_i);
        // transmission
        let t = [1. - r[0], 1. - r[1], 1. - r[2]];

        let pr = r;
        let pt = t;

        let rdms = [
            rng.random::<f32>(),
            rng.random::<f32>(),
            rng.random::<f32>(),
        ];
        //TODO: sample btdf or brdf
    } else {
        // TODO: roughness sampling
    }
    todo!();
}

pub fn fresnel_dielectric_reflectance_rgb(eta: &[f32; 3], mut cos_theta_i: f32) -> [f32; 3] {
    cos_theta_i = cos_theta_i.clamp(-1., 1.);
    let mut eta_local = *eta;
    // potential filp
    if cos_theta_i < 0. {
        cos_theta_i = -cos_theta_i;
        eta_local = [1. / eta[0], 1. / eta[1], 1. / eta[2]];
    }

    let sqr_sin_theta_i = (1. - cos_theta_i * cos_theta_i).sqrt();
    let cos_theta_t: Vec<f32> = eta_local
        .iter()
        .map(|i_eta| {
            let sqr_eta = i_eta * i_eta;
            (1. - sqr_sin_theta_i / sqr_eta).sqrt()
        })
        .collect();

    [
        fresnel_dielectric_reflectance(eta_local[0], cos_theta_i, cos_theta_t[0]),
        fresnel_dielectric_reflectance(eta_local[1], cos_theta_i, cos_theta_t[1]),
        fresnel_dielectric_reflectance(eta_local[2], cos_theta_i, cos_theta_t[2]),
    ]
}

// <https://pbr-book.org/4ed/Reflection_Models/Specular_Reflection_and_Transmission.html#FrDielectric >
pub fn fresnel_dielectric_reflectance(mut eta: f32, mut cos_theta_i: f32, cos_theta_t: f32) -> f32 {
    cos_theta_i = cos_theta_i.clamp(-1., 1.);
    // potential filp
    if cos_theta_i < 0. {
        eta = 1. / eta;
        cos_theta_i = -cos_theta_i;
    }

    let r_parl = (eta * cos_theta_i - cos_theta_t) / (eta * cos_theta_i + cos_theta_t);
    let r_perp = (cos_theta_i - eta * cos_theta_t) / (cos_theta_i + eta * cos_theta_t);

    (r_parl * r_parl + r_perp * r_perp) / 2.
}

pub fn sample_brdf<RNG>(
    mat: &Material,
    obj_nrm: &[f32; 3],
    ray_in_outward_world: &[f32; 3],
    rng: &mut RNG,
    min_roughness: f32,
) -> Option<([f32; 3], [f32; 3], f32)>
where
    RNG: rand::Rng,
{
    use del_geo_core::mat3_col_major;
    use del_geo_core::vec3;
    debug_assert!((vec3::norm(obj_nrm) - 1f32).abs() < 1.0e-5);
    debug_assert!((vec3::norm(ray_in_outward_world) - 1f32).abs() < 1.0e-5);
    let transform_objlcl2world = mat3_col_major::transform_lcl2world_given_local_z(obj_nrm);
    let transform_world2objlcl = mat3_col_major::transpose(&transform_objlcl2world);
    let (ray_out_objlcl, brdf, pdf) = match mat {
        Material::Diff(a) => sample_brdf_diffuse(&a.reflectance, rng),
        Material::Cond(b) => {
            let ray_in_objlcl =
                mat3_col_major::mult_vec(&transform_world2objlcl, ray_in_outward_world);
            sample_brdf_rough_conductor(
                &ray_in_objlcl,
                &b.reflectance,
                &b.eta,
                &b.k,
                b.uroughness.max(min_roughness),
                rng,
            )?
        }
        Material::CoaDiff(c) => {
            let ray_in_objlcl =
                mat3_col_major::mult_vec(&transform_world2objlcl, ray_in_outward_world);
            sample_brdf_coated_diffuse(&ray_in_objlcl, c, min_roughness, rng)?
        }
        Material::None => return None,
    };
    debug_assert!((vec3::norm(&ray_out_objlcl) - 1f32).abs() < 1.0e-5);
    debug_assert!(ray_out_objlcl[2] >= 0f32);
    assert!(!brdf[0].is_nan() && !brdf[1].is_nan() && !brdf[2].is_nan());
    let ray_out_world = mat3_col_major::mult_vec(&transform_objlcl2world, &ray_out_objlcl);
    Some((ray_out_world, brdf, pdf))
}

pub fn eval_brdf(
    mat: &Material,
    obj_nrm: &[f32; 3],
    ray_in_outward_normalized: &[f32; 3],
    ray_out: &[f32; 3],
    minimum_roughness: f32,
) -> [f32; 3] {
    use del_geo_core::mat3_col_major;
    use del_geo_core::vec3;
    assert!(
        (vec3::norm(obj_nrm) - 1f32).abs() < 1.0e-5,
        "{}",
        vec3::norm(obj_nrm)
    );
    assert!(
        (vec3::norm(ray_in_outward_normalized) - 1f32).abs() < 1.0e-5,
        "{}",
        vec3::norm(ray_in_outward_normalized)
    );
    let transform_objlcl2world = mat3_col_major::transform_lcl2world_given_local_z(obj_nrm);
    let transform_world2objlcl = mat3_col_major::transpose(&transform_objlcl2world);
    match mat {
        Material::Diff(a) => eval_brdf_diffuse(&a.reflectance),
        Material::Cond(b) => {
            let ray_in_objlcl =
                mat3_col_major::mult_vec(&transform_world2objlcl, ray_in_outward_normalized);
            assert!((vec3::norm(&ray_in_objlcl) - 1.).abs() < 1.0e-3);
            let ray_out_objlcl = mat3_col_major::mult_vec(&transform_world2objlcl, ray_out);
            assert!((vec3::norm(&ray_out_objlcl) - 1.).abs() < 1.0e-3);
            eval_brdf_rough_conductor(
                &ray_in_objlcl,
                &ray_out_objlcl,
                &b.reflectance,
                &b.eta,
                &b.k,
                b.uroughness.max(minimum_roughness),
            )
            // eval_brdf_diffuse(&b.reflectance)
        }
        Material::CoaDiff(c) => {
            let ray_in_objlcl =
                mat3_col_major::mult_vec(&transform_world2objlcl, ray_in_outward_normalized);
            let ray_out_objlcl = mat3_col_major::mult_vec(&transform_world2objlcl, ray_out);
            eval_brdf_coated_diffuse(&ray_in_objlcl, &ray_out_objlcl, c, minimum_roughness)
        }

        Material::None => [0f32; 3],
    }
}

/// pdf (w.r.t. the solid angle) that `sample_brdf` samples `ray_out` (world coordinates).
/// Used to compute the MIS weights of the light sampling.
/// * `ray_in_outward_normalized` - the direction to the viewer (same side as `obj_nrm`)
pub fn pdf_brdf(
    mat: &Material,
    obj_nrm: &[f32; 3],
    ray_in_outward_normalized: &[f32; 3],
    ray_out: &[f32; 3],
    minimum_roughness: f32,
) -> f32 {
    use del_geo_core::mat3_col_major;
    let transform_objlcl2world = mat3_col_major::transform_lcl2world_given_local_z(obj_nrm);
    let transform_world2objlcl = mat3_col_major::transpose(&transform_objlcl2world);
    let wi = mat3_col_major::mult_vec(&transform_world2objlcl, ray_in_outward_normalized);
    let wo = mat3_col_major::mult_vec(&transform_world2objlcl, ray_out);
    match mat {
        Material::Diff(_) => wo[2].max(0.) * std::f32::consts::FRAC_1_PI,
        Material::Cond(b) => {
            pdf_brdf_rough_conductor(&wi, &wo, b.uroughness.max(minimum_roughness))
        }
        Material::CoaDiff(c) => pdf_brdf_coated_diffuse(&wi, &wo, c, minimum_roughness),
        Material::None => 0f32,
    }
}

// ------------------------------------------------------------------
// Trowbridge-Reitz (GGX) microfacet distribution

/// pbrt-v4's `TrowbridgeReitzDistribution::RoughnessToAlpha` when `remap` is true
pub fn ggx_roughness_to_alpha(roughness: f32, remap: bool) -> f32 {
    if remap {
        roughness.max(0.).sqrt()
    } else {
        roughness
    }
}

/// normal distribution `D(m)` of the anisotropic GGX (`alpha = [alpha_x, alpha_y]`)
pub fn ggx_d(alpha: &[f32; 2], m: &[f32; 3]) -> f32 {
    if m[2] <= 0. {
        return 0.;
    }
    let x = m[0] / alpha[0];
    let y = m[1] / alpha[1];
    let a = x * x + y * y + m[2] * m[2];
    1. / (std::f32::consts::PI * alpha[0] * alpha[1] * a * a)
}

/// Smith's `Lambda(w)` of the anisotropic GGX
pub fn ggx_lambda(alpha: &[f32; 2], w: &[f32; 3]) -> f32 {
    let cos2 = w[2] * w[2];
    if cos2 == 0. {
        return f32::INFINITY;
    }
    let a2tan2 = (w[0] * w[0] * alpha[0] * alpha[0] + w[1] * w[1] * alpha[1] * alpha[1]) / cos2;
    ((1. + a2tan2).sqrt() - 1.) * 0.5
}

/// Smith's masking function `G1(w)`
pub fn ggx_g1(alpha: &[f32; 2], w: &[f32; 3]) -> f32 {
    1. / (1. + ggx_lambda(alpha, w))
}

/// height-correlated masking-shadowing function `G(wi, wo)`
pub fn ggx_g(alpha: &[f32; 2], wi: &[f32; 3], wo: &[f32; 3]) -> f32 {
    1. / (1. + ggx_lambda(alpha, wi) + ggx_lambda(alpha, wo))
}

/// sample the microfacet normal from the distribution of visible normals `D_wi(m)`
/// (E. Heitz, "Sampling the GGX Distribution of Visible Normals", JCGT 2018).
/// `wi` should be in the upper hemisphere.
pub fn ggx_sample_visible_normal(alpha: &[f32; 2], wi: &[f32; 3], u: &[f32; 2]) -> [f32; 3] {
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

/// Fresnel reflectance of an unpolarized light at a dielectric interface
/// (pbrt-v4's `FrDielectric`). `cos_theta_i < 0` means the light comes from inside.
pub fn fresnel_dielectric(cos_theta_i: f32, eta: f32) -> f32 {
    let (cos_i, eta) = if cos_theta_i < 0. {
        (-cos_theta_i.max(-1.), 1. / eta)
    } else {
        (cos_theta_i.min(1.), eta)
    };
    let sin2_i = (1. - cos_i * cos_i).max(0.);
    let sin2_t = sin2_i / (eta * eta);
    if sin2_t >= 1. {
        return 1.; // total internal reflection
    }
    let cos_t = (1. - sin2_t).max(0.).sqrt();
    let r_parl = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    let r_perp = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
    (r_parl * r_parl + r_perp * r_perp) * 0.5
}

/// hemispherical average of the Fresnel reflectance for the diffuse illumination,
/// `2 * int_0^1 F(mu) mu dmu`, for the relative index of refraction `eta`.
/// Polynomial fits used in Mitsuba: d'Eon & Irving (2011) for `eta < 1`,
/// Egan & Hilgeman (1973) for `eta >= 1` (accurate for `eta < 2`).
/// `eta < 1` is the internal reflection (light inside the coating going out).
pub fn fresnel_diffuse_reflectance(eta: f32) -> f32 {
    if eta < 1. {
        -1.4399 * eta * eta + 0.7099 * eta + 0.6681 + 0.0636 / eta
    } else {
        let i1 = 1. / eta;
        let i2 = i1 * i1;
        let i3 = i2 * i1;
        0.919317 - 3.4793 * i1 + 6.75335 * i2 - 7.80989 * i3 + 4.98554 * i2 * i2 - 1.36881 * i2 * i3
    }
}

// ------------------------------------------------------------------
// coated diffuse

fn coated_diffuse_alpha(mat: &CoatedDiffuse, min_roughness: f32) -> [f32; 2] {
    // keep a tiny roughness to avoid the singularity of the perfect mirror
    let to_alpha = |r: f32| ggx_roughness_to_alpha(r.max(min_roughness), mat.remaproughness);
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
pub fn eval_brdf_coated_diffuse(
    wi: &[f32; 3],
    wo: &[f32; 3],
    mat: &CoatedDiffuse,
    min_roughness: f32,
) -> [f32; 3] {
    if wi[2] <= 0. || wo[2] <= 0. {
        return [0f32; 3];
    }
    let alpha = coated_diffuse_alpha(mat, min_roughness);
    // specular lobe of the coating
    let spec = {
        let h = [wi[0] + wo[0], wi[1] + wo[1], wi[2] + wo[2]];
        let m = del_geo_core::vec3::normalize(&h);
        let f = fresnel_dielectric(del_geo_core::vec3::dot(wi, &m), mat.eta);
        f * ggx_d(&alpha, &m) * ggx_g(&alpha, wi, wo) / (4. * wi[2] * wo[2])
    };
    // diffuse base seen through the coating
    let t = (1. - fresnel_dielectric(wi[2], mat.eta)) * (1. - fresnel_dielectric(wo[2], mat.eta));
    let fdr_int = fresnel_diffuse_reflectance(1. / mat.eta);
    let scale = t / (std::f32::consts::PI * mat.eta * mat.eta);
    mat.reflectance
        .map(|r| spec + scale * r / (1. - r * fdr_int))
}

/// probability to sample the specular lobe
fn coated_diffuse_prob_specular(wi: &[f32; 3], mat: &CoatedDiffuse) -> f32 {
    let f = fresnel_dielectric(wi[2], mat.eta);
    let r = (mat.reflectance[0] + mat.reflectance[1] + mat.reflectance[2]) / 3.;
    let w_spec = f;
    let w_diff = (1. - f) * r;
    if w_spec + w_diff <= 0. {
        return 1.;
    }
    // sample the highlight often enough even when the base is bright
    (w_spec / (w_spec + w_diff)).clamp(0.25, 1.0)
}

/// pdf (w.r.t. the solid angle) of `sample_brdf_coated_diffuse` to sample `wo`
pub fn pdf_brdf_coated_diffuse(
    wi: &[f32; 3],
    wo: &[f32; 3],
    mat: &CoatedDiffuse,
    min_roughness: f32,
) -> f32 {
    if wi[2] <= 0. || wo[2] <= 0. {
        return 0.;
    }
    let alpha = coated_diffuse_alpha(mat, min_roughness);
    let h = [wi[0] + wo[0], wi[1] + wo[1], wi[2] + wo[2]];
    let m = del_geo_core::vec3::normalize(&h);
    // D_wi(m) / (4 wi.m) with D_wi(m) = G1(wi) max(0, wi.m) D(m) / wi.z
    let pdf_spec = ggx_g1(&alpha, wi) * ggx_d(&alpha, &m) / (4. * wi[2]);
    let pdf_diff = wo[2] * std::f32::consts::FRAC_1_PI;
    let p_spec = coated_diffuse_prob_specular(wi, mat);
    p_spec * pdf_spec + (1. - p_spec) * pdf_diff
}

/// sample the outgoing direction from the mixture of the specular lobe (visible normal sampling)
/// and the cosine-weighted hemisphere.
/// # Return
/// `Some((wo, brdf, pdf))` in the local frame (z-up), or `None` if the sample is rejected
pub fn sample_brdf_coated_diffuse<RNG>(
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
    let p_spec = coated_diffuse_prob_specular(wi, mat);
    let u = [rng.random::<f32>(), rng.random::<f32>()];
    let wo = if rng.random::<f32>() < p_spec {
        let alpha = coated_diffuse_alpha(mat, min_roughness);
        let m = ggx_sample_visible_normal(&alpha, wi, &u);
        let wi_dot_m = del_geo_core::vec3::dot(wi, &m);
        [
            2. * wi_dot_m * m[0] - wi[0],
            2. * wi_dot_m * m[1] - wi[1],
            2. * wi_dot_m * m[2] - wi[2],
        ]
    } else {
        crate::sampling::hemisphere_zup_cos_weighted(&u)
    };
    if wo[2] <= 0. {
        return None;
    }
    let wo = del_geo_core::vec3::normalize(&wo);
    let pdf = pdf_brdf_coated_diffuse(wi, &wo, mat, min_roughness);
    if pdf <= 0. || !pdf.is_finite() {
        return None;
    }
    let brdf = eval_brdf_coated_diffuse(wi, &wo, mat, min_roughness);
    Some((wo, brdf, pdf))
}

#[cfg(test)]
mod tests_coated_diffuse {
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
                    2. * fresnel_dielectric(mu, eta) * mu / n as f32
                })
                .sum::<f32>();
            let fit = fresnel_diffuse_reflectance(eta);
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
                let a = eval_brdf_coated_diffuse(&wi, &wo, &m, 0.);
                let b = eval_brdf_coated_diffuse(&wo, &wi, &m, 0.);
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
                    if let Some((wo, f, pdf)) = sample_brdf_coated_diffuse(&wi, &m, 0., &mut rng) {
                        // returned values agree with eval / pdf functions
                        let f1 = eval_brdf_coated_diffuse(&wi, &wo, &m, 0.);
                        let pdf1 = pdf_brdf_coated_diffuse(&wi, &wo, &m, 0.);
                        assert!((pdf - pdf1).abs() <= 1.0e-4 * pdf);
                        assert!((f[0] - f1[0]).abs() <= 1.0e-4 * f[0]);
                        for k in 0..3 {
                            albedo_is[k] += f[k] * wo[2] / pdf / n as f32;
                        }
                    }
                    let wo = uniform_hemisphere(&mut rng);
                    let f = eval_brdf_coated_diffuse(&wi, &wo, &m, 0.);
                    let scale = 2. * std::f32::consts::PI / n as f32;
                    for k in 0..3 {
                        albedo_uni[k] += f[k] * wo[2] * scale;
                    }
                    pdf_integral += pdf_brdf_coated_diffuse(&wi, &wo, &m, 0.) * scale;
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
                    if let Some((wo, f, pdf)) = sample_brdf_coated_diffuse(&wi, &m, 0., &mut rng) {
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
            if let Some((wo, f, pdf)) = sample_brdf_coated_diffuse(&dir(0., 0.), &m, 0., &mut rng) {
                albedo += f[0] * wo[2] / pdf / n as f32;
            }
        }
        assert!((albedo - 0.04).abs() < 0.005, "{albedo}");
    }
}

#[cfg(test)]
mod tests_pdf_brdf {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn test_pdf_brdf_agrees_with_sample_brdf() {
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
        let materials = [
            Material::Diff(DiffuseMaterial {
                reflectance: [0.5, 0.5, 0.5],
                reflectance_texture: usize::MAX,
            }),
            Material::Cond(ConductorMaterial {
                uroughness: 0.1,
                vroughness: 0.1,
                reflectance: [1., 1., 1.],
                k: [3.9, 2.4, 2.1],
                eta: [0.2, 0.9, 1.1],
            }),
            Material::CoaDiff(CoatedDiffuse {
                uroughness: 0.05,
                vroughness: 0.05,
                reflectance: [0.4, 0.2, 0.2],
                remaproughness: true,
                eta: 1.5,
            }),
        ];
        // a tilted normal to exercise the local frame
        let nrm = del_geo_core::vec3::normalize(&[0.3, -0.2, 1.0]);
        let ray_in = del_geo_core::vec3::normalize(&[-0.5, 0.4, 0.8]);
        for mat in &materials {
            let mut num_ok = 0;
            for _ in 0..1000 {
                let Some((ray_out, _brdf, pdf)) = sample_brdf(mat, &nrm, &ray_in, &mut rng, 0.)
                else {
                    continue;
                };
                let pdf1 = pdf_brdf(mat, &nrm, &ray_in, &ray_out, 0.);
                assert!((pdf - pdf1).abs() <= 1.0e-3 * pdf, "{mat:?} {pdf} {pdf1}");
                num_ok += 1;
            }
            assert!(num_ok > 500);
        }
    }
}
