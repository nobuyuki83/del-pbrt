//! Fresnel reflectance

/// From "PHYSICALLY BASED LIGHTING CALCULATIONS FOR COMPUTER GRAPHICS" by Peter Shirley
/// <http://www.cs.virginia.edu/~jdl/bib/globillum/shirley_thesis.pdf>
pub fn conductor(eta: f32, k: f32, cos_theta_i: f32) -> f32 {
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

pub fn conductor_rgb(eta: &[f32; 3], k: &[f32; 3], cos_theta_i: f32) -> [f32; 3] {
    [
        conductor(eta[0], k[0], cos_theta_i),
        conductor(eta[1], k[1], cos_theta_i),
        conductor(eta[2], k[2], cos_theta_i),
    ]
}

pub fn dielectric_rgb(eta: &[f32; 3], mut cos_theta_i: f32) -> [f32; 3] {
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
        dielectric_given_cos_t(eta_local[0], cos_theta_i, cos_theta_t[0]),
        dielectric_given_cos_t(eta_local[1], cos_theta_i, cos_theta_t[1]),
        dielectric_given_cos_t(eta_local[2], cos_theta_i, cos_theta_t[2]),
    ]
}

// <https://pbr-book.org/4ed/Reflection_Models/Specular_Reflection_and_Transmission.html#FrDielectric >
pub fn dielectric_given_cos_t(mut eta: f32, mut cos_theta_i: f32, cos_theta_t: f32) -> f32 {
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

/// Fresnel reflectance of an unpolarized light at a dielectric interface
/// (pbrt-v4's `FrDielectric`). `cos_theta_i < 0` means the light comes from inside.
pub fn dielectric(cos_theta_i: f32, eta: f32) -> f32 {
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
pub fn diffuse_reflectance(eta: f32) -> f32 {
    if eta < 1. {
        -1.4399 * eta * eta + 0.7099 * eta + 0.6681 + 0.0636 / eta
    } else {
        let i1 = 1. / eta;
        let i2 = i1 * i1;
        let i3 = i2 * i1;
        0.919317 - 3.4793 * i1 + 6.75335 * i2 - 7.80989 * i3 + 4.98554 * i2 * i2 - 1.36881 * i2 * i3
    }
}
