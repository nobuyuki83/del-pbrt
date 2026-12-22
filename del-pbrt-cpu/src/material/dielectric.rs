//! dielectric (pbrt-v4's "dielectric"): work in progress, not used yet

use super::fresnel;
use rand::RngExt;

#[derive(Debug)]
pub struct Dielectric {
    pub uroughness: f32,
    pub vroughness: f32,
    pub remaproughness: bool,
    pub eta: [f32; 3],
}

#[allow(unused_variables)]
pub fn sample_brdf<RNG>(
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
        let r = fresnel::dielectric_rgb(eta, cos_theta_i);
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
