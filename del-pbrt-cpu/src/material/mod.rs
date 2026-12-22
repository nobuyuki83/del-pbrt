//! materials (BRDFs)
//!
//! Naming convention of the directions (all of them are unit vectors facing outward):
//! * `wi`: the direction toward the viewer (the opposite of the incoming ray)
//! * `wo`: the direction sampled by the BRDF (toward the next hit / the light)
//!
//! `wi`/`wo` are in the local frame of the surface (z-up),
//! `wi_world`/`wo_world` are in the world coordinates.

pub mod coated_diffuse;
pub mod conductor;
pub mod dielectric;
pub mod diffuse;
pub mod fresnel;
pub mod microfacet;

pub use coated_diffuse::CoatedDiffuse;
pub use conductor::Conductor;
pub use dielectric::Dielectric;
pub use diffuse::Diffuse;

#[derive(Debug)]
pub enum Material {
    None,
    Diffuse(Diffuse),
    Conductor(Conductor),
    CoatedDiffuse(CoatedDiffuse),
}

pub fn sample_brdf<RNG>(
    mat: &Material,
    obj_nrm: &[f32; 3],
    wi_world: &[f32; 3],
    rng: &mut RNG,
    min_roughness: f32,
) -> Option<([f32; 3], [f32; 3], f32)>
where
    RNG: rand::Rng,
{
    use del_geo_core::mat3_col_major;
    use del_geo_core::vec3;
    debug_assert!((vec3::norm(obj_nrm) - 1f32).abs() < 1.0e-5);
    debug_assert!((vec3::norm(wi_world) - 1f32).abs() < 1.0e-5);
    let transform_objlcl2world = mat3_col_major::transform_lcl2world_given_local_z(obj_nrm);
    let transform_world2objlcl = mat3_col_major::transpose(&transform_objlcl2world);
    let (wo, brdf, pdf) = match mat {
        Material::Diffuse(a) => diffuse::sample_brdf(&a.reflectance, rng),
        Material::Conductor(b) => {
            let wi = mat3_col_major::mult_vec(&transform_world2objlcl, wi_world);
            conductor::sample_brdf(
                &wi,
                &b.reflectance,
                &b.eta,
                &b.k,
                b.uroughness.max(min_roughness),
                rng,
            )?
        }
        Material::CoatedDiffuse(c) => {
            let wi = mat3_col_major::mult_vec(&transform_world2objlcl, wi_world);
            coated_diffuse::sample_brdf(&wi, c, min_roughness, rng)?
        }
        Material::None => return None,
    };
    debug_assert!((vec3::norm(&wo) - 1f32).abs() < 1.0e-5);
    debug_assert!(wo[2] >= 0f32);
    assert!(!brdf[0].is_nan() && !brdf[1].is_nan() && !brdf[2].is_nan());
    let wo_world = mat3_col_major::mult_vec(&transform_objlcl2world, &wo);
    Some((wo_world, brdf, pdf))
}

pub fn eval_brdf(
    mat: &Material,
    obj_nrm: &[f32; 3],
    wi_world: &[f32; 3],
    wo_world: &[f32; 3],
    min_roughness: f32,
) -> [f32; 3] {
    use del_geo_core::mat3_col_major;
    use del_geo_core::vec3;
    assert!(
        (vec3::norm(obj_nrm) - 1f32).abs() < 1.0e-5,
        "{}",
        vec3::norm(obj_nrm)
    );
    assert!(
        (vec3::norm(wi_world) - 1f32).abs() < 1.0e-5,
        "{}",
        vec3::norm(wi_world)
    );
    let transform_objlcl2world = mat3_col_major::transform_lcl2world_given_local_z(obj_nrm);
    let transform_world2objlcl = mat3_col_major::transpose(&transform_objlcl2world);
    match mat {
        Material::Diffuse(a) => diffuse::eval_brdf(&a.reflectance),
        Material::Conductor(b) => {
            let wi = mat3_col_major::mult_vec(&transform_world2objlcl, wi_world);
            assert!((vec3::norm(&wi) - 1.).abs() < 1.0e-3);
            let wo = mat3_col_major::mult_vec(&transform_world2objlcl, wo_world);
            assert!((vec3::norm(&wo) - 1.).abs() < 1.0e-3);
            conductor::eval_brdf(
                &wi,
                &wo,
                &b.reflectance,
                &b.eta,
                &b.k,
                b.uroughness.max(min_roughness),
            )
            // diffuse::eval_brdf(&b.reflectance)
        }
        Material::CoatedDiffuse(c) => {
            let wi = mat3_col_major::mult_vec(&transform_world2objlcl, wi_world);
            let wo = mat3_col_major::mult_vec(&transform_world2objlcl, wo_world);
            coated_diffuse::eval_brdf(&wi, &wo, c, min_roughness)
        }

        Material::None => [0f32; 3],
    }
}

/// pdf (w.r.t. the solid angle) that `sample_brdf` samples `wo_world` (world coordinates).
/// Used to compute the MIS weights of the light sampling.
/// * `wi_world` - the direction to the viewer (same side as `obj_nrm`)
pub fn pdf_brdf(
    mat: &Material,
    obj_nrm: &[f32; 3],
    wi_world: &[f32; 3],
    wo_world: &[f32; 3],
    min_roughness: f32,
) -> f32 {
    use del_geo_core::mat3_col_major;
    let transform_objlcl2world = mat3_col_major::transform_lcl2world_given_local_z(obj_nrm);
    let transform_world2objlcl = mat3_col_major::transpose(&transform_objlcl2world);
    let wi = mat3_col_major::mult_vec(&transform_world2objlcl, wi_world);
    let wo = mat3_col_major::mult_vec(&transform_world2objlcl, wo_world);
    match mat {
        Material::Diffuse(_) => diffuse::pdf_brdf(&wo),
        Material::Conductor(b) => conductor::pdf_brdf(&wi, &wo, b.uroughness.max(min_roughness)),
        Material::CoatedDiffuse(c) => coated_diffuse::pdf_brdf(&wi, &wo, c, min_roughness),
        Material::None => 0f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn test_pdf_brdf_agrees_with_sample_brdf() {
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
        let materials = [
            Material::Diffuse(Diffuse {
                reflectance: [0.5, 0.5, 0.5],
                reflectance_texture: usize::MAX,
            }),
            Material::Conductor(Conductor {
                uroughness: 0.1,
                vroughness: 0.1,
                reflectance: [1., 1., 1.],
                k: [3.9, 2.4, 2.1],
                eta: [0.2, 0.9, 1.1],
            }),
            Material::CoatedDiffuse(CoatedDiffuse {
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
