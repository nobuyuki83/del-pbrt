use crate::medium::{self, HomogeneousMedium, MediumEvent};
use crate::sobol::PathRng;
use rand::RngExt;

pub trait Scene {
    #[allow(clippy::type_complexity)]
    fn hit_position_normal_emission_roughness_at_ray_intersection(
        &self,
        ray_org: &[f32; 3],
        ray_dir: &[f32; 3],
    ) -> Option<([f32; 3], [f32; 3], [f32; 3], f32, usize)>;

    fn eval_brdf(
        &self,
        i_shape_entity: usize,
        obj_nrm: &[f32; 3],
        wi_world: &[f32; 3],
        wo_world: &[f32; 3],
        min_roughness: f32,
    ) -> [f32; 3];

    /// pdf (w.r.t. the solid angle) that `sample_brdf` samples `wo_world`.
    /// Used for the MIS weight of the light sampling.
    fn pdf_brdf(
        &self,
        i_shape_entity: usize,
        obj_nrm: &[f32; 3],
        wi_world: &[f32; 3],
        wo_world: &[f32; 3],
        min_roughness: f32,
    ) -> f32;

    /// `wi_world` should be facing outward (same side as `obj_nrm`)
    fn sample_brdf<Rng: rand::Rng>(
        &self,
        obj_nrm: &[f32; 3],
        wi_world: &[f32; 3],
        i_shape_entity: usize,
        rng: &mut Rng,
        min_roughness: f32,
    ) -> Option<([f32; 3], [f32; 3], f32)>;

    /// # Return
    /// - `Some(radiance: [f32;3], pdf: f32, uvec_hit2light:[f32;3])`
    ///    - `pdf: f32` the pdf is computed on the unit hemisphere (pdf of light / geometric term)
    /// - `None`
    fn sample_light<Rng: rand::Rng>(
        &self,
        pos_observeffset: &[f32; 3],
        i_shape_entity_observe: usize,
        rng: &mut Rng,
    ) -> Option<([f32; 3], f32, [f32; 3])>;

    /// pdf should be the density on the unit sphere around the `pos_observe`
    fn pdf_light(
        &self,
        pos_observe: &[f32; 3],
        pos_light: &[f32; 3],
        nrm_light: &[f32; 3],
        i_shape_entity: usize,
    ) -> f32;
}

pub fn radiance_pt<RNG, SCENE>(
    ray_org_ini: &[f32; 3],
    ray_dir_ini: &[f32; 3],
    scene: &SCENE,
    max_depth: usize,
    rng: &mut RNG,
) -> [f32; 3]
where
    RNG: PathRng,
    SCENE: Scene,
{
    use del_geo_core::vec3::Vec3;
    let mut rad_out = [0f32; 3];
    let mut throughput = [1f32; 3];
    let mut ray_org: [f32; 3] = ray_org_ini.to_owned();
    let mut ray_dir: [f32; 3] = ray_dir_ini.to_owned();
    for i_depth in 0..max_depth {
        rng.start_vertex(i_depth);
        let Some((hit_pos, hit_nrm, hit_emission, _hit_roughness, hit_i_shape_entity)) =
            scene.hit_position_normal_emission_roughness_at_ray_intersection(&ray_org, &ray_dir)
        else {
            break;
        };
        rad_out = rad_out.add(&hit_emission.element_wise_mult(&throughput));
        //
        let Some((ray_dir_next, brdf, pdf)) = scene.sample_brdf(
            &hit_nrm,
            &ray_dir.scale(-1f32).normalize(),
            hit_i_shape_entity,
            rng,
            0.0,
        ) else {
            break;
        };
        let cos_hit = ray_dir_next.dot(&hit_nrm);
        throughput = throughput.element_wise_mult(&brdf.scale(cos_hit / pdf));
        {
            let russian_roulette_prob = throughput.iter().fold(f32::NAN, |a, b| a.max(*b));
            if rng.random::<f32>() < russian_roulette_prob {
                throughput = del_geo_core::vec3::scale(&throughput, 1.0 / russian_roulette_prob);
            } else {
                break; // terminate ray
            }
        }
        let hit_pos_w_offset = del_geo_core::vec3::axpy(1.0e-3, &hit_nrm, &hit_pos);
        ray_org = hit_pos_w_offset;
        ray_dir = ray_dir_next;
    }
    rad_out
}

pub fn radiance_nee<RNG, SCENE>(
    ray_org_ini: &[f32; 3],
    ray_dir_ini: &[f32; 3],
    scene: &SCENE,
    max_depth: usize,
    rng: &mut RNG,
    is_increasing_roughness: bool,
) -> [f32; 3]
where
    RNG: PathRng,
    SCENE: Scene,
{
    use del_geo_core::vec3::Vec3;
    let mut rad_out = [0f32; 3];
    let mut throughput = [1f32; 3];
    let mut ray_org: [f32; 3] = ray_org_ini.to_owned();
    let mut ray_dir: [f32; 3] = ray_dir_ini.to_owned();
    let mut max_roughness = 0f32;
    for i_depth in 0..max_depth {
        use del_geo_core::vec3;
        rng.start_vertex(i_depth);
        let Some((hit_pos, hit_nrm, hit_emission, hit_roughness, hit_i_shape_entity)) =
            scene.hit_position_normal_emission_roughness_at_ray_intersection(&ray_org, &ray_dir)
        else {
            break;
        };
        if is_increasing_roughness {
            max_roughness = max_roughness.max(hit_roughness);
        }
        // println!("{} {} {}", i_depth, hit_roughness, max_roughness);
        // ------------
        if i_depth == 0 {
            rad_out = rad_out.add(&hit_emission.element_wise_mult(&throughput));
        };
        let hit_pos_w_offset = vec3::axpy(1.0e-3, &hit_nrm, &hit_pos);
        if hit_emission == [0f32; 3] {
            // sample light
            if let Some((li_light, pdf_light, uvec_hit2light)) =
                scene.sample_light(&hit_pos_w_offset, hit_i_shape_entity, rng)
            {
                let brdf_hit = scene.eval_brdf(
                    hit_i_shape_entity,
                    &hit_nrm,
                    &ray_dir.scale(-1.).normalize(),
                    &uvec_hit2light,
                    max_roughness,
                );
                let cos_hit = vec3::dot(&uvec_hit2light, &hit_nrm);
                let lo_light =
                    vec3::element_wise_mult(&brdf_hit, &li_light.scale(cos_hit / pdf_light));
                rad_out = rad_out.add(&lo_light.element_wise_mult(&throughput));
            }
        }
        if i_depth == max_depth - 1 {
            break;
        }
        let ray_dir_next = {
            let Some((ray_dir_next, brdf, pdf)) = scene.sample_brdf(
                &hit_nrm,
                &ray_dir.scale(-1f32).normalize(),
                hit_i_shape_entity,
                rng,
                max_roughness,
            ) else {
                break;
            };
            let cos_hit = ray_dir_next.dot(&hit_nrm); //.clamp(f32::EPSILON, 1f32);
            throughput = throughput.element_wise_mult(&brdf.scale(cos_hit / pdf));
            ray_dir_next
        };
        {
            // russian roulette
            let &russian_roulette_prob = throughput
                .iter()
                .max_by(|&a, &b| a.partial_cmp(b).unwrap())
                .unwrap();
            if rng.random::<f32>() < russian_roulette_prob {
                throughput = vec3::scale(&throughput, 1.0 / russian_roulette_prob);
            } else {
                break; // terminate ray
            }
        }
        ray_org = hit_pos_w_offset;
        ray_dir = ray_dir_next;
    }
    rad_out
}

pub fn radiance_mis<RNG, SCENE>(
    ray_org_ini: &[f32; 3],
    ray_dir_ini: &[f32; 3],
    scene: &SCENE,
    max_depth: usize,
    rng: &mut RNG,
    is_increasing_roughness: bool,
) -> [f32; 3]
where
    RNG: PathRng,
    SCENE: Scene,
{
    use del_geo_core::vec3::Vec3;
    let mut rad_out = [0f32; 3];
    let mut throughput = [1f32; 3];
    let mut ray_org: [f32; 3] = ray_org_ini.to_owned();
    let mut ray_dir: [f32; 3] = ray_dir_ini.to_owned();
    let mut max_roughness = 0f32;
    for i_depth in 0..max_depth {
        use del_geo_core::vec3;
        rng.start_vertex(i_depth);
        let Some((hit_pos, hit_nrm, hit_emission, hit_roughness, hit_i_shape_entity)) =
            scene.hit_position_normal_emission_roughness_at_ray_intersection(&ray_org, &ray_dir)
        else {
            break;
        };
        if is_increasing_roughness {
            max_roughness = max_roughness.max(hit_roughness);
        }
        // ------------
        if i_depth == 0 {
            rad_out = rad_out.add(&hit_emission.element_wise_mult(&throughput));
        };
        let hit_pos_w_offset = vec3::axpy(1.0e-3, &hit_nrm, &hit_pos);
        if hit_emission == [0f32; 3] {
            // sample light seeking for direct light
            if let Some((li_light, pdf_light, uvec_hit2light)) =
                scene.sample_light(&hit_pos_w_offset, hit_i_shape_entity, rng)
            {
                let ray_in_outward = ray_dir.scale(-1.).normalize();
                let brdf_hit = scene.eval_brdf(
                    hit_i_shape_entity,
                    &hit_nrm,
                    &ray_in_outward,
                    &uvec_hit2light,
                    max_roughness,
                );
                let cos_hit = vec3::dot(&uvec_hit2light, &hit_nrm);
                // pdf that the material sampling would have chosen this direction
                let pdf_brdf = scene.pdf_brdf(
                    hit_i_shape_entity,
                    &hit_nrm,
                    &ray_in_outward,
                    &uvec_hit2light,
                    max_roughness,
                );
                let mis_weight_light = pdf_light / (pdf_light + pdf_brdf);
                let lo_light = vec3::element_wise_mult(
                    &brdf_hit,
                    &li_light.scale(cos_hit / pdf_light * mis_weight_light),
                );
                rad_out = rad_out.add(&lo_light.element_wise_mult(&throughput));
            }
        }
        if hit_emission == [0f32; 3] {
            // sample material seeking for direct light
            let Some((ray_dir_brdf, brdf, pdf_brdf)) = scene.sample_brdf(
                &hit_nrm,
                &ray_dir.scale(-1f32).normalize(),
                hit_i_shape_entity,
                rng,
                max_roughness,
            ) else {
                break;
            };
            if let Some((
                hit_pos_light,
                hit_nrm_light,
                hit_emission_light,
                _hit_roughness,
                hit_i_shape_entity_light,
            )) = scene.hit_position_normal_emission_roughness_at_ray_intersection(
                &hit_pos_w_offset,
                &ray_dir_brdf,
            ) {
                // the material-sampled ray hit light
                if hit_emission_light != [0f32; 3] {
                    let cos_hit = ray_dir_brdf.dot(&hit_nrm).clamp(f32::EPSILON, 1f32);
                    let pdf_light = scene.pdf_light(
                        &hit_pos,
                        &hit_pos_light,
                        &hit_nrm_light,
                        hit_i_shape_entity_light,
                    );
                    let mis_weight_brdf = pdf_brdf / (pdf_brdf + pdf_light);
                    let lo_brdf = hit_emission_light
                        .element_wise_mult(&brdf.scale(cos_hit / pdf_brdf * mis_weight_brdf));
                    rad_out = rad_out.add(&lo_brdf.element_wise_mult(&throughput));
                }
            }
        }
        let ray_dir_next = {
            // update throughput
            let Some((ray_dir_next, brdf, pdf_brdf)) = scene.sample_brdf(
                &hit_nrm,
                &ray_dir.scale(-1f32).normalize(),
                hit_i_shape_entity,
                rng,
                max_roughness,
            ) else {
                break;
            };
            let cosine = ray_dir_next.dot(&hit_nrm).clamp(f32::EPSILON, 1f32);
            throughput = throughput.element_wise_mult(&brdf.scale(cosine / pdf_brdf));
            ray_dir_next
        };
        {
            let &russian_roulette_prob = throughput
                .iter()
                .max_by(|&a, &b| a.partial_cmp(b).unwrap())
                .unwrap();
            if rng.random::<f32>() < russian_roulette_prob {
                throughput = vec3::scale(&throughput, 1.0 / russian_roulette_prob);
            } else {
                break; // terminate ray
            }
        }
        ray_org = hit_pos_w_offset;
        ray_dir = ray_dir_next;
    }
    rad_out
}

/// Path tracing in a scene filled with a homogeneous medium
/// * `medium` - the medium that fills the entire scene including the camera, `None` for vacuum
/// * `max_depth` - maximum number of the ray segments in a path from the camera to the light
/// * `is_mis` - combine the light sampling with the sampling of the BRDF and the phase function (`true`)
///   or use only the latter (`false`). The expectations are the same.
pub fn radiance_volume<RNG, SCENE>(
    ray_org_ini: &[f32; 3],
    ray_dir_ini: &[f32; 3],
    scene: &SCENE,
    medium: Option<&HomogeneousMedium>,
    max_depth: usize,
    rng: &mut RNG,
    is_mis: bool,
) -> [f32; 3]
where
    RNG: rand::Rng,
    SCENE: Scene,
{
    use del_geo_core::vec3::Vec3;
    let mut rad_out = [0f32; 3];
    let mut throughput = [1f32; 3];
    let mut ray_org = *ray_org_ini;
    let mut ray_dir = ray_dir_ini.normalize();
    // position and pdf of the last direction sampling, `None` for the camera ray
    let mut last_sample: Option<([f32; 3], f32)> = None;
    for i_depth in 0..max_depth {
        let hit =
            scene.hit_position_normal_emission_roughness_at_ray_intersection(&ray_org, &ray_dir);
        let event = match medium {
            Some(medium) => {
                let t_hit = hit
                    .as_ref()
                    .map_or(f32::INFINITY, |hit| hit.0.sub(&ray_org).norm());
                medium.sample_event(t_hit, &[rng.random(), rng.random()])
            }
            None => MediumEvent::Pass { weight: [1.; 3] },
        };
        // `scatter_g` is `Some` if the ray is scattered in the medium
        let (pos, nrm, i_shape_entity, scatter_g) = match event {
            MediumEvent::Scatter { t, weight } => {
                throughput = throughput.element_wise_mult(&weight);
                let pos = del_geo_core::vec3::axpy(t, &ray_dir, &ray_org);
                (pos, [0.; 3], usize::MAX, medium.map(|m| m.g))
            }
            MediumEvent::Pass { weight } => {
                let Some((hit_pos, hit_nrm, hit_emission, _roughness, i_shape_entity)) = hit else {
                    break;
                };
                throughput = throughput.element_wise_mult(&weight);
                if hit_emission != [0f32; 3] {
                    // The transmittance is common to both of the sampling strategies,
                    // so the MIS weight is computed only from the pdfs of the direction.
                    let mis_weight = match last_sample {
                        Some((pos_observe, pdf_dir)) if is_mis => {
                            let pdf_light =
                                scene.pdf_light(&pos_observe, &hit_pos, &hit_nrm, i_shape_entity);
                            pdf_dir / (pdf_dir + pdf_light)
                        }
                        _ => 1.,
                    };
                    let rad = hit_emission.scale(mis_weight);
                    rad_out = rad_out.add(&rad.element_wise_mult(&throughput));
                }
                let pos = del_geo_core::vec3::axpy(1.0e-3, &hit_nrm, &hit_pos);
                (pos, hit_nrm, i_shape_entity, None)
            }
        };
        if i_depth + 1 == max_depth {
            break;
        }
        let ray_in_outward = ray_dir.scale(-1.);
        if is_mis {
            if let Some((li_light, pdf_light, uvec_light)) =
                scene.sample_light(&pos, i_shape_entity, rng)
            {
                // the BRDF multiplied by the cosine, or the phase function
                let (scattering, pdf_dir) = match scatter_g {
                    Some(g) => {
                        let phase = medium::henyey_greenstein(ray_dir.dot(&uvec_light), g);
                        ([phase; 3], phase)
                    }
                    None => {
                        let cos_hit = uvec_light.dot(&nrm).max(0.);
                        let brdf =
                            scene.eval_brdf(i_shape_entity, &nrm, &ray_in_outward, &uvec_light, 0.);
                        let pdf =
                            scene.pdf_brdf(i_shape_entity, &nrm, &ray_in_outward, &uvec_light, 0.);
                        (brdf.scale(cos_hit), pdf)
                    }
                };
                let transmittance = match medium {
                    Some(medium) => {
                        // `sample_light` does not give the distance to the light
                        let distance = scene
                            .hit_position_normal_emission_roughness_at_ray_intersection(
                                &pos,
                                &uvec_light,
                            )
                            .map_or(f32::INFINITY, |hit| hit.0.sub(&pos).norm());
                        medium.transmittance(distance)
                    }
                    None => [1.; 3],
                };
                let rad = li_light
                    .element_wise_mult(&scattering)
                    .element_wise_mult(&transmittance)
                    .scale(1. / (pdf_light + pdf_dir)); // MIS weight divided by `pdf_light`
                rad_out = rad_out.add(&rad.element_wise_mult(&throughput));
            }
        }
        // sample next direction
        let pdf_dir;
        (ray_dir, pdf_dir) = match scatter_g {
            // the phase function and its pdf cancel out
            Some(g) => medium::sample_henyey_greenstein(&ray_dir, g, &[rng.random(), rng.random()]),
            None => {
                let Some((dir, brdf, pdf)) =
                    scene.sample_brdf(&nrm, &ray_in_outward, i_shape_entity, rng, 0.)
                else {
                    break;
                };
                let cos_hit = dir.dot(&nrm).max(0.);
                throughput = throughput.element_wise_mult(&brdf.scale(cos_hit / pdf));
                (dir.normalize(), pdf)
            }
        };
        ray_org = pos;
        last_sample = Some((pos, pdf_dir));
        // The throughput can be larger than one because of the color of the medium
        let russian_roulette_prob = throughput.iter().fold(0f32, |a, &b| a.max(b)).min(1.);
        if rng.random::<f32>() >= russian_roulette_prob {
            break;
        }
        throughput = throughput.scale(1. / russian_roulette_prob);
    }
    rad_out
}

#[cfg(test)]
mod tests {
    use super::*;
    use del_geo_core::vec3;
    use rand::SeedableRng;

    const RADIUS: f32 = 2.;
    const EMISSION: [f32; 3] = [1., 2., 3.];

    /// inside of a black sphere that emits light uniformly
    struct EmissiveSphere;

    impl Scene for EmissiveSphere {
        fn hit_position_normal_emission_roughness_at_ray_intersection(
            &self,
            ray_org: &[f32; 3],
            ray_dir: &[f32; 3],
        ) -> Option<([f32; 3], [f32; 3], [f32; 3], f32, usize)> {
            let b = vec3::dot(ray_org, ray_dir);
            let c = vec3::dot(ray_org, ray_org) - RADIUS * RADIUS;
            let pos = vec3::axpy(-b + (b * b - c).max(0.).sqrt(), ray_dir, ray_org);
            let nrm = vec3::scale(&pos, -1. / RADIUS);
            Some((pos, nrm, EMISSION, 100., 0))
        }
        fn eval_brdf(
            &self,
            _: usize,
            _: &[f32; 3],
            _: &[f32; 3],
            _: &[f32; 3],
            _: f32,
        ) -> [f32; 3] {
            [0.; 3]
        }
        fn pdf_brdf(&self, _: usize, _: &[f32; 3], _: &[f32; 3], _: &[f32; 3], _: f32) -> f32 {
            0.
        }
        fn sample_brdf<Rng: rand::Rng>(
            &self,
            _: &[f32; 3],
            _: &[f32; 3],
            _: usize,
            _: &mut Rng,
            _: f32,
        ) -> Option<([f32; 3], [f32; 3], f32)> {
            None
        }
        fn sample_light<Rng: rand::Rng>(
            &self,
            pos_observe: &[f32; 3],
            _: usize,
            rng: &mut Rng,
        ) -> Option<([f32; 3], f32, [f32; 3])> {
            let nrm = del_geo_core::sphere::sample_surface_uniform(&[rng.random(), rng.random()]);
            let pos = vec3::scale(&nrm, RADIUS);
            let nrm = vec3::scale(&nrm, -1.);
            let uvec = vec3::normalize(&vec3::sub(&pos, pos_observe));
            Some((EMISSION, self.pdf_light(pos_observe, &pos, &nrm, 0), uvec))
        }
        fn pdf_light(
            &self,
            pos_observe: &[f32; 3],
            pos_light: &[f32; 3],
            nrm_light: &[f32; 3],
            _: usize,
        ) -> f32 {
            let d = vec3::sub(pos_observe, pos_light);
            let r2 = vec3::dot(&d, &d);
            let cos_light = vec3::dot(&d, nrm_light) / r2.sqrt();
            r2 / (cos_light * del_geo_core::sphere::area(RADIUS))
        }
    }

    /// average radiance at the center of the sphere
    fn estimate(medium: &HomogeneousMedium, max_depth: usize, is_mis: bool) -> [f32; 3] {
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
        let num_sample = 200_000;
        let mut sum = [0f64; 3];
        for _ in 0..num_sample {
            let rad = radiance_volume(
                &[0.; 3],
                &[0., 0.6, 0.8],
                &EmissiveSphere,
                Some(medium),
                max_depth,
                &mut rng,
                is_mis,
            );
            (0..3).for_each(|i| sum[i] += rad[i] as f64);
        }
        sum.map(|v| (v / num_sample as f64) as f32)
    }

    fn assert_near(actual: &[f32; 3], expected: &[f32; 3]) {
        for i in 0..3 {
            let err = (actual[i] - expected[i]).abs() / expected[i];
            assert!(err < 0.02, "{actual:?} {expected:?}");
        }
    }

    /// without the absorption, the radiance is the emission everywhere
    #[test]
    fn test_volume_white_furnace() {
        let medium = HomogeneousMedium {
            sigma_a: [0.; 3],
            sigma_s: [0.3, 0.6, 1.],
            g: 0.5,
        };
        for is_mis in [false, true] {
            assert_near(&estimate(&medium, 1000, is_mis), &EMISSION);
        }
    }

    #[test]
    fn test_volume_absorption_only() {
        let medium = HomogeneousMedium {
            sigma_a: [0., 0.4, 0.8],
            sigma_s: [0.; 3],
            g: 0.,
        };
        let expected = std::array::from_fn(|i| EMISSION[i] * (-medium.sigma_a[i] * RADIUS).exp());
        for is_mis in [false, true] {
            assert_near(&estimate(&medium, 1000, is_mis), &expected);
        }
    }

    /// compare with the numerical integration of the unscattered and the once scattered light
    #[test]
    fn test_volume_single_scattering() {
        let medium = HomogeneousMedium {
            sigma_a: [0.3, 0.1, 0.2],
            sigma_s: [0.4, 0.8, 0.6],
            g: 0.6,
        };
        let sigma_t = medium.sigma_t();
        let n = 1000;
        let mut expected = medium.transmittance(RADIUS);
        for i_t in 0..n {
            let t = RADIUS * (i_t as f32 + 0.5) / n as f32;
            for i_c in 0..n {
                let c = -1. + 2. * (i_c as f32 + 0.5) / n as f32;
                let to_light = -t * c + (RADIUS * RADIUS - t * t * (1. - c * c)).sqrt();
                let dw = 2. * std::f32::consts::PI * 2. / n as f32 * RADIUS / n as f32;
                let phase = medium::henyey_greenstein(c, medium.g);
                for i in 0..3 {
                    expected[i] +=
                        medium.sigma_s[i] * (-sigma_t[i] * (t + to_light)).exp() * phase * dw;
                }
            }
        }
        let expected = vec3::element_wise_mult(&expected, &EMISSION);
        for is_mis in [false, true] {
            assert_near(&estimate(&medium, 2, is_mis), &expected);
        }
    }
}
