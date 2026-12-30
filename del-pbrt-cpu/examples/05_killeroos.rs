//! Render the "killeroo-simple" scene of pbrt-v4-scenes (https://github.com/mmp/pbrt-v4-scenes)
//!
//! * the killeroo models are "loopsubdiv" shapes, refined by Loop subdivision at load time
//! * the scene is lit by one small spherical area light
//! * the killeroos are "coateddiffuse" (glossy red with roughness 0.025, green with 0.15)

use del_pbrt_cpu::light::AreaLight;
use del_pbrt_cpu::material::Material;
use del_pbrt_cpu::shape::ShapeEntity;
use rand::RngExt;

struct MyScene {
    shape_entities: Vec<ShapeEntity>,
    materials: Vec<Material>,
    area_lights: Vec<AreaLight>,
    i_shape_entity_light: usize,
}

fn parse_pbrt_file(file_path: &str) -> anyhow::Result<(MyScene, del_pbrt_cpu::camera::Camera)> {
    let scene = del_pbrt_cpu::pbrt4_parser::Scene::from_file(file_path)?;
    let camera = del_pbrt_cpu::pbrt_loader::load_camera(&scene);
    let materials = del_pbrt_cpu::pbrt_loader::load_materials(&scene, file_path);
    let area_lights = del_pbrt_cpu::pbrt_loader::load_area_lights(&scene);
    let shape_entities = del_pbrt_cpu::pbrt_loader::load_shapes(&scene);
    let lights: Vec<usize> = shape_entities
        .iter()
        .enumerate()
        .filter(|(_, se)| se.area_light_index.is_some())
        .map(|(i, _)| i)
        .collect();
    assert_eq!(
        lights.len(),
        1,
        "this example supports exactly one area light"
    );
    let scene = MyScene {
        shape_entities,
        materials,
        area_lights,
        i_shape_entity_light: lights[0],
    };
    Ok((scene, camera))
}

impl del_pbrt_cpu::integrator::Scene for MyScene {
    /// # Return
    /// position, normal, emission, roughness, i_shape_entity
    fn hit_position_normal_emission_roughness_at_ray_intersection(
        &self,
        ray_org: &[f32; 3],
        ray_dir: &[f32; 3],
    ) -> Option<([f32; 3], [f32; 3], [f32; 3], f32, usize)> {
        use del_geo_core::vec3;
        let (t, i_shape_entity, i_elem) =
            del_pbrt_cpu::shape::intersection_ray_against_shape_entities(
                ray_org,
                ray_dir,
                &self.shape_entities,
            )?;
        let hit_pos = vec3::axpy(t, ray_dir, ray_org);
        let hit_nrm = del_pbrt_cpu::shape::shape_entity_normal_at(
            &self.shape_entities[i_shape_entity],
            &hit_pos,
            i_elem,
        );
        let mut hit_emission = [0f32; 3];
        if let Some(i_area_light) = self.shape_entities[i_shape_entity].area_light_index {
            let al = &self.area_lights[i_area_light];
            if let Some(spectrum) = al.spectrum_rgb {
                if al.two_sided || vec3::dot(&hit_nrm, ray_dir) < 0.0 {
                    hit_emission = spectrum;
                }
            }
        }
        // make the normal face the incoming ray
        let hit_nrm = if vec3::dot(&hit_nrm, ray_dir) > 0. {
            vec3::scale(&hit_nrm, -1.)
        } else {
            hit_nrm
        };
        Some((hit_pos, hit_nrm, hit_emission, 100.0, i_shape_entity))
    }

    fn eval_brdf(
        &self,
        i_shape_entity: usize,
        obj_nrm: &[f32; 3],
        ray_in_outward_normalized: &[f32; 3],
        ray_out_normalized: &[f32; 3],
        _minimum_roughness: f32,
    ) -> [f32; 3] {
        let i_material = self.shape_entities[i_shape_entity].material_index.unwrap();
        del_pbrt_cpu::material::eval_brdf(
            &self.materials[i_material],
            obj_nrm,
            ray_in_outward_normalized,
            ray_out_normalized,
            0.0,
        )
    }

    fn pdf_brdf(
        &self,
        i_shape_entity: usize,
        obj_nrm: &[f32; 3],
        ray_in_outward_normalized: &[f32; 3],
        ray_out_normalized: &[f32; 3],
        _min_roughness: f32,
    ) -> f32 {
        let i_material = self.shape_entities[i_shape_entity].material_index.unwrap();
        del_pbrt_cpu::material::pdf_brdf(
            &self.materials[i_material],
            obj_nrm,
            ray_in_outward_normalized,
            ray_out_normalized,
            0.0,
        )
    }

    fn sample_brdf<RNG: rand::Rng>(
        &self,
        obj_nrm: &[f32; 3],
        uvec_ray_in_outward: &[f32; 3],
        i_shape_entity: usize,
        rng: &mut RNG,
        _minimum_roughness: f32,
    ) -> Option<([f32; 3], [f32; 3], f32)> {
        let i_material = self.shape_entities[i_shape_entity].material_index.unwrap();
        del_pbrt_cpu::material::sample_brdf(
            &self.materials[i_material],
            obj_nrm,
            uvec_ray_in_outward,
            rng,
            0.0,
        )
    }

    /// sample the light on the unit sphere around `pos_observe` (only the visible part of the light)
    fn sample_light<RNG: rand::Rng>(
        &self,
        pos_observe: &[f32; 3],
        i_shape_entity_observe: usize,
        rng: &mut RNG,
    ) -> Option<([f32; 3], f32, [f32; 3])> {
        if i_shape_entity_observe == self.i_shape_entity_light {
            return None; // the observer is on the light itself
        }
        let se_light = &self.shape_entities[self.i_shape_entity_light];
        let (uvec_obs2light, pos_light, pdf_usphere) =
            se_light.sample_visible(pos_observe, &[rng.random(), rng.random()])?;
        if !del_pbrt_cpu::shape::is_visible(
            &self.shape_entities,
            pos_observe,
            &pos_light,
            self.i_shape_entity_light,
        ) {
            return None;
        }
        let l_i = self.area_lights[se_light.area_light_index.unwrap()]
            .spectrum_rgb
            .unwrap();
        Some((l_i, pdf_usphere, uvec_obs2light))
    }

    fn pdf_light(
        &self,
        pos_observe: &[f32; 3],
        _pos_light: &[f32; 3],
        _nrm_light: &[f32; 3],
        _i_shape_entity: usize,
    ) -> f32 {
        self.shape_entities[self.i_shape_entity_light].pdf_visible(pos_observe)
    }
}

enum IntegrationType {
    PathTracing,
    NextEventEstimation,
    Mis,
}

fn render(
    integration_type: &IntegrationType,
    num_sample: usize,
    max_depth: usize,
    scene: &MyScene,
    camera: &del_pbrt_cpu::camera::Camera,
) -> Vec<f32> {
    let shoot_ray = |i_pix: usize, pix: &mut [f32]| {
        let pix = arrayref::array_mut_ref![pix, 0, 3];
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(i_pix as u64);
        let mut l_o = [0., 0., 0.];
        for _i_sample in 0..num_sample {
            let (ray0_org, ray0_dir) = camera.ray(
                i_pix,
                [
                    del_pbrt_cpu::sampling::tent(rng.random::<f32>()),
                    del_pbrt_cpu::sampling::tent(rng.random::<f32>()),
                ],
            );
            use del_pbrt_cpu::integrator as mci;
            let rad = match integration_type {
                IntegrationType::PathTracing => {
                    mci::radiance_pt(&ray0_org, &ray0_dir, scene, max_depth, &mut rng)
                }
                IntegrationType::NextEventEstimation => {
                    mci::radiance_nee(&ray0_org, &ray0_dir, scene, max_depth, &mut rng, false)
                }
                IntegrationType::Mis => {
                    mci::radiance_mis(&ray0_org, &ray0_dir, scene, max_depth, &mut rng, false)
                }
            };
            l_o = del_geo_core::vec3::add(&l_o, &rad);
        }
        *pix = del_geo_core::vec3::scale(&l_o, 1. / num_sample as f32);
    };
    let mut img_out = vec![0f32; camera.img_shape.0 * camera.img_shape.1 * 3];
    use rayon::prelude::*;
    img_out
        .par_chunks_mut(3)
        .enumerate()
        .for_each(|(i_pix, pix)| shoot_ray(i_pix, pix));
    img_out
}

fn main() -> anyhow::Result<()> {
    let pbrt_file_path = "asset/killeroos/killeroo-simple.pbrt";
    let (scene, camera) = parse_pbrt_file(pbrt_file_path)?;
    for se in &scene.shape_entities {
        if let del_pbrt_cpu::shape::ShapeType::TriangleMesh { tri2vtx, .. } = &se.shape {
            println!("triangle mesh: {} triangles", tri2vtx.len());
        }
    }
    del_pbrt_cpu::shape::write_wavefront_obj_file_from_camera_view(
        "target/05_killeroos.obj",
        &scene.shape_entities,
        &camera.transform_world2camlcl,
    )?;
    let max_depth = 5; // pbrt's default "maxdepth" of the path integrator
    for (integration_type, str_type, num_sample) in [
        (IntegrationType::PathTracing, "pt", 16),
        (IntegrationType::NextEventEstimation, "nee", 16),
        (IntegrationType::Mis, "mis", 16),
        (IntegrationType::Mis, "mis", 128),
    ] {
        let time = std::time::Instant::now();
        let img = render(&integration_type, num_sample, max_depth, &scene, &camera);
        let path = format!("target/05_killeroos__{}_{}.hdr", str_type, num_sample);
        del_canvas::write_hdr_file(&path, camera.img_shape, &img)?;
        println!("{} ({:.1} s)", path, time.elapsed().as_secs_f32());
    }
    Ok(())
}
