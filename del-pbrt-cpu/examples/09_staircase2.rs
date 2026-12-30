//! Render "Modern Hall" (staircase2) of Benedikt Bitterli's rendering resources
//! (https://benedikt-bitterli.me/resources/, CC-BY 3.0, by NewSee2l035)
//! using the two-level BVH (`del_pbrt_cpu::accel`).
//!
//! * the scene is rendered twice: with the TLAS and by testing all the instances one by one,
//!   to check that both give the same image and to compare the time
//! * 13 area lights (8 quads and 5 disks) are sampled in proportion to their power
//! * the glass ("dielectric") is replaced by a gray diffuse material,
//!   and the image textures by their average colors
//!
//! usage: `cargo run --release --example 09_staircase2 -- [num_sample]`

use del_pbrt_cpu::accel::{Accel, Hit};
use del_pbrt_cpu::light::AreaLight;
use del_pbrt_cpu::material::Material;
use rand::RngExt;

pub struct MyScene {
    accel: Accel,
    materials: Vec<Material>,
    area_lights: Vec<AreaLight>,
    /// instances with an area light
    lights: Vec<usize>,
    /// cumulative sum of the power of the lights, used to choose a light
    light2cumsum: Vec<f32>,
    /// use the TLAS (`true`) or test all the instances one by one (`false`)
    is_tlas: bool,
}

impl MyScene {
    pub fn new(
        file_path: &str,
        is_tlas: bool,
    ) -> anyhow::Result<(Self, del_pbrt_cpu::camera::Camera)> {
        let scene = del_pbrt_cpu::pbrt4_parser::Scene::from_file(file_path)?;
        let camera = del_pbrt_cpu::pbrt_loader::load_camera(&scene);
        let materials = del_pbrt_cpu::pbrt_loader::load_materials(&scene, file_path);
        let area_lights = del_pbrt_cpu::pbrt_loader::load_area_lights(&scene);
        let accel = del_pbrt_cpu::pbrt_loader::load_accel(&scene, file_path);
        let lights: Vec<usize> = (0..accel.instances.len())
            .filter(|&i| accel.instances[i].area_light_index.is_some())
            .collect();
        let mut light2cumsum = vec![0f32];
        for &i_instance in &lights {
            let al = &area_lights[accel.instances[i_instance].area_light_index.unwrap()];
            let radiance = al.spectrum_rgb.unwrap();
            let power = accel.area(i_instance) * radiance.iter().fold(0f32, |a, &b| a.max(b));
            light2cumsum.push(light2cumsum.last().unwrap() + power);
        }
        let my_scene = MyScene {
            accel,
            materials,
            area_lights,
            lights,
            light2cumsum,
            is_tlas,
        };
        Ok((my_scene, camera))
    }

    pub fn first_hit(&self, ray_org: &[f32; 3], ray_dir: &[f32; 3], t_max: f32) -> Option<Hit> {
        if self.is_tlas {
            self.accel.first_hit(ray_org, ray_dir, t_max)
        } else {
            self.accel.first_hit_linear(ray_org, ray_dir, t_max)
        }
    }

    fn material(&self, i_instance: usize) -> &Material {
        &self.materials[self.accel.instances[i_instance].material_index.unwrap()]
    }

    fn area_light(&self, i_instance: usize) -> Option<&AreaLight> {
        let ial = self.accel.instances[i_instance].area_light_index?;
        Some(&self.area_lights[ial])
    }

    /// probability to choose the light `i_light` (index of `self.lights`)
    fn pdf_choose_light(&self, i_light: usize) -> f32 {
        (self.light2cumsum[i_light + 1] - self.light2cumsum[i_light])
            / self.light2cumsum.last().unwrap()
    }

    /// pdf (w.r.t. the solid angle at `pos_observe`) to sample `pos_light` on the instance `i_instance`
    fn pdf_light_solid_angle(
        &self,
        pos_observe: &[f32; 3],
        pos_light: &[f32; 3],
        nrm_light: &[f32; 3],
        i_instance: usize,
    ) -> f32 {
        use del_geo_core::vec3;
        let d = vec3::sub(pos_light, pos_observe);
        let dist_sq = vec3::dot(&d, &d);
        let cos_light = vec3::dot(nrm_light, &d).abs() / dist_sq.sqrt();
        dist_sq / (cos_light * self.accel.area(i_instance))
    }
}

impl del_pbrt_cpu::integrator::Scene for MyScene {
    fn hit_position_normal_emission_roughness_at_ray_intersection(
        &self,
        ray_org: &[f32; 3],
        ray_dir: &[f32; 3],
    ) -> Option<([f32; 3], [f32; 3], [f32; 3], f32, usize)> {
        use del_geo_core::vec3;
        let hit = self.first_hit(ray_org, ray_dir, f32::INFINITY)?;
        let hit_pos = vec3::axpy(hit.t, ray_dir, ray_org);
        let hit_nrm = self.accel.normal_at(&hit, &hit_pos);
        let mut hit_emission = [0f32; 3];
        if let Some(al) = self.area_light(hit.i_instance) {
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
        Some((hit_pos, hit_nrm, hit_emission, 100.0, hit.i_instance))
    }

    fn eval_brdf(
        &self,
        i_instance: usize,
        obj_nrm: &[f32; 3],
        wi_world: &[f32; 3],
        wo_world: &[f32; 3],
        min_roughness: f32,
    ) -> [f32; 3] {
        del_pbrt_cpu::material::eval_brdf(
            self.material(i_instance),
            obj_nrm,
            wi_world,
            wo_world,
            min_roughness,
        )
    }

    fn pdf_brdf(
        &self,
        i_instance: usize,
        obj_nrm: &[f32; 3],
        wi_world: &[f32; 3],
        wo_world: &[f32; 3],
        min_roughness: f32,
    ) -> f32 {
        del_pbrt_cpu::material::pdf_brdf(
            self.material(i_instance),
            obj_nrm,
            wi_world,
            wo_world,
            min_roughness,
        )
    }

    fn sample_brdf<RNG: rand::Rng>(
        &self,
        obj_nrm: &[f32; 3],
        wi_world: &[f32; 3],
        i_instance: usize,
        rng: &mut RNG,
        min_roughness: f32,
    ) -> Option<([f32; 3], [f32; 3], f32)> {
        del_pbrt_cpu::material::sample_brdf(
            self.material(i_instance),
            obj_nrm,
            wi_world,
            rng,
            min_roughness,
        )
    }

    fn sample_light<RNG: rand::Rng>(
        &self,
        pos_observe: &[f32; 3],
        i_instance_observe: usize,
        rng: &mut RNG,
    ) -> Option<([f32; 3], f32, [f32; 3])> {
        use del_geo_core::vec3;
        let (i_light, _r, _pdf) = del_msh_cpu::cumsum::sample(&self.light2cumsum, rng.random());
        let i_instance = self.lights[i_light];
        if i_instance == i_instance_observe {
            return None; // the observer is on the light itself
        }
        let (pos_light, nrm_light, _pdf_area) = self
            .accel
            .sample_uniform(i_instance, &[rng.random(), rng.random()]);
        let al = self.area_light(i_instance).unwrap();
        let uvec_obs2light = vec3::normalize(&vec3::sub(&pos_light, pos_observe));
        if !al.two_sided && vec3::dot(&nrm_light, &uvec_obs2light) >= 0. {
            return None; // back side of a one-sided light
        }
        let visible = match self.first_hit(
            pos_observe,
            &vec3::sub(&pos_light, pos_observe),
            1.0 - 1.0e-3,
        ) {
            None => true,
            Some(hit) => hit.i_instance == i_instance,
        };
        if !visible {
            return None;
        }
        let pdf = self.pdf_choose_light(i_light)
            * self.pdf_light_solid_angle(pos_observe, &pos_light, &nrm_light, i_instance);
        Some((al.spectrum_rgb.unwrap(), pdf, uvec_obs2light))
    }

    fn pdf_light(
        &self,
        pos_observe: &[f32; 3],
        pos_light: &[f32; 3],
        nrm_light: &[f32; 3],
        i_instance: usize,
    ) -> f32 {
        let i_light = self.lights.iter().position(|&i| i == i_instance).unwrap();
        self.pdf_choose_light(i_light)
            * self.pdf_light_solid_angle(pos_observe, pos_light, nrm_light, i_instance)
    }
}

fn render(
    scene: &MyScene,
    camera: &del_pbrt_cpu::camera::Camera,
    num_sample: usize,
    max_depth: usize,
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
            let rad = del_pbrt_cpu::integrator::radiance_mis(
                &ray0_org, &ray0_dir, scene, max_depth, &mut rng, false,
            );
            l_o = del_geo_core::vec3::add(&l_o, &rad);
        }
        *pix = del_geo_core::vec3::scale(&l_o, 1. / num_sample as f32);
    };
    let mut img = vec![0f32; camera.img_shape.0 * camera.img_shape.1 * 3];
    use rayon::prelude::*;
    img.par_chunks_mut(3)
        .enumerate()
        .for_each(|(i_pix, pix)| shoot_ray(i_pix, pix));
    img
}

/// save as an 8-bit sRGB image for a quick look
fn save_png(path: &str, img_shape: (usize, usize), img: &[f32]) -> anyhow::Result<()> {
    let to_srgb = |c: f32| {
        let c = c.clamp(0., 1.);
        let c = if c <= 0.0031308 {
            12.92 * c
        } else {
            1.055 * c.powf(1. / 2.4) - 0.055
        };
        (c * 255. + 0.5) as u8
    };
    let buf: Vec<u8> = img.iter().map(|&c| to_srgb(c)).collect();
    image::save_buffer(
        path,
        &buf,
        img_shape.0 as u32,
        img_shape.1 as u32,
        image::ColorType::Rgb8,
    )?;
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let file_path = "asset/staircase2/scene-v4.pbrt";
    let num_sample: usize = std::env::args()
        .nth(1)
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(16);
    let max_depth = 16;
    let mut images = vec![];
    for (is_tlas, name) in [(true, "tlas"), (false, "linear")] {
        let time_load = std::time::Instant::now();
        let (scene, camera) = MyScene::new(file_path, is_tlas)?;
        let time_load = time_load.elapsed();
        if is_tlas {
            let num_tri: usize = scene
                .accel
                .geometries
                .iter()
                .map(|g| match g {
                    del_pbrt_cpu::accel::Geometry::TriangleMesh { tri2vtx, .. } => tri2vtx.len(),
                    del_pbrt_cpu::accel::Geometry::Sphere { .. } => 0,
                })
                .sum();
            println!(
                "instances: {}, triangles: {}, lights: {}",
                scene.accel.instances.len(),
                num_tri,
                scene.lights.len()
            );
        }
        let time_render = std::time::Instant::now();
        let img = render(&scene, &camera, num_sample, max_depth);
        let time_render = time_render.elapsed();
        println!(
            "{name}: load {:.2?}, render {:.2?} ({num_sample} spp)",
            time_load, time_render
        );
        let stem = format!("target/09_staircase2__{name}_{num_sample}");
        del_canvas::write_hdr_file(format!("{stem}.hdr"), camera.img_shape, &img)?;
        save_png(&format!("{stem}.png"), camera.img_shape, &img)?;
        images.push(img);
    }
    let max_diff = images[0]
        .iter()
        .zip(images[1].iter())
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    println!("max difference between the two images: {max_diff}");
    let num_diff_pix = images[0]
        .chunks(3)
        .zip(images[1].chunks(3))
        .filter(|(a, b)| a != b)
        .count();
    println!("pixels that differ: {num_diff_pix}");
    Ok(())
}
