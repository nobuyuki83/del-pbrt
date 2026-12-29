//! Render the Cornell box filled with a homogeneous fog by the volumetric path tracing.
//!
//! * the scene without the fog is also rendered and compared with the reference image
//! * the fog is rendered by two estimators to check that they converge to the same image:
//!   `pt` samples only the BRDF and the phase function, and `mis` combines it with the light sampling
//!
//! The images are saved in `target/` as `13_cornell_box_fog__{name}_{num_sample}.{hdr,png}`
//!
//! usage: `cargo run --release --example 13_cornell_box_fog -- [num_sample]`

use del_geo_core::vec3;
use del_pbrt_cpu::accel::Accel;
use del_pbrt_cpu::camera::Camera;
use del_pbrt_cpu::material::Material;
use del_pbrt_cpu::medium::HomogeneousMedium;
use rand::RngExt;

/// scene with a single one-sided area light
struct MyScene {
    accel: Accel,
    materials: Vec<Material>,
    i_instance_light: usize,
    light_emission: [f32; 3],
}

impl MyScene {
    fn new(file_path: &str) -> anyhow::Result<(Self, Camera, Option<HomogeneousMedium>)> {
        use del_pbrt_cpu::pbrt_loader;
        let scene = del_pbrt_pbrt4_parser::Scene::from_file(file_path)?;
        let camera = pbrt_loader::load_camera(&scene);
        let medium = pbrt_loader::load_global_medium(&scene)?;
        let accel = pbrt_loader::load_accel(&scene, file_path);
        let lights: Vec<usize> = (0..accel.instances.len())
            .filter(|&i| accel.instances[i].area_light_index.is_some())
            .collect();
        anyhow::ensure!(lights.len() == 1, "only a single light is supported");
        let area_lights = pbrt_loader::load_area_lights(&scene);
        let my_scene = MyScene {
            accel,
            materials: pbrt_loader::load_materials(&scene, file_path),
            i_instance_light: lights[0],
            light_emission: area_lights[0].spectrum_rgb.unwrap(),
        };
        Ok((my_scene, camera, medium))
    }

    fn material(&self, i_instance: usize) -> &Material {
        &self.materials[self.accel.instances[i_instance].material_index.unwrap()]
    }
}

impl del_pbrt_cpu::integrator::Scene for MyScene {
    fn hit_position_normal_emission_roughness_at_ray_intersection(
        &self,
        ray_org: &[f32; 3],
        ray_dir: &[f32; 3],
    ) -> Option<([f32; 3], [f32; 3], [f32; 3], f32, usize)> {
        let hit = self.accel.first_hit(ray_org, ray_dir, f32::INFINITY)?;
        let hit_pos = vec3::axpy(hit.t, ray_dir, ray_org);
        let hit_nrm = self.accel.normal_at(&hit, &hit_pos);
        let is_front = vec3::dot(&hit_nrm, ray_dir) < 0.;
        let hit_emission = if hit.i_instance == self.i_instance_light && is_front {
            self.light_emission
        } else {
            [0f32; 3]
        };
        // make the normal face the incoming ray
        let hit_nrm = vec3::scale(&hit_nrm, if is_front { 1. } else { -1. });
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
        if i_instance_observe == self.i_instance_light {
            return None;
        }
        let (pos_light, nrm_light, _pdf_area) = self
            .accel
            .sample_uniform(self.i_instance_light, &[rng.random(), rng.random()]);
        let vec_obs2light = vec3::sub(&pos_light, pos_observe);
        if vec3::dot(&nrm_light, &vec_obs2light) >= 0. {
            return None; // back side of the light
        }
        if let Some(hit) = self
            .accel
            .first_hit(pos_observe, &vec_obs2light, 1.0 - 1.0e-3)
        {
            if hit.i_instance != self.i_instance_light {
                return None; // occluded
            }
        }
        let pdf = self.pdf_light(pos_observe, &pos_light, &nrm_light, self.i_instance_light);
        Some((self.light_emission, pdf, vec3::normalize(&vec_obs2light)))
    }

    fn pdf_light(
        &self,
        pos_observe: &[f32; 3],
        pos_light: &[f32; 3],
        nrm_light: &[f32; 3],
        i_instance: usize,
    ) -> f32 {
        let d = vec3::sub(pos_light, pos_observe);
        let dist_sq = vec3::dot(&d, &d);
        let cos_light = vec3::dot(nrm_light, &d).abs() / dist_sq.sqrt();
        dist_sq / (cos_light * self.accel.area(i_instance))
    }
}

/// * `seed` - images rendered with different seeds have independent noise
fn render(
    scene: &MyScene,
    camera: &Camera,
    medium: Option<&HomogeneousMedium>,
    num_sample: usize,
    is_mis: bool,
    seed: u64,
) -> Vec<f32> {
    let max_depth = 65; // the same as the scene file
    let shoot_ray = |i_pix: usize, pix: &mut [f32]| {
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64((seed << 32) + i_pix as u64);
        let mut l_o = [0f32; 3];
        for _i_sample in 0..num_sample {
            let (ray_org, ray_dir) = camera.ray(
                i_pix,
                [
                    del_pbrt_cpu::sampling::tent(rng.random::<f32>()),
                    del_pbrt_cpu::sampling::tent(rng.random::<f32>()),
                ],
            );
            let rad = del_pbrt_cpu::integrator::radiance_volume(
                &ray_org, &ray_dir, scene, medium, max_depth, &mut rng, is_mis,
            );
            l_o = vec3::add(&l_o, &rad);
        }
        pix.copy_from_slice(&vec3::scale(&l_o, 1. / num_sample as f32));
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
    let (width, height) = (img_shape.0 as u32, img_shape.1 as u32);
    image::save_buffer(path, &buf, width, height, image::ColorType::Rgb8)?;
    Ok(())
}

fn mean_rgb(img: &[f32]) -> [f64; 3] {
    let num_pix = (img.len() / 3) as f64;
    std::array::from_fn(|i| {
        img.iter()
            .skip(i)
            .step_by(3)
            .map(|&v| v as f64)
            .sum::<f64>()
            / num_pix
    })
}

/// Largest relative difference of the brightness between two images, after averaging
/// the pixels in each of the 8x8 blocks to suppress the noise
fn max_block_difference(img0: &[f32], img1: &[f32], img_shape: (usize, usize)) -> f64 {
    let block_sum = |img: &[f32]| {
        let mut sum = [0f64; 64];
        for (i_pix, pix) in img.chunks(3).enumerate() {
            let (ix, iy) = (i_pix % img_shape.0, i_pix / img_shape.0);
            let i_block = iy * 8 / img_shape.1 * 8 + ix * 8 / img_shape.0;
            sum[i_block] += pix.iter().map(|&v| v as f64).sum::<f64>();
        }
        sum
    };
    std::iter::zip(block_sum(img0), block_sum(img1))
        .map(|(a, b)| (a - b).abs() / a)
        .fold(0., f64::max)
}

fn main() -> anyhow::Result<()> {
    let num_sample: usize = std::env::args()
        .nth(1)
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(64);
    let render_and_save = |file_path: &str, name: &str, is_mis: bool, seed: u64| {
        let (scene, camera, medium) = MyScene::new(file_path)?;
        let time = std::time::Instant::now();
        let img = render(&scene, &camera, medium.as_ref(), num_sample, is_mis, seed);
        println!(
            "{name}: {:.2?} ({num_sample} spp), mean radiance {:.4?}",
            time.elapsed(),
            mean_rgb(&img)
        );
        let stem = format!("target/13_cornell_box_fog__{name}_{num_sample}");
        del_canvas::write_hdr_file(format!("{stem}.hdr"), camera.img_shape, &img)?;
        save_png(&format!("{stem}.png"), camera.img_shape, &img)?;
        anyhow::Ok((img, camera.img_shape))
    };
    // without fog
    let (img, _) = render_and_save("asset/cornell-box/scene-v4.pbrt", "vacuum", true, 0)?;
    let img_gt = image::open("asset/cornell-box/TungstenRender.exr")?.to_rgb32f();
    println!("  mean radiance of the reference {:.4?}", mean_rgb(&img_gt));
    println!(
        "  rmse from the reference: {}",
        del_canvas::rmse_error(&img_gt, &img)
    );
    // with fog
    let file_path = "asset/cornell-box/scene-v4_fog.pbrt";
    let (img_mis, img_shape) = render_and_save(file_path, "mis", true, 1)?;
    let (img_pt, _) = render_and_save(file_path, "pt", false, 2)?;
    println!(
        "  max difference between mis and pt over 8x8 blocks: {:.2}%",
        100. * max_block_difference(&img_mis, &img_pt, img_shape)
    );
    Ok(())
}
