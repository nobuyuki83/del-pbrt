//! Render the "clouds" scene of pbrt-v4-scenes (https://github.com/mmp/pbrt-v4-scenes),
//! which is a procedural cloud illuminated by the sky.
//!
//! The light is traced in the heterogeneous medium by the delta tracking, and the light sampling
//! uses the ratio tracking (see `del_pbrt_cpu::volume`).
//!
//! The scene file and the environment map in `asset/clouds/` are copied from pbrt-v4-scenes.
//!
//! The sensor of the scene file is ignored and the light is computed in RGB instead of spectrum,
//! so the colors are slightly different from the image rendered by pbrt-v4.
//!
//! The images are saved in `target/` as `14_clouds__{mis,pt}_{num_sample}.{hdr,png}`
//!
//! usage: `cargo run --release --example 14_clouds -- [num_sample] [downscale] [mis|pt]`
//! * `downscale` - the resolution of the image is divided by this number
//! * `mis|pt` - with or without the light sampling

use del_geo_core::vec3;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let num_sample: usize = args.first().map_or(Ok(16), |s| s.parse())?;
    let downscale: usize = args.get(1).map_or(Ok(2), |s| s.parse())?;
    let name = args.get(2).map_or("mis", |s| s.as_str());
    anyhow::ensure!(name == "mis" || name == "pt", "unknown estimator: {name}");

    let file_path = "asset/clouds/clouds.pbrt";
    let scene = del_pbrt_cpu::pbrt4_parser::Scene::from_file(file_path)?;
    let mut camera = del_pbrt_cpu::pbrt_loader::load_camera(&scene);
    camera.img_shape = (
        camera.img_shape.0 / downscale,
        camera.img_shape.1 / downscale,
    );
    let white_balance = scene.film.as_ref().unwrap().white_balance;
    let Some(del_pbrt_cpu::pbrt4_parser::types::Integrator::VolPath { max_depth }) =
        scene.integrator
    else {
        anyhow::bail!("the integrator is not volpath");
    };
    let scene = del_pbrt_cpu::pbrt_loader::load_volume_scene(&scene, file_path)?;

    let time = std::time::Instant::now();
    let mut img = vec![0f32; camera.img_shape.0 * camera.img_shape.1 * 3];
    img.par_chunks_mut(3).enumerate().for_each(|(i_pix, pix)| {
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(i_pix as u64);
        let mut sum = [0f32; 3];
        for _ in 0..num_sample {
            let offset = [rng.random::<f32>() - 0.5, rng.random::<f32>() - 0.5];
            let (ray_org, ray_dir) = camera.ray(i_pix, offset);
            let rad = scene.radiance(
                &ray_org,
                &ray_dir,
                max_depth as usize,
                &mut rng,
                name == "mis",
            );
            sum = vec3::add(&sum, &rad);
        }
        pix.copy_from_slice(&vec3::scale(&sum, 1. / num_sample as f32));
    });
    if white_balance != 0. {
        let m = del_pbrt_cpu::image_io::matrix_white_balance(white_balance);
        img.par_chunks_mut(3).for_each(|pix| {
            let rgb = del_geo_core::mat3_col_major::mult_vec(&m, &[pix[0], pix[1], pix[2]]);
            pix.copy_from_slice(&rgb);
        });
    }
    let num_pix = (img.len() / 3) as f64;
    let mean: [f64; 3] = std::array::from_fn(|i| {
        img.iter()
            .skip(i)
            .step_by(3)
            .map(|&v| v as f64)
            .sum::<f64>()
            / num_pix
    });
    println!(
        "{name}: {:.2?} ({num_sample} spp, {:?}), mean radiance {mean:.4?}",
        time.elapsed(),
        camera.img_shape
    );
    let stem = format!("target/14_clouds__{name}_{num_sample}");
    del_canvas::write_hdr_file(format!("{stem}.hdr"), camera.img_shape, &img)?;
    del_pbrt_cpu::image_io::save_png(&format!("{stem}.png"), camera.img_shape, &img)?;
    Ok(())
}
