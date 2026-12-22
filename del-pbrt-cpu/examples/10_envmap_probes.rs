//! Render the environment maps and the distance maps seen from the points on a line segment
//! in the staircase2 scene (see `09_staircase2.rs`).
//!
//! The maps are in the equal-area octahedral mapping (the same as pbrt-v4), in the world
//! coordinates, and saved in `target/10_envmap_probes/` as
//! * `radiance_XXX.pfm`: incident radiance (RGB)
//! * `distance_XXX.pfm`: distance to the first hit (grayscale)
//! * `positions.txt`: x, y, z of each point
//!
//! usage: `cargo run --release --example 10_envmap_probes -- [num_probe] [resolution] [num_sample]`

#[allow(dead_code)]
#[path = "09_staircase2.rs"]
mod staircase2;

use rayon::prelude::*;

/// end points of the line segment
const LINE: [[f32; 3]; 2] = [[2.0, 1.5, 0.5], [4.0, 1.5, 0.5]];

/// `img` has the row of v=0 first, while PFM stores the last row first
fn write_pfm(path: &str, n: usize, num_channel: usize, img: &[f32]) -> anyhow::Result<()> {
    use std::io::Write;
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let header = if num_channel == 3 { "PF" } else { "Pf" };
    write!(file, "{header}\n{n} {n}\n-1.0\n")?;
    for row in img.chunks(n * num_channel).rev() {
        for v in row {
            file.write_all(&v.to_le_bytes())?;
        }
    }
    Ok(())
}

/// direction at the point (x, y) in the `n` x `n` octahedral map, in the unit of texels
fn direction(n: usize, x: f32, y: f32) -> [f32; 3] {
    let scale = 1. / n as f32;
    let uv = [(x * scale).clamp(0., 1.), (y * scale).clamp(0., 1.)];
    del_geo_core::vec3::normalize(&del_geo_core::unit2::to_uvec3_equal_area(&uv))
}

fn main() -> anyhow::Result<()> {
    let args = std::env::args()
        .skip(1)
        .map(|s| s.parse::<usize>())
        .collect::<Result<Vec<_>, _>>()?;
    let num_probe = args.first().copied().unwrap_or(33).max(2);
    let n = args.get(1).copied().unwrap_or(256);
    let num_sample = args.get(2).copied().unwrap_or(256);
    let max_depth = 16;
    let dir_out = "target/10_envmap_probes";
    std::fs::create_dir_all(dir_out)?;
    let (scene, _camera) = staircase2::MyScene::new("asset/staircase2/scene-v4.pbrt", true)?;
    let mut positions = String::new();
    let time = std::time::Instant::now();
    for i_probe in 0..num_probe {
        use del_geo_core::vec3;
        let ratio = i_probe as f32 / (num_probe - 1) as f32;
        let org = vec3::add(
            &vec3::scale(&LINE[0], 1. - ratio),
            &vec3::scale(&LINE[1], ratio),
        );
        positions += &format!("{} {} {}\n", org[0], org[1], org[2]);
        let distance: Vec<f32> = (0..n * n)
            .into_par_iter()
            .map(|i| {
                let dir = direction(n, (i % n) as f32 + 0.5, (i / n) as f32 + 0.5);
                match scene.first_hit(&org, &dir, f32::INFINITY) {
                    Some(hit) => hit.t,
                    None => 1.0e3,
                }
            })
            .collect();
        let mut radiance = vec![0f32; n * n * 3];
        radiance.par_chunks_mut(3).enumerate().for_each(|(i, pix)| {
            use rand::{RngExt, SeedableRng};
            let mut rng = rand_chacha::ChaChaRng::seed_from_u64((i_probe * n * n + i) as u64);
            let mut sum = [0f32; 3];
            for _ in 0..num_sample {
                let x = (i % n) as f32 + rng.random::<f32>();
                let y = (i / n) as f32 + rng.random::<f32>();
                let dir = direction(n, x, y);
                let rad = del_pbrt_cpu::integrator::radiance_mis(
                    &org, &dir, &scene, max_depth, &mut rng, false,
                );
                sum = vec3::add(&sum, &rad);
            }
            pix.copy_from_slice(&vec3::scale(&sum, 1. / num_sample as f32));
        });
        let min_dist = distance.iter().cloned().fold(f32::INFINITY, f32::min);
        println!(
            "{i_probe}: {org:?}, nearest surface {min_dist:.3}, {:.1?}",
            time.elapsed()
        );
        write_pfm(
            &format!("{dir_out}/radiance_{i_probe:03}.pfm"),
            n,
            3,
            &radiance,
        )?;
        write_pfm(
            &format!("{dir_out}/distance_{i_probe:03}.pfm"),
            n,
            1,
            &distance,
        )?;
    }
    std::fs::write(format!("{dir_out}/positions.txt"), positions)?;
    Ok(())
}
