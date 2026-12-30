//! Render the tangent directions of hair curves by casting rays from the camera.
//!
//! This is the ray casting version of `11_hair_tangent.rs`. The widths of the curves are taken
//! into account, and the images are anti-aliased by the box filter: the color of a pixel is
//! the average of the samples uniformly distributed (with stratification) inside the pixel.
//! Spheres in the scene (e.g., the head) are drawn in gray and hide the hair behind them.
//!
//! The images are saved in `target/` as
//! * `12_hair_raycast__world.png`: unit tangent `t` in the world coordinates, as RGB = (t + 1) / 2
//! * `12_hair_raycast__screen.png`: orientation of the tangent on the screen (modulo 180 degrees)
//!   as hue. Red is horizontal, and cyan is vertical.
//!
//! usage: `cargo run --release --example 12_hair_raycast -- [n] [path of .pbrt file]`
//! where `n * n` is the number of samples per pixel

use del_geo_core::{bezier_cubic, bezier_cubic_with_radius, mat4_col_major, vec3};
use del_pbrt_cpu::accel::Bvh;
use del_pbrt_cpu::camera::Camera;
use del_pbrt_cpu::pbrt4_parser::types::Shape;
use rayon::prelude::*;

/// Each curve is split into `2^SPLIT_DEPTH` pieces before making the BVH,
/// because the bounding box of a long and thin curve is mostly empty
const SPLIT_DEPTH: usize = 3;

/// cubic Bezier curve in the world coordinates
#[derive(Clone, Copy)]
struct Curve {
    cps: [[f32; 3]; 4],
    /// radii at the both ends
    r0: f32,
    r1: f32,
}

impl Curve {
    fn split_recursive(&self, depth: usize, out: &mut Vec<Curve>) {
        if depth == 0 {
            out.push(*self);
            return;
        }
        let [p0, p1, p2, p3] = &self.cps;
        let (cps0, cps1) = bezier_cubic::split(p0, p1, p2, p3, 0.5);
        let rm = 0.5 * (self.r0 + self.r1);
        for (cps, r0, r1) in [(cps0, self.r0, rm), (cps1, rm, self.r1)] {
            Curve { cps, r0, r1 }.split_recursive(depth - 1, out);
        }
    }
}

struct Sphere {
    radius: f32,
    transform_world2objlcl: [f32; 16],
}

struct HairScene {
    curves: Vec<Curve>,
    bvh: Bvh,
    spheres: Vec<Sphere>,
}

enum Surface {
    Background,
    Occluder,
    Hair {
        /// tangent in the world coordinates (not normalized)
        tangent: [f32; 3],
        pos: [f32; 3],
    },
}

impl HairScene {
    fn new(scene: &del_pbrt_cpu::pbrt4_parser::Scene) -> anyhow::Result<Self> {
        let mut curves = vec![];
        let mut spheres = vec![];
        for shape in &scene.shapes {
            let transform = shape.transform.to_cols_array();
            match &shape.params {
                Shape::Sphere { radius, .. } => spheres.push(Sphere {
                    radius: *radius,
                    transform_world2objlcl: mat4_col_major::try_inverse(&transform).unwrap(),
                }),
                Shape::Curve {
                    basis,
                    degree,
                    positions,
                    width0,
                    width1,
                    ..
                } => {
                    anyhow::ensure!(
                        basis == "bezier" && *degree == 3,
                        "only cubic Bezier curves are supported: {basis}, degree {degree}"
                    );
                    // the transformation is assumed to be a similarity
                    let m = mat4_col_major::to_mat3_col_major_xyz(&transform);
                    let scale = del_geo_core::mat3_col_major::determinant(&m).abs().cbrt();
                    let cps: Vec<[f32; 3]> = positions
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .map(|p| {
                            mat4_col_major::transform_homogeneous(&transform, p)
                                .unwrap()
                                .0
                        })
                        .collect();
                    // adjacent segments share a control point
                    let num_segment = cps.len().saturating_sub(1) / 3;
                    let radius = |i_segment: usize| {
                        let ratio = i_segment as f32 / num_segment as f32;
                        0.5 * scale * (width0 + (width1 - width0) * ratio)
                    };
                    for (i, cps) in cps.windows(4).step_by(3).enumerate() {
                        Curve {
                            cps: cps.try_into().unwrap(),
                            r0: radius(i),
                            r1: radius(i + 1),
                        }
                        .split_recursive(SPLIT_DEPTH, &mut curves);
                    }
                }
                _ => println!("skip a shape other than curve and sphere"),
            }
        }
        let curve2aabb: Vec<[f32; 6]> = curves
            .iter()
            .map(|c| bezier_cubic_with_radius::aabb3(&c.cps, c.r0, c.r1))
            .collect();
        let bvh = Bvh::from_aabbs(&curve2aabb);
        Ok(HairScene {
            curves,
            bvh,
            spheres,
        })
    }

    fn cast_ray(&self, ray_org: &[f32; 3], ray_dir: &[f32; 3]) -> Surface {
        let t_sphere = self
            .spheres
            .iter()
            .filter_map(|s| {
                let world2objlcl = &s.transform_world2objlcl;
                let org = mat4_col_major::transform_homogeneous(world2objlcl, ray_org)?.0;
                let dir = mat4_col_major::transform_direction(world2objlcl, ray_dir);
                del_geo_core::sphere::intersection_ray(s.radius, &[0.; 3], &org, &dir)
            })
            .fold(f32::INFINITY, f32::min);
        let hit = self
            .bvh
            .first_hit(ray_org, ray_dir, t_sphere, |i_curve, _t_max| {
                let c = &self.curves[i_curve];
                bezier_cubic_with_radius::intersection_ray(&c.cps, c.r0, c.r1, ray_org, ray_dir)
                    .map(|h| (h.t, h.u))
            });
        match hit {
            Some((t, i_curve, u)) => {
                let [p0, p1, p2, p3] = &self.curves[i_curve].cps;
                Surface::Hair {
                    tangent: bezier_cubic::eval_derivative(p0, p1, p2, p3, u),
                    pos: vec3::axpy(t, ray_dir, ray_org),
                }
            }
            None if t_sphere < f32::INFINITY => Surface::Occluder,
            None => Surface::Background,
        }
    }
}

/// direction of the tangent projected on the screen, y-axis is pointing up (not normalized)
fn project_tangent(camera: &Camera, pos: &[f32; 3], tangent: &[f32; 3]) -> [f32; 2] {
    let world2cam = &camera.transform_world2camlcl;
    let p = mat4_col_major::transform_homogeneous(world2cam, pos)
        .unwrap()
        .0;
    let d = mat4_col_major::transform_direction(world2cam, tangent);
    // derivative of (x/z, y/z) multiplied by z^2
    [d[0] * p[2] - p[0] * d[2], d[1] * p[2] - p[1] * d[2]]
}

/// `hue` is in [0, 1]
fn hue_to_rgb(hue: f32) -> [f32; 3] {
    [0., 4., 2.].map(|offset| (((hue * 6. + offset) % 6. - 3.).abs() - 1.).clamp(0., 1.))
}

/// # Return
/// colors for the images of the tangent in the world and on the screen
fn shade(camera: &Camera, surface: &Surface) -> [[f32; 3]; 2] {
    match surface {
        Surface::Background => [[0.; 3]; 2],
        Surface::Occluder => [[0.2; 3]; 2],
        Surface::Hair { tangent, pos } => {
            let [x, y] = project_tangent(camera, pos, tangent);
            [
                vec3::normalize(tangent).map(|v| v * 0.5 + 0.5),
                hue_to_rgb((y.atan2(x) / std::f32::consts::PI).rem_euclid(1.)),
            ]
        }
    }
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let n: usize = args.next().map_or(Ok(8), |s| s.parse())?;
    anyhow::ensure!(n > 0, "the number of samples should be positive");
    let path = args
        .next()
        .unwrap_or_else(|| "asset/hair/hair-eumel-0.3.pbrt".to_string());

    let time = std::time::Instant::now();
    let scene = del_pbrt_cpu::pbrt4_parser::Scene::from_file(&path)?;
    let camera = del_pbrt_cpu::pbrt_loader::load_camera(&scene);
    println!("load {} shapes: {:.2?}", scene.shapes.len(), time.elapsed());

    let time = std::time::Instant::now();
    let hair = HairScene::new(&scene)?;
    println!(
        "make BVH of {} pieces of curves: {:.2?}",
        hair.curves.len(),
        time.elapsed()
    );

    let time = std::time::Instant::now();
    let (w, h) = camera.img_shape;
    let img: Vec<[[f32; 3]; 2]> = (0..w * h)
        .into_par_iter()
        .map(|i_pix| {
            use rand::{RngExt, SeedableRng};
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(i_pix as u64);
            let mut sum = [[0f32; 3]; 2];
            for i_sample in 0..n * n {
                // one sample in each of the `n * n` cells of the pixel
                let offset = [i_sample % n, i_sample / n]
                    .map(|i| (i as f32 + rng.random::<f32>()) / n as f32 - 0.5);
                let (ray_org, ray_dir) = camera.ray(i_pix, offset);
                let color = shade(&camera, &hair.cast_ray(&ray_org, &ray_dir));
                for (s, c) in sum.iter_mut().zip(&color) {
                    vec3::add_in_place(s, c);
                }
            }
            // box filter: all the samples in the pixel have the same weight
            sum.map(|s| vec3::scale(&s, 1. / (n * n) as f32))
        })
        .collect();
    println!("cast {} rays per pixel: {:.2?}", n * n, time.elapsed());

    for (i, name) in ["world", "screen"].iter().enumerate() {
        let path = format!("target/12_hair_raycast__{name}.png");
        let data: Vec<u8> = img
            .iter()
            .flat_map(|color| color[i])
            .map(|v| (v * 255.).round() as u8)
            .collect();
        image::save_buffer(&path, &data, w as u32, h as u32, image::ColorType::Rgb8)?;
        println!("saved {path}");
    }
    Ok(())
}
