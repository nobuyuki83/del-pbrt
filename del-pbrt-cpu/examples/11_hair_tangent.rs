//! Rasterize the tangent directions of hair curves with Bresenham's line algorithm.
//!
//! Each cubic Bezier curve is split into short line segments, which are drawn as lines
//! of 1-pixel width with the depth test (the widths of the curves are ignored).
//! Spheres in the scene (e.g., the head) are drawn in gray and hide the hair behind them.
//!
//! The images are saved in `target/` as
//! * `11_hair_tangent__world.png`: unit tangent `t` in the world coordinates, as RGB = (t + 1) / 2
//! * `11_hair_tangent__screen.png`: orientation of the tangent on the screen (modulo 180 degrees)
//!   as hue. Red is horizontal, and cyan is vertical.
//!
//! usage: `cargo run --release --example 11_hair_tangent -- [path of .pbrt file]`

use del_geo_core::{bezier_cubic, mat4_col_major, vec3};
use del_pbrt_cpu::camera::Camera;
use del_pbrt_cpu::pbrt4_parser::types::Shape;

/// approximate length of the line segments in pixels
const SEGMENT_LENGTH: f32 = 4.;
const MAX_SEGMENT: usize = 64;
const Z_NEAR: f32 = 1.0e-3;

#[derive(Clone, Copy)]
enum Surface {
    Background,
    Occluder,
    Hair {
        /// unit tangent in the world coordinates
        tangent: [f32; 3],
        /// tangent on the screen, y-axis is pointing up (not normalized)
        tangent_screen: [f32; 2],
    },
}

struct Image {
    /// inverse of the depth, which is linear on the screen. zero at infinity
    pix2invz: Vec<f32>,
    pix2surface: Vec<Surface>,
}

/// point on a curve
struct Vertex {
    /// pixel coordinate, y-axis is pointing down
    pix: [f32; 2],
    inv_z: f32,
    tangent: [f32; 3],
}

/// inverse of `Camera::ray`
/// # Return
/// pixel coordinate and the inverse of the depth. `None` if the point is behind the camera
fn project(camera: &Camera, pos_world: &[f32; 3]) -> Option<([f32; 2], f32)> {
    let p = mat4_col_major::transform_homogeneous(&camera.transform_world2camlcl, pos_world)?.0;
    if p[2] < Z_NEAR {
        return None;
    }
    let (w, h) = (camera.img_shape.0 as f32, camera.img_shape.1 as f32);
    // the field of view is for the shorter side of the image
    let scale = w.min(h) * 0.5 / (camera.camera_fov * 0.5).to_radians().tan() / p[2];
    Some(([w * 0.5 + p[0] * scale, h * 0.5 - p[1] * scale], 1. / p[2]))
}

fn draw_curve(img: &mut Image, camera: &Camera, cps: &[[f32; 3]; 4]) {
    let (w, h) = (camera.img_shape.0 as i32, camera.img_shape.1 as i32);
    let mut cps_pix = [[0f32; 2]; 4];
    for (cp, pix) in cps.iter().zip(cps_pix.iter_mut()) {
        // skip the curve if a part of it is behind the camera
        let Some((p, _)) = project(camera, cp) else {
            return;
        };
        *pix = p;
    }
    // a Bezier curve is inside the convex hull of its control points
    let is_outside = |i: usize, size: i32| {
        cps_pix.iter().all(|p| p[i] < 0.) || cps_pix.iter().all(|p| p[i] >= size as f32)
    };
    if is_outside(0, w) || is_outside(1, h) {
        return;
    }
    let len: f32 = cps_pix
        .windows(2)
        .map(|p| (p[1][0] - p[0][0]).hypot(p[1][1] - p[0][1]))
        .sum();
    let num_segment = ((len / SEGMENT_LENGTH).ceil() as usize).clamp(1, MAX_SEGMENT);
    let vertex = |i: usize| -> Option<Vertex> {
        let t = i as f32 / num_segment as f32;
        let [p0, p1, p2, p3] = cps;
        let pos = bezier_cubic::eval(p0, p1, p2, p3, t);
        let deriv = bezier_cubic::eval_derivative(p0, p1, p2, p3, t);
        let (pix, inv_z) = project(camera, &pos)?;
        let norm = vec3::norm(&deriv);
        // the derivative vanishes if control points coincide. use the chord instead
        let tangent = if norm > 1.0e-10 {
            vec3::scale(&deriv, 1. / norm)
        } else {
            let chord = vec3::sub(&cps[3], &cps[0]);
            let norm = vec3::norm(&chord);
            if norm <= 1.0e-10 {
                return None;
            }
            vec3::scale(&chord, 1. / norm)
        };
        Some(Vertex {
            pix,
            inv_z,
            tangent,
        })
    };
    let mut v0 = vertex(0);
    for i_segment in 0..num_segment {
        let v1 = vertex(i_segment + 1);
        if let (Some(v0), Some(v1)) = (&v0, &v1) {
            draw_segment(img, camera.img_shape.0, v0, v1);
        }
        v0 = v1;
    }
}

fn draw_segment(img: &mut Image, width: usize, v0: &Vertex, v1: &Vertex) {
    let tangent_screen = [v1.pix[0] - v0.pix[0], v0.pix[1] - v1.pix[1]];
    del_canvas::rasterize::line2::draw_bresenham_with_depth(
        &mut img.pix2invz,
        width,
        &v0.pix,
        v0.inv_z,
        &v1.pix,
        v1.inv_z,
        |i_pix, ratio| {
            let tangent = vec3::add(
                &vec3::scale(&v0.tangent, 1. - ratio),
                &vec3::scale(&v1.tangent, ratio),
            );
            img.pix2surface[i_pix] = Surface::Hair {
                tangent: vec3::normalize(&tangent),
                tangent_screen,
            };
        },
    );
}

fn draw_sphere(img: &mut Image, camera: &Camera, radius: f32, transform_objlcl2world: &[f32; 16]) {
    let world2objlcl = mat4_col_major::try_inverse(transform_objlcl2world).unwrap();
    for i_pix in 0..img.pix2invz.len() {
        let (org, dir) = camera.ray(i_pix, [0., 0.]);
        let org_lcl = mat4_col_major::transform_homogeneous(&world2objlcl, &org)
            .unwrap()
            .0;
        let dir_lcl = mat4_col_major::transform_direction(&world2objlcl, &dir);
        let Some(t) = del_geo_core::sphere::intersection_ray(radius, &[0.; 3], &org_lcl, &dir_lcl)
        else {
            continue;
        };
        let pos = vec3::add(&org, &vec3::scale(&dir, t));
        let Some((_, inv_z)) = project(camera, &pos) else {
            continue;
        };
        if inv_z > img.pix2invz[i_pix] {
            img.pix2invz[i_pix] = inv_z;
            img.pix2surface[i_pix] = Surface::Occluder;
        }
    }
}

/// `hue` is in [0, 1]
fn hue_to_rgb(hue: f32) -> [f32; 3] {
    [0., 4., 2.].map(|offset| (((hue * 6. + offset) % 6. - 3.).abs() - 1.).clamp(0., 1.))
}

fn save(
    path: &str,
    pix2surface: &[Surface],
    (w, h): (usize, usize),
    hair_to_rgb: impl Fn([f32; 3], [f32; 2]) -> [f32; 3],
) -> anyhow::Result<()> {
    let data: Vec<u8> = pix2surface
        .iter()
        .flat_map(|surface| match *surface {
            Surface::Background => [0.; 3],
            Surface::Occluder => [0.2; 3],
            Surface::Hair {
                tangent,
                tangent_screen,
            } => hair_to_rgb(tangent, tangent_screen),
        })
        .map(|v| (v * 255.).round() as u8)
        .collect();
    image::save_buffer(path, &data, w as u32, h as u32, image::ColorType::Rgb8)?;
    println!("saved {path}");
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "asset/hair/hair-eumel-0.3.pbrt".to_string());
    let time = std::time::Instant::now();
    let scene = del_pbrt_cpu::pbrt4_parser::Scene::from_file(&path)?;
    let camera = del_pbrt_cpu::pbrt_loader::load_camera(&scene);
    println!("load {} shapes: {:.2?}", scene.shapes.len(), time.elapsed());

    let time = std::time::Instant::now();
    let num_pix = camera.img_shape.0 * camera.img_shape.1;
    let mut img = Image {
        pix2invz: vec![0.; num_pix],
        pix2surface: vec![Surface::Background; num_pix],
    };
    let mut num_curve = 0;
    for shape in &scene.shapes {
        let transform = shape.transform.to_cols_array();
        match &shape.params {
            Shape::Sphere { radius, .. } => draw_sphere(&mut img, &camera, *radius, &transform),
            Shape::Curve {
                basis,
                degree,
                positions,
                ..
            } => {
                anyhow::ensure!(
                    basis == "bezier" && *degree == 3,
                    "only cubic Bezier curves are supported: {basis}, degree {degree}"
                );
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
                for cps in cps.windows(4).step_by(3) {
                    draw_curve(&mut img, &camera, cps.try_into().unwrap());
                    num_curve += 1;
                }
            }
            _ => println!("skip a shape other than curve and sphere"),
        }
    }
    println!("rasterize {num_curve} curves: {:.2?}", time.elapsed());

    save(
        "target/11_hair_tangent__world.png",
        &img.pix2surface,
        camera.img_shape,
        |tangent, _| tangent.map(|v| v * 0.5 + 0.5),
    )?;
    save(
        "target/11_hair_tangent__screen.png",
        &img.pix2surface,
        camera.img_shape,
        |_, [x, y]| hue_to_rgb((y.atan2(x) / std::f32::consts::PI).rem_euclid(1.)),
    )?;
    Ok(())
}
