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

use del_geo_core::{mat4_col_major, vec3};
use del_pbrt_cpu::camera::Camera;
use del_pbrt_pbrt4_parser::types::Shape;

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

#[derive(Clone, Copy)]
struct Pixel {
    /// inverse of the depth, which is linear on the screen. zero at infinity
    inv_z: f32,
    surface: Surface,
}

/// point on a curve
struct Vertex {
    /// pixel coordinate, y-axis is pointing down
    pix: [f32; 2],
    inv_z: f32,
    tangent: [f32; 3],
}

/// visit the pixels on the line from `p0` to `p1` including both ends (Bresenham's algorithm).
/// `visit` takes the pixel and the ratio of the position between `p0` and `p1`
fn bresenham(p0: [i32; 2], p1: [i32; 2], mut visit: impl FnMut([i32; 2], f32)) {
    let dx = (p1[0] - p0[0]).abs();
    let dy = -(p1[1] - p0[1]).abs();
    let step_x = (p1[0] - p0[0]).signum();
    let step_y = (p1[1] - p0[1]).signum();
    let num_step = dx.max(-dy);
    let mut err = dx + dy;
    let [mut x, mut y] = p0;
    for i_step in 0..=num_step {
        visit([x, y], i_step as f32 / num_step.max(1) as f32);
        let err2 = 2 * err;
        if err2 >= dy {
            err += dy;
            x += step_x;
        }
        if err2 <= dx {
            err += dx;
            y += step_y;
        }
    }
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

/// # Return
/// position and derivative
fn eval_cubic_bezier(cps: &[[f32; 3]; 4], t: f32) -> ([f32; 3], [f32; 3]) {
    let s = 1. - t;
    let b = [s * s * s, 3. * s * s * t, 3. * s * t * t, t * t * t];
    let d = [
        -3. * s * s,
        3. * s * (s - 2. * t),
        3. * t * (2. * s - t),
        3. * t * t,
    ];
    let sum = |w: [f32; 4]| std::array::from_fn(|i| (0..4).map(|j| w[j] * cps[j][i]).sum());
    (sum(b), sum(d))
}

fn draw_curve(img: &mut [Pixel], camera: &Camera, cps: &[[f32; 3]; 4]) {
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
        let (pos, deriv) = eval_cubic_bezier(cps, i as f32 / num_segment as f32);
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
            draw_segment(img, (w, h), v0, v1);
        }
        v0 = v1;
    }
}

fn draw_segment(img: &mut [Pixel], (w, h): (i32, i32), v0: &Vertex, v1: &Vertex) {
    let tangent_screen = [v1.pix[0] - v0.pix[0], v0.pix[1] - v1.pix[1]];
    let to_int = |p: [f32; 2]| p.map(|v| v.floor() as i32);
    bresenham(to_int(v0.pix), to_int(v1.pix), |[x, y], ratio| {
        if x < 0 || x >= w || y < 0 || y >= h {
            return;
        }
        let inv_z = v0.inv_z + (v1.inv_z - v0.inv_z) * ratio;
        let pixel = &mut img[(y * w + x) as usize];
        if inv_z <= pixel.inv_z {
            return;
        }
        let tangent = vec3::add(
            &vec3::scale(&v0.tangent, 1. - ratio),
            &vec3::scale(&v1.tangent, ratio),
        );
        *pixel = Pixel {
            inv_z,
            surface: Surface::Hair {
                tangent: vec3::normalize(&tangent),
                tangent_screen,
            },
        };
    });
}

fn draw_sphere(
    img: &mut [Pixel],
    camera: &Camera,
    radius: f32,
    transform_objlcl2world: &[f32; 16],
) {
    let world2objlcl = mat4_col_major::try_inverse(transform_objlcl2world).unwrap();
    for (i_pix, pixel) in img.iter_mut().enumerate() {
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
        if inv_z > pixel.inv_z {
            *pixel = Pixel {
                inv_z,
                surface: Surface::Occluder,
            };
        }
    }
}

/// `hue` is in [0, 1]
fn hue_to_rgb(hue: f32) -> [f32; 3] {
    [0., 4., 2.].map(|offset| (((hue * 6. + offset) % 6. - 3.).abs() - 1.).clamp(0., 1.))
}

fn save(
    path: &str,
    img: &[Pixel],
    (w, h): (usize, usize),
    hair_to_rgb: impl Fn([f32; 3], [f32; 2]) -> [f32; 3],
) -> anyhow::Result<()> {
    let data: Vec<u8> = img
        .iter()
        .flat_map(|pixel| match pixel.surface {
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
    let scene = del_pbrt_pbrt4_parser::Scene::from_file(&path)?;
    let camera = del_pbrt_cpu::pbrt_loader::load_camera(&scene);
    println!("load {} shapes: {:.2?}", scene.shapes.len(), time.elapsed());

    let time = std::time::Instant::now();
    let background = Pixel {
        inv_z: 0.,
        surface: Surface::Background,
    };
    let mut img = vec![background; camera.img_shape.0 * camera.img_shape.1];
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
        &img,
        camera.img_shape,
        |tangent, _| tangent.map(|v| v * 0.5 + 0.5),
    )?;
    save(
        "target/11_hair_tangent__screen.png",
        &img,
        camera.img_shape,
        |_, [x, y]| hue_to_rgb((y.atan2(x) / std::f32::consts::PI).rem_euclid(1.)),
    )?;
    Ok(())
}
