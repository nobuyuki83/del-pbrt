//! Comparison with the CPU version. A CUDA device is necessary to run the tests

use del_cudarc::cu;
use del_pbrt_cpu::{camera::Camera, material::Material, pbrt_loader, shape::ShapeEntity};
use del_pbrt_cuda::del_cudarc;
use del_pbrt_cuda::path_tracer::{first_hit, render, sobol_numbers, Integrator, Sampler};
use del_pbrt_cuda::scene::Scene;

fn load() -> (cu::CUstream, Scene, Camera, Vec<ShapeEntity>, Vec<Material>) {
    del_cudarc::init_cuda_and_make_context(0).unwrap();
    let stream = del_cudarc::create_stream_in_current_context().unwrap();
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../asset/cornell-box/scene-v4.pbrt"
    );
    let scene = del_pbrt_cpu::pbrt4_parser::Scene::from_file(path).unwrap();
    let camera = pbrt_loader::load_camera(&scene);
    let shapes = pbrt_loader::load_shapes(&scene);
    let materials = pbrt_loader::load_materials(&scene, path);
    let lights = pbrt_loader::load_area_lights(&scene);
    let scene = Scene::new(&shapes, &materials, &lights).unwrap();
    (stream, scene, camera, shapes, materials)
}

#[test]
fn test_first_hit_agrees_with_cpu() {
    let (stream, scene, camera, shapes, materials) = load();
    let (pix2depth, pix2reflectance) = first_hit(stream, &scene, &camera).unwrap();
    let pix2depth = pix2depth.copy_to_host().unwrap();
    let pix2reflectance = pix2reflectance.copy_to_host().unwrap();
    let cast_ray_cpu = |i_pix: usize, offset: [f32; 2]| {
        let (ray_org, ray_dir) = camera.ray(i_pix, offset);
        del_pbrt_cpu::shape::intersection_ray_against_shape_entities(&ray_org, &ray_dir, &shapes)
    };
    // The ray through an edge can hit either side of it (or even neither of them) by the rounding
    // error. The edge between the ceiling and the left wall is exactly on the pixel centers.
    let is_on_edge = |i_pix: usize| {
        let i_shape = |offset| cast_ray_cpu(i_pix, offset).map(|(_, i_shape, _)| i_shape);
        let d = 0.01;
        let i_shapes = [[-d, -d], [d, -d], [-d, d], [d, d]].map(i_shape);
        i_shapes.iter().any(|i| *i != i_shapes[0])
    };
    let (mut num_hit, mut num_edge) = (0, 0);
    let num_pix = pix2depth.len();
    for i_pix in (0..num_pix).step_by(7) {
        let hit = cast_ray_cpu(i_pix, [0f32; 2]);
        let (depth, reflectance) = match hit {
            Some((t, i_shape, _)) => {
                num_hit += 1;
                let Material::Diffuse(mat) = &materials[shapes[i_shape].material_index.unwrap()]
                else {
                    panic!()
                };
                (t, mat.reflectance)
            }
            None => (0f32, [0f32; 3]),
        };
        if (depth - pix2depth[i_pix]).abs() > 1.0e-4 * depth
            || reflectance != pix2reflectance[i_pix * 3..i_pix * 3 + 3]
        {
            assert!(is_on_edge(i_pix), "{i_pix} {depth} {}", pix2depth[i_pix]);
            num_edge += 1;
        }
    }
    assert!(num_hit > num_pix / 7 / 2);
    assert!(num_edge * 1000 < num_hit, "{num_edge} {num_hit}");
}

#[test]
fn test_sobol_numbers_agree_with_cpu() {
    use del_pbrt_cpu::sobol::{PathRng, SobolRng};
    use rand::RngExt;
    del_cudarc::init_cuda_and_make_context(0).unwrap();
    let stream = del_cudarc::create_stream_in_current_context().unwrap();
    let (num_sample, num_vertex, num_dim) = (300, 5, 7);
    for seed in [0, 1, 1_000_000] {
        let numbers = sobol_numbers(stream, seed, num_sample, num_vertex, num_dim).unwrap();
        let mut rng = SobolRng::new(seed as u64);
        let mut expected = vec![];
        for i_sample in 0..num_sample {
            rng.start_sample(i_sample as u32);
            expected.extend((0..num_dim).map(|_| rng.random::<f32>()));
            for i_vertex in 0..num_vertex {
                rng.start_vertex(i_vertex);
                expected.extend((0..num_dim).map(|_| rng.random::<f32>()));
            }
        }
        assert_eq!(numbers, expected);
    }
}

/// The three integrators converge to the same image with both of the samplers, which is the one of another renderer
#[test]
fn test_integrators_converge_to_reference() {
    let (stream, scene, camera, _, _) = load();
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../asset/cornell-box/TungstenRender.exr"
    );
    let img_gt = image::open(path).unwrap().to_rgb32f().to_vec();
    let mean = |img: &[f32]| img.iter().map(|&v| v as f64).sum::<f64>() / img.len() as f64;
    // a pixel has large noise in the path tracing, but the mean of the image does not
    for (integrator, max_mse) in [
        (Integrator::PathTracing, 1.0e-2),
        (Integrator::NextEventEstimation, 5.0e-4),
        (Integrator::Mis, 5.0e-4),
    ] {
        let mses = [Sampler::Independent, Sampler::Sobol].map(|sampler| {
            let img = render(stream, &scene, &camera, integrator, sampler, 256, 65).unwrap();
            assert!(img.iter().all(|v| v.is_finite() && *v >= 0.));
            let mse = del_canvas::rmse_error(&img_gt, &img);
            let ratio = mean(&img) / mean(&img_gt);
            println!("{integrator:?} {sampler:?} mse: {mse}, ratio of the mean: {ratio}");
            assert!(mse < max_mse, "{integrator:?} {sampler:?} {mse}");
            assert!(
                (ratio - 1.).abs() < 5.0e-3,
                "{integrator:?} {sampler:?} {ratio}"
            );
            mse
        });
        assert!(mses[1] < mses[0], "{integrator:?} {mses:?}");
    }
}
