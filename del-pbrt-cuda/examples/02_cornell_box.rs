//! CUDA version of the example with the same name in `del-pbrt-cpu`

use del_cudarc::cu;
use del_pbrt_cuda::del_cudarc;
use del_pbrt_cuda::path_tracer::{first_hit, render, Integrator, Sampler};
use del_pbrt_cuda::scene::Scene;

const PATH_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/..");

fn main() -> anyhow::Result<()> {
    let (_dev, _ctx) = del_cudarc::init_cuda_and_make_context(0).map_err(anyhow::Error::msg)?;
    let stream = del_cudarc::create_stream_in_current_context().map_err(anyhow::Error::msg)?;

    let path_scene = format!("{PATH_ROOT}/asset/cornell-box/scene-v4.pbrt");
    let (scene, camera) = {
        use del_pbrt_cpu::pbrt_loader;
        let scene = del_pbrt_cpu::pbrt4_parser::Scene::from_file(&path_scene)?;
        let camera = pbrt_loader::load_camera(&scene);
        let scene = Scene::new(
            &pbrt_loader::load_shapes(&scene),
            &pbrt_loader::load_materials(&scene, &path_scene),
            &pbrt_loader::load_area_lights(&scene),
        )
        .map_err(anyhow::Error::msg)?;
        (scene, camera)
    };
    let img_shape = camera.img_shape;
    let img_gt =
        image::open(format!("{PATH_ROOT}/asset/cornell-box/TungstenRender.exr"))?.to_rgb32f();
    assert_eq!(
        img_gt.dimensions(),
        (img_shape.0 as u32, img_shape.1 as u32)
    );
    let img_gt = img_gt.to_vec();

    let path_out = |name: &str| format!("{PATH_ROOT}/target/02_cornell_box_cuda_{name}.hdr");
    {
        let (pix2depth, pix2reflectance) =
            first_hit(stream, &scene, &camera).map_err(anyhow::Error::msg)?;
        let depth: Vec<f32> = pix2depth
            .copy_to_host()
            .map_err(anyhow::Error::msg)?
            .iter()
            .flat_map(|t| [t * 0.05; 3])
            .collect();
        del_canvas::write_hdr_file(path_out("depth"), img_shape, &depth)?;
        let reflectance = pix2reflectance.copy_to_host().map_err(anyhow::Error::msg)?;
        del_canvas::write_hdr_file(path_out("color"), img_shape, &reflectance)?;
    }

    use Integrator::{Mis, NextEventEstimation, PathTracing};
    for (title, name, integrator, max_depth) in [
        ("path tracer", "pt", PathTracing, 65),
        ("MIS sampling", "mis", Mis, 65),
        ("NEE tracer", "nee", NextEventEstimation, 65),
        ("light sampling", "ls", NextEventEstimation, 1),
        ("material sampling", "ms", PathTracing, 2),
    ] {
        println!("---------------------{title}---------------------");
        for (sampler, suffix) in [(Sampler::Independent, ""), (Sampler::Sobol, "_sobol")] {
            // the first three are the same as the CPU version
            for num_sample in [8, 16, 24, 256] {
                let time_start = std::time::Instant::now();
                let img_out = render(
                    stream, &scene, &camera, integrator, sampler, num_sample, max_depth,
                )
                .map_err(anyhow::Error::msg)?;
                let elapsed = time_start.elapsed();
                let path = path_out(&format!("{name}{suffix}_{num_sample}"));
                del_canvas::write_hdr_file(path, img_shape, &img_out)?;
                let path = path_out(&format!("{name}{suffix}_{num_sample}_error_map"));
                del_canvas::write_hdr_file_mse_rgb_error_map(path, img_shape, &img_gt, &img_out)?;
                let err = del_canvas::rmse_error(&img_gt, &img_out);
                println!("{sampler:?} num_sample: {num_sample}, mse: {err}, time: {elapsed:.2?}");
            }
        }
    }
    del_cudarc::cuda_check!(cu::cuStreamDestroy_v2(stream)).map_err(anyhow::Error::msg)?;
    Ok(())
}
