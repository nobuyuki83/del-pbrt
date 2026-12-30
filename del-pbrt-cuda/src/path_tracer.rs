use crate::camera::CameraView;
use crate::scene::Scene;
use del_cudarc::{cu, Builder, CuVec, CuVecMut, LaunchConfig};
use del_pbrt_cpu::camera::Camera;

/// A kernel must finish in about two seconds on the GPU connected to a display on Windows
/// (Timeout Detection and Recovery), so the samples are divided into several launches.
const NUM_SAMPLE_PER_LAUNCH: usize = 8;

/// The way to find the direct light. The same values as `Integrator` in "path_tracer.cu"
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Integrator {
    /// sample only the material (`del_pbrt_cpu::integrator::radiance_pt`)
    PathTracing = 0,
    /// sample the light (`del_pbrt_cpu::integrator::radiance_nee`)
    NextEventEstimation = 1,
    /// sample both of them (`del_pbrt_cpu::integrator::radiance_mis`)
    Mis = 2,
}

/// The way to generate the numbers for the sampling. The same values as `Sampler` in "path_tracer.cu"
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Sampler {
    /// independent random numbers
    Independent = 0,
    /// quasi-Monte Carlo, the same numbers as `del_pbrt_cpu::sobol::SobolRng`.
    /// The number of samples had better be a power of two
    Sobol = 1,
}

/// add an argument passed by value. `val` must outlive the launch
fn arg_struct<T>(builder: &mut Builder, val: &T) {
    builder.arg_data(val as *const T as *const *mut std::ffi::c_void);
}

fn launch(
    stream: cu::CUstream,
    kernel: &'static str,
    num_pix: usize,
    set_args: impl FnOnce(&mut Builder),
) -> Result<(), String> {
    let func = crate::get_function("path_tracer", kernel)?;
    let cfg = LaunchConfig::from_num_thread_for_max_occupancy(num_pix as u32, func, 0, 0)?;
    let mut builder = Builder::new(stream);
    set_args(&mut builder);
    builder.launch_kernel(func, cfg)
}

/// # Return
/// RGB radiance of the pixels averaged over the samples
pub fn render(
    stream: cu::CUstream,
    scene: &Scene,
    camera: &Camera,
    integrator: Integrator,
    sampler: Sampler,
    num_sample: usize,
    max_depth: usize,
) -> Result<Vec<f32>, String> {
    let num_pix = camera.img_shape.0 * camera.img_shape.1;
    let pix2rgb = CuVecMut::<f32>::alloc_zeros(num_pix * 3, stream)?;
    let (scene, camera) = (scene.view(), CameraView::new(camera));
    for i_sample_begin in (0..num_sample).step_by(NUM_SAMPLE_PER_LAUNCH) {
        let i_sample_end = (i_sample_begin + NUM_SAMPLE_PER_LAUNCH).min(num_sample);
        launch(stream, "add_radiance", num_pix, |builder| {
            builder.arg_dptr(pix2rgb.dptr);
            builder.arg_u32(i_sample_begin as u32);
            builder.arg_u32(i_sample_end as u32);
            builder.arg_u32(max_depth as u32);
            builder.arg_u32(integrator as u32);
            builder.arg_u32(sampler as u32);
            arg_struct(builder, &camera);
            arg_struct(builder, &scene);
        })?;
    }
    let mut pix2rgb = pix2rgb.copy_to_host()?;
    let scale = 1. / num_sample as f32;
    pix2rgb.iter_mut().for_each(|v| *v *= scale);
    Ok(pix2rgb)
}

/// The numbers that `Sampler::Sobol` generates, to compare them with the CPU version
/// # Return
/// array of `[num_sample][1 + num_vertex][num_dim]`, where the first of the second axis is
/// the numbers for the camera, before the first vertex
pub fn sobol_numbers(
    stream: cu::CUstream,
    seed: u32,
    num_sample: usize,
    num_vertex: usize,
    num_dim: usize,
) -> Result<Vec<f32>, String> {
    let out = CuVecMut::<f32>::with_capacity(num_sample * (1 + num_vertex) * num_dim)?;
    launch(stream, "sobol_numbers", num_sample, |builder| {
        builder.arg_dptr(out.dptr);
        builder.arg_u32(num_sample as u32);
        builder.arg_u32(seed);
        builder.arg_u32(num_vertex as u32);
        builder.arg_u32(num_dim as u32);
    })?;
    out.copy_to_host()
}

/// Cast rays through the pixel centers
/// # Return
/// `(pix2depth, pix2reflectance)`, the values are zero if there is no hit
/// * `pix2depth` - the ray parameter `t` of the hit
pub fn first_hit(
    stream: cu::CUstream,
    scene: &Scene,
    camera: &Camera,
) -> Result<(CuVec<f32>, CuVec<f32>), String> {
    let num_pix = camera.img_shape.0 * camera.img_shape.1;
    let pix2depth = CuVecMut::<f32>::with_capacity(num_pix)?;
    let pix2reflectance = CuVecMut::<f32>::with_capacity(num_pix * 3)?;
    let (scene, camera) = (scene.view(), CameraView::new(camera));
    launch(stream, "first_hit", num_pix, |builder| {
        builder.arg_dptr(pix2depth.dptr);
        builder.arg_dptr(pix2reflectance.dptr);
        arg_struct(builder, &camera);
        arg_struct(builder, &scene);
    })?;
    Ok((pix2depth.into(), pix2reflectance.into()))
}
