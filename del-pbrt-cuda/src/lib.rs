//! CUDA implementation of the path tracer in `del_pbrt_cpu`
//!
//! The scene is loaded with `del_pbrt_cpu` and copied to the device by [`scene::Scene`].
//! The argument `stream` of the functions is a stream in the current CUDA context.

pub use del_cudarc;

mod camera;
pub mod path_tracer;
pub mod scene;

include!(concat!(env!("OUT_DIR"), "/fatbins.rs"));

/// * `module` - name of the file in the `cuda` directory without the extension
fn get_function(
    module: &'static str,
    kernel: &'static str,
) -> Result<del_cudarc::cu::CUfunction, String> {
    let fatbin = FATBINS
        .iter()
        .find(|(name, _)| *name == module)
        .ok_or_else(|| format!("missing kernel file: {module}"))?
        .1;
    // the prefix avoids the collision with the other crates sharing the cache
    let key = match module {
        "path_tracer" => "del_pbrt::path_tracer",
        _ => return Err(format!("unknown module: {module}")),
    };
    del_cudarc::cache_func::get_function_cached(key, fatbin, kernel)
}
