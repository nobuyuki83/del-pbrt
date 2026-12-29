/// The argument of the kernels. The same memory layout as `Camera` in "camera.h"
#[repr(C)]
pub(crate) struct CameraView {
    transform_camlcl2world: [f32; 16],
    focal_dis: f32,
    img_w: u32,
    img_h: u32,
}

impl CameraView {
    pub(crate) fn new(camera: &del_pbrt_cpu::camera::Camera) -> Self {
        CameraView {
            transform_camlcl2world: camera.transform_camlcl2world,
            focal_dis: 0.5 / (camera.camera_fov / 2.0).to_radians().tan(),
            img_w: camera.img_shape.0 as u32,
            img_h: camera.img_shape.1 as u32,
        }
    }
}
