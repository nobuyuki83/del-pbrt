use num_traits::AsPrimitive;

/// perspective camera of a pbrt-v4 scene
pub struct Camera {
    pub camera_fov: f32,
    /// this transformation actually flip the scene in x direction.
    /// the camera is looking from -z to +z direction
    pub transform_world2camlcl: [f32; 16],
    /// inverse of `transform_world2camlcl'
    pub transform_camlcl2world: [f32; 16],
    pub img_shape: (usize, usize),
}

impl Camera {
    /// # Return
    /// `(ray_org: [f32;3], ray_dir [f32;3])`
    /// ray_org: camera focus point
    /// ray_dir: ray direction (not normalized)
    pub fn ray(&self, i_pix: usize, offset: [f32; 2]) -> ([f32; 3], [f32; 3]) {
        cast_ray_plus_z(
            (i_pix % self.img_shape.0, i_pix / self.img_shape.0),
            offset.into(),
            self.img_shape,
            self.camera_fov,
            self.transform_camlcl2world,
        )
    }
}

/// the camera of smallpt (<https://www.kevinbeason.com/smallpt/>)
pub struct SmallptCamera<T> {
    pub w: usize,
    pub h: usize,
    o: [T; 3],
    d: [T; 3],
    cx: [T; 3],
    cy: [T; 3],
}

impl<T> SmallptCamera<T>
where
    T: num_traits::Float + 'static + Copy,
    f64: AsPrimitive<T>,
    usize: AsPrimitive<T>,
{
    pub fn new(w: usize, h: usize, o: [T; 3], d: [T; 3]) -> Self {
        use del_geo_core::vec3::Vec3;
        let d = d.normalize();
        let cx = [w.as_() * 0.5135.as_() / h.as_(), T::zero(), T::zero()];
        let cy = cx.cross(&d).normalize().scale(0.5135.as_());
        SmallptCamera { w, h, o, d, cx, cy }
    }

    pub fn ray(&self, x0: T, y0: T) -> ([T; 3], [T; 3]) {
        use del_geo_core::vec3::Vec3;
        let d = del_geo_core::vec3::add_three(
            &self.cx.scale(x0 / self.w.as_() - 0.5.as_()),
            &self.cy.scale(y0 / self.h.as_() - 0.5.as_()),
            &self.d,
        );
        (self.o.add(&d.scale(140.as_())), d.normalize())
    }
}

/// the ray start from the front plane and ends on the back plane
pub fn ray3_homogeneous(
    pix_coord: (usize, usize),
    image_size: (usize, usize),
    transform_ndc_to_world: &[f32; 16],
) -> ([f32; 3], [f32; 3]) {
    let x0 = 2. * (pix_coord.0 as f32 + 0.5f32) / (image_size.0 as f32) - 1.;
    let y0 = 1. - 2. * (pix_coord.1 as f32 + 0.5f32) / (image_size.1 as f32);
    let p0 =
        del_geo_core::mat4_col_major::transform_homogeneous(transform_ndc_to_world, &[x0, y0, 1.])
            .unwrap()
            .0;
    let p1 =
        del_geo_core::mat4_col_major::transform_homogeneous(transform_ndc_to_world, &[x0, y0, -1.])
            .unwrap()
            .0;
    let ray_org = p0;
    let ray_dir = del_geo_core::vec3::sub(&p1, &p0);
    (ray_org, ray_dir)
}
pub fn cast_ray_plus_z(
    (ix, iy): (usize, usize),
    (dx, dy): (f32, f32),
    img_shape: (usize, usize),
    fov: f32,
    transform_camlcl2world: [f32; 16],
) -> ([f32; 3], [f32; 3]) {
    assert!(ix < img_shape.0 && iy < img_shape.1);
    let focal_dis = 0.5 / (fov / 2.0).to_radians().tan();
    let (screen_width, screen_height) = if img_shape.0 > img_shape.1 {
        (img_shape.0 as f32 / img_shape.1 as f32, 1f32)
    } else {
        (1f32, img_shape.1 as f32 / img_shape.0 as f32)
    };
    let x = ((ix as f32 + 0.5 + dx) / img_shape.0 as f32 - 0.5) * screen_width;
    let y = (0.5 - (iy as f32 + 0.5 + dy) / img_shape.1 as f32) * screen_height;
    let z = focal_dis;
    let mut dir = [x, y, z];
    let mut org = [0.0, 0.0, 0.0];
    use del_geo_core::mat4_col_major;
    dir = mat4_col_major::transform_direction(&transform_camlcl2world, &dir);
    org = mat4_col_major::transform_homogeneous(&transform_camlcl2world, &org)
        .unwrap()
        .0;
    (org, dir)
}
