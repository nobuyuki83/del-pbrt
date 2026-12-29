pub struct AreaLight {
    pub spectrum_rgb: Option<[f32; 3]>,
    pub two_sided: bool,
}

pub fn sample_trimesh_light(
    tri2cumsumarea: &[f32],
    r2: [f32; 2],
    tri2vtx: &[[usize; 3]],
    vtx2xyz: &[[f32; 3]],
    vtx2nrm: &[[f32; 3]],
) -> ([f32; 3], [f32; 3]) {
    let point = del_msh_cpu::trimesh::sample_uniformly(tri2cumsumarea, r2[0], r2[1]);
    let light_pos = point.position(tri2vtx, vtx2xyz);
    let light_nrm =
        crate::shape::triangle_mesh_normal_at(tri2vtx, vtx2xyz, vtx2nrm, &light_pos, point.i_tri);
    let light_pos = del_geo_core::vec3::axpy(1.0e-3, &light_nrm, &light_pos);
    (light_pos, light_nrm)
}
