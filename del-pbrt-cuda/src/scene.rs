use del_cudarc::{cu, CuVec};
use del_pbrt_cpu::accel::Bvh;
use del_pbrt_cpu::light::AreaLight;
use del_pbrt_cpu::material::Material;
use del_pbrt_cpu::shape::{ShapeEntity, ShapeType};

/// size of the stack for the BVH traversal. `Scene::STACK_SIZE` in "scene.h"
const MAX_BVH_DEPTH: usize = 64;

/// Scene on the device: triangles in the world coordinates with a BVH over all of them
pub struct Scene {
    tri2xyz: CuVec<[f32; 9]>,
    tri2material: CuVec<u32>,
    tri2light: CuVec<u32>,
    node2tri_btree: CuVec<[u32; 3]>,
    node2aabb: CuVec<[f32; 6]>,
    material2reflectance: CuVec<[f32; 3]>,
    light2radiance: CuVec<[f32; 3]>,
    light2twosided: CuVec<u32>,
    emitter2tri: CuVec<u32>,
    emitter2cumsumarea: CuVec<f32>,
}

/// The argument of the kernels. The same memory layout as `Scene` in "scene.h"
#[repr(C)]
pub(crate) struct SceneView {
    tri2xyz: cu::CUdeviceptr,
    tri2material: cu::CUdeviceptr,
    tri2light: cu::CUdeviceptr,
    node2tri_btree: cu::CUdeviceptr,
    node2aabb: cu::CUdeviceptr,
    material2reflectance: cu::CUdeviceptr,
    light2radiance: cu::CUdeviceptr,
    light2twosided: cu::CUdeviceptr,
    emitter2tri: cu::CUdeviceptr,
    emitter2cumsumarea: cu::CUdeviceptr,
    num_emitter: u32,
}

impl Scene {
    /// Copy the scene to the device.
    /// It is an error if there is a shape or a material that is not supported yet
    /// (only the triangle meshes and the diffuse materials are supported).
    pub fn new(
        shape_entities: &[ShapeEntity],
        materials: &[Material],
        area_lights: &[AreaLight],
    ) -> Result<Self, String> {
        let mut tri2xyz: Vec<[f32; 9]> = vec![];
        let mut tri2material: Vec<u32> = vec![];
        let mut tri2light: Vec<u32> = vec![];
        for (i_shape, se) in shape_entities.iter().enumerate() {
            let ShapeType::TriangleMesh {
                tri2vtx, vtx2xyz, ..
            } = &se.shape
            else {
                return Err(format!("shape {i_shape} is not a triangle mesh"));
            };
            let i_material = se
                .material_index
                .filter(|&i| i < materials.len())
                .ok_or_else(|| format!("shape {i_shape} does not have a material"))?;
            // a light without the spectrum does not emit
            let i_light = se
                .area_light_index
                .filter(|&i| area_lights[i].spectrum_rgb.is_some());
            let vtx2xyz = vtx2xyz
                .iter()
                .map(|p| {
                    del_geo_core::mat4_col_major::transform_homogeneous(
                        &se.transform_objlcl2world,
                        p,
                    )
                    .map(|(q, _)| q)
                    .ok_or_else(|| format!("shape {i_shape} has a singular transformation"))
                })
                .collect::<Result<Vec<[f32; 3]>, String>>()?;
            let m3 =
                del_geo_core::mat4_col_major::to_mat3_col_major_xyz(&se.transform_objlcl2world);
            let is_mirrored = del_geo_core::mat3_col_major::determinant(&m3) < 0.;
            for &[i0, i1, i2] in tri2vtx {
                // keep the front side of the triangle
                let (i1, i2) = if is_mirrored { (i2, i1) } else { (i1, i2) };
                let mut xyz = [0f32; 9];
                xyz[0..3].copy_from_slice(&vtx2xyz[i0]);
                xyz[3..6].copy_from_slice(&vtx2xyz[i1]);
                xyz[6..9].copy_from_slice(&vtx2xyz[i2]);
                tri2xyz.push(xyz);
                tri2material.push(i_material as u32);
                tri2light.push(i_light.map_or(u32::MAX, |i| i as u32));
            }
        }
        if tri2xyz.is_empty() {
            return Err("there is no triangle in the scene".to_string());
        }

        let tri2aabb: Vec<[f32; 6]> = tri2xyz
            .iter()
            .map(|p| {
                std::array::from_fn(|i| {
                    if i < 3 {
                        p[i].min(p[i + 3]).min(p[i + 6])
                    } else {
                        p[i - 3].max(p[i]).max(p[i + 3])
                    }
                })
            })
            .collect();
        let bvh = Bvh::from_aabbs(&tri2aabb);
        let depth = bvh_depth(&bvh.nodes);
        if depth > MAX_BVH_DEPTH {
            return Err(format!("the BVH is too deep: {depth}"));
        }
        // `usize::MAX` becomes `u32::MAX`
        let node2tri_btree: Vec<[u32; 3]> = bvh.nodes.iter().map(|n| n.map(|i| i as u32)).collect();

        let mut emitter2tri: Vec<u32> = vec![];
        let mut emitter2cumsumarea: Vec<f32> = vec![];
        let mut sum_area = 0f32;
        for (i_tri, p) in tri2xyz.iter().enumerate() {
            if tri2light[i_tri] == u32::MAX {
                continue;
            }
            let area = del_geo_core::tri3::area(
                &[p[0], p[1], p[2]],
                &[p[3], p[4], p[5]],
                &[p[6], p[7], p[8]],
            );
            if area > 0. {
                sum_area += area;
                emitter2tri.push(i_tri as u32);
                emitter2cumsumarea.push(sum_area);
            }
        }

        let material2reflectance = materials
            .iter()
            .enumerate()
            .map(|(i, mat)| match mat {
                Material::Diffuse(d) if d.reflectance_texture == usize::MAX => Ok(d.reflectance),
                // it is fine as long as it is not used
                _ if !tri2material.contains(&(i as u32)) => Ok([0f32; 3]),
                _ => Err(format!("material {i} is not supported: {mat:?}")),
            })
            .collect::<Result<Vec<[f32; 3]>, String>>()?;
        let light2radiance: Vec<[f32; 3]> = area_lights
            .iter()
            .map(|al| al.spectrum_rgb.unwrap_or([0f32; 3]))
            .collect();
        let light2twosided: Vec<u32> = area_lights.iter().map(|al| al.two_sided as u32).collect();

        Ok(Scene {
            tri2xyz: CuVec::from_slice(&tri2xyz)?,
            tri2material: CuVec::from_slice(&tri2material)?,
            tri2light: CuVec::from_slice(&tri2light)?,
            node2tri_btree: CuVec::from_slice(&node2tri_btree)?,
            node2aabb: CuVec::from_slice(&bvh.node2aabb)?,
            material2reflectance: CuVec::from_slice(&material2reflectance)?,
            light2radiance: CuVec::from_slice(&light2radiance)?,
            light2twosided: CuVec::from_slice(&light2twosided)?,
            emitter2tri: CuVec::from_slice(&emitter2tri)?,
            emitter2cumsumarea: CuVec::from_slice(&emitter2cumsumarea)?,
        })
    }

    pub(crate) fn view(&self) -> SceneView {
        SceneView {
            tri2xyz: self.tri2xyz.dptr,
            tri2material: self.tri2material.dptr,
            tri2light: self.tri2light.dptr,
            node2tri_btree: self.node2tri_btree.dptr,
            node2aabb: self.node2aabb.dptr,
            material2reflectance: self.material2reflectance.dptr,
            light2radiance: self.light2radiance.dptr,
            light2twosided: self.light2twosided.dptr,
            emitter2tri: self.emitter2tri.dptr,
            emitter2cumsumarea: self.emitter2cumsumarea.dptr,
            num_emitter: self.emitter2tri.n as u32,
        }
    }
}

/// the number of nodes in the longest path from the root to a leaf
fn bvh_depth(nodes: &[[usize; 3]]) -> usize {
    let mut max_depth = 0;
    let mut stack = vec![(0usize, 1usize)];
    while let Some((i_node, depth)) = stack.pop() {
        max_depth = max_depth.max(depth);
        let [_, left, right] = nodes[i_node];
        if right != usize::MAX {
            stack.push((left, depth + 1));
            stack.push((right, depth + 1));
        }
    }
    max_depth
}
