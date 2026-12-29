//! Two-level BVH for the ray casting
//!
//! * [`Geometry`]: a shape in its object coordinates, with its own BVH (BLAS, bottom-level)
//! * [`Instance`]: a geometry placed in the world with a transformation, a material and a light
//! * [`Accel`]: the BVH over the instances (TLAS, top-level)
//!
//! Several instances can refer to the same geometry, which is the object instancing.
//! The pbrt loader currently makes one instance per geometry.

use del_geo_core::mat4_col_major;
use del_geo_core::vec3;

/// binary BVH in the format of `del_msh_cpu`.
/// A branch node is `[parent, left_child, right_child]`,
/// a leaf node is `[parent, element_index, usize::MAX]`.
pub struct Bvh {
    pub nodes: Vec<[usize; 3]>,
    pub node2aabb: Vec<[f32; 6]>,
}

impl Bvh {
    /// make a BVH whose leaves are the given AABBs
    pub fn from_aabbs(elem2aabb: &[[f32; 6]]) -> Self {
        if elem2aabb.is_empty() {
            return Bvh {
                nodes: vec![],
                node2aabb: vec![],
            };
        }
        let nodes = if elem2aabb.len() == 1 {
            vec![[usize::MAX, 0, usize::MAX]]
        } else {
            let elem2center: Vec<[f32; 3]> =
                elem2aabb.iter().map(del_geo_core::aabb3::center).collect();
            del_msh_cpu::bvhnodes_morton::from_vtx2xyz::<usize, 3>(&elem2center)
        };
        let mut node2aabb = vec![[0f32; 6]; nodes.len()];
        update_node2aabb(&mut node2aabb, 0, &nodes, elem2aabb);
        Bvh { nodes, node2aabb }
    }

    fn is_leaf(&self, i_node: usize) -> bool {
        self.nodes[i_node][2] == usize::MAX
    }

    /// the closest hit with `0 < t < t_max` for arbitrary elements
    /// * `intersect` - intersection between the ray and an element.
    ///   It takes the element index and the current upper limit of `t`, and returns
    ///   the ray parameter `t` with additional data. Hits outside the range are ignored.
    /// # Return
    /// `Some((t, i_elem, data))`
    pub fn first_hit<T, F>(
        &self,
        ray_org: &[f32; 3],
        ray_dir: &[f32; 3],
        t_max: f32,
        intersect: F,
    ) -> Option<(f32, usize, T)>
    where
        F: Fn(usize, f32) -> Option<(f32, T)>,
    {
        let mut hit = None;
        if !self.nodes.is_empty() && range_ray_aabb(ray_org, ray_dir, &self.node2aabb[0]).is_some()
        {
            self.first_hit_node(ray_org, ray_dir, 0, t_max, &intersect, &mut hit);
        }
        hit
    }

    fn first_hit_node<T, F>(
        &self,
        ray_org: &[f32; 3],
        ray_dir: &[f32; 3],
        i_node: usize,
        t_max: f32,
        intersect: &F,
        hit: &mut Option<(f32, usize, T)>,
    ) where
        F: Fn(usize, f32) -> Option<(f32, T)>,
    {
        if self.is_leaf(i_node) {
            let i_elem = self.nodes[i_node][1];
            let t_limit = hit.as_ref().map_or(t_max, |h| h.0);
            if let Some((t, data)) = intersect(i_elem, t_limit) {
                if t > 0. && t < t_limit {
                    *hit = Some((t, i_elem, data));
                }
            }
            return;
        }
        // visit the nearer child first, and skip a child farther than the current best hit
        let children = [self.nodes[i_node][1], self.nodes[i_node][2]];
        let ranges = children.map(|i| range_ray_aabb(ray_org, ray_dir, &self.node2aabb[i]));
        let order = match (ranges[0], ranges[1]) {
            (Some(r0), Some(r1)) if r1.0 < r0.0 => [1, 0],
            _ => [0, 1],
        };
        for k in order {
            let Some((t_enter, _t_exit)) = ranges[k] else {
                continue;
            };
            if t_enter < hit.as_ref().map_or(t_max, |h| h.0) {
                self.first_hit_node(ray_org, ray_dir, children[k], t_max, intersect, hit);
            }
        }
    }
}

fn update_node2aabb(
    node2aabb: &mut [[f32; 6]],
    i_node: usize,
    nodes: &[[usize; 3]],
    elem2aabb: &[[f32; 6]],
) {
    if nodes[i_node][2] == usize::MAX {
        node2aabb[i_node] = elem2aabb[nodes[i_node][1]];
        return;
    }
    let (i0, i1) = (nodes[i_node][1], nodes[i_node][2]);
    update_node2aabb(node2aabb, i0, nodes, elem2aabb);
    update_node2aabb(node2aabb, i1, nodes, elem2aabb);
    node2aabb[i_node] = del_geo_core::aabb3::from_two_aabbs(&node2aabb[i0], &node2aabb[i1]);
}

/// the range of the ray parameter `t` inside the AABB, if the ray hits it
fn range_ray_aabb(ray_org: &[f32; 3], ray_dir: &[f32; 3], aabb: &[f32; 6]) -> Option<(f32, f32)> {
    del_geo_core::aabb::intersections_against_ray::<f32, 3, 6>(aabb, ray_org, ray_dir)
}

/// a shape in its object coordinates
pub enum Geometry {
    TriangleMesh {
        tri2vtx: Vec<[usize; 3]>,
        vtx2xyz: Vec<[f32; 3]>,
        vtx2nrm: Vec<[f32; 3]>,
        /// cumulative sum of the triangle areas, used to sample a point on a light
        tri2cumsumarea: Option<Vec<f32>>,
        /// the BVH over the triangles (BLAS)
        blas: Bvh,
    },
    Sphere {
        radius: f32,
    },
}

impl Geometry {
    /// * `vtx2nrm` - vertex normals (can be empty). As in pbrt-v4, the front side of a triangle
    ///   (e.g., the side a one-sided light emits to) follows the vertex normals if they are given,
    ///   so the triangles facing the opposite side of their vertex normals are flipped.
    /// * `is_light` - compute the cumulative sum of the triangle areas for the light sampling
    pub fn new_triangle_mesh(
        mut tri2vtx: Vec<[usize; 3]>,
        vtx2xyz: Vec<[f32; 3]>,
        vtx2nrm: Vec<[f32; 3]>,
        is_light: bool,
    ) -> Self {
        assert!(!tri2vtx.is_empty());
        if vtx2nrm.len() == vtx2xyz.len() {
            for tri in tri2vtx.iter_mut() {
                let face_nrm = del_msh_cpu::trimesh3::to_tri3(&[*tri], &vtx2xyz, 0).normal();
                let vtx_nrm = vec3::add_three(&vtx2nrm[tri[0]], &vtx2nrm[tri[1]], &vtx2nrm[tri[2]]);
                if vec3::dot(&face_nrm, &vtx_nrm) < 0. {
                    tri.swap(1, 2);
                }
            }
        }
        let tri2cumsumarea = if is_light {
            Some(del_msh_cpu::trimesh::tri2cumsumarea(
                &tri2vtx,
                vtx2xyz.as_flattened(),
                3,
            ))
        } else {
            None
        };
        let nodes = if tri2vtx.len() == 1 {
            vec![[usize::MAX, 0, usize::MAX]]
        } else {
            del_msh_cpu::bvhnodes_morton::from_triangle_mesh(&tri2vtx, &vtx2xyz)
        };
        let node2aabb = del_msh_cpu::bvhnode2aabb3::from_uniform_mesh_with_bvh(
            0, &nodes, &tri2vtx, &vtx2xyz, None,
        );
        Geometry::TriangleMesh {
            tri2vtx,
            vtx2xyz,
            vtx2nrm,
            tri2cumsumarea,
            blas: Bvh { nodes, node2aabb },
        }
    }

    pub fn aabb(&self) -> [f32; 6] {
        match self {
            Geometry::TriangleMesh { blas, .. } => blas.node2aabb[0],
            Geometry::Sphere { radius } => [-radius, -radius, -radius, *radius, *radius, *radius],
        }
    }

    /// the closest hit with `0 < t < t_max` (in the object coordinates)
    /// # Return
    /// `Some((t, i_elem))`
    pub fn intersection_ray(
        &self,
        ray_org: &[f32; 3],
        ray_dir: &[f32; 3],
        t_max: f32,
    ) -> Option<(f32, usize)> {
        match self {
            Geometry::TriangleMesh {
                tri2vtx,
                vtx2xyz,
                blas,
                ..
            } => {
                let (t, point) = del_msh_cpu::trimesh3_intersection_ray::first_intersection_ray(
                    ray_org,
                    ray_dir,
                    &del_msh_cpu::trimesh3_intersection_ray::TriMesh3WithBvhRef {
                        tri2vtx,
                        vtx2xyz,
                        node2tri_btree: &blas.nodes,
                        node2aabb: &blas.node2aabb,
                    },
                    0,
                    t_max,
                )?;
                (t > 0. && t < t_max).then_some((t, point.i_tri))
            }
            Geometry::Sphere { radius } => {
                let t =
                    del_geo_core::sphere::intersection_ray(*radius, &[0f32; 3], ray_org, ray_dir)?;
                (t > 0. && t < t_max).then_some((t, 0))
            }
        }
    }

    /// geometric normal (not normalized) at `pos` on the element `i_elem` in the object coordinates
    pub fn normal_at(&self, pos: &[f32; 3], i_elem: usize) -> [f32; 3] {
        match self {
            Geometry::TriangleMesh {
                tri2vtx, vtx2xyz, ..
            } => del_msh_cpu::trimesh3::to_tri3(tri2vtx, vtx2xyz, i_elem).normal(),
            Geometry::Sphere { .. } => *pos,
        }
    }

    /// sample a point uniformly on the surface (in the object coordinates)
    /// # Return
    /// `(pos, unit_normal, pdf)` where `pdf` is the density per area
    pub fn sample_uniform(&self, rnd: &[f32; 2]) -> ([f32; 3], [f32; 3], f32) {
        match self {
            Geometry::TriangleMesh {
                tri2vtx,
                vtx2xyz,
                tri2cumsumarea,
                ..
            } => {
                let tri2cumsum = tri2cumsumarea
                    .as_ref()
                    .expect("the area is computed only for lights");
                let point = del_msh_cpu::trimesh::sample_uniformly(tri2cumsum, rnd[0], rnd[1]);
                let tri = del_msh_cpu::trimesh3::to_tri3(tri2vtx, vtx2xyz, point.i_tri);
                let pos = point.position(tri2vtx, vtx2xyz);
                (pos, tri.unit_normal(), 1.0 / tri2cumsum.last().unwrap())
            }
            Geometry::Sphere { radius } => {
                let nrm = del_geo_core::sphere::sample_surface_uniform(rnd);
                let pos = vec3::scale(&nrm, *radius);
                (pos, nrm, 1. / del_geo_core::sphere::area(*radius))
            }
        }
    }

    /// surface area (only for lights if it is a triangle mesh)
    pub fn area(&self) -> f32 {
        match self {
            Geometry::TriangleMesh { tri2cumsumarea, .. } => *tri2cumsumarea
                .as_ref()
                .expect("the area is computed only for lights")
                .last()
                .unwrap(),
            Geometry::Sphere { radius } => del_geo_core::sphere::area(*radius),
        }
    }
}

/// a geometry placed in the world
pub struct Instance {
    pub i_geometry: usize,
    pub transform_objlcl2world: [f32; 16],
    pub transform_world2objlcl: [f32; 16],
    pub material_index: Option<usize>,
    pub area_light_index: Option<usize>,
    /// AABB in the world coordinates
    pub aabb_world: [f32; 6],
}

impl Instance {
    pub fn new(
        geometries: &[Geometry],
        i_geometry: usize,
        transform_objlcl2world: [f32; 16],
        material_index: Option<usize>,
        area_light_index: Option<usize>,
    ) -> Self {
        let transform_world2objlcl = mat4_col_major::try_inverse(&transform_objlcl2world)
            .expect("the transformation is not invertible");
        // AABB of the eight transformed corners, slightly enlarged for flat shapes
        let aabb = geometries[i_geometry].aabb();
        let mut aabb_world = [f32::MAX, f32::MAX, f32::MAX, f32::MIN, f32::MIN, f32::MIN];
        for i_corner in 0..8 {
            let p = [
                aabb[(i_corner & 1) * 3],
                aabb[((i_corner >> 1) & 1) * 3 + 1],
                aabb[((i_corner >> 2) & 1) * 3 + 2],
            ];
            let q = mat4_col_major::transform_homogeneous(&transform_objlcl2world, &p)
                .unwrap()
                .0;
            for i in 0..3 {
                aabb_world[i] = aabb_world[i].min(q[i]);
                aabb_world[i + 3] = aabb_world[i + 3].max(q[i]);
            }
        }
        let eps =
            1.0e-5 * (1. + (0..3).fold(0f32, |m, i| m.max(aabb_world[i + 3] - aabb_world[i])));
        for i in 0..3 {
            aabb_world[i] -= eps;
            aabb_world[i + 3] += eps;
        }
        Instance {
            i_geometry,
            transform_objlcl2world,
            transform_world2objlcl,
            material_index,
            area_light_index,
            aabb_world,
        }
    }

    /// the scale of the area by the transformation. Only a similarity transformation is supported.
    fn area_scale(&self) -> f32 {
        let m3 = mat4_col_major::to_mat3_col_major_xyz(&self.transform_objlcl2world);
        let det = del_geo_core::mat3_col_major::determinant(&m3);
        det.abs().powf(2. / 3.)
    }
}

/// the closest intersection of a ray
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    /// ray parameter: the hit position is `ray_org + t * ray_dir`
    pub t: f32,
    pub i_instance: usize,
    /// index of the element (triangle) in the geometry
    pub i_elem: usize,
}

/// geometries, instances and the BVH over the instances (TLAS)
pub struct Accel {
    pub geometries: Vec<Geometry>,
    pub instances: Vec<Instance>,
    pub tlas: Bvh,
}

impl Accel {
    pub fn new(geometries: Vec<Geometry>, instances: Vec<Instance>) -> Self {
        let instance2aabb: Vec<[f32; 6]> = instances.iter().map(|ins| ins.aabb_world).collect();
        let tlas = Bvh::from_aabbs(&instance2aabb);
        Accel {
            geometries,
            instances,
            tlas,
        }
    }

    /// the closest hit with `0 < t < t_max` of the instance `i_instance`
    fn intersection_ray_instance(
        &self,
        ray_org: &[f32; 3],
        ray_dir: &[f32; 3],
        i_instance: usize,
        t_max: f32,
    ) -> Option<(f32, usize)> {
        let ins = &self.instances[i_instance];
        // `t` is unchanged by the affine transformation as the direction is not normalized
        let org = mat4_col_major::transform_homogeneous(&ins.transform_world2objlcl, ray_org)
            .unwrap()
            .0;
        let dir = mat4_col_major::transform_direction(&ins.transform_world2objlcl, ray_dir);
        self.geometries[ins.i_geometry].intersection_ray(&org, &dir, t_max)
    }

    /// test the instance `i_instance` and update `hit` if it is closer.
    /// Among the hits at the same `t` (e.g., coplanar surfaces), the smallest `i_instance` is chosen,
    /// so that the result does not depend on the order of the search.
    fn update_hit(
        &self,
        ray_org: &[f32; 3],
        ray_dir: &[f32; 3],
        i_instance: usize,
        t_max: f32,
        hit: &mut Option<Hit>,
    ) {
        let t_limit = hit.map_or(t_max, |h| h.t);
        // `next_up` to find also the hit at the same `t` as the current one
        let Some((t, i_elem)) =
            self.intersection_ray_instance(ray_org, ray_dir, i_instance, t_limit.next_up())
        else {
            return;
        };
        let is_closer = match hit {
            None => t < t_max,
            Some(h) => t < h.t || (t == h.t && i_instance < h.i_instance),
        };
        if is_closer {
            *hit = Some(Hit {
                t,
                i_instance,
                i_elem,
            });
        }
    }

    /// the closest hit with `0 < t < t_max` using the TLAS
    pub fn first_hit(&self, ray_org: &[f32; 3], ray_dir: &[f32; 3], t_max: f32) -> Option<Hit> {
        if self.tlas.nodes.is_empty() {
            return None;
        }
        let mut hit: Option<Hit> = None;
        self.first_hit_node(ray_org, ray_dir, 0, t_max, &mut hit);
        hit
    }

    fn first_hit_node(
        &self,
        ray_org: &[f32; 3],
        ray_dir: &[f32; 3],
        i_node: usize,
        t_max: f32,
        hit: &mut Option<Hit>,
    ) {
        let tlas = &self.tlas;
        if tlas.is_leaf(i_node) {
            let i_instance = tlas.nodes[i_node][1];
            self.update_hit(ray_org, ray_dir, i_instance, t_max, hit);
            return;
        }
        // visit the nearer child first, and skip a child farther than the current best hit
        let children = [tlas.nodes[i_node][1], tlas.nodes[i_node][2]];
        let ranges = children.map(|i| range_ray_aabb(ray_org, ray_dir, &tlas.node2aabb[i]));
        let order = match (ranges[0], ranges[1]) {
            (Some(r0), Some(r1)) if r1.0 < r0.0 => [1, 0],
            _ => [0, 1],
        };
        for k in order {
            let Some((t_enter, _t_exit)) = ranges[k] else {
                continue;
            };
            // `<=` to visit also the instances at the same `t` as the current hit
            if t_enter <= hit.map_or(t_max, |h| h.t) {
                self.first_hit_node(ray_org, ray_dir, children[k], t_max, hit);
            }
        }
    }

    /// the closest hit with `0 < t < t_max` by testing all the instances one by one (without TLAS).
    /// For the comparison with [`Accel::first_hit`].
    pub fn first_hit_linear(
        &self,
        ray_org: &[f32; 3],
        ray_dir: &[f32; 3],
        t_max: f32,
    ) -> Option<Hit> {
        let mut hit: Option<Hit> = None;
        for i_instance in 0..self.instances.len() {
            self.update_hit(ray_org, ray_dir, i_instance, t_max, &mut hit);
        }
        hit
    }

    /// unit normal in the world coordinates at the hit position `pos_world`
    pub fn normal_at(&self, hit: &Hit, pos_world: &[f32; 3]) -> [f32; 3] {
        let ins = &self.instances[hit.i_instance];
        let pos = mat4_col_major::transform_homogeneous(&ins.transform_world2objlcl, pos_world)
            .unwrap()
            .0;
        let nrm = self.geometries[ins.i_geometry].normal_at(&pos, hit.i_elem);
        // normals are transformed by the inverse transpose
        let m = mat4_col_major::to_mat3_col_major_xyz(&ins.transform_world2objlcl);
        let m_t = del_geo_core::mat3_col_major::transpose(&m);
        vec3::normalize(&del_geo_core::mat3_col_major::mult_vec(&m_t, &nrm))
    }

    /// sample a point uniformly on the instance `i_instance`
    /// # Return
    /// `(pos, unit_normal, pdf)` in the world coordinates, `pdf` is the density per area
    pub fn sample_uniform(&self, i_instance: usize, rnd: &[f32; 2]) -> ([f32; 3], [f32; 3], f32) {
        let ins = &self.instances[i_instance];
        let (pos, nrm, pdf) = self.geometries[ins.i_geometry].sample_uniform(rnd);
        let pos = mat4_col_major::transform_homogeneous(&ins.transform_objlcl2world, &pos)
            .unwrap()
            .0;
        let m = mat4_col_major::to_mat3_col_major_xyz(&ins.transform_world2objlcl);
        let m_t = del_geo_core::mat3_col_major::transpose(&m);
        let nrm = vec3::normalize(&del_geo_core::mat3_col_major::mult_vec(&m_t, &nrm));
        (pos, nrm, pdf / ins.area_scale())
    }

    /// surface area of the instance `i_instance` in the world coordinates
    pub fn area(&self, i_instance: usize) -> f32 {
        let ins = &self.instances[i_instance];
        self.geometries[ins.i_geometry].area() * ins.area_scale()
    }

    /// whether the segment from `pos0` to `pos1` is not blocked by anything
    /// (the hit on the instance `i_instance_target` near `pos1` is ignored)
    pub fn is_visible(&self, pos0: &[f32; 3], pos1: &[f32; 3], i_instance_target: usize) -> bool {
        let dir = vec3::sub(pos1, pos0);
        match self.first_hit(pos0, &dir, 1.0 - 1.0e-3) {
            None => true,
            Some(hit) => hit.i_instance == i_instance_target,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::RngExt;
    use rand::SeedableRng;

    /// many randomly placed small boxes and spheres
    fn random_accel(num_instance: usize, rng: &mut rand_chacha::ChaChaRng) -> Accel {
        let trimesh = del_msh_cpu::trimesh3_primitive::sphere_yup::<usize, f32>(1.0, 8, 8);
        let geometries = vec![
            Geometry::new_triangle_mesh(trimesh.tri2vtx, trimesh.vtx2xyz, vec![], true),
            Geometry::Sphere { radius: 0.5 },
        ];
        let instances = (0..num_instance)
            .map(|i| {
                let s = 0.3 + rng.random::<f32>() * 0.5;
                let t = [0, 1, 2].map(|_| rng.random::<f32>() * 10. - 5.);
                let transform = [
                    s, 0., 0., 0., 0., s, 0., 0., 0., 0., s, 0., t[0], t[1], t[2], 1.,
                ];
                Instance::new(&geometries, i % 2, transform, None, None)
            })
            .collect();
        Accel::new(geometries, instances)
    }

    #[test]
    fn test_tlas_agrees_with_linear_search() {
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
        for num_instance in [1, 2, 3, 50] {
            let accel = random_accel(num_instance, &mut rng);
            let mut num_hit = 0;
            for _ in 0..2000 {
                let org = [0, 1, 2].map(|_| rng.random::<f32>() * 16. - 8.);
                let dir = [0, 1, 2].map(|_| rng.random::<f32>() * 2. - 1.);
                let h0 = accel.first_hit(&org, &dir, f32::INFINITY);
                let h1 = accel.first_hit_linear(&org, &dir, f32::INFINITY);
                match (h0, h1) {
                    (None, None) => {}
                    (Some(h0), Some(h1)) => {
                        assert!((h0.t - h1.t).abs() < 1.0e-5 * h1.t.max(1.), "{h0:?} {h1:?}");
                        num_hit += 1;
                    }
                    _ => panic!("{h0:?} {h1:?}"),
                }
            }
            assert!(num_hit > 0);
        }
    }

    #[test]
    fn test_bvh_first_hit_agrees_with_linear_search() {
        let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
        for num_elem in [0, 1, 2, 3, 100] {
            // spheres
            let elems: Vec<([f32; 3], f32)> = (0..num_elem)
                .map(|_| {
                    let center = [0; 3].map(|_| rng.random::<f32>() * 10. - 5.);
                    (center, 0.2 + rng.random::<f32>())
                })
                .collect();
            let aabbs: Vec<[f32; 6]> = elems
                .iter()
                .map(|(c, r)| [c[0] - r, c[1] - r, c[2] - r, c[0] + r, c[1] + r, c[2] + r])
                .collect();
            let bvh = Bvh::from_aabbs(&aabbs);
            let mut num_hit = 0;
            for _ in 0..2000 {
                let org = [0; 3].map(|_| rng.random::<f32>() * 16. - 8.);
                let dir = [0; 3].map(|_| rng.random::<f32>() * 2. - 1.);
                let t_max = rng.random::<f32>() * 20.;
                let intersect = |i: usize| {
                    del_geo_core::sphere::intersection_ray(elems[i].1, &elems[i].0, &org, &dir)
                };
                let h0 = bvh.first_hit(&org, &dir, t_max, |i, _| intersect(i).map(|t| (t, i)));
                let h1 = (0..num_elem)
                    .filter_map(|i| intersect(i).map(|t| (t, i, i)))
                    .filter(|h| h.0 > 0. && h.0 < t_max)
                    .min_by(|a, b| a.0.total_cmp(&b.0));
                assert_eq!(h0, h1);
                num_hit += h0.is_some() as usize;
            }
            assert!(num_elem == 0 || num_hit > 0);
        }
    }

    #[test]
    fn test_area_of_scaled_instance() {
        let geometries = vec![Geometry::Sphere { radius: 1.0 }];
        let s = 2.0;
        let transform = [s, 0., 0., 0., 0., s, 0., 0., 0., 0., s, 0., 1., 2., 3., 1.];
        let instances = vec![Instance::new(&geometries, 0, transform, None, None)];
        let accel = Accel::new(geometries, instances);
        let area = accel.area(0);
        assert!((area - 4. * std::f32::consts::PI * s * s).abs() < 1.0e-4);
        let (_pos, _nrm, pdf) = accel.sample_uniform(0, &[0.3, 0.6]);
        assert!((pdf - 1. / area).abs() < 1.0e-6);
    }
}
