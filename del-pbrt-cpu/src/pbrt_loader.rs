//! Convert a scene parsed by `del_pbrt_pbrt4_parser` into the data structures of this renderer.

use crate::camera::Camera;
use crate::light::AreaLight;
use crate::shape::ShapeEntity;
use ply_rs::ply::PropertyAccess;

pub fn load_camera(scene: &del_pbrt_pbrt4_parser::Scene) -> Camera {
    let camera = scene.camera.as_ref().unwrap();
    let transform = camera.transform.to_cols_array();
    // dbg!(&camera.params);
    let fov = match camera.params {
        del_pbrt_pbrt4_parser::types::Camera::Perspective { fov, .. } => fov,
        _ => {
            todo!()
        }
    };
    let film = scene.film.as_ref().unwrap();
    let img_shape = (film.xresolution as usize, film.yresolution as usize);
    Camera {
        camera_fov: fov,
        transform_world2camlcl: transform,
        transform_camlcl2world: del_geo_core::mat4_col_major::try_inverse(&transform).unwrap(),
        img_shape,
    }
}

// material index, area light index, tri2vtx, vtx2xyz,normals,uvs
type Trimesh3Data = (
    usize,
    Option<usize>,
    Vec<usize>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
);

#[allow(clippy::type_complexity)]
pub fn load_trimesh3(
    shape_entity: &del_pbrt_pbrt4_parser::ShapeEntity,
    path_file: &str,
) -> Option<Trimesh3Data> {
    match &shape_entity.params {
        del_pbrt_pbrt4_parser::types::Shape::TriangleMesh {
            positions,
            indices,
            normals,
            uvs,
            ..
        } => {
            let tri2vtx = indices.iter().map(|&v| v as usize).collect::<Vec<usize>>();
            Some((
                shape_entity.material_index.unwrap(),
                shape_entity.area_light_index,
                tri2vtx,
                positions.to_vec(),
                normals.to_vec(),
                uvs.to_vec(),
            ))
        }
        del_pbrt_pbrt4_parser::types::Shape::PlyMesh { filename } => {
            let (tri2vtx, vtx2xyz, _vtx2nrm) = read_ply(&resolve_path(path_file, filename));
            //  TODO: parse normals and uvs for .ply
            Some((
                shape_entity.material_index.unwrap(),
                shape_entity.area_light_index,
                tri2vtx.as_flattened().to_vec(),
                vtx2xyz.as_flattened().to_vec(),
                vec![],
                vec![],
            ))
        }
        _ => {
            panic!();
        }
    }
}

/// path of a file referenced in the scene file `path_file` (`filename` may be quoted)
fn resolve_path(path_file: &str, filename: &str) -> std::path::PathBuf {
    let filename = filename.trim_matches('"');
    std::path::Path::new(path_file)
        .parent()
        .unwrap()
        .join(filename)
}

/// read a .ply mesh. Polygons are split into triangles as a fan.
/// # Return
/// `(tri2vtx, vtx2xyz, vtx2nrm)`. `vtx2nrm` is empty if the file does not have normals.
#[allow(clippy::type_complexity)]
fn read_ply(path: &std::path::Path) -> (Vec<[usize; 3]>, Vec<[f32; 3]>, Vec<[f32; 3]>) {
    let mut f = std::fs::File::open(path)
        .unwrap_or_else(|e| panic!("cannot open {}: {}", path.display(), e));
    let p = ply_rs::parser::Parser::<ply_rs::ply::DefaultElement>::new();
    let ply = p.read_ply(&mut f).unwrap();
    let mut vtx2xyz: Vec<[f32; 3]> = vec![];
    let mut vtx2nrm: Vec<[f32; 3]> = vec![];
    let mut tri2vtx: Vec<[usize; 3]> = vec![];
    let get = |val: &ply_rs::ply::DefaultElement, key: &str| val.get_float(&key.to_string());
    for (str, vals) in ply.payload {
        if str == "vertex" {
            for val in vals.iter() {
                vtx2xyz.push([
                    get(val, "x").unwrap(),
                    get(val, "y").unwrap(),
                    get(val, "z").unwrap(),
                ]);
                if let (Some(nx), Some(ny), Some(nz)) =
                    (get(val, "nx"), get(val, "ny"), get(val, "nz"))
                {
                    vtx2nrm.push([nx, ny, nz]);
                }
            }
        } else if str == "face" {
            for val in vals.iter() {
                let a = val.get_list_int(&"vertex_indices".to_string()).unwrap();
                for i in 1..a.len() - 1 {
                    tri2vtx.push([a[0] as usize, a[i] as usize, a[i + 1] as usize]);
                }
            }
        }
    }
    if vtx2nrm.len() != vtx2xyz.len() {
        vtx2nrm.clear();
    }
    (tri2vtx, vtx2xyz, vtx2nrm)
}

/// triangulate pbrt's "disk" (in the plane `z = height`, facing `+z`) as a fan of `num_division` triangles
#[allow(clippy::type_complexity)]
fn disk_to_trimesh(
    height: f32,
    radius: f32,
    innerradius: f32,
    phimax: f32,
    num_division: usize,
) -> (Vec<[usize; 3]>, Vec<[f32; 3]>) {
    assert_eq!(innerradius, 0., "annulus is not supported");
    assert_eq!(phimax, 360., "partial disk is not supported");
    let mut vtx2xyz = vec![[0., 0., height]];
    for i in 0..num_division {
        let phi = 2. * std::f32::consts::PI * i as f32 / num_division as f32;
        vtx2xyz.push([radius * phi.cos(), radius * phi.sin(), height]);
    }
    let tri2vtx = (0..num_division)
        .map(|i| [0, i + 1, (i + 1) % num_division + 1])
        .collect();
    (tri2vtx, vtx2xyz)
}

/// convert a shape of the pbrt scene into a geometry in its object coordinates
/// * `path_file` - the path of the scene file (used to find .ply files)
pub fn load_geometry(
    shape_entity: &del_pbrt_pbrt4_parser::ShapeEntity,
    path_file: &str,
) -> crate::accel::Geometry {
    use crate::accel::Geometry;
    use del_pbrt_pbrt4_parser::types::Shape;
    use slice_of_array::SliceNestExt;
    let is_light = shape_entity.area_light_index.is_some();
    let indices_to_tri2vtx = |indices: &[i32]| -> Vec<[usize; 3]> {
        indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|v| v.map(|i| i as usize))
            .collect()
    };
    match &shape_entity.params {
        Shape::TriangleMesh {
            indices,
            positions,
            normals,
            ..
        } => Geometry::new_triangle_mesh(
            indices_to_tri2vtx(indices),
            positions.nest().to_vec(),
            normals.nest().to_vec(),
            is_light,
        ),
        Shape::PlyMesh { filename } => {
            let (tri2vtx, vtx2xyz, vtx2nrm) = read_ply(&resolve_path(path_file, filename));
            Geometry::new_triangle_mesh(tri2vtx, vtx2xyz, vtx2nrm, is_light)
        }
        Shape::LoopSubdiv {
            levels,
            indices,
            positions,
            ..
        } => {
            let (tri2vtx, vtx2xyz) = del_msh_cpu::trimesh3_subdiv_loop::subdivide(
                &indices_to_tri2vtx(indices),
                positions.nest(),
                (*levels).max(0) as usize,
            );
            Geometry::new_triangle_mesh(tri2vtx, vtx2xyz, vec![], is_light)
        }
        Shape::Disk {
            height,
            radius,
            innerradius,
            phimax,
            ..
        } => {
            let (tri2vtx, vtx2xyz) = disk_to_trimesh(*height, *radius, *innerradius, *phimax, 64);
            Geometry::new_triangle_mesh(tri2vtx, vtx2xyz, vec![], is_light)
        }
        Shape::Sphere { radius, .. } => Geometry::Sphere { radius: *radius },
        _ => {
            dbg!(&shape_entity.params);
            panic!("Parse unsupported shape")
        }
    }
}

/// load the shapes of the scene as a two-level BVH.
/// Each pbrt shape becomes one geometry and one instance of it (object instancing is not supported yet).
pub fn load_accel(scene: &del_pbrt_pbrt4_parser::Scene, path_file: &str) -> crate::accel::Accel {
    let mut geometries = vec![];
    let mut instances = vec![];
    for shape_entity in scene.shapes.iter() {
        let i_geometry = geometries.len();
        geometries.push(load_geometry(shape_entity, path_file));
        instances.push(crate::accel::Instance::new(
            &geometries,
            i_geometry,
            shape_entity.transform.to_cols_array(),
            shape_entity.material_index,
            shape_entity.area_light_index,
        ));
    }
    crate::accel::Accel::new(geometries, instances)
}

pub fn load_area_light_spectrum(
    area_light_entity: &del_pbrt_pbrt4_parser::types::AreaLight,
) -> Option<[f32; 3]> {
    match area_light_entity {
        del_pbrt_pbrt4_parser::types::AreaLight::Diffuse {
            filename: _filename,
            two_sided: _two_sided,
            spectrum,
            scale: _scale,
        } => match spectrum.unwrap().to_owned() {
            del_pbrt_pbrt4_parser::param::Spectrum::Rgb(rgb) => Some(rgb),
            _ => {
                panic!();
            }
        },
    }
}

pub fn get_f32_array3_from_params(
    key: &str,
    dict_mp: &std::collections::HashMap<
        String,
        (del_pbrt_pbrt4_parser::param::ParamType, String, String),
    >,
) -> Option<[f32; 3]> {
    let mp = dict_mp.get(key)?;
    assert_eq!(mp.1, key.to_string());
    let res: [f32; 3] =
        mp.2.split_whitespace()
            .map(|v| v.parse::<f32>().unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
    Some(res)
}

fn get_bool_from_params(
    key: &str,
    dict_mp: &std::collections::HashMap<
        String,
        (del_pbrt_pbrt4_parser::param::ParamType, String, String),
    >,
) -> Option<bool> {
    let mp = dict_mp.get(key)?;
    assert_eq!(mp.1, key.to_string());
    let res: bool = mp.2.parse().ok()?;
    Some(res)
}

pub fn get_f32_from_params(
    key: &str,
    dict_mp: &std::collections::HashMap<
        String,
        (del_pbrt_pbrt4_parser::param::ParamType, String, String),
    >,
) -> anyhow::Result<f32> {
    let mp = match dict_mp.get(key) {
        Some(mp) => mp,
        None => {
            return Err(anyhow::Error::msg("hoge"));
        }
    };
    Ok(mp.2.parse::<f32>()?)
}

fn get_texture_index_from_material_param(
    key: &str,
    dict_mp: &std::collections::HashMap<
        String,
        (del_pbrt_pbrt4_parser::param::ParamType, String, String),
    >,
    textures: &[del_pbrt_pbrt4_parser::types::Texture],
) -> Option<usize> {
    let mp = dict_mp.get(key)?;
    if mp.0 != del_pbrt_pbrt4_parser::param::ParamType::Texture {
        return None;
    }

    // can be optimized using hash
    for (i, tex) in textures.iter().enumerate() {
        let name = &mp.2[1..mp.2.len() - 1];
        if tex.name == name {
            return Some(i);
        }
    }

    None
}

/// average color (linear RGB) of an "imagemap" texture, used in place of the texture
/// until the texture mapping is implemented. `None` if the texture is not an "imagemap".
fn imagemap_average_rgb(
    tex: &del_pbrt_pbrt4_parser::types::Texture,
    path_file: &str,
) -> Option<[f32; 3]> {
    if tex.class != "imagemap" {
        return None;
    }
    let filename = &tex.params.get("filename")?.2;
    let path = resolve_path(path_file, filename);
    let img = image::open(&path)
        .unwrap_or_else(|e| panic!("cannot open {}: {}", path.display(), e))
        .to_rgb8();
    // 8-bit images are sRGB encoded (pbrt's default "encoding")
    let srgb_to_linear = |c: u8| {
        let c = c as f32 / 255.;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let mut sum = [0f64; 3];
    for p in img.pixels() {
        for i in 0..3 {
            sum[i] += srgb_to_linear(p[i]) as f64;
        }
    }
    let n = (img.width() * img.height()) as f64;
    Some(sum.map(|v| (v / n) as f32))
}

/// the color given to the parameter `key`: an RGB value, or the average color of an "imagemap" texture
fn get_rgb_or_imagemap_average(
    key: &str,
    params: &std::collections::HashMap<
        String,
        (del_pbrt_pbrt4_parser::param::ParamType, String, String),
    >,
    scene: &del_pbrt_pbrt4_parser::Scene,
    path_file: &str,
) -> Option<[f32; 3]> {
    let i_tex = get_texture_index_from_material_param(key, params, &scene.textures);
    match i_tex {
        Some(i_tex) => imagemap_average_rgb(&scene.textures[i_tex], path_file),
        None => get_f32_array3_from_params(key, params),
    }
}

/// * `path_file` - the path of the scene file (used to find texture images)
///
/// "imagemap" textures are replaced by their average colors.
/// Unsupported materials are replaced by a gray diffuse material with a warning.
pub fn load_materials(
    scene: &del_pbrt_pbrt4_parser::Scene,
    path_file: &str,
) -> Vec<crate::material::Material> {
    let mut materials = Vec::<crate::material::Material>::with_capacity(scene.materials.len());
    for mat in scene.materials.iter() {
        match mat.attributes.as_str() {
            "diffuse" => {
                let reflectance_texture = get_texture_index_from_material_param(
                    "reflectance",
                    &mat.params,
                    &scene.textures,
                );
                let average = reflectance_texture
                    .and_then(|i_tex| imagemap_average_rgb(&scene.textures[i_tex], path_file));
                let diff = match average {
                    // the imagemap is replaced by its average color
                    Some(reflectance) => crate::material::Diffuse {
                        reflectance,
                        reflectance_texture: usize::MAX,
                    },
                    None => crate::material::Diffuse {
                        reflectance: mat.reflectance.get_rgb(),
                        reflectance_texture: reflectance_texture.unwrap_or(usize::MAX),
                    },
                };
                materials.push(crate::material::Material::Diffuse(diff));
            }
            "conductor" => {
                let uroughness = get_f32_from_params("uroughness", &mat.params).unwrap();
                let vroughness = get_f32_from_params("vroughness", &mat.params).unwrap();
                let reflectance = get_f32_array3_from_params("reflectance", &mat.params)
                    .unwrap_or([1.0, 1.0, 1.0]);
                let k = get_f32_array3_from_params("k", &mat.params).unwrap();
                let eta = get_f32_array3_from_params("eta", &mat.params).unwrap();
                let mat = crate::material::Conductor {
                    uroughness,
                    vroughness,
                    reflectance,
                    k,
                    eta,
                };
                materials.push(crate::material::Material::Conductor(mat))
            }
            "coateddiffuse" => {
                // "uroughness"/"vroughness" fall back to "roughness" (default 0) as in pbrt-v4
                let roughness = get_f32_from_params("roughness", &mat.params).unwrap_or(0.0);
                let uroughness =
                    get_f32_from_params("uroughness", &mat.params).unwrap_or(roughness);
                let vroughness =
                    get_f32_from_params("vroughness", &mat.params).unwrap_or(roughness);
                let reflectance =
                    get_rgb_or_imagemap_average("reflectance", &mat.params, scene, path_file)
                        .unwrap_or([1.0, 1.0, 1.0]);
                let remaproughness =
                    get_bool_from_params("remaproughness", &mat.params).unwrap_or(true);

                let eta = get_f32_from_params("eta", &mat.params).unwrap_or(1.5);
                let coated_diffuse = crate::material::CoatedDiffuse {
                    uroughness,
                    vroughness,
                    reflectance,
                    remaproughness,
                    eta,
                };
                materials.push(crate::material::Material::CoatedDiffuse(coated_diffuse))
            }
            "" => materials.push(crate::material::Material::None),
            _ => {
                eprintln!(
                    "warning: material \"{}\" is not supported. It is replaced by a gray diffuse material",
                    mat.attributes
                );
                materials.push(crate::material::Material::Diffuse(
                    crate::material::Diffuse {
                        reflectance: [0.5, 0.5, 0.5],
                        reflectance_texture: usize::MAX,
                    },
                ));
            }
        }
    }
    materials
}

pub fn load_area_lights(scene: &del_pbrt_pbrt4_parser::Scene) -> Vec<AreaLight> {
    let mut area_lights = Vec::<AreaLight>::new();
    for area_light in &scene.area_lights {
        match area_light {
            del_pbrt_pbrt4_parser::types::AreaLight::Diffuse {
                filename: _filename,
                two_sided,
                spectrum,
                scale: _scale,
            } => {
                let spectrum_rgb = if let Some(spectrum) = spectrum {
                    match spectrum {
                        del_pbrt_pbrt4_parser::param::Spectrum::Rgb(rgb) => Some(rgb),
                        del_pbrt_pbrt4_parser::param::Spectrum::Blackbody(_i) => {
                            todo!()
                        }
                    }
                } else {
                    None
                };
                let al = AreaLight {
                    spectrum_rgb: spectrum_rgb.copied(),
                    two_sided: *two_sided,
                };
                area_lights.push(al);
            }
        }
    }
    area_lights
}

/// Load the medium that fills the entire scene.
///
/// The camera and both sides of all the shapes need to be in the same medium
/// (i.e., `MediumInterface "fog" "fog"` before `Camera`), otherwise an error is returned.
/// # Return
/// `None` if there is no medium in the scene
pub fn load_global_medium(
    scene: &del_pbrt_pbrt4_parser::Scene,
) -> anyhow::Result<Option<crate::medium::HomogeneousMedium>> {
    let medium_index = scene.camera.as_ref().and_then(|c| c.medium_index);
    let is_global = scene
        .shapes
        .iter()
        .all(|s| s.inside_medium_index == medium_index && s.outside_medium_index == medium_index);
    anyhow::ensure!(is_global, "the scene is not filled with a single medium");
    let Some(medium_index) = medium_index else {
        return Ok(None);
    };
    match load_medium(&scene.mediums[medium_index])? {
        crate::medium::Medium::Homogeneous(medium) => Ok(Some(medium)),
        _ => anyhow::bail!("the medium is not homogeneous"),
    }
}

fn load_medium(
    medium: &del_pbrt_pbrt4_parser::MediumEntity,
) -> anyhow::Result<crate::medium::Medium> {
    use crate::medium::Medium;
    use del_pbrt_pbrt4_parser::types::Medium as MediumParams;
    match &medium.params {
        MediumParams::Homogeneous {
            sigma_a,
            sigma_s,
            scale,
            g,
            le,
            ..
        } => {
            anyhow::ensure!(le.is_none(), "emissive medium is not supported");
            Ok(Medium::Homogeneous(crate::medium::HomogeneousMedium {
                sigma_a: sigma_a.map(|v| v * scale),
                sigma_s: sigma_s.map(|v| v * scale),
                g: *g,
            }))
        }
        MediumParams::Cloud {
            sigma_a,
            sigma_s,
            g,
            density,
            wispiness,
            frequency,
            p0,
            p1,
        } => {
            let transform = medium.transform.to_cols_array();
            Ok(Medium::Cloud(crate::medium::CloudMedium {
                sigma_a: *sigma_a,
                sigma_s: *sigma_s,
                g: *g,
                density: *density,
                wispiness: *wispiness,
                frequency: *frequency,
                aabb: std::array::from_fn(|i| match i {
                    0..3 => p0[i].min(p1[i]),
                    _ => p0[i - 3].max(p1[i - 3]),
                }),
                transform_world2medium: del_geo_core::mat4_col_major::try_inverse(&transform)
                    .ok_or_else(|| anyhow::anyhow!("the medium transformation is singular"))?,
            }))
        }
        MediumParams::Unsupported { ty } => anyhow::bail!("unsupported medium: {ty}"),
    }
}

/// Load a scene that has only media, their boundaries and a single infinite light
pub fn load_volume_scene(
    scene: &del_pbrt_pbrt4_parser::Scene,
    path_file: &str,
) -> anyhow::Result<crate::volume::VolumeScene> {
    let mut interfaces = vec![];
    for shape in &scene.shapes {
        // a material without the type is the same as "interface"
        let is_interface = shape
            .material_index
            .is_some_and(|i| matches!(scene.materials[i].attributes.as_str(), "" | "interface"));
        anyhow::ensure!(
            is_interface && shape.area_light_index.is_none(),
            "only the boundaries of media are supported"
        );
        let mut interface = crate::volume::MediumInterface {
            inside: shape.inside_medium_index,
            outside: shape.outside_medium_index,
        };
        if shape.reverse_orientation {
            std::mem::swap(&mut interface.inside, &mut interface.outside);
        }
        interfaces.push(interface);
    }
    let [light] = scene.lights.as_slice() else {
        anyhow::bail!("only a single light is supported");
    };
    Ok(crate::volume::VolumeScene {
        accel: load_accel(scene, path_file),
        interfaces,
        mediums: scene
            .mediums
            .iter()
            .map(load_medium)
            .collect::<anyhow::Result<_>>()?,
        camera_medium: scene.camera.as_ref().and_then(|c| c.medium_index),
        light: load_environment_light(light, path_file)?,
    })
}

fn load_environment_light(
    light: &del_pbrt_pbrt4_parser::LightEntity,
    path_file: &str,
) -> anyhow::Result<crate::light::EnvironmentLight> {
    use del_pbrt_pbrt4_parser::types::Light;
    let Light::Infinite {
        filename: Some(filename),
        scale,
        ..
    } = &light.params
    else {
        anyhow::bail!("only the infinite light with an image is supported");
    };
    let path = std::path::Path::new(path_file).with_file_name(filename.trim_matches('"'));
    let (img_shape, pix2rgb) = crate::image_io::read_exr_as_srgb(&path)?;
    let pix2rgb = pix2rgb
        .into_iter()
        .map(|rgb| rgb.map(|v| v.max(0.) * scale))
        .collect();
    Ok(crate::light::EnvironmentLight::new(
        img_shape,
        pix2rgb,
        light.transform.to_cols_array(),
    ))
}

pub fn load_shapes(scene: &del_pbrt_pbrt4_parser::Scene) -> Vec<ShapeEntity> {
    let mut shape_entities = Vec::<ShapeEntity>::new();
    for shape_entity in scene.shapes.iter() {
        let shape = match &shape_entity.params {
            del_pbrt_pbrt4_parser::types::Shape::TriangleMesh {
                indices,
                positions,
                normals,
                ..
            } => {
                use slice_of_array::SliceNestExt;
                let tri2vtx: Vec<[usize; 3]> = indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|v| v.map(|i| i as usize))
                    .collect();
                let vtx2xyz: Vec<[f32; 3]> = positions.nest().to_vec();
                crate::shape::ShapeType::new_triangle_mesh(
                    tri2vtx,
                    vtx2xyz,
                    normals.nest().to_vec(),
                    shape_entity.area_light_index.is_some(),
                )
            }
            del_pbrt_pbrt4_parser::types::Shape::LoopSubdiv {
                levels,
                indices,
                positions,
                ..
            } => {
                use slice_of_array::SliceNestExt;
                let tri2vtx: Vec<[usize; 3]> = indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|v| v.map(|i| i as usize))
                    .collect();
                let (tri2vtx, vtx2xyz) = del_msh_cpu::trimesh3_subdiv_loop::subdivide(
                    &tri2vtx,
                    positions.nest(),
                    (*levels).max(0) as usize,
                );
                crate::shape::ShapeType::new_triangle_mesh(
                    tri2vtx,
                    vtx2xyz,
                    vec![],
                    shape_entity.area_light_index.is_some(),
                )
            }
            del_pbrt_pbrt4_parser::types::Shape::Sphere { radius, .. } => {
                crate::shape::ShapeType::Sphere { radius: *radius }
            }
            _ => {
                dbg!(&shape_entity.params);
                panic!("Parse unsupported shape")
            }
        };

        let transform_objlcl2world = shape_entity.transform.as_ref().to_owned();
        let transform_world2objlcl =
            del_geo_core::mat4_col_major::try_inverse(&transform_objlcl2world).unwrap();
        shape_entities.push(ShapeEntity {
            shape,
            transform_objlcl2world,
            transform_world2objlcl,
            material_index: shape_entity.material_index,
            area_light_index: shape_entity.area_light_index,
        });
    }
    shape_entities
}

pub fn load_textures(scene: &del_pbrt_pbrt4_parser::Scene) -> Vec<crate::texture::Texture> {
    let mut textures = Vec::<crate::texture::Texture>::with_capacity(scene.textures.len());
    for tex in scene.textures.iter() {
        match tex.class.as_str() {
            "checkerboard" => {
                let tex1 = get_f32_array3_from_params("tex1", &tex.params).unwrap();
                let tex2 = get_f32_array3_from_params("tex2", &tex.params).unwrap();
                let uscale = get_f32_from_params("uscale", &tex.params).unwrap();
                let vscale = get_f32_from_params("vscale", &tex.params).unwrap();

                let checker = crate::texture::Checkerboard {
                    uscale,
                    vscale,
                    tex1,
                    tex2,
                };
                textures.push(crate::texture::Texture::Checkerboard(checker));
            }
            _ => {
                dbg!(&tex.class);
                panic!("Texture parser not support");
            }
        }
    }
    textures
}
