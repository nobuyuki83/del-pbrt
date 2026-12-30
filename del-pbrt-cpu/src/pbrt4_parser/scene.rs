//! Scene loader

use std::{
    collections::HashMap,
    env, fs,
    io::{self, Read},
    path::Path,
    slice, str,
};

use glam::{Mat4, Vec3};

use crate::pbrt4_parser::{
    param::ParamList,
    types::{
        Accelerator, AreaLight, Camera, Film, Integrator, Light, Material, Medium, Options,
        PixelFilter, Sampler, Shape, Texture,
    },
    Element, Error, Parser, Result,
};

/// A number of directives modify the current graphics state.
/// Examples include the transformation directives (Transformations),
/// and the directive that sets the current material.
#[derive(Default, Clone)]
struct State<'a> {
    /// The reverse-orientation setting, specified by the `ReverseOrientation`
    /// directive, is part of the graphics state.
    reverse_orientation: bool,

    transform_matrix: Mat4,

    current_inside_medium: Option<&'a str>,
    current_outside_medium: Option<&'a str>,

    material_index: Option<usize>,
    area_light_index: Option<usize>,

    /// Between `ObjectBegin` and `ObjectEnd` if `Some`.
    active_object: Option<usize>,
    shape_count: usize,

    shape_params: ParamList<'a>,
    light_params: ParamList<'a>,
    material_params: ParamList<'a>,
    medium_params: ParamList<'a>,
    texture_params: ParamList<'a>,
}

/// Get the index of a medium in [Scene::mediums] from its name.
/// A vacuum (i.e., unspecified or empty name) is represented by `None`.
fn find_medium(
    named_mediums: &HashMap<String, usize>,
    name: Option<&str>,
) -> Result<Option<usize>> {
    match name {
        None | Some("") => Ok(None),
        Some(name) => match named_mediums.get(name) {
            Some(&index) => Ok(Some(index)),
            None => Err(Error::NotFound),
        },
    }
}

#[derive(Debug)]
pub struct CameraEntity {
    pub params: Camera,
    pub transform: Mat4,
    /// Medium around the camera (index in [Scene::mediums]), `None` for vacuum.
    pub medium_index: Option<usize>,
}

#[derive(Debug)]
pub struct ShapeEntity {
    pub params: Shape,
    /// If shape is a part of [Object], transform matrix defines the transformation from
    /// object space to the instance's coordinate space.
    pub transform: Mat4,
    pub reverse_orientation: bool,
    pub material_index: Option<usize>,
    pub area_light_index: Option<usize>,
    /// Medium inside the shape (index in [Scene::mediums]), `None` for vacuum.
    /// The inside is the opposite side of the surface normal.
    pub inside_medium_index: Option<usize>,
    /// Medium outside the shape (index in [Scene::mediums]), `None` for vacuum.
    pub outside_medium_index: Option<usize>,
}

#[derive(Debug)]
pub struct LightEntity {
    pub params: Light,
    pub transform: Mat4,
    /// Medium around the light (index in [Scene::mediums]), `None` for vacuum.
    pub medium_index: Option<usize>,
}

#[derive(Debug)]
pub struct MediumEntity {
    pub params: Medium,
    /// Transformation from the medium space to the world space.
    pub transform: Mat4,
}

#[derive(Debug, Clone)]
pub struct Object {
    pub name: String,
    pub shape_start: Option<usize>,
    pub shape_count: usize,
    pub object_to_instance: Mat4,
}

#[derive(Debug)]
pub struct Instance {
    pub instance_to_world: Mat4,
    pub object_index: usize,
    pub area_light_index: Option<usize>,
    pub reverse_orientation: bool,
}

#[derive(Default, Debug)]
pub struct Scene {
    pub start_time: f32,
    pub end_time: f32,
    pub options: Options,
    pub camera: Option<CameraEntity>,
    pub film: Option<Film>,
    pub integrator: Option<Integrator>,
    pub accelerator: Option<Accelerator>,
    pub pixel_filter: Option<PixelFilter>,
    pub sampler: Option<Sampler>,
    pub textures: Vec<Texture>,
    pub materials: Vec<Material>,
    pub lights: Vec<LightEntity>,
    pub area_lights: Vec<AreaLight>,
    pub mediums: Vec<MediumEntity>,
    pub shapes: Vec<ShapeEntity>,
    pub objects: Vec<Object>,
    pub instances: Vec<Instance>,
}

impl Scene {
    /// Load a scene from a file at path.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Scene> {
        let path = path.as_ref();

        let working_directory = path.parent();

        let data = fs::read_to_string(path)?;
        Self::load(&data, working_directory)
    }

    /// Load a PBRT v4 scene from a string slice.
    ///
    /// # Arguments
    /// - `data` is a string buffer with the file data.
    /// - `working_directory` is a file's directory path which required for includes
    ///   with relative paths to work.
    pub fn load(data: &str, working_directory: Option<&Path>) -> Result<Scene> {
        let mut scene = Scene::default();

        let mut parsers = Vec::new();
        parsers.push(Parser::new(data));

        let mut current_state = State::default();
        let mut states_stack = Vec::new();
        let mut is_world_block = false;

        let mut named_coord_systems: HashMap<String, Mat4> = HashMap::default();

        // Texture name to index.
        let mut named_textures: HashMap<String, usize> = HashMap::default();
        let mut named_materials: HashMap<String, usize> = HashMap::default();
        let mut named_mediums: HashMap<String, usize> = HashMap::default();
        let mut named_objects: HashMap<String, usize> = HashMap::default();

        // Because data from included files might end up in cached parameters,
        // we should keep the file data around until scene loading is done.
        let mut includes = Vec::new();

        while let Some(parser) = parsers.last_mut() {
            // Fetch next element.
            let element = match parser.parse_next() {
                Ok(element) => element,
                Err(Error::EndOfFile) => {
                    // Remove parser from the stack.
                    parsers.pop();
                    continue;
                }
                Err(err) => return Err(err),
            };

            match element {
                Element::AttributeBegin => {
                    states_stack.push(current_state.clone());
                }
                Element::AttributeEnd => match states_stack.pop() {
                    Some(state) => current_state = state,
                    None => return Err(Error::TooManyEndAttributes),
                },
                Element::Attribute { target, params } => match target {
                    "shape" => current_state.shape_params.extend(&params),
                    "light" => current_state.light_params.extend(&params),
                    "material" => current_state.material_params.extend(&params),
                    "medium" => current_state.medium_params.extend(&params),
                    "texture" => current_state.texture_params.extend(&params),
                    _ => unimplemented!(),
                },
                Element::ReverseOrientation => {
                    current_state.reverse_orientation = !current_state.reverse_orientation;
                }
                Element::Translate { v } => {
                    current_state.transform_matrix *= Mat4::from_translation(Vec3::from(v))
                }
                Element::Identity => {
                    current_state.transform_matrix = Mat4::IDENTITY;
                }
                // Transform resets the CTM to the specified matrix.
                Element::Transform { m } => {
                    current_state.transform_matrix = Mat4::from_cols_array(&m);
                }
                // An arbitrary transformation to multiply the CTM with can be specified using ConcatTransform
                Element::ConcatTransform { m } => {
                    current_state.transform_matrix *= Mat4::from_cols_array(&m);
                }
                Element::Scale { v } => {
                    current_state.transform_matrix *= Mat4::from_scale(Vec3::from(v));
                }
                Element::Rotate { angle, v } => {
                    // pbrt gives the angle in degrees around an arbitrary (not necessarily unit) axis
                    current_state.transform_matrix *=
                        Mat4::from_axis_angle(Vec3::from(v).normalize(), angle.to_radians());
                }
                Element::LookAt { eye, look_at, up } => {
                    current_state.transform_matrix *=
                        Mat4::look_at_lh(Vec3::from(eye), Vec3::from(look_at), Vec3::from(up));
                }
                // A name can be associated with the CTM using the CoordinateSystem directive.
                Element::CoordinateSystem { name } => {
                    named_coord_systems.insert(name.to_string(), current_state.transform_matrix);
                }
                // The CTM can later be reset to the recorded transformation using CoordSysTransform.
                Element::CoordSysTransform { name } => {
                    match named_coord_systems.get(name).copied() {
                        Some(mat) => current_state.transform_matrix = mat,
                        None => {
                            // TODO: Material not found, return error.
                            unimplemented!()
                        }
                    }
                }
                // The Camera directive specifies the camera used for viewing the scene.
                Element::Camera { ty, params } => {
                    let camera_from_world = current_state.transform_matrix;
                    // TODO: Support transformStartTime and transformEndTime
                    let world_from_camera = camera_from_world.inverse();

                    // pbrt automatically records the camera transformation matrix in the "camera" named coordinate system.
                    // This can be useful for placing light sources with respect to the camera, for example.

                    // TODO: Fix key
                    named_coord_systems.insert("camera".to_string(), world_from_camera);

                    let camera = Camera::new(ty, params)?;

                    let entity = CameraEntity {
                        params: camera,
                        // transform: world_from_camera,
                        transform: camera_from_world,
                        // The camera is in the current exterior medium.
                        medium_index: find_medium(
                            &named_mediums,
                            current_state.current_outside_medium,
                        )?,
                    };

                    scene.camera = Some(entity);
                }
                Element::Film { ty, params } => {
                    debug_assert!(scene.film.is_none());
                    let film = Film::new(ty, params)?;
                    scene.film = Some(film);
                }
                Element::Integrator { ty, params } => {
                    debug_assert!(scene.integrator.is_none());
                    let integrator = Integrator::new(ty, params)?;
                    scene.integrator = Some(integrator);
                }
                Element::Accelerator { ty, params } => {
                    debug_assert!(scene.accelerator.is_none());
                    let accelerator = Accelerator::new(ty, params)?;
                    scene.accelerator = Some(accelerator);
                }
                Element::PixelFilter { ty, params } => {
                    let pixel_filter = PixelFilter::new(ty, params)?;
                    debug_assert!(scene.pixel_filter.is_none());
                    scene.pixel_filter = Some(pixel_filter);
                }
                Element::ColorSpace { .. } => {
                    todo!("Support color space");
                }
                Element::Sampler { ty, params } => {
                    let sampler = Sampler::new(ty, params)?;
                    debug_assert!(scene.sampler.is_none());
                    scene.sampler = Some(sampler);
                }
                // pbrt supports animated transformations by allowing two transformation
                // matrices to be specified at different times.
                Element::TransformTimes { start, end } => {
                    // TransformTimes directive must be outside of the world definition block,
                    if is_world_block {
                        return Err(Error::WorldAlreadyStarted);
                    }

                    scene.start_time = start;
                    scene.end_time = end;
                }
                // ActiveTransform directive indicates whether subsequent directives that modify the CTM should
                // apply to the transformation at the starting time, the transformation at the ending time, or both.
                Element::ActiveTransform { .. } => {
                    todo!("Support animated transformations")
                }
                // Include behaves similarly to the #include directive in C++: parsing of the current file is suspended,
                // the specified file is parsed in its entirety, and only then does parsing of the current file resume.
                // Its effect is equivalent to direct text substitution of the included file.
                Element::Include(path) => {
                    // If the filename given to a Include or Import statement is not an absolute path,
                    // its path is interpreted as being relative to the directory of the initial file being parsed as
                    // specified with pbrt's command-line arguments.
                    let path = Path::new(path);

                    let full_path;

                    let path = if path.is_absolute() {
                        path
                    } else {
                        full_path = match working_directory {
                            Some(directory) => directory.join(path),
                            // Use current working directory if not provided
                            None => env::current_dir()?.join(path),
                        };

                        full_path.as_path()
                    };

                    // Included files may be compressed using gzip.
                    // If a scene file name has a ".gz" suffix, then pbrt will automatically decompress it as it is read from disk.
                    let data = if path.extension().is_some_and(|ext| ext == "gz") {
                        let file = io::BufReader::new(fs::File::open(path)?);
                        let mut data = String::new();
                        flate2::bufread::MultiGzDecoder::new(file).read_to_string(&mut data)?;
                        data
                    } else {
                        fs::read_to_string(path)?
                    };

                    // In Rust, String is heap allocated type, so it's safe to keep a pointer to
                    // the raw data and move the String object (like push it to the vector).
                    let raw = data.as_bytes();
                    let raw_len = raw.len();
                    let raw_ptr = raw.as_ptr();

                    includes.push(data);

                    // TODO: is there a better way?
                    let parser = Parser::new(unsafe {
                        let byte_slice = slice::from_raw_parts(raw_ptr, raw_len);
                        str::from_utf8_unchecked(byte_slice)
                    });
                    parsers.push(parser);
                }
                Element::Import(..) => {
                    todo!("Support imports")
                }
                Element::WorldBegin => {
                    is_world_block = true;
                    current_state.transform_matrix = Mat4::IDENTITY;
                }
                Element::Option(param) => {
                    scene.options.apply(param)?;
                }
                Element::Texture {
                    name,
                    ty,
                    class,
                    mut params,
                } => {
                    params.extend(&current_state.texture_params);
                    let texture = Texture::new(name, ty, class, params)?;

                    let index = scene.textures.len();
                    scene.textures.push(texture);

                    named_textures.insert(name.to_string(), index);
                }
                // The Material directive specifies the current material, which then applies for all subsequent
                // shape definitions until the end of the current attribute scope or until a new material is defined.
                Element::Material { ty, mut params } => {
                    params.extend(&current_state.material_params);
                    let mut material = Material::new(ty, params, &named_textures)?;
                    // For the `Material` directive, the material type is given directly
                    // (not via the "string type" parameter as in `MakeNamedMaterial`).
                    if material.attributes.is_empty() {
                        material.attributes = ty.to_string();
                    }

                    let index = scene.materials.len();
                    scene.materials.push(material);

                    current_state.material_index = Some(index);
                }
                Element::MakeNamedMaterial { name, mut params } => {
                    params.extend(&current_state.material_params);
                    let material = Material::new(name, params, &named_textures)?;

                    let index = scene.materials.len();
                    scene.materials.push(material);

                    named_materials.insert(name.to_string(), index);
                }
                Element::NamedMaterial { name } => {
                    // TODO: handle material not found case.
                    if !named_materials.contains_key(name) {
                        return Err(Error::NotFound);
                    }
                    current_state.material_index = named_materials.get(name).copied();
                }
                Element::LightSource { ty, params } => {
                    // When a light source is created, the current exterior medium is used for rays leaving the light
                    // when bidirectional light transport algorithms are used.
                    //
                    // The user is responsible for specifying media in a way such that rays reaching lights are in the same medium
                    // as rays leaving those lights.

                    let light = Light::new(ty, params)?;
                    let light_entity = LightEntity {
                        params: light,
                        transform: current_state.transform_matrix,
                        medium_index: find_medium(
                            &named_mediums,
                            current_state.current_outside_medium,
                        )?,
                    };
                    scene.lights.push(light_entity);
                }
                // After an AreaLightSource directive, all subsequent shapes emit light
                // from their surfaces according to the distribution defined by the given
                // area light implementation.
                Element::AreaLightSource { ty, mut params } => {
                    params.extend(&current_state.light_params);
                    let area_light = AreaLight::new(ty, params)?;

                    let index = scene.area_lights.len();
                    scene.area_lights.push(area_light);

                    // The current area light is saved and restored inside attribute blocks;
                    // typically area light definitions are inside an AttributeBegin/AttributeEnd
                    // pair in order to control the shapes that they are applied to.
                    current_state.area_light_index = Some(index);
                }
                Element::Shape {
                    name: ty,
                    mut params,
                } => {
                    params.extend(&current_state.shape_params);
                    let shape = Shape::new(ty, params)?;

                    // When a shape is created, the current interior medium is assumed to be the medium inside the shape,
                    // and the current exterior medium is assumed to be the medium outside the shape.
                    let entity = ShapeEntity {
                        params: shape,
                        transform: current_state.transform_matrix,
                        reverse_orientation: current_state.reverse_orientation,
                        material_index: current_state.material_index,
                        area_light_index: current_state.area_light_index,
                        inside_medium_index: find_medium(
                            &named_mediums,
                            current_state.current_inside_medium,
                        )?,
                        outside_medium_index: find_medium(
                            &named_mediums,
                            current_state.current_outside_medium,
                        )?,
                    };

                    scene.shapes.push(entity);

                    // If inside of ObjectBegin/ObjectEnd, count the number of shapes.
                    if current_state.active_object.is_some() {
                        current_state.shape_count += 1;
                    }
                }
                Element::ObjectBegin { name } => {
                    if current_state.active_object.is_some() {
                        // Nested objects are not allowed
                        return Err(Error::NestedObjects);
                    }

                    states_stack.push(current_state.clone());

                    let object = Object {
                        name: name.to_string(),
                        shape_start: None,
                        shape_count: 0,
                        object_to_instance: current_state.transform_matrix,
                    };

                    let index = scene.objects.len();
                    scene.objects.push(object);

                    current_state.active_object = Some(index);
                    named_objects.insert(name.to_string(), index);
                }
                Element::ObjectEnd => {
                    let object_index = current_state
                        .active_object
                        .take()
                        .ok_or(Error::ElementNotAllowed)?;

                    let object = &mut scene.objects[object_index];

                    object.shape_count = current_state.shape_count;

                    if object.shape_count > 0 {
                        object.shape_start = Some(scene.shapes.len() - object.shape_count)
                    }

                    current_state.shape_count = 0;
                    current_state.active_object = None;

                    match states_stack.pop() {
                        Some(state) => current_state = state,
                        None => return Err(Error::ElementNotAllowed),
                    }
                }
                Element::ObjectInstance { name } => {
                    let Some(object_index) = named_objects.get(name).copied() else {
                        return Err(Error::NotFound);
                    };

                    let instance = Instance {
                        // The current transformation matrix defines the world from instance space transformation.
                        instance_to_world: current_state.transform_matrix,
                        object_index,
                        area_light_index: current_state.area_light_index,
                        reverse_orientation: current_state.reverse_orientation,
                    };

                    scene.instances.push(instance);
                }
                // MakeNamedMedium associates a user-specified name with medium scattering characteristics.
                Element::MakeNamedMedium { name, params } => {
                    // The parameters given directly take precedence over the ones of `Attribute`.
                    let mut medium_params = current_state.medium_params.clone();
                    medium_params.extend(&params);
                    let medium = MediumEntity {
                        params: Medium::new(medium_params)?,
                        transform: current_state.transform_matrix,
                    };

                    let index = scene.mediums.len();
                    scene.mediums.push(medium);

                    named_mediums.insert(name.to_string(), index);
                }
                // MediumInterface directive can be used to specify the current "interior" and "exterior" media.
                // A vacuum—no participating media—is represented by empty string "".
                Element::MediumInterface { interior, exterior } => {
                    current_state.current_inside_medium = Some(interior);
                    current_state.current_outside_medium = Some(exterior);
                }
            }
        }

        debug_assert!(states_stack.is_empty());
        debug_assert!(is_world_block);

        Ok(scene)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use tempdir::TempDir;

    #[test]
    fn test_includes() -> Result<()> {
        let temp_dir = TempDir::new("pbrt-includes-")?;
        let temp_path = temp_dir.path();

        fs::write(temp_path.join("1.pbrt"), "Shape \"sphere\"")?;
        fs::write(temp_path.join("2.pbrt"), "Include \"1.pbrt\" ")?;
        fs::write(temp_path.join("3.pbrt"), "Include \"2.pbrt\" ")?;
        fs::write(temp_path.join("4.pbrt"), "Include \"3.pbrt\" ")?;

        fs::write(
            temp_path.join("main.pbrt"),
            r#"
WorldBegin

Include "4.pbrt" # Include file with nexted includes
Include "1.pbrt" # Include shap directly

        "#,
        )?;

        let scene = Scene::from_file(temp_path.join("main.pbrt"))?;

        debug_assert_eq!(scene.shapes.len(), 2);

        Ok(())
    }

    #[test]
    fn test_include_gzip_curve() -> Result<()> {
        use std::io::Write;
        let temp_dir = TempDir::new("pbrt-gzip-")?;
        let temp_path = temp_dir.path();
        let file = fs::File::create(temp_path.join("hair.pbrt.gz"))?;
        let mut encoder = flate2::write::GzEncoder::new(file, flate2::Compression::default());
        encoder.write_all(
            br#"Shape "curve" "string type" [ "cylinder" ]
"point3 P" [ 0 0 0 1 0 0 2 0 0 3 0 0 ] "float width0" [ 0.5 ] "float width1" [ 0.25 ]
Shape "curve" "point3 P" [ 0 0 0 1 0 0 2 0 0 3 0 0 ] "float width" 0.1"#,
        )?;
        encoder.finish()?;
        let scene = Scene::load("WorldBegin\nInclude \"hair.pbrt.gz\"", Some(temp_path))?;
        assert_eq!(scene.shapes.len(), 2);
        let Shape::Curve {
            ty,
            basis,
            degree,
            positions,
            width0,
            width1,
            ..
        } = &scene.shapes[0].params
        else {
            panic!("not a curve");
        };
        assert_eq!((ty.as_str(), basis.as_str()), ("cylinder", "bezier"));
        assert_eq!((*degree, positions.len()), (3, 12));
        assert_eq!((*width0, *width1), (0.5, 0.25));
        let Shape::Curve {
            ty, width0, width1, ..
        } = &scene.shapes[1].params
        else {
            panic!("not a curve");
        };
        assert_eq!(ty, "flat");
        assert_eq!((*width0, *width1), (0.1, 0.1));
        Ok(())
    }

    #[test]
    fn test_rotate_in_degrees() -> Result<()> {
        let data = r#"
WorldBegin
Rotate 90 0 0 2
Shape "sphere"
        "#;
        let scene = Scene::load(data, None)?;
        // rotating x-axis by 90 degrees around z-axis gives y-axis
        let x = scene.shapes[0].transform.transform_vector3(Vec3::X);
        assert!((x - Vec3::Y).length() < 1.0e-6, "{x:?}");
        Ok(())
    }

    #[test]
    fn test_homogeneous_medium() -> Result<()> {
        let data = r#"
MakeNamedMedium "fog" "string type" "homogeneous"
    "rgb sigma_a" [ 0.1 0.2 0.3 ] "rgb sigma_s" [ 1 2 3 ]
    "float scale" [ 0.5 ] "float g" 0.8
MediumInterface "" "fog"
Camera "perspective"
WorldBegin
LightSource "infinite"
AttributeBegin
    Attribute "medium" "float g" 0.3 "float scale" 2
    MakeNamedMedium "glow" "string type" [ "homogeneous" ] "float g" -0.5 "rgb Le" [ 1 1 1 ]
    MediumInterface "glow" "fog"
    Shape "sphere"
    MediumInterface "glow"
    Shape "sphere"
AttributeEnd
Shape "sphere"
MediumInterface "" ""
Shape "sphere"
        "#;
        let scene = Scene::load(data, None)?;
        assert_eq!(scene.mediums.len(), 2);
        let Medium::Homogeneous {
            sigma_a,
            sigma_s,
            scale,
            g,
            le,
            ..
        } = &scene.mediums[0].params
        else {
            panic!("not a homogeneous medium");
        };
        assert_eq!((*sigma_a, *sigma_s), ([0.1, 0.2, 0.3], [1.0, 2.0, 3.0]));
        assert_eq!((*scale, *g), (0.5, 0.8));
        assert!(le.is_none());
        // default values, and `Attribute` overridden by the parameter given directly
        let Medium::Homogeneous {
            sigma_a,
            sigma_s,
            scale,
            g,
            le,
            le_scale,
        } = &scene.mediums[1].params
        else {
            panic!("not a homogeneous medium");
        };
        assert_eq!((*sigma_a, *sigma_s), ([1.0; 3], [1.0; 3]));
        assert_eq!((*scale, *g, *le_scale), (2.0, -0.5, 1.0));
        assert!(le.is_some());

        assert_eq!(scene.camera.unwrap().medium_index, Some(0));
        assert_eq!(scene.lights[0].medium_index, Some(0));
        let interfaces: Vec<_> = scene
            .shapes
            .iter()
            .map(|s| (s.inside_medium_index, s.outside_medium_index))
            .collect();
        assert_eq!(
            interfaces,
            [
                (Some(1), Some(0)),
                (Some(1), Some(1)),
                (None, Some(0)),
                (None, None)
            ]
        );
        Ok(())
    }

    #[test]
    fn test_cloud_medium() -> Result<()> {
        let data = r#"
WorldBegin
LightSource "infinite" "string filename" "sky.exr" "float scale" 8
Translate 1 2 3
MakeNamedMedium "c" "string type" "cloud"
    "spectrum sigma_s" [200 10 900 10] "spectrum sigma_a" [200 .01 900 .01]
    "float density" 2 "point3 p1" [ 1 2 1 ]
        "#;
        let scene = Scene::load(data, None)?;
        assert!(matches!(&scene.lights[0].params, Light::Infinite { scale, .. } if *scale == 8.0));
        assert_eq!(
            scene.mediums[0].transform,
            Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0))
        );
        let Medium::Cloud {
            sigma_a,
            sigma_s,
            g,
            density,
            wispiness,
            frequency,
            p0,
            p1,
        } = &scene.mediums[0].params
        else {
            panic!("not a cloud");
        };
        assert_eq!((*sigma_a, *sigma_s), ([0.01; 3], [10.0; 3]));
        assert_eq!((*g, *density, *wispiness, *frequency), (0.0, 2.0, 1.0, 5.0));
        assert_eq!((*p0, *p1), ([0.0; 3], [1.0, 2.0, 1.0]));
        Ok(())
    }

    #[test]
    fn test_medium_errors() {
        let load = |data: &str| Scene::load(&format!("WorldBegin\n{data}"), None);
        // not defined
        let res = load(r#"MediumInterface "foo" "" Shape "sphere""#);
        assert!(matches!(res, Err(Error::NotFound)));
        // not supported yet
        let res =
            load(r#"MakeNamedMedium "a" "string type" "homogeneous" "string preset" "Ketchup""#);
        assert!(matches!(res, Err(Error::UnsupportedMediumPreset)));
        let res = load(
            r#"MakeNamedMedium "a" "string type" "homogeneous" "spectrum sigma_a" [ 200 1 900 2 ]"#,
        );
        assert!(matches!(res, Err(Error::InvalidParamType)));
        let scene = load(r#"MakeNamedMedium "a" "string type" "nanovdb""#).unwrap();
        assert!(matches!(&scene.mediums[0].params, Medium::Unsupported { ty } if ty == "nanovdb"));
    }

    #[test]
    fn test_staircase2_medium() -> Result<()> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../asset/staircase2/scene-v4.pbrt"
        );
        let scene = Scene::from_file(path)?;
        let Medium::Homogeneous {
            sigma_a, sigma_s, ..
        } = &scene.mediums[0].params
        else {
            panic!("not a homogeneous medium");
        };
        assert_eq!((*sigma_a, *sigma_s), ([0.5, 0.2, 0.4], [0.0; 3]));
        // only the green glass has the medium
        let shapes: Vec<_> = scene
            .shapes
            .iter()
            .filter(|s| s.inside_medium_index.is_some())
            .collect();
        assert_eq!(shapes.len(), 1);
        assert!(
            matches!(&shapes[0].params, Shape::PlyMesh { filename } if filename.contains("Mesh014"))
        );
        assert!(scene
            .shapes
            .iter()
            .all(|s| s.outside_medium_index.is_none()));
        Ok(())
    }

    #[test]
    fn test_instancing() -> Result<()> {
        let data = r#"
WorldBegin

ObjectBegin "foo"
Shape "sphere"
Shape "sphere"
ObjectEnd

ObjectInstance "foo"
Translate 1 0 0
ObjectInstance "foo"
        "#;

        let scene = Scene::load(data, None)?;

        assert_eq!(scene.shapes.len(), 2);

        assert!(matches!(scene.shapes[0].params, Shape::Sphere { .. }));
        assert!(matches!(scene.shapes[0].params, Shape::Sphere { .. }));

        assert_eq!(scene.objects.len(), 1);

        let object = &scene.objects[0];
        assert_eq!(&object.name, "foo");
        assert_eq!(object.shape_start, Some(0));
        assert_eq!(object.shape_count, 2);

        assert_eq!(scene.instances.len(), 2);

        let inst1 = &scene.instances[0];
        assert_eq!(inst1.object_index, 0);

        let inst2 = &scene.instances[1];
        assert_eq!(inst1.object_index, 0);
        assert_ne!(inst1.instance_to_world, inst2.instance_to_world);

        Ok(())
    }
}
