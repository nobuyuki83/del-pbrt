use anyhow::anyhow;
use itertools::Itertools;
use std::fs::File;
use std::io::BufReader;

pub struct Pfm {
    pub data: Vec<f32>,
    pub w: usize,
    pub h: usize,
    pub channels: usize,
    pub little_endian: bool,
}

impl Pfm {
    pub fn read_from<P: AsRef<std::path::Path>>(path: P) -> anyhow::Result<Pfm> {
        use std::io::BufRead;
        use std::io::Read;
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);

        let mut header = String::new();
        reader.read_line(&mut header)?;
        let header = header.trim();

        let channels = match header {
            "PF" => 3, // color image
            "Pf" => 1, // grayscale image
            _ => return Err(anyhow!("Invalid header of Pfm")),
        };

        let mut dimensions = String::new();
        reader.read_line(&mut dimensions)?;
        let dims = dimensions.split_whitespace().collect_vec();

        if dims.len() != 2 {
            return Err(anyhow!("Invalid dimensions format"));
        }

        let w: usize = dims[0]
            .parse()
            .map_err(|_| anyhow!("Invalid width: {}", dims[0]))?;
        let h: usize = dims[1]
            .parse()
            .map_err(|_| anyhow!("Invalid height: {}", dims[1]))?;

        // scale factor, little endian if scale is negative
        let mut scale_line = String::new();
        reader.read_line(&mut scale_line)?;
        let scale: f32 = scale_line
            .trim()
            .parse()
            .map_err(|_| anyhow!("Invalid scale factor: {}", scale_line.trim()))?;

        let little_endian = scale < 0.0;

        // binary data
        let data_size = w * h * channels;
        let mut buffer = vec![0u8; data_size * 4]; // 4 bytes per f32
        reader.read_exact(&mut buffer)?;

        // convert bytes to f32 values
        let mut data = Vec::with_capacity(data_size);
        for &bytes in buffer.as_chunks::<4>().0 {
            let value = if little_endian {
                f32::from_le_bytes(bytes)
            } else {
                f32::from_be_bytes(bytes)
            };
            data.push(value);
        }

        Ok(Pfm {
            data,
            w,
            h,
            channels,
            little_endian: true,
        })
    }
}

/// CIE xy chromaticities of the red, green, blue and white of sRGB
const SRGB_CHROMATICITIES: [[f64; 2]; 4] =
    [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06], [0.3127, 0.3290]];

/// matrix (column-major) to convert linear RGB to XYZ
/// * `chromaticities` - CIE xy of the red, green, blue and white
fn matrix_rgb2xyz(chromaticities: &[[f64; 2]; 4]) -> [f64; 9] {
    use del_geo_core::mat3_col_major;
    // XYZ of the primaries and the white with the brightness (i.e., Y) of one for the white
    let [r, g, b, w] = chromaticities.map(|[x, y]| [x / y, 1., (1. - x - y) / y]);
    let primaries = [r[0], r[1], r[2], g[0], g[1], g[2], b[0], b[1], b[2]];
    let inverse = mat3_col_major::try_inverse(&primaries).unwrap();
    let scale = mat3_col_major::mult_vec(&inverse, &w);
    std::array::from_fn(|i| primaries[i] * scale[i / 3])
}

/// Matrix (column-major) for the white balance of linear sRGB, which makes the daylight of
/// the color temperature white, by the Bradford chromatic adaptation
/// * `temperature` - color temperature in kelvin, from 4000 to 25000
pub fn matrix_white_balance(temperature: f32) -> [f32; 9] {
    use del_geo_core::mat3_col_major;
    assert!((4000. ..=25000.).contains(&temperature));
    // chromaticity of the CIE standard illuminant D
    let t = 1.0e3 / temperature as f64;
    let x = if temperature <= 7000. {
        ((-4.6070 * t + 2.9678) * t + 0.09911) * t + 0.244063
    } else {
        ((-2.0064 * t + 1.9018) * t + 0.24748) * t + 0.237040
    };
    let y = (-3. * x + 2.870) * x - 0.275;
    const XYZ2LMS: [f64; 9] = [
        0.8951, -0.7502, 0.0389, 0.2664, 1.7135, -0.0685, -0.1614, 0.0367, 1.0296,
    ];
    let white2lms =
        |[x, y]: [f64; 2]| mat3_col_major::mult_vec(&XYZ2LMS, &[x / y, 1., (1. - x - y) / y]);
    let lms_from = white2lms([x, y]);
    let lms_to = white2lms(SRGB_CHROMATICITIES[3]);
    let scale = mat3_col_major::from_diagonal(&std::array::from_fn(|i| lms_to[i] / lms_from[i]));
    let srgb2lms =
        mat3_col_major::mult_mat_col_major(&XYZ2LMS, &matrix_rgb2xyz(&SRGB_CHROMATICITIES));
    let lms2srgb = mat3_col_major::try_inverse(&srgb2lms).unwrap();
    let m = mat3_col_major::mult_mat_col_major(&scale, &srgb2lms);
    mat3_col_major::mult_mat_col_major(&lms2srgb, &m).map(|v| v as f32)
}

/// Read an OpenEXR image as linear RGB with the sRGB primaries.
/// The colors are converted if other primaries (e.g., ACES) are specified in the file.
/// The white point is not adapted.
/// # Return
/// ((width, height), pix2rgb)
#[allow(clippy::type_complexity)]
pub fn read_exr_as_srgb<P: AsRef<std::path::Path>>(
    path: P,
) -> anyhow::Result<((usize, usize), Vec<[f32; 3]>)> {
    let path = path.as_ref();
    let meta = exr::meta::MetaData::read_from_file(path, false)
        .map_err(|e| anyhow!("{}: {e}", path.display()))?;
    let img = image::open(path)?.to_rgb32f();
    let img_shape = (img.width() as usize, img.height() as usize);
    let mut pix2rgb: Vec<[f32; 3]> = img.pixels().map(|p| p.0).collect();
    let chromaticities = meta
        .headers
        .first()
        .and_then(|h| h.shared_attributes.chromaticities);
    if let Some(c) = chromaticities {
        use del_geo_core::mat3_col_major;
        let c = [c.red, c.green, c.blue, c.white].map(|v| [v.x() as f64, v.y() as f64]);
        let xyz2srgb = mat3_col_major::try_inverse(&matrix_rgb2xyz(&SRGB_CHROMATICITIES)).unwrap();
        let rgb2srgb = mat3_col_major::mult_mat_col_major(&xyz2srgb, &matrix_rgb2xyz(&c));
        let rgb2srgb = rgb2srgb.map(|v| v as f32);
        for rgb in pix2rgb.iter_mut() {
            *rgb = mat3_col_major::mult_vec(&rgb2srgb, rgb);
        }
    }
    Ok((img_shape, pix2rgb))
}

/// Save linear RGB values as an 8-bit sRGB image
pub fn save_png(path: &str, img_shape: (usize, usize), img: &[f32]) -> anyhow::Result<()> {
    let to_srgb = |c: f32| {
        let c = c.clamp(0., 1.);
        let c = if c <= 0.0031308 {
            12.92 * c
        } else {
            1.055 * c.powf(1. / 2.4) - 0.055
        };
        (c * 255. + 0.5) as u8
    };
    let buf: Vec<u8> = img.iter().map(|&c| to_srgb(c)).collect();
    let (width, height) = (img_shape.0 as u32, img_shape.1 as u32);
    image::save_buffer(path, &buf, width, height, image::ColorType::Rgb8)?;
    Ok(())
}

#[test]
fn test_matrix_white_balance() {
    use del_geo_core::mat3_col_major::mult_vec;
    // the white of sRGB is D65, whose color temperature is about 6504K
    for v in mult_vec(&matrix_white_balance(6504.), &[1.; 3]) {
        assert!((v - 1.).abs() < 2.0e-3, "{v}");
    }
    // adapting to warm light makes the image bluish
    let [r, _, b] = mult_vec(&matrix_white_balance(5000.), &[1.; 3]);
    assert!(r < 0.95 && b > 1.05, "{r} {b}");
}

#[test]
fn test_matrix_rgb2xyz() {
    // the well-known matrix of sRGB
    let expected = [
        [0.4124, 0.2126, 0.0193],
        [0.3576, 0.7152, 0.1192],
        [0.1805, 0.0722, 0.9505],
    ];
    let actual = matrix_rgb2xyz(&SRGB_CHROMATICITIES);
    for (a, e) in actual.iter().zip(expected.as_flattened()) {
        assert!((a - e).abs() < 2.0e-4, "{a} {e}");
    }
}
