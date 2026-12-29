//! Gradient noise, compatible with pbrt-v4
//!
//! The functions are ported from `src/pbrt/util/noise.cpp` of pbrt-v4
//! (Copyright (c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys, Apache License 2.0),
//! so that the procedural media (e.g., clouds) have the same shapes.

/// permutation of 0..256
#[rustfmt::skip]
const PERMUTATION: [u8; 256] = [
    151, 160, 137, 91, 90, 15, 131, 13, 201, 95, 96, 53, 194, 233, 7, 225,
    140, 36, 103, 30, 69, 142, 8, 99, 37, 240, 21, 10, 23, 190, 6, 148,
    247, 120, 234, 75, 0, 26, 197, 62, 94, 252, 219, 203, 117, 35, 11, 32,
    57, 177, 33, 88, 237, 149, 56, 87, 174, 20, 125, 136, 171, 168, 68, 175,
    74, 165, 71, 134, 139, 48, 27, 166, 77, 146, 158, 231, 83, 111, 229, 122,
    60, 211, 133, 230, 220, 105, 92, 41, 55, 46, 245, 40, 244, 102, 143, 54,
    65, 25, 63, 161, 1, 216, 80, 73, 209, 76, 132, 187, 208, 89, 18, 169,
    200, 196, 135, 130, 116, 188, 159, 86, 164, 100, 109, 198, 173, 186, 3, 64,
    52, 217, 226, 250, 124, 123, 5, 202, 38, 147, 118, 126, 255, 82, 85, 212,
    207, 206, 59, 227, 47, 16, 58, 17, 182, 189, 28, 42, 223, 183, 170, 213,
    119, 248, 152, 2, 44, 154, 163, 70, 221, 153, 101, 155, 167, 43, 172, 9,
    129, 22, 39, 253, 19, 98, 108, 110, 79, 113, 224, 232, 178, 185, 112, 104,
    218, 246, 97, 228, 251, 34, 242, 193, 238, 210, 144, 12, 191, 179, 162, 241,
    81, 51, 145, 235, 249, 14, 239, 107, 49, 192, 214, 31, 181, 199, 106, 157,
    184, 84, 204, 176, 115, 121, 50, 45, 127, 4, 150, 254, 138, 236, 205, 93,
    222, 114, 67, 29, 24, 72, 243, 141, 128, 195, 78, 66, 215, 61, 156, 180,
];

/// dot product between `d` and the pseudo-random gradient at the lattice point `(x, y, z)`
fn gradient(x: i32, y: i32, z: i32, d: &[f32; 3]) -> f32 {
    let perm = |i: i32| PERMUTATION[(i & 255) as usize] as i32;
    let h = perm(perm(perm(x) + y) + z) & 15;
    let u = if h < 8 || h == 12 || h == 13 {
        d[0]
    } else {
        d[1]
    };
    let v = if h < 4 || h == 12 || h == 13 {
        d[1]
    } else {
        d[2]
    };
    (if h & 1 != 0 { -u } else { u }) + (if h & 2 != 0 { -v } else { v })
}

/// Perlin noise, which is zero at the points with integer coordinates
pub fn perlin(p: &[f32; 3]) -> f32 {
    let base = p.map(f32::floor);
    let [ix, iy, iz] = base.map(|v| v as i32);
    let d: [f32; 3] = std::array::from_fn(|i| p[i] - base[i]);
    let corner = |i: i32, j: i32, k: i32| {
        let d = [d[0] - i as f32, d[1] - j as f32, d[2] - k as f32];
        gradient(ix + i, iy + j, iz + k, &d)
    };
    let lerp = |t: f32, a: f32, b: f32| (1. - t) * a + t * b;
    let [wx, wy, wz] = d.map(|t| t * t * t * (t * (t * 6. - 15.) + 10.));
    let edge = |j: i32, k: i32| lerp(wx, corner(0, j, k), corner(1, j, k));
    let face = |k: i32| lerp(wy, edge(0, k), edge(1, k));
    lerp(wz, face(0), face(1))
}

/// Gradient of `perlin` by the forward difference
pub fn perlin_gradient(p: &[f32; 3]) -> [f32; 3] {
    const DELTA: f32 = 0.01;
    let n = perlin(p);
    std::array::from_fn(|i| {
        let mut q = *p;
        q[i] += DELTA;
        (perlin(&q) - n) / DELTA
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_perlin() {
        assert_eq!(perlin(&[3., -5., 260.]), 0.);
        // continuous across the cell boundary, and periodic with the period of 256
        for i in 0..100 {
            let s = i as f32 * 0.37;
            let (p0, p1) = ([2. - 1.0e-4, s, -s], [2. + 1.0e-4, s, -s]);
            assert!((perlin(&p0) - perlin(&p1)).abs() < 1.0e-3);
            let (p0, p1) = (
                [0.25, 0.5, i as f32 + 0.5],
                [256.25, -255.5, i as f32 + 0.5],
            );
            assert!((perlin(&p0) - perlin(&p1)).abs() < 1.0e-5);
        }
    }
}
