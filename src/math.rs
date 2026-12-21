use glam::{Mat3, Mat4, Vec2, Vec3, Vec4};

/// Computes an asymmetric right-handed off-axis perspective matrix (wgpu `[0, 1]` depth)
/// whose frustum passes strictly through the physical window rectangle at `z = 0`.
pub fn off_axis_view_proj(eye: Vec3, portal_w: f32, portal_h: f32, near: f32, far: f32) -> Mat4 {
    let eye = Vec3::new(eye.x, eye.y, eye.z.max(0.2));
    let half_w = (portal_w * 0.5).max(0.1);
    let half_h = (portal_h * 0.5).max(0.1);
    let scale = near / eye.z;

    let left = (-half_w - eye.x) * scale;
    let right = (half_w - eye.x) * scale;
    let bottom = (-half_h - eye.y) * scale;
    let top = (half_h - eye.y) * scale;

    let inv_rl = 1.0 / (right - left);
    let inv_tb = 1.0 / (top - bottom);
    let inv_fn = 1.0 / (far - near);

    let proj = Mat4::from_cols(
        Vec4::new(2.0 * near * inv_rl, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0 * near * inv_tb, 0.0, 0.0),
        Vec4::new(
            (right + left) * inv_rl,
            (top + bottom) * inv_tb,
            -far * inv_fn,
            -1.0,
        ),
        Vec4::new(0.0, 0.0, -(far * near) * inv_fn, 0.0),
    );
    let view = Mat4::from_translation(-eye);
    proj * view
}

/// Solves an 8x8 linear system for the 2D projective homography mapping 4 destination
/// points `(x, y)` in `[0..1]` screen space to the unit square `(0,0),(1,0),(1,1),(0,1)`.
pub fn compute_homography_to_unit_square(dst: [Vec2; 4]) -> Mat3 {
    const SRC: [[f64; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let mut a = [[0.0_f64; 8]; 8];
    let mut b = [0.0_f64; 8];

    for i in 0..4 {
        let x = dst[i].x as f64;
        let y = dst[i].y as f64;
        let u = SRC[i][0];
        let v = SRC[i][1];

        a[i * 2] = [x, y, 1.0, 0.0, 0.0, 0.0, -x * u, -y * u];
        b[i * 2] = u;

        a[i * 2 + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -x * v, -y * v];
        b[i * 2 + 1] = v;
    }

    for col in 0..8 {
        let mut max_row = col;
        let mut max_val = a[col][col].abs();
        for row in (col + 1)..8 {
            let val = a[row][col].abs();
            if val > max_val {
                max_val = val;
                max_row = row;
            }
        }
        if max_val < 1e-9 {
            return Mat3::IDENTITY;
        }
        if max_row != col {
            a.swap(col, max_row);
            b.swap(col, max_row);
        }

        let pivot = a[col][col];
        for j in col..8 {
            a[col][j] /= pivot;
        }
        b[col] /= pivot;

        for row in 0..8 {
            if row == col {
                continue;
            }
            let factor = a[row][col];
            if factor == 0.0 {
                continue;
            }
            for j in col..8 {
                a[row][j] -= factor * a[col][j];
            }
            b[row] -= factor * b[col];
        }
    }

    // Column-major Mat3 from row-major homography coefficients
    Mat3::from_cols(
        Vec3::new(b[0] as f32, b[3] as f32, b[6] as f32),
        Vec3::new(b[1] as f32, b[4] as f32, b[7] as f32),
        Vec3::new(b[2] as f32, b[5] as f32, 1.0),
    )
}

#[derive(Clone, Copy, Debug)]
pub struct Atmosphere {
    pub sun_dir: Vec3,
    pub zenith_color: Vec3,
    pub horizon_color: Vec3,
    pub sunset_factor: f32,
}

fn srgb_hex(r: u8, g: u8, b: u8) -> Vec3 {
    Vec3::new(r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0)
}

pub fn compute_atmosphere(sun_strength: f32) -> Atmosphere {
    let t = sun_strength.clamp(0.0, 1.0);
    let sun_elev = -0.18 + t * 0.90;
    let sun_dir = Vec3::new(-0.42, sun_elev, -0.78).normalize();
    let day_factor = ((t - 0.08) / 0.52).clamp(0.0, 1.0);
    let sunset_factor = (-((t - 0.34) / 0.22).powi(2)).exp();

    let night_zenith = srgb_hex(5, 9, 22);
    let day_zenith = srgb_hex(58, 124, 224);
    let sunset_zenith = srgb_hex(35, 50, 92);
    let zenith_color = night_zenith
        .lerp(day_zenith, day_factor)
        .lerp(sunset_zenith, sunset_factor * 0.55);

    let night_horizon = srgb_hex(12, 20, 40);
    let day_horizon = srgb_hex(182, 219, 252);
    let sunset_horizon = srgb_hex(235, 131, 74);
    let horizon_color = night_horizon
        .lerp(day_horizon, day_factor)
        .lerp(sunset_horizon, sunset_factor * 0.72);

    Atmosphere {
        sun_dir,
        zenith_color,
        horizon_color,
        sunset_factor,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec4;

    #[test]
    fn off_axis_maps_portal_corners_to_ndc_bounds() {
        let vp = off_axis_view_proj(Vec3::new(0.4, -0.2, 2.0), 1.6, 1.1, 0.05, 600.0);
        let tr = vp * Vec4::new(0.8, 0.55, 0.0, 1.0);
        let bl = vp * Vec4::new(-0.8, -0.55, 0.0, 1.0);
        assert!((tr.x / tr.w - 1.0).abs() < 1e-4);
        assert!((tr.y / tr.w - 1.0).abs() < 1e-4);
        assert!((bl.x / bl.w + 1.0).abs() < 1e-4);
        assert!((bl.y / bl.w + 1.0).abs() < 1e-4);
    }

    #[test]
    fn homography_maps_trapezoid_corners_to_unit_square() {
        let dst = [
            Vec2::new(0.22, 0.10),
            Vec2::new(0.85, 0.18),
            Vec2::new(0.92, 0.88),
            Vec2::new(0.15, 0.82),
        ];
        let expected = [
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 1.0),
        ];
        let h = compute_homography_to_unit_square(dst);
        for i in 0..4 {
            let p = h * Vec3::new(dst[i].x, dst[i].y, 1.0);
            let uv = Vec2::new(p.x / p.z, p.y / p.z);
            assert!((uv - expected[i]).length() < 1e-4);
        }
    }
}
