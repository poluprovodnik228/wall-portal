use glam::{Mat3, Mat4, Vec2, Vec3, Vec4};

/// Computes an asymmetric right-handed off-axis perspective matrix (wgpu `[0, 1]` depth)
/// whose frustum passes strictly through the physical window rectangle at `z = 0`.
pub fn off_axis_view_proj(eye: Vec3, portal_w: f32, portal_h: f32, near: f32, far: f32) -> Mat4 {
    let eye = if eye.x.is_finite() && eye.y.is_finite() && eye.z.is_finite() {
        Vec3::new(
            eye.x.clamp(-100.0, 100.0),
            eye.y.clamp(-100.0, 100.0),
            eye.z.clamp(0.2, 1e4),
        )
    } else {
        Vec3::new(0.0, 0.0, 2.0)
    };
    let portal_w = if portal_w.is_finite() {
        portal_w.clamp(0.1, 100.0)
    } else {
        1.0
    };
    let portal_h = if portal_h.is_finite() {
        portal_h.clamp(0.1, 100.0)
    } else {
        1.0
    };
    let near = if near.is_finite() && near > 0.0 {
        near
    } else {
        0.05
    };
    let far = if far.is_finite() {
        far.max(near + 1.0)
    } else {
        near + 1.0
    };
    let matrix = off_axis_matrix(eye, portal_w, portal_h, near, far);
    if matrix.to_cols_array().iter().all(|v| v.is_finite()) {
        matrix
    } else {
        let fallback = off_axis_matrix(Vec3::new(0.0, 0.0, 2.0), 1.0, 1.0, 0.05, 600.0);
        if fallback.to_cols_array().iter().all(|v| v.is_finite()) {
            fallback
        } else {
            Mat4::IDENTITY
        }
    }
}

fn off_axis_matrix(eye: Vec3, portal_w: f32, portal_h: f32, near: f32, far: f32) -> Mat4 {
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
pub fn try_compute_homography_to_unit_square(dst: [Vec2; 4]) -> Option<Mat3> {
    if dst
        .iter()
        .any(|p| !p.x.is_finite() || !p.y.is_finite())
    {
        return None;
    }
    for i in 0..4 {
        for j in (i + 1)..4 {
            if (dst[i] - dst[j]).length_squared() < 1e-12 {
                return None;
            }
        }
    }
    let mut twice_area = 0.0_f64;
    for i in 0..4 {
        let p = dst[i];
        let q = dst[(i + 1) % 4];
        twice_area += p.x as f64 * q.y as f64 - p.y as f64 * q.x as f64;
    }
    if !twice_area.is_finite() || twice_area.abs() < 1e-12 {
        return None;
    }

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
        if !max_val.is_finite() || max_val < 1e-9 {
            return None;
        }
        if max_row != col {
            a.swap(col, max_row);
            b.swap(col, max_row);
        }

        let pivot = a[col][col];
        if !pivot.is_finite() || pivot.abs() < 1e-12 {
            return None;
        }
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

    if b.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let cast = [
        b[0] as f32,
        b[3] as f32,
        b[6] as f32,
        b[1] as f32,
        b[4] as f32,
        b[7] as f32,
        b[2] as f32,
        b[5] as f32,
        1.0_f32,
    ];
    if cast.iter().any(|v| !v.is_finite()) {
        return None;
    }
    // Column-major Mat3 from row-major homography coefficients
    Some(Mat3::from_cols(
        Vec3::new(cast[0], cast[1], cast[2]),
        Vec3::new(cast[3], cast[4], cast[5]),
        Vec3::new(cast[6], cast[7], cast[8]),
    ))
}

/// Convenience wrapper returning identity for degenerate input (kept for
/// callers/tests that want a total function).
pub fn compute_homography_to_unit_square(dst: [Vec2; 4]) -> Mat3 {
    try_compute_homography_to_unit_square(dst).unwrap_or(Mat3::IDENTITY)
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

fn finite_vec3(v: Vec3, fallback: Vec3) -> Vec3 {
    if v.x.is_finite() && v.y.is_finite() && v.z.is_finite() {
        v
    } else {
        fallback
    }
}

pub fn compute_atmosphere(sun_strength: f32) -> Atmosphere {
    let t = if sun_strength.is_finite() {
        sun_strength.clamp(0.0, 1.0)
    } else {
        0.0
    };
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
        sun_dir: finite_vec3(sun_dir, Vec3::Z),
        zenith_color: finite_vec3(zenith_color, night_zenith),
        horizon_color: finite_vec3(horizon_color, night_horizon),
        sunset_factor: if sunset_factor.is_finite() {
            sunset_factor
        } else {
            0.0
        },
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

    #[test]
    fn off_axis_sanitizes_nonfinite_and_out_of_range_inputs() {
        let vp = off_axis_view_proj(
            Vec3::new(f32::NAN, f32::INFINITY, -5.0),
            f32::NAN,
            f32::INFINITY,
            f32::NAN,
            f32::NAN,
        );
        assert!(vp.to_cols_array().iter().all(|v| v.is_finite()));
        let defaulted =
            off_axis_view_proj(Vec3::new(0.0, 0.0, 2.0), 1.0, 1.0, 0.05, 1.05);
        assert_eq!(vp, defaulted);

        let extreme = off_axis_view_proj(
            Vec3::new(1e9, -1e9, 1e9),
            0.0,
            -3.0,
            -1.0,
            -5.0,
        );
        assert!(extreme.to_cols_array().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn homography_rejects_nonfinite_and_degenerate_quads() {
        let nan_quad = [
            Vec2::new(f32::NAN, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 1.0),
        ];
        assert_eq!(compute_homography_to_unit_square(nan_quad), Mat3::IDENTITY);

        let collapsed = [
            Vec2::new(0.5, 0.5),
            Vec2::new(0.5, 0.5),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 1.0),
        ];
        assert_eq!(
            compute_homography_to_unit_square(collapsed),
            Mat3::IDENTITY
        );

        let collinear = [
            Vec2::new(0.0, 0.0),
            Vec2::new(0.5, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.5, 0.0),
        ];
        assert_eq!(
            compute_homography_to_unit_square(collinear),
            Mat3::IDENTITY
        );
    }

    #[test]
    fn atmosphere_handles_nan_sun_strength() {
        let a = compute_atmosphere(f32::NAN);
        let zero = compute_atmosphere(0.0);
        assert!(a.sun_dir.x.is_finite() && a.sun_dir.y.is_finite() && a.sun_dir.z.is_finite());
        assert_eq!(a.sun_dir, zero.sun_dir);
        assert_eq!(a.zenith_color, zero.zenith_color);
        assert_eq!(a.horizon_color, zero.horizon_color);
        assert_eq!(a.sunset_factor, zero.sunset_factor);
    }
}
