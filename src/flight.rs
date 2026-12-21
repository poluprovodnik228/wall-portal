//! Camera flight helpers shared by the 3D worlds.
//!
//! Pure math so the movement directions and damping can be unit tested
//! without a window: input axes, the camera basis for the rotated worlds
//! (BlueMap, Village), the world-space basis for the scene-rotation worlds
//! (Ruins/Tunnel) and exponential acceleration/braking.

use glam::{Mat4, Vec3};
use std::collections::HashSet;
use winit::keyboard::KeyCode;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FlyInput {
    /// +1 = W (forward), -1 = S (backward).
    pub forward: f32,
    /// +1 = D (right), -1 = A (left).
    pub right: f32,
    /// +1 = Space/E (up), -1 = Shift/Q (down).
    pub up: f32,
}

impl FlyInput {
    pub fn from_held(held: &HashSet<KeyCode>) -> Self {
        let axis = |pos: &[KeyCode], neg: &[KeyCode]| -> f32 {
            let p = pos.iter().any(|k| held.contains(k));
            let n = neg.iter().any(|k| held.contains(k));
            (p as i32 - n as i32) as f32
        };
        Self {
            forward: axis(&[KeyCode::KeyW], &[KeyCode::KeyS]),
            right: axis(&[KeyCode::KeyD], &[KeyCode::KeyA]),
            up: axis(
                &[KeyCode::Space, KeyCode::KeyE],
                &[KeyCode::ShiftLeft, KeyCode::ShiftRight, KeyCode::KeyQ],
            ),
        }
    }

    pub fn active(&self) -> bool {
        self.forward != 0.0 || self.right != 0.0 || self.up != 0.0
    }
}

/// True for any key that drives camera flight.
pub fn is_flight_key(code: KeyCode) -> bool {
    matches!(
        code,
        KeyCode::KeyW
            | KeyCode::KeyA
            | KeyCode::KeyS
            | KeyCode::KeyD
            | KeyCode::Space
            | KeyCode::ShiftLeft
            | KeyCode::ShiftRight
            | KeyCode::KeyE
            | KeyCode::KeyQ
    )
}

fn camera_eye(eye: Vec3) -> Vec3 {
    Vec3::new(eye.x, eye.y, eye.z.max(0.2))
}

/// World-space view ray through the window centre: the camera is at `eye`
/// looking at the portal plane at `z = 0`, so the centre ray is `-eye`
/// (the same ray `village_focus_pos` uses). Falls back to `-Z`.
pub fn centre_ray(eye: Vec3) -> Vec3 {
    let eye = camera_eye(eye);
    if eye.length_squared() < 1e-6 {
        Vec3::NEG_Z
    } else {
        (-eye).normalize()
    }
}

/// Camera basis for the yaw/pitch worlds (BlueMap, Village).
///
/// The world model matrix contains `Rx(-pitch) * Ry(-yaw)` mapping model
/// space to camera-aligned space; the camera looks along `-Z` there. The
/// inverse rotation maps the view axes back to model-space axes:
/// - `forward`: the actual centre ray through the portal (so W follows what
///   is centred on screen even while the user's eye is offset by tracking),
/// - `right`: horizontal screen right,
/// - `up`: camera-local up (so Space climbs instead of drifting along the
///   portal normal when pitched).
pub fn look_basis(yaw_deg: f32, pitch_deg: f32, eye: Vec3) -> (Vec3, Vec3, Vec3) {
    let rot = Mat4::from_rotation_x(-pitch_deg.to_radians())
        * Mat4::from_rotation_y(-yaw_deg.to_radians());
    let inv = rot.inverse();
    (
        inv.transform_vector3(centre_ray(eye)).normalize_or_zero(),
        inv.transform_vector3(Vec3::X).normalize_or_zero(),
        inv.transform_vector3(Vec3::Y).normalize_or_zero(),
    )
}

/// World-space basis for Ruins/Tunnel. The scene is rotated around the portal
/// while the camera stays fixed, and `fly_offset` is a world-space
/// translation applied after that rotation. Moving the camera forward always
/// shifts the scene along the world centre ray regardless of yaw; the old
/// code rotated the translation by yaw, so W moved sideways once turned.
pub fn world_basis(eye: Vec3) -> (Vec3, Vec3, Vec3) {
    let forward = centre_ray(eye);
    let right = forward.cross(Vec3::Y).normalize_or_zero();
    (forward, right, Vec3::Y)
}

/// Target velocity from the input axes. Diagonals are normalised so W+D is
/// not 1.41x faster than W alone.
pub fn target_direction(input: FlyInput, forward: Vec3, right: Vec3, up: Vec3) -> Vec3 {
    let mut d = forward * input.forward + right * input.right + up * input.up;
    let len = d.length();
    if len > 1.0 + 1e-4 {
        d /= len;
    }
    d
}

/// Exponential velocity damping: fast approach while flying, slightly softer
/// braking when keys are released. Frame-rate independent.
pub fn damp_velocity(current: Vec3, target: Vec3, dt: f32, accel: f32, brake: f32) -> Vec3 {
    let active = target.length_squared() > 1e-8;
    let rate = if active { accel } else { brake };
    let k = 1.0 - (-rate * dt.max(0.0)).exp();
    current + (target - current) * k
}

/// Camera speed in world metres per second. The model-space worlds divide by
/// their model scale so flight stays independent of the zoom/scale sliders
/// (Village used to be ~5x faster than every other world, BlueMap slowed down
/// at small scales). `fov_scale` keeps the on-screen speed consistent when
/// the window FOV is zoomed.
pub fn fly_speed(world: crate::renderer::WorldKind, fov_scale: f32, model_scale: f32) -> f32 {
    use crate::renderer::WorldKind;
    let zoom = fov_scale.clamp(0.3, 3.0);
    match world {
        WorldKind::BlueMap => 3.0 * zoom / model_scale.max(0.01),
        WorldKind::Village => 2.6 * zoom / model_scale.max(0.05),
        WorldKind::Voxel | WorldKind::Neon => 3.0 * zoom,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Vec3, b: Vec3) -> bool {
        (a - b).length() < 1e-4
    }

    #[test]
    fn input_axes_from_held_keys() {
        let mut held = HashSet::new();
        held.insert(KeyCode::KeyW);
        held.insert(KeyCode::KeyD);
        held.insert(KeyCode::Space);
        let i = FlyInput::from_held(&held);
        assert_eq!(
            i,
            FlyInput {
                forward: 1.0,
                right: 1.0,
                up: 1.0
            }
        );
        held.clear();
        held.insert(KeyCode::KeyS);
        held.insert(KeyCode::ShiftLeft);
        let i = FlyInput::from_held(&held);
        assert_eq!(
            i,
            FlyInput {
                forward: -1.0,
                right: 0.0,
                up: -1.0
            }
        );
        assert!(i.active());
        assert!(!FlyInput::default().active());
    }

    #[test]
    fn look_basis_uses_centre_ray_and_camera_up() {
        let eye = Vec3::new(0.0, 0.0, 2.0);
        let (f, r, u) = look_basis(0.0, 0.0, eye);
        assert!(close(f, Vec3::NEG_Z));
        assert!(close(r, Vec3::X));
        assert!(close(u, Vec3::Y));

        // With the eye offset sideways, forward follows the portal centre ray.
        let (f, _, _) = look_basis(0.0, 0.0, Vec3::new(0.5, 0.0, 2.0));
        let expected = Vec3::new(-0.5, 0.0, -2.0).normalize();
        assert!(close(f, expected));

        // Pitch tilts forward and up, right stays horizontal.
        let (down, r, _) = look_basis(0.0, -12.0, eye);
        assert!(down.y < -0.15 && down.z < -0.9);
        assert!(r.y.abs() < 1e-5);
        let (_, _, up) = look_basis(0.0, 12.0, eye);
        assert!(up.y > 0.9);
        // Space follows the rotated model-space up (`rot^-1 * world Y`), not
        // raw model Y: with pitch -14° the old raw-Y step drifted ~24% along
        // the portal normal instead of rising straight up in the world.
        let (_, _, up) = look_basis(0.0, -14.0, eye);
        assert!(up.z < -0.2, "pitched -14°, up must compensate in Z: {up:?}");
        assert!(up.y > 0.9);

        let (f, r, u) = look_basis(37.0, -25.0, eye);
        assert!((f.length() - 1.0).abs() < 1e-5);
        assert!((r.length() - 1.0).abs() < 1e-5);
        assert!((u.length() - 1.0).abs() < 1e-5);
        assert!(f.dot(r).abs() < 1e-5 && f.dot(u).abs() < 1e-5 && r.dot(u).abs() < 1e-5);
        assert!(r.y.abs() < 1e-5);
    }

    #[test]
    fn world_basis_ignores_yaw() {
        // Ruins/Tunnel: forward always follows the world centre ray, so W
        // keeps moving into the scene after turning.
        let eye = Vec3::new(0.0, 0.0, 2.0);
        let (f, r, u) = world_basis(eye);
        assert!(close(f, Vec3::NEG_Z));
        assert!(close(r, Vec3::X));
        assert!(close(u, Vec3::Y));
        // Fly offset is the inverse of camera motion.
        assert!((-f).z > 0.0);
    }

    #[test]
    fn diagonals_are_normalised() {
        let (f, r, u) = world_basis(Vec3::new(0.0, 0.0, 2.0));
        let d = target_direction(
            FlyInput {
                forward: 1.0,
                right: 1.0,
                up: 1.0,
            },
            f,
            r,
            u,
        );
        assert!((d.length() - 1.0).abs() < 1e-4);
        let d = target_direction(
            FlyInput {
                forward: 1.0,
                right: 0.0,
                up: 0.0,
            },
            f,
            r,
            u,
        );
        assert!(close(d, f));
    }

    #[test]
    fn damping_accelerates_and_brakes_smoothly() {
        let dt = 1.0 / 60.0;
        let mut v = Vec3::ZERO;
        let target = Vec3::new(0.0, 0.0, -10.0);
        for _ in 0..60 {
            v = damp_velocity(v, target, dt, 12.0, 10.0);
        }
        assert!(
            (v.z + 10.0).abs() < 0.01,
            "should reach target speed in 1 s: {v:?}"
        );
        // One frame of braking keeps ~85% of speed, not an instant stop.
        let braked = damp_velocity(v, Vec3::ZERO, dt, 12.0, 10.0);
        assert!(braked.z < 0.0 && braked.z > v.z * 0.95 && braked.z < v.z * 0.75,
            "brake={braked:?}");
        // Frame-rate independent: 120 half-steps == 60 full steps.
        let mut v2 = Vec3::ZERO;
        for _ in 0..120 {
            v2 = damp_velocity(v2, target, dt * 0.5, 12.0, 10.0);
        }
        assert!((v2 - v).length() < 0.05, "{v2:?} vs {v:?}");
    }

    #[test]
    fn fly_speed_is_scale_invariant_in_world_units() {
        use crate::renderer::WorldKind;
        // Village: 2.6 world m/s at any model scale.
        let s1 = fly_speed(WorldKind::Village, 1.0, 0.2);
        let s2 = fly_speed(WorldKind::Village, 1.0, 0.4);
        assert!((s1 * 0.2 - s2 * 0.4).abs() < 1e-4);
        assert!((s1 * 0.2 - 2.6).abs() < 1e-3);
        assert!(fly_speed(WorldKind::Village, 2.0, 0.2) > s1);
        // BlueMap: also scale-invariant in world metres.
        let b1 = fly_speed(WorldKind::BlueMap, 1.0, 0.08);
        let b2 = fly_speed(WorldKind::BlueMap, 1.0, 0.25);
        assert!((b1 * 0.08 - b2 * 0.25).abs() < 1e-4);
        // Ruins/Tunnel: fly_offset is already in world units.
        assert!((fly_speed(WorldKind::Voxel, 1.0, 0.25) - 3.0).abs() < 1e-4);
    }

    #[test]
    fn flight_keys_recognised() {
        assert!(is_flight_key(KeyCode::KeyW));
        assert!(is_flight_key(KeyCode::Space));
        assert!(!is_flight_key(KeyCode::KeyR));
    }
}
