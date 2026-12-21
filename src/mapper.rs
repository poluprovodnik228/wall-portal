use glam::Vec2;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SurfaceType {
    Quad,
    Polygon,
    Mask,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Point2 {
    pub x: f32,
    pub y: f32,
}

impl From<Point2> for Vec2 {
    fn from(p: Point2) -> Self {
        Vec2::new(p.x, p.y)
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct InputRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Default for InputRect {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            w: 1.0,
            h: 1.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Surface {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(rename = "type", default = "default_surface_type")]
    pub surface_type: SurfaceType,
    #[serde(default = "default_enabled")]
    pub enabled: bool,
    #[serde(default = "default_quad_points")]
    pub points: Vec<Point2>,
    #[serde(rename = "warpCorners", default = "default_warp_corners")]
    pub warp_corners: [Point2; 4],
    #[serde(default)]
    pub feather: f32,
    #[serde(default = "default_one")]
    pub brightness: f32,
    #[serde(default = "default_vignette")]
    pub vignette: f32,
    #[serde(default)]
    pub warmth: f32,
    #[serde(default = "default_one")]
    pub opacity: f32,
    #[serde(default)]
    pub flip_x: bool,
    #[serde(default)]
    pub flip_y: bool,
    #[serde(default)]
    pub uv_rot: u8,
    #[serde(rename = "inputRect", default)]
    pub input_rect: InputRect,
}

fn default_surface_type() -> SurfaceType {
    SurfaceType::Quad
}

fn default_enabled() -> bool {
    true
}

fn default_vignette() -> f32 {
    0.16
}

fn default_one() -> f32 {
    1.0
}

fn fullscreen_corners() -> [Point2; 4] {
    [
        Point2 { x: 0.0, y: 0.0 },
        Point2 { x: 1.0, y: 0.0 },
        Point2 { x: 1.0, y: 1.0 },
        Point2 { x: 0.0, y: 1.0 },
    ]
}

fn default_warp_corners() -> [Point2; 4] {
    fullscreen_corners()
}

fn default_quad_points() -> Vec<Point2> {
    fullscreen_corners().to_vec()
}

impl Surface {
    pub fn new_quad(id: String, name: String) -> Self {
        let pts = vec![
            Point2 { x: 0.0, y: 0.0 },
            Point2 { x: 1.0, y: 0.0 },
            Point2 { x: 1.0, y: 1.0 },
            Point2 { x: 0.0, y: 1.0 },
        ];
        Self {
            id,
            name,
            surface_type: SurfaceType::Quad,
            enabled: true,
            warp_corners: [pts[0], pts[1], pts[2], pts[3]],
            points: pts,
            feather: 0.0,
            brightness: 1.0,
            vignette: 0.16,
            warmth: 0.0,
            opacity: 1.0,
            flip_x: false,
            flip_y: false,
            uv_rot: 0,
            input_rect: InputRect::default(),
        }
    }

    pub fn new_mask(id: String, name: String) -> Self {
        let pts = vec![
            Point2 { x: 0.35, y: 0.35 },
            Point2 { x: 0.65, y: 0.35 },
            Point2 { x: 0.65, y: 0.65 },
            Point2 { x: 0.35, y: 0.65 },
        ];
        Self {
            id,
            name,
            surface_type: SurfaceType::Mask,
            enabled: true,
            warp_corners: [pts[0], pts[1], pts[2], pts[3]],
            points: pts,
            feather: 0.02,
            brightness: 1.0,
            vignette: 0.0,
            warmth: 0.0,
            opacity: 1.0,
            flip_x: false,
            flip_y: false,
            uv_rot: 0,
            input_rect: InputRect::default(),
        }
    }

    pub fn reset_fullscreen(&mut self) {
        self.surface_type = SurfaceType::Quad;
        let pts = vec![
            Point2 { x: 0.0, y: 0.0 },
            Point2 { x: 1.0, y: 0.0 },
            Point2 { x: 1.0, y: 1.0 },
            Point2 { x: 0.0, y: 1.0 },
        ];
        self.warp_corners = [pts[0], pts[1], pts[2], pts[3]];
        self.points = pts;
        self.input_rect = InputRect::default();
    }

    pub fn new_polygon(id: String, name: String) -> Self {
        let pts = vec![
            Point2 { x: 0.06, y: 0.06 },
            Point2 { x: 0.52, y: 0.06 },
            Point2 { x: 0.94, y: 0.48 },
            Point2 { x: 0.94, y: 0.94 },
            Point2 { x: 0.06, y: 0.94 },
        ];
        let warp = [
            Point2 { x: 0.06, y: 0.06 },
            Point2 { x: 0.94, y: 0.06 },
            Point2 { x: 0.94, y: 0.94 },
            Point2 { x: 0.06, y: 0.94 },
        ];
        Self {
            id,
            name,
            surface_type: SurfaceType::Polygon,
            enabled: true,
            points: pts,
            warp_corners: warp,
            feather: 0.0,
            brightness: 1.0,
            vignette: 0.16,
            warmth: 0.0,
            opacity: 1.0,
            flip_x: false,
            flip_y: false,
            uv_rot: 0,
            input_rect: InputRect::default(),
        }
    }

    pub fn sync_quad_warp(&mut self) {
        if matches!(self.surface_type, SurfaceType::Quad | SurfaceType::Mask) && self.points.len() == 4 {
            self.warp_corners = [
                self.points[0],
                self.points[1],
                self.points[2],
                self.points[3],
            ];
        }
    }

    pub fn fit_warp_to_bounds(&mut self) {
        if self.points.len() < 3 {
            return;
        }
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for p in &self.points {
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }
        if !min_x.is_finite()
            || !min_y.is_finite()
            || !max_x.is_finite()
            || !max_y.is_finite()
            || max_x <= min_x
            || max_y <= min_y
        {
            return;
        }
        self.warp_corners = [
            Point2 { x: min_x, y: min_y },
            Point2 { x: max_x, y: min_y },
            Point2 { x: max_x, y: max_y },
            Point2 { x: min_x, y: max_y },
        ];
    }

    pub fn triangulate_clip_space(&self) -> Vec<[f32; 4]> {
        const MAX_POINTS: usize = 64;
        const MAX_COORD: f32 = 1e6;
        if self.points.len() < 3 || self.points.len() > MAX_POINTS {
            return Vec::new();
        }
        if self.points.iter().any(|p| {
            !p.x.is_finite()
                || !p.y.is_finite()
                || p.x.abs() > MAX_COORD
                || p.y.abs() > MAX_COORD
        }) {
            return Vec::new();
        }
        let mut flat = Vec::with_capacity(self.points.len() * 2);
        for p in &self.points {
            flat.push(p.x as f64);
            flat.push(p.y as f64);
        }
        let indices = earcutr::earcut(&flat, &[], 2).unwrap_or_default();
        let mut verts = Vec::with_capacity(indices.len());
        for idx in indices {
            let Some(p) = self.points.get(idx) else {
                continue;
            };
            let v = [p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, p.x, p.y];
            if v.iter().all(|c| c.is_finite()) {
                verts.push(v);
            }
        }
        verts
    }
}

pub fn point_in_polygon(x: f32, y: f32, poly: &[Point2]) -> bool {
    let mut inside = false;
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut j = n - 1;
    for i in 0..n {
        let xi = poly[i].x;
        let yi = poly[i].y;
        let xj = poly[j].x;
        let yj = poly[j].y;
        if (yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi {
            inside = !inside;
        }
        j = i;
    }
    inside
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_and_legacy_layout_fields_work() {
        let m = Surface::new_mask("m1".into(), "Mask".into());
        assert_eq!(m.surface_type, SurfaceType::Mask);
        assert_eq!(m.triangulate_clip_space().len(), 6);

        let legacy_json = r#"{
            "id": "s1",
            "name": "Legacy",
            "type": "quad",
            "enabled": true,
            "points": [{"x":0.0,"y":0.0},{"x":1.0,"y":0.0},{"x":1.0,"y":1.0},{"x":0.0,"y":1.0}],
            "warpCorners": [{"x":0.0,"y":0.0},{"x":1.0,"y":0.0},{"x":1.0,"y":1.0},{"x":0.0,"y":1.0}],
            "feather": 0.0,
            "brightness": 1.0,
            "inputRect": {"x":0.0,"y":0.0,"w":1.0,"h":1.0}
        }"#;
        let parsed: Surface = serde_json::from_str(legacy_json).expect("parse legacy surface");
        assert_eq!(parsed.opacity, 1.0);
        assert!(!parsed.flip_x);
        assert_eq!(parsed.uv_rot, 0);
    }

    #[test]
    fn minimal_json_defaults_optional_fields() {
        let minimal = r#"{"id":"s2","name":"Minimal","type":"quad"}"#;
        let parsed: Surface = serde_json::from_str(minimal).expect("parse minimal surface");
        assert!(parsed.enabled);
        assert_eq!(parsed.points.len(), 4);
        assert_eq!(parsed.warp_corners[2], Point2 { x: 1.0, y: 1.0 });
        assert_eq!(parsed.feather, 0.0);
        assert_eq!(parsed.brightness, 1.0);
        assert_eq!(parsed.vignette, 0.16);
        assert_eq!(parsed.warmth, 0.0);
        assert_eq!(parsed.opacity, 1.0);
        assert!(!parsed.flip_x && !parsed.flip_y);
        assert_eq!(parsed.uv_rot, 0);
        assert_eq!(parsed.input_rect.w, 1.0);
        assert_eq!(parsed.triangulate_clip_space().len(), 6);

        // Missing id/name/type also falls back to a fullscreen quad.
        let bare: Surface = serde_json::from_str("{}").expect("parse bare surface");
        assert_eq!(bare.surface_type, SurfaceType::Quad);
        assert_eq!(bare.points.len(), 4);
    }

    #[test]
    fn triangulate_rejects_bad_points_and_fit_ignores_degenerate() {
        let mut s = Surface::new_quad("q".into(), "q".into());
        s.points[0].x = f32::NAN;
        assert!(s.triangulate_clip_space().is_empty());

        s.points = vec![
            Point2 { x: 0.5, y: 0.5 },
            Point2 { x: 0.5, y: 0.5 },
            Point2 { x: 0.5, y: 0.5 },
        ];
        let before = s.warp_corners;
        s.fit_warp_to_bounds();
        assert_eq!(s.warp_corners, before);

        s.points = vec![
            Point2 { x: 1e7, y: 0.0 },
            Point2 { x: 1e7, y: 1.0 },
            Point2 { x: 1e7, y: 0.5 },
        ];
        assert!(s.triangulate_clip_space().is_empty());
    }
}
