mod bluemap;
mod flight;
mod kinect;
mod mapper;
mod model;
mod math;
mod renderer;
mod scenes;
mod web_remote;

use bluemap::load_bluemap_assets;
use egui::{Color32, FontId, Pos2, Rect, Stroke, Vec2 as EguiVec2};
use glam::{Vec2, Vec3};
use kinect::{KinectConfig, KinectDevice, KinectSnapshot};
use mapper::{point_in_polygon, Point2, Surface, SurfaceType};
use renderer::{
    PortalRenderer, RenderState, WeatherKind, WindowRenderOpts, WindowSurface, WorldKind,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use web_remote::{WebCommand, WebShared};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalPosition, LogicalSize};
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
#[cfg(target_os = "macos")]
use winit::window::WindowLevel;
use winit::window::{Fullscreen, WindowAttributes, WindowId};

/// Side panel widths, shared by the egui layout and `compute_stage_rects`.
const LEFT_PANEL_W: f32 = 288.0;
const RIGHT_PANEL_W: f32 = 300.0;

fn user_config_dir() -> Option<PathBuf> {
    if let Some(x) = std::env::var_os("XDG_CONFIG_HOME") {
        if !x.is_empty() {
            return Some(PathBuf::from(x));
        }
    }
    std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join(".config"))
}

fn path_is_writable(p: &std::path::Path) -> bool {
    std::fs::OpenOptions::new().write(true).open(p).is_ok()
}

fn dir_is_writable(dir: &std::path::Path) -> bool {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let probe = dir.join(format!(".wp-write-test-{}-{stamp}", std::process::id()));
    match std::fs::OpenOptions::new().write(true).create_new(true).open(&probe) {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

fn resolve_log_path(filename: &str) -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if manifest_dir.is_dir() {
        return manifest_dir.join(filename);
    }
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join(filename)))
        .unwrap_or_else(|| PathBuf::from(filename))
}

fn log_diag(msg: &str) {
    let path = resolve_log_path("runtime.log");
    let _ = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .or_else(|_| {
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open("runtime.log")
        })
        .and_then(|mut f| std::io::Write::write_all(&mut f, format!("{msg}\n").as_bytes()));
}

#[cfg(target_os = "macos")]
fn elevate_projector_above_menubar(win: &winit::window::Window) {
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    if let Ok(handle) = win.window_handle() {
        if let RawWindowHandle::AppKit(appkit) = handle.as_raw() {
            unsafe {
                let ns_view = appkit.ns_view.as_ptr() as *mut objc2::runtime::AnyObject;
                let ns_window: *mut objc2::runtime::AnyObject = objc2::msg_send![ns_view, window];
                if !ns_window.is_null() {
                    // NSMainMenuWindowLevel = 24; 26 puts borderless HDMI window above the macOS menu bar
                    let _: () = objc2::msg_send![ns_window, setLevel: 26_isize];
                    // CanJoinAllSpaces (1) | Stationary (16) | FullScreenAuxiliary (256)
                    let _: () = objc2::msg_send![ns_window, setCollectionBehavior: 273_usize];
                }
            }
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
struct Bookmark {
    name: String,
    origin: [f32; 3],
    yaw_deg: f32,
    pitch_deg: f32,
}

fn default_portal_w() -> f32 {
    1.6
}
fn default_portal_h() -> f32 {
    0.9
}
fn default_smoothing() -> f32 {
    0.28
}

#[derive(Serialize, Deserialize)]
struct SavedLayout {
    #[serde(default)]
    surfaces: Vec<Surface>,
    #[serde(default = "default_portal_w")]
    portal_w: f32,
    #[serde(default = "default_portal_h")]
    portal_h: f32,
    #[serde(default)]
    show_virtual_frame: bool,
    #[serde(default = "default_smoothing")]
    smoothing: f32,
    #[serde(default)]
    bookmarks: Vec<Bookmark>,
    #[serde(default)]
    fly_offset: Option<[f32; 3]>,
    #[serde(default)]
    view_yaw_deg: Option<f32>,
    #[serde(default)]
    view_pitch_deg: Option<f32>,
    #[serde(default)]
    world: Option<WorldKind>,
    #[serde(default)]
    weather: Option<WeatherKind>,
    #[serde(default)]
    quality_mode: Option<QualityMode>,
    #[serde(default)]
    bm_origin: Option<[f32; 3]>,
    #[serde(default)]
    bm_yaw_deg: Option<f32>,
    #[serde(default)]
    bm_pitch_deg: Option<f32>,
    #[serde(default)]
    bm_height_offset: Option<f32>,
    #[serde(default)]
    bm_scale: Option<f32>,
    #[serde(default)]
    bm_hires_radius: Option<f32>,
    #[serde(default)]
    sun_strength: Option<f32>,
    #[serde(default)]
    shader_enabled: Option<bool>,
    #[serde(default)]
    window_effect: Option<bool>,
    #[serde(default)]
    window_depth: Option<f32>,
    #[serde(default)]
    bm_fog: Option<f32>,
    #[serde(default)]
    village_pos: Option<[f32; 3]>,
    #[serde(default)]
    village_yaw_deg: Option<f32>,
    #[serde(default)]
    village_pitch_deg: Option<f32>,
    #[serde(default)]
    village_scale: Option<f32>,
    #[serde(default)]
    fov_scale: Option<f32>,
    #[serde(default)]
    auto_day_cycle: Option<bool>,
    #[serde(default)]
    day_cycle_phase: Option<f32>,
    #[serde(default)]
    kinect: KinectConfig,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RightTab {
    Scene,
    Kinect,
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum QualityMode {
    Auto,
    Sharp,
    Fast,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HandleKind {
    Point,
    Warp,
    Move,
    Midpoint,
    InputCorner,
    InputMove,
}

#[derive(Clone, Copy)]
struct DragState {
    surface_idx: usize,
    kind: HandleKind,
    index: usize,
    start_mouse: Vec2,
    orig_points: [Point2; 16], // up to 16 points fast stack copy
    orig_len: usize,
    orig_warp: [Point2; 4],
    orig_input: mapper::InputRect,
}

struct Flight {
    start: Instant,
    duration_sec: f32,
    from_origin: Vec3,
    from_yaw: f32,
    from_pitch: f32,
    to_origin: Vec3,
    to_yaw: f32,
    to_pitch: f32,
}

struct WallPortalApp {
    assets_dir: PathBuf,
    layout_path: PathBuf,

    renderer: Option<PortalRenderer>,
    control_win: Option<WindowSurface>,
    projector_win: Option<WindowSurface>,
    hdmi_monitor_name: Option<String>,
    user_closed_projector: bool,
    /// Backoff after a failed projector open so auto-detection does not flash
    /// a fullscreen window every 1.5 s.
    projector_retry_at: Option<Instant>,
    control_occluded: bool,
    projector_occluded: bool,
    last_hdmi_check: Instant,
    /// Layout changes are saved at most ~4 times a second so trackpad/kinect
    /// driven edit bursts cannot stall the UI with disk writes.
    layout_save_pending: bool,
    last_layout_save: Instant,
    /// Last observed selected surface index; changes invalidate stale
    /// point/drag references from the previously selected surface.
    last_selected_idx: usize,
    frame_scheduled: bool,
    show_laptop_preview: bool,
    input_output_split: bool,
    projector_grid: bool,
    right_tab: RightTab,

    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,

    surfaces: Vec<Surface>,
    next_id: usize,
    render_state: RenderState,
    edit_warp_corners: bool,
    panel_visible: bool,
    mouse_sim: bool,
    idle_sway: bool,
    auto_day_cycle: bool,
    day_cycle_phase: f32,
    quality_mode: QualityMode,
    render_scale: f32,

    default_eye: Vec3,
    target_eye: Vec3,
    smoothed_eye: Vec3,
    filter_prev_target: Vec3,
    filter_target_speed: f32,
    smoothing: f32,
    last_tracker_pose: Option<Instant>,
    last_mouse_eye: Option<Instant>,
    /// True while the eye target comes from the Kinect depth tracker; the app
    /// then applies the adaptive follow filter used by absolute poses.
    pose_fast: bool,
    kinect_config: KinectConfig,
    kinect: KinectDevice,
    kinect_state: KinectSnapshot,
    kinect_preview_seq: u64,
    kinect_preview_tex: Option<egui::TextureHandle>,
    kinect_video_seq: u64,
    kinect_video_tex: Option<egui::TextureHandle>,
    web_info: web_remote::WebServerInfo,
    web_rx: std::sync::mpsc::Receiver<WebCommand>,
    web_shared: Arc<Mutex<WebShared>>,
    web_qr_url: String,
    web_qr_tex: Option<egui::TextureHandle>,
    web_corner_targets: HashMap<usize, [[f32; 2]; 4]>,

    held_keys: HashSet<KeyCode>,
    drag: Option<DragState>,
    selected_point: Option<(usize, HandleKind, usize)>,
    look_drag_last: Option<Pos2>,
    look_press_start: Option<Pos2>,
    look_dragged: bool,
    last_cursor: Pos2,
    alt_held: bool,
    shift_held: bool,

    bookmarks: Vec<Bookmark>,
    flight: Option<Flight>,
    /// Damped camera flight velocity (world/model units per second) and the
    /// world it belongs to, so switching worlds resets the motion.
    fly_vel: Vec3,
    fly_vel_world: WorldKind,

    start_time: Instant,
    last_frame: Instant,
    fps_accum: f32,
    fps_frames: u32,
    fps_display: u32,
    fps_avg: f32,
    last_adapt: f32,
    last_raise_elapsed: f32,
    auto_raise_locked: bool,
    bluemap_available: bool,
}

impl WallPortalApp {
    fn new(assets_dir: PathBuf) -> Self {
        let default_bookmarks = vec![
            Bookmark {
                name: "База у улья".into(),
                origin: [-23.0, 122.0, 92.0],
                yaw_deg: 16.0,
                pitch_deg: -14.0,
            },
            Bookmark {
                name: "Край каньона".into(),
                origin: [-28.0, 122.0, 74.0],
                yaw_deg: 14.0,
                pitch_deg: -18.0,
            },
            Bookmark {
                name: "Над долиной".into(),
                origin: [-38.0, 134.0, 42.0],
                yaw_deg: 22.0,
                pitch_deg: -22.0,
            },
        ];

        // Keep the layout next to the assets when that directory is writable
        // (source checkout), but fall back to the user config dir for
        // read-only installs (e.g. /usr/share/wall-portal/assets), and read a
        // legacy assets/layout.json when no writable/newer copy exists yet.
        let legacy_layout = assets_dir.join("layout.json");
        let config_layout = user_config_dir()
            .map(|d| d.join("wall-portal").join("layout.json"));
        let save_path = if dir_is_writable(&assets_dir) || legacy_layout.exists() && path_is_writable(&legacy_layout) {
            legacy_layout.clone()
        } else {
            config_layout.clone().unwrap_or_else(|| legacy_layout.clone())
        };
        let load_path = if save_path.exists() {
            save_path.clone()
        } else if legacy_layout.exists() {
            legacy_layout.clone()
        } else if config_layout.as_ref().is_some_and(|p| p.exists()) {
            config_layout.clone().unwrap_or_else(|| save_path.clone())
        } else {
            save_path.clone()
        };
        let layout_path = save_path;
        let mut surfaces = vec![Surface::new_quad("surface-1".into(), "Портал 1".into())];
        let mut portal_w = 1.6;
        let mut portal_h = 0.9;
        let show_virtual_frame = false;
        let mut window_effect = true;
        let mut window_depth = 0.18_f32;
        let mut bm_fog = 1.0_f32;
        let mut village_pos = Vec3::new(0.0, 30.0, 80.0);
        let mut village_yaw_deg = 0.0_f32;
        let mut village_pitch_deg = -12.0_f32;
        let mut village_scale = 0.25_f32;
        let mut fly_offset = Vec3::ZERO;
        let mut view_yaw_deg = 0.0_f32;
        let mut view_pitch_deg = 0.0_f32;
        let mut fov_scale = 1.0_f32;
        let mut smoothing = 0.28;
        let mut kinect_config = KinectConfig::default();
        let mut bookmarks = default_bookmarks;

        let bluemap_available = assets_dir.join("bluemap/manifest.json").exists();
        let mut world = if bluemap_available {
            WorldKind::BlueMap
        } else {
            WorldKind::Voxel
        };
        let mut weather = WeatherKind::Off;
        let mut quality_mode = QualityMode::Auto;
        let mut bm_origin = Vec3::new(-23.0, 122.0, 92.0);
        let mut bm_yaw_deg = 16.0_f32;
        let mut bm_pitch_deg = -14.0_f32;
        let mut bm_height_offset = 0.0_f32;
        let mut bm_scale = 0.25_f32;
        let mut bm_hires_radius = 160.0_f32;
        let mut sun_strength = 1.0_f32;
        let mut shader_enabled = true;
        let mut auto_day_cycle = false;
        let mut day_cycle_phase = 0.0_f32;

        if let Ok(raw) = std::fs::read_to_string(&load_path) {
            match serde_json::from_str::<SavedLayout>(&raw) {
                Ok(saved) => {
                    let finite = |v: f32, default: f32| if v.is_finite() { v } else { default };
                    let finite_vec = |v: [f32; 3], default: Vec3| -> Vec3 {
                        if v.iter().all(|c| c.is_finite()) && v.iter().all(|c| c.abs() <= 1.0e5) {
                            Vec3::from_array(v)
                        } else {
                            default
                        }
                    };
                    let wrap_deg = |v: f32| ((v + 180.0).rem_euclid(360.0)) - 180.0;
                    surfaces = sanitize_surfaces(saved.surfaces);
                    portal_w = finite(saved.portal_w, portal_w).clamp(0.3, 5.0);
                    portal_h = finite(saved.portal_h, portal_h).clamp(0.3, 4.0);
                    let _ = saved.show_virtual_frame;
                    smoothing = finite(saved.smoothing, smoothing).clamp(0.05, 1.0);
                    kinect_config = saved.kinect.sanitized();
                    let clean_bookmarks: Vec<Bookmark> = saved
                        .bookmarks
                        .into_iter()
                        .filter(|b| {
                            b.origin.iter().all(|c| c.is_finite() && c.abs() <= 1.0e5)
                                && b.yaw_deg.is_finite()
                                && b.pitch_deg.is_finite()
                        })
                        .map(|b| Bookmark {
                            yaw_deg: wrap_deg(b.yaw_deg),
                            pitch_deg: b.pitch_deg.clamp(-75.0, 65.0),
                            ..b
                        })
                        .collect();
                    if !clean_bookmarks.is_empty() {
                        bookmarks = clean_bookmarks;
                    }
                    if let Some(w) = saved.world {
                        if w != WorldKind::BlueMap || bluemap_available {
                            world = w;
                        }
                    }
                    if let Some(w) = saved.weather {
                        weather = w;
                    }
                    if let Some(q) = saved.quality_mode {
                        quality_mode = q;
                    }
                    if let Some(o) = saved.bm_origin {
                        bm_origin = finite_vec(o, bm_origin);
                    }
                    if let Some(v) = saved.bm_yaw_deg {
                        bm_yaw_deg = wrap_deg(finite(v, bm_yaw_deg));
                    }
                    if let Some(v) = saved.bm_pitch_deg {
                        // Same range as the slider and drag look.
                        bm_pitch_deg = finite(v, bm_pitch_deg).clamp(-75.0, 65.0);
                    }
                    if let Some(v) = saved.bm_height_offset {
                        bm_height_offset = finite(v, bm_height_offset).clamp(-100.0, 100.0);
                    }
                    if let Some(v) = saved.bm_scale {
                        bm_scale = finite(v, bm_scale).clamp(0.08, 1.0);
                    }
                    if let Some(v) = saved.bm_hires_radius {
                        let v = finite(v, bm_hires_radius);
                        // 48 and 96 were old defaults; migrate them to the current default.
                        bm_hires_radius =
                            if (v - 48.0).abs() < 0.001 || (v - 96.0).abs() < 0.001 {
                                160.0
                            } else {
                                v.clamp(16.0, 240.0)
                            };
                    }
                    if let Some(v) = saved.sun_strength {
                        sun_strength = finite(v, sun_strength).clamp(0.0, 1.0);
                    }
                    if let Some(v) = saved.shader_enabled {
                        shader_enabled = v;
                    }
                    if let Some(v) = saved.window_effect {
                        window_effect = v;
                    }
                    if let Some(v) = saved.window_depth {
                        window_depth = finite(v, window_depth).clamp(0.05, 0.40);
                    }
                    if let Some(v) = saved.bm_fog {
                        bm_fog = finite(v, bm_fog).clamp(0.2, 3.0);
                    }
                    if let Some(v) = saved.village_pos {
                        village_pos = finite_vec(v, village_pos);
                    }
                    if let Some(v) = saved.village_yaw_deg {
                        village_yaw_deg = wrap_deg(finite(v, village_yaw_deg));
                    }
                    if let Some(v) = saved.village_pitch_deg {
                        village_pitch_deg = finite(v, village_pitch_deg).clamp(-89.0, 89.0);
                    }
                    if let Some(v) = saved.village_scale {
                        village_scale = finite(v, village_scale).clamp(0.05, 1.0);
                    }
                    if let Some(v) = saved.fov_scale {
                        fov_scale = finite(v, fov_scale).clamp(0.3, 3.0);
                    }
                    if let Some(o) = saved.fly_offset {
                        fly_offset = finite_vec(o, fly_offset);
                    }
                    if let Some(v) = saved.view_yaw_deg {
                        view_yaw_deg = wrap_deg(finite(v, view_yaw_deg));
                    }
                    if let Some(v) = saved.view_pitch_deg {
                        view_pitch_deg = finite(v, view_pitch_deg).clamp(-60.0, 60.0);
                    }
                    if let Some(v) = saved.auto_day_cycle {
                        auto_day_cycle = v;
                    }
                    if let Some(v) = saved.day_cycle_phase {
                        day_cycle_phase = finite(v, day_cycle_phase).rem_euclid(std::f32::consts::TAU);
                    }
                }
                Err(e) => {
                    eprintln!(
                        "[layout] failed to parse {}: {e}; using defaults",
                        load_path.display()
                    );
                    // Keep the unreadable file around instead of silently
                    // overwriting it with defaults on the next save.
                    let backup = load_path.with_extension("json.bad");
                    if !backup.exists() {
                        let _ = std::fs::copy(&load_path, &backup);
                    }
                    log_diag(&format!(
                        "[layout] parse error in {}: {e}; backup at {}",
                        load_path.display(),
                        backup.display()
                    ));
                }
            }
        }
        let next_id = surfaces
            .iter()
            .filter_map(|s| s.id.rsplit('-').next().and_then(|n| n.parse::<usize>().ok()))
            .filter(|n| *n < 1_000_000)
            .max()
            .unwrap_or(0)
            .max(surfaces.len())
            + 1;
        let render_scale = match quality_mode {
            QualityMode::Fast => 0.65,
            _ => 1.0,
        };

        let egui_ctx = egui::Context::default();
        configure_graphite_theme(&egui_ctx);
        let kinect = KinectDevice::spawn(kinect_config);
        let kinect_state = kinect.snapshot();
        let web_shared = Arc::new(Mutex::new(WebShared {
            url: String::new(),
            kinect: kinect_state.clone(),
            kinect_config,
            surfaces: surfaces.clone(),
            selected_idx: 0,
            portal_w,
            portal_h,
            smoothing,
        }));
        let (web_info, web_rx) = web_remote::spawn(Arc::clone(&web_shared));

        Self {
            assets_dir,
            layout_path,
            renderer: None,
            control_win: None,
            projector_win: None,
            hdmi_monitor_name: None,
            user_closed_projector: false,
            projector_retry_at: None,
            control_occluded: false,
            projector_occluded: false,
            last_hdmi_check: Instant::now(),
            layout_save_pending: false,
            last_layout_save: Instant::now(),
            last_selected_idx: 0,
            frame_scheduled: false,
            show_laptop_preview: true,
            input_output_split: false,
            projector_grid: false,
            right_tab: RightTab::Scene,
            egui_ctx,
            egui_state: None,
            next_id,
            surfaces,
            render_state: RenderState {
                world,
                weather,
                eye: Vec3::new(0.0, 0.0, 2.0),
                portal_w,
                portal_h,
                window_effect,
                window_depth,
                show_virtual_frame,
                edit_mode: true,
                show_grid: true,
                align_mask: false,
                selected_idx: 0,
                time_sec: 0.0,
                sun_strength,
                shader_enabled,
                bm_origin,
                bm_yaw_deg,
                bm_pitch_deg,
                bm_height_offset,
                bm_scale,
                bm_hires_radius,
                bm_fog,
                village_pos,
                village_yaw_deg,
                village_pitch_deg,
                village_scale,
                fov_scale,
                fly_offset,
                view_yaw_deg,
                view_pitch_deg,
            },
            edit_warp_corners: false,
            panel_visible: true,
            // Opt-in: cursor parallax moved the window/view whenever the
            // laptop mouse crossed the preview in edit mode, which users read
            // as the window moving on its own. Tick the checkbox to enable it.
            mouse_sim: false,
            idle_sway: false,
            auto_day_cycle,
            day_cycle_phase,
            quality_mode,
            render_scale,
            default_eye: Vec3::new(0.0, 0.0, 2.0),
            target_eye: Vec3::new(0.0, 0.0, 2.0),
            smoothed_eye: Vec3::new(0.0, 0.0, 2.0),
            filter_prev_target: Vec3::new(0.0, 0.0, 2.0),
            filter_target_speed: 0.0,
            smoothing,
            last_tracker_pose: None,
            last_mouse_eye: None,
            pose_fast: false,
            kinect_config,
            kinect,
            kinect_state,
            kinect_preview_seq: 0,
            kinect_preview_tex: None,
            kinect_video_seq: 0,
            kinect_video_tex: None,
            web_info,
            web_rx,
            web_shared,
            web_qr_url: String::new(),
            web_qr_tex: None,
            web_corner_targets: HashMap::new(),
            held_keys: HashSet::new(),
            drag: None,
            selected_point: None,
            look_drag_last: None,
            look_press_start: None,
            look_dragged: false,
            last_cursor: Pos2::ZERO,
            alt_held: false,
            shift_held: false,
            bookmarks,
            flight: None,
            fly_vel: Vec3::ZERO,
            fly_vel_world: world,
            start_time: Instant::now(),
            last_frame: Instant::now(),
            fps_accum: 0.0,
            fps_frames: 0,
            fps_display: 60,
            fps_avg: 60.0,
            last_adapt: 0.0,
            last_raise_elapsed: -100.0,
            auto_raise_locked: false,
            bluemap_available,
        }
    }

    fn save_layout(&self) -> bool {
        let saved = SavedLayout {
            surfaces: self.surfaces.clone(),
            portal_w: self.render_state.portal_w,
            portal_h: self.render_state.portal_h,
            show_virtual_frame: self.render_state.show_virtual_frame,
            smoothing: self.smoothing,
            bookmarks: self.bookmarks.clone(),
            world: Some(self.render_state.world),
            weather: Some(self.render_state.weather),
            quality_mode: Some(self.quality_mode),
            bm_origin: Some(self.render_state.bm_origin.to_array()),
            bm_yaw_deg: Some(self.render_state.bm_yaw_deg),
            bm_pitch_deg: Some(self.render_state.bm_pitch_deg),
            bm_height_offset: Some(self.render_state.bm_height_offset),
            bm_scale: Some(self.render_state.bm_scale),
            bm_hires_radius: Some(self.render_state.bm_hires_radius),
            sun_strength: Some(self.render_state.sun_strength),
            shader_enabled: Some(self.render_state.shader_enabled),
            window_effect: Some(self.render_state.window_effect),
            window_depth: Some(self.render_state.window_depth),
            bm_fog: Some(self.render_state.bm_fog),
            village_pos: Some(self.render_state.village_pos.to_array()),
            village_yaw_deg: Some(self.render_state.village_yaw_deg),
            village_pitch_deg: Some(self.render_state.village_pitch_deg),
            village_scale: Some(self.render_state.village_scale),
            fov_scale: Some(self.render_state.fov_scale),
            fly_offset: Some(self.render_state.fly_offset.to_array()),
            view_yaw_deg: Some(self.render_state.view_yaw_deg),
            view_pitch_deg: Some(self.render_state.view_pitch_deg),
            auto_day_cycle: Some(self.auto_day_cycle),
            day_cycle_phase: Some(self.day_cycle_phase),
            kinect: self.kinect_config,
        };
        if let Ok(mut json) = serde_json::to_string_pretty(&saved) {
            json.push('\n');
            // Write-then-rename so a crash/power loss mid-save cannot leave a
            // truncated layout.json (the next launch would silently fall back
            // to defaults and lose the user's calibration).
            if let Some(parent) = self.layout_path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let tmp = self.layout_path.with_extension("json.tmp");
            let ok = if std::fs::write(&tmp, json.as_bytes()).is_ok() {
                std::fs::rename(&tmp, &self.layout_path).is_ok()
                    || std::fs::write(&self.layout_path, json.as_bytes()).is_ok()
            } else {
                std::fs::write(&self.layout_path, json.as_bytes()).is_ok()
            };
            if !ok {
                log_diag(&format!(
                    "[layout] failed to save {}",
                    self.layout_path.display()
                ));
            }
            ok
        } else {
            false
        }
    }

    /// Mark layout dirty and save at most ~4 times/second; failed writes keep
    /// the pending flag so tick_simulation retries instead of losing changes.
    fn queue_layout_save(&mut self) {
        self.layout_save_pending = true;
        if self.last_layout_save.elapsed() >= Duration::from_millis(250) {
            if self.save_layout() {
                self.layout_save_pending = false;
            }
            self.last_layout_save = Instant::now();
        }
    }

    fn sync_kinect(&mut self) {
        let snap = self.kinect.snapshot();
        if let Some(preview) = snap.preview.as_ref() {
            if snap.preview_seq != self.kinect_preview_seq {
                self.kinect_preview_seq = snap.preview_seq;
                let color = egui::ColorImage::from_rgba_unmultiplied(
                    [preview.width, preview.height],
                    &preview.rgba,
                );
                if let Some(tex) = self.kinect_preview_tex.as_mut() {
                    tex.set(color, egui::TextureOptions::LINEAR);
                } else {
                    self.kinect_preview_tex = Some(self.egui_ctx.load_texture(
                        "kinect-depth",
                        color,
                        egui::TextureOptions::LINEAR,
                    ));
                }
            }
        }
        if let Some(preview) = snap.video_preview.as_ref() {
            if snap.video_seq != self.kinect_video_seq {
                self.kinect_video_seq = snap.video_seq;
                let color = egui::ColorImage::from_rgba_unmultiplied(
                    [preview.width, preview.height],
                    &preview.rgba,
                );
                if let Some(tex) = self.kinect_video_tex.as_mut() {
                    tex.set(color, egui::TextureOptions::LINEAR);
                } else {
                    self.kinect_video_tex = Some(self.egui_ctx.load_texture(
                        "kinect-rgb",
                        color,
                        egui::TextureOptions::LINEAR,
                    ));
                }
            }
        }
        if let Some(head) = snap.head {
            let eye = head.eye;
            if eye.x.is_finite() && eye.y.is_finite() && eye.z.is_finite() {
                self.last_tracker_pose = Some(Instant::now());
                self.pose_fast = true;
                self.target_eye = Vec3::new(
                    eye.x.clamp(-5.0, 5.0),
                    eye.y.clamp(-5.0, 5.0),
                    eye.z.clamp(0.35, 10.0),
                );
            }
        }
        self.kinect_state = snap;
    }

    fn web_url(&self) -> String {
        self.web_shared
            .lock()
            .map(|s| s.url.clone())
            .unwrap_or_default()
    }

    fn refresh_web_qr(&mut self) {
        let url = self.web_url();
        if url.is_empty() {
            self.web_qr_url.clear();
            self.web_qr_tex = None;
            return;
        }
        if url == self.web_qr_url && self.web_qr_tex.is_some() {
            return;
        }
        self.web_qr_url = url.clone();
        self.web_qr_tex = None;
        let Ok(code) = qrcode::QrCode::new(url.as_bytes()) else {
            return;
        };
        let width = code.width();
        let colors = code.to_colors();
        let pad = 2usize;
        let cells = width + pad * 2;
        let scale = 4usize;
        let tex_size = cells * scale;
        let mut rgba = vec![0u8; tex_size * tex_size * 4];
        for y in 0..cells {
            for x in 0..cells {
                let dark = if x >= pad && y >= pad && x < pad + width && y < pad + width {
                    colors[(y - pad) * width + (x - pad)] == qrcode::Color::Dark
                } else {
                    false
                };
                let (r, g, b) = if dark { (25u8, 25u8, 27u8) } else { (237u8, 237u8, 237u8) };
                for sy in 0..scale {
                    for sx in 0..scale {
                        let o = ((y * scale + sy) * tex_size + x * scale + sx) * 4;
                        rgba[o] = r;
                        rgba[o + 1] = g;
                        rgba[o + 2] = b;
                        rgba[o + 3] = 255;
                    }
                }
            }
        }
        self.web_qr_tex = Some(self.egui_ctx.load_texture(
            "web-qr",
            egui::ColorImage::from_rgba_unmultiplied([tex_size, tex_size], &rgba),
            egui::TextureOptions::NEAREST,
        ));
    }

    fn apply_web_surface_targets(&mut self, dt: f32) {
        if self.web_corner_targets.is_empty() {
            return;
        }
        let alpha = 1.0 - (-18.0 * dt.max(0.001)).exp();
        let mut done = Vec::new();
        let mut changed = false;
        for (&idx, target) in &self.web_corner_targets {
            let Some(surface) = self.surfaces.get_mut(idx) else {
                done.push(idx);
                continue;
            };
            if surface.surface_type == SurfaceType::Polygon {
                let mut max_err = 0.0f32;
                for i in 0..4 {
                    let tx = target[i][0];
                    let ty = target[i][1];
                    let cur = &mut surface.warp_corners[i];
                    max_err = max_err.max((cur.x - tx).abs().max((cur.y - ty).abs()));
                    cur.x += (tx - cur.x) * alpha;
                    cur.y += (ty - cur.y) * alpha;
                }
                if max_err < 0.0005 {
                    for i in 0..4 {
                        surface.warp_corners[i] = Point2 {
                            x: target[i][0],
                            y: target[i][1],
                        };
                    }
                    done.push(idx);
                }
                changed = true;
            } else if surface.points.len() == 4 {
                let mut max_err = 0.0f32;
                for i in 0..4 {
                    let tx = target[i][0];
                    let ty = target[i][1];
                    let cur = &mut surface.points[i];
                    max_err = max_err.max((cur.x - tx).abs().max((cur.y - ty).abs()));
                    cur.x += (tx - cur.x) * alpha;
                    cur.y += (ty - cur.y) * alpha;
                }
                surface.sync_quad_warp();
                if max_err < 0.0005 {
                    for i in 0..4 {
                        surface.points[i] = Point2 {
                            x: target[i][0],
                            y: target[i][1],
                        };
                    }
                    surface.sync_quad_warp();
                    done.push(idx);
                }
                changed = true;
            } else {
                done.push(idx);
            }
        }
        for idx in done {
            self.web_corner_targets.remove(&idx);
        }
        if changed {
            self.queue_layout_save();
        }
    }

    fn publish_web(&self) {
        if let Ok(mut w) = self.web_shared.lock() {
            w.kinect = self.kinect_state.clone();
            w.kinect_config = self.kinect_config;
            w.surfaces = self.surfaces.clone();
            w.selected_idx = self.render_state.selected_idx;
            w.portal_w = self.render_state.portal_w;
            w.portal_h = self.render_state.portal_h;
            w.smoothing = self.smoothing;
        }
    }

    fn drain_web_commands(&mut self) {
        while let Ok(cmd) = self.web_rx.try_recv() {
            match cmd {
                WebCommand::SetKinect(cfg) => {
                    self.kinect_config = cfg.sanitized();
                    self.kinect.set_config(self.kinect_config);
                    self.queue_layout_save();
                }
                WebCommand::SetCorners { index, corners } => {
                    if index < self.surfaces.len()
                        && corners.iter().all(|c| c[0].is_finite() && c[1].is_finite())
                    {
                        let mut clamped = [[0.0f32; 2]; 4];
                        for i in 0..4 {
                            clamped[i] = [
                                corners[i][0].clamp(0.0, 1.0),
                                corners[i][1].clamp(0.0, 1.0),
                            ];
                        }
                        self.web_corner_targets.insert(index, clamped);
                    }
                }
                WebCommand::ResetCorners(index) => {
                    self.web_corner_targets.remove(&index);
                    if let Some(surface) = self.surfaces.get_mut(index) {
                        let full = [
                            Point2 { x: 0.0, y: 0.0 },
                            Point2 { x: 1.0, y: 0.0 },
                            Point2 { x: 1.0, y: 1.0 },
                            Point2 { x: 0.0, y: 1.0 },
                        ];
                        if surface.surface_type == SurfaceType::Polygon {
                            surface.warp_corners = full;
                        } else {
                            surface.points = full.to_vec();
                            surface.sync_quad_warp();
                        }
                        self.queue_layout_save();
                    }
                }
                WebCommand::SelectSurface(index) => {
                    if index < self.surfaces.len() {
                        self.render_state.selected_idx = index;
                    }
                }
                WebCommand::SetProjection {
                    portal_w,
                    portal_h,
                    smoothing,
                } => {
                    if portal_w.is_finite() {
                        self.render_state.portal_w = portal_w.clamp(0.3, 5.0);
                    }
                    if portal_h.is_finite() {
                        self.render_state.portal_h = portal_h.clamp(0.3, 4.0);
                    }
                    if smoothing.is_finite() {
                        self.smoothing = smoothing.clamp(0.05, 1.0);
                    }
                    self.queue_layout_save();
                }
                WebCommand::ResetView => {
                    self.target_eye = self.default_eye;
                    self.smoothed_eye = self.default_eye;
                    self.last_mouse_eye = None;
                    self.pose_fast = false;
                }
            }
        }
    }

    /// Left click on the village model in look mode: center the clicked spot
    /// (and move a bit closer) so it becomes the window view location.
    fn pick_village_at(&mut self, preview_rect: Rect) {
        if !self.show_laptop_preview {
            return;
        }
        let Some(ref renderer) = self.renderer else {
            return;
        };
        let nx = ((self.last_cursor.x - preview_rect.min.x) / preview_rect.width().max(1.0))
            .clamp(0.0, 1.0);
        let ny = ((self.last_cursor.y - preview_rect.min.y) / preview_rect.height().max(1.0))
            .clamp(0.0, 1.0);
        let ndc_x = nx * 2.0 - 1.0;
        let ndc_y = 1.0 - ny * 2.0;
        let Some(hit) = renderer.pick_village(&self.render_state, ndc_x, ndc_y) else {
            return;
        };
        let dist = (hit - self.render_state.village_pos).length();
        if dist < 1e-4 {
            return;
        }
        // Close picks should move closer instead of jumping to the old 5-unit
        // minimum (which pushed the camera away from near buildings).
        let focus = (dist * 0.55).clamp(1.5, 26.0);
        let new_pos = renderer::village_focus_pos(
            hit,
            self.render_state.village_yaw_deg,
            self.render_state.village_pitch_deg,
            self.render_state.eye,
            self.render_state.village_scale,
            focus,
        );
        if !new_pos.is_finite() {
            return;
        }
        self.render_state.village_pos = new_pos;
        self.save_layout();
    }

    fn tick_simulation(&mut self) {
        let now = Instant::now();
        let raw_dt = (now - self.last_frame).as_secs_f32();
        self.last_frame = now;
        let dt = raw_dt.min(0.05);
        let elapsed = (now - self.start_time).as_secs_f32();
        self.render_state.time_sec = elapsed;
        // Drop stale point/drag references when the selected surface changes
        // or a surface shrinks (otherwise arrows/drags edit a hidden surface).
        let sel_now = self.render_state.selected_idx;
        if sel_now != self.last_selected_idx {
            self.last_selected_idx = sel_now;
            // Only drop references belonging to a different surface: clicking
            // a handle on a non-selected surface selects it AND that handle in
            // the same frame, so clearing unconditionally lost the selection.
            if let Some((si, _, _)) = self.selected_point {
                if si != sel_now {
                    self.selected_point = None;
                }
            }
            if let Some(d) = &self.drag {
                if d.surface_idx != sel_now {
                    self.drag = None;
                }
            }
        }
        if let Some((si, kind, idx)) = self.selected_point {
            let ok = si == sel_now
                && self.surfaces.get(si).is_some_and(|s| match kind {
                    HandleKind::Point | HandleKind::Midpoint => idx < s.points.len(),
                    HandleKind::Warp => idx < 4,
                    _ => false,
                });
            if !ok {
                self.selected_point = None;
            }
        }
        if let Some(d) = &self.drag {
            let valid = self
                .surfaces
                .get(d.surface_idx)
                .is_some_and(|s| match d.kind {
                    HandleKind::Point | HandleKind::Midpoint => d.index < s.points.len(),
                    HandleKind::Warp => d.index < 4,
                    _ => true,
                });
            if !valid {
                self.drag = None;
            }
        }
        if self.layout_save_pending && self.last_layout_save.elapsed() >= Duration::from_millis(250)
        {
            if self.save_layout() {
                self.layout_save_pending = false;
            }
            self.last_layout_save = now;
        }

        // FPS + Adaptive RenderTarget scaling.
        // Priority: sharpness at a stable 60 fps. Steps are 1.0 -> 0.85 -> 0.8
        // (never below 0.8 in Auto), downgrades need sustained low fps, raising
        // needs a long stable period and is locked for the session if a raise
        // immediately drops fps again (that was the soap/sharp oscillation).
        if let Some(cur_fps) = accumulate_fps_window(&mut self.fps_frames, &mut self.fps_accum, raw_dt) {
            self.fps_avg = self.fps_avg * 0.5 + cur_fps * 0.5;
            self.fps_display = cur_fps.round() as u32;

            const AUTO_WARMUP_SEC: f32 = 5.0;
            const DOWNGRADE_COOLDOWN_SEC: f32 = 6.0;
            const RAISE_COOLDOWN_SEC: f32 = 45.0;
            const AUTO_MIN_SCALE: f32 = 0.8;
            if self.quality_mode == QualityMode::Auto && elapsed > AUTO_WARMUP_SEC {
                if self.fps_avg < 46.0
                    && self.render_scale > AUTO_MIN_SCALE + 0.001
                    && elapsed - self.last_adapt > DOWNGRADE_COOLDOWN_SEC
                {
                    // A downgrade soon after a raise means the raised step does not fit:
                    // lock raising for the rest of the session.
                    if elapsed - self.last_raise_elapsed < 60.0 {
                        self.auto_raise_locked = true;
                    }
                    self.render_scale = if self.render_scale > 0.9 {
                        0.85
                    } else {
                        AUTO_MIN_SCALE
                    };
                    self.apply_render_scale();
                    self.last_adapt = elapsed;
                } else if !self.auto_raise_locked
                    && self.fps_avg >= 59.0
                    && self.fps_display >= 59
                    && self.render_scale < 0.999
                    && elapsed - self.last_adapt > RAISE_COOLDOWN_SEC
                {
                    self.render_scale = if self.render_scale < 0.82 {
                        0.85
                    } else {
                        1.0
                    };
                    self.apply_render_scale();
                    self.last_adapt = elapsed;
                    self.last_raise_elapsed = elapsed;
                }
            }
            if std::env::var_os("WP_DIAG").is_some() {
                let (rt_w, rt_h) = self
                    .renderer
                    .as_ref()
                    .map(|r| (r.rt_width, r.rt_height))
                    .unwrap_or((0, 0));
                let kinect_age_ms = self
                    .kinect_state
                    .last_frame_at
                    .map(|t| t.elapsed().as_secs_f32() * 1000.0)
                    .unwrap_or(-1.0);
                let (head_px, head_z) = self
                    .kinect_state
                    .head
                    .map(|h| (h.pixels, h.depth_m))
                    .unwrap_or((0, 0.0));
                let motor_txt = if self.kinect_state.motor_available {
                    "yes"
                } else {
                    "no"
                };
                let tilt_txt = self.kinect_state.tilt_deg.unwrap_or(-99.0);
                eprintln!(
                    "[diag] fps={} avg={:.1} scale={:.2} rt={}x{} radius={:.0} locked={} world={:?} kinect_conn={} kinect_fps={:.1} kinect_rgb_fps={:.1} kinect_motor={} kinect_tilt={:.1} kinect_age_ms={:.1} kinect_head_px={} kinect_z={:.2} eye=({:.2},{:.2},{:.2})",
                    self.fps_display,
                    self.fps_avg,
                    self.render_scale,
                    rt_w,
                    rt_h,
                    self.render_state.bm_hires_radius,
                    self.auto_raise_locked,
                    self.render_state.world,
                    self.kinect_state.connected,
                    self.kinect_state.fps,
                    self.kinect_state.video_fps,
                    motor_txt,
                    tilt_txt,
                    kinect_age_ms,
                    head_px,
                    head_z,
                    self.smoothed_eye.x,
                    self.smoothed_eye.y,
                    self.smoothed_eye.z,
                );
            }
        }

        // Smooth bookmark flight (BlueMap only; cancel if the world changed so
        // it cannot keep mutating bm_origin in the background).
        if self.flight.is_some() && self.render_state.world != WorldKind::BlueMap {
            self.flight = None;
        }
        if let Some(f) = self.flight.take() {
            let t_raw = ((now - f.start).as_secs_f32() / f.duration_sec.max(0.05)).min(1.0);
            let t = 1.0 - (1.0 - t_raw).powi(3);
            // Rotate the short way around (170 -> -170 is +20 deg, not -340).
            let dyaw = ((f.to_yaw - f.from_yaw + 180.0).rem_euclid(360.0)) - 180.0;
            self.render_state.bm_origin = f.from_origin.lerp(f.to_origin, t);
            self.render_state.bm_yaw_deg =
                ((f.from_yaw + dyaw * t + 180.0).rem_euclid(360.0)) - 180.0;
            self.render_state.bm_pitch_deg = (f.from_pitch + (f.to_pitch - f.from_pitch) * t)
                .clamp(-75.0, 65.0);
            if t_raw >= 1.0 {
                // Persist the bookmark arrival position.
                self.queue_layout_save();
            } else {
                self.flight = Some(f);
            }
        }

        // Auto day-night cycle
        if self.auto_day_cycle && self.render_state.world == WorldKind::BlueMap {
            self.day_cycle_phase += dt * 0.16;
            self.render_state.sun_strength = 0.5 + 0.5 * self.day_cycle_phase.cos();
        }

        // Smooth WASD camera flight: one damped velocity vector shared by the
        // worlds, with the direction taken from the current look basis (the
        // old per-world code jumped straight to full speed, was 5-7x too fast
        // in the Village and replaced the whole offset every frame).
        if self.fly_vel_world != self.render_state.world {
            self.fly_vel_world = self.render_state.world;
            self.fly_vel = Vec3::ZERO;
        }
        // Editing uses arrows/Shift for 10 px point nudging; never fly the
        // camera while in edit mode.
        let fly_input = if self.render_state.edit_mode {
            flight::FlyInput::default()
        } else {
            flight::FlyInput::from_held(&self.held_keys)
        };
        if fly_input.active() {
            self.flight = None;
        }
        let was_flying = self.fly_vel.length_squared() > 1e-6;
        if self.flight.is_some() {
            self.fly_vel = Vec3::ZERO;
        } else {
            let model_scale = match self.render_state.world {
                WorldKind::BlueMap => self.render_state.bm_scale,
                WorldKind::Village => self.render_state.village_scale,
                _ => 1.0,
            };
            let speed = flight::fly_speed(
                self.render_state.world,
                self.render_state.fov_scale,
                model_scale,
            );
            let (fwd_dir, right_dir, up_dir) = match self.render_state.world {
                WorldKind::BlueMap => flight::look_basis(
                    self.render_state.bm_yaw_deg,
                    self.render_state.bm_pitch_deg,
                    self.render_state.eye,
                ),
                WorldKind::Village => flight::look_basis(
                    self.render_state.village_yaw_deg,
                    self.render_state.village_pitch_deg,
                    self.render_state.eye,
                ),
                _ => flight::world_basis(self.render_state.eye),
            };
            let target_vel =
                flight::target_direction(fly_input, fwd_dir, right_dir, up_dir) * speed;
            self.fly_vel = flight::damp_velocity(self.fly_vel, target_vel, dt, 12.0, 9.0);
            if self.fly_vel.length_squared() > 1e-6 {
                let step = self.fly_vel * dt;
                match self.render_state.world {
                    WorldKind::BlueMap => {
                        self.render_state.bm_origin += step;
                    }
                    WorldKind::Village => {
                        self.render_state.village_pos += step;
                    }
                    _ => {
                        // Ruins/Tunnel: fly_offset is a world-space translation
                        // applied after the scene rotation.
                        self.render_state.fly_offset -= step;
                    }
                }
            } else {
                self.fly_vel = Vec3::ZERO;
                if was_flying {
                    // Persist the place the user flew to once motion settles.
                    self.queue_layout_save();
                }
            }
        }

        // Idle sway: only when Kinect is disconnected. A connected sensor that
        // briefly loses the viewer must keep the last eye pose instead of
        // swaying and jumping when tracking resumes.
        if self.idle_sway {
            let idle_tracker = !self.kinect_state.connected;
            let idle_mouse = self
                .last_mouse_eye
                .map(|t| now.duration_since(t).as_secs_f32() > 4.0)
                .unwrap_or(true);
            if idle_tracker && idle_mouse {
                self.pose_fast = false;
                self.target_eye.x = (elapsed * 0.45).sin() * 0.14;
                self.target_eye.y = (elapsed * 0.72).sin() * 0.04;
                self.target_eye.z = self.default_eye.z + (elapsed * 0.35).cos() * 0.08;
            }
        }

        // dt-independent damping. Kinect depth poses are already averaged in
        // the capture thread, so they get the adaptive follow filter, still
        // scaled by the smoothness slider.
        let base_rate = self.smoothing * 42.0;
        if dt > 1e-5 {
            let target_delta = self.target_eye - self.filter_prev_target;
            let target_speed = if target_delta.is_finite() {
                target_delta.length() / dt
            } else {
                0.0
            };
            self.filter_target_speed = self.filter_target_speed * 0.8 + target_speed * 0.2;
        }
        self.filter_prev_target = self.target_eye;
        // Kinect depth poses are absolute metres from the sensor. At rest damp
        // residual depth jitter, but open the filter as soon as the target
        // actually moves so fast motion is not lagged or rejected.
        let rate = if self.pose_fast {
            adaptive_follow_rate(base_rate, self.filter_target_speed)
        } else {
            base_rate
        };
        let alpha = 1.0 - (-rate * dt).exp();
        if !self.target_eye.is_finite() {
            self.target_eye = self.default_eye;
        }
        if !self.smoothed_eye.is_finite() {
            self.smoothed_eye = self.default_eye;
        }
        self.smoothed_eye = self.smoothed_eye.lerp(self.target_eye, alpha);
        if !self.smoothed_eye.is_finite() {
            self.smoothed_eye = self.default_eye;
        }
        self.render_state.eye = self.smoothed_eye;
        self.apply_web_surface_targets(dt);
        self.publish_web();
        self.refresh_web_qr();
    }

    fn apply_render_scale(&mut self) {
        // Prefer the projector resolution when it is open; otherwise render only at
        // the pixel size of the laptop preview stage instead of the whole window.
        let (base_w, base_h) = if let Some(ref pw) = self.projector_win {
            (pw.config.width as f32, pw.config.height as f32)
        } else if let Some(ref cw) = self.control_win {
            let s = cw.window.inner_size();
            if s.width == 0 || s.height == 0 {
                return;
            }
            let ppp = cw.window.scale_factor() as f32;
            let win_logical = EguiVec2::new(s.width as f32 / ppp, s.height as f32 / ppp);
            let (_, preview) = self.compute_stage_rects(win_logical);
            (preview.width() * ppp, preview.height() * ppp)
        } else {
            return;
        };
        let stage_w = (base_w * self.render_scale).round() as u32;
        let stage_h = (base_h * self.render_scale).round() as u32;
        let Some(ref mut r) = self.renderer else {
            return;
        };
        r.resize_render_target(stage_w.max(480), stage_h.max(270));
    }

    fn compute_stage_rects(&self, win_logical: EguiVec2) -> (Option<Rect>, Rect) {
        // Must match the SidePanel::exact_width() values in build_egui_ui,
        // otherwise the preview stage slips under the right panel and the
        // pointer/NDC mapping is off by the difference.
        let left_w = if self.panel_visible { LEFT_PANEL_W } else { 0.0 };
        let right_w = if self.panel_visible { RIGHT_PANEL_W } else { 0.0 };
        let pad = 16.0;
        let top_h = 62.0;
        let avail_x = left_w + pad;
        let avail_y = top_h;
        let avail_w = (win_logical.x - avail_x - right_w - pad).max(160.0);
        let avail_h = (win_logical.y - avail_y - pad).max(90.0);

        let proj_aspect = if let Some(ref pw) = self.projector_win {
            if pw.config.height > 0 {
                (pw.config.width as f32 / pw.config.height as f32).clamp(0.8, 3.0)
            } else {
                16.0 / 9.0
            }
        } else {
            16.0 / 9.0
        };

        let fit_box = |bx: f32, by: f32, bw: f32, bh: f32, asp: f32| -> Rect {
            let (w, h) = if bw / bh > asp {
                let h = bh;
                (h * asp, h)
            } else {
                let w = bw;
                (w, w / asp)
            };
            let x = bx + (bw - w) * 0.5;
            let y = by + (bh - h) * 0.5;
            Rect::from_min_size(Pos2::new(x, y), EguiVec2::new(w, h))
        };

        if self.input_output_split {
            let gap = 14.0;
            let half_w = ((avail_w - gap) * 0.5).max(80.0);
            let in_rect = fit_box(avail_x, avail_y, half_w, avail_h, 16.0 / 9.0);
            let out_rect = fit_box(avail_x + half_w + gap, avail_y, half_w, avail_h, proj_aspect);
            (Some(in_rect), out_rect)
        } else {
            let out_rect = fit_box(avail_x, avail_y, avail_w, avail_h, proj_aspect);
            (None, out_rect)
        }
    }

    fn hit_test(&self, pos: Pos2, input_rect_stage: Option<Rect>, preview_rect: Rect) -> Option<(usize, HandleKind, usize)> {
        if !self.show_laptop_preview {
            return None;
        }
        let radius = 12.0;
        let sel = self.render_state.selected_idx;

        if let (Some(in_stage), Some(s)) = (input_rect_stage, self.surfaces.get(sel)) {
            if s.surface_type != SurfaceType::Mask && in_stage.expand(radius).contains(pos) {
                let iw = in_stage.width().max(1.0);
                let ih = in_stage.height().max(1.0);
                let ix = in_stage.min.x;
                let iy = in_stage.min.y;
                let r = s.input_rect;
                let ic = [
                    Pos2::new(ix + r.x * iw, iy + r.y * ih),
                    Pos2::new(ix + (r.x + r.w) * iw, iy + r.y * ih),
                    Pos2::new(ix + (r.x + r.w) * iw, iy + (r.y + r.h) * ih),
                    Pos2::new(ix + r.x * iw, iy + (r.y + r.h) * ih),
                ];
                for (k, p) in ic.iter().enumerate() {
                    if p.distance(pos) <= radius {
                        return Some((sel, HandleKind::InputCorner, k));
                    }
                }
                let crop_box = Rect::from_two_pos(ic[0], ic[2]);
                if crop_box.contains(pos) {
                    return Some((sel, HandleKind::InputMove, 0));
                }
            }
        }

        let pw = preview_rect.width().max(1.0);
        let ph = preview_rect.height().max(1.0);
        let ox = preview_rect.min.x;
        let oy = preview_rect.min.y;

        let mut order: Vec<usize> = Vec::with_capacity(self.surfaces.len());
        if sel < self.surfaces.len() {
            order.push(sel);
        }
        for i in 0..self.surfaces.len() {
            if i != sel {
                order.push(i);
            }
        }

        for idx in &order {
            let s = &self.surfaces[*idx];
            if !s.enabled {
                continue;
            }
            if s.surface_type == SurfaceType::Polygon
                && self.edit_warp_corners
                && *idx == sel
            {
                for (k, wp) in s.warp_corners.iter().enumerate() {
                    let p = Pos2::new(ox + wp.x * pw, oy + wp.y * ph);
                    if p.distance(pos) <= radius {
                        return Some((*idx, HandleKind::Warp, k));
                    }
                }
            }
            for (k, pt) in s.points.iter().enumerate() {
                let p = Pos2::new(ox + pt.x * pw, oy + pt.y * ph);
                if p.distance(pos) <= radius {
                    return Some((*idx, HandleKind::Point, k));
                }
            }
            if s.surface_type == SurfaceType::Polygon && *idx == sel && s.points.len() < 16 {
                let n = s.points.len();
                for k in 0..n {
                    let a = s.points[k];
                    let b = s.points[(k + 1) % n];
                    let mp = Pos2::new(ox + (a.x + b.x) * 0.5 * pw, oy + (a.y + b.y) * 0.5 * ph);
                    if mp.distance(pos) <= 10.0 {
                        return Some((*idx, HandleKind::Midpoint, k));
                    }
                }
            }
        }

        let nx = (pos.x - ox) / pw;
        let ny = (pos.y - oy) / ph;
        if (0.0..=1.0).contains(&nx) && (0.0..=1.0).contains(&ny) {
            for idx in order {
                let s = &self.surfaces[idx];
                if s.enabled && point_in_polygon(nx, ny, &s.points) {
                    return Some((idx, HandleKind::Move, 0));
                }
            }
        }
        None
    }

    fn build_egui_ui(&mut self, event_loop: &ActiveEventLoop) -> egui::FullOutput {
        let Some(ref cw) = self.control_win else {
            return Default::default();
        };
        let win = cw.window.clone();
        let size = win.inner_size();
        let ppp = win.scale_factor() as f32;
        let win_logical = EguiVec2::new(size.width as f32 / ppp, size.height as f32 / ppp);

        let Some(es) = self.egui_state.as_mut() else {
            return Default::default();
        };
        let raw_input = es.take_egui_input(&win);

        let mut open_projector_requested = false;
        let mut toggle_fullscreen_requested = false;
        let mut layout_changed = false;

        let (input_stage_rect, preview_rect) = self.compute_stage_rects(win_logical);

        let egui_ctx = self.egui_ctx.clone();
        let full_output = egui_ctx.run(raw_input, |ctx| {
            // 1. Background Stage Frames & MadMapper Handles
            if self.show_laptop_preview {
                let painter = ctx.layer_painter(egui::LayerId::background());

                if let Some(in_rect) = input_stage_rect {
                    painter.text(
                        Pos2::new(in_rect.min.x, (in_rect.min.y - 16.0).max(4.0)),
                        egui::Align2::LEFT_TOP,
                        "Вход 3D (Input Crop)",
                        FontId::proportional(11.0),
                        Color32::from_rgb(100, 195, 225),
                    );
                    painter.rect_stroke(
                        in_rect,
                        3.0,
                        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(100, 195, 225, 70)),
                    );
                    if let Some(s) = self.surfaces.get(self.render_state.selected_idx) {
                        if s.surface_type != SurfaceType::Mask {
                            let iw = in_rect.width();
                            let ih = in_rect.height();
                            let ix = in_rect.min.x;
                            let iy = in_rect.min.y;
                            let r = s.input_rect;
                            let crop_rect = Rect::from_min_size(
                                Pos2::new(ix + r.x * iw, iy + r.y * ih),
                                EguiVec2::new(r.w * iw, r.h * ih),
                            );
                            painter.rect_stroke(
                                crop_rect,
                                0.0,
                                Stroke::new(1.75_f32, Color32::from_rgb(86, 204, 242)),
                            );
                            for corner in [
                                crop_rect.left_top(),
                                crop_rect.right_top(),
                                crop_rect.right_bottom(),
                                crop_rect.left_bottom(),
                            ] {
                                painter.rect_filled(
                                    Rect::from_center_size(corner, EguiVec2::splat(9.0)),
                                    2.0,
                                    Color32::from_rgb(86, 204, 242),
                                );
                            }
                        }
                    }
                }

                let frame_label = if let Some(ref name) = self.hdmi_monitor_name {
                    if self.projector_win.is_some() {
                        format!("Выход проектора -> HDMI ({name})")
                    } else {
                        format!("Выход проектора (найден {name})")
                    }
                } else {
                    "Выход проектора (Output)".to_string()
                };
                painter.text(
                    Pos2::new(preview_rect.min.x, (preview_rect.min.y - 16.0).max(4.0)),
                    egui::Align2::LEFT_TOP,
                    frame_label,
                    FontId::proportional(11.0),
                    Color32::from_rgb(229, 160, 64),
                );
                painter.rect_stroke(
                    preview_rect,
                    3.0,
                    Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(237, 237, 237, 45)),
                );

                if self.render_state.edit_mode {
                    let ox = preview_rect.min.x;
                    let oy = preview_rect.min.y;
                    let pw = preview_rect.width();
                    let ph = preview_rect.height();

                    for (si, s) in self.surfaces.iter().enumerate() {
                        if !s.enabled {
                            continue;
                        }
                        let is_sel = si == self.render_state.selected_idx;
                        let is_mask = s.surface_type == SurfaceType::Mask;
                        let stroke_col = if is_mask {
                            if is_sel {
                                Color32::from_rgb(235, 87, 87)
                            } else {
                                Color32::from_rgba_unmultiplied(235, 87, 87, 120)
                            }
                        } else if is_sel {
                            Color32::from_rgb(229, 160, 64)
                        } else {
                            Color32::from_rgba_unmultiplied(237, 237, 237, 90)
                        };
                        let pts: Vec<Pos2> = s
                            .points
                            .iter()
                            .map(|p| Pos2::new(ox + p.x * pw, oy + p.y * ph))
                            .collect();
                        if pts.len() >= 2 {
                            painter.add(egui::Shape::closed_line(
                                pts.clone(),
                                Stroke::new(if is_sel { 2.0_f32 } else { 1.0_f32 }, stroke_col),
                            ));
                        }

                        if is_sel && s.surface_type == SurfaceType::Polygon && self.edit_warp_corners {
                            let wpts: Vec<Pos2> = s
                                .warp_corners
                                .iter()
                                .map(|p| Pos2::new(ox + p.x * pw, oy + p.y * ph))
                                .collect();
                            painter.add(egui::Shape::closed_line(
                                wpts.clone(),
                                Stroke::new(1.25_f32, Color32::from_rgba_unmultiplied(237, 237, 237, 170)),
                            ));
                            for wp in wpts {
                                painter.rect_filled(
                                    Rect::from_center_size(wp, EguiVec2::splat(10.0)),
                                    2.0,
                                    Color32::from_rgb(237, 237, 237),
                                );
                            }
                        }

                        if is_sel && s.surface_type == SurfaceType::Polygon && s.points.len() < 16 {
                            for k in 0..pts.len() {
                                let a = pts[k];
                                let b = pts[(k + 1) % pts.len()];
                                let mp = Pos2::new((a.x + b.x) * 0.5, (a.y + b.y) * 0.5);
                                painter.circle_filled(mp, 6.0, Color32::from_rgb(35, 35, 37));
                                painter.circle_stroke(
                                    mp,
                                    6.0,
                                    Stroke::new(1.25_f32, Color32::from_rgba_unmultiplied(237, 237, 237, 120)),
                                );
                                painter.text(
                                    mp,
                                    egui::Align2::CENTER_CENTER,
                                    "+",
                                    FontId::proportional(11.0),
                                    Color32::from_rgb(237, 237, 237),
                                );
                            }
                        }

                        for (vi, p) in pts.iter().enumerate() {
                            let is_node_sel =
                                self.selected_point == Some((si, HandleKind::Point, vi));
                            let fill = if is_node_sel {
                                Color32::from_rgb(229, 160, 64)
                            } else if is_mask {
                                Color32::from_rgb(235, 87, 87)
                            } else if is_sel {
                                Color32::from_rgb(245, 245, 245)
                            } else {
                                Color32::from_rgba_unmultiplied(161, 161, 166, 180)
                            };
                            painter.circle_filled(*p, if is_node_sel { 7.5 } else { 6.0 }, fill);
                            painter.circle_stroke(*p, 6.0, Stroke::new(1.5_f32, Color32::from_rgb(15, 15, 16)));
                        }
                    }
                }
            }

            // 2. MadMapper Top Toolbar
            egui::TopBottomPanel::top("mad_toolbar")
                .exact_height(38.0)
                .frame(
                    egui::Frame::none()
                        .fill(Color32::from_rgb(18, 18, 20))
                        .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(237, 237, 237, 20)))
                        .inner_margin(egui::Margin::symmetric(12.0, 6.0)),
                )
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        ui.label(
                            egui::RichText::new("WALL PORTAL · MAPPER")
                                .strong()
                                .size(13.0)
                                .color(Color32::from_rgb(229, 160, 64)),
                        );

                        let hdmi_col = if self.hdmi_monitor_name.is_some() && self.projector_win.is_some() {
                            Color32::from_rgb(76, 195, 138)
                        } else if self.hdmi_monitor_name.is_some() {
                            Color32::from_rgb(229, 160, 64)
                        } else {
                            Color32::from_rgb(133, 133, 139)
                        };
                        let (r_dot, _) = ui.allocate_exact_size(EguiVec2::splat(8.0), egui::Sense::hover());
                        ui.painter().circle_filled(r_dot.center(), 4.0, hdmi_col);
                        let hdmi_txt = match (&self.hdmi_monitor_name, self.projector_win.is_some()) {
                            (Some(n), true) => format!("HDMI: {n}"),
                            (Some(n), false) => format!("Найден HDMI: {n}"),
                            (None, true) => "Окно проектора".to_string(),
                            (None, false) => "HDMI не подключён".to_string(),
                        };
                        ui.label(egui::RichText::new(hdmi_txt).size(12.0));

                        if ui
                            .button(if self.projector_win.is_some() {
                                "Откл. проектор"
                            } else {
                                "На проектор (HDMI)"
                            })
                            .clicked()
                        {
                            open_projector_requested = true;
                        }

                        ui.separator();

                        if ui.selectable_label(!self.input_output_split, "Выход").clicked() {
                            self.input_output_split = false;
                        }
                        if ui.selectable_label(self.input_output_split, "Input + Output").clicked() {
                            self.input_output_split = true;
                        }

                        ui.separator();

                        if ui
                            .selectable_label(self.render_state.edit_mode, "Маппинг [Tab]")
                            .clicked()
                        {
                            self.render_state.edit_mode = !self.render_state.edit_mode;
                        }
                        if ui
                            .selectable_label(self.projector_grid, "Сетка на стене [G]")
                            .clicked()
                        {
                            self.projector_grid = !self.projector_grid;
                        }
                        if ui
                            .selectable_label(self.render_state.align_mask, "Контур [M]")
                            .clicked()
                        {
                            self.render_state.align_mask = !self.render_state.align_mask;
                        }

                        ui.separator();

                        if ui.button(if self.show_laptop_preview { "Превью: ВКЛ" } else { "Превью: ВЫКЛ" }).clicked() {
                            self.show_laptop_preview = !self.show_laptop_preview;
                        }
                        if ui.button("Панели [H]").clicked() {
                            self.panel_visible = !self.panel_visible;
                        }
                        if ui.button("Экран [F]").clicked() {
                            toggle_fullscreen_requested = true;
                        }

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let (kinect_col, kinect_txt) = if !self.kinect_state.connected {
                                (Color32::from_rgb(229, 72, 77), "Кинект оффлайн".to_string())
                            } else if self.kinect_state.head.is_some() {
                                (Color32::from_rgb(76, 195, 138), "Кинект: голова".to_string())
                            } else {
                                (
                                    Color32::from_rgb(229, 160, 64),
                                    format!("Кинект: {:.0} FPS", self.kinect_state.fps),
                                )
                            };
                            ui.label(egui::RichText::new(kinect_txt).size(11.0));
                            let (pd, _) = ui.allocate_exact_size(EguiVec2::splat(8.0), egui::Sense::hover());
                            ui.painter().circle_filled(pd.center(), 4.0, kinect_col);
                            ui.label(
                                egui::RichText::new(format!("{} fps", self.fps_display))
                                    .monospace()
                                    .size(12.0),
                            );
                        });
                    });
                });

            // 3. Left MadMapper Surfaces & Calibration Sidebar
            if self.panel_visible {
                egui::SidePanel::left("mapping_panel")
                    .exact_width(LEFT_PANEL_W)
                    .frame(
                        egui::Frame::none()
                            .fill(Color32::from_rgb(15, 15, 16))
                            .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(237, 237, 237, 20)))
                            .inner_margin(10.0),
                    )
                    .show(ctx, |ui| {
                        egui::ScrollArea::vertical().show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 7.0;

                            ui.label(
                                egui::RichText::new("Поверхности (Маппинг)")
                                    .strong()
                                    .size(14.0)
                                    .color(Color32::from_rgb(237, 237, 237)),
                            );

                            ui.horizontal_wrapped(|ui| {
                                if ui.button("+ Quad").clicked() {
                                    let id = format!("surface-{}", self.next_id);
                                    let name = format!("Quad {}", self.next_id);
                                    self.next_id += 1;
                                    self.surfaces.push(Surface::new_quad(id, name));
                                    self.render_state.selected_idx = self.surfaces.len() - 1;
                                    layout_changed = true;
                                }
                                if ui.button("+ Полигон").clicked() {
                                    let id = format!("surface-{}", self.next_id);
                                    let name = format!("Полигон {}", self.next_id);
                                    self.next_id += 1;
                                    self.surfaces.push(Surface::new_polygon(id, name));
                                    self.render_state.selected_idx = self.surfaces.len() - 1;
                                    layout_changed = true;
                                }
                                if ui.button("+ Маска").clicked() {
                                    let id = format!("mask-{}", self.next_id);
                                    let name = format!("Маска {}", self.next_id);
                                    self.next_id += 1;
                                    self.surfaces.push(Surface::new_mask(id, name));
                                    self.render_state.selected_idx = self.surfaces.len() - 1;
                                    layout_changed = true;
                                }
                                if ui.button("2 створки").clicked() {
                                    let mut l = Surface::new_quad("surface-l".into(), "Левая".into());
                                    l.points = vec![
                                        Point2 { x: 0.03, y: 0.06 },
                                        Point2 { x: 0.48, y: 0.06 },
                                        Point2 { x: 0.48, y: 0.94 },
                                        Point2 { x: 0.03, y: 0.94 },
                                    ];
                                    l.sync_quad_warp();
                                    l.input_rect = mapper::InputRect { x: 0.0, y: 0.0, w: 0.46, h: 1.0 };

                                    let mut r = Surface::new_quad("surface-r".into(), "Правая".into());
                                    r.points = vec![
                                        Point2 { x: 0.52, y: 0.06 },
                                        Point2 { x: 0.97, y: 0.06 },
                                        Point2 { x: 0.97, y: 0.94 },
                                        Point2 { x: 0.52, y: 0.94 },
                                    ];
                                    r.sync_quad_warp();
                                    r.input_rect = mapper::InputRect { x: 0.54, y: 0.0, w: 0.46, h: 1.0 };

                                    self.surfaces = vec![l, r];
                                    self.render_state.selected_idx = 0;
                                    self.selected_point = None;
                                    self.drag = None;
                                    layout_changed = true;
                                }
                            });

                            ui.separator();

                            let surf_len = self.surfaces.len();
                            let mut swap_req: Option<(usize, usize)> = None;
                            for i in 0..surf_len {
                                let sel = i == self.render_state.selected_idx;
                                let tag = match self.surfaces[i].surface_type {
                                    SurfaceType::Quad => "[Q]",
                                    SurfaceType::Polygon => "[P]",
                                    SurfaceType::Mask => "[M]",
                                };
                                ui.horizontal(|ui| {
                                    if ui.checkbox(&mut self.surfaces[i].enabled, "").changed() {
                                        layout_changed = true;
                                    }
                                    if ui
                                        .selectable_label(sel, format!("{tag} {}", self.surfaces[i].name))
                                        .clicked()
                                    {
                                        self.render_state.selected_idx = i;
                                    }
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        if i + 1 < surf_len && ui.small_button("v").clicked() {
                                            swap_req = Some((i, i + 1));
                                        }
                                        if i > 0 && ui.small_button("^").clicked() {
                                            swap_req = Some((i, i - 1));
                                        }
                                    });
                                });
                            }
                            if let Some((a, b)) = swap_req {
                                self.surfaces.swap(a, b);
                                if self.render_state.selected_idx == a {
                                    self.render_state.selected_idx = b;
                                } else if self.render_state.selected_idx == b {
                                    self.render_state.selected_idx = a;
                                }
                                layout_changed = true;
                            }

                            ui.separator();

                            let sel_idx = self.render_state.selected_idx;
                            let mut dup_idx: Option<usize> = None;
                            let mut del_idx: Option<usize> = None;
                            if let Some(s) = self.surfaces.get_mut(sel_idx) {
                                ui.label(
                                    egui::RichText::new(format!("Слой: {}", s.name))
                                        .size(12.0)
                                        .color(Color32::from_rgb(229, 160, 64)),
                                );
                                ui.horizontal_wrapped(|ui| {
                                    if ui.button("На весь экран").clicked() {
                                        s.reset_fullscreen();
                                        layout_changed = true;
                                    }
                                    if ui.button("Копия").clicked() {
                                        dup_idx = Some(sel_idx);
                                    }
                                    if s.surface_type != SurfaceType::Mask {
                                        if ui.button("Флип Г").clicked() {
                                            s.flip_x = !s.flip_x;
                                            layout_changed = true;
                                        }
                                        if ui.button("Флип В").clicked() {
                                            s.flip_y = !s.flip_y;
                                            layout_changed = true;
                                        }
                                        if ui.button(format!("Поворот {}°", (s.uv_rot & 3) as u16 * 90)).clicked() {
                                            s.uv_rot = (s.uv_rot + 1) & 3;
                                            layout_changed = true;
                                        }
                                    }
                                    if surf_len > 1 && ui.button("Удалить").clicked() {
                                        del_idx = Some(sel_idx);
                                    }
                                });

                                if s.surface_type == SurfaceType::Polygon {
                                    ui.horizontal(|ui| {
                                        ui.checkbox(&mut self.edit_warp_corners, "Перспектива (4 угла)");
                                        if ui.button("По границам").clicked() {
                                            s.fit_warp_to_bounds();
                                            layout_changed = true;
                                        }
                                    });
                                }

                                if ui.add(egui::Slider::new(&mut s.opacity, 0.0..=1.0).text("Прозрачн.")).changed() {
                                    layout_changed = true;
                                }
                                if s.surface_type != SurfaceType::Mask {
                                    if ui.add(egui::Slider::new(&mut s.brightness, 0.2..=1.6).text("Яркость")).changed() {
                                        layout_changed = true;
                                    }
                                    if ui.add(egui::Slider::new(&mut s.vignette, 0.0..=0.6).text("Виньетка")).changed() {
                                        layout_changed = true;
                                    }
                                    if ui.add(egui::Slider::new(&mut s.warmth, -0.3..=0.3).text("Теплота")).changed() {
                                        layout_changed = true;
                                    }
                                }
                                if ui.add(egui::Slider::new(&mut s.feather, 0.0..=0.15).text("Мягкий край")).changed() {
                                    layout_changed = true;
                                }

                                if s.surface_type != SurfaceType::Mask {
                                    ui.separator();
                                    ui.horizontal(|ui| {
                                        ui.label(egui::RichText::new("Обрезка входа (Input)").size(11.0));
                                        if ui.small_button("1:1").clicked() {
                                            s.input_rect = mapper::InputRect::default();
                                            layout_changed = true;
                                        }
                                    });
                                    ui.horizontal(|ui| {
                                        let mut rect_changed = false;
                                        if ui.add(egui::DragValue::new(&mut s.input_rect.x).speed(0.01).range(0.0..=0.95).prefix("X:")).changed() {
                                            rect_changed = true;
                                        }
                                        if ui.add(egui::DragValue::new(&mut s.input_rect.y).speed(0.01).range(0.0..=0.95).prefix("Y:")).changed() {
                                            rect_changed = true;
                                        }
                                        if ui.add(egui::DragValue::new(&mut s.input_rect.w).speed(0.01).range(0.05..=1.0).prefix("W:")).changed() {
                                            rect_changed = true;
                                        }
                                        if ui.add(egui::DragValue::new(&mut s.input_rect.h).speed(0.01).range(0.05..=1.0).prefix("H:")).changed() {
                                            rect_changed = true;
                                        }
                                        if rect_changed {
                                            clamp_input_rect(&mut s.input_rect);
                                            layout_changed = true;
                                        }
                                    });
                                }
                            }
                            if let Some(di) = dup_idx {
                                if let Some(mut copy) = self.surfaces.get(di).cloned() {
                                    copy.id = format!("surface-{}", self.next_id);
                                    copy.name = format!("{} *", copy.name);
                                    self.next_id += 1;
                                    for p in &mut copy.points {
                                        p.x = (p.x + 0.03).min(0.98);
                                        p.y = (p.y + 0.03).min(0.98);
                                    }
                                    if copy.surface_type == SurfaceType::Polygon {
                                        // sync_quad_warp is a no-op for polygons;
                                        // shift its perspective corners too or the
                                        // copy renders exactly on top of the original.
                                        for p in &mut copy.warp_corners {
                                            p.x = (p.x + 0.03).min(0.98);
                                            p.y = (p.y + 0.03).min(0.98);
                                        }
                                    } else {
                                        copy.sync_quad_warp();
                                    }
                                    self.surfaces.push(copy);
                                    self.render_state.selected_idx = self.surfaces.len() - 1;
                                    self.selected_point = None;
                                    self.drag = None;
                                    layout_changed = true;
                                }
                            }
                            if let Some(di) = del_idx {
                                self.surfaces.remove(di);
                                self.render_state.selected_idx = 0;
                                self.selected_point = None;
                                self.drag = None;
                                layout_changed = true;
                            }

                            ui.separator();
                            ui.label(egui::RichText::new("Калибровка").size(12.0));
                            ui.checkbox(&mut self.render_state.show_grid, "Сетка в превью");
                            ui.checkbox(&mut self.projector_grid, "Сетка на проекторе [G]");
                            ui.checkbox(&mut self.render_state.align_mask, "Контур стен [M]");
                            ui.label(
                                egui::RichText::new("Тяни узлы в превью · Стрелки 1px · ПКМ убрать точку")
                                    .size(10.5)
                                    .color(Color32::from_rgb(133, 133, 139)),
                            );
                        });
                    });

                // 4. Right Inspector: 3D Scene & Kinect
                egui::SidePanel::right("scene_panel")
                    .exact_width(RIGHT_PANEL_W)
                    .frame(
                        egui::Frame::none()
                            .fill(Color32::from_rgb(15, 15, 16))
                            .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(237, 237, 237, 20)))
                            .inner_margin(10.0),
                    )
                    .show(ctx, |ui| {
                        ui.horizontal(|ui| {
                            ui.selectable_value(&mut self.right_tab, RightTab::Scene, "Сцена");
                            ui.selectable_value(&mut self.right_tab, RightTab::Kinect, "Кинект");
                        });
                        ui.separator();
                        egui::ScrollArea::vertical().show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 7.0;
                            // Slider + label + value box must fit the panel width.
                            ui.spacing_mut().slider_width = 92.0;

                            if self.right_tab == RightTab::Scene {
                            // Section 2: World
                            egui::CollapsingHeader::new("Источник: Мир 3D")
                                .default_open(true)
                                .show(ui, |ui| {
                                    let prev_world = self.render_state.world;
                                    ui.horizontal_wrapped(|ui| {
                                        ui.selectable_value(&mut self.render_state.world, WorldKind::Voxel, "Руины");
                                        ui.selectable_value(&mut self.render_state.world, WorldKind::Neon, "Тоннель");
                                        if self.bluemap_available {
                                            ui.selectable_value(&mut self.render_state.world, WorldKind::BlueMap, "Мой мир");
                                        }
                                        ui.selectable_value(&mut self.render_state.world, WorldKind::Village, "Деревня");
                                    });
                                    if self.render_state.world != prev_world {
                                        layout_changed = true;
                                    }

                                    if self.render_state.world == WorldKind::BlueMap {
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "Поз: {:.0}, {:.0}, {:.0}",
                                                self.render_state.bm_origin.x,
                                                self.render_state.bm_origin.y,
                                                self.render_state.bm_origin.z
                                            ))
                                            .monospace()
                                            .size(11.0)
                                            .color(Color32::from_rgb(161, 161, 166)),
                                        );
                                        let mut bm_changed = false;
                                        bm_changed |= ui.add(egui::Slider::new(&mut self.render_state.bm_yaw_deg, -180.0..=180.0).text("Поворот")).changed();
                                        bm_changed |= ui.add(egui::Slider::new(&mut self.render_state.bm_pitch_deg, -75.0..=65.0).text("Наклон")).changed();
                                        bm_changed |= ui.add(egui::Slider::new(&mut self.render_state.bm_height_offset, -30.0..=30.0).text("Высота Y")).changed();
                                        bm_changed |= ui.add(egui::Slider::new(&mut self.render_state.bm_scale, 0.08..=1.0).text("Масштаб")).changed();
                                        bm_changed |= ui
                                            .add(
                                                egui::Slider::new(&mut self.render_state.bm_hires_radius, 16.0..=240.0)
                                                    .text("Радиус, блоки"),
                                            )
                                            .changed();
                                        bm_changed |= ui.add(egui::Slider::new(&mut self.render_state.sun_strength, 0.0..=1.0).text("День/Ночь")).changed();
                                        bm_changed |= ui.checkbox(&mut self.render_state.shader_enabled, "Шейдеры и туман").changed();
                                        bm_changed |= ui.checkbox(&mut self.auto_day_cycle, "Суточный цикл").changed();
                                        if bm_changed {
                                            layout_changed = true;
                                        }

                                        ui.horizontal(|ui| {
                                            ui.label("Точки:");
                                            if ui.small_button("+ Точка").clicked() {
                                                let n = self.bookmarks.len() + 1;
                                                self.bookmarks.push(Bookmark {
                                                    name: format!("Точка {n}"),
                                                    origin: self.render_state.bm_origin.to_array(),
                                                    yaw_deg: self.render_state.bm_yaw_deg,
                                                    pitch_deg: self.render_state.bm_pitch_deg,
                                                });
                                                layout_changed = true;
                                            }
                                        });
                                        ui.horizontal_wrapped(|ui| {
                                            for bm in &self.bookmarks {
                                                if ui.button(&bm.name).clicked() {
                                                    self.flight = Some(Flight {
                                                        start: Instant::now(),
                                                        duration_sec: 0.9,
                                                        from_origin: self.render_state.bm_origin,
                                                        from_yaw: self.render_state.bm_yaw_deg,
                                                        from_pitch: self.render_state.bm_pitch_deg,
                                                        to_origin: Vec3::from_array(bm.origin),
                                                        to_yaw: bm.yaw_deg,
                                                        to_pitch: bm.pitch_deg,
                                                    });
                                                }
                                            }
                                        });
                                    }

                                    if self.render_state.world == WorldKind::Village {
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "Поз: {:.0}, {:.0}, {:.0}",
                                                self.render_state.village_pos.x,
                                                self.render_state.village_pos.y,
                                                self.render_state.village_pos.z
                                            ))
                                            .monospace()
                                            .size(11.0)
                                            .color(Color32::from_rgb(161, 161, 166)),
                                        );
                                        let verr = self
                                            .renderer
                                            .as_ref()
                                            .and_then(|r| r.village_error())
                                            .map(|s| s.to_string());
                                        if let Some(err) = verr {
                                            ui.label(
                                                egui::RichText::new(err)
                                                    .size(11.0)
                                                    .color(Color32::from_rgb(235, 87, 87)),
                                            );
                                        } else {
                                            ui.label(
                                                egui::RichText::new(
                                                    "Minecraft Village · JoepHc · CC-BY 4.0",
                                                )
                                                .size(10.5)
                                                .color(Color32::from_rgb(161, 161, 166)),
                                            );
                                            if ui
                                                .add(
                                                    egui::Slider::new(
                                                        &mut self.render_state.village_scale,
                                                        0.05..=1.0,
                                                    )
                                                    .text("Масштаб"),
                                                )
                                                .changed()
                                            {
                                                layout_changed = true;
                                            }
                                            ui.label(
                                                egui::RichText::new(
                                                    "Обзор: ЛКМ/ПКМ-перетаскивание · полёт: WASD/Space/Shift · клик по модели — выбрать локацию · R — сброс",
                                                )
                                                .size(10.0)
                                                .color(Color32::from_rgb(133, 133, 139)),
                                            );
                                            if ui.button("Сбросить камеру").clicked() {
                                                reset_village_camera(&mut self.render_state);
                                                layout_changed = true;
                                            }
                                        }
                                    }

                                    let prev_weather = self.render_state.weather;
                                    ui.horizontal(|ui| {
                                        ui.selectable_value(&mut self.render_state.weather, WeatherKind::Off, "Ясно");
                                        ui.selectable_value(&mut self.render_state.weather, WeatherKind::Dust, "Пыль");
                                        ui.selectable_value(&mut self.render_state.weather, WeatherKind::Rain, "Дождь");
                                        ui.selectable_value(&mut self.render_state.weather, WeatherKind::Snow, "Снег");
                                    });
                                    if self.render_state.weather != prev_weather {
                                        layout_changed = true;
                                    }

                                    ui.horizontal(|ui| {
                                        if ui.selectable_label(self.quality_mode == QualityMode::Auto, "Авто 60").clicked() {
                                            self.quality_mode = QualityMode::Auto;
                                            self.auto_raise_locked = false;
                                            self.last_raise_elapsed = -100.0;
                                            self.render_scale = 1.0;
                                            self.apply_render_scale();
                                            layout_changed = true;
                                        }
                                        if ui.selectable_label(self.quality_mode == QualityMode::Sharp, "Четко").clicked() {
                                            self.quality_mode = QualityMode::Sharp;
                                            self.auto_raise_locked = false;
                                            self.render_scale = 1.0;
                                            self.apply_render_scale();
                                            layout_changed = true;
                                        }
                                        if ui.selectable_label(self.quality_mode == QualityMode::Fast, "Быстро").clicked() {
                                            self.quality_mode = QualityMode::Fast;
                                            self.auto_raise_locked = false;
                                            self.render_scale = 0.65;
                                            self.apply_render_scale();
                                            layout_changed = true;
                                        }
                                    });

                                    ui.horizontal(|ui| {
                                        if ui.add(egui::DragValue::new(&mut self.render_state.portal_w).speed(0.05).range(0.3..=5.0).prefix("Ш: ")).changed() {
                                            layout_changed = true;
                                        }
                                        if ui.add(egui::DragValue::new(&mut self.render_state.portal_h).speed(0.05).range(0.3..=4.0).prefix("В: ")).changed() {
                                            layout_changed = true;
                                        }
                                        if ui.button("В по области").clicked() {
                                            // Physical aspect of the selected surface on the wall:
                                            // (dx * projector_aspect) / dy in output pixels.
                                            if let Some(s) = self.surfaces.get(self.render_state.selected_idx) {
                                                if !s.points.is_empty() {
                                                    let min_x = s.points.iter().map(|p| p.x).fold(f32::INFINITY, f32::min);
                                                    let max_x = s.points.iter().map(|p| p.x).fold(f32::NEG_INFINITY, f32::max);
                                                    let min_y = s.points.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
                                                    let max_y = s.points.iter().map(|p| p.y).fold(f32::NEG_INFINITY, f32::max);
                                                    let dx = (max_x - min_x).max(1e-4);
                                                    let dy = (max_y - min_y).max(1e-4);
                                                    let proj_aspect = (preview_rect.width()
                                                        / preview_rect.height().max(1.0))
                                                    .clamp(0.5, 4.0);
                                                    let ratio = dx * proj_aspect / dy;
                                                    self.render_state.portal_h =
                                                        (self.render_state.portal_w / ratio.max(0.1))
                                                            .clamp(0.3, 4.0);
                                                    layout_changed = true;
                                                }
                                            }
                                        }
                                    });
                                    ui.label(
                                        egui::RichText::new("Пропорции Ш/В должны совпадать с пропорциями окна на стене")
                                            .size(10.0)
                                            .color(Color32::from_rgb(133, 133, 139)),
                                    );

                                    // FOV zoom: scales the world frustum only, the
                                    // window frame keeps the physical projection.
                                    if ui
                                        .add(
                                            egui::Slider::new(&mut self.render_state.fov_scale, 0.5..=2.0)
                                                .text("FOV"),
                                        )
                                        .changed()
                                    {
                                        layout_changed = true;
                                    }
                                });

                            // Section 2b: Window-in-the-wall effect
                            egui::CollapsingHeader::new("Окно в стене")
                                .default_open(true)
                                .show(ui, |ui| {
                                    if ui
                                        .checkbox(&mut self.render_state.window_effect, "Эффект окна")
                                        .changed()
                                    {
                                        layout_changed = true;
                                    }
                                    if ui
                                        .add(
                                            egui::Slider::new(
                                                &mut self.render_state.window_depth,
                                                0.05..=0.40,
                                            )
                                            .text("Глубина, м"),
                                        )
                                        .changed()
                                    {
                                        layout_changed = true;
                                    }
                                    if ui
                                        .add(
                                            egui::Slider::new(&mut self.render_state.bm_fog, 0.2..=3.0)
                                                .text("Туман"),
                                        )
                                        .changed()
                                    {
                                        layout_changed = true;
                                    }
                                    ui.label(
                                        egui::RichText::new(
                                            "Ш/В портала = размер всего прямоугольника на стене, от него зависит параллакс",
                                        )
                                        .size(10.0)
                                        .color(Color32::from_rgb(133, 133, 139)),
                                    );
                                });

                            egui::CollapsingHeader::new("Взгляд")
                                .default_open(true)
                                .show(ui, |ui| {
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "X {:.2}  Y {:.2}  Z {:.2}",
                                            self.smoothed_eye.x, self.smoothed_eye.y, self.smoothed_eye.z
                                        ))
                                        .monospace()
                                        .size(11.0),
                                    );
                                    ui.checkbox(&mut self.mouse_sim, "Мышь на превью");
                                    ui.checkbox(&mut self.idle_sway, "Дыхание в покое");
                                    if ui
                                        .add(egui::Slider::new(&mut self.smoothing, 0.05..=1.0).text("Плавность"))
                                        .changed()
                                    {
                                        layout_changed = true;
                                    }
                                    if ui.button("Сбросить взгляд").clicked() {
                                        self.target_eye = self.default_eye;
                                        self.smoothed_eye = self.default_eye;
                                        self.last_mouse_eye = None;
                                        self.pose_fast = false;
                                    }
                                    ui.label(
                                        egui::RichText::new("Параллакс от положения глаз: Kinect или мышь на превью")
                                            .size(10.0)
                                            .color(Color32::from_rgb(133, 133, 139)),
                                    );
                                });
                            ui.label(
                                egui::RichText::new("WASD полет · ПКМ обзор · R сброс")
                                    .size(10.5)
                                    .color(Color32::from_rgb(133, 133, 139)),
                            );
                            } else {
                            egui::CollapsingHeader::new("Кинект v1")
                                .default_open(true)
                                .show(ui, |ui| {
                                    let connected = self.kinect_state.connected;
                                    let has_head = self.kinect_state.head.is_some();
                                    let mut cfg_changed = false;
                                    let status_col = if !connected {
                                        Color32::from_rgb(229, 72, 77)
                                    } else if has_head {
                                        Color32::from_rgb(76, 195, 138)
                                    } else {
                                        Color32::from_rgb(229, 160, 64)
                                    };
                                    ui.horizontal(|ui| {
                                        let (dot, _) = ui.allocate_exact_size(
                                            EguiVec2::splat(10.0),
                                            egui::Sense::hover(),
                                        );
                                        ui.painter().circle_filled(dot.center(), 5.0, status_col);
                                        let txt = if !connected {
                                            "Нет устройства".to_string()
                                        } else if let Some(head) = self.kinect_state.head {
                                            format!("Голова найдена · {} точек", head.pixels)
                                        } else {
                                            "Подключён, ищу голову".to_string()
                                        };
                                        ui.label(egui::RichText::new(txt).size(11.5));
                                    });
                                    if let Some(err) = &self.kinect_state.error {
                                        ui.label(
                                            egui::RichText::new(err)
                                                .size(10.0)
                                                .color(Color32::from_rgb(235, 87, 87)),
                                        );
                                    }
                                    if connected {
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "Глубина {:.0} FPS · RGB {:.0} FPS · кадров {}",
                                                self.kinect_state.fps,
                                                self.kinect_state.video_fps,
                                                self.kinect_state.frames
                                            ))
                                            .monospace()
                                            .size(10.5)
                                            .color(Color32::from_rgb(161, 161, 166)),
                                        );
                                    }
                                    if let Some(err) = &self.web_info.error {
                                        ui.label(
                                            egui::RichText::new(format!("Веб-пульт: {err}"))
                                                .size(10.0)
                                                .color(Color32::from_rgb(235, 87, 87)),
                                        );
                                    } else {
                                        let web_url = self.web_url();
                                        ui.label(
                                            egui::RichText::new(format!("Веб-пульт: {web_url}"))
                                                .monospace()
                                                .size(10.0)
                                                .color(Color32::from_rgb(229, 160, 64)),
                                        );
                                        if let Some(qr) = &self.web_qr_tex {
                                            let qr_px = 128.0;
                                            let (rect, _) = ui.allocate_exact_size(
                                                EguiVec2::splat(qr_px),
                                                egui::Sense::hover(),
                                            );
                                            ui.painter().rect_filled(
                                                rect,
                                                4.0,
                                                Color32::from_rgb(237, 237, 237),
                                            );
                                            ui.painter().image(
                                                qr.id(),
                                                rect.shrink(4.0),
                                                Rect::from_min_max(
                                                    Pos2::ZERO,
                                                    Pos2::new(1.0, 1.0),
                                                ),
                                                Color32::WHITE,
                                            );
                                        }
                                        ui.label(
                                            egui::RichText::new(
                                                "QR обновляется при смене Wi‑Fi сети / IP",
                                            )
                                            .size(9.5)
                                            .color(Color32::from_rgb(133, 133, 139)),
                                        );
                                    }

                                    ui.horizontal(|ui| {
                                        if ui
                                            .selectable_label(!self.kinect_config.preview_rgb, "Глубина")
                                            .clicked()
                                            && self.kinect_config.preview_rgb
                                        {
                                            self.kinect_config.preview_rgb = false;
                                            cfg_changed = true;
                                        }
                                        if ui
                                            .selectable_label(self.kinect_config.preview_rgb, "RGB-камера")
                                            .clicked()
                                            && !self.kinect_config.preview_rgb
                                        {
                                            self.kinect_config.preview_rgb = true;
                                            cfg_changed = true;
                                        }
                                    });
                                    let preview_tex = if self.kinect_config.preview_rgb {
                                        self.kinect_video_tex.as_ref()
                                    } else {
                                        self.kinect_preview_tex.as_ref()
                                    };
                                    if let Some(tex) = preview_tex {
                                        let width = ui.available_width().max(120.0);
                                        let height = width * 3.0 / 4.0;
                                        let (slot, _) = ui.allocate_exact_size(
                                            EguiVec2::new(width, height),
                                            egui::Sense::hover(),
                                        );
                                        let painter = ui.painter_at(slot);
                                        painter.rect_filled(slot, 3.0, Color32::from_rgb(10, 10, 12));
                                        painter.image(
                                            tex.id(),
                                            slot,
                                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                            Color32::WHITE,
                                        );
                                        if !self.kinect_config.preview_rgb {
                                            if let Some(head) = self.kinect_state.head {
                                                let px = |x: f32, y: f32| {
                                                    Pos2::new(
                                                        slot.min.x
                                                            + x / kinect::KINECT_W as f32
                                                                * slot.width(),
                                                        slot.min.y
                                                            + y / kinect::KINECT_H as f32
                                                                * slot.height(),
                                                    )
                                                };
                                                let r = Rect::from_min_max(
                                                    px(head.head_box[0], head.head_box[1]),
                                                    px(head.head_box[2], head.head_box[3]),
                                                );
                                                painter.rect_stroke(
                                                    r,
                                                    2.0,
                                                    Stroke::new(
                                                        1.5_f32,
                                                        Color32::from_rgb(76, 195, 138),
                                                    ),
                                                );
                                                painter.circle_filled(
                                                    r.center(),
                                                    3.0,
                                                    Color32::from_rgb(229, 160, 64),
                                                );
                                            }
                                        }
                                    } else {
                                        let msg = if self.kinect_config.preview_rgb {
                                            "RGB-превью пока недоступно"
                                        } else {
                                            "Превью глубины пока недоступно"
                                        };
                                        ui.label(
                                            egui::RichText::new(msg)
                                                .size(10.0)
                                                .color(Color32::from_rgb(133, 133, 139)),
                                        );
                                    }
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "X {:.2}  Y {:.2}  Z {:.2}",
                                            self.smoothed_eye.x, self.smoothed_eye.y, self.smoothed_eye.z
                                        ))
                                        .monospace()
                                        .size(11.0),
                                    );

                                    ui.separator();
                                    ui.label(
                                        egui::RichText::new("Положение Kinect относительно картинки")
                                            .size(12.0),
                                    );
                                    let (pw, ph) = (
                                        self.render_state.portal_w,
                                        self.render_state.portal_h,
                                    );
                                    if kinect_position_pad(
                                        ui,
                                        &mut self.kinect_config,
                                        pw,
                                        ph,
                                    ) {
                                        cfg_changed = true;
                                    }
                                    ui.label(
                                        egui::RichText::new("Тяни маркер Kinect по полю; Z — ползунком/полем ниже")
                                            .size(9.5)
                                            .color(Color32::from_rgb(133, 133, 139)),
                                    );

                                    ui.separator();
                                    ui.label(egui::RichText::new("Мотор и LED").size(12.0));
                                    if self.kinect_state.motor_available {
                                        if let Some(t) = self.kinect_state.tilt_deg {
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "Текущий наклон: {:.1}°",
                                                    t
                                                ))
                                                .monospace()
                                                .size(10.5),
                                            );
                                        }
                                        if ui
                                            .checkbox(
                                                &mut self.kinect_config.auto_tilt,
                                                "Авто-наклон по голове (эксперимент)",
                                            )
                                            .changed()
                                        {
                                            cfg_changed = true;
                                        }
                                        let mut tilt = self.kinect_config.tilt_deg.unwrap_or_else(|| {
                                            self.kinect_state.tilt_deg.unwrap_or(0.0)
                                        });
                                        if ui
                                            .add_enabled(
                                                !self.kinect_config.auto_tilt,
                                                egui::Slider::new(&mut tilt, -31.0..=31.0)
                                                    .text("Наклон мотора, °"),
                                            )
                                            .changed()
                                        {
                                            self.kinect_config.tilt_deg = Some(tilt);
                                            cfg_changed = true;
                                        }
                                        ui.horizontal_wrapped(|ui| {
                                            cfg_changed |= ui
                                                .selectable_value(&mut self.kinect_config.led_mode, 0, "Выкл")
                                                .changed();
                                            cfg_changed |= ui
                                                .selectable_value(&mut self.kinect_config.led_mode, 1, "Зелёный")
                                                .changed();
                                            cfg_changed |= ui
                                                .selectable_value(&mut self.kinect_config.led_mode, 2, "Красный")
                                                .changed();
                                            cfg_changed |= ui
                                                .selectable_value(&mut self.kinect_config.led_mode, 3, "Жёлтый")
                                                .changed();
                                            cfg_changed |= ui
                                                .selectable_value(
                                                    &mut self.kinect_config.led_mode,
                                                    4,
                                                    "Мигание",
                                                )
                                                .changed();
                                            cfg_changed |= ui
                                                .selectable_value(
                                                    &mut self.kinect_config.led_mode,
                                                    6,
                                                    "Красно-жёлтое",
                                                )
                                                .changed();
                                        });
                                        if let Some(a) = self.kinect_state.accel {
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "Акселерометр: X {:.1}  Y {:.1}  Z {:.1} м/с²",
                                                    a[0], a[1], a[2]
                                                ))
                                                .monospace()
                                                .size(10.0)
                                                .color(Color32::from_rgb(161, 161, 166)),
                                            );
                                        }
                                    } else {
                                        ui.label(
                                            egui::RichText::new(
                                                "Мотор/LED недоступны: нужна аудио-прошивка audios.bin и udev-права на USB",
                                            )
                                            .size(10.0)
                                            .color(Color32::from_rgb(133, 133, 139)),
                                        );
                                    }

                                    ui.separator();
                                    ui.label(egui::RichText::new("Калибровка").size(12.0));
                                    ui.label(
                                        egui::RichText::new("Смещение камеры от центра портала, м")
                                            .size(10.0)
                                            .color(Color32::from_rgb(133, 133, 139)),
                                    );
                                    ui.horizontal(|ui| {
                                        cfg_changed |= ui
                                            .add(
                                                egui::DragValue::new(&mut self.kinect_config.offset_x)
                                                    .speed(0.01)
                                                    .range(-2.0..=2.0)
                                                    .prefix("X "),
                                            )
                                            .changed();
                                        cfg_changed |= ui
                                            .add(
                                                egui::DragValue::new(&mut self.kinect_config.offset_y)
                                                    .speed(0.01)
                                                    .range(-2.0..=2.0)
                                                    .prefix("Y "),
                                            )
                                            .changed();
                                        cfg_changed |= ui
                                            .add(
                                                egui::DragValue::new(&mut self.kinect_config.offset_z)
                                                    .speed(0.01)
                                                    .range(-2.0..=2.0)
                                                    .prefix("Z "),
                                            )
                                            .changed();
                                    });
                                    cfg_changed |= ui
                                        .add(
                                            egui::Slider::new(&mut self.kinect_config.fov_x_deg, 40.0..=80.0)
                                                .text("FOV X, °"),
                                        )
                                        .changed();
                                    cfg_changed |= ui
                                        .add(
                                            egui::Slider::new(&mut self.kinect_config.fov_y_deg, 30.0..=70.0)
                                                .text("FOV Y, °"),
                                        )
                                        .changed();
                                    cfg_changed |= ui
                                        .add(
                                            egui::Slider::new(&mut self.kinect_config.min_depth_m, 0.4..=2.0)
                                                .text("Мин. дальность"),
                                        )
                                        .changed();
                                    cfg_changed |= ui
                                        .add(
                                            egui::Slider::new(&mut self.kinect_config.max_depth_m, 1.0..=5.0)
                                                .text("Макс. дальность"),
                                        )
                                        .changed();
                                    ui.horizontal(|ui| {
                                        cfg_changed |= ui
                                            .checkbox(&mut self.kinect_config.invert_x, "Инверсия X")
                                            .changed();
                                        cfg_changed |= ui
                                            .checkbox(&mut self.kinect_config.invert_y, "Инверсия Y")
                                            .changed();
                                    });
                                    ui.separator();
                                    ui.label(egui::RichText::new("Ориентация камеры").size(12.0));
                                    cfg_changed |= ui
                                        .add(
                                            egui::Slider::new(&mut self.kinect_config.roll_deg, -180.0..=180.0)
                                                .text("Крен"),
                                        )
                                        .changed();
                                    cfg_changed |= ui
                                        .add(
                                            egui::Slider::new(&mut self.kinect_config.pitch_deg, -60.0..=60.0)
                                                .text("Наклон"),
                                        )
                                        .changed();
                                    cfg_changed |= ui
                                        .add(
                                            egui::Slider::new(&mut self.kinect_config.yaw_deg, -60.0..=60.0)
                                                .text("Рыскание"),
                                        )
                                        .changed();
                                    ui.separator();
                                    ui.label(egui::RichText::new("Захват").size(12.0));
                                    cfg_changed |= ui
                                        .add(
                                            egui::Slider::new(&mut self.kinect_config.head_band_m, 0.12..=0.40)
                                                .text("Высота головы, м"),
                                        )
                                        .changed();
                                    cfg_changed |= ui
                                        .add(
                                            egui::Slider::new(
                                                &mut self.kinect_config.foreground_margin_m,
                                                0.15..=1.0,
                                            )
                                            .text("Запас плана, м"),
                                        )
                                        .changed();
                                    cfg_changed |= ui
                                        .add(
                                            egui::Slider::new(&mut self.kinect_config.min_head_px, 20..=400)
                                                .text("Мин. точек"),
                                        )
                                        .changed();
                                    if ui.button("Сбросить калибровку").clicked() {
                                        self.kinect_config = KinectConfig::default();
                                        cfg_changed = true;
                                    }
                                    if cfg_changed {
                                        self.kinect_config = self.kinect_config.sanitized();
                                        self.kinect.set_config(self.kinect_config);
                                        layout_changed = true;
                                    }
                                    ui.label(
                                        egui::RichText::new(
                                            "Камера у центра портала смотрит на зрителя; X/Y/Z сдвигают координаты глаз в системе портала",
                                        )
                                        .size(10.0)
                                        .color(Color32::from_rgb(133, 133, 139)),
                                    );
                                });
                            }
                        });
                    });
            }

        });

        // Global hotkeys (Tab, WASD, Space, arrows, R, ...) are handled outside
        // egui. Keyboard focus is only cleared when Tab switches modes (see
        // handle_key_input): clearing it every frame would make numeric
        // DragValue fields impossible to type into.

        if layout_changed {
            self.queue_layout_save();
        }
        if open_projector_requested {
            self.toggle_projector_window(event_loop);
        }
        if toggle_fullscreen_requested {
            if let Some(ref cw) = self.control_win {
                let fs = cw.window.fullscreen().is_some();
                cw.window.set_fullscreen(if fs {
                    None
                } else {
                    Some(Fullscreen::Borderless(None))
                });
            }
        }

        full_output
    }

    fn find_external_monitor(
        &self,
        event_loop: &ActiveEventLoop,
    ) -> Option<winit::monitor::MonitorHandle> {
        let monitors: Vec<_> = event_loop.available_monitors().collect();
        if monitors.len() <= 1 {
            return None;
        }
        let primary = event_loop.primary_monitor();
        if let Some(ref pm) = primary {
            for mon in &monitors {
                if mon.position() != pm.position()
                    || mon.size() != pm.size()
                    || mon.name() != pm.name()
                {
                    return Some(mon.clone());
                }
            }
        }
        let ctrl_mon = self
            .control_win
            .as_ref()
            .and_then(|c| c.window.current_monitor());
        if let Some(ref cm) = ctrl_mon {
            for mon in &monitors {
                if mon.position() != cm.position()
                    || mon.size() != cm.size()
                    || mon.name() != cm.name()
                {
                    return Some(mon.clone());
                }
            }
        }
        // Wayland fallback where primary_monitor() / current_monitor() can both
        // be None initially. Never guess an unnamed/internal panel: opening a
        // fullscreen "projector" on the laptop display itself is worse than
        // waiting for a named external output.
        let same = |mon: &winit::monitor::MonitorHandle, known: &winit::monitor::MonitorHandle| {
            mon.position() == known.position()
                && mon.size() == known.size()
                && mon.name() == known.name()
        };
        for mon in &monitors {
            if primary.as_ref().is_some_and(|p| same(mon, p)) {
                continue;
            }
            if ctrl_mon.as_ref().is_some_and(|c| same(mon, c)) {
                continue;
            }
            let Some(n) = mon.name() else { continue };
            if n.is_empty()
                || n.starts_with("eDP")
                || n.starts_with("LVDS")
                || n.starts_with("DSI")
                || n.contains("Built-in")
                || n.starts_with("HEADLESS")
            {
                continue;
            }
            return Some(mon.clone());
        }
        None
    }

    fn open_projector_window(&mut self, event_loop: &ActiveEventLoop, focus_control_back: bool) {
        let ext_mon = self.find_external_monitor(event_loop);
        self.hdmi_monitor_name = ext_mon
            .as_ref()
            .map(|m| m.name().unwrap_or_else(|| "HDMI".to_string()));

        let mut attrs = WindowAttributes::default()
            .with_title("Wall Portal — Проектор (HDMI)");
        if let Some(ref mon) = ext_mon {
            let sf = mon.scale_factor();
            let pos = LogicalPosition::<f64>::from_physical(mon.position(), sf);
            let sz = LogicalSize::<f64>::from_physical(mon.size(), sf);
            log_diag(&format!(
                "[open_projector_window] ext={:?} phys_pos={:?} phys_size={:?} sf={} -> log_pos={:?} log_size={:?}",
                mon.name(),
                mon.position(),
                mon.size(),
                sf,
                pos,
                sz
            ));
            #[cfg(target_os = "macos")]
            {
                // On macOS, place a borderless AlwaysOnTop window elevated above the Menu Bar without Space animation
                attrs = attrs
                    .with_position(pos)
                    .with_inner_size(sz)
                    .with_decorations(false)
                    .with_resizable(false)
                    .with_window_level(WindowLevel::AlwaysOnTop);
            }
            #[cfg(not(target_os = "macos"))]
            {
                // On Linux (X11 & Wayland), Fullscreen::Borderless(Some(mon)) cleanly binds wl_output / Xinerama
                attrs = attrs
                    .with_position(pos)
                    .with_inner_size(sz)
                    .with_decorations(false)
                    .with_fullscreen(Some(Fullscreen::Borderless(Some(mon.clone()))));
            }
        } else {
            attrs = attrs.with_inner_size(LogicalSize::new(1280.0, 720.0));
        }

        match event_loop.create_window(attrs) {
            Ok(win) => {
                let _ = win.set_cursor_visible(false);
                if let Some(ref mon) = ext_mon {
                    #[cfg(target_os = "macos")]
                    {
                        win.set_outer_position(mon.position());
                        let _ = win.request_inner_size(mon.size());
                        elevate_projector_above_menubar(&win);
                    }
                    #[cfg(not(target_os = "macos"))]
                    {
                        win.set_outer_position(mon.position());
                    }
                }
                log_diag(&format!(
                    "[projector created] outer_pos={:?} inner_size={:?} current_mon={:?}",
                    win.outer_position(),
                    win.inner_size(),
                    win.current_monitor().and_then(|m| m.name())
                ));
                let win = Arc::new(win);
                if let Some(ref r) = self.renderer {
                    match r.create_window_surface(win, false) {
                        Ok(surf) => {
                            self.projector_win = Some(surf);
                            self.projector_retry_at = None;
                            self.apply_render_scale();
                        }
                        Err(e) => {
                            log_diag(&format!("[projector surface error] {e}"));
                            eprintln!("[projector surface error] {e}");
                            self.projector_retry_at =
                                Some(Instant::now() + Duration::from_secs(10));
                        }
                    }
                } else {
                    self.projector_retry_at = Some(Instant::now() + Duration::from_secs(10));
                }
                if focus_control_back {
                    if let Some(ref cw) = self.control_win {
                        cw.window.focus_window();
                    }
                }
            }
            Err(e) => {
                log_diag(&format!("[open_projector_window error] {e:?}"));
                self.projector_retry_at = Some(Instant::now() + Duration::from_secs(10));
            }
        }
    }

    fn toggle_projector_window(&mut self, event_loop: &ActiveEventLoop) {
        if self.projector_win.is_some() {
            self.projector_win = None;
            self.user_closed_projector = true;
            self.apply_render_scale();
            return;
        }
        self.user_closed_projector = false;
        self.open_projector_window(event_loop, true);
    }

    fn handle_key_input(
        &mut self,
        code: KeyCode,
        state: ElementState,
        repeat: bool,
        from_projector: bool,
    ) {
        if state == ElementState::Released {
            self.held_keys.remove(&code);
            return;
        }
        // Tab always switches mode and drops any egui focus first, otherwise
        // egui's own Tab navigation leaves focus on a widget and every later
        // hotkey is swallowed until the user clicks.
        if code == KeyCode::Tab {
            if !repeat {
                self.egui_ctx.memory_mut(|m| m.stop_text_input());
                let was_edit = self.render_state.edit_mode;
                self.render_state.edit_mode = !was_edit;
                // Leaving edit mode must not keep the stale hover parallax.
                if was_edit && self.last_mouse_eye.is_some() {
                    self.target_eye = self.default_eye;
                    self.last_mouse_eye = None;
                    self.pose_fast = false;
                }
            }
            return;
        }
        // While a widget is being edited (numeric field) let egui have the keys.
        if self.egui_ctx.wants_keyboard_input() {
            return;
        }
        // Key auto-repeat must not re-trigger one-shot toggles/resets.
        if repeat
            && matches!(
                code,
                KeyCode::KeyH
                    | KeyCode::KeyM
                    | KeyCode::KeyG
                    | KeyCode::KeyF
                    | KeyCode::KeyR
            )
        {
            return;
        }
        match code {
            KeyCode::KeyH => {
                self.panel_visible = !self.panel_visible;
            }
            KeyCode::KeyM => {
                self.render_state.align_mask = !self.render_state.align_mask;
            }
            KeyCode::KeyG => {
                self.projector_grid = !self.projector_grid;
            }
            KeyCode::KeyF => {
                // F on the projector must not fullscreen the laptop window.
                if from_projector {
                    return;
                }
                if let Some(ref cw) = self.control_win {
                    let fs = cw.window.fullscreen().is_some();
                    cw.window.set_fullscreen(if fs {
                        None
                    } else {
                        Some(Fullscreen::Borderless(None))
                    });
                }
            }
            KeyCode::KeyR => {
                // Reset only the world being viewed: R in one world must not
                // wipe the place picked in another.
                match self.render_state.world {
                    WorldKind::BlueMap => {
                        self.render_state.bm_origin = Vec3::new(-23.0, 122.0, 92.0);
                        self.render_state.bm_yaw_deg = 16.0;
                        self.render_state.bm_pitch_deg = -14.0;
                        self.render_state.bm_height_offset = 0.0;
                    }
                    WorldKind::Village => {
                        reset_village_camera(&mut self.render_state);
                    }
                    WorldKind::Voxel | WorldKind::Neon => {
                        self.render_state.fly_offset = Vec3::ZERO;
                        self.render_state.view_yaw_deg = 0.0;
                        self.render_state.view_pitch_deg = 0.0;
                    }
                }
                self.fly_vel = Vec3::ZERO;
                self.flight = None;
                self.queue_layout_save();
            }
            KeyCode::ArrowUp
            | KeyCode::ArrowDown
            | KeyCode::ArrowLeft
            | KeyCode::ArrowRight => {
                if self.render_state.edit_mode {
                    if let Some((si, kind, idx)) = self.selected_point {
                        if si != self.render_state.selected_idx {
                            self.selected_point = None;
                        } else if let Some(ref cw) = self.control_win {
                            let sz = cw.window.inner_size();
                            let ppp = cw.window.scale_factor() as f32;
                            let (_, preview) = self.compute_stage_rects(EguiVec2::new(
                                sz.width as f32 / ppp,
                                sz.height as f32 / ppp,
                            ));
                            let step = if self.shift_held { 10.0 } else { 1.0 };
                            let dx = match code {
                                KeyCode::ArrowRight => step / preview.width().max(1.0),
                                KeyCode::ArrowLeft => -step / preview.width().max(1.0),
                                _ => 0.0,
                            };
                            let dy = match code {
                                KeyCode::ArrowDown => step / preview.height().max(1.0),
                                KeyCode::ArrowUp => -step / preview.height().max(1.0),
                                _ => 0.0,
                            };
                            if let Some(s) = self.surfaces.get_mut(si) {
                                if kind == HandleKind::Warp && idx < 4 {
                                    s.warp_corners[idx].x = (s.warp_corners[idx].x + dx).clamp(0.0, 1.0);
                                    s.warp_corners[idx].y = (s.warp_corners[idx].y + dy).clamp(0.0, 1.0);
                                } else if idx < s.points.len() {
                                    s.points[idx].x = (s.points[idx].x + dx).clamp(0.0, 1.0);
                                    s.points[idx].y = (s.points[idx].y + dy).clamp(0.0, 1.0);
                                    s.sync_quad_warp();
                                }
                                self.queue_layout_save();
                            }
                        }
                    }
                }
            }
            c if flight::is_flight_key(c) => {
                self.held_keys.insert(code);
            }
            _ => {}
        }
    }

    fn render_frame(&mut self, event_loop: &ActiveEventLoop) {
            // Minimized/occluded windows may keep receiving RedrawRequested;
            // skip all GPU work when there is no drawable target at all.
            let control_drawable0 = self.control_win.as_ref().is_some_and(|cw| {
                let s = cw.window.inner_size();
                s.width > 0 && s.height > 0 && !self.control_occluded
            });
            let projector_drawable0 = self.projector_win.as_ref().is_some_and(|pw| {
                let s = pw.window.inner_size();
                s.width > 0 && s.height > 0 && !self.projector_occluded
            });
            if !control_drawable0 && !projector_drawable0 {
                self.sync_kinect();
                self.drain_web_commands();
                self.tick_simulation();
                return;
            }

            // Build the egui UI first, then take the freshest Kinect pose and
            // tick the camera right before rendering: the pose-to-photon age
            // no longer includes UI layout time.
            let egui_out = self.build_egui_ui(event_loop);
            self.sync_kinect();
            self.drain_web_commands();
            self.tick_simulation();
            self.apply_render_scale();
            let control_drawable = self.control_win.as_ref().is_some_and(|cw| {
                let s = cw.window.inner_size();
                s.width > 0 && s.height > 0 && !self.control_occluded
            });
            let projector_drawable = self.projector_win.as_ref().is_some_and(|pw| {
                let s = pw.window.inner_size();
                s.width > 0 && s.height > 0 && !self.projector_occluded
            });
            let (input_vp, preview_vp) = if let Some(ref cw) = self.control_win {
                let s = cw.window.inner_size();
                let ppp = cw.window.scale_factor() as f32;
                let (in_rect, out_rect) = self.compute_stage_rects(EguiVec2::new(
                    s.width as f32 / ppp,
                    s.height as f32 / ppp,
                ));
                (
                    in_rect.map(|r| [r.min.x * ppp, r.min.y * ppp, r.width() * ppp, r.height() * ppp]),
                    Some([
                        out_rect.min.x * ppp,
                        out_rect.min.y * ppp,
                        out_rect.width() * ppp,
                        out_rect.height() * ppp,
                    ]),
                )
            } else {
                (None, None)
            };

            if let Some(ref mut r) = self.renderer {
                if (self.show_laptop_preview && control_drawable) || projector_drawable {
                    if self.render_state.world == WorldKind::Village {
                        r.ensure_village_loaded(&self.assets_dir);
                    }
                    r.render_scene(&self.render_state);
                }

                if let Some(ref mut cw) = self.control_win {
                    let csz = cw.window.inner_size();
                    if csz.width > 0 && csz.height > 0 {
                        if self.show_laptop_preview {
                            r.sync_surfaces(&self.surfaces, &self.render_state, cw.is_srgb);
                        }
                        r.render_to_window(
                            cw,
                            &self.surfaces,
                            WindowRenderOpts {
                                clear_color: wgpu::Color {
                                    r: 0.058,
                                    g: 0.058,
                                    b: 0.063,
                                    a: 1.0,
                                },
                                mapper_viewport_px: preview_vp,
                                input_viewport_px: if self.show_laptop_preview { input_vp } else { None },
                                draw_mapper: self.show_laptop_preview,
                            },
                            Some((egui_out, &self.egui_ctx)),
                        );
                    }
                }
                if let Some(ref mut pw) = self.projector_win {
                    let psz = pw.window.inner_size();
                    if psz.width > 0 && psz.height > 0 {
                        let proj_state = RenderState {
                            edit_mode: self.projector_grid,
                            show_grid: self.projector_grid,
                            align_mask: self.render_state.align_mask,
                            ..self.render_state
                        };
                        r.sync_surfaces(&self.surfaces, &proj_state, pw.is_srgb);
                        r.render_to_window(
                            pw,
                            &self.surfaces,
                            WindowRenderOpts {
                                clear_color: wgpu::Color::BLACK,
                                mapper_viewport_px: None,
                                input_viewport_px: None,
                                draw_mapper: true,
                            },
                            None,
                        );
                    }
                }
            }
}
}

fn accumulate_fps_window(frames: &mut u32, accum: &mut f32, raw_dt: f32) -> Option<f32> {
    if !raw_dt.is_finite() || raw_dt <= 0.0 || raw_dt > 2.0 {
        *frames = 0;
        *accum = 0.0;
        return None;
    }
    *frames += 1;
    *accum += raw_dt;
    if *accum >= 0.5 {
        let fps = *frames as f32 / *accum;
        *frames = 0;
        *accum = 0.0;
        Some(fps)
    } else {
        None
    }
}

/// Follow rate for Kinect eye positions. Slow/stationary targets get a lower
/// rate to suppress depth noise; real motion above a few cm/s opens the filter
/// quickly.
fn adaptive_follow_rate(base_rate: f32, speed_mps: f32) -> f32 {
    let idle_rate = (base_rate + 6.0).max(8.0);
    let fast_rate = base_rate * 6.0 + 25.0;
    let motion = if speed_mps.is_finite() {
        (speed_mps / 0.6).clamp(0.0, 1.0)
    } else {
        0.0
    };
    idle_rate + (fast_rate - idle_rate) * motion
}

/// Draggable 2D pad: Kinect position (offset X/Y in metres) relative to the
/// projected picture rectangle. Returns true when the user moved it.
fn kinect_position_pad(
    ui: &mut egui::Ui,
    cfg: &mut KinectConfig,
    portal_w: f32,
    portal_h: f32,
) -> bool {
    let portal_w = portal_w.max(0.1);
    let portal_h = portal_h.max(0.1);
    let half_x = (portal_w * 0.5 + 0.6).max(2.0);
    let half_y = (portal_h * 0.5 + 0.6).max(1.4);
    let width = ui.available_width().max(160.0);
    let height = (width * half_y / half_x).clamp(120.0, 320.0);
    let (rect, response) = ui.allocate_exact_size(
        EguiVec2::new(width, height),
        egui::Sense::click_and_drag(),
    );
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 6.0, Color32::from_rgb(11, 11, 13));
    let ppm_x = rect.width() / (2.0 * half_x);
    let ppm_y = rect.height() / (2.0 * half_y);
    let map = |x: f32, y: f32| -> Pos2 {
        Pos2::new(
            rect.center().x + x * ppm_x,
            rect.center().y - y * ppm_y,
        )
    };
    // metre grid (0.5 m steps)
    for i in -8..=8 {
        let v = i as f32 * 0.5;
        if v >= -half_x && v <= half_x {
            let x = map(v, 0.0).x;
            painter.line_segment(
                [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(237, 237, 237, 14)),
            );
        }
        if v >= -half_y && v <= half_y {
            let y = map(0.0, v).y;
            painter.line_segment(
                [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(237, 237, 237, 14)),
            );
        }
    }
    // projected picture rectangle
    let p_tl = map(-portal_w * 0.5, portal_h * 0.5);
    let p_br = map(portal_w * 0.5, -portal_h * 0.5);
    let portal_rect = Rect::from_two_pos(p_tl, p_br);
    painter.rect_filled(
        portal_rect,
        2.0,
        Color32::from_rgba_unmultiplied(229, 160, 64, 22),
    );
    painter.rect_stroke(
        portal_rect,
        2.0,
        Stroke::new(1.5_f32, Color32::from_rgb(229, 160, 64)),
    );
    painter.text(
        Pos2::new(portal_rect.center().x, portal_rect.top() + 4.0),
        egui::Align2::CENTER_TOP,
        "картинка / портал",
        FontId::proportional(9.5),
        Color32::from_rgb(229, 160, 64),
    );
    painter.line_segment(
        [rect.center(), map(0.0, 0.0)],
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(237, 237, 237, 40)),
    );
    // Kinect marker
    let kx = cfg.offset_x.clamp(-half_x, half_x);
    let ky = cfg.offset_y.clamp(-half_y, half_y);
    let kpos = map(kx, ky);
    painter.line_segment(
        [rect.center(), kpos],
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(76, 195, 138, 140)),
    );
    painter.circle_filled(kpos, 9.0, Color32::from_rgb(229, 160, 64));
    painter.circle_stroke(kpos, 9.0, Stroke::new(1.5_f32, Color32::from_rgb(15, 15, 16)));
    painter.circle_filled(kpos, 3.5, Color32::from_rgb(15, 15, 16));
    painter.text(
        Pos2::new(kpos.x, kpos.y + 13.0),
        egui::Align2::CENTER_TOP,
        "Kinect",
        FontId::proportional(10.0),
        Color32::from_rgb(237, 237, 237),
    );
    painter.text(
        rect.left_top() + EguiVec2::new(6.0, 5.0),
        egui::Align2::LEFT_TOP,
        format!("X {:+.2}  Y {:+.2}  Z {:+.2} м", cfg.offset_x, cfg.offset_y, cfg.offset_z),
        FontId::monospace(9.5),
        Color32::from_rgb(180, 180, 185),
    );
    painter.text(
        rect.right_bottom() - EguiVec2::new(6.0, 5.0),
        egui::Align2::RIGHT_BOTTOM,
        "перетащи маркер",
        FontId::proportional(9.0),
        Color32::from_rgb(133, 133, 139),
    );
    let mut changed = false;
    if response.clicked() || response.dragged() {
        if let Some(pos) = ui.input(|i| i.pointer.interact_pos()) {
            cfg.offset_x = ((pos.x - rect.center().x) / ppm_x).clamp(-half_x, half_x);
            cfg.offset_y = (-(pos.y - rect.center().y) / ppm_y).clamp(-half_y, half_y);
            changed = true;
        }
    }
    changed
}

/// Keeps an input crop rectangle inside the unit stage with a usable size.
/// Also guarantees `f32::clamp(0.0, 1.0 - w)` elsewhere can never get
/// inverted bounds.
fn clamp_input_rect(r: &mut mapper::InputRect) {
    let finite = |v: f32, default: f32| if v.is_finite() { v } else { default };
    r.w = finite(r.w, 1.0).clamp(0.05, 1.0);
    r.h = finite(r.h, 1.0).clamp(0.05, 1.0);
    r.x = finite(r.x, 0.0).max(0.0).min(1.0 - r.w);
    r.y = finite(r.y, 0.0).max(0.0).min(1.0 - r.h);
}

/// Filters and clamps surfaces loaded from layout.json so a hand-edited or
/// corrupt file cannot feed NaN/degenerate geometry into the mapper, the
/// hit-test code or the earcut triangulator (which panics on bad input).
fn sanitize_surfaces(list: Vec<Surface>) -> Vec<Surface> {
    let finite = |v: f32, default: f32| if v.is_finite() { v } else { default };
    let valid_pt = |p: &Point2| p.x.is_finite() && p.y.is_finite();
    let clamp_pt = |p: Point2| Point2 {
        x: finite(p.x, 0.0).clamp(0.0, 1.0),
        y: finite(p.y, 0.0).clamp(0.0, 1.0),
    };
    let fresh_shape = |s: &Surface| -> Surface {
        match s.surface_type {
            SurfaceType::Mask => Surface::new_mask(s.id.clone(), s.name.clone()),
            SurfaceType::Polygon => {
                let mut p = Surface::new_quad(s.id.clone(), s.name.clone());
                p.surface_type = SurfaceType::Polygon;
                p
            }
            SurfaceType::Quad => Surface::new_quad(s.id.clone(), s.name.clone()),
        }
    };
    let mut out = Vec::with_capacity(list.len());
    for mut s in list {
        if !s.points.iter().all(valid_pt) {
            // Keep the surface type and fall back to a valid default shape
            // rather than turning a broken polygon into a fullscreen quad.
            let fresh = fresh_shape(&s);
            s.points = fresh.points;
            s.warp_corners = fresh.warp_corners;
        }
        match s.surface_type {
            SurfaceType::Quad | SurfaceType::Mask => {
                if s.points.len() < 4 {
                    let fresh = fresh_shape(&s);
                    s.points = fresh.points;
                    s.warp_corners = fresh.warp_corners;
                }
            }
            SurfaceType::Polygon => {
                if s.points.len() < 3 {
                    let fresh = fresh_shape(&s);
                    s.points = fresh.points;
                    s.warp_corners = fresh.warp_corners;
                }
            }
        }
        s.points = s.points.into_iter().map(clamp_pt).collect();
        // Canonical lengths: Quads/Masks are always 4 points, polygons are
        // capped to the 16 handles the editor/drag code supports.
        match s.surface_type {
            SurfaceType::Quad | SurfaceType::Mask => s.points.truncate(4),
            SurfaceType::Polygon => s.points.truncate(16),
        }
        for c in &mut s.warp_corners {
            *c = clamp_pt(*c);
        }
        s.feather = finite(s.feather, 0.0).clamp(0.0, 0.15);
        s.brightness = finite(s.brightness, 1.0).clamp(0.2, 1.6);
        s.vignette = finite(s.vignette, 0.16).clamp(0.0, 0.6);
        s.warmth = finite(s.warmth, 0.0).clamp(-0.3, 0.3);
        s.opacity = finite(s.opacity, 1.0).clamp(0.0, 1.0);
        s.uv_rot %= 4;
        let r = &mut s.input_rect;
        r.w = finite(r.w, 1.0).clamp(0.05, 1.0);
        r.h = finite(r.h, 1.0).clamp(0.05, 1.0);
        r.x = finite(r.x, 0.0).clamp(0.0, 1.0 - r.w);
        r.y = finite(r.y, 0.0).clamp(0.0, 1.0 - r.h);
        out.push(s);
    }
    if out.is_empty() {
        out.push(Surface::new_quad("surface-1".into(), "Портал 1".into()));
    }
    out
}

fn reset_village_camera(state: &mut RenderState) {
    state.village_pos = Vec3::new(0.0, 30.0, 80.0);
    state.village_yaw_deg = 0.0;
    state.village_pitch_deg = -12.0;
}

fn configure_graphite_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = Color32::from_rgb(15, 15, 16);
    visuals.panel_fill = Color32::from_rgb(15, 15, 16);
    visuals.widgets.noninteractive.bg_fill = Color32::from_rgb(25, 25, 27);
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(35, 35, 37);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(46, 46, 49);
    visuals.widgets.active.bg_fill = Color32::from_rgb(229, 160, 64);
    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(229, 160, 64, 64);
    visuals.selection.stroke = Stroke::new(1.0_f32, Color32::from_rgb(229, 160, 64));
    ctx.set_visuals(visuals);
}

impl ApplicationHandler for WallPortalApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.control_win.is_some() {
            return;
        }
        let _ = std::fs::write(resolve_log_path("runtime.log"), "");
        let primary = event_loop.primary_monitor();
        log_diag(&format!(
            "[resumed] primary={:?}",
            primary.as_ref().map(|m| (m.name(), m.position(), m.size(), m.scale_factor()))
        ));
        for (i, m) in event_loop.available_monitors().enumerate() {
            log_diag(&format!(
                "[monitor {i}] name={:?} pos={:?} size={:?} sf={}",
                m.name(),
                m.position(),
                m.size(),
                m.scale_factor()
            ));
        }

        let mut attrs = WindowAttributes::default()
            .with_title("Wall Portal — Настройки")
            .with_inner_size(LogicalSize::new(1360.0, 840.0));
        if let Some(ref pm) = primary {
            let sf = pm.scale_factor();
            let ppos = LogicalPosition::<f64>::from_physical(pm.position(), sf);
            let psz = LogicalSize::<f64>::from_physical(pm.size(), sf);
            let w = 1520.0_f64.min((psz.width - 40.0).max(800.0));
            let h = 900.0_f64.min((psz.height - 60.0).max(540.0));
            attrs = attrs
                .with_position(LogicalPosition::new(ppos.x + 20.0, ppos.y + 30.0))
                .with_inner_size(LogicalSize::new(w, h));
        }
        let win = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                log_diag(&format!("[resumed] create_window failed: {e}"));
                eprintln!("[resumed] create_window failed: {e}");
                event_loop.exit();
                return;
            }
        };
        log_diag(&format!(
            "[control_win created] outer_pos={:?} inner_size={:?} current_mon={:?}",
            win.outer_position(),
            win.inner_size(),
            win.current_monitor().and_then(|m| m.name())
        ));
        let bluemap = if self.bluemap_available {
            load_bluemap_assets(&self.assets_dir.join("bluemap")).ok()
        } else {
            None
        };

        let renderer = PortalRenderer::new(win.clone(), bluemap.as_ref());
        let cw = match renderer.create_window_surface(win.clone(), true) {
            Ok(cw) => cw,
            Err(e) => {
                log_diag(&format!("[control surface error] {e}"));
                eprintln!("[control surface error] {e}");
                event_loop.exit();
                return;
            }
        };
        let egui_state = egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &win,
            Some(win.scale_factor() as f32),
            None,
            None,
        );

        self.renderer = Some(renderer);
        self.control_win = Some(cw);
        self.egui_state = Some(egui_state);

        // BlueMap loading + renderer init took seconds; do not let that time
        // pollute the FPS estimate (it immediately drove Auto down to minimum).
        let now = Instant::now();
        self.start_time = now;
        self.last_frame = now;
        self.fps_frames = 0;
        self.fps_accum = 0.0;
        self.fps_avg = 60.0;
        self.last_adapt = 0.0;

        // Automatically open clean fullscreen portal on external HDMI monitor if connected
        if self.find_external_monitor(event_loop).is_some() {
            self.open_projector_window(event_loop, true);
        }
        self.apply_render_scale();
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let is_control = self
            .control_win
            .as_ref()
            .map(|w| w.window.id() == window_id)
            .unwrap_or(false);
        let is_projector = self
            .projector_win
            .as_ref()
            .map(|w| w.window.id() == window_id)
            .unwrap_or(false);

        if is_projector {
            match event {
                WindowEvent::CloseRequested => {
                    self.projector_win = None;
                    self.user_closed_projector = true;
                    self.apply_render_scale();
                }
                WindowEvent::Resized(sz) => {
                    if let (Some(ref r), Some(ref mut pw)) = (&self.renderer, &mut self.projector_win) {
                        pw.resize(&r.device, sz.width, sz.height);
                    }
                    self.apply_render_scale();
                }
                WindowEvent::Occluded(v) => {
                    self.projector_occluded = v;
                }
                WindowEvent::KeyboardInput { event, .. } => {
                    if let PhysicalKey::Code(code) = event.physical_key {
                        self.handle_key_input(code, event.state, event.repeat, true);
                    }
                }
                WindowEvent::ModifiersChanged(m) => {
                    self.alt_held = m.state().alt_key();
                    self.shift_held = m.state().shift_key();
                }
                WindowEvent::Focused(false) => {
                    self.held_keys.clear();
                    self.fly_vel = Vec3::ZERO;
                    self.alt_held = false;
                    self.shift_held = false;
                }
                WindowEvent::RedrawRequested => {
                    if self.frame_scheduled {
                        self.frame_scheduled = false;
                        self.render_frame(event_loop);
                    }
                }
                _ => {}
            }
            return;
        }

        if !is_control {
            return;
        }

        let mut consumed_by_egui = false;
        if let (Some(ref mut es), Some(ref cw)) = (&mut self.egui_state, &self.control_win) {
            let resp = es.on_window_event(&cw.window, &event);
            consumed_by_egui = resp.consumed;
        }

        match event {
            WindowEvent::CloseRequested => {
                // Unconditional final flush: look-drag rotations, in-progress
                // flight and debounced UI edits must survive closing.
                let _ = self.save_layout();
                self.layout_save_pending = false;
                log_diag("[control_win] CloseRequested -> exiting");
                event_loop.exit();
            }
            WindowEvent::Resized(sz) => {
                if let (Some(ref r), Some(ref mut cw)) = (&self.renderer, &mut self.control_win) {
                    cw.resize(&r.device, sz.width, sz.height);
                }
                self.apply_render_scale();
            }
            WindowEvent::Occluded(v) => {
                self.control_occluded = v;
            }
            WindowEvent::ModifiersChanged(m) => {
                self.alt_held = m.state().alt_key();
                self.shift_held = m.state().shift_key();
            }
            WindowEvent::Focused(false) => {
                // Losing focus while holding a key must not leave the camera
                // flying (or a drag half-finished) until focus returns.
                self.held_keys.clear();
                self.fly_vel = Vec3::ZERO;
                self.alt_held = false;
                self.shift_held = false;
                if self.drag.take().is_some() {
                    self.save_layout();
                }
                self.look_drag_last = None;
                self.look_press_start = None;
                self.look_dragged = false;
            }
            WindowEvent::CursorLeft { .. } => {
                // Wayland/X11 may not deliver the release once the pointer
                // leaves the window mid-drag; end the gesture instead of
                // leaving the point/look drag stuck on the next pointer move.
                if self.drag.take().is_some() {
                    self.save_layout();
                }
                self.look_drag_last = None;
                self.look_press_start = None;
                self.look_dragged = false;
            }
            WindowEvent::CursorMoved { position, .. } => {
                let (win_logical, ppp) = if let Some(ref cw) = self.control_win {
                    let s = cw.window.inner_size();
                    let ppp = cw.window.scale_factor() as f32;
                    (
                        EguiVec2::new(s.width as f32 / ppp, s.height as f32 / ppp),
                        ppp,
                    )
                } else {
                    (EguiVec2::new(1280.0, 720.0), 1.0)
                };
                let (input_stage_rect, preview_rect) = self.compute_stage_rects(win_logical);
                let pos = Pos2::new(position.x as f32 / ppp, position.y as f32 / ppp);
                self.last_cursor = pos;

                if let Some(last) = self.look_drag_last {
                    let dx = pos.x - last.x;
                    let dy = pos.y - last.y;
                    self.look_drag_last = Some(pos);
                    if let Some(start) = self.look_press_start {
                        if pos.distance(start) > 3.0 {
                            self.look_dragged = true;
                        }
                    }
                    if self.render_state.world == WorldKind::BlueMap {
                        self.render_state.bm_yaw_deg =
                            ((self.render_state.bm_yaw_deg - dx * 0.25 + 180.0).rem_euclid(360.0))
                                - 180.0;
                        self.render_state.bm_pitch_deg =
                            (self.render_state.bm_pitch_deg - dy * 0.22).clamp(-75.0, 65.0);
                    } else if self.render_state.world == WorldKind::Village {
                        self.render_state.village_yaw_deg =
                            ((self.render_state.village_yaw_deg - dx * 0.25 + 180.0).rem_euclid(360.0))
                                - 180.0;
                        self.render_state.village_pitch_deg =
                            (self.render_state.village_pitch_deg - dy * 0.22).clamp(-89.0, 89.0);
                    } else {
                        self.render_state.view_yaw_deg =
                            ((self.render_state.view_yaw_deg - dx * 0.25 + 180.0).rem_euclid(360.0))
                                - 180.0;
                        self.render_state.view_pitch_deg =
                            (self.render_state.view_pitch_deg - dy * 0.22).clamp(-60.0, 60.0);
                    }
                    if dx != 0.0 || dy != 0.0 {
                        self.queue_layout_save();
                    }
                    return;
                }

                if let Some(ref d) = self.drag {
                    if let Some(s) = self.surfaces.get_mut(d.surface_idx) {
                        match d.kind {
                            HandleKind::InputCorner => {
                                if let Some(in_stage) = input_stage_rect {
                                    let iw = in_stage.width().max(1.0);
                                    let ih = in_stage.height().max(1.0);
                                    let nx = ((pos.x - in_stage.min.x) / iw).clamp(0.0, 1.0);
                                    let ny = ((pos.y - in_stage.min.y) / ih).clamp(0.0, 1.0);
                                    let mut left = d.orig_input.x.clamp(0.0, 1.0);
                                    let mut top = d.orig_input.y.clamp(0.0, 1.0);
                                    let mut right = (d.orig_input.x + d.orig_input.w).clamp(0.0, 1.0);
                                    let mut bottom = (d.orig_input.y + d.orig_input.h).clamp(0.0, 1.0);
                                    // Keep a valid rectangle even if the stored
                                    // input rect was inconsistent.
                                    if right - left < 0.05 {
                                        right = (left + 0.05).min(1.0);
                                        left = (right - 0.05).max(0.0);
                                    }
                                    if bottom - top < 0.05 {
                                        bottom = (top + 0.05).min(1.0);
                                        top = (bottom - 0.05).max(0.0);
                                    }
                                    match d.index {
                                        0 => {
                                            left = nx.min(right - 0.05);
                                            top = ny.min(bottom - 0.05);
                                        }
                                        1 => {
                                            right = nx.max(left + 0.05);
                                            top = ny.min(bottom - 0.05);
                                        }
                                        2 => {
                                            right = nx.max(left + 0.05);
                                            bottom = ny.max(top + 0.05);
                                        }
                                        _ => {
                                            left = nx.min(right - 0.05);
                                            bottom = ny.max(top + 0.05);
                                        }
                                    }
                                    let mut r = mapper::InputRect {
                                        x: left,
                                        y: top,
                                        w: right - left,
                                        h: bottom - top,
                                    };
                                    clamp_input_rect(&mut r);
                                    s.input_rect = r;
                                }
                            }
                            HandleKind::InputMove => {
                                if let Some(in_stage) = input_stage_rect {
                                    let iw = in_stage.width().max(1.0);
                                    let ih = in_stage.height().max(1.0);
                                    let dx = (pos.x - d.start_mouse.x) / iw;
                                    let dy = (pos.y - d.start_mouse.y) / ih;
                                    // Never call f32::clamp with reversed bounds
                                    // (panics in release) when w/h > 1.
                                    let w = d.orig_input.w.clamp(0.05, 1.0);
                                    let h = d.orig_input.h.clamp(0.05, 1.0);
                                    s.input_rect.w = w;
                                    s.input_rect.h = h;
                                    s.input_rect.x = (d.orig_input.x + dx).max(0.0).min(1.0 - w);
                                    s.input_rect.y = (d.orig_input.y + dy).max(0.0).min(1.0 - h);
                                }
                            }
                            HandleKind::Point | HandleKind::Midpoint => {
                                let pw = preview_rect.width().max(1.0);
                                let ph = preview_rect.height().max(1.0);
                                let nx = ((pos.x - preview_rect.min.x) / pw).clamp(0.0, 1.0);
                                let ny = ((pos.y - preview_rect.min.y) / ph).clamp(0.0, 1.0);
                                if d.index < s.points.len() {
                                    s.points[d.index] = Point2 { x: nx, y: ny };
                                    s.sync_quad_warp();
                                }
                            }
                            HandleKind::Warp => {
                                let pw = preview_rect.width().max(1.0);
                                let ph = preview_rect.height().max(1.0);
                                let nx = ((pos.x - preview_rect.min.x) / pw).clamp(0.0, 1.0);
                                let ny = ((pos.y - preview_rect.min.y) / ph).clamp(0.0, 1.0);
                                if d.index < 4 {
                                    s.warp_corners[d.index] = Point2 { x: nx, y: ny };
                                }
                            }
                            HandleKind::Move => {
                                let pw = preview_rect.width().max(1.0);
                                let ph = preview_rect.height().max(1.0);
                                let dx = (pos.x - d.start_mouse.x) / pw;
                                let dy = (pos.y - d.start_mouse.y) / ph;
                                for i in 0..d.orig_len.min(s.points.len()) {
                                    s.points[i].x = (d.orig_points[i].x + dx).clamp(0.0, 1.0);
                                    s.points[i].y = (d.orig_points[i].y + dy).clamp(0.0, 1.0);
                                }
                                for i in 0..4 {
                                    s.warp_corners[i].x = (d.orig_warp[i].x + dx).clamp(0.0, 1.0);
                                    s.warp_corners[i].y = (d.orig_warp[i].y + dy).clamp(0.0, 1.0);
                                }
                            }
                        }
                    }
                    return;
                }

                // While flight keys are held the hover eye tracking is paused:
                // otherwise every mouse pixel swung the off-axis view while
                // flying, making it hard to steer toward a place.
                // Hover eye tracking is only for the flat/edit preview: in the
                // 3D look mode it fought look-drag (hover and drag rotated in
                // opposite directions, and the view jumped after each drag, or
                // after picking a place). Alt keeps it available while editing.
                let flying = flight::FlyInput::from_held(&self.held_keys).active();
                if self.mouse_sim
                    && self.show_laptop_preview
                    && !flying
                    && (self.render_state.edit_mode || self.alt_held)
                    && !consumed_by_egui
                    && preview_rect.contains(pos)
                {
                    let fresh_tracker = self
                        .last_tracker_pose
                        .map(|t| t.elapsed().as_secs_f32() < 1.5)
                        .unwrap_or(false);
                    if !fresh_tracker {
                        let nx = (pos.x - preview_rect.min.x) / preview_rect.width().max(1.0) - 0.5;
                        let ny = -((pos.y - preview_rect.min.y) / preview_rect.height().max(1.0) - 0.5);
                        self.last_mouse_eye = Some(Instant::now());
                        self.pose_fast = false;
                        // Cursor parallax is a fixed preview offset; the tracker
                        // sensitivity slider must not amplify it.
                        self.target_eye = Vec3::new(nx * 1.4, ny * 0.9, 2.0);
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if consumed_by_egui {
                    if state == ElementState::Released {
                        if self.drag.take().is_some() {
                            self.save_layout();
                        }
                        self.look_drag_last = None;
                        self.look_press_start = None;
                        self.look_dragged = false;
                    }
                    return;
                }
                let win_logical = if let Some(ref cw) = self.control_win {
                    let s = cw.window.inner_size();
                    let ppp = cw.window.scale_factor() as f32;
                    EguiVec2::new(s.width as f32 / ppp, s.height as f32 / ppp)
                } else {
                    EguiVec2::new(1280.0, 720.0)
                };
                let (input_stage_rect, preview_rect) = self.compute_stage_rects(win_logical);

                if state == ElementState::Released {
                    if button == MouseButton::Left
                        && !self.render_state.edit_mode
                        && self.render_state.world == WorldKind::Village
                        && self.look_press_start.is_some()
                        && !self.look_dragged
                        && preview_rect.contains(self.last_cursor)
                    {
                        self.pick_village_at(preview_rect);
                    }
                    if self.drag.is_some() {
                        self.drag = None;
                        self.save_layout();
                    }
                    self.look_press_start = None;
                    self.look_dragged = false;
                    self.look_drag_last = None;
                    return;
                }

                if button == MouseButton::Right {
                    if self.render_state.edit_mode {
                        if let Some((si, HandleKind::Point, vi)) = self.hit_test(self.last_cursor, input_stage_rect, preview_rect) {
                            if let Some(s) = self.surfaces.get_mut(si) {
                                if s.surface_type == SurfaceType::Polygon && s.points.len() > 3 {
                                    s.points.remove(vi);
                                    self.selected_point = None;
                                    self.save_layout();
                                    return;
                                }
                            }
                        }
                    }
                    if preview_rect.contains(self.last_cursor) {
                        self.look_drag_last = Some(self.last_cursor);
                    }
                    return;
                }

                if button == MouseButton::Left {
                    if !self.render_state.edit_mode {
                        if preview_rect.contains(self.last_cursor) {
                            self.look_drag_last = Some(self.last_cursor);
                            self.look_press_start = Some(self.last_cursor);
                            self.look_dragged = false;
                        }
                        return;
                    }
                    if let Some((si, kind, idx)) = self.hit_test(self.last_cursor, input_stage_rect, preview_rect) {
                        self.web_corner_targets.clear();
                        self.render_state.selected_idx = si;
                        let mut drag_idx = idx;
                        if kind == HandleKind::Midpoint {
                            let s = &mut self.surfaces[si];
                            let a = s.points[idx];
                            let b = s.points[(idx + 1) % s.points.len()];
                            s.points.insert(
                                idx + 1,
                                Point2 {
                                    x: (a.x + b.x) * 0.5,
                                    y: (a.y + b.y) * 0.5,
                                },
                            );
                            drag_idx = idx + 1;
                            self.selected_point = Some((si, HandleKind::Point, drag_idx));
                        } else if kind == HandleKind::Point || kind == HandleKind::Warp {
                            self.selected_point = Some((si, kind, idx));
                        }

                        let s = &self.surfaces[si];
                        let mut orig_pts = [Point2 { x: 0.0, y: 0.0 }; 16];
                        let orig_len = s.points.len().min(16);
                        orig_pts[..orig_len].copy_from_slice(&s.points[..orig_len]);
                        self.drag = Some(DragState {
                            surface_idx: si,
                            kind,
                            index: drag_idx,
                            start_mouse: Vec2::new(self.last_cursor.x, self.last_cursor.y),
                            orig_points: orig_pts,
                            orig_len,
                            orig_warp: s.warp_corners,
                            orig_input: s.input_rect,
                        });
                    }
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    self.handle_key_input(code, event.state, event.repeat, false);
                }
            }
            WindowEvent::RedrawRequested => {
                if self.frame_scheduled {
                    self.frame_scheduled = false;
                    self.render_frame(event_loop);
                }
            }
            _ => {}
        }
    }


    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.last_hdmi_check.elapsed().as_secs_f32() > 1.5 {
            self.last_hdmi_check = Instant::now();
            let ext = self.find_external_monitor(event_loop);
            self.hdmi_monitor_name = ext
                .as_ref()
                .map(|m| m.name().unwrap_or_else(|| "HDMI".to_string()));
            let retry_due = self
                .projector_retry_at
                .map(|t| Instant::now() >= t)
                .unwrap_or(true);
            if ext.is_some()
                && self.projector_win.is_none()
                && !self.user_closed_projector
                && retry_due
            {
                self.open_projector_window(event_loop, true);
            }
        }
        // Do NOT gate redraws with an extra WaitUntil deadline here: Wayland
        // already throttles request_redraw to compositor frame callbacks, and
        // adding our own sleep after rendering dropped frames whenever a frame
        // took close to the refresh interval. Poll + request_redraw matches the
        // original fast loop; invisible windows still skip GPU work in
        // render_frame.
        self.frame_scheduled = true;
        if let Some(ref cw) = self.control_win {
            cw.window.request_redraw();
        }
        if let Some(ref pw) = self.projector_win {
            pw.window.request_redraw();
        }
    }
}

fn main() {
    std::panic::set_hook(Box::new(|info| {
        let bt = std::backtrace::Backtrace::force_capture();
        let msg = format!("[PANIC] {info}\n{bt}\n");
        eprintln!("{msg}");
        let log_path = resolve_log_path("crash.log");
        let _ = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .or_else(|_| {
                std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open("crash.log")
            })
            .and_then(|mut f| std::io::Write::write_all(&mut f, msg.as_bytes()));
    }));
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()));
    let mut candidates = vec![PathBuf::from("assets")];
    if let Some(ref d) = exe_dir {
        candidates.push(d.join("assets"));
        if let Some(p1) = d.parent() {
            candidates.push(p1.join("assets"));
            if let Some(p2) = p1.parent() {
                candidates.push(p2.join("assets"));
            }
        }
    }
    candidates.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets"));
    candidates.push(PathBuf::from("/usr/share/wall-portal/assets"));
    let assets_dir = candidates
        .into_iter()
        .find(|p| p.exists())
        .unwrap_or_else(|| PathBuf::from("assets"));

    let event_loop = EventLoop::new().expect("create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = WallPortalApp::new(assets_dir);
    if let Err(e) = event_loop.run_app(&mut app) {
        log_diag(&format!("[event_loop] run_app failed: {e}"));
        eprintln!("[event_loop] run_app failed: {e}");
    }
}

#[cfg(test)]
mod layout_sanitize_tests {
    use super::*;

    #[test]
    fn fps_window_reports_real_slow_frames_without_a_four_fps_floor() {
        let (mut frames, mut accum) = (0u32, 0.0f32);
        assert_eq!(accumulate_fps_window(&mut frames, &mut accum, 0.3), None);
        let fps = accumulate_fps_window(&mut frames, &mut accum, 0.3).unwrap();
        assert!((fps - 2.0 / 0.6).abs() < 0.001, "unexpected fps {fps}");
        assert_eq!(accumulate_fps_window(&mut frames, &mut accum, 5.0), None);
        assert_eq!((frames, accum), (0, 0.0));
    }

    #[test]
    fn sanitize_surfaces_repairs_corrupt_entries() {
        // Empty list falls back to one valid quad.
        let out = sanitize_surfaces(Vec::new());
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].points.len(), 4);

        // Polygon with too few points keeps its layer/type with a valid shape;
        // NaN points reset the quad and its clamped fields.
        let mut poly = Surface::new_quad("poly".into(), "poly".into());
        poly.surface_type = SurfaceType::Polygon;
        poly.points.truncate(2);
        let mut quad = Surface::new_quad("q".into(), "q".into());
        quad.points[1].x = f32::NAN;
        quad.feather = 9.0;
        quad.input_rect = mapper::InputRect {
            x: 0.9,
            y: -5.0,
            w: 0.5,
            h: f32::NAN,
        };
        quad.uv_rot = 7;
        let out = sanitize_surfaces(vec![poly, quad]);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].surface_type, SurfaceType::Polygon);
        assert!(out[0].points.len() >= 3);
        let q = &out[1];
        assert_eq!(q.points.len(), 4);
        assert!(q.points.iter().all(|p| p.x.is_finite() && p.y.is_finite()));
        assert!(q.feather <= 0.15);
        assert_eq!(q.uv_rot, 3);
        let r = q.input_rect;
        assert!(r.w.is_finite() && r.h.is_finite());
        assert!(r.x + r.w <= 1.0001 && r.y + r.h <= 1.0001 && r.x >= 0.0 && r.y >= 0.0);
    }

    #[test]
    fn layout_kinect_config_defaults_and_roundtrips() {
        let old: SavedLayout =
            serde_json::from_str("{\"legacy_field\":true}").unwrap();
        assert!((old.kinect.fov_x_deg - 57.0).abs() < 1e-4);
        let saved = serde_json::to_value(SavedLayout {
            surfaces: Vec::new(),
            portal_w: 1.6,
            portal_h: 0.9,
            show_virtual_frame: false,
            smoothing: 0.28,
            bookmarks: Vec::new(),
            fly_offset: None,
            view_yaw_deg: None,
            view_pitch_deg: None,
            world: None,
            weather: None,
            quality_mode: None,
            bm_origin: None,
            bm_yaw_deg: None,
            bm_pitch_deg: None,
            bm_height_offset: None,
            bm_scale: None,
            bm_hires_radius: None,
            sun_strength: None,
            shader_enabled: None,
            window_effect: None,
            window_depth: None,
            bm_fog: None,
            village_pos: None,
            village_yaw_deg: None,
            village_pitch_deg: None,
            village_scale: None,
            fov_scale: None,
            auto_day_cycle: None,
            day_cycle_phase: None,
            kinect: KinectConfig {
                offset_x: 0.25,
                ..KinectConfig::default()
            },
        })
        .unwrap();
        assert_eq!(saved["kinect"]["offset_x"], 0.25);
        let back: SavedLayout = serde_json::from_value(saved).unwrap();
        assert!((back.kinect.offset_x - 0.25).abs() < 1e-4);
    }

    #[test]
    fn clamp_input_rect_never_leaves_inverted_bounds() {
        // The P0 drag panic happened when w/h were > 1 and the move handler
        // called f32::clamp(0.0, 1.0 - w). The rect must always be valid.
        let mut r = mapper::InputRect {
            x: 0.8,
            y: -2.0,
            w: 1.7,
            h: f32::NAN,
        };
        clamp_input_rect(&mut r);
        assert!(r.w <= 1.0 && r.w >= 0.05);
        assert!(r.h <= 1.0 && r.h >= 0.05);
        assert!(r.x >= 0.0 && r.x + r.w <= 1.0001);
        assert!(r.y >= 0.0 && r.y + r.h <= 1.0001);
        let mut r2 = mapper::InputRect { x: 0.9, y: 0.9, w: 0.5, h: 0.5 };
        clamp_input_rect(&mut r2);
        assert!((r2.x + r2.w - 1.0).abs() < 1e-5);
        assert!((r2.y + r2.h - 1.0).abs() < 1e-5);
    }
}

#[cfg(test)]
mod follow_filter_tests {
    use super::*;

    #[test]
    fn follow_rate_opens_with_real_motion() {
        let base = 21.0;
        let still = adaptive_follow_rate(base, 0.0);
        let moving = adaptive_follow_rate(base, 0.1);
        let fast = adaptive_follow_rate(base, 2.0);
        assert!(still < moving);
        assert!(moving < fast);
        assert!((fast - (base * 6.0 + 25.0)).abs() < 1e-4);
        assert!((adaptive_follow_rate(base, f32::NAN) - still).abs() < 1e-4);
    }

}
