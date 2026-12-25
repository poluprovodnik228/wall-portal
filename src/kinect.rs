use glam::{Mat3, Vec3};
use serde::{Deserialize, Serialize};
use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_long, c_void};
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const KINECT_W: usize = 640;
pub const KINECT_H: usize = 480;
const PREVIEW_W: usize = 160;
const PREVIEW_H: usize = 120;

fn default_fov_x() -> f32 {
    57.0
}
fn default_fov_y() -> f32 {
    43.0
}
fn default_min_depth() -> f32 {
    0.6
}
fn default_max_depth() -> f32 {
    3.5
}
fn default_head_band_m() -> f32 {
    0.22
}
fn default_foreground_margin_m() -> f32 {
    0.45
}
fn default_min_head_px() -> u32 {
    80
}
fn default_auto_tilt() -> bool {
    false
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct KinectConfig {
    #[serde(default)]
    pub offset_x: f32,
    #[serde(default)]
    pub offset_y: f32,
    #[serde(default)]
    pub offset_z: f32,
    #[serde(default = "default_fov_x")]
    pub fov_x_deg: f32,
    #[serde(default = "default_fov_y")]
    pub fov_y_deg: f32,
    #[serde(default = "default_min_depth")]
    pub min_depth_m: f32,
    #[serde(default = "default_max_depth")]
    pub max_depth_m: f32,
    #[serde(default)]
    pub invert_x: bool,
    #[serde(default)]
    pub invert_y: bool,
    #[serde(default)]
    pub roll_deg: f32,
    #[serde(default)]
    pub pitch_deg: f32,
    #[serde(default)]
    pub yaw_deg: f32,
    #[serde(default = "default_head_band_m")]
    pub head_band_m: f32,
    #[serde(default = "default_foreground_margin_m")]
    pub foreground_margin_m: f32,
    #[serde(default = "default_min_head_px")]
    pub min_head_px: u32,
    #[serde(default)]
    pub preview_rgb: bool,
    #[serde(default)]
    pub led_mode: u8,
    #[serde(default)]
    pub tilt_deg: Option<f32>,
    #[serde(default = "default_auto_tilt")]
    pub auto_tilt: bool,
}

impl Default for KinectConfig {
    fn default() -> Self {
        Self {
            offset_x: 0.0,
            offset_y: 0.0,
            offset_z: 0.0,
            fov_x_deg: default_fov_x(),
            fov_y_deg: default_fov_y(),
            min_depth_m: default_min_depth(),
            max_depth_m: default_max_depth(),
            invert_x: false,
            invert_y: false,
            roll_deg: 0.0,
            pitch_deg: 0.0,
            yaw_deg: 0.0,
            head_band_m: default_head_band_m(),
            foreground_margin_m: default_foreground_margin_m(),
            min_head_px: default_min_head_px(),
            preview_rgb: false,
            led_mode: 0,
            tilt_deg: None,
            auto_tilt: false,
        }
    }
}

impl KinectConfig {
    pub fn sanitized(self) -> Self {
        let finite = |v: f32, default: f32| if v.is_finite() { v } else { default };
        let min_depth_m = finite(self.min_depth_m, default_min_depth()).clamp(0.3, 4.0);
        let max_depth_m = finite(self.max_depth_m, default_max_depth())
            .clamp(min_depth_m + 0.1, 8.0);
        Self {
            offset_x: finite(self.offset_x, 0.0).clamp(-5.0, 5.0),
            offset_y: finite(self.offset_y, 0.0).clamp(-5.0, 5.0),
            offset_z: finite(self.offset_z, 0.0).clamp(-5.0, 5.0),
            fov_x_deg: finite(self.fov_x_deg, default_fov_x()).clamp(30.0, 100.0),
            fov_y_deg: finite(self.fov_y_deg, default_fov_y()).clamp(20.0, 90.0),
            min_depth_m,
            max_depth_m,
            invert_x: self.invert_x,
            invert_y: self.invert_y,
            roll_deg: finite(self.roll_deg, 0.0).clamp(-180.0, 180.0),
            pitch_deg: finite(self.pitch_deg, 0.0).clamp(-60.0, 60.0),
            yaw_deg: finite(self.yaw_deg, 0.0).clamp(-60.0, 60.0),
            head_band_m: finite(self.head_band_m, default_head_band_m()).clamp(0.08, 0.5),
            foreground_margin_m: finite(
                self.foreground_margin_m,
                default_foreground_margin_m(),
            )
            .clamp(0.15, 2.0),
            min_head_px: if self.min_head_px == 0 {
                default_min_head_px()
            } else {
                self.min_head_px.clamp(10, 5000)
            },
            preview_rgb: self.preview_rgb,
            led_mode: match self.led_mode {
                1 | 2 | 3 | 4 | 6 => self.led_mode,
                _ => 0,
            },
            tilt_deg: self
                .tilt_deg
                .filter(|v| v.is_finite())
                .map(|v| v.clamp(-31.0, 31.0)),
            auto_tilt: self.auto_tilt,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct KinectDetection {
    pub eye: Vec3,
    /// Detected head band in full-resolution depth pixels: x0, y0, x1, y1.
    pub head_box: [f32; 4],
    pub depth_m: f32,
    pub pixels: usize,
}

pub struct PreviewFrame {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

#[derive(Clone)]
pub struct KinectSnapshot {
    pub connected: bool,
    pub error: Option<String>,
    pub fps: f32,
    pub frames: u64,
    pub last_frame_at: Option<Instant>,
    pub preview_seq: u64,
    pub preview: Option<Arc<PreviewFrame>>,
    pub video_seq: u64,
    pub video_preview: Option<Arc<PreviewFrame>>,
    pub video_fps: f32,
    pub video_frames: u64,
    pub motor_available: bool,
    pub tilt_deg: Option<f32>,
    pub accel: Option<[f32; 3]>,
    pub head: Option<KinectDetection>,
}

impl Default for KinectSnapshot {
    fn default() -> Self {
        Self {
            connected: false,
            error: None,
            fps: 0.0,
            frames: 0,
            last_frame_at: None,
            preview_seq: 0,
            preview: None,
            video_seq: 0,
            video_preview: None,
            video_fps: 0.0,
            video_frames: 0,
            motor_available: false,
            tilt_deg: None,
            accel: None,
            head: None,
        }
    }
}

struct SharedState {
    snapshot: KinectSnapshot,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FreenectFrameMode {
    reserved: u32,
    resolution: i32,
    format: i32,
    bytes: i32,
    width: i16,
    height: i16,
    data_bits_per_pixel: i8,
    padding_bits_per_pixel: i8,
    framerate: i8,
    is_valid: i8,
}

#[repr(C)]
struct Timeval {
    tv_sec: c_long,
    tv_usec: c_long,
}

#[repr(C)]
struct FreenectRawTiltState {
    accelerometer_x: i16,
    accelerometer_y: i16,
    accelerometer_z: i16,
    tilt_angle: i8,
    tilt_status: c_int,
}

type DepthCb = unsafe extern "C" fn(*mut c_void, *mut c_void, u32);
type InitFn = unsafe extern "C" fn(*mut *mut c_void, *mut c_void) -> c_int;
type ShutdownFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type SelectSubdevicesFn = unsafe extern "C" fn(*mut c_void, c_int);
type OpenDeviceFn = unsafe extern "C" fn(*mut c_void, *mut *mut c_void, c_int) -> c_int;
type CloseDeviceFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type FindDepthModeFn = unsafe extern "C" fn(c_int, c_int) -> FreenectFrameMode;
type SetDepthModeFn = unsafe extern "C" fn(*mut c_void, FreenectFrameMode) -> c_int;
type SetDepthCallbackFn = unsafe extern "C" fn(*mut c_void, Option<DepthCb>);
type StartDepthFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type StopDepthFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type ProcessEventsTimeoutFn = unsafe extern "C" fn(*mut c_void, *mut Timeval) -> c_int;
type SetLedFn = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type SetTiltDegsFn = unsafe extern "C" fn(*mut c_void, f64) -> c_int;
type UpdateTiltStateFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type GetTiltStateFn = unsafe extern "C" fn(*mut c_void) -> *mut FreenectRawTiltState;
type GetTiltDegsFn = unsafe extern "C" fn(*mut FreenectRawTiltState) -> f64;
type GetMksAccelFn = unsafe extern "C" fn(*mut FreenectRawTiltState, *mut f64, *mut f64, *mut f64);

struct FreenectApi {
    handle: *mut c_void,
    init: InitFn,
    shutdown: ShutdownFn,
    select_subdevices: SelectSubdevicesFn,
    open_device: OpenDeviceFn,
    close_device: CloseDeviceFn,
    find_depth_mode: FindDepthModeFn,
    set_depth_mode: SetDepthModeFn,
    set_depth_callback: SetDepthCallbackFn,
    start_depth: StartDepthFn,
    stop_depth: StopDepthFn,
    find_video_mode: FindDepthModeFn,
    set_video_mode: SetDepthModeFn,
    set_video_callback: SetDepthCallbackFn,
    start_video: StartDepthFn,
    stop_video: StopDepthFn,
    process_events_timeout: ProcessEventsTimeoutFn,
    set_led: SetLedFn,
    set_tilt_degs: SetTiltDegsFn,
    update_tilt_state: UpdateTiltStateFn,
    get_tilt_state: GetTiltStateFn,
    get_tilt_degs: GetTiltDegsFn,
    get_mks_accel: GetMksAccelFn,
}

unsafe impl Send for FreenectApi {}
unsafe impl Sync for FreenectApi {}

impl FreenectApi {
    fn load() -> Result<Self, String> {
        let mut candidates: Vec<String> = Vec::new();
        if let Ok(path) = std::env::var("WALL_PORTAL_FREENECT_LIB") {
            if !path.is_empty() {
                candidates.push(path);
            }
        }
        candidates.push("libfreenect.so.0".into());
        candidates.push("libfreenect.so".into());
        candidates.push("libfreenect.dylib".into());
        if let Ok(entries) = std::fs::read_dir("/nix/store") {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if name.contains("-freenect-") {
                    let lib = entry.path().join("lib/libfreenect.so.0");
                    if lib.is_file() {
                        candidates.push(lib.to_string_lossy().into_owned());
                    }
                }
            }
        }

        let mut last_err = String::new();
        for candidate in candidates {
            let Ok(path) = CString::new(candidate.clone()) else {
                continue;
            };
            let handle = unsafe { dlopen(path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                last_err = dl_error();
                continue;
            }
            let result = (|| -> Result<Self, String> {
                let load = |name: &str| -> Result<*mut c_void, String> {
                    let cname = CString::new(name).unwrap();
                    let sym = unsafe { dlsym(handle, cname.as_ptr()) };
                    if sym.is_null() {
                        Err(format!("{name}: {}", dl_error()))
                    } else {
                        Ok(sym)
                    }
                };
                unsafe {
                    Ok(Self {
                        handle,
                        init: std::mem::transmute::<*mut c_void, InitFn>(load("freenect_init")?),
                        shutdown: std::mem::transmute::<*mut c_void, ShutdownFn>(load(
                            "freenect_shutdown",
                        )?),
                        select_subdevices: std::mem::transmute::<*mut c_void, SelectSubdevicesFn>(
                            load("freenect_select_subdevices")?,
                        ),
                        open_device: std::mem::transmute::<*mut c_void, OpenDeviceFn>(load(
                            "freenect_open_device",
                        )?),
                        close_device: std::mem::transmute::<*mut c_void, CloseDeviceFn>(load(
                            "freenect_close_device",
                        )?),
                        find_depth_mode: std::mem::transmute::<*mut c_void, FindDepthModeFn>(
                            load("freenect_find_depth_mode")?,
                        ),
                        set_depth_mode: std::mem::transmute::<*mut c_void, SetDepthModeFn>(
                            load("freenect_set_depth_mode")?,
                        ),
                        set_depth_callback: std::mem::transmute::<
                            *mut c_void,
                            SetDepthCallbackFn,
                        >(load("freenect_set_depth_callback")?),
                        start_depth: std::mem::transmute::<*mut c_void, StartDepthFn>(load(
                            "freenect_start_depth",
                        )?),
                        stop_depth: std::mem::transmute::<*mut c_void, StopDepthFn>(load(
                            "freenect_stop_depth",
                        )?),
                        find_video_mode: std::mem::transmute::<*mut c_void, FindDepthModeFn>(
                            load("freenect_find_video_mode")?,
                        ),
                        set_video_mode: std::mem::transmute::<*mut c_void, SetDepthModeFn>(
                            load("freenect_set_video_mode")?,
                        ),
                        set_video_callback: std::mem::transmute::<
                            *mut c_void,
                            SetDepthCallbackFn,
                        >(load("freenect_set_video_callback")?),
                        start_video: std::mem::transmute::<*mut c_void, StartDepthFn>(load(
                            "freenect_start_video",
                        )?),
                        stop_video: std::mem::transmute::<*mut c_void, StopDepthFn>(load(
                            "freenect_stop_video",
                        )?),
                        process_events_timeout: std::mem::transmute::<
                            *mut c_void,
                            ProcessEventsTimeoutFn,
                        >(load("freenect_process_events_timeout")?),
                        set_led: std::mem::transmute::<*mut c_void, SetLedFn>(load(
                            "freenect_set_led",
                        )?),
                        set_tilt_degs: std::mem::transmute::<*mut c_void, SetTiltDegsFn>(load(
                            "freenect_set_tilt_degs",
                        )?),
                        update_tilt_state: std::mem::transmute::<
                            *mut c_void,
                            UpdateTiltStateFn,
                        >(load("freenect_update_tilt_state")?),
                        get_tilt_state: std::mem::transmute::<*mut c_void, GetTiltStateFn>(
                            load("freenect_get_tilt_state")?,
                        ),
                        get_tilt_degs: std::mem::transmute::<*mut c_void, GetTiltDegsFn>(
                            load("freenect_get_tilt_degs")?,
                        ),
                        get_mks_accel: std::mem::transmute::<*mut c_void, GetMksAccelFn>(
                            load("freenect_get_mks_accel")?,
                        ),
                    })
                }
            })();
            match result {
                Ok(api) => return Ok(api),
                Err(err) => {
                    last_err = err;
                    unsafe { dlclose(handle) };
                }
            }
        }
        Err(if last_err.is_empty() {
            "libfreenect не найдена".to_string()
        } else {
            format!("libfreenect не найдена: {last_err}")
        })
    }
}

impl Drop for FreenectApi {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { dlclose(self.handle) };
        }
    }
}

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;
const FREENECT_DEVICE_MOTOR: c_int = 0x01;
const FREENECT_DEVICE_CAMERA: c_int = 0x02;
const FREENECT_DEVICE_AUDIO: c_int = 0x04;
const FREENECT_RESOLUTION_MEDIUM: c_int = 1;
const FREENECT_DEPTH_MM: c_int = 5;
const FREENECT_VIDEO_RGB: c_int = 0;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *mut c_char;
}

fn dl_error() -> String {
    unsafe {
        let ptr = dlerror();
        if ptr.is_null() {
            "dlopen failed".to_string()
        } else {
            std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }
}

struct CallbackCtx {
    frame: Vec<u16>,
    received: bool,
    video: Vec<u8>,
    video_received: bool,
}

static CALLBACK_CTX: AtomicPtr<CallbackCtx> = AtomicPtr::new(std::ptr::null_mut());

unsafe extern "C" fn depth_callback(
    _dev: *mut c_void,
    depth: *mut c_void,
    _timestamp: u32,
) {
    if depth.is_null() {
        return;
    }
    let ptr = CALLBACK_CTX.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let ctx = &mut *ptr;
    std::ptr::copy_nonoverlapping(
        depth as *const u16,
        ctx.frame.as_mut_ptr(),
        KINECT_W * KINECT_H,
    );
    ctx.received = true;
}

unsafe extern "C" fn video_callback(
    _dev: *mut c_void,
    video: *mut c_void,
    _timestamp: u32,
) {
    if video.is_null() {
        return;
    }
    let ptr = CALLBACK_CTX.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let ctx = &mut *ptr;
    let len = ctx.video.len();
    std::ptr::copy_nonoverlapping(video as *const u8, ctx.video.as_mut_ptr(), len);
    ctx.video_received = true;
}

pub struct KinectDevice {
    config: Arc<Mutex<KinectConfig>>,
    state: Arc<Mutex<SharedState>>,
    stop: Arc<AtomicBool>,
}

impl KinectDevice {
    pub fn spawn(config: KinectConfig) -> Self {
        let config = Arc::new(Mutex::new(config.sanitized()));
        let state = Arc::new(Mutex::new(SharedState {
            snapshot: KinectSnapshot::default(),
        }));
        let stop = Arc::new(AtomicBool::new(false));

        let worker_config = Arc::clone(&config);
        let worker_state = Arc::clone(&state);
        let worker_stop = Arc::clone(&stop);
        std::thread::Builder::new()
            .name("kinect-depth".into())
            .spawn(move || match FreenectApi::load() {
                Ok(api) => capture_loop(api, worker_config, worker_state, worker_stop),
                Err(err) => {
                    let mut st = worker_state.lock().unwrap();
                    st.snapshot.error = Some(err);
                }
            })
            .expect("spawn kinect thread");

        Self {
            config,
            state,
            stop,
        }
    }

    pub fn set_config(&self, config: KinectConfig) {
        *self.config.lock().unwrap() = config.sanitized();
    }

    pub fn snapshot(&self) -> KinectSnapshot {
        self.state.lock().unwrap().snapshot.clone()
    }
}

impl Drop for KinectDevice {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

fn firmware_available() -> bool {
    let mut paths: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("LIBFREENECT_FIRMWARE_PATH") {
        paths.push(std::path::PathBuf::from(dir).join("audios.bin"));
    }
    paths.push(std::path::PathBuf::from("./audios.bin"));
    if let Ok(home) = std::env::var("HOME") {
        paths.push(std::path::PathBuf::from(home).join(".libfreenect/audios.bin"));
    }
    paths.push(std::path::PathBuf::from("/usr/local/share/libfreenect/audios.bin"));
    paths.push(std::path::PathBuf::from("/usr/share/libfreenect/audios.bin"));
    paths.push(std::path::PathBuf::from("./../Resources/audios.bin"));
    paths.iter().any(|p| p.is_file())
}

/// Opening the audio-only subdevice makes libfreenect upload audios.bin for
/// 1473 devices in bootloader state; after that motor/LED control works.
fn upload_audio_firmware(api: &FreenectApi) -> bool {
    let mut fctx: *mut c_void = std::ptr::null_mut();
    let mut dev: *mut c_void = std::ptr::null_mut();
    unsafe {
        if (api.init)(&mut fctx, std::ptr::null_mut()) < 0 {
            return false;
        }
        (api.select_subdevices)(fctx, FREENECT_DEVICE_AUDIO);
        let ok = (api.open_device)(fctx, &mut dev, 0) >= 0;
        if ok {
            (api.close_device)(dev);
        }
        (api.shutdown)(fctx);
        ok
    }
}

fn ensure_audio_firmware(api: &FreenectApi) -> bool {
    if !firmware_available() {
        return false;
    }
    for attempt in 0..4 {
        if upload_audio_firmware(api) {
            return true;
        }
        if attempt < 3 {
            std::thread::sleep(Duration::from_millis(250));
        }
    }
    false
}

fn open_depth_stream(
    api: &FreenectApi,
    callback_ctx: &mut CallbackCtx,
    with_motor: bool,
) -> Result<(*mut c_void, *mut c_void), String> {
    let mut fctx: *mut c_void = std::ptr::null_mut();
    let mut dev: *mut c_void = std::ptr::null_mut();
    unsafe {
        if (api.init)(&mut fctx, std::ptr::null_mut()) < 0 {
            return Err("freenect_init failed".into());
        }
        let flags = if with_motor {
            FREENECT_DEVICE_MOTOR | FREENECT_DEVICE_CAMERA
        } else {
            FREENECT_DEVICE_CAMERA
        };
        (api.select_subdevices)(fctx, flags);
        if (api.open_device)(fctx, &mut dev, 0) < 0 {
            (api.shutdown)(fctx);
            return Err(if with_motor {
                "Мотор/LED или камера недоступны (нужна аудио-прошивка и права USB)".into()
            } else {
                "Kinect не найден или нет доступа к USB".into()
            });
        }
        let mode = (api.find_depth_mode)(FREENECT_RESOLUTION_MEDIUM, FREENECT_DEPTH_MM);
        if mode.is_valid == 0 {
            (api.close_device)(dev);
            (api.shutdown)(fctx);
            return Err("Нет режима глубины 640x480".into());
        }
        if (api.set_depth_mode)(dev, mode) < 0 {
            (api.close_device)(dev);
            (api.shutdown)(fctx);
            return Err("Не удалось включить режим глубины".into());
        }
        let vmode = (api.find_video_mode)(FREENECT_RESOLUTION_MEDIUM, FREENECT_VIDEO_RGB);
        let video_ok = vmode.is_valid != 0 && (api.set_video_mode)(dev, vmode) >= 0;
        CALLBACK_CTX.store(callback_ctx as *mut CallbackCtx, Ordering::Release);
        (api.set_depth_callback)(dev, Some(depth_callback));
        (api.set_video_callback)(dev, Some(video_callback));
        if (api.start_depth)(dev) < 0 {
            CALLBACK_CTX.store(std::ptr::null_mut(), Ordering::Release);
            (api.set_depth_callback)(dev, None);
            (api.set_video_callback)(dev, None);
            (api.stop_video)(dev);
            (api.close_device)(dev);
            (api.shutdown)(fctx);
            return Err("Не удалось запустить поток глубины".into());
        }
        if video_ok {
            let _ = (api.start_video)(dev);
        }
    }
    Ok((fctx, dev))
}

fn close_depth_stream(api: &FreenectApi, fctx: *mut c_void, dev: *mut c_void, motor: bool) {
    unsafe {
        if motor {
            let _ = (api.set_led)(dev, 0);
        }
        CALLBACK_CTX.store(std::ptr::null_mut(), Ordering::Release);
        (api.set_depth_callback)(dev, None);
        (api.set_video_callback)(dev, None);
        (api.stop_video)(dev);
        (api.stop_depth)(dev);
        (api.close_device)(dev);
        (api.shutdown)(fctx);
    }
}

#[derive(Clone, Copy, Default)]
struct LowPass {
    value: Option<f32>,
}

impl LowPass {
    fn update(&mut self, x: f32, alpha: f32) -> f32 {
        let y = match self.value {
            Some(v) => v + alpha * (x - v),
            None => x,
        };
        self.value = Some(y);
        y
    }
}

struct OneEuroAxis {
    x: LowPass,
    dx: LowPass,
    min_cutoff: f32,
    beta: f32,
}

impl OneEuroAxis {
    fn new(min_cutoff: f32, beta: f32) -> Self {
        Self {
            x: LowPass::default(),
            dx: LowPass::default(),
            min_cutoff,
            beta,
        }
    }

    fn reset(&mut self) {
        self.x = LowPass::default();
        self.dx = LowPass::default();
    }

    fn filter(&mut self, value: f32, dt: f32) -> f32 {
        let dt = dt.clamp(0.004, 0.2);
        let dx = match self.x.value {
            Some(prev) => (value - prev) / dt,
            None => 0.0,
        };
        let dx_alpha = 1.0 - (-std::f32::consts::TAU * dt).exp();
        let dx_hat = self.dx.update(dx, dx_alpha);
        let cutoff = self.min_cutoff + self.beta * dx_hat.abs();
        let alpha = 1.0 - (-std::f32::consts::TAU * cutoff * dt).exp();
        self.x.update(value, alpha)
    }
}

struct EyeStabilizer {
    samples: [Vec3; 3],
    len: usize,
    next: usize,
    fx: OneEuroAxis,
    fy: OneEuroAxis,
    fz: OneEuroAxis,
    last_at: Option<Instant>,
    out: Option<Vec3>,
}

impl EyeStabilizer {
    fn new() -> Self {
        Self {
            samples: [Vec3::ZERO; 3],
            len: 0,
            next: 0,
            fx: OneEuroAxis::new(1.8, 2.0),
            fy: OneEuroAxis::new(1.8, 2.0),
            fz: OneEuroAxis::new(1.0, 1.0),
            last_at: None,
            out: None,
        }
    }

    fn reset(&mut self) {
        self.len = 0;
        self.next = 0;
        self.fx.reset();
        self.fy.reset();
        self.fz.reset();
        self.last_at = None;
        self.out = None;
    }

    fn update(&mut self, eye: Vec3, now: Instant) -> Vec3 {
        if !eye.is_finite() {
            return self.out.unwrap_or(eye);
        }
        if let Some(t) = self.last_at {
            if now.duration_since(t) > Duration::from_millis(500) {
                self.reset();
            }
        }
        self.samples[self.next] = eye;
        self.next = (self.next + 1) % 3;
        self.len = (self.len + 1).min(3);
        let mut xs = [0.0f32; 3];
        let mut ys = [0.0f32; 3];
        let mut zs = [0.0f32; 3];
        for i in 0..self.len {
            xs[i] = self.samples[i].x;
            ys[i] = self.samples[i].y;
            zs[i] = self.samples[i].z;
        }
        let mid = self.len / 2;
        let mc = |vals: &mut [f32; 3], len: usize, mid: usize| -> f32 {
            let slice = &mut vals[..len];
            slice.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            slice[mid]
        };
        let mx = mc(&mut xs, self.len, mid);
        let my = mc(&mut ys, self.len, mid);
        let mz = mc(&mut zs, self.len, mid);
        let dt = self
            .last_at
            .map(|t| now.duration_since(t).as_secs_f32())
            .unwrap_or(0.033);
        let out = Vec3::new(
            self.fx.filter(mx, dt),
            self.fy.filter(my, dt),
            self.fz.filter(mz, dt),
        );
        self.last_at = Some(now);
        self.out = Some(out);
        out
    }
}

fn motor_control_loop(
    api: &FreenectApi,
    dev_addr: usize,
    config: &Mutex<KinectConfig>,
    state: &Mutex<SharedState>,
    stop: &AtomicBool,
    open: &AtomicBool,
    head_aim: &Mutex<Option<(f32, Instant)>>,
) {
    let dev = dev_addr as *mut c_void;
    let mut last_led: Option<u8> = None;
    let mut last_tilt: Option<f32> = None;
    let mut current_tilt: Option<f32> = None;
    let mut current_accel: Option<[f32; 3]> = None;
    let mut auto_target: Option<f32> = None;
    let mut last_tilt_cmd: Option<Instant> = None;
    while open.load(Ordering::Relaxed) && !stop.load(Ordering::Relaxed) {
        let cfg = *config.lock().unwrap();
        if last_led != Some(cfg.led_mode) {
            let _ = unsafe { (api.set_led)(dev, cfg.led_mode as c_int) };
            last_led = Some(cfg.led_mode);
        }
        if unsafe { (api.update_tilt_state)(dev) } >= 0 {
            let st_ptr = unsafe { (api.get_tilt_state)(dev) };
            if !st_ptr.is_null() {
                let degs = unsafe { (api.get_tilt_degs)(st_ptr) };
                if degs.is_finite() {
                    current_tilt = Some(degs as f32);
                }
                let (mut ax, mut ay, mut az) = (0.0f64, 0.0f64, 0.0f64);
                unsafe { (api.get_mks_accel)(st_ptr, &mut ax, &mut ay, &mut az) };
                if ax.is_finite() && ay.is_finite() && az.is_finite() {
                    current_accel = Some([ax as f32, ay as f32, az as f32]);
                }
            }
        }
        let tilt_command = if cfg.auto_tilt {
            let aim = *head_aim.lock().unwrap();
            match aim {
                Some((err, at)) if at.elapsed() <= Duration::from_millis(800) => {
                    let delta = auto_tilt_delta(err);
                    if delta.abs() > 0.001 {
                        let base = current_tilt
                            .or(auto_target)
                            .or(last_tilt)
                            .unwrap_or(0.0);
                        let target = (base + delta).clamp(-30.0, 30.0);
                        auto_target = Some(target);
                        Some(target)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        } else {
            auto_target = None;
            cfg.tilt_deg
        };
        if let Some(t) = tilt_command {
            let wanted = last_tilt
                .map(|prev| (prev - t).abs() > 0.08)
                .unwrap_or(true);
            let cooldown_ok = !cfg.auto_tilt
                || last_tilt_cmd
                    .map(|at| at.elapsed() >= Duration::from_millis(2000))
                    .unwrap_or(true);
            if wanted && cooldown_ok {
                let _ = unsafe { (api.set_tilt_degs)(dev, t as f64) };
                last_tilt = Some(t);
                last_tilt_cmd = Some(Instant::now());
            }
        }
        {
            let mut st = state.lock().unwrap();
            st.snapshot.motor_available = true;
            st.snapshot.tilt_deg = current_tilt;
            st.snapshot.accel = current_accel;
        }
        for _ in 0..25 {
            if !open.load(Ordering::Relaxed) || stop.load(Ordering::Relaxed) {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

fn capture_loop(
    api: FreenectApi,
    config: Arc<Mutex<KinectConfig>>,
    state: Arc<Mutex<SharedState>>,
    stop: Arc<AtomicBool>,
) {
    let mut scratch = DepthScratch::new();
    let mut stabilizer = EyeStabilizer::new();
    let mut callback_ctx = CallbackCtx {
        frame: vec![0; KINECT_W * KINECT_H],
        received: false,
        video: vec![0; KINECT_W * KINECT_H * 3],
        video_received: false,
    };
    let mut preview = PreviewFrame {
        width: PREVIEW_W,
        height: PREVIEW_H,
        rgba: vec![0; PREVIEW_W * PREVIEW_H * 4],
    };
    let mut video_preview = PreviewFrame {
        width: PREVIEW_W,
        height: PREVIEW_H,
        rgba: vec![0; PREVIEW_W * PREVIEW_H * 4],
    };
    let mut frame_count = 0u64;
    let mut fps_frames: u32;
    let mut fps_started: Instant;
    let mut fps = 0.0f32;
    let mut preview_seq = 0u64;
    let mut video_frames = 0u64;
    let mut video_fps_frames: u32;
    let mut video_fps_started: Instant;
    let mut video_fps = 0.0f32;
    let mut video_seq = 0u64;

    while !stop.load(Ordering::Relaxed) {
        // Bring the audio firmware up BEFORE requesting MOTOR: on a freshly
        // replugged 1473 the audio device is in 1-interface bootloader state,
        // and a MOTOR open would reset/re-enumerate it before upload can run.
        if firmware_available() {
            let _ = ensure_audio_firmware(&api);
        }
        let (fctx, dev, motor) = match open_depth_stream(&api, &mut callback_ctx, true) {
            Ok((f, d)) => (f, d, true),
            Err(_) => match open_depth_stream(&api, &mut callback_ctx, false) {
                Ok((f, d)) => (f, d, false),
                Err(err) => {
                    let mut st = state.lock().unwrap();
                    st.snapshot.connected = false;
                    st.snapshot.motor_available = false;
                    st.snapshot.tilt_deg = None;
                    st.snapshot.accel = None;
                    st.snapshot.head = None;
                    st.snapshot.preview = None;
                    st.snapshot.video_preview = None;
                    st.snapshot.error = Some(err);
                    drop(st);
                    std::thread::sleep(Duration::from_millis(500));
                    continue;
                }
            },
        };
        fps_frames = 0;
        fps_started = Instant::now();
        video_fps_frames = 0;
        video_fps_started = Instant::now();
        stabilizer.reset();
        {
            let mut st = state.lock().unwrap();
            st.snapshot.motor_available = motor;
            if !motor {
                st.snapshot.tilt_deg = None;
                st.snapshot.accel = None;
            }
        }
        let open_flag = AtomicBool::new(true);
        let head_aim: Mutex<Option<(f32, Instant)>> = Mutex::new(None);
        std::thread::scope(|scope| {
            let motor_handle = if motor {
                let api_ref = &api;
                let config_ref = &config;
                let state_ref = &state;
                let stop_ref = &stop;
                let open_ref = &open_flag;
                let aim_ref = &head_aim;
                let dev_addr = dev as usize;
                Some(scope.spawn(move || {
                    motor_control_loop(
                        api_ref,
                        dev_addr,
                        config_ref,
                        state_ref,
                        stop_ref,
                        open_ref,
                        aim_ref,
                    )
                }))
            } else {
                None
            };
            let mut last_progress = Instant::now();
            while !stop.load(Ordering::Relaxed) {
                let mut tv = Timeval {
                    tv_sec: 0,
                    tv_usec: 50_000,
                };
                let rc = unsafe { (api.process_events_timeout)(fctx, &mut tv) };
                if rc < 0 {
                    break;
                }
                let has_depth = callback_ctx.received;
                let has_video = callback_ctx.video_received;
                if !has_depth && !has_video {
                    if last_progress.elapsed() > Duration::from_secs(2) {
                        break;
                    }
                    continue;
                }
                last_progress = Instant::now();
                callback_ctx.received = false;
                callback_ctx.video_received = false;
                let cfg = *config.lock().unwrap();
                if has_depth {
                    let mut detection = detect_head(&callback_ctx.frame, &cfg, &mut scratch);
                    if let Some(det) = detection.as_mut() {
                        det.eye = stabilizer.update(det.eye, Instant::now());
                    }
                    if let Some(det) = detection {
                        let cy = (det.head_box[1] + det.head_box[3]) * 0.5;
                        let half_h = KINECT_H as f32 * 0.5;
                        *head_aim.lock().unwrap() = Some(((cy - half_h) / half_h, Instant::now()));
                    }
                    build_preview(&callback_ctx.frame, &cfg, &mut preview.rgba);
                    preview_seq = preview_seq.wrapping_add(1);
                    frame_count += 1;
                    fps_frames += 1;
                    let elapsed = fps_started.elapsed().as_secs_f32();
                    if elapsed >= 0.5 {
                        fps = fps_frames as f32 / elapsed;
                        fps_frames = 0;
                        fps_started = Instant::now();
                    }
                    let mut st = state.lock().unwrap();
                    st.snapshot.connected = true;
                    st.snapshot.error = None;
                    st.snapshot.motor_available = motor;
                    st.snapshot.fps = fps;
                    st.snapshot.frames = frame_count;
                    st.snapshot.last_frame_at = Some(Instant::now());
                    st.snapshot.preview_seq = preview_seq;
                    st.snapshot.preview = Some(Arc::new(PreviewFrame {
                        width: preview.width,
                        height: preview.height,
                        rgba: preview.rgba.clone(),
                    }));
                    st.snapshot.head = detection;
                }
                if has_video {
                    build_video_preview(&callback_ctx.video, &mut video_preview.rgba);
                    video_seq = video_seq.wrapping_add(1);
                    video_frames += 1;
                    video_fps_frames += 1;
                    let elapsed = video_fps_started.elapsed().as_secs_f32();
                    if elapsed >= 0.5 {
                        video_fps = video_fps_frames as f32 / elapsed;
                        video_fps_frames = 0;
                        video_fps_started = Instant::now();
                    }
                    let mut st = state.lock().unwrap();
                    st.snapshot.connected = true;
                    st.snapshot.error = None;
                    st.snapshot.motor_available = motor;
                    st.snapshot.last_frame_at = Some(Instant::now());
                    st.snapshot.video_seq = video_seq;
                    st.snapshot.video_fps = video_fps;
                    st.snapshot.video_frames = video_frames;
                    st.snapshot.video_preview = Some(Arc::new(PreviewFrame {
                        width: video_preview.width,
                        height: video_preview.height,
                        rgba: video_preview.rgba.clone(),
                    }));
                }
            }
            open_flag.store(false, Ordering::Relaxed);
            if let Some(handle) = motor_handle {
                let _ = handle.join();
            }
        });
        close_depth_stream(&api, fctx, dev, motor);
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let mut st = state.lock().unwrap();
        st.snapshot.connected = false;
        st.snapshot.motor_available = false;
        st.snapshot.tilt_deg = None;
        st.snapshot.accel = None;
        st.snapshot.head = None;
        st.snapshot.preview = None;
        st.snapshot.video_preview = None;
        st.snapshot.error = Some("Камера Kinect отключена".into());
        drop(st);
        std::thread::sleep(Duration::from_millis(500));
    }
}

pub(crate) struct DepthScratch {
    labels: Vec<u16>,
    stack: Vec<u32>,
    pixels: Vec<u32>,
    depths: Vec<u16>,
    head_depths: Vec<u16>,
    row_count: Vec<u32>,
    row_min: Vec<i32>,
    row_max: Vec<i32>,
}

impl DepthScratch {
    fn new() -> Self {
        Self {
            labels: vec![0; KINECT_W * KINECT_H],
            stack: Vec::with_capacity(4096),
            pixels: Vec::with_capacity(8192),
            depths: Vec::with_capacity(8192),
            head_depths: Vec::with_capacity(4096),
            row_count: vec![0; KINECT_H],
            row_min: vec![0; KINECT_H],
            row_max: vec![0; KINECT_H],
        }
    }
}

fn median_u16(values: &mut [u16]) -> u16 {
    if values.is_empty() {
        return 0;
    }
    let mid = values.len() / 2;
    let (_, nth, _) = values.select_nth_unstable(mid);
    *nth
}

fn auto_tilt_delta(err: f32) -> f32 {
    const DEADZONE: f32 = 0.08;
    if !err.is_finite() {
        return 0.0;
    }
    let excess = err.abs() - DEADZONE;
    if excess <= 0.0 {
        0.0
    } else {
        (-err.signum() * excess * 12.0).clamp(-8.0, 8.0)
    }
}

fn detect_head(
    depth: &[u16],
    cfg: &KinectConfig,
    scratch: &mut DepthScratch,
) -> Option<KinectDetection> {
    if depth.len() < KINECT_W * KINECT_H {
        return None;
    }
    let cfg = cfg.sanitized();
    let min_mm = (cfg.min_depth_m * 1000.0).round() as u16;
    let max_mm = (cfg.max_depth_m * 1000.0).round() as u16;
    if max_mm <= min_mm {
        return None;
    }

    // Build a coarse depth histogram over valid pixels and find the nearest
    // substantial depth cluster (the viewer in front of the wall).
    const BINS: usize = 200;
    let bin_mm = ((max_mm - min_mm) as usize / BINS).max(20) as u16;
    let n_bins = ((max_mm - min_mm) as usize / bin_mm as usize + 1).min(BINS);
    let mut hist = [0u32; BINS];
    let mut valid_count = 0usize;
    for &d in depth {
        if d >= min_mm && d <= max_mm {
            valid_count += 1;
            let bin = ((d - min_mm) as usize / bin_mm as usize).min(n_bins - 1);
            hist[bin] += 1;
        }
    }
    if valid_count < KINECT_W * KINECT_H / 50 {
        return None;
    }
    let seed_threshold = (valid_count / 100).max(200) as u32;
    let mut seed_bin = None;
    for i in 0..n_bins {
        let sum: u32 = hist[i..(i + 5).min(n_bins)].iter().sum();
        if sum >= seed_threshold {
            seed_bin = Some(i);
            break;
        }
    }
    let seed_bin = seed_bin?;
    let seed_mm = min_mm + (seed_bin as u16) * bin_mm + bin_mm / 2;
    // Follow the seed depth cluster upward until a real gap: this keeps a
    // background wall just behind the person out of the foreground mask
    // without splitting noisy/clothed silhouettes with per-pixel continuity.
    let low_count = (seed_threshold / 8).max(20) as u32;
    let mut cluster_hi_bin = seed_bin;
    for i in seed_bin..n_bins {
        let sum: u32 = hist[i..(i + 5).min(n_bins)].iter().sum();
        if sum >= low_count {
            cluster_hi_bin = i;
        } else {
            break;
        }
    }
    let cluster_hi_mm = min_mm + (cluster_hi_bin as u16 + 4) * bin_mm;
    let margin_mm = (cfg.foreground_margin_m * 1000.0).round() as u16;
    let fg_max_mm = seed_mm
        .saturating_add(margin_mm)
        .min(cluster_hi_mm.saturating_add(100))
        .min(max_mm);
    let fg_min_mm = min_mm;

    let is_fg = |d: u16| d >= fg_min_mm && d <= fg_max_mm;
    let mut fg_count = 0usize;
    for &d in depth {
        if is_fg(d) {
            fg_count += 1;
        }
    }
    if fg_count < 300 {
        return None;
    }

    // Largest connected foreground component (4-connected).
    scratch.labels.fill(0);
    let mut best_label = 0u16;
    let mut best_count = 0usize;
    let mut best_top = usize::MAX;
    let mut best_box = (0usize, 0usize, 0usize, 0usize);
    let mut next_label = 1u16;
    for start in 0..KINECT_W * KINECT_H {
        if scratch.labels[start] != 0 || !is_fg(depth[start]) {
            continue;
        }
        let id = next_label;
        next_label = next_label.wrapping_add(1);
        if next_label == 0 {
            next_label = 1;
        }
        scratch.stack.clear();
        scratch.stack.push(start as u32);
        scratch.labels[start] = id;
        let mut count = 0usize;
        let (mut x0, mut y0, mut x1, mut y1) =
            (KINECT_W, KINECT_H, 0usize, 0usize);
        while let Some(idx) = scratch.stack.pop() {
            let idx = idx as usize;
            let x = idx % KINECT_W;
            let y = idx / KINECT_W;
            count += 1;
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
            let visit = |nx: usize, ny: usize, stack: &mut Vec<u32>, labels: &mut [u16]| {
                let ni = ny * KINECT_W + nx;
                if labels[ni] == 0 && is_fg(depth[ni]) {
                    labels[ni] = id;
                    stack.push(ni as u32);
                }
            };
            if x > 0 {
                visit(x - 1, y, &mut scratch.stack, &mut scratch.labels);
            }
            if x + 1 < KINECT_W {
                visit(x + 1, y, &mut scratch.stack, &mut scratch.labels);
            }
            if y > 0 {
                visit(x, y - 1, &mut scratch.stack, &mut scratch.labels);
            }
            if y + 1 < KINECT_H {
                visit(x, y + 1, &mut scratch.stack, &mut scratch.labels);
            }
        }
        // The head is the topmost substantial foreground component. A dark
        // collar/neck can split the head from the larger torso component, so
        // choosing only the largest component would lock onto shoulders.
        if count >= 400 && (y0 < best_top || (y0 == best_top && count > best_count)) {
            best_count = count;
            best_top = y0;
            best_label = id;
            best_box = (x0, y0, x1, y1);
        }
    }
    if best_label == 0 {
        return None;
    }
    let (bx0, by0, bx1, by1) = best_box;
    let bw = bx1 - bx0 + 1;
    let bh = by1 - by0 + 1;
    if bw * 100 > KINECT_W * 92 && bh * 100 > KINECT_H * 92 {
        return None;
    }

    for y in by0..=by1 {
        scratch.row_count[y] = 0;
        scratch.row_min[y] = KINECT_W as i32;
        scratch.row_max[y] = -1;
    }
    scratch.pixels.clear();
    scratch.depths.clear();
    for y in by0..=by1 {
        for x in bx0..=bx1 {
            let idx = y * KINECT_W + x;
            if scratch.labels[idx] != best_label {
                continue;
            }
            let d = depth[idx];
            scratch.pixels.push(idx as u32);
            scratch.depths.push(d);
            scratch.row_count[y] += 1;
            scratch.row_min[y] = scratch.row_min[y].min(x as i32);
            scratch.row_max[y] = scratch.row_max[y].max(x as i32);
        }
    }
    let z_med_mm = median_u16(&mut scratch.depths);
    if z_med_mm == 0 {
        return None;
    }
    let z_m = z_med_mm as f32 / 1000.0;
    let fy = (KINECT_H as f32 * 0.5) / (cfg.fov_y_deg.to_radians() * 0.5).tan();
    let fx = (KINECT_W as f32 * 0.5) / (cfg.fov_x_deg.to_radians() * 0.5).tan();
    let band_h = (cfg.head_band_m * fy / z_m).clamp(18.0, (bh as f32).max(18.0));
    let band_bottom = (by0 as f32 + band_h).min((by1 + 1) as f32);

    let mut head_n = 0usize;
    let mut sum_x = 0.0f32;
    let mut sum_y = 0.0f32;
    let (mut hx0, mut hy0, mut hx1, mut hy1) = (KINECT_W, KINECT_H, 0usize, 0usize);
    scratch.head_depths.clear();
    for &idx in &scratch.pixels {
        let idx = idx as usize;
        let y = idx / KINECT_W;
        if (y as f32) >= band_bottom {
            continue;
        }
        let x = idx % KINECT_W;
        head_n += 1;
        sum_x += x as f32 + 0.5;
        sum_y += y as f32 + 0.5;
        hx0 = hx0.min(x);
        hx1 = hx1.max(x);
        hy0 = hy0.min(y);
        hy1 = hy1.max(y);
        scratch.head_depths.push(depth[idx]);
    }
    if head_n < cfg.min_head_px as usize {
        return None;
    }
    let head_span = (hx1 - hx0 + 1) as f32;
    if head_span > KINECT_W as f32 * 0.65 {
        return None;
    }
    let u = sum_x / head_n as f32;
    let v = sum_y / head_n as f32;
    let head_z_mm = median_u16(&mut scratch.head_depths);
    if head_z_mm == 0 {
        return None;
    }
    let head_z_m = head_z_mm as f32 / 1000.0;
    // Depth-skeleton sanity checks: an arbitrary foreground object is not a
    // head. Require a person-sized head width and a torso/shoulders below it.
    let head_w_px = (hx1 - hx0 + 1) as f32;
    let head_w_m = head_w_px * head_z_m / fx;
    if !(0.09..=0.36).contains(&head_w_m) {
        return None;
    }
    let body_x0 = (u - head_w_px * 3.0).max(0.0) as usize;
    let body_x1 = (u + head_w_px * 3.0).min((KINECT_W - 1) as f32) as usize;
    let body_scan_end =
        ((hy1 + 1) + ((0.9 * fy / head_z_m).ceil() as usize)).min(KINECT_H);
    let body_min_rows = ((0.18 * fy / head_z_m).ceil() as usize).max(8);
    let mut body_rows = 0usize;
    let mut shoulder_w = 0.0f32;
    let mut body_sum_x = 0.0f32;
    let mut body_n = 0usize;
    for y in (hy1 + 1)..body_scan_end {
        let mut minx = KINECT_W;
        let mut maxx = 0usize;
        let mut row_n = 0usize;
        for x in body_x0..=body_x1 {
            if is_fg(depth[y * KINECT_W + x]) {
                minx = minx.min(x);
                maxx = maxx.max(x);
                row_n += 1;
                body_sum_x += x as f32 + 0.5;
                body_n += 1;
            }
        }
        if row_n >= 3 {
            body_rows += 1;
            shoulder_w = shoulder_w.max((maxx - minx + 1) as f32);
        }
    }
    if body_rows < body_min_rows || shoulder_w < head_w_px * 1.35 {
        return None;
    }
    if body_n >= 20 {
        let body_cx = body_sum_x / body_n as f32;
        if (body_cx - u).abs() > head_w_px {
            return None;
        }
    }
    let x_cam = (u - KINECT_W as f32 * 0.5) / fx * head_z_m;
    let y_cam = (v - KINECT_H as f32 * 0.5) / fy * head_z_m;
    let mut ex = -x_cam;
    let mut ey = -y_cam;
    if cfg.invert_x {
        ex = -ex;
    }
    if cfg.invert_y {
        ey = -ey;
    }
    let rot = Mat3::from_rotation_y(cfg.yaw_deg.to_radians())
        * Mat3::from_rotation_x(cfg.pitch_deg.to_radians())
        * Mat3::from_rotation_z(cfg.roll_deg.to_radians());
    let p = rot * Vec3::new(ex, ey, head_z_m);
    let eye = Vec3::new(
        p.x + cfg.offset_x,
        p.y + cfg.offset_y,
        p.z + cfg.offset_z,
    );
    Some(KinectDetection {
        eye,
        head_box: [
            hx0 as f32,
            hy0 as f32,
            (hx1 + 1) as f32,
            (hy1 + 1).min(KINECT_H - 1) as f32,
        ],
        depth_m: head_z_m,
        pixels: head_n,
    })
}

fn build_video_preview(video: &[u8], out: &mut [u8]) {
    if video.len() < KINECT_W * KINECT_H * 3 {
        return;
    }
    for py in 0..PREVIEW_H {
        let sy = (py * 4 + 2).min(KINECT_H - 1);
        for px in 0..PREVIEW_W {
            let sx = (px * 4 + 2).min(KINECT_W - 1);
            let src = (sy * KINECT_W + sx) * 3;
            let o = (py * PREVIEW_W + px) * 4;
            out[o] = video[src];
            out[o + 1] = video[src + 1];
            out[o + 2] = video[src + 2];
            out[o + 3] = 255;
        }
    }
}

fn build_preview(depth: &[u16], cfg: &KinectConfig, out: &mut [u8]) {
    let min_mm = cfg.min_depth_m * 1000.0;
    let max_mm = (cfg.max_depth_m * 1000.0).max(min_mm + 100.0);
    for py in 0..PREVIEW_H {
        let sy = (py * 4 + 2).min(KINECT_H - 1);
        for px in 0..PREVIEW_W {
            let sx = (px * 4 + 2).min(KINECT_W - 1);
            let d = depth[sy * KINECT_W + sx];
            let o = (py * PREVIEW_W + px) * 4;
            if d == 0 {
                out[o] = 8;
                out[o + 1] = 8;
                out[o + 2] = 10;
            } else {
                let t = ((d as f32 - min_mm) / (max_mm - min_mm)).clamp(0.0, 1.0);
                let near = 1.0 - t;
                out[o] = (24.0 + 231.0 * near) as u8;
                out[o + 1] = (24.0 + 146.0 * near) as u8;
                out[o + 2] = (28.0 + 36.0 * near) as u8;
            }
            out[o + 3] = 255;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_frame() -> Vec<u16> {
        let mut frame = vec![3000u16; KINECT_W * KINECT_H];
        for y in 100..400 {
            for x in 250..390 {
                frame[y * KINECT_W + x] = 1500;
            }
        }
        for y in 100..190 {
            for x in 250..290 {
                frame[y * KINECT_W + x] = 3000;
            }
            for x in 350..390 {
                frame[y * KINECT_W + x] = 3000;
            }
        }
        frame
    }

    #[test]
    fn detects_synthetic_head() {
        let frame = synthetic_frame();
        let cfg = KinectConfig::default();
        let mut scratch = DepthScratch::new();
        let det = detect_head(&frame, &cfg, &mut scratch).expect("head");
        assert!((det.eye.x).abs() < 0.02, "x={}", det.eye.x);
        assert!((det.eye.y - 0.23).abs() < 0.08, "y={}", det.eye.y);
        assert!((det.eye.z - 1.5).abs() < 0.02, "z={}", det.eye.z);
        assert!(det.pixels > 100);
    }

    #[test]
    fn disconnected_head_wins_over_larger_torso() {
        let mut frame = vec![3000u16; KINECT_W * KINECT_H];
        for y in 100..190 {
            for x in 290..350 {
                frame[y * KINECT_W + x] = 1500;
            }
        }
        for y in 250..400 {
            for x in 250..390 {
                frame[y * KINECT_W + x] = 1500;
            }
        }
        let mut scratch = DepthScratch::new();
        let det = detect_head(&frame, &KinectConfig::default(), &mut scratch).expect("head");
        assert!((det.eye.x).abs() < 0.02, "x={}", det.eye.x);
        assert!((det.eye.y - 0.23).abs() < 0.08, "y={}", det.eye.y);
        assert!((det.eye.z - 1.5).abs() < 0.02, "z={}", det.eye.z);
    }

    #[test]
    fn offsets_and_inversion_change_eye() {
        let frame = synthetic_frame();
        let mut scratch = DepthScratch::new();
        let base = detect_head(&frame, &KinectConfig::default(), &mut scratch).unwrap();
        let mut cfg = KinectConfig::default();
        cfg.offset_x = 0.2;
        cfg.offset_y = -0.1;
        cfg.offset_z = 0.3;
        cfg.invert_x = true;
        let moved = detect_head(&frame, &cfg, &mut scratch).unwrap();
        assert!((moved.eye.x - (base.eye.x + 0.2)).abs() < 0.12);
        assert!((moved.eye.y - (base.eye.y - 0.1)).abs() < 1e-3);
        assert!((moved.eye.z - (base.eye.z + 0.3)).abs() < 1e-3);
    }

    #[test]
    fn eye_stabilizer_suppresses_jitter_and_tracks_motion() {
        let mut st = EyeStabilizer::new();
        let base = Vec3::new(0.5, 0.2, 2.0);
        let mut now = Instant::now();
        let mut max_dev = 0.0f32;
        for i in 0..90 {
            now += Duration::from_millis(33);
            let s = if i % 2 == 0 { 1.0 } else { -1.0 };
            let raw = base + Vec3::new(0.02 * s, 0.02 * s, 0.04 * s);
            let out = st.update(raw, now);
            if i > 5 {
                max_dev = max_dev.max((out - base).length());
            }
        }
        assert!(max_dev < 0.035, "jitter not suppressed: {max_dev}");
        let mut st = EyeStabilizer::new();
        let mut out = Vec3::ZERO;
        for i in 1..=30 {
            now += Duration::from_millis(33);
            out = st.update(Vec3::new(i as f32 * 0.01, 0.0, 2.0), now);
        }
        assert!(out.x > 0.15, "stabilizer lags too much: {}", out.x);
        // A long dropout resets the filter for instant reacquisition.
        now += Duration::from_millis(800);
        let jumped = st.update(Vec3::new(1.2, 0.3, 2.0), now);
        assert!((jumped.x - 1.2).abs() < 0.25, "no reset after dropout: {}", jumped.x);
    }

    #[test]
    fn auto_tilt_moves_motor_toward_head_center() {
        assert_eq!(auto_tilt_delta(0.0), 0.0);
        assert_eq!(auto_tilt_delta(0.05), 0.0);
        assert!(auto_tilt_delta(-0.5) > 0.0);
        assert!(auto_tilt_delta(0.5) < 0.0);
        assert_eq!(auto_tilt_delta(f32::NAN), 0.0);
        assert!(auto_tilt_delta(5.0).abs() <= 8.0);
        assert!(!KinectConfig::default().auto_tilt);
    }

    #[test]
    fn orientation_rotation_moves_eye() {
        let frame = synthetic_frame();
        let mut scratch = DepthScratch::new();
        let base = detect_head(&frame, &KinectConfig::default(), &mut scratch).unwrap();
        let mut cfg = KinectConfig::default();
        cfg.roll_deg = 90.0;
        let rotated = detect_head(&frame, &cfg, &mut scratch).unwrap();
        assert!((rotated.eye.x + base.eye.y).abs() < 0.03);
        assert!(rotated.eye.y.abs() < 0.03);
        assert!((rotated.eye.z - base.eye.z).abs() < 1e-3);
    }

    #[test]
    fn video_preview_samples_rgb_channels() {
        let mut video = vec![0u8; KINECT_W * KINECT_H * 3];
        let src = (2 * KINECT_W + 2) * 3;
        video[src] = 10;
        video[src + 1] = 20;
        video[src + 2] = 30;
        let mut out = vec![0u8; PREVIEW_W * PREVIEW_H * 4];
        build_video_preview(&video, &mut out);
        assert_eq!(&out[0..4], &[10, 20, 30, 255]);
    }

    #[test]
    fn detects_far_head_with_wall_close_behind() {
        let mut frame = vec![3300u16; KINECT_W * KINECT_H];
        for y in 205..250 {
            for x in 304..336 {
                frame[y * KINECT_W + x] = 3000;
            }
        }
        for y in 250..450 {
            for x in 280..360 {
                frame[y * KINECT_W + x] = 3000;
            }
        }
        let mut scratch = DepthScratch::new();
        let det = detect_head(&frame, &KinectConfig::default(), &mut scratch).expect("far head");
        assert!((det.eye.x).abs() < 0.08, "x={}", det.eye.x);
        assert!(det.eye.y.abs() < 0.16, "y={}", det.eye.y);
        assert!((det.eye.z - 3.0).abs() < 0.08, "z={}", det.eye.z);
    }

    #[test]
    fn rejects_narrow_post_without_shoulders() {
        let mut frame = vec![3000u16; KINECT_W * KINECT_H];
        for y in 150..420 {
            for x in 310..350 {
                frame[y * KINECT_W + x] = 1500;
            }
        }
        let mut scratch = DepthScratch::new();
        assert!(detect_head(&frame, &KinectConfig::default(), &mut scratch).is_none());
    }

    #[test]
    fn rejects_floating_round_object() {
        let mut frame = vec![3000u16; KINECT_W * KINECT_H];
        for y in 100..140 {
            for x in 300..340 {
                frame[y * KINECT_W + x] = 1500;
            }
        }
        let mut scratch = DepthScratch::new();
        assert!(detect_head(&frame, &KinectConfig::default(), &mut scratch).is_none());
    }

    #[test]
    fn uniform_background_is_not_a_person() {
        let frame = vec![2500u16; KINECT_W * KINECT_H];
        let mut scratch = DepthScratch::new();
        assert!(detect_head(&frame, &KinectConfig::default(), &mut scratch).is_none());
    }

    #[test]
    fn config_is_sanitized() {
        let cfg = KinectConfig {
            offset_x: f32::NAN,
            fov_x_deg: 500.0,
            min_depth_m: 3.0,
            max_depth_m: 1.0,
            led_mode: 9,
            tilt_deg: Some(80.0),
            ..KinectConfig::default()
        }
        .sanitized();
        assert_eq!(cfg.offset_x, 0.0);
        assert!(cfg.fov_x_deg <= 100.0);
        assert!(cfg.max_depth_m > cfg.min_depth_m);
        assert_eq!(cfg.led_mode, 0);
        assert_eq!(cfg.tilt_deg, Some(31.0));
    }
}
