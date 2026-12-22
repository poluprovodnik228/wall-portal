use crate::renderer::{MARKER_CX_M, MARKER_CY_M, MARKER_SIZE_M};
use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        State,
    },
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    routing::get,
    Router,
};
use axum_server::accept::NoDelayAcceptor;
use axum_server::tls_rustls::{RustlsAcceptor, RustlsConfig};
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc, Mutex,
};
use std::time::Duration;
use tokio::sync::{
    broadcast,
    mpsc::{error::TrySendError, Sender},
};

const MAX_WS_MESSAGE_BYTES: usize = 4096;
const MAX_WS_CONNECTIONS: usize = 8;
const WS_IDLE_TIMEOUT: Duration = Duration::from_secs(45);
const MAX_SOURCE_CHARS: usize = 32;

/// Detected marker square for the laptop tracking debug overlay.
#[derive(Clone, Debug)]
pub struct MarkerDebug {
    pub id: u8,
    pub corners: [[f32; 2]; 4],
}

#[derive(Deserialize)]
struct WsDebugMarker {
    id: u8,
    corners: Vec<[f32; 2]>,
}

#[derive(Clone, Debug)]
pub enum TrackerEvent {
    Pose {
        x: f32,
        y: f32,
        z: f32,
        source: Option<String>,
    },
    Command(String),
    Mapping(Vec<[f32; 2]>),
    DebugMarkers(Vec<MarkerDebug>),
    TrackerCount(usize),
}

#[derive(Deserialize)]
#[serde(tag = "type")]
enum WsIncoming {
    #[serde(rename = "hello")]
    Hello { role: Option<String> },
    #[serde(rename = "pose")]
    Pose {
        x: f32,
        y: f32,
        z: f32,
        #[serde(default)]
        source: Option<String>,
    },
    #[serde(rename = "command")]
    Command { command: String },
    #[serde(rename = "mapping")]
    Mapping { points: Vec<[f32; 2]> },
    #[serde(rename = "debug")]
    Debug { markers: Vec<WsDebugMarker> },
}

/// Shared geometry pushed to phones: portal size plus the currently selected
/// surface (index, total count, first 4 corner points in output-normalized coords).
#[derive(Clone, Default)]
struct ConfigState {
    portal_w: f32,
    portal_h: f32,
    surface_idx: usize,
    surface_count: usize,
    surface_points: Vec<[f32; 2]>,
}

struct ServerState {
    web_dir: PathBuf,
    tx: Sender<TrackerEvent>,
    tracker_count: AtomicUsize,
    config_state: Arc<Mutex<ConfigState>>,
    config_tx: broadcast::Sender<String>,
    ws_conns: Arc<AtomicUsize>,
}

pub struct TrackerServerInfo {
    pub url: String,
    pub ip: String,
    pub port: u16,
    pub qr_modules: Vec<Vec<bool>>,
    config_state: Arc<Mutex<ConfigState>>,
    config_tx: broadcast::Sender<String>,
    server_error: Arc<Mutex<Option<String>>>,
}

fn portal_config_json(st: &ConfigState) -> String {
    serde_json::json!({
        "type": "config",
        "portalW": st.portal_w,
        "portalH": st.portal_h,
        "surfaceIndex": st.surface_idx,
        "surfaceCount": st.surface_count,
        "surfacePoints": st.surface_points,
    })
    .to_string()
}

impl TrackerServerInfo {
    pub fn set_portal_dims(&self, w: f32, h: f32) {
        let json = {
            let mut st = self
                .config_state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            st.portal_w = w;
            st.portal_h = h;
            portal_config_json(&st)
        };
        let _ = self.config_tx.send(json);
    }

    pub fn set_surface(&self, idx: usize, count: usize, points: Vec<[f32; 2]>) {
        let json = {
            let mut st = self
                .config_state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            st.surface_idx = idx;
            st.surface_count = count;
            st.surface_points = points;
            portal_config_json(&st)
        };
        let _ = self.config_tx.send(json);
    }

    /// Latest fatal tracker-server startup/serve error, if any.
    pub fn error(&self) -> Option<String> {
        self.server_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

pub fn build_qr_modules(url: &str) -> Vec<Vec<bool>> {
    let Ok(code) = qrcode::QrCode::new(url.as_bytes()) else {
        eprintln!("[tracker] failed to generate QR code for {url}");
        return Vec::new();
    };
    let w = code.width();
    let mut rows = Vec::with_capacity(w);
    for y in 0..w {
        let mut row = Vec::with_capacity(w);
        for x in 0..w {
            row.push(code[(x, y)] == qrcode::Color::Dark);
        }
        rows.push(row);
    }
    rows
}

fn record_error(slot: &Mutex<Option<String>>, msg: impl Into<String>) {
    let msg = msg.into();
    eprintln!("[tracker] {msg}");
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = Some(msg);
    }
}

/// Directory for the cached self-signed certificate. Prefer the user's HOME,
/// then XDG_CONFIG_HOME, and only fall back to a uid-suffixed temp dir.
fn cert_cache_dir() -> PathBuf {
    if let Some(home) = std::env::var_os("HOME") {
        if !home.is_empty() {
            return PathBuf::from(home).join(".wall-portal");
        }
    }
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("wall-portal");
        }
    }
    static LOGGED_FALLBACK: AtomicBool = AtomicBool::new(false);
    #[cfg(unix)]
    let suffix = std::process::Command::new("id")
        .arg("-u")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| std::process::id().to_string());
    #[cfg(not(unix))]
    let suffix = std::process::id().to_string();
    let dir = std::env::temp_dir().join(format!("wall-portal-{suffix}"));
    if !LOGGED_FALLBACK.swap(true, Ordering::Relaxed) {
        eprintln!(
            "[tracker] HOME/XDG_CONFIG_HOME not set; using certificate cache {}",
            dir.display()
        );
    }
    dir
}

fn cert_paths() -> (PathBuf, PathBuf, PathBuf) {
    let dir = cert_cache_dir();
    (
        dir.join("tracker-cert.pem"),
        dir.join("tracker-key.pem"),
        dir.join("tracker-ip.txt"),
    )
}

fn ensure_private_dir(dir: &Path) -> std::io::Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    match builder.create(dir) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(e) => return Err(e),
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

/// Write bytes to a temp file in the target directory, fsync, then rename into
/// place. On unix the file is created with the requested mode (e.g. 0600 key).
fn write_atomic(path: &Path, data: &[u8], mode: u32) -> std::io::Result<()> {
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("file");
    let tmp = path.with_file_name(format!(".{file_name}.tmp-{}", std::process::id()));
    let _ = std::fs::remove_file(&tmp);

    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(mode);
    }
    #[cfg(not(unix))]
    let _ = mode;

    let result = (|| -> std::io::Result<()> {
        use std::io::Write;
        let mut file = opts.open(&tmp)?;
        file.write_all(data)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

fn read_cached_cert(lan_ip: &str) -> Option<(Vec<u8>, Vec<u8>)> {
    let (cert_path, key_path, ip_path) = cert_paths();
    let same_ip = std::fs::read_to_string(&ip_path)
        .map(|s| s.trim() == lan_ip)
        .unwrap_or(false);
    if !same_ip {
        return None;
    }
    // Harden caches created by older versions (world-readable dir/key).
    if let Some(dir) = cert_path.parent() {
        let _ = ensure_private_dir(dir);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o600));
    }
    let cert = std::fs::read(&cert_path).ok()?;
    let key = std::fs::read(&key_path).ok()?;
    if cert.is_empty() || key.is_empty() {
        return None;
    }
    Some((cert, key))
}

fn delete_cached_cert() {
    let (cert_path, key_path, ip_path) = cert_paths();
    let _ = std::fs::remove_file(&cert_path);
    let _ = std::fs::remove_file(&key_path);
    let _ = std::fs::remove_file(&ip_path);
}

struct LoadedCert {
    cert_pem: Vec<u8>,
    key_pem: Vec<u8>,
    from_cache: bool,
}

/// Generate a fresh cert, then cache it under the user's private directory.
/// Cache write failures are logged but do not prevent using the in-memory cert;
/// tracker-ip.txt is only written after cert+key both succeeded.
fn generate_and_store_cert(lan_ip: &str, san: Vec<String>) -> Result<(Vec<u8>, Vec<u8>), String> {
    let certified = rcgen::generate_simple_self_signed(san)
        .map_err(|e| format!("failed to generate self-signed certificate: {e}"))?;
    let cert_pem = certified.cert.pem().into_bytes();
    let key_pem = certified.key_pair.serialize_pem().into_bytes();

    let (cert_path, key_path, ip_path) = cert_paths();
    let dir = cert_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(cert_cache_dir);
    match ensure_private_dir(&dir) {
        Err(e) => {
            eprintln!(
                "[tracker] failed to prepare certificate cache dir {}: {e}",
                dir.display()
            );
        }
        Ok(()) => {
            let cert_write = write_atomic(&cert_path, &cert_pem, 0o644);
            let key_write = write_atomic(&key_path, &key_pem, 0o600);
            match (cert_write, key_write) {
                (Ok(()), Ok(())) => {
                    if let Err(e) = write_atomic(&ip_path, lan_ip.as_bytes(), 0o644) {
                        eprintln!("[tracker] failed to write {}: {e}", ip_path.display());
                    }
                }
                (cert_res, key_res) => {
                    if let Err(e) = &cert_res {
                        eprintln!("[tracker] failed to write {}: {e}", cert_path.display());
                    }
                    if let Err(e) = &key_res {
                        eprintln!("[tracker] failed to write {}: {e}", key_path.display());
                    }
                    // Don't leave an ip marker that could bless a mismatched pair.
                    let _ = std::fs::remove_file(&ip_path);
                }
            }
        }
    }
    Ok((cert_pem, key_pem))
}

/// Reuse a previously generated certificate (stored outside the repo) as long as
/// the LAN IP has not changed, so the phone only has to trust it once.
fn load_or_generate_cert(lan_ip: &str, san: Vec<String>) -> Result<LoadedCert, String> {
    if let Some((cert_pem, key_pem)) = read_cached_cert(lan_ip) {
        return Ok(LoadedCert {
            cert_pem,
            key_pem,
            from_cache: true,
        });
    }
    let (cert_pem, key_pem) = generate_and_store_cert(lan_ip, san)?;
    Ok(LoadedCert {
        cert_pem,
        key_pem,
        from_cache: false,
    })
}

pub fn spawn_tracker_server(
    web_dir: PathBuf,
    tx: Sender<TrackerEvent>,
    portal_w: f32,
    portal_h: f32,
) -> TrackerServerInfo {
    let lan_ip = local_ip_address::local_ip()
        .map(|ip| ip.to_string())
        .unwrap_or_else(|_| "127.0.0.1".to_string());

    let server_error = Arc::new(Mutex::new(None));
    let config_state = Arc::new(Mutex::new(ConfigState {
        portal_w,
        portal_h,
        ..Default::default()
    }));
    let (config_tx, _) = broadcast::channel::<String>(16);

    // Pick the port while keeping the probe listener, so there is no window
    // where another process can steal the port before axum-server serves on it.
    let (probe_listener, port) = match std::net::TcpListener::bind(("0.0.0.0", 3443)) {
        Ok(l) => (Some(l), 3443u16),
        Err(first_err) => match std::net::TcpListener::bind(("0.0.0.0", 3444)) {
            Ok(l) => (Some(l), 3444u16),
            Err(second_err) => {
                record_error(
                    &server_error,
                    format!(
                        "failed to bind tracker server on ports 3443/3444: {second_err} (3443: {first_err})"
                    ),
                );
                (None, 3443u16)
            }
        },
    };

    let listener = match probe_listener {
        Some(l) => match l.set_nonblocking(true) {
            Ok(()) => Some(l),
            Err(e) => {
                record_error(
                    &server_error,
                    format!("failed to set tracker listener nonblocking: {e}"),
                );
                None
            }
        },
        None => None,
    };

    let url = format!("https://{lan_ip}:{port}/tracker");
    let qr_modules = build_qr_modules(&url);

    let san = vec![
        "localhost".to_string(),
        "127.0.0.1".to_string(),
        lan_ip.clone(),
    ];

    let mut startup = None;
    if let Some(listener) = listener {
        match load_or_generate_cert(&lan_ip, san.clone()) {
            Ok(cert) => match tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
            {
                Ok(rt) => startup = Some((listener, cert, rt)),
                Err(e) => record_error(
                    &server_error,
                    format!("failed to build tracker server runtime: {e}"),
                ),
            },
            Err(e) => record_error(&server_error, e),
        }
    }

    if let Some((listener, loaded_cert, rt)) = startup {
        let server_state_cfg = config_state.clone();
        let server_config_tx = config_tx.clone();
        let server_error = server_error.clone();
        let thread_lan_ip = lan_ip.clone();
        std::thread::spawn(move || {
            #[allow(deprecated)]
            let _ = rustls::crypto::ring::default_provider().install_default();

            rt.block_on(async move {
                let tls_config = match RustlsConfig::from_pem(
                    loaded_cert.cert_pem,
                    loaded_cert.key_pem,
                )
                .await
                {
                    Ok(cfg) => cfg,
                    Err(e) => {
                        delete_cached_cert();
                        if !loaded_cert.from_cache {
                            record_error(
                                &server_error,
                                format!("failed to configure TLS from certificate: {e}"),
                            );
                            return;
                        }
                        eprintln!(
                            "[tracker] cached certificate failed to load ({e}); regenerating"
                        );
                        let (cert_pem, key_pem) =
                            match generate_and_store_cert(&thread_lan_ip, san) {
                                Ok(pair) => pair,
                                Err(re) => {
                                    record_error(&server_error, re);
                                    return;
                                }
                            };
                        match RustlsConfig::from_pem(cert_pem, key_pem).await {
                            Ok(cfg) => cfg,
                            Err(re) => {
                                record_error(
                                    &server_error,
                                    format!(
                                        "failed to configure TLS from regenerated certificate: {re}"
                                    ),
                                );
                                return;
                            }
                        }
                    }
                };

                let state = Arc::new(ServerState {
                    web_dir,
                    tx,
                    tracker_count: AtomicUsize::new(0),
                    config_state: server_state_cfg,
                    config_tx: server_config_tx,
                    ws_conns: Arc::new(AtomicUsize::new(0)),
                });

                let app = Router::new()
                    .route("/tracker", get(serve_tracker_html))
                    .route("/markers", get(serve_markers_html))
                    .route("/shared.css", get(serve_shared_css))
                    .route("/ws", get(ws_handler))
                    .fallback(not_found_fallback)
                    .with_state(state);

                let acceptor =
                    RustlsAcceptor::new(tls_config).acceptor(NoDelayAcceptor::new());
                let server = axum_server::Server::from_tcp(listener).acceptor(acceptor);
                if let Err(e) = server.serve(app.into_make_service()).await {
                    record_error(&server_error, format!("tracker server stopped: {e}"));
                }
            });
        });
    }

    TrackerServerInfo {
        url,
        ip: lan_ip,
        port,
        qr_modules,
        config_state,
        config_tx,
        server_error,
    }
}

fn static_error(status: StatusCode, body: &'static str) -> Response {
    (
        status,
        [
            (header::CONTENT_TYPE, "text/plain; charset=utf-8"),
            (header::CACHE_CONTROL, "no-store"),
            (header::PRAGMA, "no-cache"),
        ],
        body,
    )
        .into_response()
}

async fn not_found_fallback() -> Response {
    static_error(StatusCode::NOT_FOUND, "not found")
}

async fn serve_tracker_html(State(state): State<Arc<ServerState>>) -> impl IntoResponse {
    match tokio::fs::read_to_string(state.web_dir.join("tracker.html")).await {
        Ok(html) => (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, "text/html; charset=utf-8"),
                (header::CACHE_CONTROL, "no-store"),
                (header::PRAGMA, "no-cache"),
            ],
            html,
        )
            .into_response(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            static_error(StatusCode::NOT_FOUND, "tracker.html not found")
        }
        Err(e) => {
            eprintln!("[tracker] failed to read tracker.html: {e}");
            static_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "failed to read tracker.html",
            )
        }
    }
}

async fn serve_markers_html() -> impl IntoResponse {
    const CODES: [(u8, &str, u16); 4] = [
        (0, "Верх-Лево (TL)", 0x103f),
        (1, "Верх-Право (TR)", 0x11c7),
        (2, "Низ-Право (BR)", 0x11f8),
        (3, "Низ-Лево (BL)", 0x164b),
    ];
    let mut svgs = String::new();
    for (id, label, code) in CODES {
        let mut rects = String::from(r##"<rect x="0" y="0" width="8" height="8" fill="#ffffff"/><rect x="1" y="1" width="6" height="6" fill="#000000"/>"##);
        for r in 0..4 {
            for c in 0..4 {
                if ((code >> (15 - (r * 4 + c))) & 1) == 1 {
                    rects.push_str(&format!(
                        r##"<rect x="{}" y="{}" width="1" height="1" fill="#ffffff"/>"##,
                        c + 2,
                        r + 2
                    ));
                }
            }
        }
        svgs.push_str(&format!(
            r#"<div class="card"><div class="lbl">ID {id} · {label}</div><svg viewBox="0 0 8 8" shape-rendering="crispEdges">{rects}</svg></div>"#
        ));
    }
    let marker_size_cm = (MARKER_SIZE_M * 100.0).round() as i32;
    let marker_cx_cm = (MARKER_CX_M * 100.0).round() as i32;
    let marker_cy_cm = (MARKER_CY_M * 100.0).round() as i32;
    let html = format!(
        r#"<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Wall Portal — Метки</title><style>body{{margin:0;padding:24px;font-family:system-ui,sans-serif;background:#fff;color:#111}}.bar{{display:flex;justify-content:space-between;align-items:center;margin-bottom:16px}}.grid{{display:grid;grid-template-columns:repeat(2,minmax(160px,260px));gap:28px}}.card{{border:1px dashed #ccc;padding:12px;text-align:center}}.lbl{{font-size:13px;font-weight:600;margin-bottom:8px}}svg{{width:100%;height:auto;display:block}}button{{padding:8px 16px;font-size:14px;cursor:pointer}}@media print{{.bar{{display:none}}body{{padding:8mm}}}}</style></head><body><div class="bar"><div><b>Метки Wall Portal (ID 0–3)</b><div style="font-size:12px;color:#555">Распечатайте или включите метки на проекторе кнопкой [K]</div>
<div style="font-size:12px;color:#555;margin-top:4px">Разложите 4 метки так: центры на ±{marker_cx_cm} см по горизонтали и ±{marker_cy_cm} см по вертикали от центра окна, сторона метки {marker_size_cm} см. ID 0 — верх-лево, 1 — верх-право, 2 — низ-право, 3 — низ-лево (вид на стену). Старые распечатки с угловой раскладкой не подходят.</div></div><button onclick="window.print()">Печать</button></div><div class="grid">{svgs}</div></body></html>"#
    );
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (header::CACHE_CONTROL, "no-store"),
            (header::PRAGMA, "no-cache"),
        ],
        html,
    )
}

async fn serve_shared_css(State(state): State<Arc<ServerState>>) -> impl IntoResponse {
    match tokio::fs::read_to_string(state.web_dir.join("shared.css")).await {
        Ok(css) => (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, "text/css; charset=utf-8"),
                (header::CACHE_CONTROL, "no-store"),
                (header::PRAGMA, "no-cache"),
            ],
            css,
        )
            .into_response(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            static_error(StatusCode::NOT_FOUND, "shared.css not found")
        }
        Err(e) => {
            eprintln!("[tracker] failed to read shared.css: {e}");
            static_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "failed to read shared.css",
            )
        }
    }
}

struct WsConnGuard {
    conns: Arc<AtomicUsize>,
}

impl WsConnGuard {
    fn try_acquire(conns: Arc<AtomicUsize>, max: usize) -> Option<Self> {
        let mut current = conns.load(Ordering::Relaxed);
        loop {
            if current >= max {
                return None;
            }
            match conns.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(Self { conns }),
                Err(actual) => current = actual,
            }
        }
    }
}

impl Drop for WsConnGuard {
    fn drop(&mut self) {
        self.conns.fetch_sub(1, Ordering::AcqRel);
    }
}

struct TrackerPresenceGuard {
    state: Arc<ServerState>,
    diag: bool,
}

impl Drop for TrackerPresenceGuard {
    fn drop(&mut self) {
        let c = self
            .state
            .tracker_count
            .fetch_sub(1, Ordering::SeqCst)
            .saturating_sub(1);
        if let Err(TrySendError::Full(_)) =
            self.state.tx.try_send(TrackerEvent::TrackerCount(c))
        {
            if self.diag {
                eprintln!("[tracker] event queue full; dropped tracker count update");
            }
        }
    }
}

fn send_event_best_effort(
    tx: &Sender<TrackerEvent>,
    event: TrackerEvent,
    diag: bool,
    full_warned: &mut bool,
) -> bool {
    match tx.try_send(event) {
        Ok(()) => true,
        Err(TrySendError::Full(_)) => {
            if diag && !*full_warned {
                *full_warned = true;
                eprintln!("[tracker] event queue full; dropping tracker control event");
            }
            true
        }
        Err(TrySendError::Closed(_)) => false,
    }
}

/// Validate a phone-side mapping edit: 4 finite corners, clamp to [0, 1],
/// reject coincident corners and degenerate/self-intersecting quads via area.
fn validate_mapping_quad(points: &[[f32; 2]]) -> Option<Vec<[f32; 2]>> {
    if points.len() != 4
        || !points
            .iter()
            .all(|p| p[0].is_finite() && p[1].is_finite())
    {
        return None;
    }
    let clamped: Vec<[f32; 2]> = points
        .iter()
        .map(|p| [p[0].clamp(0.0, 1.0), p[1].clamp(0.0, 1.0)])
        .collect();
    for i in 0..4 {
        for j in (i + 1)..4 {
            let dx = (clamped[i][0] - clamped[j][0]) as f64;
            let dy = (clamped[i][1] - clamped[j][1]) as f64;
            if (dx * dx + dy * dy).sqrt() < 1e-3 {
                return None;
            }
        }
    }
    let mut twice_area = 0.0_f64;
    for i in 0..4 {
        let j = (i + 1) % 4;
        let x1 = clamped[i][0] as f64;
        let y1 = clamped[i][1] as f64;
        let x2 = clamped[j][0] as f64;
        let y2 = clamped[j][1] as f64;
        twice_area += x1 * y2 - x2 * y1;
    }
    let area = twice_area.abs() * 0.5;
    if area > 1e-4 {
        Some(clamped)
    } else {
        None
    }
}

async fn ws_handler(
    ws: WebSocketUpgrade,
    State(state): State<Arc<ServerState>>,
) -> Response {
    let Some(conn_guard) = WsConnGuard::try_acquire(state.ws_conns.clone(), MAX_WS_CONNECTIONS)
    else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            [
                (header::CONTENT_TYPE, "text/plain; charset=utf-8"),
                (header::CACHE_CONTROL, "no-store"),
                (header::PRAGMA, "no-cache"),
            ],
            "too many tracker connections",
        )
            .into_response();
    };
    ws.max_message_size(MAX_WS_MESSAGE_BYTES)
        .max_frame_size(MAX_WS_MESSAGE_BYTES)
        .on_upgrade(move |socket| async move {
            let _conn_guard = conn_guard;
            handle_ws(socket, state).await;
        })
        .into_response()
}

async fn handle_ws(socket: WebSocket, state: Arc<ServerState>) {
    let diag = std::env::var_os("WP_DIAG").is_some();
    let (mut sender, mut receiver) = socket.split();
    let mut tracker_guard: Option<TrackerPresenceGuard> = None;
    let mut full_warned = false;
    let mut pose_dropped: usize = 0;

    // Subscribe BEFORE reading the snapshot so no config update can slip
    // between the initial state and future updates.
    let mut config_rx = state.config_tx.subscribe();
    // Drop anything queued between subscribe and the snapshot read: the
    // snapshot below already contains it (draining before the read means
    // messages queued during the send are strictly newer and delivered after).
    while config_rx.try_recv().is_ok() {}
    let initial = {
        let st = state
            .config_state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        portal_config_json(&st)
    };
    if sender.send(Message::Text(initial)).await.is_err() {
        let _ = sender.close().await;
        return;
    }

    let config_state = state.config_state.clone();
    let idle = tokio::time::sleep(WS_IDLE_TIMEOUT);
    tokio::pin!(idle);
    let mut config_open = true;

    'ws: loop {
        if state.tx.is_closed() {
            break;
        }
        tokio::select! {
            _ = &mut idle => {
                // Phone reconnects automatically; close idle sockets.
                break;
            }
            cfg = config_rx.recv(), if config_open => {
                match cfg {
                    Ok(msg) => {
                        if sender.send(Message::Text(msg)).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => {
                        // Drain the stale backlog BEFORE reading the snapshot
                        // so the client never receives an older config after
                        // the fresh snapshot (tokio then continues from the
                        // oldest retained message).
                        while config_rx.try_recv().is_ok() {}
                        let json = {
                            let st = config_state
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            portal_config_json(&st)
                        };
                        if sender.send(Message::Text(json)).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Closed) => {
                        config_open = false;
                    }
                }
            }
            incoming = receiver.next() => {
                let Some(Ok(msg)) = incoming else {
                    break;
                };
                idle.as_mut().reset(tokio::time::Instant::now() + WS_IDLE_TIMEOUT);
                let txt = match msg {
                    Message::Text(txt) => txt,
                    Message::Close(_) => break,
                    // Ping/Pong and binary frames are ignored; tungstenite
                    // handles pong replies internally.
                    Message::Ping(_) | Message::Pong(_) | Message::Binary(_) => continue,
                };
                let parsed = match serde_json::from_str::<WsIncoming>(&txt) {
                    Ok(p) => p,
                    Err(e) => {
                        if diag {
                            eprintln!("[tracker] ignored ws message: {e}");
                        }
                        continue;
                    }
                };
                match parsed {
                    WsIncoming::Hello { role } => {
                        if role.as_deref() == Some("tracker") && tracker_guard.is_none() {
                            let c = state.tracker_count.fetch_add(1, Ordering::SeqCst) + 1;
                            tracker_guard = Some(TrackerPresenceGuard {
                                state: state.clone(),
                                diag,
                            });
                            if !send_event_best_effort(
                                &state.tx,
                                TrackerEvent::TrackerCount(c),
                                diag,
                                &mut full_warned,
                            ) {
                                break 'ws;
                            }
                        }
                    }
                    WsIncoming::Pose { x, y, z, source } => {
                        // Reject non-finite and physically absurd poses rather
                        // than letting bad data poison the eye smoothing.
                        let in_bounds = x.is_finite()
                            && y.is_finite()
                            && z.is_finite()
                            && (-5.0..=5.0).contains(&x)
                            && (-5.0..=5.0).contains(&y)
                            && (0.35..=10.0).contains(&z);
                        if !in_bounds {
                            if diag {
                                eprintln!("[tracker] dropped out-of-range pose ({x}, {y}, {z})");
                            }
                            continue;
                        }
                        let source = source
                            .map(|s| s.chars().take(MAX_SOURCE_CHARS).collect::<String>());
                        let event = TrackerEvent::Pose { x, y, z, source };
                        // Keep control-event headroom and bound stale pose
                        // replay after a stall, without dropping every second
                        // pose when the renderer briefly dips below camera fps.
                        let queued = state
                            .tx
                            .max_capacity()
                            .saturating_sub(state.tx.capacity());
                        if queued >= 32 {
                            pose_dropped += 1;
                            if diag && pose_dropped == 1 {
                                eprintln!("[tracker] event queue busy; dropping pose updates");
                            }
                            continue;
                        }
                        match state.tx.try_send(event) {
                            Ok(()) => {}
                            Err(TrySendError::Full(_)) => {
                                // Latest wins: drop pose updates when the app lags.
                                pose_dropped += 1;
                                if diag && pose_dropped == 1 {
                                    eprintln!("[tracker] event queue full; dropping pose updates (latest-wins)");
                                }
                            }
                            Err(TrySendError::Closed(_)) => break 'ws,
                        }
                    }
                    WsIncoming::Command { command } => {
                        if !send_event_best_effort(
                            &state.tx,
                            TrackerEvent::Command(command),
                            diag,
                            &mut full_warned,
                        ) {
                            break 'ws;
                        }
                    }
                    WsIncoming::Mapping { points } => {
                        if let Some(clamped) = validate_mapping_quad(&points) {
                            if !send_event_best_effort(
                                &state.tx,
                                TrackerEvent::Mapping(clamped),
                                diag,
                                &mut full_warned,
                            ) {
                                break 'ws;
                            }
                        } else if diag {
                            eprintln!("[tracker] rejected invalid mapping quad");
                        }
                    }
                    WsIncoming::Debug { markers } => {
                        let mut out = Vec::new();
                        for m in markers.into_iter().take(4) {
                            if m.id > 3 || m.corners.len() != 4 {
                                continue;
                            }
                            if !m.corners.iter().all(|p| p[0].is_finite() && p[1].is_finite()) {
                                continue;
                            }
                            let mut corners = [[0.0f32; 2]; 4];
                            for (dst, src) in corners.iter_mut().zip(m.corners.iter()) {
                                dst[0] = src[0].clamp(0.0, 1.0);
                                dst[1] = src[1].clamp(0.0, 1.0);
                            }
                            out.push(MarkerDebug { id: m.id, corners });
                        }
                        if !send_event_best_effort(
                            &state.tx,
                            TrackerEvent::DebugMarkers(out),
                            diag,
                            &mut full_warned,
                        ) {
                            break 'ws;
                        }
                    }
                }
            }
        }
    }

    // Decrement the presence count before awaiting the slow close handshake
    // so the UI sees the disconnect promptly.
    drop(tracker_guard);
    let _ = sender.close().await;
}
