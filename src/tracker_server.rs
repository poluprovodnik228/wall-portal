use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        State,
    },
    http::{header, StatusCode},
    response::IntoResponse,
    routing::get,
    Router,
};
use axum_server::tls_rustls::RustlsConfig;
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};
use tokio::sync::{broadcast, mpsc::UnboundedSender};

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
    tx: UnboundedSender<TrackerEvent>,
    tracker_count: AtomicUsize,
    config_state: Arc<Mutex<ConfigState>>,
    config_tx: broadcast::Sender<String>,
}

pub struct TrackerServerInfo {
    pub url: String,
    pub qr_modules: Vec<Vec<bool>>,
    config_state: Arc<Mutex<ConfigState>>,
    config_tx: broadcast::Sender<String>,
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
            let mut st = self.config_state.lock().unwrap();
            st.portal_w = w;
            st.portal_h = h;
            portal_config_json(&st)
        };
        let _ = self.config_tx.send(json);
    }

    pub fn set_surface(&self, idx: usize, count: usize, points: Vec<[f32; 2]>) {
        let json = {
            let mut st = self.config_state.lock().unwrap();
            st.surface_idx = idx;
            st.surface_count = count;
            st.surface_points = points;
            portal_config_json(&st)
        };
        let _ = self.config_tx.send(json);
    }
}

pub fn build_qr_modules(url: &str) -> Vec<Vec<bool>> {
    let Ok(code) = qrcode::QrCode::new(url.as_bytes()) else {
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

/// Reuse a previously generated certificate (stored outside the repo) as long as
/// the LAN IP has not changed, so the phone only has to trust it once.
fn load_or_generate_cert(lan_ip: &str, san: Vec<String>) -> (Vec<u8>, Vec<u8>) {
    let dir = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join(".wall-portal");
    let _ = std::fs::create_dir_all(&dir);
    let cert_path = dir.join("tracker-cert.pem");
    let key_path = dir.join("tracker-key.pem");
    let ip_path = dir.join("tracker-ip.txt");

    let same_ip = std::fs::read_to_string(&ip_path)
        .map(|s| s.trim() == lan_ip)
        .unwrap_or(false);
    if same_ip {
        if let (Ok(cert), Ok(key)) = (std::fs::read(&cert_path), std::fs::read(&key_path)) {
            if !cert.is_empty() && !key.is_empty() {
                return (cert, key);
            }
        }
    }

    let cert = rcgen::generate_simple_self_signed(san).expect("generate self-signed cert");
    let cert_pem = cert.cert.pem().into_bytes();
    let key_pem = cert.key_pair.serialize_pem().into_bytes();
    let _ = std::fs::write(&cert_path, &cert_pem);
    let _ = std::fs::write(&key_path, &key_pem);
    let _ = std::fs::write(&ip_path, lan_ip);
    (cert_pem, key_pem)
}

pub fn spawn_tracker_server(
    web_dir: PathBuf,
    tx: UnboundedSender<TrackerEvent>,
    portal_w: f32,
    portal_h: f32,
) -> TrackerServerInfo {
    let lan_ip = local_ip_address::local_ip()
        .map(|ip| ip.to_string())
        .unwrap_or_else(|_| "127.0.0.1".to_string());

    let port = if std::net::TcpListener::bind(("0.0.0.0", 3443)).is_ok() {
        3443
    } else {
        3444
    };
    let url = format!("https://{lan_ip}:{port}/tracker");
    let qr_modules = build_qr_modules(&url);
    let config_state = Arc::new(Mutex::new(ConfigState {
        portal_w,
        portal_h,
        ..Default::default()
    }));
    let (config_tx, _) = broadcast::channel::<String>(16);

    let san = vec![
        "localhost".to_string(),
        "127.0.0.1".to_string(),
        lan_ip.clone(),
    ];
    let (cert_pem, key_pem) = load_or_generate_cert(&lan_ip, san);

    let server_state_cfg = config_state.clone();
    let server_config_tx = config_tx.clone();
    std::thread::spawn(move || {
        #[allow(deprecated)]
        let _ = rustls::crypto::ring::default_provider().install_default();
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("tokio runtime");

        rt.block_on(async move {
            let tls_config = RustlsConfig::from_pem(cert_pem, key_pem)
                .await
                .expect("rustls config");

            let state = Arc::new(ServerState {
                web_dir,
                tx,
                tracker_count: AtomicUsize::new(0),
                config_state: server_state_cfg,
                config_tx: server_config_tx,
            });

            let app = Router::new()
                .route("/tracker", get(serve_tracker_html))
                .route("/markers", get(serve_markers_html))
                .route("/shared.css", get(serve_shared_css))
                .route("/ws", get(ws_handler))
                .with_state(state);

            let addr = SocketAddr::from(([0, 0, 0, 0], port));
            let _ = axum_server::bind_rustls(addr, tls_config)
                .serve(app.into_make_service())
                .await;
        });
    });

    TrackerServerInfo {
        url,
        qr_modules,
        config_state,
        config_tx,
    }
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
        Err(_) => (StatusCode::NOT_FOUND, "tracker.html not found").into_response(),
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
    let html = format!(
        r#"<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Wall Portal — Метки</title><style>body{{margin:0;padding:24px;font-family:system-ui,sans-serif;background:#fff;color:#111}}.bar{{display:flex;justify-content:space-between;align-items:center;margin-bottom:16px}}.grid{{display:grid;grid-template-columns:repeat(2,minmax(160px,260px));gap:28px}}.card{{border:1px dashed #ccc;padding:12px;text-align:center}}.lbl{{font-size:13px;font-weight:600;margin-bottom:8px}}svg{{width:100%;height:auto;display:block}}button{{padding:8px 16px;font-size:14px;cursor:pointer}}@media print{{.bar{{display:none}}body{{padding:8mm}}}}</style></head><body><div class="bar"><div><b>Метки Wall Portal (ID 0–3)</b><div style="font-size:12px;color:#555">Распечатайте или включите метки на проекторе кнопкой [K]</div>
<div style="font-size:12px;color:#555;margin-top:4px">Разложите 4 метки так: центры на ±67 см по горизонтали и ±32 см по вертикали от центра окна, сторона метки 21 см. ID 0 — верх-лево, 1 — верх-право, 2 — низ-право, 3 — низ-лево (вид на стену). Старые распечатки с угловой раскладкой не подходят.</div></div><button onclick="window.print()">Печать</button></div><div class="grid">{svgs}</div></body></html>"#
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
        Err(_) => (StatusCode::NOT_FOUND, "shared.css not found").into_response(),
    }
}

async fn ws_handler(
    ws: WebSocketUpgrade,
    State(state): State<Arc<ServerState>>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_ws(socket, state))
}

async fn handle_ws(socket: WebSocket, state: Arc<ServerState>) {
    let (mut sender, mut receiver) = socket.split();
    let mut is_tracker = false;

    // Push the current portal geometry right away, then forward future updates.
    let initial = state
        .config_state
        .lock()
        .map(|st| portal_config_json(&st))
        .unwrap_or_else(|_| portal_config_json(&ConfigState::default()));
    let _ = sender.send(Message::Text(initial)).await;
    let mut config_rx = state.config_tx.subscribe();
    let config_task = tokio::spawn(async move {
        loop {
            match config_rx.recv().await {
                Ok(msg) => {
                    if sender.send(Message::Text(msg)).await.is_err() {
                        break;
                    }
                }
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => break,
            }
        }
    });

    while let Some(Ok(msg)) = receiver.next().await {
        let Message::Text(txt) = msg else {
            continue;
        };
        let parsed = match serde_json::from_str::<WsIncoming>(&txt) {
            Ok(p) => p,
            Err(e) => {
                if std::env::var_os("WP_DIAG").is_some() {
                    eprintln!("[tracker] ignored ws message: {e}");
                }
                continue;
            }
        };
        match parsed {
            WsIncoming::Hello { role } => {
                if role.as_deref() == Some("tracker") && !is_tracker {
                    is_tracker = true;
                    let c = state.tracker_count.fetch_add(1, Ordering::SeqCst) + 1;
                    let _ = state.tx.send(TrackerEvent::TrackerCount(c));
                }
            }
            WsIncoming::Pose { x, y, z, source } => {
                // NaN/Infinity would poison the eye smoothing; serde also maps
                // JSON null to a parse error, so drop anything non-finite.
                if x.is_finite() && y.is_finite() && z.is_finite() {
                    let _ = state.tx.send(TrackerEvent::Pose { x, y, z, source });
                } else if std::env::var_os("WP_DIAG").is_some() {
                    eprintln!("[tracker] dropped non-finite pose ({x}, {y}, {z})");
                }
            }
            WsIncoming::Command { command } => {
                let _ = state.tx.send(TrackerEvent::Command(command));
            }
            WsIncoming::Mapping { points } => {
                if points.len() == 4
                    && points
                        .iter()
                        .all(|p| p[0].is_finite() && p[1].is_finite())
                {
                    let clamped: Vec<[f32; 2]> = points
                        .iter()
                        .map(|p| [p[0].clamp(0.0, 1.0), p[1].clamp(0.0, 1.0)])
                        .collect();
                    let _ = state.tx.send(TrackerEvent::Mapping(clamped));
                }
            }
        }
    }

    config_task.abort();
    if is_tracker {
        let c = state
            .tracker_count
            .fetch_sub(1, Ordering::SeqCst)
            .saturating_sub(1);
        let _ = state.tx.send(TrackerEvent::TrackerCount(c));
    }
}
