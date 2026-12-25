use crate::kinect::{KinectConfig, KinectSnapshot, PreviewFrame};
use crate::mapper::Surface;
use serde::Deserialize;
use serde_json::json;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream, UdpSocket};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const REMOTE_HTML: &str = include_str!("../assets/web/remote.html");

pub struct WebShared {
    pub url: String,
    pub kinect: KinectSnapshot,
    pub kinect_config: KinectConfig,
    pub surfaces: Vec<Surface>,
    pub selected_idx: usize,
    pub portal_w: f32,
    pub portal_h: f32,
    pub smoothing: f32,
}

pub enum WebCommand {
    SetKinect(KinectConfig),
    SetCorners { index: usize, corners: [[f32; 2]; 4] },
    ResetCorners(usize),
    SelectSurface(usize),
    SetProjection {
        portal_w: f32,
        portal_h: f32,
        smoothing: f32,
    },
    ResetView,
}

pub struct WebServerInfo {
    pub error: Option<String>,
}

pub fn spawn(shared: Arc<Mutex<WebShared>>) -> (WebServerInfo, Receiver<WebCommand>) {
    let (tx, rx) = mpsc::channel();
    let preferred: u16 = std::env::var("WP_WEB_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8080);
    let listener = {
        let mut found = None;
        for port in preferred..preferred.saturating_add(10) {
            if let Ok(l) = TcpListener::bind(("0.0.0.0", port)) {
                found = Some((l, port));
                break;
            }
        }
        found
    };
    let Some((listener, port)) = listener else {
        return (
            WebServerInfo {
                error: Some("Не удалось открыть порт веб-пульта".into()),
            },
            rx,
        );
    };
    let initial_url = format!("http://{}:{}/", local_ip(), port);
    if let Ok(mut state) = shared.lock() {
        state.url = initial_url;
    }
    let shared_thread = Arc::clone(&shared);
    let thread_spawn = std::thread::Builder::new()
        .name("web-remote".into())
        .spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { continue };
                let shared = Arc::clone(&shared_thread);
                let tx = tx.clone();
                let _ = std::thread::Builder::new()
                    .name("web-http".into())
                    .spawn(move || handle_connection(stream, shared, tx));
            }
        });
    let error = thread_spawn.err().map(|e| e.to_string());
    if error.is_none() {
        let shared_url = Arc::clone(&shared);
        let _ = std::thread::Builder::new()
            .name("web-url".into())
            .spawn(move || loop {
                std::thread::sleep(Duration::from_secs(1));
                let url = format!("http://{}:{}/", local_ip(), port);
                if let Ok(mut state) = shared_url.lock() {
                    if state.url != url {
                        state.url = url;
                    }
                }
            });
    }
    (WebServerInfo { error }, rx)
}

fn local_ip() -> String {
    if let Ok(ip) = std::env::var("WP_WEB_HOST") {
        if !ip.is_empty() {
            return ip;
        }
    }
    if let Ok(sock) = UdpSocket::bind("0.0.0.0:0") {
        for target in ["192.168.1.1:80", "192.168.0.1:80", "10.0.0.1:80", "8.8.8.8:80"] {
            if sock.connect(target).is_ok() {
                if let Ok(addr) = sock.local_addr() {
                    let ip = addr.ip();
                    if !ip.is_loopback() && !ip.is_unspecified() {
                        return ip.to_string();
                    }
                }
            }
        }
    }
    #[cfg(target_os = "linux")]
    if let Ok(out) = std::process::Command::new("ip")
        .args(["-4", "-o", "addr", "show", "scope", "global"])
        .output()
    {
        if out.status.success() {
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                if let Some(pos) = line.find(" inet ") {
                    let rest = &line[pos + 6..];
                    if let Some(ip) = rest.split('/').next() {
                        if !ip.is_empty() && ip != "127.0.0.1" {
                            return ip.to_string();
                        }
                    }
                }
            }
        }
    }
    "127.0.0.1".into()
}

#[derive(Deserialize)]
struct CornersPayload {
    index: usize,
    corners: [[f32; 2]; 4],
}

#[derive(Deserialize)]
struct IndexPayload {
    index: usize,
}

#[derive(Deserialize)]
struct ProjectionPayload {
    portal_w: f32,
    portal_h: f32,
    smoothing: f32,
}

fn handle_connection(
    mut stream: TcpStream,
    shared: Arc<Mutex<WebShared>>,
    tx: Sender<WebCommand>,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    let Some((method, path, body)) = read_request(&mut stream) else {
        return;
    };
    let path_only = path.split('?').next().unwrap_or(&path);
    match (method.as_str(), path_only) {
        ("GET", "/") | ("GET", "/index.html") => {
            respond(&mut stream, "200 OK", "text/html; charset=utf-8", REMOTE_HTML.as_bytes());
        }
        ("GET", "/api/state") => {
            let payload = match shared.lock() {
                Ok(s) => state_json(&s),
                Err(_) => "{}".into(),
            };
            respond(&mut stream, "200 OK", "application/json", payload.as_bytes());
        }
        ("GET", "/api/preview") => {
            let want_rgb = path.contains("kind=rgb");
            let frame = shared.lock().ok().and_then(|s| {
                if want_rgb {
                    s.kinect.video_preview.clone()
                } else {
                    s.kinect.preview.clone()
                }
            });
            if let Some(frame) = frame {
                if let Some(jpeg) = encode_preview(&frame) {
                    respond(&mut stream, "200 OK", "image/jpeg", &jpeg);
                } else {
                    respond(&mut stream, "503 Service Unavailable", "text/plain", b"preview unavailable");
                }
            } else {
                respond(&mut stream, "204 No Content", "text/plain", b"");
            }
        }
        ("POST", "/api/kinect") => match serde_json::from_slice::<KinectConfig>(&body) {
            Ok(cfg) => {
                let _ = tx.send(WebCommand::SetKinect(cfg));
                respond(&mut stream, "200 OK", "application/json", br#"{"ok":true}"#);
            }
            Err(e) => {
                respond(&mut stream, "400 Bad Request", "text/plain", e.to_string().as_bytes());
            }
        },
        ("POST", "/api/surface/corners") => match serde_json::from_slice::<CornersPayload>(&body) {
            Ok(p) => {
                let _ = tx.send(WebCommand::SetCorners {
                    index: p.index,
                    corners: p.corners,
                });
                respond(&mut stream, "200 OK", "application/json", br#"{"ok":true}"#);
            }
            Err(e) => {
                respond(&mut stream, "400 Bad Request", "text/plain", e.to_string().as_bytes());
            }
        },
        ("POST", "/api/surface/select") => match serde_json::from_slice::<IndexPayload>(&body) {
            Ok(p) => {
                let _ = tx.send(WebCommand::SelectSurface(p.index));
                respond(&mut stream, "200 OK", "application/json", br#"{"ok":true}"#);
            }
            Err(e) => {
                respond(&mut stream, "400 Bad Request", "text/plain", e.to_string().as_bytes());
            }
        },
        ("POST", "/api/surface/reset") => match serde_json::from_slice::<IndexPayload>(&body) {
            Ok(p) => {
                let _ = tx.send(WebCommand::ResetCorners(p.index));
                respond(&mut stream, "200 OK", "application/json", br#"{"ok":true}"#);
            }
            Err(e) => {
                respond(&mut stream, "400 Bad Request", "text/plain", e.to_string().as_bytes());
            }
        },
        ("POST", "/api/projection") => match serde_json::from_slice::<ProjectionPayload>(&body) {
            Ok(p) => {
                let _ = tx.send(WebCommand::SetProjection {
                    portal_w: p.portal_w,
                    portal_h: p.portal_h,
                    smoothing: p.smoothing,
                });
                respond(&mut stream, "200 OK", "application/json", br#"{"ok":true}"#);
            }
            Err(e) => {
                respond(&mut stream, "400 Bad Request", "text/plain", e.to_string().as_bytes());
            }
        },
        ("POST", "/api/view/reset") => {
            let _ = tx.send(WebCommand::ResetView);
            respond(&mut stream, "200 OK", "application/json", br#"{"ok":true}"#);
        }
        _ => {
            respond(&mut stream, "404 Not Found", "text/plain", b"not found");
        }
    }
}

fn state_json(s: &WebShared) -> String {
    let k = &s.kinect;
    let head = k.head.map(|h| {
        json!({
            "eye": [h.eye.x, h.eye.y, h.eye.z],
            "head_box": h.head_box,
            "depth_m": h.depth_m,
            "pixels": h.pixels,
        })
    });
    let value = json!({
        "kinect": s.kinect_config,
        "kinect_status": {
            "connected": k.connected,
            "error": k.error,
            "fps": k.fps,
            "video_fps": k.video_fps,
            "frames": k.frames,
            "video_frames": k.video_frames,
            "motor_available": k.motor_available,
            "tilt_deg": k.tilt_deg,
            "accel": k.accel,
            "head": head,
            "preview_seq": k.preview_seq,
            "video_seq": k.video_seq,
        },
        "surfaces": s.surfaces,
        "selected_idx": s.selected_idx,
        "portal_w": s.portal_w,
        "portal_h": s.portal_h,
        "smoothing": s.smoothing,
        "url": s.url,
    });
    serde_json::to_string(&value).unwrap_or_else(|_| "{}".into())
}

fn encode_preview(frame: &PreviewFrame) -> Option<Vec<u8>> {
    let img = image::RgbaImage::from_raw(
        frame.width as u32,
        frame.height as u32,
        frame.rgba.clone(),
    )?;
    let rgb = image::DynamicImage::ImageRgba8(img).to_rgb8();
    let mut out = Vec::new();
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 80);
    enc.encode(rgb.as_raw(), rgb.width(), rgb.height(), image::ExtendedColorType::Rgb8)
        .ok()?;
    Some(out)
}

fn read_request(stream: &mut TcpStream) -> Option<(String, String, Vec<u8>)> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end;
    loop {
        let n = stream.read(&mut tmp).ok()?;
        if n == 0 {
            if buf.is_empty() {
                return None;
            }
            header_end = find_subslice(&buf, b"\r\n\r\n")?;
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            header_end = pos;
            break;
        }
        if buf.len() > 16384 {
            return None;
        }
    }
    let header = String::from_utf8_lossy(&buf[..header_end]);
    let mut lines = header.lines();
    let first = lines.next()?;
    let mut parts = first.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();
    let mut content_length = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }
    if content_length > 131072 {
        return None;
    }
    let body_start = header_end + 4;
    while buf.len() < body_start + content_length {
        let n = stream.read(&mut tmp).ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    let body_end = (body_start + content_length).min(buf.len());
    let body = buf[body_start..body_end].to_vec();
    Some((method, path, body))
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn respond(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_preview_as_jpeg() {
        let frame = PreviewFrame {
            width: 2,
            height: 2,
            rgba: vec![255; 2 * 2 * 4],
        };
        let jpeg = encode_preview(&frame).expect("jpeg");
        assert!(jpeg.starts_with(&[0xff, 0xd8]), "not a jpeg");
    }
}
