//! Localhost transport for the native Android face tracker.
//!
//! The phone connects over `adb reverse tcp:3445 tcp:3445` and sends small
//! versioned binary frames. The latest status and latest usable measurement
//! have separate slots; a slow renderer never replays a pose backlog.

use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

pub const DEFAULT_PORT: u16 = 3445;
pub const PROTOCOL_VERSION: u8 = 1;

const MAGIC: &[u8; 4] = b"WPF1";
const HEADER_LEN: usize = 8;
const MAX_PAYLOAD_LEN: u16 = 60000;
const DEBUG_HEADER_LEN: usize = 20;
const PREVIEW_HEADER_LEN: usize = 16;
const MAX_DEBUG_POINTS: usize = 478;
const DEBUG_HISTORY_LEN: usize = 8;
const POSE_PAYLOAD_LEN: usize = 56;
pub const POSE_FRAME_LEN: usize = HEADER_LEN + POSE_PAYLOAD_LEN;
const PING_PAYLOAD_LEN: usize = 12;
const PONG_PAYLOAD_LEN: usize = 20;
const MAX_CONNECTIONS: usize = 4;
const READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(20);

pub const FLAG_FACE_VALID: u32 = 1 << 0;
pub const FLAG_CALIBRATED: u32 = 1 << 1;
/// Face was lost, but a body-pose fallback is active on the phone.
pub const FLAG_BODY_VALID: u32 = 1 << 2;
/// Pose Landmarker reported an anatomically valid head position.
pub const FLAG_BODY_HEAD_VALID: u32 = 1 << 3;
/// Face Landmarker produced a fresh measurement (not a held skeleton).
pub const FLAG_FACE_MEASURED: u32 = 1 << 4;
/// The position is a short-term prediction, not a measured face pose.
pub const FLAG_POSITION_PREDICTED: u32 = 1 << 5;
/// The position is held from the last valid face measurement.
pub const FLAG_POSITION_HELD: u32 = 1 << 6;
/// Debug frame carries a face mesh (478 points).
pub const DEBUG_FLAG_FACE: u32 = 1 << 0;
/// Debug frame carries a 33-point body pose skeleton.
pub const DEBUG_FLAG_BODY: u32 = 1 << 1;
/// Debug face mesh is a short visual hold, not a fresh measurement.
pub const DEBUG_FLAG_HELD: u32 = 1 << 2;
/// Body debug frame has a validated head position.
pub const DEBUG_FLAG_BODY_HEAD_VALID: u32 = 1 << 3;

const MSG_POSE: u8 = 1;
const MSG_PING: u8 = 2;
const MSG_PONG: u8 = 3;
const MSG_DEBUG: u8 = 4;
const MSG_PREVIEW: u8 = 5;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FrameKind {
    #[default]
    Pose,
    Ping,
    Pong,
    Debug,
    Preview,
}

impl FrameKind {
    fn from_u8(v: u8) -> Result<Self, ProtocolError> {
        match v {
            MSG_POSE => Ok(Self::Pose),
            MSG_PING => Ok(Self::Ping),
            MSG_PONG => Ok(Self::Pong),
            MSG_DEBUG => Ok(Self::Debug),
            MSG_PREVIEW => Ok(Self::Preview),
            other => Err(ProtocolError::UnknownType(other)),
        }
    }

    fn as_u8(self) -> u8 {
        match self {
            Self::Pose => MSG_POSE,
            Self::Ping => MSG_PING,
            Self::Pong => MSG_PONG,
            Self::Debug => MSG_DEBUG,
            Self::Preview => MSG_PREVIEW,
        }
    }

    fn payload_len(self) -> usize {
        match self {
            Self::Pose => POSE_PAYLOAD_LEN,
            Self::Ping => PING_PAYLOAD_LEN,
            Self::Pong => PONG_PAYLOAD_LEN,
            Self::Debug => DEBUG_HEADER_LEN,
            Self::Preview => PREVIEW_HEADER_LEN,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameHeader {
    pub kind: FrameKind,
    pub payload_len: u16,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FacePosePacket {
    pub sequence: u32,
    pub capture_ts_us: u64,
    pub send_ts_us: u64,
    pub flags: u32,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub inference_us: u32,
    pub camera_fps_x10: u16,
    pub inference_fps_x10: u16,
}

impl FacePosePacket {
    pub fn face_valid(&self) -> bool {
        self.flags & FLAG_FACE_VALID != 0
    }

    pub fn calibrated(&self) -> bool {
        self.flags & FLAG_CALIBRATED != 0
    }

    pub fn body_valid(&self) -> bool {
        self.flags & FLAG_BODY_VALID != 0
    }

    pub fn body_head_valid(&self) -> bool {
        self.flags & FLAG_BODY_HEAD_VALID != 0
    }

    pub fn face_measured(&self) -> bool {
        self.flags & FLAG_FACE_MEASURED != 0
    }

    pub fn position_predicted(&self) -> bool {
        self.flags & FLAG_POSITION_PREDICTED != 0
    }

    pub fn position_held(&self) -> bool {
        self.flags & FLAG_POSITION_HELD != 0
    }

    /// A pose can be applied only when the face was found, coordinates were
    /// calibrated and all values are finite and inside Wall Portal's physical
    /// eye bounds.
    pub fn pose_valid(&self) -> bool {
        self.pose_rejection().is_none()
    }

    pub fn pose_rejection(&self) -> Option<&'static str> {
        if self.position_held() {
            Some("held")
        } else if self.position_predicted() {
            Some("predicted")
        } else if !self.face_valid() {
            Some(if self.face_measured() {
                "android_geometry"
            } else {
                "no_face"
            })
        } else if !self.calibrated() {
            Some("uncalibrated")
        } else if ![self.x, self.y, self.z].iter().all(|v| v.is_finite()) {
            Some("nonfinite")
        } else if !(-5.0..=5.0).contains(&self.x)
            || !(-5.0..=5.0).contains(&self.y)
            || !(0.35..=10.0).contains(&self.z)
        {
            Some("outside_bounds")
        } else {
            None
        }
    }

    pub fn capture_to_send_ms(&self) -> Option<f32> {
        if self.send_ts_us >= self.capture_ts_us {
            let dt = self.send_ts_us - self.capture_ts_us;
            if dt <= 60_000_000 {
                return Some(dt as f32 / 1000.0);
            }
        }
        None
    }

    pub fn inference_ms(&self) -> f32 {
        self.inference_us as f32 / 1000.0
    }

    pub fn camera_fps(&self) -> f32 {
        self.camera_fps_x10 as f32 / 10.0
    }

    pub fn inference_fps(&self) -> f32 {
        self.inference_fps_x10 as f32 / 10.0
    }
}

/// 2D face-mesh points quantized to bytes (x,y pairs in the rotated camera image).
#[derive(Clone, Debug, PartialEq)]
pub struct FaceDebugPacket {
    pub sequence: u32,
    pub capture_ts_us: u64,
    pub flags: u32,
    pub count: u16,
    pub points: Vec<u8>,
}

/// Low-rate JPEG camera monitor for the laptop UI (never used for pose).
#[derive(Clone, Debug, PartialEq)]
pub struct FacePreviewPacket {
    pub sequence: u32,
    pub capture_ts_us: u64,
    pub width: u16,
    pub height: u16,
    pub jpeg: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum FaceFrame {
    Pose(FacePosePacket),
    Ping {
        sequence: u32,
        client_send_us: u64,
    },
    Pong {
        sequence: u32,
        client_send_us: u64,
        server_send_us: u64,
    },
    Debug(FaceDebugPacket),
    Preview(FacePreviewPacket),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProtocolError {
    BadMagic,
    UnsupportedVersion(u8),
    UnknownType(u8),
    PayloadTooLarge(u16),
    WrongPayloadLength {
        kind: FrameKind,
        expected: usize,
        actual: usize,
    },
}

impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic => write!(f, "bad frame magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported protocol version {v}"),
            Self::UnknownType(t) => write!(f, "unknown message type {t}"),
            Self::PayloadTooLarge(n) => write!(f, "payload too large: {n} bytes"),
            Self::WrongPayloadLength {
                kind,
                expected,
                actual,
            } => write!(
                f,
                "wrong payload length for {:?}: expected {expected}, got {actual}",
                kind
            ),
        }
    }
}

impl std::error::Error for ProtocolError {}

fn read_u16(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

fn read_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
    ])
}

fn read_u64(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

fn read_f32(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
    ])
}

pub fn decode_header(buf: &[u8; HEADER_LEN]) -> Result<FrameHeader, ProtocolError> {
    if &buf[0..4] != MAGIC {
        return Err(ProtocolError::BadMagic);
    }
    let version = buf[4];
    if version != PROTOCOL_VERSION {
        return Err(ProtocolError::UnsupportedVersion(version));
    }
    let kind = FrameKind::from_u8(buf[5])?;
    let payload_len = u16::from_le_bytes([buf[6], buf[7]]);
    if payload_len > MAX_PAYLOAD_LEN {
        return Err(ProtocolError::PayloadTooLarge(payload_len));
    }
    Ok(FrameHeader { kind, payload_len })
}

fn encode_header(kind: FrameKind, payload_len: u16) -> [u8; HEADER_LEN] {
    let mut out = [0u8; HEADER_LEN];
    out[0..4].copy_from_slice(MAGIC);
    out[4] = PROTOCOL_VERSION;
    out[5] = kind.as_u8();
    out[6..8].copy_from_slice(&payload_len.to_le_bytes());
    out
}

pub fn encode_pose(packet: &FacePosePacket) -> [u8; POSE_FRAME_LEN] {
    let mut out = [0u8; POSE_FRAME_LEN];
    out[..HEADER_LEN].copy_from_slice(&encode_header(FrameKind::Pose, POSE_PAYLOAD_LEN as u16));
    let p = &mut out[HEADER_LEN..];
    p[0..4].copy_from_slice(&packet.sequence.to_le_bytes());
    p[4..12].copy_from_slice(&packet.capture_ts_us.to_le_bytes());
    p[12..20].copy_from_slice(&packet.send_ts_us.to_le_bytes());
    p[20..24].copy_from_slice(&packet.flags.to_le_bytes());
    p[24..28].copy_from_slice(&packet.x.to_le_bytes());
    p[28..32].copy_from_slice(&packet.y.to_le_bytes());
    p[32..36].copy_from_slice(&packet.z.to_le_bytes());
    p[36..40].copy_from_slice(&packet.yaw.to_le_bytes());
    p[40..44].copy_from_slice(&packet.pitch.to_le_bytes());
    p[44..48].copy_from_slice(&packet.roll.to_le_bytes());
    p[48..52].copy_from_slice(&packet.inference_us.to_le_bytes());
    p[52..54].copy_from_slice(&packet.camera_fps_x10.to_le_bytes());
    p[54..56].copy_from_slice(&packet.inference_fps_x10.to_le_bytes());
    out
}

fn decode_pose_payload(payload: &[u8]) -> FacePosePacket {
    FacePosePacket {
        sequence: read_u32(payload, 0),
        capture_ts_us: read_u64(payload, 4),
        send_ts_us: read_u64(payload, 12),
        flags: read_u32(payload, 20),
        x: read_f32(payload, 24),
        y: read_f32(payload, 28),
        z: read_f32(payload, 32),
        yaw: read_f32(payload, 36),
        pitch: read_f32(payload, 40),
        roll: read_f32(payload, 44),
        inference_us: read_u32(payload, 48),
        camera_fps_x10: read_u16(payload, 52),
        inference_fps_x10: read_u16(payload, 54),
    }
}

pub fn encode_ping(sequence: u32, client_send_us: u64) -> [u8; HEADER_LEN + PING_PAYLOAD_LEN] {
    let mut out = [0u8; HEADER_LEN + PING_PAYLOAD_LEN];
    out[..HEADER_LEN].copy_from_slice(&encode_header(FrameKind::Ping, PING_PAYLOAD_LEN as u16));
    out[8..12].copy_from_slice(&sequence.to_le_bytes());
    out[12..20].copy_from_slice(&client_send_us.to_le_bytes());
    out
}

pub fn encode_pong(
    sequence: u32,
    client_send_us: u64,
    server_send_us: u64,
) -> [u8; HEADER_LEN + PONG_PAYLOAD_LEN] {
    let mut out = [0u8; HEADER_LEN + PONG_PAYLOAD_LEN];
    out[..HEADER_LEN].copy_from_slice(&encode_header(FrameKind::Pong, PONG_PAYLOAD_LEN as u16));
    out[8..12].copy_from_slice(&sequence.to_le_bytes());
    out[12..20].copy_from_slice(&client_send_us.to_le_bytes());
    out[20..28].copy_from_slice(&server_send_us.to_le_bytes());
    out
}

pub fn encode_debug(
    sequence: u32,
    capture_ts_us: u64,
    flags: u32,
    points: &[u8],
) -> Vec<u8> {
    let count = (points.len() / 2).min(MAX_DEBUG_POINTS);
    let payload_len = DEBUG_HEADER_LEN + count * 2;
    let mut out = Vec::with_capacity(HEADER_LEN + payload_len);
    out.extend_from_slice(&encode_header(FrameKind::Debug, payload_len as u16));
    out.extend_from_slice(&sequence.to_le_bytes());
    out.extend_from_slice(&capture_ts_us.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&(count as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&points[..count * 2]);
    out
}

pub fn decode_frame(kind: FrameKind, payload: &[u8]) -> Result<FaceFrame, ProtocolError> {
    let frame = match kind {
        FrameKind::Pose => {
            if payload.len() != POSE_PAYLOAD_LEN {
                return Err(ProtocolError::WrongPayloadLength {
                    kind,
                    expected: POSE_PAYLOAD_LEN,
                    actual: payload.len(),
                });
            }
            FaceFrame::Pose(decode_pose_payload(payload))
        }
        FrameKind::Ping => {
            if payload.len() != PING_PAYLOAD_LEN {
                return Err(ProtocolError::WrongPayloadLength {
                    kind,
                    expected: PING_PAYLOAD_LEN,
                    actual: payload.len(),
                });
            }
            FaceFrame::Ping {
                sequence: read_u32(payload, 0),
                client_send_us: read_u64(payload, 4),
            }
        }
        FrameKind::Pong => {
            if payload.len() != PONG_PAYLOAD_LEN {
                return Err(ProtocolError::WrongPayloadLength {
                    kind,
                    expected: PONG_PAYLOAD_LEN,
                    actual: payload.len(),
                });
            }
            FaceFrame::Pong {
                sequence: read_u32(payload, 0),
                client_send_us: read_u64(payload, 4),
                server_send_us: read_u64(payload, 12),
            }
        }
        FrameKind::Debug => {
            if payload.len() < DEBUG_HEADER_LEN {
                return Err(ProtocolError::WrongPayloadLength {
                    kind,
                    expected: DEBUG_HEADER_LEN,
                    actual: payload.len(),
                });
            }
            let count = read_u16(payload, 16) as usize;
            let expected = DEBUG_HEADER_LEN + count * 2;
            if count > MAX_DEBUG_POINTS || payload.len() != expected {
                return Err(ProtocolError::WrongPayloadLength {
                    kind,
                    expected,
                    actual: payload.len(),
                });
            }
            FaceFrame::Debug(FaceDebugPacket {
                sequence: read_u32(payload, 0),
                capture_ts_us: read_u64(payload, 4),
                flags: read_u32(payload, 12),
                count: count as u16,
                points: payload[DEBUG_HEADER_LEN..].to_vec(),
            })
        }
        FrameKind::Preview => {
            if payload.len() < PREVIEW_HEADER_LEN {
                return Err(ProtocolError::WrongPayloadLength {
                    kind,
                    expected: PREVIEW_HEADER_LEN,
                    actual: payload.len(),
                });
            }
            let width = read_u16(payload, 12);
            let height = read_u16(payload, 14);
            if width == 0 || height == 0 || width > 4096 || height > 4096 {
                return Err(ProtocolError::WrongPayloadLength {
                    kind,
                    expected: PREVIEW_HEADER_LEN,
                    actual: payload.len(),
                });
            }
            FaceFrame::Preview(FacePreviewPacket {
                sequence: read_u32(payload, 0),
                capture_ts_us: read_u64(payload, 4),
                width,
                height,
                jpeg: payload[PREVIEW_HEADER_LEN..].to_vec(),
            })
        }
    };
    Ok(frame)
}

#[derive(Clone, Copy, Debug)]
pub struct FacePoseSnapshot {
    pub packet: FacePosePacket,
    /// Monotonic instant when this Rust process parsed the frame.
    pub received_at: Instant,
}

impl FacePoseSnapshot {
    pub fn is_fresh_at(&self, now: Instant) -> bool {
        now.saturating_duration_since(self.received_at) <= Duration::from_millis(250)
    }
}

#[derive(Clone, Debug)]
pub struct FaceDebugSnapshot {
    pub packet: FaceDebugPacket,
    pub received_at: Instant,
}

#[derive(Clone, Debug)]
pub struct FacePreviewSnapshot {
    pub packet: FacePreviewPacket,
    pub received_at: Instant,
}

#[derive(Clone, Debug)]
pub struct FaceSnapshot {
    pub port: u16,
    pub connections: usize,
    pub connected: bool,
    /// Increments on every accepted connection, so the UI can reset sequence
    /// tracking after the Android app reconnects or restarts.
    pub session: u64,
    pub latest: Option<FacePoseSnapshot>,
    latest_valid: Option<FacePoseSnapshot>,
    /// Latest face-mesh skeleton, sent at ~12 Hz for the laptop debug overlay.
    pub debug: Option<FaceDebugSnapshot>,
    /// Recent debug packets so the preview can pick the skeleton captured at
    /// the same camera timestamp instead of drawing the newest one over an
    /// older JPEG.
    pub debug_history: Vec<FaceDebugSnapshot>,
    /// Latest low-rate JPEG monitor frame for the laptop overlay.
    pub preview: Option<FacePreviewSnapshot>,
    pub packets_received: u64,
    pub rejected: u64,
    pub duplicates: u64,
    pub listener_error: Option<String>,
}

impl FaceSnapshot {
    pub fn unconsumed_pose(&self, applied: Option<u32>, now: Instant) -> Option<FacePoseSnapshot> {
        self.latest_valid
            .filter(|p| applied != Some(p.packet.sequence) && p.is_fresh_at(now))
    }

    /// Debug overlay captured at the same timestamp as the displayed preview
    /// frame. If no preview is available, keep the latest overlay so the
    /// standalone debug monitor still works.
    pub fn matched_debug(&self) -> Option<&FaceDebugSnapshot> {
        let preview_ts = self.preview.as_ref().map(|p| p.packet.capture_ts_us);
        select_debug_for_capture(preview_ts, self.debug.as_ref(), &self.debug_history)
    }
}

fn select_debug_for_capture<'a>(
    preview_capture_ts_us: Option<u64>,
    latest: Option<&'a FaceDebugSnapshot>,
    history: &'a [FaceDebugSnapshot],
) -> Option<&'a FaceDebugSnapshot> {
    let Some(target) = preview_capture_ts_us else {
        return latest;
    };
    const MAX_SYNC_US: u64 = 65_000;
    let mut best: Option<(&FaceDebugSnapshot, u64)> = None;
    for item in history.iter().chain(latest.into_iter()) {
        let delta = item.packet.capture_ts_us.abs_diff(target);
        if delta <= MAX_SYNC_US && best.map_or(true, |(_, best_delta)| delta < best_delta) {
            best = Some((item, delta));
        }
    }
    best.map(|(item, _)| item)
}

#[derive(Default)]
struct FaceState {
    connections: usize,
    session: u64,
    active_connection: bool,
    latest: Option<FacePoseSnapshot>,
    latest_valid: Option<FacePoseSnapshot>,
    debug: Option<FaceDebugSnapshot>,
    debug_history: Vec<FaceDebugSnapshot>,
    preview: Option<FacePreviewSnapshot>,
    packets_received: u64,
    rejected: u64,
    duplicates: u64,
    listener_error: Option<String>,
}

impl FaceState {
    fn clear_samples(&mut self) {
        self.latest = None;
        self.latest_valid = None;
        self.debug = None;
        self.debug_history.clear();
        self.preview = None;
    }
}

struct FaceShared {
    port: u16,
    state: Mutex<FaceState>,
}

impl FaceShared {
    fn new(port: u16) -> Self {
        Self {
            port,
            state: Mutex::new(FaceState::default()),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, FaceState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn snapshot(&self) -> FaceSnapshot {
        let st = self.lock();
        FaceSnapshot {
            port: self.port,
            connections: st.connections,
            connected: st.active_connection,
            session: st.session,
            latest: st.latest,
            latest_valid: st.latest_valid,
            debug: st.debug.clone(),
            debug_history: st.debug_history.clone(),
            preview: st.preview.clone(),
            packets_received: st.packets_received,
            rejected: st.rejected,
            duplicates: st.duplicates,
            listener_error: st.listener_error.clone(),
        }
    }
}

pub struct AndroidFaceServer {
    shared: Arc<FaceShared>,
    port: u16,
}

impl AndroidFaceServer {
    pub fn spawn_default() -> Self {
        Self::spawn(DEFAULT_PORT)
    }

    /// Binds `127.0.0.1:<port>` synchronously (port 0 picks a free port) and
    /// starts a small background runtime.  Bind errors are returned through
    /// `FaceSnapshot::listener_error` instead of panicking the app.
    pub fn spawn(port: u16) -> Self {
        let std_listener = match std::net::TcpListener::bind(("127.0.0.1", port)) {
            Ok(l) => l,
            Err(e) => {
                let shared = Arc::new(FaceShared::new(port));
                shared.lock().listener_error =
                    Some(format!("не удалось открыть 127.0.0.1:{port}: {e}"));
                return Self { shared, port };
            }
        };
        let actual_port = std_listener
            .local_addr()
            .map(|a| a.port())
            .unwrap_or(port);
        if let Err(e) = std_listener.set_nonblocking(true) {
            let shared = Arc::new(FaceShared::new(actual_port));
            shared.lock().listener_error =
                Some(format!("не удалось настроить сокет 127.0.0.1:{actual_port}: {e}"));
            return Self {
                shared,
                port: actual_port,
            };
        }
        let shared = Arc::new(FaceShared::new(actual_port));
        let thread_shared = shared.clone();
        if let Err(e) = std::thread::Builder::new()
            .name("android-face".into())
            .spawn(move || run_server(std_listener, thread_shared))
        {
            shared.lock().listener_error = Some(format!("не удалось запустить поток трекинга: {e}"));
        }
        Self {
            shared,
            port: actual_port,
        }
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn snapshot(&self) -> FaceSnapshot {
        self.shared.snapshot()
    }
}

fn run_server(std_listener: std::net::TcpListener, shared: Arc<FaceShared>) {
    let rt = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            shared.lock().listener_error =
                Some(format!("не удалось создать runtime Android-трекера: {e}"));
            return;
        }
    };
    rt.block_on(async move {
        let listener = match TcpListener::from_std(std_listener) {
            Ok(l) => l,
            Err(e) => {
                shared.lock().listener_error =
                    Some(format!("не удалось принять TCP-listener: {e}"));
                return;
            }
        };
        loop {
            match listener.accept().await {
                Ok((stream, _peer)) => {
                    let session = {
                        let mut st = shared.lock();
                        if st.connections >= MAX_CONNECTIONS {
                            None
                        } else {
                            st.connections += 1;
                            st.session = st.session.wrapping_add(1);
                            st.active_connection = true;
                            st.clear_samples();
                            Some(st.session)
                        }
                    };
                    let Some(session) = session else {
                        drop(stream);
                        continue;
                    };
                    let conn_shared = shared.clone();
                    tokio::spawn(async move {
                        let _guard = ConnectionGuard {
                            shared: conn_shared.clone(),
                            session,
                        };
                        handle_connection(stream, conn_shared, session).await;
                    });
                }
                Err(e) => {
                    let mut st = shared.lock();
                    st.listener_error = Some(format!("TCP-listener остановлен: {e}"));
                    break;
                }
            }
        }
    });
}

struct ConnectionGuard {
    shared: Arc<FaceShared>,
    session: u64,
}

impl Drop for ConnectionGuard {
    fn drop(&mut self) {
        let mut st = self.shared.lock();
        st.connections = st.connections.saturating_sub(1);
        if st.session == self.session {
            st.active_connection = false;
            st.clear_samples();
        }
    }
}

async fn handle_connection(mut stream: TcpStream, shared: Arc<FaceShared>, session: u64) {
    if let Err(e) = stream.set_nodelay(true) {
        eprintln!("[android-face] set_nodelay failed: {e}");
    }
    let (mut reader, mut writer) = stream.into_split();
    let mut last_sequence: Option<u32> = None;
    let mut last_debug_sequence: Option<u32> = None;
    let mut last_preview_sequence: Option<u32> = None;
    let mut header = [0u8; HEADER_LEN];

    loop {
        let read = tokio::time::timeout(READ_TIMEOUT, reader.read_exact(&mut header)).await;
        match read {
            Ok(Ok(_)) => {}
            Ok(Err(_)) | Err(_) => break,
        }
        let header = match decode_header(&header) {
            Ok(h) => h,
            Err(e) => {
                shared.lock().rejected += 1;
                eprintln!("[android-face] protocol error: {e}");
                break;
            }
        };
        let payload_len = header.payload_len as usize;
        let expected = header.kind.payload_len();
        let length_ok = match header.kind {
            FrameKind::Debug => (DEBUG_HEADER_LEN..=MAX_PAYLOAD_LEN as usize).contains(&payload_len),
            FrameKind::Preview => (PREVIEW_HEADER_LEN..=MAX_PAYLOAD_LEN as usize).contains(&payload_len),
            _ => payload_len == expected,
        };
        if !length_ok {
            shared.lock().rejected += 1;
            eprintln!(
                "[android-face] protocol error: wrong payload length for {:?}: expected {expected}, got {payload_len}",
                header.kind
            );
            break;
        }
        let mut payload = vec![0u8; payload_len];
        match tokio::time::timeout(READ_TIMEOUT, reader.read_exact(&mut payload)).await {
            Ok(Ok(_)) => {}
            Ok(Err(_)) | Err(_) => break,
        }
        let frame = match decode_frame(header.kind, &payload) {
            Ok(f) => f,
            Err(e) => {
                shared.lock().rejected += 1;
                eprintln!("[android-face] protocol error: {e}");
                break;
            }
        };
        match frame {
            FaceFrame::Pose(packet) => {
                if let Some(prev) = last_sequence {
                    if packet.sequence <= prev {
                        shared.lock().duplicates += 1;
                        continue;
                    }
                }
                last_sequence = Some(packet.sequence);
                let received_at = Instant::now();
                let mut st = shared.lock();
                // A reconnect may overlap the old socket's final packets.
                if st.session != session {
                    continue;
                }
                st.packets_received += 1;
                let sample = FacePoseSnapshot { packet, received_at };
                st.latest = Some(sample);
                if packet.pose_valid() {
                    st.latest_valid = Some(sample);
                }
            }
            FaceFrame::Ping {
                sequence,
                client_send_us,
            } => {
                let server_send_us = unix_micros_now();
                let pong = encode_pong(sequence, client_send_us, server_send_us);
                if writer.write_all(&pong).await.is_err() {
                    break;
                }
            }
            FaceFrame::Pong { .. } => {
                // Reserved for phone-initiated RTT measurement; the pong
                // direction currently only goes server -> phone.
            }
            FaceFrame::Debug(packet) => {
                if let Some(prev) = last_debug_sequence {
                    if packet.sequence <= prev {
                        continue;
                    }
                }
                last_debug_sequence = Some(packet.sequence);
                let received_at = Instant::now();
                let mut st = shared.lock();
                if st.session != session {
                    continue;
                }
                let snapshot = FaceDebugSnapshot {
                    packet,
                    received_at,
                };
                st.debug = Some(snapshot.clone());
                st.debug_history.push(snapshot);
                if st.debug_history.len() > DEBUG_HISTORY_LEN {
                    let excess = st.debug_history.len() - DEBUG_HISTORY_LEN;
                    st.debug_history.drain(0..excess);
                }
            }
            FaceFrame::Preview(packet) => {
                if let Some(prev) = last_preview_sequence {
                    if packet.sequence <= prev {
                        continue;
                    }
                }
                last_preview_sequence = Some(packet.sequence);
                let received_at = Instant::now();
                let mut st = shared.lock();
                if st.session != session {
                    continue;
                }
                st.preview = Some(FacePreviewSnapshot {
                    packet,
                    received_at,
                });
            }
        }
    }
}

fn unix_micros_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_micros().min(u64::MAX as u128) as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::time::{Duration, Instant};

    fn sample_pose() -> FacePosePacket {
        FacePosePacket {
            sequence: 42,
            capture_ts_us: 1_000_000,
            send_ts_us: 1_003_500,
            flags: FLAG_FACE_VALID | FLAG_CALIBRATED,
            x: -0.125,
            y: 0.25,
            z: 1.75,
            yaw: 1.5,
            pitch: -2.5,
            roll: 3.25,
            inference_us: 12_345,
            camera_fps_x10: 600,
            inference_fps_x10: 587,
        }
    }

    #[test]
    fn pose_roundtrip_and_golden_layout() {
        let pose = sample_pose();
        let encoded = encode_pose(&pose);
        assert_eq!(&encoded[0..4], b"WPF1");
        assert_eq!(encoded[4], 1);
        assert_eq!(encoded[5], MSG_POSE);
        assert_eq!(u16::from_le_bytes([encoded[6], encoded[7]]), 56);
        assert_eq!(&encoded[8..12], &42u32.to_le_bytes());
        assert_eq!(&encoded[12..20], &1_000_000u64.to_le_bytes());
        assert_eq!(&encoded[20..28], &1_003_500u64.to_le_bytes());
        assert_eq!(&encoded[28..32], &3u32.to_le_bytes());
        assert_eq!(encoded.len(), POSE_FRAME_LEN);

        let header = decode_header(encoded[..8].try_into().unwrap()).unwrap();
        assert_eq!(header.kind, FrameKind::Pose);
        assert_eq!(decode_frame(header.kind, &encoded[8..]).unwrap(), FaceFrame::Pose(pose));
    }

    fn debug_at(capture_ts_us: u64) -> FaceDebugSnapshot {
        FaceDebugSnapshot {
            packet: FaceDebugPacket {
                sequence: 1,
                capture_ts_us,
                flags: DEBUG_FLAG_FACE,
                count: 0,
                points: Vec::new(),
            },
            received_at: Instant::now(),
        }
    }

    #[test]
    fn debug_overlay_is_matched_to_preview_capture_timestamp() {
        let older = debug_at(1_000_000);
        let newer = debug_at(1_100_000);
        let history = vec![older.clone(), newer.clone()];
        let matched = select_debug_for_capture(Some(1_040_000), Some(&newer), &history).unwrap();
        assert_eq!(matched.packet.capture_ts_us, 1_000_000);
        // Nearest is 100 ms away: refuse to draw an out-of-sync skeleton.
        assert!(select_debug_for_capture(Some(1_200_000), Some(&newer), &history).is_none());
        // Without a preview the standalone debug monitor still uses latest.
        assert_eq!(
            select_debug_for_capture(None, Some(&newer), &history).unwrap().packet.capture_ts_us,
            1_100_000
        );
    }

    #[test]
    fn pose_flags_distinguish_measured_body_head_and_held_position() {
        let mut pose = sample_pose();
        pose.flags = FLAG_FACE_MEASURED | FLAG_CALIBRATED;
        assert!(pose.face_measured());
        assert!(!pose.face_valid());
        assert!(!pose.body_valid());
        assert!(!pose.position_held());

        pose.flags = FLAG_CALIBRATED | FLAG_BODY_VALID | FLAG_BODY_HEAD_VALID | FLAG_POSITION_HELD;
        assert!(pose.body_valid());
        assert!(pose.body_head_valid());
        assert!(pose.position_held());
        assert!(!pose.position_predicted());
        assert!(!pose.pose_valid());
    }

    #[test]
    fn rejects_bad_magic_version_length_and_trailing_bytes() {
        let pose = encode_pose(&sample_pose());
        let mut bad = pose;
        bad[0] = b'X';
        assert_eq!(decode_header(bad[..8].try_into().unwrap()), Err(ProtocolError::BadMagic));

        let mut bad = pose;
        bad[4] = 2;
        assert_eq!(
            decode_header(bad[..8].try_into().unwrap()),
            Err(ProtocolError::UnsupportedVersion(2))
        );

        let mut bad = pose;
        bad[5] = 99;
        assert_eq!(
            decode_header(bad[..8].try_into().unwrap()),
            Err(ProtocolError::UnknownType(99))
        );

        let mut bad = pose;
        bad[6..8].copy_from_slice(&65000u16.to_le_bytes());
        assert_eq!(
            decode_header(bad[..8].try_into().unwrap()),
            Err(ProtocolError::PayloadTooLarge(65000))
        );

        assert!(matches!(
            decode_frame(FrameKind::Pose, &pose[8..63]),
            Err(ProtocolError::WrongPayloadLength { .. })
        ));
        assert!(matches!(
            decode_frame(FrameKind::Pose, &pose[8..]),
            Ok(FaceFrame::Pose(_))
        ));
    }

    #[test]
    fn pose_validation_requires_flags_finiteness_and_bounds() {
        let good = sample_pose();
        assert!(good.pose_valid());
        assert_eq!(good.capture_to_send_ms(), Some(3.5));
        assert_eq!(good.inference_ms(), 12.345);

        let mut lost = good;
        lost.flags = FLAG_CALIBRATED;
        assert_eq!(lost.pose_rejection(), Some("no_face"));
        lost.flags |= FLAG_FACE_MEASURED;
        assert_eq!(lost.pose_rejection(), Some("android_geometry"));
        lost.flags = good.flags | FLAG_POSITION_HELD;
        assert_eq!(lost.pose_rejection(), Some("held"));
        lost.flags = good.flags | FLAG_POSITION_PREDICTED;
        assert_eq!(lost.pose_rejection(), Some("predicted"));

        let mut uncalibrated = good;
        uncalibrated.flags = FLAG_FACE_VALID;
        assert_eq!(uncalibrated.pose_rejection(), Some("uncalibrated"));

        let mut nan = good;
        nan.z = f32::NAN;
        assert_eq!(nan.pose_rejection(), Some("nonfinite"));

        let mut far = good;
        far.z = 20.0;
        assert_eq!(far.pose_rejection(), Some("outside_bounds"));

        let mut bad_clock = good;
        bad_clock.send_ts_us = bad_clock.capture_ts_us - 1;
        assert_eq!(bad_clock.capture_to_send_ms(), None);
    }

    #[test]
    fn debug_face_mesh_roundtrip_and_length_validation() {
        let points: Vec<u8> = (0..956u32).map(|i| (i % 251) as u8).collect();
        let frame = encode_debug(9, 1_500_000, 1, &points);
        assert_eq!(u16::from_le_bytes([frame[6], frame[7]]) as usize, frame.len() - 8);
        let header = decode_header(frame[..8].try_into().unwrap()).unwrap();
        assert_eq!(header.kind, FrameKind::Debug);
        match decode_frame(header.kind, &frame[8..]).unwrap() {
            FaceFrame::Debug(d) => {
                assert_eq!(d.sequence, 9);
                assert_eq!(d.capture_ts_us, 1_500_000);
                assert_eq!(d.flags, 1);
                assert_eq!(d.count, 478);
                assert_eq!(d.points, points);
            }
            _ => panic!("expected debug frame"),
        }
        assert!(decode_frame(FrameKind::Debug, &frame[8..frame.len() - 1]).is_err());
        assert!(decode_frame(FrameKind::Debug, &[0u8; 19]).is_err());
    }

    #[test]
    fn ping_roundtrip_and_pong_layout() {
        let ping = encode_ping(7, 123_456);
        let header = decode_header(ping[..8].try_into().unwrap()).unwrap();
        assert_eq!(header.kind, FrameKind::Ping);
        assert_eq!(
            decode_frame(header.kind, &ping[8..]).unwrap(),
            FaceFrame::Ping {
                sequence: 7,
                client_send_us: 123_456
            }
        );
        let pong = encode_pong(7, 123_456, 999_000);
        let header = decode_header(pong[..8].try_into().unwrap()).unwrap();
        assert_eq!(header.kind, FrameKind::Pong);
        assert_eq!(
            decode_frame(header.kind, &pong[8..]).unwrap(),
            FaceFrame::Pong {
                sequence: 7,
                client_send_us: 123_456,
                server_send_us: 999_000
            }
        );
    }

    #[test]
    fn server_retains_valid_measurement_across_misses_and_clears_on_reconnect() {
        let server = AndroidFaceServer::spawn(0);
        assert!(server.port() > 0);
        let addr = format!("127.0.0.1:{}", server.port());

        let mut stream = std::net::TcpStream::connect(&addr).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();

        for seq in 1..=3u32 {
            let mut pose = sample_pose();
            pose.sequence = seq;
            pose.x = seq as f32 * 0.1;
            stream.write_all(&encode_pose(&pose)).unwrap();
        }
        // A duplicate/older sequence must not overwrite the latest pose.
        let mut old = sample_pose();
        old.sequence = 2;
        old.x = 4.0;
        stream.write_all(&encode_pose(&old)).unwrap();
        let miss = FacePosePacket {
            sequence: 4,
            flags: FLAG_CALIBRATED,
            ..sample_pose()
        };
        stream.write_all(&encode_pose(&miss)).unwrap();

        // Ping also puts a barrier after all previous packets on the socket.
        stream.write_all(&encode_ping(11, 555_000)).unwrap();
        let mut reply = [0u8; 28];
        stream.read_exact(&mut reply).unwrap();
        let h = decode_header(reply[..8].try_into().unwrap()).unwrap();
        assert_eq!(h.kind, FrameKind::Pong);
        match decode_frame(h.kind, &reply[8..]).unwrap() {
            FaceFrame::Pong {
                sequence,
                client_send_us,
                ..
            } => {
                assert_eq!(sequence, 11);
                assert_eq!(client_send_us, 555_000);
            }
            _ => panic!("expected pong"),
        }
        let snap = server.snapshot();
        assert_eq!(snap.latest.unwrap().packet, miss);
        assert_eq!(snap.duplicates, 1);
        assert!(snap.connected);
        let valid = snap.latest_valid.unwrap();
        assert_eq!(valid.packet.sequence, 3);
        assert_eq!(valid.packet.x, 0.3);
        assert!(snap.unconsumed_pose(None, valid.received_at).is_some());
        assert!(snap.unconsumed_pose(Some(3), valid.received_at).is_none());
        assert!(snap
            .unconsumed_pose(None, valid.received_at + Duration::from_millis(251))
            .is_none());

        // A reconnect while the old socket is still open must not mix sessions.
        let mut stream2 = std::net::TcpStream::connect(&addr).unwrap();
        stream2.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let pose = FacePosePacket { sequence: 1, ..miss };
        stream2.write_all(&encode_pose(&pose)).unwrap();
        stream2.write_all(&encode_ping(12, 0)).unwrap();
        stream2.read_exact(&mut reply).unwrap();
        let reconnected = server.snapshot();
        assert_ne!(reconnected.session, snap.session);
        assert_eq!(reconnected.latest.unwrap().packet, pose);
        assert!(reconnected.latest_valid.is_none());

        let late = FacePosePacket { sequence: 5, ..sample_pose() };
        stream.write_all(&encode_pose(&late)).unwrap();
        stream.write_all(&encode_ping(13, 0)).unwrap();
        stream.read_exact(&mut reply).unwrap();
        let after_late = server.snapshot();
        assert_eq!(after_late.latest.unwrap().packet, pose);
        assert!(after_late.latest_valid.is_none());

        drop(stream2);
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let snap = server.snapshot();
            if !snap.connected {
                assert!(snap.latest.is_none());
                assert!(snap.latest_valid.is_none());
                break;
            }
            assert!(Instant::now() < deadline, "disconnect was not observed");
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}
