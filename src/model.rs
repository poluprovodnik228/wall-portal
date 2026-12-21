//! Lightweight GLB (glTF 2.0 binary) loader for static models plus spatial
//! chunking for frustum culling and CPU ray picking.
//!
//! Tailored to the project's Minecraft Village asset: triangle meshes with
//! POSITION/NORMAL/TEXCOORD_0 (float), 8/16/32-bit indices, one base-color
//! texture and static node transforms. Uses only serde_json, glam and image.

use glam::{Mat4, Quat, Vec3};
use serde_json::Value;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

/// Compact 24-byte vertex: f32 position, snorm8 normal, f32 UV.
/// (Position/UV stay f32: snorm16/unorm16 vertex formats rendered nothing on
/// the Intel Metal driver, while u16 indices + chunk vertex compaction work.)
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ModelVertex {
    pub position: [f32; 3],
    /// Normalized normal in i8 xyz, w unused.
    pub normal: [i8; 4],
    pub uv: [f32; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct ModelChunk {
    /// Range in the chunk-local u16 index buffer.
    pub index_start: u32,
    pub index_count: u32,
    /// Base vertex added to local indices (draw_indexed base_vertex / picking).
    pub vertex_start: u32,
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
}

pub struct ModelAssets {
    /// Chunk-ordered 16-byte vertices (first-use order inside each chunk).
    pub vertices: Vec<ModelVertex>,
    /// Chunk-local u16 indices (values relative to `ModelChunk::vertex_start`).
    pub indices: Vec<u16>,
    pub chunks: Vec<ModelChunk>,
    /// Chunk-ordered f32 positions for CPU ray picking (same order as `vertices`).
    pub positions: Vec<[f32; 3]>,
    pub texture_size: u32,
    pub texture_rgba: Vec<u8>,
}

/// Finds the village GLB: `WP_VILLAGE_MODEL`, `assets/models/*.glb`, or the
/// downloaded Sketchfab file in `$HOME/Downloads`.
pub fn find_village_model(assets_dir: &Path) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("WP_VILLAGE_MODEL") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let models_dir = assets_dir.join("models");
    for name in [
        "village.glb",
        "minecraft_village.glb",
        "minecraft_village__aldea_de_minecraft.glb",
    ] {
        let p = models_dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(rd) = fs::read_dir(&models_dir) {
        let mut cands: Vec<PathBuf> = rd
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case("glb"))
                    .unwrap_or(false)
            })
            .collect();
        cands.sort();
        if let Some(p) = cands.into_iter().next() {
            return Some(p);
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        let downloads = PathBuf::from(home).join("Downloads");
        let exact = downloads.join("minecraft_village__aldea_de_minecraft.glb");
        if exact.is_file() {
            return Some(exact);
        }
        if let Ok(rd) = fs::read_dir(&downloads) {
            let mut cands: Vec<PathBuf> = rd
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.extension()
                        .and_then(|e| e.to_str())
                        .map(|e| e.eq_ignore_ascii_case("glb"))
                        .unwrap_or(false)
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .map(|n| n.to_lowercase().contains("village"))
                            .unwrap_or(false)
                })
                .collect();
            cands.sort();
            if let Some(p) = cands.into_iter().next() {
                return Some(p);
            }
        }
    }
    None
}

fn f32_at(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
    ])
}

fn component_size(component_type: u64) -> usize {
    match component_type {
        5120 | 5121 => 1,
        5122 | 5123 => 2,
        5125 | 5126 => 4,
        _ => 4,
    }
}

fn type_components(type_name: &str) -> usize {
    match type_name {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        "MAT2" => 4,
        "MAT3" => 9,
        "MAT4" => 16,
        _ => 1,
    }
}

struct AccessorView<'a> {
    bytes: &'a [u8],
    count: usize,
    stride: usize,
    component_type: u64,
    components: usize,
}

const MAX_ACCESSOR_COUNT: usize = 100_000_000;

fn accessor_view<'a>(
    json: &Value,
    bin: &'a [u8],
    accessor_idx: usize,
) -> Result<AccessorView<'a>, String> {
    let acc = json["accessors"]
        .get(accessor_idx)
        .ok_or_else(|| format!("accessor {accessor_idx} missing"))?;
    if acc.get("sparse").map(|v| !v.is_null()).unwrap_or(false) {
        return Err(format!("accessor {accessor_idx} uses unsupported sparse storage"));
    }
    let count_u64 = acc["count"].as_u64().unwrap_or(0);
    if count_u64 > MAX_ACCESSOR_COUNT as u64 {
        return Err(format!(
            "accessor {accessor_idx} count {count_u64} exceeds cap {MAX_ACCESSOR_COUNT}"
        ));
    }
    let count = usize::try_from(count_u64)
        .map_err(|_| format!("accessor {accessor_idx} count does not fit usize"))?;
    let component_type = acc["componentType"].as_u64().unwrap_or(5126);
    let components = type_components(acc["type"].as_str().unwrap_or("SCALAR"));
    let bv_idx_u64 = acc["bufferView"]
        .as_u64()
        .ok_or_else(|| format!("accessor {accessor_idx} has no bufferView"))?;
    let bv_idx = usize::try_from(bv_idx_u64)
        .map_err(|_| format!("accessor {accessor_idx} bufferView index too large"))?;
    let bv = json["bufferViews"]
        .get(bv_idx)
        .ok_or_else(|| format!("bufferView {bv_idx} missing"))?;
    let acc_off = usize::try_from(acc["byteOffset"].as_u64().unwrap_or(0))
        .map_err(|_| "accessor byteOffset too large".to_string())?;
    let bv_off = usize::try_from(bv["byteOffset"].as_u64().unwrap_or(0))
        .map_err(|_| "bufferView byteOffset too large".to_string())?;
    let bv_len = usize::try_from(
        bv["byteLength"]
            .as_u64()
            .ok_or_else(|| format!("bufferView {bv_idx} missing byteLength"))?,
    )
    .map_err(|_| format!("bufferView {bv_idx} byteLength too large"))?;
    let elem_size = component_size(component_type)
        .checked_mul(components)
        .ok_or_else(|| format!("accessor {accessor_idx} element size overflow"))?;
    let stride = match bv["byteStride"].as_u64() {
        Some(v) => {
            let v = usize::try_from(v).map_err(|_| "byteStride too large".to_string())?;
            if v >= elem_size && v > 0 {
                v
            } else {
                elem_size
            }
        }
        None => elem_size,
    };
    if stride == 0 {
        return Err(format!("accessor {accessor_idx} has zero stride"));
    }
    let needed = if count == 0 {
        0
    } else {
        (count - 1)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(elem_size))
            .ok_or_else(|| format!("accessor {accessor_idx} byte size overflow"))?
    };
    let rel_end = acc_off
        .checked_add(needed)
        .ok_or_else(|| format!("accessor {accessor_idx} offset overflow"))?;
    if rel_end > bv_len {
        return Err(format!(
            "accessor {accessor_idx} exceeds bufferView byteLength"
        ));
    }
    let buf_idx_u64 = bv["buffer"].as_u64().unwrap_or(0);
    let buf_idx = usize::try_from(buf_idx_u64)
        .map_err(|_| format!("bufferView {bv_idx} buffer index too large"))?;
    let buf = json["buffers"]
        .get(buf_idx)
        .ok_or_else(|| format!("buffer {buf_idx} missing"))?;
    let buf_len = usize::try_from(
        buf["byteLength"]
            .as_u64()
            .ok_or_else(|| format!("buffer {buf_idx} missing byteLength"))?,
    )
    .map_err(|_| format!("buffer {buf_idx} byteLength too large"))?;
    let bv_end = bv_off
        .checked_add(bv_len)
        .ok_or_else(|| format!("bufferView {bv_idx} range overflow"))?;
    if bv_end > buf_len {
        return Err(format!(
            "bufferView {bv_idx} exceeds buffer {buf_idx} byteLength"
        ));
    }
    let start = bv_off
        .checked_add(acc_off)
        .ok_or_else(|| "accessor offset overflow".to_string())?;
    let end = start
        .checked_add(needed)
        .ok_or_else(|| format!("accessor {accessor_idx} out of bounds"))?;
    if end > bin.len() || end > buf_len {
        return Err(format!("accessor {accessor_idx} out of bounds"));
    }
    Ok(AccessorView {
        bytes: &bin[start..end],
        count,
        stride,
        component_type,
        components,
    })
}

impl AccessorView<'_> {
    /// Returns the bytes for row `i`, or `None` if the row is out of bounds.
    fn row(&self, i: usize) -> Option<&[u8]> {
        let len = self.components.checked_mul(component_size(self.component_type))?;
        let off = i.checked_mul(self.stride)?;
        let end = off.checked_add(len)?;
        self.bytes.get(off..end)
    }

    fn vec3_f32(&self) -> Result<Vec<Vec3>, String> {
        if self.component_type != 5126 || self.components < 3 {
            return Err("expected float VEC3".into());
        }
        let mut out = Vec::with_capacity(self.count);
        for i in 0..self.count {
            let r = self
                .row(i)
                .ok_or_else(|| "accessor row out of bounds".to_string())?;
            if r.len() < 12 {
                return Err("accessor VEC3 row too short".into());
            }
            out.push(Vec3::new(f32_at(r, 0), f32_at(r, 4), f32_at(r, 8)));
        }
        Ok(out)
    }

    fn vec2_f32(&self) -> Result<Vec<[f32; 2]>, String> {
        if self.component_type != 5126 || self.components < 2 {
            return Err("expected float VEC2".into());
        }
        let mut out = Vec::with_capacity(self.count);
        for i in 0..self.count {
            let r = self
                .row(i)
                .ok_or_else(|| "accessor row out of bounds".to_string())?;
            if r.len() < 8 {
                return Err("accessor VEC2 row too short".into());
            }
            out.push([f32_at(r, 0), f32_at(r, 4)]);
        }
        Ok(out)
    }

    fn indices(&self) -> Result<Vec<u32>, String> {
        if self.components != 1 {
            return Err("expected SCALAR indices".into());
        }
        let mut out = Vec::with_capacity(self.count);
        for i in 0..self.count {
            let r = self
                .row(i)
                .ok_or_else(|| "accessor row out of bounds".to_string())?;
            let v = match self.component_type {
                5125 => {
                    let b = r.get(0..4).ok_or("index row too short")?;
                    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
                }
                5123 => {
                    let b = r.get(0..2).ok_or("index row too short")?;
                    u16::from_le_bytes([b[0], b[1]]) as u32
                }
                5121 => {
                    let b = r.get(0).ok_or("index row too short")?;
                    *b as u32
                }
                _ => return Err("unsupported index component type".into()),
            };
            out.push(v);
        }
        Ok(out)
    }
}

struct Glb {
    json: Value,
    bin: Vec<u8>,
}

fn parse_glb(path: &Path) -> Result<Glb, String> {
    let data = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if data.len() < 20 || &data[0..4] != b"glTF" {
        return Err("not a binary glTF (GLB) file".into());
    }
    let version = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
    if version != 2 {
        return Err(format!("unsupported glTF version {version}"));
    }
    let mut off = 12usize;
    let mut json: Option<Value> = None;
    let mut bin: Vec<u8> = Vec::new();
    while off + 8 <= data.len() {
        let len = u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
            as usize;
        let kind = &data[off + 4..off + 8];
        let start = off + 8;
        let end = start.saturating_add(len).min(data.len());
        if kind == b"JSON" {
            let v: Value = serde_json::from_slice(&data[start..end])
                .map_err(|e| format!("glTF JSON: {e}"))?;
            json = Some(v);
        } else if kind == b"BIN\0" {
            bin = data[start..end].to_vec();
        }
        off = start.saturating_add(len);
    }
    Ok(Glb {
        json: json.ok_or_else(|| "GLB has no JSON chunk".to_string())?,
        bin,
    })
}

fn node_local_matrix(node: &Value) -> Mat4 {
    if let Some(m) = node.get("matrix").and_then(|v| v.as_array()) {
        if m.len() == 16 {
            let mut a = [0f32; 16];
            for (i, v) in m.iter().enumerate() {
                a[i] = v.as_f64().unwrap_or(0.0) as f32;
            }
            return Mat4::from_cols_array(&a);
        }
    }
    let t = node
        .get("translation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() >= 3)
        .map(|a| {
            Vec3::new(
                a[0].as_f64().unwrap_or(0.0) as f32,
                a[1].as_f64().unwrap_or(0.0) as f32,
                a[2].as_f64().unwrap_or(0.0) as f32,
            )
        })
        .unwrap_or(Vec3::ZERO);
    let r = node
        .get("rotation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() >= 4)
        .map(|a| {
            [
                a[0].as_f64().unwrap_or(0.0) as f32,
                a[1].as_f64().unwrap_or(0.0) as f32,
                a[2].as_f64().unwrap_or(0.0) as f32,
                a[3].as_f64().unwrap_or(1.0) as f32,
            ]
        })
        .unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let s = node
        .get("scale")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() >= 3)
        .map(|a| {
            Vec3::new(
                a[0].as_f64().unwrap_or(1.0) as f32,
                a[1].as_f64().unwrap_or(1.0) as f32,
                a[2].as_f64().unwrap_or(1.0) as f32,
            )
        })
        .unwrap_or(Vec3::ONE);
    let quat = Quat::from_xyzw(r[0], r[1], r[2], r[3]);
    let q = if quat.length_squared().is_finite() && quat.length_squared() > 1e-12 {
        quat.normalize()
    } else {
        Quat::IDENTITY
    };
    Mat4::from_scale_rotation_translation(s, q, t)
}

struct Accum {
    positions: Vec<[f32; 3]>,
    normals: Vec<[i8; 4]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
}

const MAX_TOTAL_VERTICES: usize = 30_000_000;
const MAX_TOTAL_TRIANGLES: usize = 30_000_000;

fn load_mesh(
    json: &Value,
    bin: &[u8],
    mesh: &Value,
    world: Mat4,
    acc: &mut Accum,
) -> Result<(), String> {
    let prims = mesh["primitives"]
        .as_array()
        .ok_or_else(|| "mesh has no primitives".to_string())?;
    for pr in prims {
        if pr.get("mode").and_then(|v| v.as_u64()).unwrap_or(4) != 4 {
            continue; // triangles only
        }
        let attrs = &pr["attributes"];
        let Some(pos_idx) = attrs.get("POSITION").and_then(|v| v.as_u64()) else {
            continue;
        };
        let pos = match accessor_view(json, bin, pos_idx as usize)
            .and_then(|av| av.vec3_f32())
        {
            Ok(p) => p,
            Err(e) => {
                eprintln!("model: skipping primitive (POSITION accessor {pos_idx}): {e}");
                continue;
            }
        };
        if pos.is_empty() {
            continue;
        }
        if pos.iter().any(|p| !p.is_finite()) {
            eprintln!("model: skipping primitive with non-finite positions");
            continue;
        }
        let normals = attrs
            .get("NORMAL")
            .and_then(|v| v.as_u64())
            .and_then(|i| accessor_view(json, bin, i as usize).ok())
            .and_then(|av| av.vec3_f32().ok())
            .filter(|v| v.len() == pos.len());
        let uvs = attrs
            .get("TEXCOORD_0")
            .and_then(|v| v.as_u64())
            .and_then(|i| accessor_view(json, bin, i as usize).ok())
            .and_then(|av| av.vec2_f32().ok())
            .filter(|v| v.len() == pos.len());
        let raw_indices = match pr.get("indices").and_then(|v| v.as_u64()) {
            Some(ii) => match accessor_view(json, bin, ii as usize)
                .and_then(|av| av.indices())
            {
                Ok(v) => Some(v),
                Err(e) => {
                    eprintln!("model: skipping primitive (index accessor {ii}): {e}");
                    continue;
                }
            },
            None => None,
        };
        let new_verts = acc
            .positions
            .len()
            .checked_add(pos.len())
            .ok_or_else(|| "model vertex count overflow".to_string())?;
        if new_verts > MAX_TOTAL_VERTICES {
            return Err(format!(
                "model exceeds vertex cap ({MAX_TOTAL_VERTICES})"
            ));
        }
        let mut new_positions = Vec::with_capacity(pos.len());
        let mut new_normals = Vec::with_capacity(pos.len());
        let mut new_uvs = Vec::with_capacity(pos.len());
        let mut bad_position = false;
        for i in 0..pos.len() {
            let p = world.transform_point3(pos[i]);
            if !p.is_finite() {
                bad_position = true;
                break;
            }
            let n = normals
                .as_ref()
                .and_then(|v| v.get(i))
                .map(|&n| world.transform_vector3(n).normalize_or_zero())
                .filter(|n| n.length_squared() > 0.25 && n.is_finite())
                .unwrap_or(Vec3::Z);
            let uv = uvs
                .as_ref()
                .and_then(|v| v.get(i))
                .copied()
                .filter(|uv| uv[0].is_finite() && uv[1].is_finite())
                .unwrap_or([0.0, 0.0]);
            new_positions.push([p.x, p.y, p.z]);
            new_normals.push([
                (n.x * 127.0).round().clamp(-127.0, 127.0) as i8,
                (n.y * 127.0).round().clamp(-127.0, 127.0) as i8,
                (n.z * 127.0).round().clamp(-127.0, 127.0) as i8,
                0,
            ]);
            new_uvs.push(uv);
        }
        if bad_position {
            eprintln!("model: skipping primitive with non-finite transformed positions");
            continue;
        }
        let vbase = acc.positions.len() as u32;
        acc.positions.extend(new_positions);
        acc.normals.extend(new_normals);
        acc.uvs.extend(new_uvs);
        let vlen = pos.len() as u32;
        if let Some(ri) = raw_indices {
            let new_tris = ri.len() / 3;
            if new_tris > MAX_TOTAL_TRIANGLES.saturating_sub(acc.indices.len() / 3) {
                return Err(format!(
                    "model exceeds triangle cap ({MAX_TOTAL_TRIANGLES})"
                ));
            }
            for k in (0..ri.len()).step_by(3) {
                if k + 2 < ri.len() {
                    let (a, b, c) = (ri[k], ri[k + 1], ri[k + 2]);
                    if a < vlen && b < vlen && c < vlen {
                        acc.indices.push(vbase + a);
                        acc.indices.push(vbase + b);
                        acc.indices.push(vbase + c);
                    }
                }
            }
        } else {
            let new_tris = pos.len() / 3;
            if new_tris > MAX_TOTAL_TRIANGLES.saturating_sub(acc.indices.len() / 3) {
                return Err(format!(
                    "model exceeds triangle cap ({MAX_TOTAL_TRIANGLES})"
                ));
            }
            for i in (0..pos.len()).step_by(3) {
                if i + 2 < pos.len() {
                    acc.indices.push(vbase + i as u32);
                    acc.indices.push(vbase + i as u32 + 1);
                    acc.indices.push(vbase + i as u32 + 2);
                }
            }
        }
    }
    Ok(())
}

fn visit_node(
    json: &Value,
    bin: &[u8],
    node_idx: usize,
    parent: Mat4,
    acc: &mut Accum,
    depth: usize,
    visited: &mut HashSet<usize>,
) -> Result<(), String> {
    if depth > 256 {
        return Err("node hierarchy too deep".into());
    }
    if !visited.insert(node_idx) {
        return Err(format!(
            "node {node_idx} revisited (cycle or shared node reference)"
        ));
    }
    let node = json["nodes"]
        .get(node_idx)
        .ok_or_else(|| format!("node {node_idx} missing"))?;
    let world = parent * node_local_matrix(node);
    if let Some(mesh_idx) = node.get("mesh").and_then(|v| v.as_u64()) {
        let mesh = json["meshes"]
            .get(mesh_idx as usize)
            .ok_or_else(|| format!("mesh {mesh_idx} missing"))?;
        load_mesh(json, bin, mesh, world, acc)?;
    }
    if let Some(children) = node.get("children").and_then(|v| v.as_array()) {
        for c in children {
            if let Some(ci) = c.as_u64() {
                visit_node(json, bin, ci as usize, world, acc, depth + 1, visited)?;
            }
        }
    }
    Ok(())
}

fn decode_texture(json: &Value, bin: &[u8]) -> Result<(u32, Vec<u8>), String> {
    let mut image_idx: Option<usize> = None;
    if let Some(mats) = json["materials"].as_array() {
        for m in mats {
            if let Some(ti) = m["pbrMetallicRoughness"]["baseColorTexture"]["index"].as_u64() {
                if let Some(src) = json["textures"]
                    .get(ti as usize)
                    .and_then(|t| t["source"].as_u64())
                {
                    image_idx = Some(src as usize);
                    break;
                }
            }
        }
    }
    if image_idx.is_none() {
        image_idx = json["images"]
            .as_array()
            .and_then(|a| a.iter().position(|im| im.get("bufferView").is_some()));
    }
    let Some(img_idx) = image_idx else {
        return Ok((1, vec![255, 255, 255, 255]));
    };
    let img = json["images"]
        .get(img_idx)
        .ok_or_else(|| "image entry missing".to_string())?;
    let bv_idx = img["bufferView"]
        .as_u64()
        .ok_or_else(|| "texture image has no bufferView".to_string())? as usize;
    let bv = json["bufferViews"]
        .get(bv_idx)
        .ok_or_else(|| "image bufferView missing".to_string())?;
    let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
    let len = bv["byteLength"].as_u64().unwrap_or(0) as usize;
    if off.saturating_add(len) > bin.len() {
        return Err("texture image out of bounds".into());
    }
    let decoded = image::load_from_memory(&bin[off..off + len])
        .map_err(|e| format!("texture decode failed: {e}"))?;
    let rgba = decoded.to_rgba8();
    let (w, h) = rgba.dimensions();
    if w == 0 || h == 0 {
        return Err("texture image has zero dimensions".into());
    }
    const MAX_TEXTURE_SIDE: u32 = 4096;
    if w == h && w.is_power_of_two() && w <= MAX_TEXTURE_SIDE {
        Ok((w, rgba.into_raw()))
    } else {
        let side = w
            .max(h)
            .checked_next_power_of_two()
            .unwrap_or(MAX_TEXTURE_SIDE)
            .clamp(1, MAX_TEXTURE_SIDE);
        let resized =
            image::imageops::resize(&rgba, side, side, image::imageops::FilterType::Triangle);
        Ok((side, resized.into_raw()))
    }
}

pub struct BuiltMesh {
    /// 16-byte packed vertices, ordered by chunk with first-use vertex order.
    pub vertices: Vec<ModelVertex>,
    /// Chunk-ordered f32 positions for CPU ray picking (same order as `vertices`).
    pub positions: Vec<[f32; 3]>,
    /// Chunk-local u16 indices (use `ModelChunk::vertex_start` as base).
    pub indices: Vec<u16>,
    pub chunks: Vec<ModelChunk>,
}

struct ChunkWriter {
    vertices: Vec<ModelVertex>,
    positions: Vec<[f32; 3]>,
    indices: Vec<u16>,
    chunks: Vec<ModelChunk>,
    /// `stamp[v] == chunk_id` marks vertices already emitted for this chunk.
    stamp: Vec<u32>,
    slot: Vec<u32>,
    chunk_id: u32,
    vertex_start: u32,
    index_start: u32,
    aabb_min: Vec3,
    aabb_max: Vec3,
}

impl ChunkWriter {
    fn new(n_verts: usize, n_indices: usize) -> Self {
        Self {
            vertices: Vec::with_capacity(n_verts),
            positions: Vec::with_capacity(n_verts),
            indices: Vec::with_capacity(n_indices),
            chunks: Vec::new(),
            stamp: vec![u32::MAX; n_verts],
            slot: vec![0; n_verts],
            chunk_id: 0,
            vertex_start: 0,
            index_start: 0,
            aabb_min: Vec3::splat(f32::INFINITY),
            aabb_max: Vec3::splat(f32::NEG_INFINITY),
        }
    }

    fn flush(&mut self) {
        let count = self.indices.len() as u32 - self.index_start;
        if count > 0 {
            self.chunks.push(ModelChunk {
                index_start: self.index_start,
                index_count: count,
                vertex_start: self.vertex_start,
                aabb_min: self.aabb_min,
                aabb_max: self.aabb_max,
            });
        }
        self.chunk_id = self.chunk_id.wrapping_add(1);
        self.vertex_start = self.vertices.len() as u32;
        self.index_start = self.indices.len() as u32;
        self.aabb_min = Vec3::splat(f32::INFINITY);
        self.aabb_max = Vec3::splat(f32::NEG_INFINITY);
    }

    fn add_triangle(
        &mut self,
        gv: [u32; 3],
        positions: &[[f32; 3]],
        normals: &[[i8; 4]],
        uvs: &[[f32; 2]],
    ) {
        let mut new_count = 0u32;
        for &v in &gv {
            if self.stamp[v as usize] != self.chunk_id {
                new_count += 1;
            }
        }
        // Keep every chunk within u16 index range; split if it would overflow.
        if self.vertices.len() as u32 - self.vertex_start + new_count > u16::MAX as u32 {
            self.flush();
        }
        for &v in &gv {
            let vi = v as usize;
            let p = Vec3::from_array(positions[vi]);
            if self.stamp[vi] != self.chunk_id {
                self.stamp[vi] = self.chunk_id;
                self.slot[vi] = self.vertices.len() as u32 - self.vertex_start;
                self.vertices.push(ModelVertex {
                    position: positions[vi],
                    normal: normals[vi],
                    uv: uvs[vi],
                });
                self.positions.push(positions[vi]);
            }
            self.indices.push(self.slot[vi] as u16);
            self.aabb_min = self.aabb_min.min(p);
            self.aabb_max = self.aabb_max.max(p);
        }
    }
}

/// Groups triangles into a 16×8×16 spatial grid so the renderer can frustum-cull
/// parts of the model, then compacts vertices per chunk (first-use order) and
/// emits chunk-local u16 indices. Chunks whose referenced vertex count would
/// exceed 65535 are split into sub-chunks.
fn build_chunks(
    positions: &[[f32; 3]],
    normals: &[[i8; 4]],
    uvs: &[[f32; 2]],
    indices: &[u32],
    bounds_min: Vec3,
    bounds_max: Vec3,
) -> BuiltMesh {
    const NX: usize = 16;
    const NY: usize = 8;
    const NZ: usize = 16;
    let size = (bounds_max - bounds_min).max(Vec3::splat(1e-4));
    let ncells = NX * NY * NZ;
    let mut buckets: Vec<Vec<u32>> = (0..ncells).map(|_| Vec::new()).collect();
    let cell_of = |p: Vec3| -> usize {
        let ix = (((p.x - bounds_min.x) / size.x) * NX as f32)
            .floor()
            .clamp(0.0, (NX - 1) as f32) as usize;
        let iy = (((p.y - bounds_min.y) / size.y) * NY as f32)
            .floor()
            .clamp(0.0, (NY - 1) as f32) as usize;
        let iz = (((p.z - bounds_min.z) / size.z) * NZ as f32)
            .floor()
            .clamp(0.0, (NZ - 1) as f32) as usize;
        (iz * NY + iy) * NX + ix
    };
    for (ti, tri) in indices.chunks_exact(3).enumerate() {
        let a = Vec3::from_array(positions[tri[0] as usize]);
        let b = Vec3::from_array(positions[tri[1] as usize]);
        let c = Vec3::from_array(positions[tri[2] as usize]);
        let cell = cell_of((a + b + c) / 3.0);
        buckets[cell].push(ti as u32);
    }

    let mut writer = ChunkWriter::new(positions.len(), indices.len());
    for cell in 0..ncells {
        if buckets[cell].is_empty() {
            continue;
        }
        for &ti in &buckets[cell] {
            let base = ti as usize * 3;
            writer.add_triangle(
                [indices[base], indices[base + 1], indices[base + 2]],
                positions,
                normals,
                uvs,
            );
        }
        writer.flush();
    }
    BuiltMesh {
        vertices: writer.vertices,
        positions: writer.positions,
        indices: writer.indices,
        chunks: writer.chunks,
    }
}

pub fn load_glb_model(path: &Path) -> Result<ModelAssets, String> {
    let glb = parse_glb(path)?;
    let json = &glb.json;
    let bin = &glb.bin;
    let mut acc = Accum {
        positions: Vec::new(),
        normals: Vec::new(),
        uvs: Vec::new(),
        indices: Vec::new(),
    };

    if let Some(scenes) = json["scenes"].as_array() {
        let scene_idx = json["scene"].as_u64().unwrap_or(0) as usize;
        let roots = scenes
            .get(scene_idx)
            .and_then(|s| s["nodes"].as_array())
            .or_else(|| scenes.first().and_then(|s| s["nodes"].as_array()));
        if let Some(roots) = roots {
            let mut visited = HashSet::new();
            for r in roots {
                if let Some(ri) = r.as_u64() {
                    visit_node(
                        json,
                        bin,
                        ri as usize,
                        Mat4::IDENTITY,
                        &mut acc,
                        0,
                        &mut visited,
                    )?;
                }
            }
        }
    }
    if acc.positions.is_empty() {
        if let Some(nodes) = json["nodes"].as_array() {
            for node in nodes {
                if let Some(mi) = node.get("mesh").and_then(|v| v.as_u64()) {
                    let mesh = json["meshes"]
                        .get(mi as usize)
                        .ok_or_else(|| "mesh missing".to_string())?;
                    load_mesh(json, bin, mesh, node_local_matrix(node), &mut acc)?;
                }
            }
        }
    }
    if acc.positions.is_empty() {
        return Err("model has no triangle geometry".into());
    }
    let mut bounds_min = Vec3::splat(f32::INFINITY);
    let mut bounds_max = Vec3::splat(f32::NEG_INFINITY);
    for p in &acc.positions {
        let v = Vec3::from_array(*p);
        bounds_min = bounds_min.min(v);
        bounds_max = bounds_max.max(v);
    }
    let (texture_size, texture_rgba) = decode_texture(json, bin)?;
    let built = build_chunks(
        &acc.positions,
        &acc.normals,
        &acc.uvs,
        &acc.indices,
        bounds_min,
        bounds_max,
    );
    Ok(ModelAssets {
        vertices: built.vertices,
        indices: built.indices,
        chunks: built.chunks,
        positions: built.positions,
        texture_size,
        texture_rgba,
    })
}

/// Builds a power-of-two mip chain (box filter, including odd-dimension tails)
/// concatenated in mip order for `create_texture_with_data` (LayerMajor).
pub fn build_mip_chain(rgba: &[u8], width: u32, height: u32) -> (Vec<u8>, u32) {
    const MAX_MIP_BYTES: usize = 256 * 1024 * 1024;
    let (mut w, mut h) = (width.max(1), height.max(1));
    let base_len = (w as usize)
        .checked_mul(h as usize)
        .and_then(|v| v.checked_mul(4));
    let Some(base_len) = base_len else {
        return (Vec::new(), 0);
    };
    if rgba.len() != base_len {
        return (rgba.to_vec(), 1);
    }
    if base_len > MAX_MIP_BYTES {
        return (Vec::new(), 0);
    }
    let mut levels: Vec<Vec<u8>> = Vec::new();
    levels.push(rgba.to_vec());
    let mut level_count = 1u32;
    let mut total_bytes = base_len;
    while w > 1 || h > 1 {
        let nw = if w > 1 { w / 2 + (w & 1) } else { 1 };
        let nh = if h > 1 { h / 2 + (h & 1) } else { 1 };
        let prev_len = (w as usize) * (h as usize) * 4;
        let prev: &[u8] = &levels[levels.len() - 1];
        if prev.len() != prev_len {
            break;
        }
        let Some(next_len) = (nw as usize)
            .checked_mul(nh as usize)
            .and_then(|v| v.checked_mul(4))
        else {
            break;
        };
        if total_bytes.saturating_add(next_len) > MAX_MIP_BYTES {
            break;
        }
        let mut next = vec![0u8; next_len];
        let wu = w as usize;
        let hu = h as usize;
        for y in 0..nh as usize {
            let sy0 = y * 2;
            let sy1 = (sy0 + 2).min(hu);
            for x in 0..nw as usize {
                let sx0 = x * 2;
                let sx1 = (sx0 + 2).min(wu);
                let mut sums = [0u32; 4];
                let mut cnt = 0u32;
                for sy in sy0..sy1 {
                    for sx in sx0..sx1 {
                        let idx = (sy * wu + sx) * 4;
                        for c in 0..4 {
                            sums[c] += prev[idx + c] as u32;
                        }
                        cnt += 1;
                    }
                }
                let o = (y * nw as usize + x) * 4;
                for c in 0..4 {
                    next[o + c] = if cnt > 0 { (sums[c] / cnt) as u8 } else { 0 };
                }
            }
        }
        total_bytes += next_len;
        levels.push(next);
        w = nw;
        h = nh;
        level_count += 1;
    }
    let total: usize = levels.iter().map(|l| l.len()).sum();
    let mut data = Vec::with_capacity(total);
    for l in &levels {
        data.extend_from_slice(l);
    }
    (data, level_count)
}

fn ray_aabb(origin: Vec3, dir: Vec3, bmin: Vec3, bmax: Vec3) -> bool {
    let mut tmin = 0.0f32;
    let mut tmax = f32::INFINITY;
    for axis in 0..3 {
        let o = origin[axis];
        let d = dir[axis];
        if d.abs() < 1e-8 {
            if o < bmin[axis] || o > bmax[axis] {
                return false;
            }
        } else {
            let inv = 1.0 / d;
            let mut t1 = (bmin[axis] - o) * inv;
            let mut t2 = (bmax[axis] - o) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return false;
            }
        }
    }
    true
}

fn ray_tri(origin: Vec3, dir: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
    let e1 = b - a;
    let e2 = c - a;
    let p = dir.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-8 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = origin - a;
    let u = tvec.dot(p) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = tvec.cross(e1);
    let v = dir.dot(q) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(q) * inv_det;
    if t > 1e-4 {
        Some(t)
    } else {
        None
    }
}

/// Returns the nearest triangle hit point along the ray (model-local coords).
pub fn raycast_model(
    positions: &[[f32; 3]],
    indices: &[u16],
    chunks: &[ModelChunk],
    origin: Vec3,
    dir: Vec3,
) -> Option<Vec3> {
    let mut best_t = f32::INFINITY;
    for ch in chunks {
        if !ray_aabb(origin, dir, ch.aabb_min, ch.aabb_max) {
            continue;
        }
        let s = ch.index_start as usize;
        if s >= indices.len() {
            continue;
        }
        let e = s.saturating_add(ch.index_count as usize).min(indices.len());
        let vs = ch.vertex_start as usize;
        for tri in indices[s..e].chunks_exact(3) {
            let (Some(a), Some(b), Some(c)) = (
                vs.checked_add(tri[0] as usize)
                    .and_then(|i| positions.get(i))
                    .copied(),
                vs.checked_add(tri[1] as usize)
                    .and_then(|i| positions.get(i))
                    .copied(),
                vs.checked_add(tri[2] as usize)
                    .and_then(|i| positions.get(i))
                    .copied(),
            ) else {
                continue;
            };
            let a = Vec3::from_array(a);
            let b = Vec3::from_array(b);
            let c = Vec3::from_array(c);
            if let Some(t) = ray_tri(origin, dir, a, b, c) {
                if t < best_t {
                    best_t = t;
                }
            }
        }
    }
    if best_t.is_finite() {
        Some(origin + dir * best_t)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mip_chain_halves_down_to_one() {
        let (data, levels) = build_mip_chain(&[255u8; 8 * 8 * 4], 8, 8);
        assert_eq!(levels, 4); // 8, 4, 2, 1
        let total: usize = (8 * 8 + 4 * 4 + 2 * 2 + 1) * 4;
        assert_eq!(data.len(), total);
    }

    #[test]
    fn mip_chain_handles_odd_dimensions_and_tail() {
        // 3x1 row: last column must belong to the last destination pixel.
        let mut rgba = Vec::new();
        for r in [10u8, 20, 30] {
            rgba.extend_from_slice(&[r, 0, 0, 255]);
        }
        let (data, levels) = build_mip_chain(&rgba, 3, 1);
        assert_eq!(levels, 3); // 3x1, 2x1, 1x1
        assert_eq!(data.len(), (3 + 2 + 1) * 4);
        // Level 1 starts at byte 12: avg(10,20)=15, tail col 30.
        assert_eq!(data[12], 15);
        assert_eq!(data[16], 30);
        // Level 2 starts at byte 20: avg(15,30)=22.
        assert_eq!(data[20], 22);

        // 3x5 -> 2x3 -> 1x2 -> 1x1, constant color preserved.
        let rgba = vec![200u8; 3 * 5 * 4];
        let (data, levels) = build_mip_chain(&rgba, 3, 5);
        assert_eq!(levels, 4);
        let total = (15 + 6 + 2 + 1) * 4;
        assert_eq!(data.len(), total);
        assert!(data.iter().all(|&b| b == 200));
    }

    #[test]
    fn accessor_view_rejects_sparse_overflow_and_bad_bounds() {
        let json = serde_json::json!({
            "buffers": [{"byteLength": 12}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 12}],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 1, "type": "VEC3"
            }]
        });
        let bin = vec![0u8; 12];
        assert!(accessor_view(&json, &bin, 0).is_ok());

        let mut sparse = json.clone();
        sparse["accessors"][0]["sparse"] = serde_json::json!({"count": 1});
        assert!(accessor_view(&sparse, &bin, 0).is_err());

        let mut short_bv = json.clone();
        short_bv["bufferViews"][0]["byteLength"] = serde_json::json!(8);
        assert!(accessor_view(&short_bv, &bin, 0).is_err());

        let mut short_buf = json.clone();
        short_buf["buffers"][0]["byteLength"] = serde_json::json!(8);
        assert!(accessor_view(&short_buf, &bin, 0).is_err());

        let mut huge = json.clone();
        huge["accessors"][0]["count"] = serde_json::json!(100_000_001u64);
        assert!(accessor_view(&huge, &bin, 0).is_err());

        let mut overflow = json.clone();
        overflow["accessors"][0]["count"] = serde_json::json!(2);
        overflow["bufferViews"][0]["byteStride"] = serde_json::json!(u64::MAX);
        assert!(accessor_view(&overflow, &bin, 0).is_err());
    }

    #[test]
    fn load_mesh_skips_bad_primitives_and_nonfinite_positions() {
        let mut bin = Vec::new();
        for v in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        for _ in 0..3 {
            for v in [f32::NAN, 0.0f32, 0.0] {
                bin.extend_from_slice(&v.to_le_bytes());
            }
        }
        let json = serde_json::json!({
            "buffers": [{"byteLength": 72}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 72}],
            "accessors": [
                {"bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 0, "byteOffset": 0, "componentType": 5123, "count": 3, "type": "VEC3"},
                {"bufferView": 0, "byteOffset": 36, "componentType": 5126, "count": 3, "type": "VEC3"}
            ]
        });
        let mesh = serde_json::json!({
            "primitives": [
                {"attributes": {"POSITION": 1}},
                {"attributes": {"POSITION": 0}},
                {"attributes": {"POSITION": 2}}
            ]
        });
        let mut acc = Accum {
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            indices: Vec::new(),
        };
        load_mesh(&json, &bin, &mesh, Mat4::IDENTITY, &mut acc).expect("valid primitive loads");
        assert_eq!(acc.positions.len(), 3);
        assert_eq!(acc.indices, vec![0, 1, 2]);
        assert!(acc.positions.iter().all(|p| p.iter().all(|v| v.is_finite())));
    }

    #[test]
    fn node_rotation_quaternion_is_normalized_or_falls_back() {
        for rot in [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0],
            [f32::NAN, 0.0, 0.0, 1.0],
        ] {
            let node = serde_json::json!({"rotation": rot});
            let m = node_local_matrix(&node);
            assert!(m.to_cols_array().iter().all(|v| v.is_finite()));
        }
        let scaled = serde_json::json!({"rotation": [0.0, 0.0, 2.0, 0.0]});
        let m = node_local_matrix(&scaled);
        let cols = m.to_cols_array();
        // Pure 180-degree rotation around Z after normalization.
        assert!((cols[0] + 1.0).abs() < 1e-5);
        assert!((cols[5] + 1.0).abs() < 1e-5);
        assert!((cols[10] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn raycast_ignores_corrupt_chunk_ranges() {
        let positions = vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0]];
        let indices = vec![0u16, 1, 2];
        let aabb_min = Vec3::splat(-2.0);
        let aabb_max = Vec3::splat(2.0);
        let chunks = vec![
            ModelChunk {
                index_start: 10,
                index_count: 9,
                vertex_start: 0,
                aabb_min,
                aabb_max,
            },
            ModelChunk {
                index_start: 0,
                index_count: 3,
                vertex_start: 100,
                aabb_min,
                aabb_max,
            },
            ModelChunk {
                index_start: 0,
                index_count: u32::MAX,
                vertex_start: 0,
                aabb_min,
                aabb_max: Vec3::new(0.0, 0.0, 1.0),
            },
        ];
        let hit = raycast_model(
            &positions,
            &indices,
            &chunks,
            Vec3::new(0.0, 0.0, 10.0),
            Vec3::new(0.0, 0.0, -1.0),
        );
        assert!(hit.is_some(), "corrupt chunks must be skipped, not panic");
    }

    #[test]
    fn raycast_hits_nearest_triangle() {
        // Two triangles in one chunk: near quad at z = 5.02, far triangle at z = -5.
        let positions: Vec<[f32; 3]> = vec![
            [-1.0, -1.08001, 5.02],
            [1.0, -1.08001, 5.02],
            [1.0, 1.08, 5.02],
            [-1.0, 1.08, 5.02],
            [-5.0, -5.0, -5.0],
            [5.0, -5.0, -5.0],
            [5.0, 5.0, -5.0],
        ];
        let indices: Vec<u16> = vec![0, 1, 2, 0, 2, 3, 4, 5, 6];
        let chunks = vec![ModelChunk {
            index_start: 0,
            index_count: indices.len() as u32,
            vertex_start: 0,
            aabb_min: Vec3::new(-5.0, -5.0, -5.0),
            aabb_max: Vec3::new(5.0, 5.0, 5.1),
        }];
        let hit = raycast_model(
            &positions,
            &indices,
            &chunks,
            Vec3::new(0.0, 0.0, 10.0),
            Vec3::new(0.0, 0.0, -1.0),
        )
        .expect("ray should hit");
        assert!((hit.z - 5.02).abs() < 1e-4, "hit = {hit:?}");
        // Miss above the geometry.
        assert!(raycast_model(
            &positions,
            &indices,
            &chunks,
            Vec3::new(0.0, 10.0, 10.0),
            Vec3::new(0.0, 0.0, -1.0),
        )
        .is_none());
    }

    #[test]
    fn raycast_respects_chunk_vertex_start() {
        // Prefix vertices so the real triangle starts at vertex_start = 3.
        let positions: Vec<[f32; 3]> = vec![
            [0.0, 0.0, 100.0],
            [0.0, 0.0, 100.0],
            [0.0, 0.0, 100.0],
            [-1.0, -1.0, 5.0],
            [1.0, -1.0, 5.0],
            [1.0, 1.0, 5.0],
        ];
        let indices: Vec<u16> = vec![0, 1, 2];
        let chunks = vec![ModelChunk {
            index_start: 0,
            index_count: 3,
            vertex_start: 3,
            aabb_min: Vec3::new(-2.0, -2.0, 4.0),
            aabb_max: Vec3::new(2.0, 2.0, 6.0),
        }];
        let hit = raycast_model(
            &positions,
            &indices,
            &chunks,
            Vec3::new(0.0, 0.0, 10.0),
            Vec3::new(0.0, 0.0, -1.0),
        )
        .expect("ray should hit triangle at vertex_start");
        assert!((hit.z - 5.0).abs() < 1e-4, "hit = {hit:?}");
    }

    fn tri_key(a: Vec3, b: Vec3, c: Vec3) -> Vec<(i32, i32, i32)> {
        let mut pts: Vec<(i32, i32, i32)> = [a, b, c]
            .iter()
            .map(|p| {
                (
                    (p.x * 10.0).round() as i32,
                    (p.y * 10.0).round() as i32,
                    (p.z * 10.0).round() as i32,
                )
            })
            .collect();
        pts.sort();
        pts
    }

    /// Extracts chunk vertex spans: (vertex_start, vertex_end).
    fn spans(built: &BuiltMesh) -> Vec<(u32, u32)> {
        let total = built.vertices.len() as u32;
        built
            .chunks
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let end = built
                    .chunks
                    .get(i + 1)
                    .map(|n| n.vertex_start)
                    .unwrap_or(total);
                (c.vertex_start, end)
            })
            .collect()
    }

    #[test]
    fn build_chunks_compacts_vertices_and_preserves_triangles() {
        // Two spatially separated clusters, each with two triangles.
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        for (ci, base) in [Vec3::new(-100.0, 0.0, -100.0), Vec3::new(100.0, 50.0, 100.0)]
            .into_iter()
            .enumerate()
        {
            let v0 = positions.len() as u32;
            for (k, off) in [
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(4.0, 0.0, 0.0),
                Vec3::new(4.0, 2.0, 0.0),
                Vec3::new(0.0, 2.0, 0.0),
            ]
            .into_iter()
            .enumerate()
            {
                positions.push((base + off).to_array());
                normals.push([0, 0, 127, 0]);
                uvs.push([0.25 * k as f32 + 0.01 * ci as f32, 0.5]);
            }
            indices.extend_from_slice(&[v0, v0 + 1, v0 + 2, v0, v0 + 2, v0 + 3]);
        }
        let bounds_min = Vec3::new(-104.0, -1.0, -104.0);
        let bounds_max = Vec3::new(104.0, 53.0, 104.0);
        let built = build_chunks(&positions, &normals, &uvs, &indices, bounds_min, bounds_max);
        assert_eq!(built.vertices.len(), 8);
        assert_eq!(built.positions.len(), built.vertices.len());
        assert_eq!(built.indices.len(), indices.len());
        assert_eq!(built.chunks.len(), 2);
        let spans = spans(&built);
        let mut out_tris: Vec<Vec<(i32, i32, i32)>> = Vec::new();
        for (ci, ch) in built.chunks.iter().enumerate() {
            let (v_start, v_end) = spans[ci];
            assert_eq!(ch.vertex_start, v_start);
            assert!(v_end - v_start <= u16::MAX as u32);
            let s = ch.index_start as usize;
            let e = s + ch.index_count as usize;
            for t in built.indices[s..e].chunks_exact(3) {
                let mut pts = [Vec3::ZERO; 3];
                for (k, &li) in t.iter().enumerate() {
                    assert!(li as u32 + ch.vertex_start < v_end);
                    let gv = ch.vertex_start as usize + li as usize;
                    let v = built.vertices[gv];
                    let stored = Vec3::from_array(built.positions[gv]);
                    assert_eq!(v.position, built.positions[gv]);
                    assert_eq!(v.normal, [0, 0, 127, 0]);
                    assert!(v.uv[0] >= 0.0 && v.uv[0] <= 1.0 && v.uv[1] == 0.5);
                    pts[k] = stored;
                    assert!(stored.x >= ch.aabb_min.x && stored.x <= ch.aabb_max.x);
                    assert!(stored.y >= ch.aabb_min.y && stored.y <= ch.aabb_max.y);
                    assert!(stored.z >= ch.aabb_min.z && stored.z <= ch.aabb_max.z);
                }
                out_tris.push(tri_key(pts[0], pts[1], pts[2]));
            }
        }
        let src_tris: Vec<Vec<(i32, i32, i32)>> = indices
            .chunks_exact(3)
            .map(|t| {
                let p = |i: u32| Vec3::from_array(positions[i as usize]);
                tri_key(p(t[0]), p(t[1]), p(t[2]))
            })
            .collect();
        let mut a = out_tris;
        let mut b = src_tris;
        a.sort();
        b.sort();
        assert_eq!(a, b);
    }

    #[test]
    fn build_chunks_splits_overfull_cells_to_u16() {
        // 69000 unique vertices in one spatial cell must split into several
        // u16-indexed sub-chunks without losing triangles.
        let n_tris = 23000usize;
        let mut positions = Vec::with_capacity(n_tris * 3);
        let mut normals = Vec::with_capacity(n_tris * 3);
        let mut uvs = Vec::with_capacity(n_tris * 3);
        let mut indices: Vec<u32> = Vec::with_capacity(n_tris * 3);
        for t in 0..n_tris {
            for k in 0..3 {
                positions.push([1.0, 1.0, 1.0]);
                normals.push([0, 0, 127, 0]);
                uvs.push([0.5, 0.5]);
                indices.push((t * 3 + k) as u32);
            }
        }
        let built = build_chunks(
            &positions,
            &normals,
            &uvs,
            &indices,
            Vec3::ZERO,
            Vec3::splat(2.0),
        );
        assert!(built.chunks.len() >= 2, "chunks={}", built.chunks.len());
        assert_eq!(built.indices.len(), indices.len());
        let spans = spans(&built);
        let mut total_idx = 0u32;
        for (ci, ch) in built.chunks.iter().enumerate() {
            let (v_start, v_end) = spans[ci];
            assert_eq!(ch.vertex_start, v_start);
            assert!(v_end - v_start <= u16::MAX as u32);
            assert_eq!(
                ch.index_start,
                built.chunks[..ci].iter().map(|c| c.index_count).sum::<u32>()
            );
            total_idx += ch.index_count;
        }
        assert_eq!(total_idx as usize, indices.len());
        assert_eq!(built.vertices.len(), n_tris * 3);
    }

    #[test]
    fn real_village_asset_chunks_are_consistent() {
        // Loads the optional 120 MB Sketchfab GLB if present (assets/models or
        // ~/Downloads) and verifies chunk compaction/indexing on the real mesh.
        let Some(path) = find_village_model(Path::new(env!("CARGO_MANIFEST_DIR")).join("assets").as_path()) else {
            return;
        };
        let a = load_glb_model(&path).expect("village GLB must load");
        assert_eq!(a.vertices.len(), a.positions.len());
        assert!(a.vertices.len() > 65536 && a.chunks.len() > 16);
        let total_indices: u32 = a.chunks.iter().map(|c| c.index_count).sum();
        assert_eq!(total_indices as usize, a.indices.len());
        let mut spans = Vec::with_capacity(a.chunks.len());
        for c in &a.chunks {
            assert!(c.index_count > 0);
            assert_eq!(c.index_count % 3, 0);
            spans.push(c.vertex_start);
        }
        // Vertex ranges are contiguous and each chunk fits u16 with a valid base.
        let mut prev_start = 0u32;
        for (i, c) in a.chunks.iter().enumerate() {
            let end = a.chunks.get(i + 1).map(|n| n.vertex_start).unwrap_or(a.vertices.len() as u32);
            assert!(c.vertex_start >= prev_start);
            assert!(c.vertex_start < end && end as usize <= a.vertices.len());
            assert!(end - c.vertex_start <= u16::MAX as u32);
            if i > 0 {
                // Chunks are emitted in cell order; vertex_start equals previous end.
                assert_eq!(c.vertex_start, prev_start);
            }
            prev_start = end;
            assert!(c.index_start as usize + c.index_count as usize <= a.indices.len());
            let s = c.index_start as usize;
            let e = s + c.index_count as usize;
            let mut max_local = 0u16;
            for &li in &a.indices[s..e] {
                max_local = max_local.max(li);
            }
            assert!((c.vertex_start + max_local as u32) < end);
        }
        // Positions of every chunk stay inside its AABB (sampled).
        for (i, c) in a.chunks.iter().enumerate() {
            let end = a.chunks.get(i + 1).map(|n| n.vertex_start).unwrap_or(a.vertices.len() as u32);
            let step = ((end - c.vertex_start) / 17).max(1) as usize;
            let mut k = c.vertex_start as usize;
            while (k as u32) < end {
                let p = Vec3::from_array(a.positions[k]);
                assert!(p.x >= c.aabb_min.x - 1e-4 && p.x <= c.aabb_max.x + 1e-4, "chunk {i} x");
                assert!(p.y >= c.aabb_min.y - 1e-4 && p.y <= c.aabb_max.y + 1e-4, "chunk {i} y");
                assert!(p.z >= c.aabb_min.z - 1e-4 && p.z <= c.aabb_max.z + 1e-4, "chunk {i} z");
                k += step;
            }
        }
    }
}
