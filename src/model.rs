//! Lightweight GLB (glTF 2.0 binary) loader for static models plus spatial
//! chunking for frustum culling and CPU ray picking.
//!
//! Tailored to the project's Minecraft Village asset: triangle meshes with
//! POSITION/NORMAL/TEXCOORD_0 (float), 8/16/32-bit indices, one base-color
//! texture and static node transforms. Uses only serde_json, glam and image.

use glam::{Mat4, Quat, Vec3};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ModelVertex {
    pub position: [f32; 3],
    /// Normalized normal in i8 xyz, w unused.
    pub normal: [i8; 4],
    pub uv: [f32; 2],
}

#[derive(Clone, Copy)]
pub struct ModelChunk {
    pub index_start: u32,
    pub index_count: u32,
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
}

pub struct ModelAssets {
    pub vertices: Vec<ModelVertex>,
    /// Indices reordered into spatial chunks (global vertex indices).
    pub indices: Vec<u32>,
    pub chunks: Vec<ModelChunk>,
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

fn accessor_view<'a>(
    json: &Value,
    bin: &'a [u8],
    accessor_idx: usize,
) -> Result<AccessorView<'a>, String> {
    let acc = json["accessors"]
        .get(accessor_idx)
        .ok_or_else(|| format!("accessor {accessor_idx} missing"))?;
    let count = acc["count"].as_u64().unwrap_or(0) as usize;
    let component_type = acc["componentType"].as_u64().unwrap_or(5126);
    let components = type_components(acc["type"].as_str().unwrap_or("SCALAR"));
    let bv_idx = acc["bufferView"]
        .as_u64()
        .ok_or_else(|| format!("accessor {accessor_idx} has no bufferView"))?
        as usize;
    let bv = json["bufferViews"]
        .get(bv_idx)
        .ok_or_else(|| format!("bufferView {bv_idx} missing"))?;
    let acc_off = acc["byteOffset"].as_u64().unwrap_or(0) as usize;
    let bv_off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
    let elem_size = component_size(component_type) * components;
    let stride = bv["byteStride"]
        .as_u64()
        .map(|v| v as usize)
        .filter(|&v| v >= elem_size && v > 0)
        .unwrap_or(elem_size);
    let start = bv_off
        .checked_add(acc_off)
        .ok_or_else(|| "accessor offset overflow".to_string())?;
    let needed = if count == 0 {
        0
    } else {
        (count - 1) * stride + elem_size
    };
    if start > bin.len() || start.saturating_add(needed) > bin.len() {
        return Err(format!("accessor {accessor_idx} out of bounds"));
    }
    Ok(AccessorView {
        bytes: &bin[start..start + needed],
        count,
        stride,
        component_type,
        components,
    })
}

impl AccessorView<'_> {
    fn row(&self, i: usize) -> &[u8] {
        let off = i * self.stride;
        let len = self.components * component_size(self.component_type);
        &self.bytes[off..off + len]
    }

    fn vec3_f32(&self) -> Result<Vec<Vec3>, String> {
        if self.component_type != 5126 || self.components < 3 {
            return Err("expected float VEC3".into());
        }
        let mut out = Vec::with_capacity(self.count);
        for i in 0..self.count {
            let r = self.row(i);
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
            let r = self.row(i);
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
            let r = self.row(i);
            let v = match self.component_type {
                5125 => u32::from_le_bytes([r[0], r[1], r[2], r[3]]),
                5123 => u16::from_le_bytes([r[0], r[1]]) as u32,
                5121 => r[0] as u32,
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
    Mat4::from_scale_rotation_translation(s, Quat::from_xyzw(r[0], r[1], r[2], r[3]), t)
}

struct Accum {
    vertices: Vec<ModelVertex>,
    positions: Vec<[f32; 3]>,
    indices: Vec<u32>,
}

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
        let pos = accessor_view(json, bin, pos_idx as usize)?.vec3_f32()?;
        if pos.is_empty() {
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
            Some(ii) => Some(accessor_view(json, bin, ii as usize)?.indices()?),
            None => None,
        };
        let vbase = acc.vertices.len() as u32;
        for i in 0..pos.len() {
            let p = world.transform_point3(pos[i]);
            let n = normals
                .as_ref()
                .and_then(|v| v.get(i))
                .map(|&n| world.transform_vector3(n).normalize_or_zero())
                .filter(|n| n.length_squared() > 0.25)
                .unwrap_or(Vec3::Z);
            let uv = uvs.as_ref().and_then(|v| v.get(i)).copied().unwrap_or([0.0, 0.0]);
            acc.vertices.push(ModelVertex {
                position: [p.x, p.y, p.z],
                normal: [
                    (n.x * 127.0).round().clamp(-127.0, 127.0) as i8,
                    (n.y * 127.0).round().clamp(-127.0, 127.0) as i8,
                    (n.z * 127.0).round().clamp(-127.0, 127.0) as i8,
                    0,
                ],
                uv,
            });
            acc.positions.push([p.x, p.y, p.z]);
        }
        let vlen = pos.len() as u32;
        if let Some(ri) = raw_indices {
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
) -> Result<(), String> {
    if depth > 256 {
        return Err("node hierarchy too deep".into());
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
                visit_node(json, bin, ci as usize, world, acc, depth + 1)?;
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
    if w == h && w.is_power_of_two() {
        Ok((w, rgba.into_raw()))
    } else {
        let side = w.max(h).next_power_of_two().clamp(1, 2048);
        let resized =
            image::imageops::resize(&rgba, side, side, image::imageops::FilterType::Triangle);
        Ok((side, resized.into_raw()))
    }
}

/// Groups triangles into a spatial grid so the renderer can frustum-cull parts
/// of the model and the ray picker can skip chunks. Vertex order is kept; only
/// the index buffer is reordered.
fn build_chunks(
    positions: &[[f32; 3]],
    indices: Vec<u32>,
    bounds_min: Vec3,
    bounds_max: Vec3,
) -> (Vec<u32>, Vec<ModelChunk>) {
    const NX: usize = 8;
    const NY: usize = 4;
    const NZ: usize = 8;
    let size = (bounds_max - bounds_min).max(Vec3::splat(1e-4));
    let ncells = NX * NY * NZ;
    let mut buckets: Vec<Vec<u32>> = (0..ncells).map(|_| Vec::new()).collect();
    let mut bounds: Vec<[Vec3; 2]> = vec![
        [
            Vec3::splat(f32::INFINITY),
            Vec3::splat(f32::NEG_INFINITY),
        ];
        ncells
    ];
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
    for tri in indices.chunks_exact(3) {
        let (ia, ib, ic) = (tri[0], tri[1], tri[2]);
        let a = Vec3::from_array(positions[ia as usize]);
        let b = Vec3::from_array(positions[ib as usize]);
        let c = Vec3::from_array(positions[ic as usize]);
        let cen = (a + b + c) / 3.0;
        let cell = cell_of(cen);
        buckets[cell].extend_from_slice(tri);
        let lo = a.min(b).min(c);
        let hi = a.max(b).max(c);
        bounds[cell][0] = bounds[cell][0].min(lo);
        bounds[cell][1] = bounds[cell][1].max(hi);
    }
    let mut out_indices = Vec::with_capacity(indices.len());
    let mut chunks = Vec::new();
    for cell in 0..ncells {
        if buckets[cell].is_empty() {
            continue;
        }
        let start = out_indices.len() as u32;
        let count = buckets[cell].len() as u32;
        out_indices.extend_from_slice(&buckets[cell]);
        chunks.push(ModelChunk {
            index_start: start,
            index_count: count,
            aabb_min: bounds[cell][0],
            aabb_max: bounds[cell][1],
        });
    }
    (out_indices, chunks)
}

pub fn load_glb_model(path: &Path) -> Result<ModelAssets, String> {
    let glb = parse_glb(path)?;
    let json = &glb.json;
    let bin = &glb.bin;
    let mut acc = Accum {
        vertices: Vec::new(),
        positions: Vec::new(),
        indices: Vec::new(),
    };

    if let Some(scenes) = json["scenes"].as_array() {
        let scene_idx = json["scene"].as_u64().unwrap_or(0) as usize;
        let roots = scenes
            .get(scene_idx)
            .and_then(|s| s["nodes"].as_array())
            .or_else(|| scenes.first().and_then(|s| s["nodes"].as_array()));
        if let Some(roots) = roots {
            for r in roots {
                if let Some(ri) = r.as_u64() {
                    visit_node(json, bin, ri as usize, Mat4::IDENTITY, &mut acc, 0)?;
                }
            }
        }
    }
    if acc.vertices.is_empty() {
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
    if acc.vertices.is_empty() {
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
    let raw_indices = std::mem::take(&mut acc.indices);
    let (indices, chunks) = build_chunks(&acc.positions, raw_indices, bounds_min, bounds_max);
    Ok(ModelAssets {
        vertices: acc.vertices,
        indices,
        chunks,
        positions: acc.positions,
        texture_size,
        texture_rgba,
    })
}

/// Builds a power-of-two mip chain (2x2 box filter) concatenated in mip order
/// for `create_texture_with_data` (LayerMajor).
pub fn build_mip_chain(rgba: &[u8], width: u32, height: u32) -> (Vec<u8>, u32) {
    let mut levels: Vec<Vec<u8>> = Vec::new();
    let (mut w, mut h) = (width.max(1), height.max(1));
    levels.push(rgba.to_vec());
    let mut level_count = 1u32;
    while w > 1 || h > 1 {
        let nw = (w / 2).max(1);
        let nh = (h / 2).max(1);
        let prev_len = (w as usize) * (h as usize) * 4;
        let prev: &[u8] = &levels[levels.len() - 1];
        if prev.len() != prev_len {
            break;
        }
        let mut next = vec![0u8; (nw as usize) * (nh as usize) * 4];
        for y in 0..nh as usize {
            for x in 0..nw as usize {
                let mut sums = [0u32; 4];
                let mut cnt = 0u32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let sx = (x * 2 + dx).min(w as usize - 1);
                        let sy = (y * 2 + dy).min(h as usize - 1);
                        let idx = (sy * w as usize + sx) * 4;
                        for c in 0..4 {
                            sums[c] += prev[idx + c] as u32;
                        }
                        cnt += 1;
                    }
                }
                let o = (y * nw as usize + x) * 4;
                for c in 0..4 {
                    next[o + c] = (sums[c] / cnt) as u8;
                }
            }
        }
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
    indices: &[u32],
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
        let e = s + ch.index_count as usize;
        for tri in indices[s..e].chunks_exact(3) {
            let a = Vec3::from_array(positions[tri[0] as usize]);
            let b = Vec3::from_array(positions[tri[1] as usize]);
            let c = Vec3::from_array(positions[tri[2] as usize]);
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
    fn raycast_hits_nearest_triangle() {
        // Two triangles in one chunk: near quad at z = 5, far triangle at z = -5.
        let positions: Vec<[f32; 3]> = vec![
            [-1.0, -1.0, 5.0],
            [1.0, -1.0, 5.0],
            [1.0, 1.0, 5.0],
            [-1.0, 1.0, 5.0],
            [-5.0, -5.0, -5.0],
            [5.0, -5.0, -5.0],
            [5.0, 5.0, -5.0],
        ];
        let indices: Vec<u32> = vec![0, 1, 2, 0, 2, 3, 4, 5, 6];
        let chunks = vec![ModelChunk {
            index_start: 0,
            index_count: indices.len() as u32,
            aabb_min: Vec3::new(-5.0, -5.0, -5.0),
            aabb_max: Vec3::new(5.0, 5.0, 5.0),
        }];
        let hit = raycast_model(
            &positions,
            &indices,
            &chunks,
            Vec3::new(0.0, 0.0, 10.0),
            Vec3::new(0.0, 0.0, -1.0),
        )
        .expect("ray should hit");
        assert!((hit.z - 5.0).abs() < 1e-4, "hit = {hit:?}");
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
    fn build_chunks_preserves_triangle_count() {
        let positions: Vec<[f32; 3]> = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [10.0, 10.0, 10.0],
            [11.0, 10.0, 10.0],
            [10.0, 11.0, 10.0],
        ];
        let indices = vec![0u32, 1, 2, 3, 4, 5];
        let (out, chunks) = build_chunks(
            &positions,
            indices,
            Vec3::ZERO,
            Vec3::splat(12.0),
        );
        assert_eq!(out.len(), 6);
        assert_eq!(chunks.iter().map(|c| c.index_count).sum::<u32>(), 6);
        for ch in &chunks {
            assert!(ch.index_count > 0);
            assert!(ch.aabb_min.x <= ch.aabb_max.x);
        }
    }
}
