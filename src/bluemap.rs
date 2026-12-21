use base64::Engine as _;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use image::imageops::FilterType;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BlockVertex {
    pub position: [f32; 3],
    pub uv: [f32; 2],
    /// Normal, snorm8 (xyz), w unused.
    pub normal: [i8; 4],
    /// Albedo, unorm8 (rgb), a unused.
    pub color: [u8; 4],
    /// Ambient occlusion, unorm8.
    pub ao: u8,
    /// Low nibble = sunlight (0..15), high nibble = blocklight (0..15).
    pub light: u8,
    pub tex_layer: u8,
    pub anim_frames: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct LowresVertex {
    pub position: [f32; 3],
    pub color: [f32; 3],
    pub shade: f32,
    pub blocklight: f32,
    pub mc_xz: [f32; 2],
    pub uv: [f32; 2],
}

#[derive(Deserialize)]
pub struct Manifest {
    #[serde(default = "default_origin")]
    pub origin: [f32; 3],
    #[serde(rename = "yawDeg", default)]
    pub yaw_deg: f32,
    #[serde(rename = "pitchDeg", default)]
    pub pitch_deg: f32,
    #[serde(default)]
    pub tiles: Vec<HiresTileEntry>,
    #[serde(default)]
    pub lowres: Vec<LowresTileEntry>,
}

fn default_origin() -> [f32; 3] {
    [0.0, 0.0, 0.0]
}

#[derive(Deserialize)]
pub struct HiresTileEntry {
    #[serde(default)]
    pub tx: i32,
    #[serde(default)]
    pub tz: i32,
    #[serde(default)]
    pub file: String,
}

#[derive(Deserialize)]
pub struct LowresTileEntry {
    #[serde(default)]
    pub tx: i32,
    #[serde(default)]
    pub tz: i32,
    #[serde(default)]
    pub file: String,
}

#[derive(Deserialize)]
struct TextureEntry {
    #[serde(default)]
    texture: Option<String>,
    #[serde(rename = "halfTransparent", default)]
    half_transparent: bool,
    #[serde(default)]
    animation: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct SettingsJson {
    #[serde(rename = "ambientLight", default = "default_ambient")]
    ambient_light: f32,
    #[serde(default)]
    hires: HiresSettings,
    #[serde(default)]
    lowres: LowresSettings,
}

fn default_ambient() -> f32 {
    0.14
}

#[derive(Deserialize)]
struct HiresSettings {
    #[serde(rename = "tileSize", default = "default_hires_tile_size")]
    tile_size: [f32; 2],
    #[serde(default = "default_scale")]
    scale: [f32; 2],
    #[serde(default = "default_translate")]
    translate: [f32; 2],
}

impl Default for HiresSettings {
    fn default() -> Self {
        Self {
            tile_size: default_hires_tile_size(),
            scale: default_scale(),
            translate: default_translate(),
        }
    }
}

fn default_hires_tile_size() -> [f32; 2] {
    [32.0, 32.0]
}

fn default_scale() -> [f32; 2] {
    [1.0, 1.0]
}

fn default_translate() -> [f32; 2] {
    [0.0, 0.0]
}

#[derive(Deserialize)]
struct LowresSettings {
    #[serde(rename = "tileSize", default = "default_lowres_tile_size")]
    tile_size: [f32; 2],
}

impl Default for LowresSettings {
    fn default() -> Self {
        Self {
            tile_size: default_lowres_tile_size(),
        }
    }
}

fn default_lowres_tile_size() -> [f32; 2] {
    [500.0, 500.0]
}

pub struct TextureAtlasLayerInfo {
    pub base_layer: u32,
    pub frame_count: u32,
    pub half_transparent: bool,
}

pub struct LoadedTileMesh {
    pub tx: i32,
    pub tz: i32,
    pub world_pos: Vec3,
    pub tile_min_xz: [f32; 2],
    pub tile_max_xz: [f32; 2],
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
    pub vertices: Vec<BlockVertex>,
    pub indices: Vec<u32>,
}

#[derive(Clone, Copy)]
pub struct LowresChunk {
    pub index_start: u32,
    pub index_count: u32,
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
}

pub struct LoadedLowresMesh {
    pub world_pos: Vec3,
    pub vertices: Vec<LowresVertex>,
    pub indices: Vec<u32>,
    pub chunks: Vec<LowresChunk>,
    /// Native-resolution color map (top half RGB, blocklight in alpha) for crisp LOD1.
    pub texture_width: u32,
    pub texture_height: u32,
    pub texture_rgba: Vec<u8>,
}

pub struct BlueMapAssets {
    pub origin: [f32; 3],
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub ambient_light: f32,
    pub layer_size: u32,
    pub layer_count: u32,
    pub atlas_rgba: Vec<u8>,
    pub hires_tile_size: [f32; 2],
    pub hires_translate: [f32; 2],
    pub hires_tiles: Vec<LoadedTileMesh>,
    pub lowres_tiles: Vec<LoadedLowresMesh>,
    pub hires_mask: Vec<u8>,
}

enum AttrData {
    F32(Vec<f32>),
    I8Norm(Vec<f32>),
    U8Norm(Vec<f32>),
    I8Raw(Vec<f32>),
}

fn align4(n: usize) -> usize {
    (n + 3) & !3
}

fn take<'a>(bytes: &'a [u8], off: usize, n: usize) -> Result<&'a [u8], String> {
    let end = off
        .checked_add(n)
        .ok_or_else(|| format!("PRBM offset overflow at {off} + {n}"))?;
    bytes.get(off..end).ok_or_else(|| {
        format!(
            "PRBM truncated: need {n} bytes at offset {off}, only {} available",
            bytes.len()
        )
    })
}

fn read_i32_le(data: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

fn is_safe_file_name(file: &str) -> bool {
    if file.is_empty() || file == "." || file == ".." {
        return false;
    }
    if file.contains('/') || file.contains('\\') || file.contains('\0') {
        return false;
    }
    let mut comps = Path::new(file).components();
    matches!(
        (comps.next(), comps.next()),
        (Some(std::path::Component::Normal(_)), None)
    )
}

pub fn parse_prbm_vertices(
    bytes: &[u8],
    tile_world_x: f32,
    tile_world_z: f32,
    scale_x: f32,
    scale_z: f32,
    mat_lookup: &HashMap<i32, TextureAtlasLayerInfo>,
) -> Result<(Vec<BlockVertex>, Vec<u32>, Vec3, Vec3), String> {
    const MAX_PRBM_VERTS: usize = 4_000_000;
    let header = take(bytes, 0, 8)?;
    if header[0] != 1 {
        return Err(format!("Unsupported PRBM version {}", header[0]));
    }
    let flags = header[1];
    let indexed = ((flags >> 7) & 1) != 0;
    let big_endian = ((flags >> 5) & 1) != 0;
    let num_attrs = (flags & 31) as usize;

    let num_verts = if big_endian {
        ((header[2] as usize) << 16) | ((header[3] as usize) << 8) | (header[4] as usize)
    } else {
        (header[2] as usize) | ((header[3] as usize) << 8) | ((header[4] as usize) << 16)
    };
    let _num_idx = if big_endian {
        ((header[5] as usize) << 16) | ((header[6] as usize) << 8) | (header[7] as usize)
    } else {
        (header[5] as usize) | ((header[6] as usize) << 8) | ((header[7] as usize) << 16)
    };
    if indexed {
        return Err("indexed PRBM unsupported".into());
    }
    if num_verts > MAX_PRBM_VERTS {
        return Err(format!(
            "PRBM vertex count {num_verts} exceeds cap {MAX_PRBM_VERTS}"
        ));
    }
    let min_bytes = num_verts
        .checked_mul(12)
        .and_then(|v| v.checked_add(8))
        .ok_or_else(|| "PRBM vertex byte count overflow".to_string())?;
    if bytes.len() < min_bytes {
        return Err(format!(
            "PRBM too short for {num_verts} vertices: {} < {min_bytes}",
            bytes.len()
        ));
    }

    let mut off = 8usize;
    let mut attrs: HashMap<String, AttrData> = HashMap::new();

    for _ in 0..num_attrs {
        let name_start = off;
        let mut cursor = off;
        loop {
            let b = *take(bytes, cursor, 1)?
                .first()
                .ok_or_else(|| "PRBM attribute name missing NUL".to_string())?;
            if b == 0 {
                break;
            }
            cursor = cursor
                .checked_add(1)
                .ok_or_else(|| "PRBM attribute name offset overflow".to_string())?;
            if cursor.saturating_sub(name_start) > 256 {
                return Err("PRBM attribute name too long".into());
            }
        }
        let name_slice = take(bytes, name_start, cursor - name_start)?;
        let name = String::from_utf8_lossy(name_slice).to_string();
        off = cursor
            .checked_add(1)
            .ok_or_else(|| "PRBM attribute offset overflow".to_string())?;

        let af = *take(bytes, off, 1)?
            .first()
            .ok_or_else(|| "PRBM attribute flags missing".to_string())?;
        off = off
            .checked_add(1)
            .ok_or_else(|| "PRBM attribute offset overflow".to_string())?;
        let normalized = ((af >> 6) & 1) != 0;
        let card = (((af >> 4) & 3) + 1) as usize;
        let enc = af & 15;
        off = align4(off);

        let count = card
            .checked_mul(num_verts)
            .ok_or_else(|| format!("PRBM attribute {name} count overflow"))?;
        let parsed = match enc {
            1 => {
                // Float32
                let byte_len = count
                    .checked_mul(4)
                    .ok_or_else(|| format!("PRBM attribute {name} byte size overflow"))?;
                let data = take(bytes, off, byte_len)?;
                let mut v = Vec::with_capacity(count);
                for chunk in data.chunks_exact(4) {
                    let b = [chunk[0], chunk[1], chunk[2], chunk[3]];
                    let val = if big_endian {
                        f32::from_be_bytes(b)
                    } else {
                        f32::from_le_bytes(b)
                    };
                    v.push(val);
                }
                off = off
                    .checked_add(byte_len)
                    .ok_or_else(|| "PRBM attribute offset overflow".to_string())?;
                AttrData::F32(v)
            }
            3 => {
                // Int8
                let data = take(bytes, off, count)?;
                let mut v = Vec::with_capacity(count);
                for &byte in data {
                    let raw = byte as i8;
                    if normalized {
                        v.push((raw as f32 / 127.0).max(-1.0));
                    } else {
                        v.push(raw as f32);
                    }
                }
                off = off
                    .checked_add(count)
                    .ok_or_else(|| "PRBM attribute offset overflow".to_string())?;
                if normalized {
                    AttrData::I8Norm(v)
                } else {
                    AttrData::I8Raw(v)
                }
            }
            7 => {
                // Uint8
                let data = take(bytes, off, count)?;
                let mut v = Vec::with_capacity(count);
                for &byte in data {
                    if normalized {
                        v.push(byte as f32 / 255.0);
                    } else {
                        v.push(byte as f32);
                    }
                }
                off = off
                    .checked_add(count)
                    .ok_or_else(|| "PRBM attribute offset overflow".to_string())?;
                AttrData::U8Norm(v)
            }
            _ => return Err(format!("Unsupported attribute encoding {enc}")),
        };
        attrs.insert(name, parsed);
    }

    off = align4(off);
    let mut groups: Vec<(i32, usize, usize)> = Vec::new();
    while off < bytes.len() {
        let remaining = bytes.len() - off;
        if remaining < 4 {
            return Err(format!("PRBM truncated group table at offset {off}"));
        }
        let entry4 = take(bytes, off, 4)?;
        let mat_idx = read_i32_le(entry4, 0);
        if mat_idx == -1 {
            break;
        }
        if remaining < 12 {
            return Err(format!("PRBM truncated group entry at offset {off}"));
        }
        let entry = take(bytes, off, 12)?;
        let start_i = read_i32_le(entry, 4);
        let count_i = read_i32_le(entry, 8);
        if start_i < 0 || count_i < 0 {
            return Err(format!(
                "PRBM negative group range (start {start_i}, count {count_i})"
            ));
        }
        groups.push((mat_idx, start_i as usize, count_i as usize));
        off = off
            .checked_add(12)
            .ok_or_else(|| "PRBM group table offset overflow".to_string())?;
    }

    let get_slice = |k: &str| -> &[f32] {
        match attrs.get(k) {
            Some(AttrData::F32(v))
            | Some(AttrData::I8Norm(v))
            | Some(AttrData::U8Norm(v))
            | Some(AttrData::I8Raw(v)) => v.as_slice(),
            None => &[],
        }
    };

    let pos = get_slice("position");
    let required_pos = num_verts
        .checked_mul(3)
        .ok_or_else(|| "PRBM position size overflow".to_string())?;
    if !attrs.contains_key("position") {
        return Err("PRBM missing position attribute".into());
    }
    if pos.len() < required_pos {
        return Err(format!(
            "PRBM position attribute too short: {} < {required_pos}",
            pos.len()
        ));
    }
    let norm = get_slice("normal");
    let col = get_slice("color");
    let uv = get_slice("uv");
    let ao = get_slice("ao");
    let sun = get_slice("sunlight");
    let block = get_slice("blocklight");

    let mut vert_layer = vec![(0.0_f32, 1.0_f32); num_verts];
    for (mat_idx, start, count) in groups {
        let info = mat_lookup.get(&mat_idx).unwrap_or(&TextureAtlasLayerInfo {
            base_layer: 0,
            frame_count: 1,
            half_transparent: false,
        });
        let Some(raw_end) = start.checked_add(count) else {
            continue;
        };
        let end = raw_end.min(num_verts);
        if start >= end || start >= num_verts {
            continue;
        }
        for v in &mut vert_layer[start..end] {
            *v = (info.base_layer as f32, info.frame_count as f32);
        }
    }

    // Weld duplicate vertices: BlueMap emits non-indexed triangle soup where
    // each quad repeats two corners across its two triangles (6 -> 4 verts).
    // Indexed drawing cuts vertex shading and vertex fetch accordingly.
    let mut out: Vec<BlockVertex> = Vec::with_capacity(num_verts);
    let mut indices: Vec<u32> = Vec::with_capacity(num_verts);
    let mut weld: HashMap<[u8; 32], u32> = HashMap::with_capacity(num_verts);
    let mut aabb_min = Vec3::splat(f32::INFINITY);
    let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);

    for i in 0..num_verts {
        let wx = pos[i * 3] * scale_x + tile_world_x;
        let wy = pos[i * 3 + 1];
        let wz = pos[i * 3 + 2] * scale_z + tile_world_z;
        let p = Vec3::new(wx, wy, wz);
        aabb_min = aabb_min.min(p);
        aabb_max = aabb_max.max(p);

        let nx = norm.get(i * 3).copied().unwrap_or(0.0);
        let ny = norm.get(i * 3 + 1).copied().unwrap_or(1.0);
        let nz = norm.get(i * 3 + 2).copied().unwrap_or(0.0);

        let cr = col.get(i * 3).copied().unwrap_or(1.0);
        let cg = col.get(i * 3 + 1).copied().unwrap_or(1.0);
        let cb = col.get(i * 3 + 2).copied().unwrap_or(1.0);

        let u = uv.get(i * 2).copied().unwrap_or(0.0);
        let v = uv.get(i * 2 + 1).copied().unwrap_or(0.0);

        let enc_normal = |n: f32| (n.clamp(-1.0, 1.0) * 127.0).round() as i8;
        let enc_color = |c: f32| (c.clamp(0.0, 1.0) * 255.0).round() as u8;
        let ao_v = ao.get(i).copied().unwrap_or(1.0).clamp(0.0, 1.0);
        let sun_v = sun.get(i).copied().unwrap_or(15.0).clamp(0.0, 15.0) as u8;
        let block_v = block.get(i).copied().unwrap_or(0.0).clamp(0.0, 15.0) as u8;

        let vtx = BlockVertex {
            position: [wx, wy, wz],
            uv: [u, v],
            normal: [enc_normal(nx), enc_normal(ny), enc_normal(nz), 0],
            color: [enc_color(cr), enc_color(cg), enc_color(cb), 255],
            ao: (ao_v * 255.0).round() as u8,
            light: (sun_v & 0xF) | ((block_v & 0xF) << 4),
            tex_layer: vert_layer[i].0.clamp(0.0, 255.0) as u8,
            anim_frames: vert_layer[i].1.clamp(1.0, 255.0) as u8,
        };
        let key: [u8; 32] = bytemuck::cast(vtx);
        let idx = match weld.entry(key) {
            std::collections::hash_map::Entry::Occupied(e) => *e.get(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let idx = out.len() as u32;
                out.push(vtx);
                e.insert(idx);
                idx
            }
        };
        indices.push(idx);
    }

    Ok((out, indices, aabb_min, aabb_max))
}

fn decode_data_url_png(url: &str) -> Option<image::RgbaImage> {
    let b64 = url.split("base64,").nth(1)?;
    let bytes = base64::engine::general_purpose::STANDARD.decode(b64).ok()?;
    let img = image::load_from_memory(&bytes).ok()?;
    Some(img.to_rgba8())
}

pub fn load_bluemap_assets(dir: &Path) -> Result<BlueMapAssets, String> {
    let mut manifest: Manifest = serde_json::from_str(
        &fs::read_to_string(dir.join("manifest.json")).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    if manifest.origin.iter().any(|v| !v.is_finite()) {
        manifest.origin = default_origin();
    }
    if !manifest.yaw_deg.is_finite() {
        manifest.yaw_deg = 0.0;
    }
    if !manifest.pitch_deg.is_finite() {
        manifest.pitch_deg = 0.0;
    }

    let mut settings: SettingsJson = serde_json::from_str(
        &fs::read_to_string(dir.join("settings.json")).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    if !settings.ambient_light.is_finite() {
        settings.ambient_light = default_ambient();
    }
    for v in &mut settings.hires.tile_size {
        if !v.is_finite() || *v <= 0.0 {
            *v = 32.0;
        }
    }
    for v in &mut settings.hires.scale {
        if !v.is_finite() {
            *v = 1.0;
        }
    }
    for v in &mut settings.hires.translate {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    for v in &mut settings.lowres.tile_size {
        if !v.is_finite() || *v <= 0.0 {
            *v = 500.0;
        }
    }

    let textures_raw: Vec<Option<TextureEntry>> = serde_json::from_str(
        &fs::read_to_string(dir.join("textures.json")).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;

    // Pack all present textures into a 32x32 Texture2DArray
    let layer_size = 32u32;
    const MAX_ATLAS_LAYERS: u32 = 256;
    let mut atlas_rgba: Vec<u8> = Vec::new();
    let mut mat_lookup: HashMap<i32, TextureAtlasLayerInfo> = HashMap::new();
    let mut next_layer = 0u32;

    for (idx, maybe_entry) in textures_raw.iter().enumerate() {
        let Some(entry) = maybe_entry else {
            continue;
        };
        let Some(texture_url) = entry.texture.as_deref() else {
            continue;
        };
        let Some(rgba) = decode_data_url_png(texture_url) else {
            continue;
        };
        if rgba.width() == 0 || rgba.height() == 0 {
            continue;
        }
        let w = rgba.width();
        let h = rgba.height();
        let frames = if entry.animation.is_some() && h > w {
            (h / w).max(1).min(16)
        } else {
            1
        };
        if next_layer
            .checked_add(frames)
            .map(|n| n > MAX_ATLAS_LAYERS)
            .unwrap_or(true)
        {
            eprintln!("bluemap: skipping texture {idx}: atlas layer cap reached");
            continue;
        }

        let base_layer = next_layer;
        for f in 0..frames {
            let sub = image::imageops::crop_imm(&rgba, 0, f * w, w, w.min(h - f * w)).to_image();
            let resized = if sub.width() == layer_size && sub.height() == layer_size {
                sub
            } else {
                image::imageops::resize(&sub, layer_size, layer_size, FilterType::Nearest)
            };
            atlas_rgba.extend_from_slice(resized.as_raw());
            next_layer += 1;
        }

        mat_lookup.insert(
            idx as i32,
            TextureAtlasLayerInfo {
                base_layer,
                frame_count: frames,
                half_transparent: entry.half_transparent,
            },
        );
    }

    if next_layer == 0 {
        atlas_rgba.resize((layer_size * layer_size * 4) as usize, 255);
        next_layer = 1;
    }

    let mut hires_tiles = Vec::with_capacity(manifest.tiles.len());
    let mut hires_mask = vec![0u8; 32 * 32 * 4];

    for t in &manifest.tiles {
        if !is_safe_file_name(&t.file) {
            eprintln!("bluemap: skipping unsafe tile file {:?}", t.file);
            continue;
        }
        let p = dir.join("tiles").join(&t.file);
        let Ok(bytes) = fs::read(&p) else {
            continue;
        };
        let wx = t.tx as f32 * settings.hires.tile_size[0] + settings.hires.translate[0];
        let wz = t.tz as f32 * settings.hires.tile_size[1] + settings.hires.translate[1];
        if let Ok((vertices, indices, aabb_min, aabb_max)) = parse_prbm_vertices(
            &bytes,
            wx,
            wz,
            settings.hires.scale[0],
            settings.hires.scale[1],
            &mat_lookup,
        ) {
            if !vertices.is_empty() {
                let ix = t.tx.saturating_add(16);
                let iz = t.tz.saturating_add(16);
                if (0..32).contains(&ix) && (0..32).contains(&iz) {
                    let m = ((iz as usize) * 32 + (ix as usize)) * 4;
                    hires_mask[m] = 255;
                    hires_mask[m + 1] = 255;
                    hires_mask[m + 2] = 255;
                    hires_mask[m + 3] = 255;
                }
                // Split the triangle list into 4 quadrant sub-chunks by triangle
                // centroid, so frustum culling can drop whole quadrants of edge
                // tiles instead of drawing the full 32x32 tile.
                let center_x = wx + settings.hires.tile_size[0] * 0.5;
                let center_z = wz + settings.hires.tile_size[1] * 0.5;
                let mut buckets: [Vec<u32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
                for tri in indices.chunks(3) {
                    if tri.len() < 3 {
                        buckets[0].extend_from_slice(tri);
                        continue;
                    }
                    let (Some(&p0), Some(&p1), Some(&p2)) = (
                        vertices.get(tri[0] as usize),
                        vertices.get(tri[1] as usize),
                        vertices.get(tri[2] as usize),
                    ) else {
                        continue;
                    };
                    let p0 = p0.position;
                    let p1 = p1.position;
                    let p2 = p2.position;
                    let cx = (p0[0] + p1[0] + p2[0]) / 3.0;
                    let cz = (p0[2] + p1[2] + p2[2]) / 3.0;
                    let b = ((cx >= center_x) as usize) | (((cz >= center_z) as usize) << 1);
                    buckets[b].extend_from_slice(tri);
                }
                for bucket in buckets {
                    if bucket.is_empty() {
                        continue;
                    }
                    // Compact the bucket into its own vertex list.
                    let mut remap: HashMap<u32, u32> = HashMap::new();
                    let mut b_verts: Vec<BlockVertex> = Vec::new();
                    let mut b_idx: Vec<u32> = Vec::with_capacity(bucket.len());
                    for vi in bucket {
                        let Some(&vert) = vertices.get(vi as usize) else {
                            continue;
                        };
                        let n = match remap.entry(vi) {
                            std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                            std::collections::hash_map::Entry::Vacant(e) => {
                                let n = b_verts.len() as u32;
                                b_verts.push(vert);
                                e.insert(n);
                                n
                            }
                        };
                        b_idx.push(n);
                    }
                    let mut b_min = Vec3::splat(f32::INFINITY);
                    let mut b_max = Vec3::splat(f32::NEG_INFINITY);
                    for v in &b_verts {
                        let p3 = Vec3::new(v.position[0], v.position[1], v.position[2]);
                        b_min = b_min.min(p3);
                        b_max = b_max.max(p3);
                    }
                    hires_tiles.push(LoadedTileMesh {
                        tx: t.tx,
                        tz: t.tz,
                        world_pos: Vec3::new(wx, 0.0, wz),
                        tile_min_xz: [b_min.x, b_min.z],
                        tile_max_xz: [b_max.x, b_max.z],
                        aabb_min: b_min,
                        aabb_max: b_max,
                        vertices: b_verts,
                        indices: b_idx,
                    });
                }
                let _ = (aabb_min, aabb_max);
            }
        }
    }

    // Bake LOD1 lowres PNGs directly into CPU meshes (128x128 grid per 500x500 tile)
    let lowres_size = settings.lowres.tile_size[0];
    let mut lowres_tiles = Vec::new();
    for lt in &manifest.lowres {
        if !is_safe_file_name(&lt.file) {
            eprintln!("bluemap: skipping unsafe lowres file {:?}", lt.file);
            continue;
        }
        let p = dir.join("lowres").join(&lt.file);
        let Ok(img) = image::open(&p) else {
            continue;
        };
        let rgba = img.to_rgba8();
        let img_w = rgba.width() as i32;
        let img_h = rgba.height() as i32;
        if img_w < 2 || img_h < 2 {
            eprintln!("bluemap: skipping lowres tile {:?}: too small", lt.file);
            continue;
        }
        let max_x = (img_w - 1).max(0);
        let max_y = (img_h - 1).max(0);
        let max_yc = (img_h / 2 - 1).max(0);
        let coord = |v: f32, hi: i32| -> u32 {
            let raw: i64 = if v.is_finite() {
                v.round().clamp(i32::MIN as f32, i32::MAX as f32) as i64
            } else {
                0
            };
            raw.clamp(0, hi.max(0) as i64) as u32
        };

        let decode_height = |px: f32, pz: f32| -> f32 {
            let x = coord(px, max_x);
            let y = coord(pz.round() + (img_h / 2) as f32, max_y);
            let p = rgba.get_pixel(x, y);
            let h = (p[1] as i32) * 256 + (p[2] as i32);
            if h >= 32768 {
                -(65535 - h) as f32
            } else {
                h as f32
            }
        };

        let decode_color_and_light = |px: f32, pz: f32| -> ([f32; 3], f32) {
            let x = coord(px, max_x);
            let yc = coord(pz.round(), max_yc);
            let ym = coord(pz.round() + (img_h / 2) as f32, max_y);
            let c = rgba.get_pixel(x, yc);
            let m = rgba.get_pixel(x, ym);
            (
                [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0],
                m[0] as f32,
            )
        };

        // Native-resolution color map for the LOD1 mesh: top half RGB plus the
        // 0..15 blocklight from the bottom half's red channel in alpha.
        let tex_w = img_w as u32;
        let tex_h = (img_h / 2) as u32;
        let mut texture_rgba = Vec::with_capacity((tex_w as usize) * (tex_h as usize) * 4);
        for ty in 0..tex_h {
            for tx in 0..tex_w {
                let c = rgba.get_pixel(tx, ty);
                let m = rgba.get_pixel(tx, ty + tex_h);
                let bl = ((m[0] as u16) * 17).min(255) as u8;
                texture_rgba.extend_from_slice(&[c[0], c[1], c[2], bl]);
            }
        }
        let tex_wf = tex_w as f32;
        let tex_hf = tex_h as f32;

        // 256 segments over the 500-block tile (~2 blocks/cell) for relief;
        // per-block color detail comes from the texture above.
        let segs = 256usize;
        let mut vertices = Vec::with_capacity((segs + 1) * (segs + 1));
        let origin_x = lt.tx as f32 * lowres_size;
        let origin_z = lt.tz as f32 * lowres_size;

        for iz in 0..=segs {
            for ix in 0..=segs {
                let lx = 1.0 + (ix as f32 / segs as f32) * lowres_size;
                let lz = 1.0 + (iz as f32 / segs as f32) * lowres_size;
                let h = decode_height(lx, lz);
                let hx = decode_height(lx + 1.0, lz);
                let hz = decode_height(lx, lz + 1.0);
                let shade = (((h - hx) + (h - hz)) * 0.07).clamp(-0.26, 0.08);
                let (color, blocklight) = decode_color_and_light(lx, lz);

                let wy = h + 0.85 - lx * 0.0001 - lz * 0.0002;
                let mc_x = origin_x + lx;
                let mc_z = origin_z + lz;
                vertices.push(LowresVertex {
                    position: [mc_x, wy, mc_z],
                    color,
                    shade,
                    blocklight,
                    mc_xz: [mc_x, mc_z],
                    uv: [(lx + 0.5) / tex_wf, (lz + 0.5) / tex_hf],
                });
            }
        }

        let mut indices = Vec::with_capacity(segs * segs * 6);
        let mut chunks = Vec::new();
        let row = (segs + 1) as u32;
        // Split the grid into 32x32-cell chunks so the renderer can frustum-cull
        // parts of a 500-block tile (one whole-tile draw was mostly off-screen).
        const CHUNK: usize = 32;
        for cz in (0..segs).step_by(CHUNK) {
            for cx in (0..segs).step_by(CHUNK) {
                let index_start = indices.len() as u32;
                let mut c_min = Vec3::splat(f32::INFINITY);
                let mut c_max = Vec3::splat(f32::NEG_INFINITY);
                for iz in cz..(cz + CHUNK).min(segs) {
                    for ix in cx..(cx + CHUNK).min(segs) {
                        let a = iz as u32 * row + ix as u32;
                        let b = a + 1;
                        let c = a + row;
                        let d = c + 1;
                        indices.extend_from_slice(&[a, c, b, b, c, d]);
                        for vi in [a, b, c, d] {
                            let vp = Vec3::from_array(vertices[vi as usize].position);
                            c_min = c_min.min(vp);
                            c_max = c_max.max(vp);
                        }
                    }
                }
                chunks.push(LowresChunk {
                    index_start,
                    index_count: indices.len() as u32 - index_start,
                    aabb_min: c_min,
                    aabb_max: c_max,
                });
            }
        }

        lowres_tiles.push(LoadedLowresMesh {
            world_pos: Vec3::new(origin_x, 0.0, origin_z),
            vertices,
            indices,
            chunks,
            texture_width: tex_w,
            texture_height: tex_h,
            texture_rgba,
        });
    }

    Ok(BlueMapAssets {
        origin: manifest.origin,
        yaw_deg: manifest.yaw_deg,
        pitch_deg: manifest.pitch_deg,
        ambient_light: settings.ambient_light,
        layer_size,
        layer_count: next_layer,
        atlas_rgba,
        hires_tile_size: settings.hires.tile_size,
        hires_translate: settings.hires.translate,
        hires_tiles,
        lowres_tiles,
        hires_mask,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn loads_real_bluemap_assets_and_prbm_tile() {
        let dir = Path::new("assets/bluemap");
        if !dir.join("manifest.json").exists() {
            return;
        }
        let assets = load_bluemap_assets(dir).expect("load_bluemap_assets should succeed");
        assert!(!assets.hires_tiles.is_empty(), "expected hires tiles");
        assert!(!assets.lowres_tiles.is_empty(), "expected lowres tiles");
        assert!(assets.layer_count > 1, "expected atlas texture layers");

        let tile_path = dir.join("tiles/x-1_z2.prbm");
        let bytes = fs::read(&tile_path).expect("read x-1_z2.prbm");
        let (verts, indices, aabb_min, aabb_max) =
            parse_prbm_vertices(&bytes, -30.0, 66.0, 1.0, 1.0, &HashMap::new())
                .expect("parse x-1_z2.prbm");
        assert!(!verts.is_empty());
        assert_eq!(indices.len() % 3, 0);
        assert!(verts.len() <= indices.len());
        assert!(indices.iter().all(|&i| (i as usize) < verts.len()));
        assert!(aabb_max.x >= aabb_min.x);
        assert!(aabb_max.y >= aabb_min.y);
        assert!(aabb_max.z >= aabb_min.z);
    }

    #[test]
    fn take_helper_rejects_truncated_and_overflow() {
        let data = [1u8, 2, 3, 4];
        assert_eq!(take(&data, 0, 4).unwrap(), &data);
        assert_eq!(take(&data, 2, 2).unwrap(), &[3, 4]);
        assert!(take(&data, 3, 2).is_err());
        assert!(take(&data, 0, usize::MAX).is_err());
        assert!(take(&data, usize::MAX, 1).is_err());
    }

    #[test]
    fn parse_prbm_rejects_bad_headers_and_indexed_tiles() {
        assert!(parse_prbm_vertices(&[1, 0, 0, 0, 0, 0, 0, 0], 0.0, 0.0, 1.0, 1.0, &HashMap::new()).is_err());
        assert!(parse_prbm_vertices(&[0], 0.0, 0.0, 1.0, 1.0, &HashMap::new()).is_err());

        let indexed = [1u8, 0x80, 1, 0, 0, 3, 0, 0, 0];
        let err = match parse_prbm_vertices(&indexed, 0.0, 0.0, 1.0, 1.0, &HashMap::new()) {
            Err(e) => e,
            Ok(_) => panic!("indexed PRBM must be rejected"),
        };
        assert!(err.contains("indexed PRBM unsupported"), "err = {err}");

        // Too many vertices for the declared byte length.
        let huge_vertex_count = [1u8, 0, 0xff, 0xff, 0x3f, 0, 0, 0];
        assert!(parse_prbm_vertices(&huge_vertex_count, 0.0, 0.0, 1.0, 1.0, &HashMap::new()).is_err());

        // Attribute name without NUL terminator.
        let no_nul = [1u8, 1, 0, 0, 0, 0, 0, 0, b'p', b'o'];
        assert!(parse_prbm_vertices(&no_nul, 0.0, 0.0, 1.0, 1.0, &HashMap::new()).is_err());

        // Truncated real tile must return Err, not panic.
        let tile_path = Path::new("assets/bluemap/tiles/x-1_z2.prbm");
        if let Ok(bytes) = fs::read(tile_path) {
            for cut in [4usize, 8, 12, 64, bytes.len() / 2] {
                assert!(
                    parse_prbm_vertices(&bytes[..cut], 0.0, 0.0, 1.0, 1.0, &HashMap::new())
                        .is_err()
                );
            }
        }
    }

    #[test]
    fn manifest_file_name_helper_rejects_traversal() {
        assert!(is_safe_file_name("x-1_z2.prbm"));
        assert!(is_safe_file_name("lod1_x0_z0.png"));
        assert!(!is_safe_file_name(""));
        assert!(!is_safe_file_name("."));
        assert!(!is_safe_file_name(".."));
        assert!(!is_safe_file_name("../secret"));
        assert!(!is_safe_file_name("/etc/passwd"));
        assert!(!is_safe_file_name("sub/file"));
        assert!(!is_safe_file_name("sub\\file"));
        assert!(!is_safe_file_name("a\0b"));
    }

    #[test]
    fn manifest_and_settings_have_defaults() {
        let manifest: Manifest =
            serde_json::from_str(r#"{"tiles":[],"lowres":[]}"#).expect("manifest defaults");
        assert_eq!(manifest.origin, [0.0, 0.0, 0.0]);
        assert_eq!(manifest.yaw_deg, 0.0);
        let settings: SettingsJson =
            serde_json::from_str("{}").expect("settings defaults");
        assert_eq!(settings.ambient_light, 0.14);
        assert_eq!(settings.hires.tile_size, [32.0, 32.0]);
        assert_eq!(settings.lowres.tile_size, [500.0, 500.0]);
        let tex: TextureEntry = serde_json::from_str("{}").expect("texture defaults");
        assert!(tex.texture.is_none());
    }
}
