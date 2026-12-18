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
    pub origin: [f32; 3],
    #[serde(rename = "yawDeg")]
    pub yaw_deg: f32,
    #[serde(rename = "pitchDeg")]
    pub pitch_deg: f32,
    pub tiles: Vec<HiresTileEntry>,
    pub lowres: Vec<LowresTileEntry>,
}

#[derive(Deserialize)]
pub struct HiresTileEntry {
    pub tx: i32,
    pub tz: i32,
    pub file: String,
}

#[derive(Deserialize)]
pub struct LowresTileEntry {
    pub tx: i32,
    pub tz: i32,
    pub file: String,
}

#[derive(Deserialize)]
struct TextureEntry {
    texture: String,
    #[serde(rename = "halfTransparent", default)]
    half_transparent: bool,
    animation: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct SettingsJson {
    #[serde(rename = "ambientLight", default = "default_ambient")]
    ambient_light: f32,
    hires: HiresSettings,
    lowres: LowresSettings,
}

fn default_ambient() -> f32 {
    0.14
}

#[derive(Deserialize)]
struct HiresSettings {
    #[serde(rename = "tileSize")]
    tile_size: [f32; 2],
    scale: [f32; 2],
    translate: [f32; 2],
}

#[derive(Deserialize)]
struct LowresSettings {
    #[serde(rename = "tileSize")]
    tile_size: [f32; 2],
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

fn read_i32_le(data: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

pub fn parse_prbm_vertices(
    bytes: &[u8],
    tile_world_x: f32,
    tile_world_z: f32,
    scale_x: f32,
    scale_z: f32,
    mat_lookup: &HashMap<i32, TextureAtlasLayerInfo>,
) -> Result<(Vec<BlockVertex>, Vec<u32>, Vec3, Vec3), String> {
    if bytes.len() < 8 {
        return Err("PRBM too short".into());
    }
    if bytes[0] != 1 {
        return Err(format!("Unsupported PRBM version {}", bytes[0]));
    }
    let flags = bytes[1];
    let indexed = ((flags >> 7) & 1) != 0;
    let index32 = ((flags >> 6) & 1) != 0;
    let big_endian = ((flags >> 5) & 1) != 0;
    let num_attrs = (flags & 31) as usize;

    let num_verts = if big_endian {
        ((bytes[2] as usize) << 16) | ((bytes[3] as usize) << 8) | (bytes[4] as usize)
    } else {
        (bytes[2] as usize) | ((bytes[3] as usize) << 8) | ((bytes[4] as usize) << 16)
    };
    let num_idx = if big_endian {
        ((bytes[5] as usize) << 16) | ((bytes[6] as usize) << 8) | (bytes[7] as usize)
    } else {
        (bytes[5] as usize) | ((bytes[6] as usize) << 8) | ((bytes[7] as usize) << 16)
    };

    let mut off = 8usize;
    let mut attrs: HashMap<String, AttrData> = HashMap::new();

    for _ in 0..num_attrs {
        let start = off;
        while off < bytes.len() && bytes[off] != 0 {
            off += 1;
        }
        let name = String::from_utf8_lossy(&bytes[start..off]).to_string();
        off += 1;

        let af = bytes[off];
        off += 1;
        let normalized = ((af >> 6) & 1) != 0;
        let card = (((af >> 4) & 3) + 1) as usize;
        let enc = af & 15;
        off = align4(off);

        let count = card * num_verts;
        let parsed = match enc {
            1 => {
                // Float32
                let mut v = Vec::with_capacity(count);
                for i in 0..count {
                    let b = &bytes[off + i * 4..off + i * 4 + 4];
                    let val = if big_endian {
                        f32::from_be_bytes([b[0], b[1], b[2], b[3]])
                    } else {
                        f32::from_le_bytes([b[0], b[1], b[2], b[3]])
                    };
                    v.push(val);
                }
                off += count * 4;
                AttrData::F32(v)
            }
            3 => {
                // Int8
                let mut v = Vec::with_capacity(count);
                for i in 0..count {
                    let raw = bytes[off + i] as i8;
                    if normalized {
                        v.push((raw as f32 / 127.0).max(-1.0));
                    } else {
                        v.push(raw as f32);
                    }
                }
                off += count;
                if normalized {
                    AttrData::I8Norm(v)
                } else {
                    AttrData::I8Raw(v)
                }
            }
            7 => {
                // Uint8
                let mut v = Vec::with_capacity(count);
                for i in 0..count {
                    let raw = bytes[off + i];
                    if normalized {
                        v.push(raw as f32 / 255.0);
                    } else {
                        v.push(raw as f32);
                    }
                }
                off += count;
                AttrData::U8Norm(v)
            }
            _ => return Err(format!("Unsupported attribute encoding {enc}")),
        };
        attrs.insert(name, parsed);
    }

    if indexed {
        off = align4(off);
        let bpe = if index32 { 4 } else { 2 };
        off += num_idx * bpe;
    }

    off = align4(off);
    let mut groups = Vec::new();
    while off + 4 <= bytes.len() {
        let mat_idx = read_i32_le(bytes, off);
        if mat_idx == -1 {
            break;
        }
        let start = read_i32_le(bytes, off + 4) as usize;
        let count = read_i32_le(bytes, off + 8) as usize;
        groups.push((mat_idx, start, count));
        off += 12;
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
        let end = (start + count).min(num_verts);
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
    let manifest: Manifest = serde_json::from_str(
        &fs::read_to_string(dir.join("manifest.json")).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;

    let settings: SettingsJson = serde_json::from_str(
        &fs::read_to_string(dir.join("settings.json")).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;

    let textures_raw: Vec<Option<TextureEntry>> = serde_json::from_str(
        &fs::read_to_string(dir.join("textures.json")).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;

    // Pack all present textures into a 32x32 Texture2DArray
    let layer_size = 32u32;
    let mut atlas_rgba: Vec<u8> = Vec::new();
    let mut mat_lookup: HashMap<i32, TextureAtlasLayerInfo> = HashMap::new();
    let mut next_layer = 0u32;

    for (idx, maybe_entry) in textures_raw.iter().enumerate() {
        let Some(entry) = maybe_entry else {
            continue;
        };
        let Some(rgba) = decode_data_url_png(&entry.texture) else {
            continue;
        };
        let w = rgba.width().max(1);
        let h = rgba.height().max(1);
        let frames = if entry.animation.is_some() && h > w {
            (h / w).max(1).min(16)
        } else {
            1
        };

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
                let ix = t.tx + 16;
                let iz = t.tz + 16;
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
                    let p0 = vertices[tri[0] as usize].position;
                    let p1 = vertices[tri[1] as usize].position;
                    let p2 = vertices[tri[2] as usize].position;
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
                        let n = match remap.entry(vi) {
                            std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                            std::collections::hash_map::Entry::Vacant(e) => {
                                let n = b_verts.len() as u32;
                                b_verts.push(vertices[vi as usize]);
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
        let p = dir.join("lowres").join(&lt.file);
        let Ok(img) = image::open(&p) else {
            continue;
        };
        let rgba = img.to_rgba8();
        let img_w = rgba.width() as i32;
        let img_h = rgba.height() as i32;

        let decode_height = |px: f32, pz: f32| -> f32 {
            let x = (px.round() as i32).clamp(0, img_w - 1) as u32;
            let y = ((pz.round() as i32) + img_h / 2).clamp(0, img_h - 1) as u32;
            let p = rgba.get_pixel(x, y);
            let h = (p[1] as i32) * 256 + (p[2] as i32);
            if h >= 32768 {
                -(65535 - h) as f32
            } else {
                h as f32
            }
        };

        let decode_color_and_light = |px: f32, pz: f32| -> ([f32; 3], f32) {
            let x = (px.round() as i32).clamp(0, img_w - 1) as u32;
            let yc = (pz.round() as i32).clamp(0, img_h / 2 - 1) as u32;
            let ym = ((pz.round() as i32) + img_h / 2).clamp(0, img_h - 1) as u32;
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
        let mut texture_rgba = Vec::with_capacity((tex_w * tex_h * 4) as usize);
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
}
