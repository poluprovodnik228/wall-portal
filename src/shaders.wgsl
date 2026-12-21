// ==================== Shared Scene Uniforms ====================
struct SceneUniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    eye_pos: vec4<f32>,       // xyz = eye_pos, w = time_sec
    sun_dir: vec4<f32>,       // xyz = sun_dir, w = sun_strength
    zenith_color: vec4<f32>,  // rgb = zenith, w = sunset_factor
    horizon_color: vec4<f32>, // rgb = horizon (also fogColor), w = ambient_light
    bluemap_meta: vec4<f32>,  // xy = camera_mc_xz, z = block_scale, w = shader_enabled
    lod: vec4<f32>,           // x = hires detail radius (blocks), y = tile size, zw = tile translate xz
    window_meta: vec4<f32>,   // x = aperture half width, y = aperture half height, z = wall depth, w = clip world at wall
    fog_params: vec4<f32>,    // x = fog distance scale
    village_mvp: mat4x4<f32>, // precomputed view_proj * model for the Village GLB
    village_light: vec4<f32>, // world sun direction rotated into model space
    village_up: vec4<f32>,    // world up rotated into model space
    bm_sun_col: vec4<f32>,    // BlueMap sun_col * sun_strength
    bm_sky_col: vec4<f32>,    // BlueMap sky_col * mix(0.25, 1, sun_strength)
    bm_night: vec4<f32>,      // BlueMap night ambient
    bm_sun_tint: vec4<f32>,   // BlueMap LOD1 sun tint
};

@group(0) @binding(0) var<uniform> scene: SceneUniforms;
// Village model pipeline binds its texture/sampler into group 0 (bindings 1/2),
// sharing the scene uniform at binding 0.
@group(0) @binding(1) var model_tex: texture_2d<f32>;
@group(0) @binding(2) var model_samp: sampler;

// Sky-matching fog color for a world-space position (same gradient as fs_sky).
fn fog_color_for(world_pos: vec3<f32>) -> vec3<f32> {
    let d = world_pos - scene.eye_pos.xyz;
    let len = length(d);
    let dir = select(vec3<f32>(0.0, 1.0, 0.0), d / max(len, 1e-6), len > 1e-6);
    let up = clamp(dir.y, 0.0, 1.0);
    return mix(scene.horizon_color.rgb, scene.zenith_color.rgb, pow(up, 0.52));
}

fn fog_amount(dist_blocks: f32) -> f32 {
    let scale = max(0.2, scene.fog_params.x);
    let t = clamp((dist_blocks - 35.0 * scale) / (260.0 * scale), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t) * 0.96;
}

// ==================== 1. BlueMap Hires Blocks ====================
@group(1) @binding(0) var atlas_tex: texture_2d_array<f32>;
@group(1) @binding(1) var atlas_samp: sampler;

struct BlockIn {
    @location(0) pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) normal: vec4<f32>,   // snorm8 xyz
    @location(3) color: vec4<f32>,    // unorm8 rgb
    // unorm8: x = ao, y = light (low nibble sun, high nibble block),
    //         z = tex_layer, w = anim_frames
    @location(4) extra: vec4<f32>,
};

struct BlockOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) col: vec3<f32>,
    @location(2) norm: vec3<f32>,
    @location(3) ao: f32,
    @location(4) sunlight: f32,
    @location(5) blocklight: f32,
    @location(6) fog_factor: f32,
    @location(7) layer: f32,
    @location(8) world_pos: vec3<f32>,
    @location(9) fog_col: vec3<f32>,
};

fn tone_map_soft(x: vec3<f32>) -> vec3<f32> {
    return (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
}

@vertex
fn vs_block(v: BlockIn) -> BlockOut {
    var out: BlockOut;
    let world_pos = scene.model * vec4<f32>(v.pos, 1.0);
    out.clip_pos = scene.view_proj * world_pos;

    let dist_blocks = length(world_pos.xyz - scene.eye_pos.xyz) / max(0.04, scene.bluemap_meta.z);
    out.fog_factor = fog_amount(dist_blocks);
    out.world_pos = world_pos.xyz;
    // Sample the sky-matching fog gradient per vertex (viewport rays vary
    // smoothly across a block face) instead of normalize+pow per pixel.
    out.fog_col = fog_color_for(world_pos.xyz);

    let light = u32(round(v.extra.y * 255.0));
    let frames = max(1.0, f32(u32(round(v.extra.w * 255.0))));
    let frame_idx = floor(scene.eye_pos.w * 8.0) % frames;

    out.uv = v.uv;
    out.col = v.color.rgb;
    out.norm = v.normal.xyz;
    out.ao = v.extra.x;
    out.sunlight = f32(light & 0xFu);
    out.blocklight = f32((light >> 4u) & 0xFu);
    out.layer = f32(u32(round(v.extra.z * 255.0))) + frame_idx;
    return out;
}

@fragment
fn fs_block(in: BlockOut) -> @location(0) vec4<f32> {
    // Sample before any discard so implicit derivatives stay in uniform flow.
    let layer_i = i32(round(in.layer));
    let tex = textureSample(atlas_tex, atlas_samp, in.uv, layer_i);
    // Nothing may appear between the viewer and the window plane.
    if (scene.window_meta.w > 0.5 && in.world_pos.z > -0.001) {
        discard;
    }
    if (tex.a <= 0.05) {
        discard;
    }

    let albedo = tex.rgb * in.col;
    let sun_strength = scene.sun_dir.w;

    if (scene.bluemap_meta.w > 0.5) {
        let sun_norm = in.sunlight / 15.0;
        // Light is rotated into model space on the CPU (village_light/up).
        let ndl = max(0.0, dot(in.norm, scene.village_light.xyz));
        let sky_bounce = 0.5 + 0.5 * dot(in.norm, scene.village_up.xyz);

        // Per-frame lighting constants come from the CPU (bm_* uniforms).
        let direct_light = (0.38 + 0.68 * ndl) * sun_norm;
        let sky_lit = scene.bm_sky_col.rgb * (0.28 + 0.28 * sky_bounce) * mix(0.35, 1.0, sun_norm);

        var torch_col = vec3<f32>(0.0);
        if (in.blocklight > 0.0) {
            let block_norm = in.blocklight / 15.0;
            let flicker = 0.96 + 0.04 * sin(scene.eye_pos.w * 7.0 + in.uv.x * 12.0);
            torch_col = vec3<f32>(1.35, 0.78, 0.32) * pow(block_norm, 1.35) * flicker;
        }

        var col = albedo * mix(1.0, in.ao, 0.85) * (scene.bm_sun_col.rgb * direct_light + sky_lit + scene.bm_night.rgb + torch_col);
        col = mix(col, tone_map_soft(col * 1.15), 0.55);
        col = mix(col, in.fog_col, in.fog_factor);
        return vec4<f32>(col, tex.a);
    } else {
        let light = mix(in.blocklight, max(in.sunlight, in.blocklight), sun_strength);
        let col = albedo * in.ao * mix(scene.horizon_color.w, 1.0, light / 15.0);
        return vec4<f32>(col, tex.a);
    }
}

// ==================== 2. BlueMap Lowres LOD1 ====================
@group(2) @binding(0) var hires_mask_tex: texture_2d<f32>;
@group(2) @binding(1) var hires_mask_samp: sampler;
@group(2) @binding(2) var lowres_color_tex: texture_2d<f32>;
@group(2) @binding(3) var lowres_color_samp: sampler;

struct LowresIn {
    @location(0) pos: vec3<f32>,
    @location(1) col: vec3<f32>,
    @location(2) shade: f32,
    @location(3) blocklight: f32,
    @location(4) mc_xz: vec2<f32>,
    @location(5) uv: vec2<f32>,
};

struct LowresOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) col: vec3<f32>,
    @location(1) shade: f32,
    @location(2) blocklight: f32,
    @location(3) mc_xz: vec2<f32>,
    @location(4) fog_factor: f32,
    @location(5) world_pos: vec3<f32>,
    @location(6) uv: vec2<f32>,
    @location(7) fog_col: vec3<f32>,
};

@vertex
fn vs_lowres(v: LowresIn) -> LowresOut {
    var out: LowresOut;
    let world_pos = scene.model * vec4<f32>(v.pos, 1.0);
    out.clip_pos = scene.view_proj * world_pos;

    let dist_blocks = length(world_pos.xyz - scene.eye_pos.xyz) / max(0.04, scene.bluemap_meta.z);
    out.fog_factor = fog_amount(dist_blocks);
    out.world_pos = world_pos.xyz;
    out.fog_col = fog_color_for(world_pos.xyz);

    out.col = v.col;
    out.shade = v.shade;
    out.blocklight = v.blocklight;
    out.mc_xz = v.mc_xz;
    out.uv = v.uv;
    return out;
}

@fragment
fn fs_lowres(in: LowresOut) -> @location(0) vec4<f32> {
    if (scene.window_meta.w > 0.5 && in.world_pos.z > -0.001) {
        discard;
    }
    let camera_xz = scene.bluemap_meta.xy;
    let tile_size = scene.lod.y;
    let tile_translate = vec2<f32>(scene.lod.z, scene.lod.w);
    let tile_coord = floor((in.mc_xz - tile_translate) / tile_size);
    let mask_uv = (tile_coord + vec2<f32>(16.0, 16.0) + 0.5) / 32.0;
    let mask_val = textureSampleLevel(hires_mask_tex, hires_mask_samp, clamp(mask_uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
    if (mask_uv.x >= 0.0 && mask_uv.x <= 1.0 && mask_uv.y >= 0.0 && mask_uv.y <= 1.0 && mask_val > 0.5) {
        // Hires blocks are drawn only for tiles within the detail radius; farther
        // tiles fall back to this baked LOD1 heightfield.
        let tile_min = tile_coord * tile_size + tile_translate;
        let tile_max = tile_min + vec2<f32>(tile_size, tile_size);
        let nearest = clamp(camera_xz, tile_min, tile_max);
        if (distance(camera_xz, nearest) <= scene.lod.x) {
            discard;
        }
    }

    // Per-block color + blocklight come from the native LOD1 map texture
    // (RGB = top-down color map, A = blocklight 0..15 scaled to 0..255).
    let tex_c = textureSampleLevel(
        lowres_color_tex,
        lowres_color_samp,
        clamp(in.uv, vec2<f32>(0.0), vec2<f32>(1.0)),
        0.0,
    );
    let bl15 = tex_c.a * 15.0;
    var color = tex_c.rgb + in.shade;
    let sun_strength = scene.sun_dir.w;

    if (scene.bluemap_meta.w > 0.5) {
        var warm_block = vec3<f32>(0.0);
        if (bl15 > 0.0) {
            warm_block = vec3<f32>(1.25, 0.72, 0.30) * pow(bl15 / 15.0, 1.3);
        }
        color = color * (scene.bm_sun_tint.rgb + warm_block);
        color = mix(color, in.fog_col, in.fog_factor);
    } else {
        let light = mix(bl15, 15.0, sun_strength);
        color *= mix(scene.horizon_color.w, 1.0, light / 15.0);
    }

    return vec4<f32>(color, 1.0);
}

// ==================== 3. Simple Colored Geometry (Ruins / Neon / Frame) ====================
struct SimpleIn {
    @location(0) pos: vec3<f32>,
    @location(1) norm: vec3<f32>,
    @location(2) col: vec3<f32>,
};

struct SimpleOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) col: vec3<f32>,
    @location(1) norm: vec3<f32>,
    @location(2) world_pos: vec3<f32>,
};

@vertex
fn vs_simple(v: SimpleIn) -> SimpleOut {
    var out: SimpleOut;
    let world_pos = scene.model * vec4<f32>(v.pos, 1.0);
    out.clip_pos = scene.view_proj * world_pos;
    out.col = v.col;
    out.norm = normalize((scene.model * vec4<f32>(v.norm, 0.0)).xyz);
    out.world_pos = world_pos.xyz;
    return out;
}

@fragment
fn fs_simple(in: SimpleOut) -> @location(0) vec4<f32> {
    if (scene.window_meta.w > 0.5 && in.world_pos.z > -0.001) {
        discard;
    }
    let ndl = max(0.0, dot(in.norm, scene.village_light.xyz));
    let lit = in.col * (0.42 + 0.65 * ndl);
    return vec4<f32>(lit, 1.0);
}

@fragment
fn fs_unlit(in: SimpleOut) -> @location(0) vec4<f32> {
    if (scene.window_meta.w > 0.5 && in.world_pos.z > -0.001) {
        discard;
    }
    return vec4<f32>(in.col, 1.0);
}

// Window wall / reveals. Uses the frame uniform (model = identity) so all
// positions are already in meters around the projected frame.
@fragment
fn fs_wall(in: SimpleOut) -> @location(0) vec4<f32> {
    let n = normalize(in.norm);
    let ap = vec2<f32>(max(scene.window_meta.x, 0.001), max(scene.window_meta.y, 0.001));
    let depth = max(0.03, scene.window_meta.z);
    let p = in.world_pos;

    if (n.z > 0.5) {
        // Front wall panel: dark matte with a contact shadow around the hole.
        let d = abs(p.xy) - ap;
        let dist = length(max(d, vec2<f32>(0.0)));
        let contact = exp(-dist * 9.0);
        let grain = (fract(sin(dot(p.xy, vec2<f32>(41.3, 289.1))) * 43758.55) - 0.5) * 0.012;
        var col = vec3<f32>(0.068, 0.066, 0.062) + grain;
        col *= 1.0 - 0.72 * contact;
        // Faint warm bounce right at the opening edge.
        col += vec3<f32>(0.055, 0.045, 0.032) * (1.0 - smoothstep(0.0, 0.12, dist));
        return vec4<f32>(col, 1.0);
    }

    // Reveal plane: plaster, shaded by normal and darkening into the wall so it
    // reads as a recess instead of a glowing edge.
    let zt = clamp(-p.z / depth, 0.0, 1.0);
    let facing = 0.45 + 0.55 * max(0.0, dot(n, scene.village_light.xyz));
    let base = vec3<f32>(0.44, 0.40, 0.34) * facing;
    let shade = mix(1.0, 0.16, zt * zt);
    var col = base * shade;
    // Soft light spilling in from the opening, only right at the front edge.
    col += vec3<f32>(0.075, 0.062, 0.042) * (1.0 - zt) * (1.0 - zt);
    return vec4<f32>(col, 1.0);
}

// Minecraft-style oak trim: procedural pixel textures for logs, planks and slabs.
// Vertex color is a material tag: R = log, G = planks, B = slab.
fn trim_hash(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

fn trim_pixel_uv(p: vec3<f32>, n: vec3<f32>) -> vec2<f32> {
    let an = abs(n);
    if (an.x >= an.y && an.x >= an.z) {
        return vec2<f32>(p.z, p.y);
    }
    if (an.y >= an.z) {
        return vec2<f32>(p.x, p.z);
    }
    return vec2<f32>(p.x, p.y);
}

fn trim_planks(uv: vec2<f32>) -> vec3<f32> {
    let texel = 0.0105;
    let q = floor(uv / texel);
    let b = floor(q.y / 4.0);
    let row = q.y - b * 4.0;
    let ux16 = q.x - floor(q.x / 16.0) * 16.0;
    let jraw = b * 7.0 + 3.0;
    let joint = jraw - floor(jraw / 16.0) * 16.0;
    var col = vec3<f32>(0.63, 0.50, 0.31);
    let bt = trim_hash(vec2<f32>(b, 3.0)) * 0.08 - 0.04;
    col += vec3<f32>(bt, bt * 0.9, bt * 0.7);
    let gr = trim_hash(q) * 0.06 - 0.03;
    col += vec3<f32>(gr, gr, gr);
    if (row < 0.5 || abs(ux16 - joint) < 0.5) {
        col = vec3<f32>(0.35, 0.26, 0.15);
    } else if (row > 2.5) {
        col += vec3<f32>(0.05, 0.042, 0.025);
    }
    return col;
}

fn trim_log(uv: vec2<f32>, n: vec3<f32>) -> vec3<f32> {
    let texel = 0.0105;
    let q = floor(uv / texel);
    if (abs(n.y) > 0.5) {
        // Cut log end: concentric pixel rings.
        let cx = q.x - floor(q.x / 16.0) * 16.0 - 7.5;
        let cy = q.y - floor(q.y / 16.0) * 16.0 - 7.5;
        let ring = floor(max(abs(cx), abs(cy)));
        var col = vec3<f32>(0.64, 0.51, 0.31);
        if (ring > 5.0) {
            col = vec3<f32>(0.34, 0.25, 0.15);
        } else {
            if (ring - 2.0 * floor(ring * 0.5) > 0.5) {
                col *= 0.80;
            }
        }
        return col;
    }
    // Bark: vertical pixel columns with darker grooves.
    let ux = q.x - floor(q.x / 16.0) * 16.0;
    let ct = trim_hash(vec2<f32>(ux, 1.0));
    var col = vec3<f32>(0.34, 0.25, 0.15);
    col += vec3<f32>(ct * 0.10 - 0.05, ct * 0.08 - 0.04, ct * 0.05 - 0.025);
    let gr = trim_hash(q) * 0.08 - 0.04;
    col += vec3<f32>(gr, gr * 0.9, gr * 0.7);
    if (ct > 0.78) {
        col *= 0.76;
    }
    return col;
}

@fragment
fn fs_trim(in: SimpleOut) -> @location(0) vec4<f32> {
    let n = normalize(in.norm);
    let uv = trim_pixel_uv(in.world_pos, n);
    var base = trim_planks(uv);
    if (in.col.r > 0.5) {
        base = trim_log(uv, n);
    }
    // Flat Minecraft-style per-face shading.
    let ndl = max(0.0, dot(n, scene.village_light.xyz));
    let face = 0.58 + 0.62 * ndl;
    return vec4<f32>(base * face, 1.0);
}

// ==================== 3b. Static GLB Model (Minecraft Village) ====================
struct ModelIn {
    @location(0) pos: vec3<f32>,
    @location(1) norm: vec4<f32>,  // snorm8 normal
    @location(2) uv: vec2<f32>,
};

struct ModelOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) shade: f32,
    @location(2) world_z: f32,
};

@vertex
fn vs_model(v: ModelIn) -> ModelOut {
    var out: ModelOut;
    // One precomputed MVP multiply per vertex, no world_pos varying needed.
    out.clip_pos = scene.village_mvp * vec4<f32>(v.pos, 1.0);
    // The w row of off_axis_view_proj is (0, 0, -1, eye.z): clip.w = eye.z - world.z,
    // independent of fov_scale and the model transform, so recover world_z without
    // a second MVP multiply per vertex.
    out.world_z = scene.eye_pos.z - out.clip_pos.w;
    // Lighting is computed per-vertex in model space: the constant world-space
    // sun/up vectors are rotated back into model space on the CPU each frame.
    // This drops a normal mat4 multiply per vertex (Village is vertex-bound on
    // UHD 620) and replaces the interpolated normal with a single shade float.
    let n = v.norm.xyz;
    let ndl = abs(dot(n, scene.village_light.xyz));
    let up = clamp(dot(n, scene.village_up.xyz), 0.0, 1.0);
    out.shade = 0.58 + 0.16 * up + 0.42 * ndl;
    out.uv = v.uv;
    return out;
}

@fragment
fn fs_model(in: ModelOut) -> @location(0) vec4<f32> {
    // Sample before discard to keep implicit derivatives in uniform flow.
    let tex = textureSample(model_tex, model_samp, in.uv);
    if (scene.window_meta.w > 0.5 && in.world_z > -0.001) {
        discard;
    }
    // The atlas uses alpha as a cutout (leaves, plants, windows): discard fully
    // transparent texels and render the rest opaque so no sorting is needed.
    if (tex.a < 0.5) {
        discard;
    }
    return vec4<f32>(tex.rgb * in.shade, 1.0);
}

// ==================== 4. Procedural Atmospheric SkyDome (Early-Z) ====================
struct SkyOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) dir: vec3<f32>,
};

fn hash21(p_in: vec2<f32>) -> f32 {
    var p = fract(p_in * vec2<f32>(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm_clouds(p: vec2<f32>) -> f32 {
    let q = mix(p, floor(p * 3.5) / 3.5, 0.35);
    return 0.55 * value_noise(q) + 0.30 * value_noise(q * 2.1 + 3.1) + 0.15 * value_noise(q * 4.3 + 7.7);
}

@vertex
fn vs_sky(@location(0) pos: vec3<f32>) -> SkyOut {
    var out: SkyOut;
    out.dir = normalize(pos);
    let world_pos = vec4<f32>(pos * 80.0 + scene.eye_pos.xyz, 1.0);
    let clip = scene.view_proj * world_pos;
    // Place on far depth plane (z/w = 1.0) so hardware Early-Z skips occluded sky pixels
    out.clip_pos = vec4<f32>(clip.xy, clip.w, clip.w);
    return out;
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    let dir = normalize(in.dir);
    let up = clamp(dir.y, 0.0, 1.0);
    let sun_strength = scene.sun_dir.w;
    let sunset = scene.zenith_color.w;

    var col = mix(scene.horizon_color.rgb, scene.zenith_color.rgb, pow(up, 0.52));

    let sun_dot = max(0.0, dot(dir, scene.sun_dir.xyz));
    let halo_col = mix(vec3<f32>(1.0, 0.52, 0.24), vec3<f32>(1.0, 0.92, 0.78), smoothstep(0.2, 0.8, sun_strength));
    let horizon_band = pow(1.0 - up, 3.0);
    col += halo_col * pow(sun_dot, 5.0) * (0.28 + 0.55 * sunset) * (0.4 + 0.6 * horizon_band);

    let sun_vis = smoothstep(-0.08, 0.12, scene.sun_dir.y);
    let sun_disc = smoothstep(0.9986, 0.9994, sun_dot);
    let sun_corona = pow(sun_dot, 64.0) * 0.6;
    col += halo_col * (sun_disc * 2.4 + sun_corona) * sun_vis;

    let star_vis = (1.0 - smoothstep(0.05, 0.40, sun_strength)) * smoothstep(0.04, 0.35, dir.y);
    if (star_vis > 0.001) {
        let star_grid = floor(dir.xz / (dir.y + 0.35) * 95.0);
        let star_rand = hash21(star_grid);
        if (star_rand > 0.985) {
            let twinkle = 0.65 + 0.35 * sin(scene.eye_pos.w * 2.2 + star_rand * 80.0);
            col += vec3<f32>(0.88, 0.93, 1.0) * star_vis * twinkle * (star_rand - 0.985) * 60.0;
        }
    }

    if (dir.y > 0.015) {
        let cloud_uv = dir.xz / (dir.y + 0.18) * 1.45 + vec2<f32>(scene.eye_pos.w * 0.018, scene.eye_pos.w * 0.006);
        let c = fbm_clouds(cloud_uv);
        let cloud_mask = smoothstep(0.50, 0.74, c) * smoothstep(0.015, 0.14, dir.y);
        let cloud_base = mix(vec3<f32>(0.14, 0.19, 0.32), vec3<f32>(0.96, 0.97, 0.99), smoothstep(0.08, 0.75, sun_strength));
        let cloud_sun = mix(cloud_base, vec3<f32>(1.0, 0.68, 0.44), sunset * 0.75);
        let cloud_lit = mix(cloud_sun * 0.78, cloud_sun, smoothstep(0.50, 0.78, c));
        col = mix(col, cloud_lit, cloud_mask * 0.85);
    }

    return vec4<f32>(col, 1.0);
}

// ==================== 5. Weather Billboard Particles ====================
struct WeatherUniforms {
    velocity: vec4<f32>, // xyz = vel, w = size
    color: vec4<f32>,    // rgb = col, a = opacity
    sway: vec4<f32>,     // x = sway, y = time, zw = half width/height of portal
};

@group(3) @binding(0) var<uniform> weather: WeatherUniforms;

struct WeatherOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) quad_uv: vec2<f32>,
};

@vertex
fn vs_weather(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> WeatherOut {
    var out: WeatherOut;
    let fi = f32(iid);
    let hw = max(0.3, weather.sway.z);
    let hh = max(0.3, weather.sway.w);
    let span_x = hw * 2.0;
    let span_y = hh * 2.0;
    let rx = fract(sin(fi * 12.9898) * 43758.5453) * span_x - hw;
    let ry = fract(sin(fi * 78.233) * 24634.6345) * span_y - hh;
    let rz = -0.08 - fract(sin(fi * 37.719) * 18341.231) * 3.2;

    let t = weather.sway.y;
    var p = vec3<f32>(rx, ry, rz) + weather.velocity.xyz * t;
    p.x += sin(t * 1.4 + fi) * weather.sway.x;
    p.x = ((p.x + hw) % span_x + span_x) % span_x - hw;
    p.y = ((p.y + hh) % span_y + span_y) % span_y - hh;

    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0)
    );
    let corner = corners[vid % 6u];
    let sz = weather.velocity.w;
    let world = vec4<f32>(p + vec3<f32>(corner.x * sz, corner.y * sz, 0.0), 1.0);
    out.clip_pos = scene.view_proj * world;
    out.quad_uv = corner * 0.5 + 0.5;
    return out;
}

@fragment
fn fs_weather(in: WeatherOut) -> @location(0) vec4<f32> {
    let d = in.quad_uv - 0.5;
    let r = dot(d, d);
    if (r > 0.25) {
        discard;
    }
    let alpha = (1.0 - smoothstep(0.04, 0.25, r)) * weather.color.a;
    return vec4<f32>(weather.color.rgb, alpha);
}

// ==================== 5b. Glass Pane ====================
struct GlassOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world_pos: vec3<f32>,
};

@vertex
fn vs_glass(v: SimpleIn) -> GlassOut {
    var out: GlassOut;
    let world_pos = scene.model * vec4<f32>(v.pos, 1.0);
    out.clip_pos = scene.view_proj * world_pos;
    out.world_pos = world_pos.xyz;
    let ap = vec2<f32>(max(scene.window_meta.x, 0.001), max(scene.window_meta.y, 0.001));
    out.uv = clamp(world_pos.xy / (2.0 * ap) + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
    return out;
}

@fragment
fn fs_glass(in: GlassOut) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let t = scene.eye_pos.w;
    let eye = scene.eye_pos.xyz;

    // Reflection direction for a flat pane (normal +z), used for the sheen.
    let view = normalize(eye - in.world_pos);
    let refl = vec3<f32>(view.xy, -view.z);

    // Broad diagonal sheen that slides with the eye position.
    let band = uv.x * 0.85 + (1.0 - uv.y) * 1.15;
    let band_center = 0.60 + refl.x * 0.55 + refl.y * 0.30;
    let sheen = 1.0 - smoothstep(0.0, 0.30, abs(band - band_center));
    let sheen2 = (1.0 - smoothstep(0.0, 0.14, abs(band - band_center - 0.26))) * 0.5;

    // Cheap dirt: two octaves, stronger towards the corners.
    let n1 = value_noise(uv * vec2<f32>(7.0, 9.0) + 3.7);
    let n2 = value_noise(uv * vec2<f32>(17.0, 21.0) - 1.3);
    let dirt = smoothstep(0.52, 0.95, n1 * 0.6 + n2 * 0.4);
    let edge = smoothstep(0.55, 1.05, length((uv - 0.5) * vec2<f32>(1.7, 1.4)));
    let grime = dirt * (0.30 + 0.70 * edge);

    // Droplets on an animated hash grid.
    let cell = uv * vec2<f32>(14.0, 20.0);
    let id = floor(cell);
    let f = fract(cell) - 0.5;
    let rnd = hash21(id);
    let drop_y = fract(rnd * 7.13 + t * (0.03 + rnd * 0.05));
    let drop = (1.0 - smoothstep(0.0, 0.34, length(f - vec2<f32>((rnd - 0.5) * 0.35, (drop_y - 0.5) * 0.55))))
        * step(0.72, rnd);

    // Vertical run-off streaks.
    let sx = uv.x * 11.0;
    let sid = floor(sx);
    let srnd = hash21(vec2<f32>(sid, 1.7));
    let streak = pow(max(0.0, 1.0 - abs(fract(sx) - 0.5) * 2.0), 8.0)
        * smoothstep(0.15, 0.95, uv.y + srnd * 0.3)
        * step(0.45, srnd);

    // Rain makes drops and streaks heavier; snow is weaker.
    let rain = 1.0 - smoothstep(-1.0, -0.15, weather.velocity.y);
    let wet = 0.35 + 0.65 * rain;

    let cond = smoothstep(0.45, 1.05, (1.0 - uv.y) * 1.05 + abs(uv.x - 0.5) * 0.55);

    var alpha = 0.032
        + sheen * 0.050
        + sheen2 * 0.020
        + grime * 0.050
        + cond * 0.020
        + (drop * 0.075 + streak * 0.035) * wet;
    alpha = clamp(alpha, 0.02, 0.18);

    let sky_tint = mix(vec3<f32>(0.52, 0.62, 0.78), scene.horizon_color.rgb, 0.45);
    let glass_col = mix(vec3<f32>(0.26, 0.32, 0.40), vec3<f32>(1.0), clamp(sheen * 0.75 + sheen2 * 0.5, 0.0, 1.0));
    var col = glass_col * (0.70 + 0.30 * uv.y) + sky_tint * 0.16;
    col = mix(col, vec3<f32>(0.52, 0.55, 0.57), grime * 0.55);
    col = mix(col, vec3<f32>(0.70, 0.74, 0.78), cond * 0.45);
    return vec4<f32>(col, alpha);
}

// ==================== 6. Projection Mapper Pass ====================
struct MapperUniforms {
    homography: mat3x3<f32>,
    input_rect: vec4<f32>,
    params: vec4<f32>,  // x=feather, y=brightness, z=vignette, w=warmth
    flags: vec4<f32>,   // x=show_grid, y=align_mask, z=is_selected, w=surface_is_srgb
    extra: vec4<f32>,   // x=is_mask, y=opacity, z=flip_mask (bit0=X, bit1=Y), w=rot_quadrants (0..3)
    markers: vec4<f32>, // x=show_markers, y=half_u, z=half_v, w=centre_x
    markers2: vec4<f32>,// x=centre_y
};

fn eval_fiducial_4x4(lu: f32, lv: f32, code: u32) -> f32 {
    let cx = clamp(i32(floor(lu * 8.0)), 0, 7);
    let cy = clamp(i32(floor(lv * 8.0)), 0, 7);
    if (cx == 0 || cx == 7 || cy == 0 || cy == 7) {
        return 1.0; // white quiet zone
    }
    if (cx == 1 || cx == 6 || cy == 1 || cy == 6) {
        return 0.0; // black border
    }
    let c = cx - 2;
    let r = cy - 2;
    let shift = 15u - u32(r * 4 + c);
    return f32((code >> shift) & 1u);
}

@group(0) @binding(0) var scene_tex: texture_2d<f32>;
@group(0) @binding(1) var scene_samp: sampler;
@group(0) @binding(2) var<uniform> mp: MapperUniforms;

struct MapperOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) screen_pos: vec2<f32>,
};

@vertex
fn vs_mapper(@location(0) pos: vec2<f32>, @location(1) uv: vec2<f32>) -> MapperOut {
    var out: MapperOut;
    out.clip_pos = vec4<f32>(pos, 0.0, 1.0);
    out.screen_pos = uv;
    return out;
}

@fragment
fn fs_mapper(in: MapperOut) -> @location(0) vec4<f32> {
    let proj = mp.homography * vec3<f32>(in.screen_pos, 1.0);
    if (abs(proj.z) < 1e-5) {
        discard;
    }
    let quad_uv = proj.xy / proj.z;
    if (quad_uv.x < -0.002 || quad_uv.x > 1.002 || quad_uv.y < -0.002 || quad_uv.y > 1.002) {
        discard;
    }
    let clamped_uv = clamp(quad_uv, vec2<f32>(0.0), vec2<f32>(1.0));

    if (mp.flags.y > 0.5) {
        let fw = max(fwidth(clamped_uv), vec2<f32>(0.0005));
        let edge_px = min(clamped_uv, 1.0 - clamped_uv) / fw;
        let border = 1.0 - smoothstep(1.2, 2.4, min(edge_px.x, edge_px.y));
        var line_col = mix(vec3<f32>(0.93), vec3<f32>(0.90, 0.63, 0.25), mp.flags.z);
        var out_col = line_col * border;
        if (mp.flags.w > 0.5) {
            out_col = pow(max(out_col, vec3<f32>(0.0)), vec3<f32>(2.2));
        }
        return vec4<f32>(out_col, 1.0);
    }

    var color = vec3<f32>(0.0);
    var alpha = mp.extra.y;
    let feather = mp.params.x;
    if (feather > 0.001) {
        let fx = smoothstep(0.0, feather, clamped_uv.x) * smoothstep(0.0, feather, 1.0 - clamped_uv.x);
        let fy = smoothstep(0.0, feather, clamped_uv.y) * smoothstep(0.0, feather, 1.0 - clamped_uv.y);
        alpha *= fx * fy;
    }

    if (mp.extra.x > 0.5) {
        // Black occlusion mask surface
        if (mp.flags.x > 0.5) {
            let stripe = step(0.88, fract((clamped_uv.x + clamped_uv.y) * 14.0));
            color = mix(vec3<f32>(0.03, 0.01, 0.01), vec3<f32>(0.85, 0.25, 0.25), stripe * 0.55);
        }
    } else {
        var sample_uv = clamped_uv;
        let flip = u32(round(mp.extra.z));
        if ((flip & 1u) != 0u) {
            sample_uv.x = 1.0 - sample_uv.x;
        }
        if ((flip & 2u) != 0u) {
            sample_uv.y = 1.0 - sample_uv.y;
        }
        let rot = u32(round(mp.extra.w)) & 3u;
        if (rot == 1u) {
            sample_uv = vec2<f32>(1.0 - sample_uv.y, sample_uv.x);
        } else if (rot == 2u) {
            sample_uv = vec2<f32>(1.0 - sample_uv.x, 1.0 - sample_uv.y);
        } else if (rot == 3u) {
            sample_uv = vec2<f32>(sample_uv.y, 1.0 - sample_uv.x);
        }

        let scene_uv = mp.input_rect.xy + sample_uv * mp.input_rect.zw;
        // The scene target has a single mip level; explicit LOD avoids
        // implicit-derivative sampling after the early discards above.
        let tex_col = textureSampleLevel(scene_tex, scene_samp, scene_uv, 0.0);
        color = tex_col.rgb * mp.params.y;

        let warmth = mp.params.w;
        if (abs(warmth) > 0.001) {
            color.r *= 1.0 + warmth * 0.35;
            color.b *= 1.0 - warmth * 0.35;
        }

        let vignette = mp.params.z;
        if (vignette > 0.001) {
            let edge_dist = min(clamped_uv, 1.0 - clamped_uv);
            let edge_mask = smoothstep(0.0, 0.14, min(edge_dist.x, edge_dist.y));
            color *= mix(1.0 - vignette, 1.0, edge_mask);
        }

        if (mp.flags.x > 0.5) {
            // MadMapper-style calibration grid + diagonal X + center crosshair + border
            let grid_coord = clamped_uv * vec2<f32>(8.0, 6.0);
            let grid = abs(fract(grid_coord - 0.5) - 0.5) / max(fwidth(grid_coord), vec2<f32>(0.0001));
            let line = 1.0 - min(min(grid.x, grid.y), 1.0);

            let fw = max(fwidth(clamped_uv), vec2<f32>(0.0005));
            let edge_px = min(clamped_uv, 1.0 - clamped_uv) / fw;
            let border = 1.0 - smoothstep(1.0, 2.2, min(edge_px.x, edge_px.y));

            let d1 = abs(clamped_uv.x - clamped_uv.y) / max(length(fw), 0.0005);
            let d2 = abs(clamped_uv.x + clamped_uv.y - 1.0) / max(length(fw), 0.0005);
            let diag = 1.0 - smoothstep(0.8, 1.8, min(d1, d2));

            let grid_col = mix(vec3<f32>(0.78, 0.78, 0.82), vec3<f32>(0.90, 0.63, 0.25), mp.flags.z);
            color = mix(color * 0.70, grid_col, max(line * 0.55, diag * 0.38));
            color = mix(color, grid_col, border * 0.95);

            let center_dist = abs(clamped_uv - 0.5) / max(fwidth(clamped_uv), vec2<f32>(0.0001));
            let arm_x = step(center_dist.y, 0.85) * step(abs(clamped_uv.x - 0.5), 0.05);
            let arm_y = step(center_dist.x, 0.85) * step(abs(clamped_uv.y - 0.5), 0.065);
            let cross_mask = max(arm_x, arm_y);
            color = mix(color, vec3<f32>(0.96, 0.96, 0.96), cross_mask * 0.92);
        }

        if (mp.markers.x > 0.5) {
            // Four ~21 cm fiducials centred at (+-67, +-32) cm from the portal
            // centre (layout shared with renderer.rs marker_layout_uv,
            // tracker.html getMarkerWallCorners and /markers).
            let hu = mp.markers.y;
            let hv = mp.markers.z;
            let cu = mp.markers.w;
            let cv = mp.markers2.x;
            let u = clamped_uv.x;
            let v = clamped_uv.y;
            // v grows downwards: the top row is at 0.5 - cv.
            var code = 0u;
            var u0 = 0.0;
            var v0 = 0.0;
            if (u >= 0.5 - cu - hu && u <= 0.5 - cu + hu && v >= 0.5 - cv - hv && v <= 0.5 - cv + hv) {
                code = 0x103fu; u0 = 0.5 - cu - hu; v0 = 0.5 - cv - hv;
            } else if (u >= 0.5 + cu - hu && u <= 0.5 + cu + hu && v >= 0.5 - cv - hv && v <= 0.5 - cv + hv) {
                code = 0x11c7u; u0 = 0.5 + cu - hu; v0 = 0.5 - cv - hv;
            } else if (u >= 0.5 + cu - hu && u <= 0.5 + cu + hu && v >= 0.5 + cv - hv && v <= 0.5 + cv + hv) {
                code = 0x11f8u; u0 = 0.5 + cu - hu; v0 = 0.5 + cv - hv;
            } else if (u >= 0.5 - cu - hu && u <= 0.5 - cu + hu && v >= 0.5 + cv - hv && v <= 0.5 + cv + hv) {
                code = 0x164bu; u0 = 0.5 - cu - hu; v0 = 0.5 + cv - hv;
            }
            if (code != 0u) {
                let m = eval_fiducial_4x4((u - u0) / (2.0 * hu), (v - v0) / (2.0 * hv), code);
                color = vec3<f32>(m);
                alpha = 1.0;
            }
        }
    }

    if (mp.flags.w > 0.5) {
        color = pow(max(color, vec3<f32>(0.0)), vec3<f32>(2.2));
    }

    return vec4<f32>(color, alpha);
}
