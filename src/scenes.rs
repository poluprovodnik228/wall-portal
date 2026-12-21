use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SimpleVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
}

fn push_box(
    verts: &mut Vec<SimpleVertex>,
    cx: f32,
    cy: f32,
    cz: f32,
    sx: f32,
    sy: f32,
    sz: f32,
    color: [f32; 3],
    top_color: Option<[f32; 3]>,
) {
    let hx = sx * 0.5;
    let hy = sy * 0.5;
    let hz = sz * 0.5;

    let faces: [([f32; 3], [[f32; 3]; 4], [f32; 3]); 6] = [
        // +Z front
        (
            [0.0, 0.0, 1.0],
            [
                [cx - hx, cy - hy, cz + hz],
                [cx + hx, cy - hy, cz + hz],
                [cx + hx, cy + hy, cz + hz],
                [cx - hx, cy + hy, cz + hz],
            ],
            color,
        ),
        // -Z back
        (
            [0.0, 0.0, -1.0],
            [
                [cx + hx, cy - hy, cz - hz],
                [cx - hx, cy - hy, cz - hz],
                [cx - hx, cy + hy, cz - hz],
                [cx + hx, cy + hy, cz - hz],
            ],
            color,
        ),
        // +X right
        (
            [1.0, 0.0, 0.0],
            [
                [cx + hx, cy - hy, cz + hz],
                [cx + hx, cy - hy, cz - hz],
                [cx + hx, cy + hy, cz - hz],
                [cx + hx, cy + hy, cz + hz],
            ],
            color,
        ),
        // -X left
        (
            [-1.0, 0.0, 0.0],
            [
                [cx - hx, cy - hy, cz - hz],
                [cx - hx, cy - hy, cz + hz],
                [cx - hx, cy + hy, cz + hz],
                [cx - hx, cy + hy, cz - hz],
            ],
            color,
        ),
        // +Y top
        (
            [0.0, 1.0, 0.0],
            [
                [cx - hx, cy + hy, cz + hz],
                [cx + hx, cy + hy, cz + hz],
                [cx + hx, cy + hy, cz - hz],
                [cx - hx, cy + hy, cz - hz],
            ],
            top_color.unwrap_or(color),
        ),
        // -Y bottom
        (
            [0.0, -1.0, 0.0],
            [
                [cx - hx, cy - hy, cz - hz],
                [cx + hx, cy - hy, cz - hz],
                [cx + hx, cy - hy, cz + hz],
                [cx - hx, cy - hy, cz + hz],
            ],
            color,
        ),
    ];

    for (n, q, c) in faces {
        for idx in [0usize, 1, 2, 0, 2, 3] {
            verts.push(SimpleVertex {
                position: q[idx],
                normal: n,
                color: c,
            });
        }
    }
}

pub fn build_voxel_ruins() -> Vec<SimpleVertex> {
    let mut verts = Vec::with_capacity(4096);
    let bs = 0.22;
    let stone = [0.42, 0.44, 0.43];
    let dirt = [0.42, 0.29, 0.18];
    let grass_top = [0.36, 0.63, 0.21];
    let wood = [0.61, 0.46, 0.28];
    let beacon = [0.33, 0.95, 1.0];

    let add_blk = |v: &mut Vec<SimpleVertex>, gx: i32, gy: i32, gz: i32, c, top| {
        push_box(
            v,
            gx as f32 * bs,
            gy as f32 * bs - 0.55,
            gz as f32 * bs - 0.45,
            bs,
            bs,
            bs,
            c,
            top,
        );
    };

    for x in -7_i32..=7 {
        for z in (-12..=0).rev() {
            let h = if z < -7 && x.abs() > 2 { 1 } else { 0 };
            add_blk(&mut verts, x, h, z, dirt, Some(grass_top));
            if h > 0 {
                add_blk(&mut verts, x, 0, z, stone, None);
            }
        }
    }

    for y in 1..=6 {
        add_blk(&mut verts, -4, y, -3, stone, None);
        add_blk(&mut verts, -4, y, -6, stone, None);
        if y >= 4 {
            add_blk(&mut verts, -3, y, -3, stone, None);
        }
    }
    for x in -4..=-1 {
        add_blk(&mut verts, x, 5, -3, stone, None);
        add_blk(&mut verts, x, 3, -5, wood, None);
    }
    add_blk(&mut verts, -1, 1, -5, wood, None);
    add_blk(&mut verts, -1, 2, -5, wood, None);

    for y in 1..=5 {
        for z in (-8..=-4).rev() {
            if y <= 3 || z % 2 == 0 {
                add_blk(&mut verts, 4, y, z, stone, None);
            }
        }
    }
    for x in 2..=4 {
        add_blk(&mut verts, x, 4, -7, stone, None);
    }

    for x in -5_i32..=5 {
        for y in 1_i32..=6 {
            let is_door = x.abs() <= 1 && y <= 4;
            if !is_door && (y < 5 || (x + y) % 2 == 0) {
                add_blk(&mut verts, x, y, -11, stone, None);
            }
        }
    }

    add_blk(&mut verts, 1, 1, -4, stone, None);
    push_box(
        &mut verts,
        1.0 * bs,
        1.9 * bs - 0.55,
        -4.0 * bs - 0.45,
        bs * 0.72,
        bs * 0.72,
        bs * 0.72,
        beacon,
        None,
    );

    verts
}

pub fn build_neon_tunnel() -> Vec<SimpleVertex> {
    let mut verts = Vec::with_capacity(1024);
    let rw = 2.2_f32;
    let rh = 1.6_f32;
    let rd = 4.5_f32;
    let cyan = [0.0, 0.90, 1.0];
    let pink = [1.0, 0.24, 0.65];

    let push_line = |v: &mut Vec<SimpleVertex>, a: [f32; 3], b: [f32; 3], c: [f32; 3]| {
        v.push(SimpleVertex { position: a, normal: [0.0, 1.0, 0.0], color: c });
        v.push(SimpleVertex { position: b, normal: [0.0, 1.0, 0.0], color: c });
    };

    for i in 0..=10 {
        let z = -(i as f32 / 10.0) * rd;
        let c = if i % 3 == 0 { pink } else { cyan };
        push_line(&mut verts, [-rw / 2.0, -rh / 2.0, z], [rw / 2.0, -rh / 2.0, z], c);
        push_line(&mut verts, [rw / 2.0, -rh / 2.0, z], [rw / 2.0, rh / 2.0, z], c);
        push_line(&mut verts, [rw / 2.0, rh / 2.0, z], [-rw / 2.0, rh / 2.0, z], c);
        push_line(&mut verts, [-rw / 2.0, rh / 2.0, z], [-rw / 2.0, -rh / 2.0, z], c);
    }

    for ix in 0..=6 {
        let x = -rw / 2.0 + (ix as f32 / 6.0) * rw;
        for y in [-rh / 2.0, rh / 2.0] {
            push_line(&mut verts, [x, y, 0.0], [x, y, -rd], cyan);
        }
    }
    for iy in 1..5 {
        let y = -rh / 2.0 + (iy as f32 / 5.0) * rh;
        for x in [-rw / 2.0, rw / 2.0] {
            push_line(&mut verts, [x, y, 0.0], [x, y, -rd], cyan);
        }
    }

    verts
}

/// Aperture is a fixed fraction of the projected frame. Keep these in sync
/// with `window_meta` in `src/renderer.rs` / `src/shaders.wgsl`.
pub const APERTURE_X_FRAC: f32 = 0.78;
pub const APERTURE_Y_FRAC: f32 = 0.72;

pub struct WindowGeometry {
    /// Wall panel with the aperture hole + four inner reveal planes.
    pub wall: Vec<SimpleVertex>,
    /// Frame/lintel and sill, slightly in front of the wall.
    pub trim: Vec<SimpleVertex>,
    /// Glass quad inside the aperture.
    pub glass: Vec<SimpleVertex>,
}

fn push_quad(
    verts: &mut Vec<SimpleVertex>,
    q: [[f32; 3]; 4],
    normal: [f32; 3],
    color: [f32; 3],
) {
    for idx in [0usize, 1, 2, 0, 2, 3] {
        verts.push(SimpleVertex {
            position: q[idx],
            normal,
            color,
        });
    }
}

/// Builds the "window in the wall" set: dark matte wall around the aperture,
/// inner reveals with a real depth (parallax), a protruding frame and a sill,
/// plus a glass quad inside the opening. All coordinates are meters with the
/// wall at z = 0, the viewer at +z and the world behind (-z).
pub fn build_window_geometry(portal_w: f32, portal_h: f32, depth: f32) -> WindowGeometry {
    let w = portal_w.max(0.3);
    let h = portal_h.max(0.3);
    let d = depth.clamp(0.05, 0.40);
    let ap_hw = w * APERTURE_X_FRAC * 0.5;
    let ap_hh = h * APERTURE_Y_FRAC * 0.5;

    let mut wall = Vec::with_capacity(6 * 4 * 2);
    let wall_col = [0.07, 0.068, 0.064];

    // Front wall panel: four bands around the aperture, facing the viewer (+z).
    // Left band
    push_quad(
        &mut wall,
        [
            [-w * 0.5, -h * 0.5, 0.0],
            [-ap_hw, -h * 0.5, 0.0],
            [-ap_hw, h * 0.5, 0.0],
            [-w * 0.5, h * 0.5, 0.0],
        ],
        [0.0, 0.0, 1.0],
        wall_col,
    );
    // Right band
    push_quad(
        &mut wall,
        [
            [ap_hw, -h * 0.5, 0.0],
            [w * 0.5, -h * 0.5, 0.0],
            [w * 0.5, h * 0.5, 0.0],
            [ap_hw, h * 0.5, 0.0],
        ],
        [0.0, 0.0, 1.0],
        wall_col,
    );
    // Top band
    push_quad(
        &mut wall,
        [
            [-ap_hw, ap_hh, 0.0],
            [ap_hw, ap_hh, 0.0],
            [ap_hw, h * 0.5, 0.0],
            [-ap_hw, h * 0.5, 0.0],
        ],
        [0.0, 0.0, 1.0],
        wall_col,
    );
    // Bottom band
    push_quad(
        &mut wall,
        [
            [-ap_hw, -h * 0.5, 0.0],
            [ap_hw, -h * 0.5, 0.0],
            [ap_hw, -ap_hh, 0.0],
            [-ap_hw, -ap_hh, 0.0],
        ],
        [0.0, 0.0, 1.0],
        wall_col,
    );

    // Reveals: four planes going into the wall (z from 0 to -d), normals inward.
    let reveal_col = [0.50, 0.46, 0.40];
    // Left reveal (faces +x)
    push_quad(
        &mut wall,
        [
            [-ap_hw, -ap_hh, 0.0],
            [-ap_hw, -ap_hh, -d],
            [-ap_hw, ap_hh, -d],
            [-ap_hw, ap_hh, 0.0],
        ],
        [1.0, 0.0, 0.0],
        reveal_col,
    );
    // Right reveal (faces -x)
    push_quad(
        &mut wall,
        [
            [ap_hw, -ap_hh, 0.0],
            [ap_hw, ap_hh, 0.0],
            [ap_hw, ap_hh, -d],
            [ap_hw, -ap_hh, -d],
        ],
        [-1.0, 0.0, 0.0],
        reveal_col,
    );
    // Top reveal (faces -y)
    push_quad(
        &mut wall,
        [
            [-ap_hw, ap_hh, 0.0],
            [-ap_hw, ap_hh, -d],
            [ap_hw, ap_hh, -d],
            [ap_hw, ap_hh, 0.0],
        ],
        [0.0, -1.0, 0.0],
        reveal_col,
    );
    // Bottom reveal (faces +y)
    push_quad(
        &mut wall,
        [
            [-ap_hw, -ap_hh, 0.0],
            [ap_hw, -ap_hh, 0.0],
            [ap_hw, -ap_hh, -d],
            [-ap_hw, -ap_hh, -d],
        ],
        [0.0, 1.0, 0.0],
        reveal_col,
    );

    // Minecraft-style wooden frame: oak-log posts on the sides, oak-plank
    // lintel/bottom rail between them, and a protruding slab sill. Vertex colors
    // are material tags read by fs_trim (R = log, G = planks, B = slab).
    let mut trim = Vec::with_capacity(6 * 6 * 5);
    let side_margin = w * (1.0 - APERTURE_X_FRAC) * 0.5;
    let vert_margin = h * (1.0 - APERTURE_Y_FRAC) * 0.5;
    let t = (w.min(h) * 0.085)
        .clamp(0.035, 0.085)
        .min(side_margin * 0.5)
        .min(vert_margin * 0.56);
    let td = (h * 0.09).clamp(0.03, 0.085);
    let tz = td * 0.5 - 0.012;
    let log_tag = [1.0, 0.0, 0.0];
    let plank_tag = [0.0, 1.0, 0.0];
    let slab_tag = [0.0, 0.0, 1.0];
    let post_h = 2.0 * ap_hh + 2.0 * t;
    // Vertical log posts (full height, corners).
    push_box(&mut trim, -ap_hw - t * 0.5, 0.0, tz, t, post_h, td, log_tag, None);
    push_box(&mut trim, ap_hw + t * 0.5, 0.0, tz, t, post_h, td, log_tag, None);
    // Horizontal plank beams between the posts (top and bottom of the opening).
    push_box(&mut trim, 0.0, ap_hh + t * 0.5, tz, 2.0 * ap_hw, t, td, plank_tag, None);
    push_box(&mut trim, 0.0, -ap_hh - t * 0.5, tz, 2.0 * ap_hw, t, td, plank_tag, None);
    // Sill slab: protrudes towards the viewer and slightly sideways under the opening.
    let sh = (h * 0.045).clamp(0.02, 0.045);
    let sd = (h * 0.14).clamp(0.05, 0.13);
    let sy_top = -ap_hh - t + 0.014;
    push_box(
        &mut trim,
        0.0,
        sy_top - sh * 0.5,
        sd * 0.5 - 0.012,
        (2.0 * ap_hw + 2.0 * t + 0.04).min((w - 0.004).max(0.02)),
        sh,
        sd,
        slab_tag,
        None,
    );

    // Glass: single quad just behind the opening plane.
    let gz = -0.012;
    let inset = 0.0015;
    let gx = (ap_hw - inset).max(0.01);
    let gy = (ap_hh - inset).max(0.01);
    let mut glass = Vec::with_capacity(6);
    push_quad(
        &mut glass,
        [
            [-gx, -gy, gz],
            [gx, -gy, gz],
            [gx, gy, gz],
            [-gx, gy, gz],
        ],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    );

    WindowGeometry { wall, trim, glass }
}

pub fn build_sky_sphere(stacks: u32, slices: u32) -> Vec<[f32; 3]> {
    let mut verts = Vec::new();
    for i in 0..stacks {
        let t0 = std::f32::consts::PI * (i as f32 / stacks as f32);
        let t1 = std::f32::consts::PI * ((i + 1) as f32 / stacks as f32);
        for j in 0..slices {
            let p0 = std::f32::consts::TAU * (j as f32 / slices as f32);
            let p1 = std::f32::consts::TAU * ((j + 1) as f32 / slices as f32);

            let pt = |t: f32, p: f32| -> [f32; 3] {
                [t.sin() * p.cos(), t.cos(), t.sin() * p.sin()]
            };
            let v00 = pt(t0, p0);
            let v10 = pt(t1, p0);
            let v11 = pt(t1, p1);
            let v01 = pt(t0, p1);

            // Inside-facing winding (BackSide)
            verts.extend_from_slice(&[v00, v01, v11, v00, v11, v10]);
        }
    }
    verts
}
