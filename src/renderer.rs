use crate::bluemap::{BlockVertex, BlueMapAssets, LowresChunk, LowresVertex};
use crate::mapper::{Point2, Surface, SurfaceType};
use crate::math::{
    compute_atmosphere, off_axis_view_proj, try_compute_homography_to_unit_square,
};
use crate::model::{self, ModelChunk, ModelVertex};
use crate::scenes::{
    build_neon_tunnel, build_sky_sphere, build_voxel_ruins, build_window_geometry, SimpleVertex,
    APERTURE_X_FRAC, APERTURE_Y_FRAC,
};
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec2, Vec3, Vec4};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use wgpu::util::DeviceExt;
use winit::window::Window;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SceneUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub model: [[f32; 4]; 4],
    pub eye_pos: [f32; 4],
    pub sun_dir: [f32; 4],
    pub zenith_color: [f32; 4],
    pub horizon_color: [f32; 4],
    pub bluemap_meta: [f32; 4],
    pub lod: [f32; 4],
    pub window_meta: [f32; 4],
    pub fog_params: [f32; 4],
    /// Precomputed `view_proj * model` for the Village model pipeline.
    pub village_mvp: [[f32; 4]; 4],
    /// Sun direction rotated into model space (per-vertex lighting).
    pub village_light: [f32; 4],
    /// World up rotated into model space (sky-bounce term).
    pub village_up: [f32; 4],
    /// Precomputed BlueMap block-lighting constants for this frame.
    pub bm_sun_col: [f32; 4],
    pub bm_sky_col: [f32; 4],
    pub bm_night: [f32; 4],
    pub bm_sun_tint: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct WeatherUniforms {
    pub velocity: [f32; 4],
    pub color: [f32; 4],
    pub sway: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct MapperUniforms {
    pub homography: [[f32; 4]; 3],
    pub input_rect: [f32; 4],
    pub params: [f32; 4],
    pub flags: [f32; 4],
    pub extra: [f32; 4],
    /// x = show, y = half width (uv), z = half height (uv), w = centre offset x.
    pub markers: [f32; 4],
    /// x = centre offset y, yzw reserved.
    pub markers2: [f32; 4],
}

fn mat3_to_wgsl(m: Mat3) -> [[f32; 4]; 3] {
    [
        [m.x_axis.x, m.x_axis.y, m.x_axis.z, 0.0],
        [m.y_axis.x, m.y_axis.y, m.y_axis.z, 0.0],
        [m.z_axis.x, m.z_axis.y, m.z_axis.z, 0.0],
    ]
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WorldKind {
    Voxel,
    Neon,
    BlueMap,
    Village,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WeatherKind {
    Off,
    Dust,
    Rain,
    Snow,
}

pub struct GpuHiresTile {
    pub tile_min_xz: [f32; 2],
    pub tile_max_xz: [f32; 2],
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
    pub vertex_buf: wgpu::Buffer,
    pub index_buf: wgpu::Buffer,
    pub index_count: u32,
    pub index_format: wgpu::IndexFormat,
}

pub struct GpuLowresTile {
    pub vertex_buf: wgpu::Buffer,
    pub index_buf: wgpu::Buffer,
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
    pub chunks: Vec<LowresChunk>,
    pub bind_group: wgpu::BindGroup,
}

pub struct GpuVillage {
    pub vertex_buf: wgpu::Buffer,
    pub index_buf: wgpu::Buffer,
    pub bind_group: wgpu::BindGroup,
    pub chunks: Vec<ModelChunk>,
    pub positions: Vec<[f32; 3]>,
    pub indices: Vec<u16>,
}

pub struct GpuSurfaceMesh {
    pub vertex_buf: wgpu::Buffer,
    pub vertex_count: u32,
    pub uniform_buf: wgpu::Buffer,
    pub bind_group: wgpu::BindGroup,
    pub cached_points: Vec<Point2>,
    /// False when the warp corners are degenerate (the homography solver
    /// rejected them); such a surface must not be drawn as an identity quad.
    pub valid: bool,
}

#[derive(Clone, Copy)]
pub struct WindowRenderOpts {
    pub clear_color: wgpu::Color,
    pub mapper_viewport_px: Option<[f32; 4]>,
    pub input_viewport_px: Option<[f32; 4]>,
    pub draw_mapper: bool,
}

pub struct WindowSurface {
    pub window: Arc<Window>,
    pub surface: wgpu::Surface<'static>,
    pub config: wgpu::SurfaceConfiguration,
    pub is_srgb: bool,
    pub egui_renderer: Option<egui_wgpu::Renderer>,
}

impl WindowSurface {
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(device, &self.config);
    }
}

#[derive(Clone, Copy)]
pub struct RenderState {
    pub world: WorldKind,
    pub weather: WeatherKind,
    pub eye: Vec3,
    pub portal_w: f32,
    pub portal_h: f32,
    pub window_effect: bool,
    pub window_depth: f32,
    pub show_virtual_frame: bool,
    pub edit_mode: bool,
    pub show_grid: bool,
    pub align_mask: bool,
    pub show_markers: bool,
    pub selected_idx: usize,
    pub time_sec: f32,
    pub sun_strength: f32,
    pub shader_enabled: bool,
    pub bm_origin: Vec3,
    pub bm_yaw_deg: f32,
    pub bm_pitch_deg: f32,
    pub bm_height_offset: f32,
    pub bm_scale: f32,
    pub bm_hires_radius: f32,
    pub bm_fog: f32,
    pub village_pos: Vec3,
    pub village_yaw_deg: f32,
    pub village_pitch_deg: f32,
    pub village_scale: f32,
    /// World FOV zoom: >1 widens the view through the window, <1 zooms in.
    /// The window frame keeps the physical projection.
    pub fov_scale: f32,
    pub fly_offset: Vec3,
    pub view_yaw_deg: f32,
    pub view_pitch_deg: f32,
}

pub struct PortalRenderer {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub surface_format: wgpu::TextureFormat,

    scene_uniform_buf: wgpu::Buffer,
    frame_uniform_buf: wgpu::Buffer,
    scene_bind_group: wgpu::BindGroup,
    frame_bind_group: wgpu::BindGroup,

    weather_uniform_buf: wgpu::Buffer,
    weather_bind_group: wgpu::BindGroup,

    atlas_bind_group: wgpu::BindGroup,
    lowres_bind_group: wgpu::BindGroup,
    mapper_bgl: wgpu::BindGroupLayout,
    scene_sampler: wgpu::Sampler,

    rt_color: wgpu::Texture,
    rt_view: wgpu::TextureView,
    rt_depth_view: wgpu::TextureView,
    pub rt_width: u32,
    pub rt_height: u32,

    block_pipeline: wgpu::RenderPipeline,
    lowres_pipeline: wgpu::RenderPipeline,
    simple_pipeline: wgpu::RenderPipeline,
    trim_pipeline: wgpu::RenderPipeline,
    model_pipeline: wgpu::RenderPipeline,
    model_bgl: wgpu::BindGroupLayout,
    village_gpu: Option<GpuVillage>,
    village_error: Option<String>,
    village_attempted: bool,
    village_fail_count: u32,
    village_last_try: Option<std::time::Instant>,
    wall_pipeline: wgpu::RenderPipeline,
    glass_pipeline: wgpu::RenderPipeline,
    lines_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    weather_pipeline: wgpu::RenderPipeline,
    mapper_pipeline: wgpu::RenderPipeline,

    voxel_buf: wgpu::Buffer,
    voxel_count: u32,
    neon_buf: wgpu::Buffer,
    neon_count: u32,
    frame_buf: wgpu::Buffer,
    frame_count: u32,
    wall_buf: wgpu::Buffer,
    wall_count: u32,
    glass_buf: wgpu::Buffer,
    glass_count: u32,
    sky_buf: wgpu::Buffer,
    sky_count: u32,

    hires_tiles: Vec<GpuHiresTile>,
    lowres_tiles: Vec<GpuLowresTile>,
    bm_ambient_light: f32,
    bm_tile_size: f32,
    bm_translate: [f32; 2],

    gpu_surfaces: Vec<GpuSurfaceMesh>,
    input_vb: wgpu::Buffer,
    input_ub: wgpu::Buffer,
    input_bg: wgpu::BindGroup,
    cached_window: (f32, f32, f32),
}

impl PortalRenderer {
    pub fn new(first_window: Arc<Window>, bluemap: Option<&BlueMapAssets>) -> Self {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY | wgpu::Backends::GL,
            ..Default::default()
        });

        let temp_surface = instance
            .create_surface(first_window.clone())
            .expect("create surface");

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&temp_surface),
            force_fallback_adapter: false,
        }))
        .or_else(|| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: Some(&temp_surface),
                force_fallback_adapter: false,
            }))
        })
        .expect("request GPU adapter");

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("WallPortalDevice"),
                required_features: wgpu::Features::empty(),
                // No storage buffers are used; downlevel defaults accept GLES-
                // class adapters while keeping the display's resolution limits.
                required_limits: wgpu::Limits::downlevel_defaults()
                    .using_resolution(adapter.limits()),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("request GPU device");

        device.on_uncaptured_error(Box::new(|err| {
            let msg = format!("[wgpu uncaptured error] {err:?}\n");
            eprintln!("{msg}");
            let log_path = std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(|d| d.join("crash.log")))
                .unwrap_or_else(|| std::path::PathBuf::from("crash.log"));
            let _ = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&log_path)
                .or_else(|_| {
                    std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open("crash.log")
                })
                .and_then(|mut f| std::io::Write::write_all(&mut f, msg.as_bytes()));
        }));

        let caps = temp_surface.get_capabilities(&adapter);
        let surface_format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .or_else(|| caps.formats.first().copied())
            .unwrap_or(wgpu::TextureFormat::Bgra8Unorm);
        drop(temp_surface);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("WallPortalShaders"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders.wgsl").into()),
        });

        // Uniform BindGroupLayouts
        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("SceneBGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        // Model pipeline binds the scene uniform together with the model texture
        // and sampler in group 0 (bindings 1/2), so it does not collide with the
        // texture bindings of the BlueMap/window pipelines.
        let model_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ModelBGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let atlas_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("AtlasBGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let lowres_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("LowresBGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let weather_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("WeatherBGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let mapper_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("MapperBGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let scene_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("SceneUniforms"),
            size: std::mem::size_of::<SceneUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frame_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("FrameUniforms"),
            size: std::mem::size_of::<SceneUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scene_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("SceneBG"),
            layout: &scene_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: scene_uniform_buf.as_entire_binding(),
            }],
        });
        let frame_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("FrameBG"),
            layout: &scene_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_uniform_buf.as_entire_binding(),
            }],
        });

        let weather_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("WeatherUniforms"),
            size: std::mem::size_of::<WeatherUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let weather_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("WeatherBG"),
            layout: &weather_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: weather_uniform_buf.as_entire_binding(),
            }],
        });

        let (bm_tile_size, bm_translate) = match bluemap {
            Some(bm) => (bm.hires_tile_size[0], bm.hires_translate),
            None => (32.0, [2.0, 2.0]),
        };

        // Upload BlueMap Texture2DArray & hires_mask
        let (layer_size, layer_count, atlas_bytes, mask_bytes, bm_ambient) = match bluemap {
            Some(bm) => (
                bm.layer_size,
                bm.layer_count,
                bm.atlas_rgba.as_slice(),
                bm.hires_mask.as_slice(),
                bm.ambient_light,
            ),
            None => (1u32, 1u32, &[255u8, 255, 255, 255][..], &[0u8; 32 * 32 * 4][..], 0.14),
        };

        // Mip chain: 32 -> 16 -> 8 -> 4 -> 2 -> 1 per layer (box filter).
        let mut atlas_mips = 1u32;
        while (layer_size >> atlas_mips) > 0 {
            atlas_mips += 1;
        }

        let atlas_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("BlockAtlasArray"),
            size: wgpu::Extent3d {
                width: layer_size,
                height: layer_size,
                depth_or_array_layers: layer_count.max(2),
            },
            mip_level_count: atlas_mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let bytes_per_layer = (layer_size * layer_size * 4) as usize;
        for layer in 0..layer_count {
            let start = layer as usize * bytes_per_layer;
            let end = start + bytes_per_layer;
            // Defensive fallback for a short atlas buffer (create_texture_with_data
            // and direct slicing would otherwise panic).
            let mut level = if end <= atlas_bytes.len() {
                atlas_bytes[start..end].to_vec()
            } else {
                eprintln!(
                    "[renderer] atlas buffer too short: {} < {}",
                    atlas_bytes.len(),
                    end
                );
                vec![255u8; bytes_per_layer]
            };
            let mut dim = layer_size;
            for mip in 0..atlas_mips {
                queue.write_texture(
                    wgpu::ImageCopyTexture {
                        texture: &atlas_tex,
                        mip_level: mip,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: layer,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    &level,
                    wgpu::ImageDataLayout {
                        offset: 0,
                        bytes_per_row: Some(dim * 4),
                        rows_per_image: Some(dim),
                    },
                    wgpu::Extent3d {
                        width: dim,
                        height: dim,
                        depth_or_array_layers: 1,
                    },
                );
                if mip + 1 < atlas_mips {
                    let next_dim = (dim / 2).max(1);
                    let mut next = vec![0u8; (next_dim * next_dim * 4) as usize];
                    for y in 0..next_dim {
                        for x in 0..next_dim {
                            for c in 0..4 {
                                let mut sum = 0u32;
                                for dy in 0..2 {
                                    for dx in 0..2 {
                                        let sx = (x * 2 + dx).min(dim - 1);
                                        let sy = (y * 2 + dy).min(dim - 1);
                                        let i = ((sy * dim + sx) * 4 + c) as usize;
                                        sum += level[i] as u32;
                                    }
                                }
                                next[((y * next_dim + x) * 4 + c) as usize] =
                                    ((sum + 2) / 4) as u8;
                            }
                        }
                    }
                    level = next;
                    dim = next_dim;
                }
            }
        }

        let atlas_view = atlas_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let atlas_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let atlas_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("AtlasBG"),
            layout: &atlas_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&atlas_samp),
                },
            ],
        });

        let empty_mask = [0u8; 32 * 32 * 4];
        let mask_bytes: &[u8] = if mask_bytes.len() >= empty_mask.len() {
            &mask_bytes[..empty_mask.len()]
        } else {
            eprintln!(
                "[renderer] hires mask buffer too short: {} < {}",
                mask_bytes.len(),
                empty_mask.len()
            );
            &empty_mask
        };
        let mask_tex = device.create_texture_with_data(
            &queue,
            &wgpu::TextureDescriptor {
                label: Some("HiresMask"),
                size: wgpu::Extent3d {
                    width: 32,
                    height: 32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            mask_bytes,
        );
        let mask_view = mask_tex.create_view(&Default::default());
        let mask_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let scene_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        // Fallback 1x1 LOD1 color texture for the shared bind group (tiles get
        // their own per-tile bind groups with real color maps below).
        let default_lowres_tex = device.create_texture_with_data(
            &queue,
            &wgpu::TextureDescriptor {
                label: Some("LowresColorDefault"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &[255u8, 255, 255, 255],
        );
        let default_lowres_view = default_lowres_tex.create_view(&Default::default());
        let lowres_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("LowresBG"),
            layout: &lowres_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&mask_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&mask_samp),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&default_lowres_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&scene_sampler),
                },
            ],
        });

        let rt_width = 1280;
        let rt_height = 720;
        let (rt_color, rt_view, rt_depth_view) = create_render_targets(&device, rt_width, rt_height);

        // Pipelines
        let scene_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ScenePipeLayout"),
            bind_group_layouts: &[&scene_bgl, &atlas_bgl, &lowres_bgl, &weather_bgl],
            push_constant_ranges: &[],
        });

        let rt_target = [Some(wgpu::ColorTargetState {
            format: wgpu::TextureFormat::Rgba8Unorm,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let rt_target_opaque = [Some(wgpu::ColorTargetState {
            format: wgpu::TextureFormat::Rgba8Unorm,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let depth_rw = Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::Less,
            stencil: Default::default(),
            bias: Default::default(),
        });
        let depth_ro_le = Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: Default::default(),
            bias: Default::default(),
        });

        let block_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("BlockPipeline"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_block"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<BlockVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x3, 1 => Float32x2, 2 => Snorm8x4, 3 => Unorm8x4,
                        4 => Unorm8x4
                    ],
                }],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_block"),
                targets: &rt_target_opaque,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: depth_rw.clone(),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let lowres_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("LowresPipeline"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_lowres"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<LowresVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x3, 1 => Float32x3, 2 => Float32, 3 => Float32, 4 => Float32x2,
                        5 => Float32x2
                    ],
                }],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_lowres"),
                targets: &rt_target_opaque,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: depth_rw.clone(),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let simple_vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<SimpleVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3],
        };

        let simple_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("SimplePipeline"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_simple"),
                buffers: &[simple_vbuf_layout.clone()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_simple"),
                targets: &rt_target_opaque,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: depth_rw.clone(),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let trim_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("TrimPipeline"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_simple"),
                buffers: &[simple_vbuf_layout.clone()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_trim"),
                targets: &rt_target_opaque,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: depth_rw.clone(),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let wall_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("WallPipeline"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_simple"),
                buffers: &[simple_vbuf_layout.clone()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_wall"),
                targets: &rt_target_opaque,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: depth_rw.clone(),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let glass_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("GlassPipeline"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_glass"),
                buffers: &[simple_vbuf_layout.clone()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_glass"),
                targets: &rt_target,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: depth_ro_le.clone(),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let lines_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("LinesPipeline"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_simple"),
                buffers: &[simple_vbuf_layout],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_unlit"),
                targets: &rt_target_opaque,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: depth_rw,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("SkyPipeline"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_sky"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: 12,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3],
                }],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_sky"),
                targets: &rt_target_opaque,
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: depth_ro_le,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let weather_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("WeatherPipeline"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_weather"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_weather"),
                targets: &rt_target,
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let mapper_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("MapperLayout"),
            bind_group_layouts: &[&mapper_bgl],
            push_constant_ranges: &[],
        });

        let mapper_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("MapperPipeline"),
            layout: Some(&mapper_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_mapper"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: 16,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2],
                }],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_mapper"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let model_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ModelLayout"),
            bind_group_layouts: &[&model_bgl],
            push_constant_ranges: &[],
        });
        let model_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ModelPipeline"),
            layout: Some(&model_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_model"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<ModelVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x3, 1 => Snorm8x4, 2 => Float32x2
                    ],
                }],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_model"),
                targets: &rt_target_opaque,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        // Static scene meshes
        let voxel_verts = build_voxel_ruins();
        let voxel_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("VoxelRuinsVB"),
            contents: bytemuck::cast_slice(&voxel_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });

        let neon_verts = build_neon_tunnel();
        let neon_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("NeonTunnelVB"),
            contents: bytemuck::cast_slice(&neon_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });

        let init_window = build_window_geometry(1.6, 0.9, 0.18);
        let frame_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("WindowTrimVB"),
            contents: bytemuck::cast_slice(&init_window.trim),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let wall_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("WindowWallVB"),
            contents: bytemuck::cast_slice(&init_window.wall),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let glass_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("WindowGlassVB"),
            contents: bytemuck::cast_slice(&init_window.glass),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let frame_count = init_window.trim.len() as u32;
        let wall_count = init_window.wall.len() as u32;
        let glass_count = init_window.glass.len() as u32;

        let sky_verts = build_sky_sphere(16, 24);
        let sky_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("SkySphereVB"),
            contents: bytemuck::cast_slice(&sky_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });

        // Upload BlueMap tile buffers
        let mut hires_tiles = Vec::new();
        let mut lowres_tiles = Vec::new();
        if let Some(bm) = bluemap {
            for t in &bm.hires_tiles {
                if t.vertices.is_empty() || t.indices.is_empty() {
                    continue;
                }
                let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("HiresTileVB"),
                    contents: bytemuck::cast_slice(&t.vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                let (index_data, index_format): (Vec<u8>, wgpu::IndexFormat) =
                    if t.vertices.len() <= u16::MAX as usize + 1 {
                        let idx16: Vec<u16> = t.indices.iter().map(|&i| i as u16).collect();
                        (bytemuck::cast_slice(&idx16).to_vec(), wgpu::IndexFormat::Uint16)
                    } else {
                        (bytemuck::cast_slice(&t.indices).to_vec(), wgpu::IndexFormat::Uint32)
                    };
                let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("HiresTileIB"),
                    contents: &index_data,
                    usage: wgpu::BufferUsages::INDEX,
                });
                // Full tile rect (not the quadrant AABB): the LOD1 shader
                // discards the *whole* tile inside the hires radius, so the
                // CPU radius test must use the same rectangle or far quadrants
                // leave holes while near ones are double-drawn.
                // The shader uses one tile size for both axes (scene.lod.y =
                // tile_size[0]); match it exactly (BlueMap tiles are square).
                let tile_sz = bm.hires_tile_size[0];
                let full_min = [
                    t.tx as f32 * tile_sz + bm.hires_translate[0],
                    t.tz as f32 * tile_sz + bm.hires_translate[1],
                ];
                let full_max = [full_min[0] + tile_sz, full_min[1] + tile_sz];
                hires_tiles.push(GpuHiresTile {
                    tile_min_xz: full_min,
                    tile_max_xz: full_max,
                    aabb_min: t.aabb_min,
                    aabb_max: t.aabb_max,
                    vertex_buf: vb,
                    index_buf: ib,
                    index_count: t.indices.len() as u32,
                    index_format,
                });
            }
            for lt in &bm.lowres_tiles {
                let expected_rgba = lt.texture_width as usize
                    * lt.texture_height as usize
                    * 4;
                if lt.vertices.is_empty()
                    || lt.indices.is_empty()
                    || expected_rgba == 0
                    || lt.texture_rgba.len() < expected_rgba
                {
                    eprintln!(
                        "[renderer] skipping invalid lowres tile (v={} i={} tex={}x{} rgba={})",
                        lt.vertices.len(),
                        lt.indices.len(),
                        lt.texture_width,
                        lt.texture_height,
                        lt.texture_rgba.len()
                    );
                    continue;
                }
                let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("LowresTileVB"),
                    contents: bytemuck::cast_slice(&lt.vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("LowresTileIB"),
                    contents: bytemuck::cast_slice(&lt.indices),
                    usage: wgpu::BufferUsages::INDEX,
                });
                let mut aabb_min = Vec3::splat(f32::INFINITY);
                let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
                for v in &lt.vertices {
                    let p = Vec3::from_array(v.position);
                    aabb_min = aabb_min.min(p);
                    aabb_max = aabb_max.max(p);
                }
                let color_tex = device.create_texture_with_data(
                    &queue,
                    &wgpu::TextureDescriptor {
                        label: Some("LowresColor"),
                        size: wgpu::Extent3d {
                            width: lt.texture_width.max(1),
                            height: lt.texture_height.max(1),
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                        view_formats: &[],
                    },
                    wgpu::util::TextureDataOrder::LayerMajor,
                    &lt.texture_rgba,
                );
                let color_view = color_tex.create_view(&Default::default());
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("LowresTileBG"),
                    layout: &lowres_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&mask_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&mask_samp),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&color_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::Sampler(&scene_sampler),
                        },
                    ],
                });
                lowres_tiles.push(GpuLowresTile {
                    vertex_buf: vb,
                    index_buf: ib,
                    aabb_min,
                    aabb_max,
                    chunks: lt.chunks.clone(),
                    bind_group,
                });
            }
        }

        let input_quad: [[f32; 4]; 6] = [
            [-1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0],
            [1.0, -1.0, 1.0, 1.0],
            [-1.0, 1.0, 0.0, 0.0],
            [1.0, -1.0, 1.0, 1.0],
            [-1.0, -1.0, 0.0, 1.0],
        ];
        let input_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("InputPreviewVB"),
            contents: bytemuck::cast_slice(&input_quad),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let input_ub = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("InputPreviewUB"),
            size: std::mem::size_of::<MapperUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let input_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("InputPreviewBG"),
            layout: &mapper_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&rt_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&scene_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: input_ub.as_entire_binding(),
                },
            ],
        });

        Self {
            instance,
            adapter,
            device,
            queue,
            surface_format,
            scene_uniform_buf,
            frame_uniform_buf,
            scene_bind_group,
            frame_bind_group,
            weather_uniform_buf,
            weather_bind_group,
            atlas_bind_group,
            lowres_bind_group,
            mapper_bgl,
            scene_sampler,
            rt_color,
            rt_view,
            rt_depth_view,
            rt_width,
            rt_height,
            block_pipeline,
            lowres_pipeline,
            simple_pipeline,
            trim_pipeline,
            model_pipeline,
            model_bgl,
            village_gpu: None,
            village_error: None,
            village_attempted: false,
            village_fail_count: 0,
            village_last_try: None,
            wall_pipeline,
            glass_pipeline,
            lines_pipeline,
            sky_pipeline,
            weather_pipeline,
            mapper_pipeline,
            voxel_buf,
            voxel_count: voxel_verts.len() as u32,
            neon_buf,
            neon_count: neon_verts.len() as u32,
            frame_buf,
            frame_count,
            wall_buf,
            wall_count,
            glass_buf,
            glass_count,
            sky_buf,
            sky_count: sky_verts.len() as u32,
            hires_tiles,
            lowres_tiles,
            bm_ambient_light: bm_ambient,
            bm_tile_size,
            bm_translate,
            gpu_surfaces: Vec::new(),
            input_vb,
            input_ub,
            input_bg,
            cached_window: (0.0, 0.0, 0.0),
        }
    }

    pub fn create_window_surface(
        &self,
        window: Arc<Window>,
        with_egui: bool,
    ) -> Result<WindowSurface, String> {
        let size = window.inner_size();
        let surface = self
            .instance
            .create_surface(window.clone())
            .map_err(|e| format!("create wgpu surface: {e}"))?;
        let caps = surface.get_capabilities(&self.adapter);
        if caps.formats.is_empty() {
            return Err("window surface advertises no supported formats".to_string());
        }
        if !caps.formats.contains(&self.surface_format) {
            return Err(format!(
                "window surface does not support {:?} (supports {:?})",
                self.surface_format, caps.formats
            ));
        }
        let present_mode = if with_egui {
            if caps.present_modes.contains(&wgpu::PresentMode::AutoNoVsync) {
                wgpu::PresentMode::AutoNoVsync
            } else {
                wgpu::PresentMode::Fifo
            }
        } else if caps.present_modes.contains(&wgpu::PresentMode::AutoVsync) {
            wgpu::PresentMode::AutoVsync
        } else {
            wgpu::PresentMode::Fifo
        };
        let alpha_mode = if caps
            .alpha_modes
            .contains(&wgpu::CompositeAlphaMode::Opaque)
        {
            wgpu::CompositeAlphaMode::Opaque
        } else {
            caps.alpha_modes
                .first()
                .copied()
                .unwrap_or(wgpu::CompositeAlphaMode::Auto)
        };
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: self.surface_format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 1,
        };
        surface.configure(&self.device, &config);

        let egui_renderer = if with_egui {
            Some(egui_wgpu::Renderer::new(
                &self.device,
                self.surface_format,
                None,
                1,
                false,
            ))
        } else {
            None
        };

        Ok(WindowSurface {
            window,
            surface,
            config,
            is_srgb: self.surface_format.is_srgb(),
            egui_renderer,
        })
    }

    pub fn resize_render_target(&mut self, width: u32, height: u32) {
        // Scale down uniformly: clamping width/height independently distorted
        // the aspect ratio on ultrawide projectors (e.g. 2560x1080 -> 1920x1080).
        let w0 = width.max(1);
        let h0 = height.max(1);
        let scale = ((w0 as f32) / 1920.0)
            .max((h0 as f32) / 1080.0)
            .max(1.0);
        let w = (((w0 as f32) / scale).round() as u32).clamp(480, 1920);
        let h = (((h0 as f32) / scale).round() as u32).clamp(270, 1080);
        if w == self.rt_width && h == self.rt_height {
            return;
        }
        self.rt_width = w;
        self.rt_height = h;
        let (c, cv, dv) = create_render_targets(&self.device, w, h);
        self.rt_color = c;
        self.rt_view = cv;
        self.rt_depth_view = dv;
        self.input_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("InputPreviewBG"),
            layout: &self.mapper_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.rt_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.scene_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.input_ub.as_entire_binding(),
                },
            ],
        });
        // Force mapper bind group rebuild on next sync
        self.gpu_surfaces.clear();
    }

    pub fn sync_surfaces(&mut self, surfaces: &[Surface], state: &RenderState, is_srgb: bool) {
        if self.gpu_surfaces.len() != surfaces.len() {
            self.gpu_surfaces.clear();
            for s in surfaces {
                let verts = s.triangulate_clip_space();
                let vb = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("MapperVB"),
                    contents: bytemuck::cast_slice(&verts),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                let ub = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("MapperUB"),
                    size: std::mem::size_of::<MapperUniforms>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("MapperBG"),
                    layout: &self.mapper_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&self.rt_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.scene_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: ub.as_entire_binding(),
                        },
                    ],
                });
                self.gpu_surfaces.push(GpuSurfaceMesh {
                    vertex_buf: vb,
                    vertex_count: verts.len() as u32,
                    uniform_buf: ub,
                    bind_group: bg,
                    cached_points: s.points.clone(),
                    valid: true,
                });
            }
        }

        for (i, s) in surfaces.iter().enumerate() {
            let gs = &mut self.gpu_surfaces[i];
            if gs.cached_points != s.points {
                let verts = s.triangulate_clip_space();
                gs.vertex_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("MapperVB"),
                    contents: bytemuck::cast_slice(&verts),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                gs.vertex_count = verts.len() as u32;
                gs.cached_points = s.points.clone();
            }

            let dst = [
                Vec2::from(s.warp_corners[0]),
                Vec2::from(s.warp_corners[1]),
                Vec2::from(s.warp_corners[2]),
                Vec2::from(s.warp_corners[3]),
            ];
            let h = try_compute_homography_to_unit_square(dst);
            gs.valid = h.is_some();
            let h = h.unwrap_or(Mat3::IDENTITY);
            // Fiducial layout shared with shaders.wgsl (fs_mapper), tracker.html
            // (getMarkerWallCorners) and the /markers print page: four ~21 cm
            // markers centred at (+-67, +-32) cm from the portal centre
            // (MARKER_SIZE_M / MARKER_CX_M / MARKER_CY_M below).
            let (half_u, half_v, cx_u, cy_v) = marker_layout_uv(state.portal_w, state.portal_h);
            let show_m = state.show_markers
                && i == state.selected_idx
                && s.surface_type != SurfaceType::Mask;
            let mu = MapperUniforms {
                homography: mat3_to_wgsl(h),
                input_rect: [s.input_rect.x, s.input_rect.y, s.input_rect.w, s.input_rect.h],
                params: [s.feather, s.brightness, s.vignette, s.warmth],
                flags: [
                    if state.edit_mode && state.show_grid { 1.0 } else { 0.0 },
                    if state.align_mask { 1.0 } else { 0.0 },
                    if i == state.selected_idx { 1.0 } else { 0.0 },
                    if is_srgb { 1.0 } else { 0.0 },
                ],
                extra: [
                    if s.surface_type == SurfaceType::Mask { 1.0 } else { 0.0 },
                    s.opacity,
                    ((s.flip_x as u8) | ((s.flip_y as u8) << 1)) as f32,
                    (s.uv_rot & 3) as f32,
                ],
                markers: [
                    if show_m { 1.0 } else { 0.0 },
                    half_u,
                    half_v,
                    cx_u,
                ],
                markers2: [cy_v, 0.0, 0.0, 0.0],
            };
            self.queue.write_buffer(&gs.uniform_buf, 0, bytemuck::bytes_of(&mu));
        }
    }

    pub fn render_scene(&mut self, state: &RenderState) {
        let cached = self.cached_window;
        if (cached.0 - state.portal_w).abs() > 0.001
            || (cached.1 - state.portal_h).abs() > 0.001
            || (cached.2 - state.window_depth).abs() > 0.001
        {
            self.cached_window = (state.portal_w, state.portal_h, state.window_depth);
            let geom = build_window_geometry(state.portal_w, state.portal_h, state.window_depth);
            self.frame_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("WindowTrimVB"),
                contents: bytemuck::cast_slice(&geom.trim),
                usage: wgpu::BufferUsages::VERTEX,
            });
            self.wall_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("WindowWallVB"),
                contents: bytemuck::cast_slice(&geom.wall),
                usage: wgpu::BufferUsages::VERTEX,
            });
            self.glass_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("WindowGlassVB"),
                contents: bytemuck::cast_slice(&geom.glass),
                usage: wgpu::BufferUsages::VERTEX,
            });
            self.frame_count = geom.trim.len() as u32;
            self.wall_count = geom.wall.len() as u32;
            self.glass_count = geom.glass.len() as u32;
        }

        let vp = off_axis_view_proj(state.eye, state.portal_w, state.portal_h, 0.05, 600.0);
        // FOV zoom: the world is projected through a wider/narrower frustum
        // while the window frame keeps the physical projection, so the view
        // through the window changes but the frame stays put on the wall.
        let fov_scale = state.fov_scale.clamp(0.3, 3.0);
        let vp_world = if (fov_scale - 1.0).abs() < 1e-4 {
            vp
        } else {
            off_axis_view_proj(
                state.eye,
                state.portal_w * fov_scale,
                state.portal_h * fov_scale,
                0.05,
                600.0,
            )
        };
        // Non-BlueMap worlds always use full daylight: their sky/clear colour
        // is daytime, so the sun-direction alpha must not carry BlueMap's
        // night value into stars/dark clouds after switching worlds.
        let sun_eff = if state.world == WorldKind::BlueMap {
            state.sun_strength
        } else {
            1.0
        };
        let atmo = compute_atmosphere(sun_eff);

        let model = match state.world {
            WorldKind::BlueMap => {
                let t_origin = Mat4::from_translation(-Vec3::new(
                    state.bm_origin.x,
                    state.bm_origin.y + state.bm_height_offset,
                    state.bm_origin.z,
                ));
                let r_yaw = Mat4::from_rotation_y(-state.bm_yaw_deg.to_radians());
                let r_pitch = Mat4::from_rotation_x((-state.bm_pitch_deg).to_radians());
                let scale_pos = Mat4::from_translation(Vec3::new(0.0, -0.05, -0.25))
                    * Mat4::from_scale(Vec3::splat(state.bm_scale));
                scale_pos * r_pitch * r_yaw * t_origin
            }
            WorldKind::Village => village_model_matrix(state),
            _ => {
                // Same roll-free order as BlueMap/Village: yaw about world Y,
                // then pitch about the camera-local X. The old `from_euler(YXZ)`
                // (= Ry * Rx) rolled the horizon whenever yaw and pitch were
                // both non-zero.
                let rot = Mat4::from_rotation_x(-state.view_pitch_deg.to_radians())
                    * Mat4::from_rotation_y(-state.view_yaw_deg.to_radians());
                Mat4::from_translation(state.fly_offset) * rot
            }
        };

        let world_mvp = vp_world * model;
        let frustum = Frustum::from_view_proj(world_mvp);
        // Rotate the sun/up into model space for the world being drawn: the
        // Village already did this, BlueMap did not, so its block shading slid
        // relative to the terrain when turning/pitching the rotated map.
        let (v_light, v_up) = match state.world {
            WorldKind::BlueMap => {
                let rot = Mat4::from_rotation_x((-state.bm_pitch_deg).to_radians())
                    * Mat4::from_rotation_y(-state.bm_yaw_deg.to_radians());
                let inv = glam::Mat3::from_mat4(rot).transpose();
                ((inv * atmo.sun_dir).normalize_or_zero(), inv * Vec3::Y)
            }
            WorldKind::Village => village_light_uniforms_for(
                state.village_yaw_deg,
                state.village_pitch_deg,
                atmo.sun_dir,
            ),
            _ => (atmo.sun_dir, Vec3::Y),
        };
        let (bm_sun_col, bm_sky_col, bm_night, bm_sun_tint) =
            bluemap_lighting_uniforms(sun_eff);
        let su = SceneUniforms {
            view_proj: vp_world.to_cols_array_2d(),
            model: model.to_cols_array_2d(),
            eye_pos: [state.eye.x, state.eye.y, state.eye.z, state.time_sec],
            sun_dir: [atmo.sun_dir.x, atmo.sun_dir.y, atmo.sun_dir.z, sun_eff],
            zenith_color: [
                atmo.zenith_color.x,
                atmo.zenith_color.y,
                atmo.zenith_color.z,
                atmo.sunset_factor,
            ],
            horizon_color: [
                atmo.horizon_color.x,
                atmo.horizon_color.y,
                atmo.horizon_color.z,
                self.bm_ambient_light,
            ],
            bluemap_meta: [
                state.bm_origin.x,
                state.bm_origin.z,
                state.bm_scale,
                if state.shader_enabled { 1.0 } else { 0.0 },
            ],
            lod: [
                state.bm_hires_radius.max(1.0),
                self.bm_tile_size,
                self.bm_translate[0],
                self.bm_translate[1],
            ],
            window_meta: [
                state.portal_w * APERTURE_X_FRAC * 0.5,
                state.portal_h * APERTURE_Y_FRAC * 0.5,
                state.window_depth.clamp(0.05, 0.40),
                if state.window_effect { 1.0 } else { 0.0 },
            ],
            fog_params: [state.bm_fog.clamp(0.2, 3.0), 0.0, 0.0, 0.0],
            village_mvp: world_mvp.to_cols_array_2d(),
            village_light: [v_light.x, v_light.y, v_light.z, 0.0],
            village_up: [v_up.x, v_up.y, v_up.z, 0.0],
            bm_sun_col: [bm_sun_col.x, bm_sun_col.y, bm_sun_col.z, 0.0],
            bm_sky_col: [bm_sky_col.x, bm_sky_col.y, bm_sky_col.z, 0.0],
            bm_night: [bm_night.x, bm_night.y, bm_night.z, 0.0],
            bm_sun_tint: [bm_sun_tint.x, bm_sun_tint.y, bm_sun_tint.z, 0.0],
        };
        self.queue.write_buffer(&self.scene_uniform_buf, 0, bytemuck::bytes_of(&su));

        let mut frame_su = su;
        // The window itself is always projected with the physical frustum.
        frame_su.view_proj = vp.to_cols_array_2d();
        frame_su.model = Mat4::IDENTITY.to_cols_array_2d();
        // Frame geometry is in world space: give it the world-space light.
        frame_su.village_light = [atmo.sun_dir.x, atmo.sun_dir.y, atmo.sun_dir.z, 0.0];
        frame_su.village_up = [0.0, 1.0, 0.0, 0.0];
        // The wall/trim/glass are the window itself, not the world: do not clip
        // them at the wall plane.
        frame_su.window_meta[3] = 0.0;
        self.queue.write_buffer(&self.frame_uniform_buf, 0, bytemuck::bytes_of(&frame_su));

        // Particle field covers the actual portal size (sway.zw = half extents)
        // instead of the old fixed 1.6 x 0.9 m frame.
        let half_w = (state.portal_w * 0.5).max(0.3);
        let half_h = (state.portal_h * 0.5).max(0.3);
        let wu = match state.weather {
            WeatherKind::Off => WeatherUniforms {
                velocity: [0.0; 4],
                color: [0.0; 4],
                sway: [0.0; 4],
            },
            WeatherKind::Dust => WeatherUniforms {
                velocity: [0.03, 0.06, 0.0, 0.012],
                color: [1.0, 0.92, 0.72, 0.65],
                sway: [0.14, state.time_sec, half_w, half_h],
            },
            WeatherKind::Rain => WeatherUniforms {
                velocity: [-0.22, -3.6, 0.0, 0.008],
                color: [0.72, 0.85, 1.0, 0.72],
                sway: [0.0, state.time_sec, half_w, half_h],
            },
            WeatherKind::Snow => WeatherUniforms {
                velocity: [0.08, -0.45, 0.0, 0.016],
                color: [0.95, 0.97, 1.0, 0.85],
                sway: [0.16, state.time_sec, half_w, half_h],
            },
        };
        self.queue.write_buffer(&self.weather_uniform_buf, 0, bytemuck::bytes_of(&wu));

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("SceneEncoder"),
        });

        let clear_col = match state.world {
            WorldKind::Neon => wgpu::Color { r: 0.015, g: 0.023, b: 0.05, a: 1.0 },
            _ => wgpu::Color {
                r: atmo.horizon_color.x as f64,
                g: atmo.horizon_color.y as f64,
                b: atmo.horizon_color.z as f64,
                a: 1.0,
            },
        };

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ScenePass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.rt_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_col),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.rt_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            rpass.set_bind_group(0, &self.scene_bind_group, &[]);
            rpass.set_bind_group(1, &self.atlas_bind_group, &[]);
            rpass.set_bind_group(2, &self.lowres_bind_group, &[]);
            rpass.set_bind_group(3, &self.weather_bind_group, &[]);

            // Confine the world pass to the window aperture: defence in depth on
            // top of the shader z-clip, and avoids world fragment work outside it.
            if state.window_effect {
                let rt_w = self.rt_width;
                let rt_h = self.rt_height;
                let ax0 = ((0.5 - APERTURE_X_FRAC * 0.5) * rt_w as f32).floor().max(0.0) as u32;
                let ay0 = ((0.5 - APERTURE_Y_FRAC * 0.5) * rt_h as f32).floor().max(0.0) as u32;
                let ax1 = ((0.5 + APERTURE_X_FRAC * 0.5) * rt_w as f32).ceil().min(rt_w as f32) as u32;
                let ay1 = ((0.5 + APERTURE_Y_FRAC * 0.5) * rt_h as f32).ceil().min(rt_h as f32) as u32;
                let sw = ax1.saturating_sub(ax0).max(1);
                let sh = ay1.saturating_sub(ay0).max(1);
                rpass.set_scissor_rect(ax0, ay0, sw, sh);
            }

            match state.world {
                WorldKind::Voxel => {
                    rpass.set_pipeline(&self.simple_pipeline);
                    rpass.set_vertex_buffer(0, self.voxel_buf.slice(..));
                    rpass.draw(0..self.voxel_count, 0..1);
                }
                WorldKind::Neon => {
                    rpass.set_pipeline(&self.lines_pipeline);
                    rpass.set_vertex_buffer(0, self.neon_buf.slice(..));
                    rpass.draw(0..self.neon_count, 0..1);
                }
                WorldKind::BlueMap => {
                    // 1. Batched hires tiles with CPU frustum culling (1 draw call per tile!)
                    let cam_x = state.bm_origin.x;
                    let cam_z = state.bm_origin.z;
                    // Same radius as lod.x in the shader (LOD1 discards at
                    // <= radius); the tiny epsilon absorbs float rounding.
                    let radius = state.bm_hires_radius.max(1.0) + 0.05;
                    rpass.set_pipeline(&self.block_pipeline);
                    for tile in &self.hires_tiles {
                        if frustum.is_aabb_outside(tile.aabb_min, tile.aabb_max) {
                            continue;
                        }
                        // LOD1 only discards for tiles inside the 32x32 hires
                        // mask window; outside it, drawing hires would double
                        // up with LOD1 terrain.
                        let tsz = self.bm_tile_size.max(1e-3);
                        let tx = ((tile.tile_min_xz[0] - self.bm_translate[0]) / tsz).round();
                        let tz = ((tile.tile_min_xz[1] - self.bm_translate[1]) / tsz).round();
                        if !(-16.0..=15.0).contains(&tx) || !(-16.0..=15.0).contains(&tz) {
                            continue;
                        }
                        if !tile_within_radius(tile, cam_x, cam_z, radius) {
                            continue;
                        }
                        rpass.set_vertex_buffer(0, tile.vertex_buf.slice(..));
                        rpass.set_index_buffer(tile.index_buf.slice(..), tile.index_format);
                        rpass.draw_indexed(0..tile.index_count, 0, 0..1);
                    }
                    // 2. Distant 60-chunk LOD1 terrain
                    rpass.set_pipeline(&self.lowres_pipeline);
                    for lt in &self.lowres_tiles {
                        if frustum.is_aabb_outside(lt.aabb_min, lt.aabb_max) {
                            continue;
                        }
                        rpass.set_bind_group(2, &lt.bind_group, &[]);
                        rpass.set_vertex_buffer(0, lt.vertex_buf.slice(..));
                        rpass.set_index_buffer(lt.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                        for ch in &lt.chunks {
                            if frustum.is_aabb_outside(ch.aabb_min, ch.aabb_max) {
                                continue;
                            }
                            rpass.draw_indexed(
                                ch.index_start..ch.index_start + ch.index_count,
                                0,
                                0..1,
                            );
                        }
                    }
                    rpass.set_bind_group(2, &self.lowres_bind_group, &[]);
                }
                WorldKind::Village => {
                    if let Some(ref vm) = self.village_gpu {
                            rpass.set_pipeline(&self.model_pipeline);
                        rpass.set_bind_group(0, &vm.bind_group, &[]);
                        rpass.set_vertex_buffer(0, vm.vertex_buf.slice(..));
                        rpass.set_index_buffer(vm.index_buf.slice(..), wgpu::IndexFormat::Uint16);
                        for ch in &vm.chunks {
                            if frustum.is_aabb_outside(ch.aabb_min, ch.aabb_max) {
                                continue;
                            }
                            rpass.draw_indexed(
                                ch.index_start..ch.index_start + ch.index_count,
                                ch.vertex_start as i32,
                                0..1,
                            );
                        }
                        rpass.set_bind_group(0, &self.scene_bind_group, &[]);
                    }
                }
            }

            // Restore full-frame scissor for the wall/trim/sky/weather/glass passes.
            rpass.set_scissor_rect(0, 0, self.rt_width, self.rt_height);

            // Window surround: wall with aperture + reveals, then protruding trim/sill.
            // Drawn with the identity-model frame bind group (all coordinates in meters).
            if state.window_effect {
                rpass.set_bind_group(0, &self.frame_bind_group, &[]);
                rpass.set_pipeline(&self.wall_pipeline);
                rpass.set_vertex_buffer(0, self.wall_buf.slice(..));
                rpass.draw(0..self.wall_count, 0..1);

                rpass.set_pipeline(&self.trim_pipeline);
                rpass.set_vertex_buffer(0, self.frame_buf.slice(..));
                rpass.draw(0..self.frame_count, 0..1);

                rpass.set_bind_group(0, &self.scene_bind_group, &[]);
            }

            if state.world != WorldKind::Neon {
                rpass.set_pipeline(&self.sky_pipeline);
                rpass.set_vertex_buffer(0, self.sky_buf.slice(..));
                rpass.draw(0..self.sky_count, 0..1);
            }

            if state.weather != WeatherKind::Off {
                rpass.set_pipeline(&self.weather_pipeline);
                rpass.draw(0..6, 0..260);
            }

            // Glass last: alpha blended, no depth write, so it tints the world
            // and weather seen through the aperture without hiding the frame.
            if state.window_effect {
                rpass.set_bind_group(0, &self.frame_bind_group, &[]);
                rpass.set_pipeline(&self.glass_pipeline);
                rpass.set_vertex_buffer(0, self.glass_buf.slice(..));
                rpass.draw(0..self.glass_count, 0..1);
                rpass.set_bind_group(0, &self.scene_bind_group, &[]);
            }
        }

        self.queue.submit(std::iter::once(encoder.finish()));
    }

    /// Lazily loads the Minecraft Village GLB on first use and keeps it cached
    /// in GPU/CPU memory so switching worlds or mapping modes never reloads it.
    pub fn ensure_village_loaded(&mut self, assets_dir: &std::path::Path) {
        if self.village_gpu.is_some() || self.village_attempted {
            return;
        }
        // Missing file is retried (user may drop it in later), but not on every
        // frame — scanning the models/Downloads dirs at 60 Hz is wasteful.
        if let Some(t) = self.village_last_try {
            if t.elapsed().as_secs_f32() < 2.0 {
                return;
            }
        }
        let Some(path) = model::find_village_model(assets_dir) else {
            self.village_last_try = Some(std::time::Instant::now());
            self.village_error = Some(
                "Модель не найдена: положите village.glb в assets/models/ или в ~/Downloads"
                    .to_string(),
            );
            return;
        };
        match model::load_glb_model(&path) {
            Ok(asset) if asset.vertices.is_empty() || asset.indices.is_empty() => {
                self.village_error = Some("Ошибка загрузки модели: пустая геометрия".to_string());
                self.village_fail_count += 1;
                self.village_last_try = Some(std::time::Instant::now());
                if self.village_fail_count >= 3 {
                    self.village_attempted = true;
                }
            }
            Ok(asset) => {
                let (mip_data, mip_levels) = model::build_mip_chain(
                    &asset.texture_rgba,
                    asset.texture_size,
                    asset.texture_size,
                );
                let vertex_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("VillageVB"),
                    contents: bytemuck::cast_slice(&asset.vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                let index_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("VillageIB"),
                    contents: bytemuck::cast_slice(&asset.indices),
                    usage: wgpu::BufferUsages::INDEX,
                });
                let tex = self.device.create_texture_with_data(
                    &self.queue,
                    &wgpu::TextureDescriptor {
                        label: Some("VillageTexture"),
                        size: wgpu::Extent3d {
                            width: asset.texture_size.max(1),
                            height: asset.texture_size.max(1),
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: mip_levels.max(1),
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING
                            | wgpu::TextureUsages::COPY_DST,
                        view_formats: &[],
                    },
                    wgpu::util::TextureDataOrder::LayerMajor,
                    &mip_data,
                );
                let tex_view = tex.create_view(&Default::default());
                let sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
                    label: Some("VillageSampler"),
                    address_mode_u: wgpu::AddressMode::ClampToEdge,
                    address_mode_v: wgpu::AddressMode::ClampToEdge,
                    address_mode_w: wgpu::AddressMode::ClampToEdge,
                    mag_filter: wgpu::FilterMode::Nearest,
                    min_filter: wgpu::FilterMode::Linear,
                    mipmap_filter: wgpu::FilterMode::Linear,
                    ..Default::default()
                });
                let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("VillageBG"),
                    layout: &self.model_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.scene_uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&tex_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&sampler),
                        },
                    ],
                });
                self.village_gpu = Some(GpuVillage {
                    vertex_buf,
                    index_buf,
                    bind_group,
                    chunks: asset.chunks,
                    positions: asset.positions,
                    indices: asset.indices,
                });
                self.village_error = None;
                self.village_attempted = true;
            }
            Err(e) => {
                // Retry a couple of times (a partially downloaded GLB may
                // finish later), then stop re-parsing a permanently bad file.
                self.village_error = Some(format!("Ошибка загрузки модели: {e}"));
                self.village_fail_count += 1;
                self.village_last_try = Some(std::time::Instant::now());
                if self.village_fail_count >= 3 {
                    self.village_attempted = true;
                }
            }
        }
    }

    pub fn village_error(&self) -> Option<&str> {
        self.village_error.as_deref()
    }

    /// Unprojects a preview-relative NDC point into the village model and
    /// returns the nearest triangle hit point in model coordinates.
    pub fn pick_village(&self, state: &RenderState, ndc_x: f32, ndc_y: f32) -> Option<Vec3> {
        // Clicks on the opaque wall/trim around the aperture must not pick
        // hidden Village geometry behind the wall.
        if state.window_effect
            && (ndc_x.abs() > APERTURE_X_FRAC || ndc_y.abs() > APERTURE_Y_FRAC)
        {
            return None;
        }
        let gpu = self.village_gpu.as_ref()?;
        let k = state.fov_scale.clamp(0.3, 3.0);
        let vp = off_axis_view_proj(state.eye, state.portal_w * k, state.portal_h * k, 0.05, 600.0);
        let model = village_model_matrix(state);
        let m = vp * model;
        let det = m.determinant();
        if !det.is_finite() || det.abs() < 1e-12 {
            return None;
        }
        let inv = m.inverse();
        let mut p0 = inv * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let mut p1 = inv * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        if !p0.is_finite() || !p1.is_finite() || p0.w.abs() < 1e-9 || p1.w.abs() < 1e-9 {
            return None;
        }
        p0 /= p0.w;
        p1 /= p1.w;
        let origin = p0.truncate();
        let dir = (p1.truncate() - origin).normalize_or_zero();
        if !origin.is_finite() || !dir.is_finite() || dir.length_squared() < 1e-12 {
            return None;
        }
        model::raycast_model(&gpu.positions, &gpu.indices, &gpu.chunks, origin, dir)
            .filter(|hit| hit.is_finite())
    }

    pub fn render_to_window(
        &mut self,
        win_surf: &mut WindowSurface,
        surfaces: &[Surface],
        opts: WindowRenderOpts,
        egui_paint: Option<(egui::FullOutput, &egui::Context)>,
    ) {
        let frame = match win_surf.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                win_surf.surface.configure(&self.device, &win_surf.config);
                return;
            }
            Err(wgpu::SurfaceError::Timeout) => return,
            Err(e) => {
                // Log non-timeout failures (OOM/Other often means device loss)
                // instead of silently dropping every frame.
                eprintln!("[surface] get_current_texture: {e:?}");
                return;
            }
        };
        let tex_w = frame.texture.width();
        let tex_h = frame.texture.height();
        if tex_w == 0 || tex_h == 0 {
            return;
        }
        win_surf.config.width = tex_w;
        win_surf.config.height = tex_h;

        let view = frame.texture.create_view(&Default::default());
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("OutputEncoder"),
        });

        if opts.input_viewport_px.is_some() {
            let input_mu = MapperUniforms {
                homography: mat3_to_wgsl(Mat3::IDENTITY),
                input_rect: [0.0, 0.0, 1.0, 1.0],
                params: [0.0, 1.0, 0.0, 0.0],
                flags: [0.0, 0.0, 0.0, if win_surf.is_srgb { 1.0 } else { 0.0 }],
                extra: [0.0, 1.0, 0.0, 0.0],
                markers: [0.0; 4],
                markers2: [0.0; 4],
            };
            self.queue.write_buffer(&self.input_ub, 0, bytemuck::bytes_of(&input_mu));
        }

        let set_vp = |rpass: &mut wgpu::RenderPass<'_>, vp: [f32; 4]| {
            let max_w = tex_w as f32;
            let max_h = tex_h as f32;
            let sx = (vp[0].floor().clamp(0.0, (max_w - 1.0).max(0.0)) as u32)
                .min(tex_w.saturating_sub(1));
            let sy = (vp[1].floor().clamp(0.0, (max_h - 1.0).max(0.0)) as u32)
                .min(tex_h.saturating_sub(1));
            let sw = (vp[2].floor().max(1.0) as u32)
                .min(tex_w.saturating_sub(sx))
                .max(1);
            let sh = (vp[3].floor().max(1.0) as u32)
                .min(tex_h.saturating_sub(sy))
                .max(1);
            rpass.set_viewport(sx as f32, sy as f32, sw as f32, sh as f32, 0.0, 1.0);
            rpass.set_scissor_rect(sx, sy, sw, sh);
        };

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("MapperPass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(opts.clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });

            if let Some(ivp) = opts.input_viewport_px {
                set_vp(&mut rpass, ivp);
                rpass.set_pipeline(&self.mapper_pipeline);
                rpass.set_bind_group(0, &self.input_bg, &[]);
                rpass.set_vertex_buffer(0, self.input_vb.slice(..));
                rpass.draw(0..6, 0..1);
            }

            if opts.draw_mapper {
                if let Some(ovp) = opts.mapper_viewport_px {
                    set_vp(&mut rpass, ovp);
                } else {
                    rpass.set_viewport(0.0, 0.0, tex_w as f32, tex_h as f32, 0.0, 1.0);
                    rpass.set_scissor_rect(0, 0, tex_w, tex_h);
                }

                rpass.set_pipeline(&self.mapper_pipeline);
                for (i, s) in surfaces.iter().enumerate() {
                    if !s.enabled {
                        continue;
                    }
                    if let Some(gs) = self.gpu_surfaces.get(i) {
                        if gs.vertex_count == 0 || !gs.valid {
                            continue;
                        }
                        rpass.set_bind_group(0, &gs.bind_group, &[]);
                        rpass.set_vertex_buffer(0, gs.vertex_buf.slice(..));
                        rpass.draw(0..gs.vertex_count, 0..1);
                    }
                }
            }
        }

        // Optional egui UI + handle overlay
        if let (Some((full_output, ctx)), Some(egui_r)) = (egui_paint, win_surf.egui_renderer.as_mut())
        {
            let ppp = full_output.pixels_per_point.max(0.5);
            let screen_desc = egui_wgpu::ScreenDescriptor {
                size_in_pixels: [tex_w, tex_h],
                pixels_per_point: ppp,
            };
            for (id, delta) in &full_output.textures_delta.set {
                egui_r.update_texture(&self.device, &self.queue, *id, delta);
            }
            let tris = ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
            egui_r.update_buffers(&self.device, &self.queue, &mut encoder, &tris, &screen_desc);
            {
                let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("EguiPass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    ..Default::default()
                });
                let mut rpass_static = rpass.forget_lifetime();
                egui_r.render(&mut rpass_static, &tris, &screen_desc);
            }
            for id in &full_output.textures_delta.free {
                egui_r.free_texture(id);
            }
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        frame.present();
    }
}

fn create_render_targets(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView, wgpu::TextureView) {
    let color = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("OffscreenColor"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let depth = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("OffscreenDepth"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let cv = color.create_view(&Default::default());
    let dv = depth.create_view(&Default::default());
    (color, cv, dv)
}

fn tile_within_radius(tile: &GpuHiresTile, cam_x: f32, cam_z: f32, radius: f32) -> bool {
    rect_within_radius_xz(tile.tile_min_xz, tile.tile_max_xz, cam_x, cam_z, radius)
}

fn rect_within_radius_xz(
    min_xz: [f32; 2],
    max_xz: [f32; 2],
    cam_x: f32,
    cam_z: f32,
    radius: f32,
) -> bool {
    if !(cam_x.is_finite()
        && cam_z.is_finite()
        && radius.is_finite()
        && min_xz[0].is_finite()
        && min_xz[1].is_finite()
        && max_xz[0].is_finite()
        && max_xz[1].is_finite())
    {
        return false;
    }
    // Order min/max defensively: f32::clamp panics on inverted bounds (e.g.
    // an AABB built from malformed non-finite vertices).
    let lo_x = min_xz[0].min(max_xz[0]);
    let hi_x = min_xz[0].max(max_xz[0]);
    let lo_z = min_xz[1].min(max_xz[1]);
    let hi_z = min_xz[1].max(max_xz[1]);
    if !(lo_x.is_finite() && hi_x.is_finite() && lo_z.is_finite() && hi_z.is_finite()) {
        return false;
    }
    let nx = cam_x.max(lo_x).min(hi_x);
    let nz = cam_z.max(lo_z).min(hi_z);
    let dx = cam_x - nx;
    let dz = cam_z - nz;
    dx * dx + dz * dz <= radius * radius
}

/// Per-frame BlueMap lighting constants derived from `sun_strength` once on
/// the CPU instead of per fragment in `fs_block`/`fs_lowres`:
/// (bm_sun_col = sun_col * sun_strength, bm_sky_col = sky_col * mix(0.25,1,s),
///  bm_night = night_ambient, bm_sun_tint = LOD1 sun tint).
pub fn bluemap_lighting_uniforms(sun_strength: f32) -> (Vec3, Vec3, Vec3, Vec3) {
    let ss = if sun_strength.is_finite() {
        sun_strength.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let t = ((ss - 0.15) / (0.75 - 0.15)).clamp(0.0, 1.0);
    let t = t * t * (3.0 - 2.0 * t);
    let sun_col = Vec3::new(1.18, 0.72, 0.42).lerp(Vec3::new(1.12, 1.04, 0.92), t);
    let sky_col = Vec3::new(0.24, 0.30, 0.48).lerp(Vec3::new(0.56, 0.68, 0.88), ss);
    let night = Vec3::new(0.09, 0.12, 0.20) * (1.0 - ss * 0.8);
    let tint = Vec3::new(0.20, 0.25, 0.42).lerp(Vec3::new(1.02, 0.99, 0.94), ss);
    (sun_col * ss, sky_col * (0.25 + 0.75 * ss), night, tint)
}

/// Rotates the world-space sun direction and up vector into Village model
/// space (inverse of the camera yaw/pitch rotation in `village_model_matrix`)
/// so the vertex shader can light each vertex with two dot products instead of
/// transforming every normal by a mat4.
pub fn village_light_uniforms(yaw_deg: f32, pitch_deg: f32) -> (Vec3, Vec3) {
    village_light_uniforms_for(
        yaw_deg,
        pitch_deg,
        Vec3::new(0.38, 0.82, 0.42).normalize(),
    )
}

/// Same as `village_light_uniforms` but using the exact world-space sun
/// direction the sky shader draws, so model shading and sun disc agree.
pub fn village_light_uniforms_for(
    yaw_deg: f32,
    pitch_deg: f32,
    light_world: Vec3,
) -> (Vec3, Vec3) {
    let rot = Mat4::from_rotation_x(-pitch_deg.to_radians())
        * Mat4::from_rotation_y(-yaw_deg.to_radians());
    let inv = Mat3::from_mat4(rot).transpose();
    let light = (inv * light_world).normalize_or_zero();
    let up = inv * Vec3::Y;
    (light, up)
}

/// Camera transform for the Village world: the camera sits at `village_pos`
/// (model units) looking along yaw/pitch, and the model is scaled/placed behind
/// the portal plane exactly like the BlueMap world (so head parallax applies).
pub fn village_model_matrix(state: &RenderState) -> Mat4 {
    let t_origin = Mat4::from_translation(-state.village_pos);
    let r_yaw = Mat4::from_rotation_y(-state.village_yaw_deg.to_radians());
    let r_pitch = Mat4::from_rotation_x((-state.village_pitch_deg).to_radians());
    let scale_pos = Mat4::from_translation(Vec3::new(0.0, -0.05, -0.25))
        * Mat4::from_scale(Vec3::splat(state.village_scale.max(0.01)));
    scale_pos * r_pitch * r_yaw * t_origin
}

/// Marker layout in normalized portal UV: (half_u, half_v, centre_x, centre_y)
/// for four square fiducials of `MARKER_SIZE_M` centred at (+-cx, +-cy) metres.
/// Must match `getMarkerWallCorners` in assets/web/tracker.html and the
/// `mp.markers`/`mp.markers2` checks in shaders.wgsl.
pub const MARKER_SIZE_M: f32 = 0.208;
pub const MARKER_CX_M: f32 = 0.672;
pub const MARKER_CY_M: f32 = 0.322;

pub fn marker_layout_uv(portal_w: f32, portal_h: f32) -> (f32, f32, f32, f32) {
    let pw = portal_w.max(0.2);
    let ph = portal_h.max(0.2);
    // One common half-size in metres keeps markers square on any aspect while
    // still leaving room for two of them side by side (<= 22% of each axis).
    let half_m = (MARKER_SIZE_M * 0.5).min(pw * 0.22).min(ph * 0.22);
    let half_u = half_m / pw;
    let half_v = half_m / ph;
    let cx_u = (MARKER_CX_M / pw).clamp(half_u + 0.01, (0.5 - half_u - 0.01).max(half_u + 0.01));
    let cy_v = (MARKER_CY_M / ph).clamp(half_v + 0.01, (0.5 - half_v - 0.01).max(half_v + 0.01));
    (half_u, half_v, cx_u, cy_v)
}

/// Computes the camera position (`village_pos`) that places `hit` exactly in
/// the middle of the window for the current off-axis eye and yaw/pitch, at
/// roughly `focus` model units of scaled viewing distance.
///
/// The window's center ray in world space is the line through the portal
/// center and the eye (`w = mu * eye`), so with an eye offset from mouse/phone
/// tracking the picked point stays centered instead of drifting sideways.
pub fn village_focus_pos(
    hit: Vec3,
    yaw_deg: f32,
    pitch_deg: f32,
    eye: Vec3,
    scale: f32,
    focus: f32,
) -> Vec3 {
    let yaw = yaw_deg.to_radians();
    let pitch = pitch_deg.to_radians();
    let rot = Mat4::from_rotation_x(-pitch) * Mat4::from_rotation_y(-yaw);
    let scale = scale.max(0.01);
    let ez = eye.z.max(0.2);
    let eye_len = Vec3::new(eye.x, eye.y, ez).length().max(0.2);
    // Pick mu so the hit lands `focus` model units behind the portal plane
    // (world z = -0.25 - scale * focus), matching the previous zoom level.
    // With mu < 0 the point w = mu * eye stays behind the wall plane, so no
    // geometry can poke in front of the window frame.
    let mu = 1.0 - (ez + 0.25 + scale * focus) / eye_len;
    // Must match the translation in `village_model_matrix`.
    let t0 = Vec3::new(0.0, -0.05, -0.25);
    let target = mu * eye - t0;
    let dir_model = rot
        .inverse()
        .transform_vector3(target.normalize_or_zero())
        .normalize_or_zero();
    if dir_model.length_squared() < 0.5 {
        return hit - rot.inverse().transform_vector3(Vec3::NEG_Z) * focus;
    }
    hit - dir_model * (target.length() / scale)
}

/// Six clip-space frustum planes extracted once per frame (WebGPU clip volume:
/// -w <= x,y <= w, 0 <= z <= w). Culling an AABB is 6 dot products with the
/// p-vertex instead of transforming all 8 corners by the matrix.
#[derive(Clone, Copy)]
pub struct Frustum {
    planes: [[f32; 4]; 6],
}

impl Frustum {
    pub fn from_view_proj(m: Mat4) -> Self {
        let r0 = m.row(0);
        let r1 = m.row(1);
        let r2 = m.row(2);
        let r3 = m.row(3);
        let p = |v: Vec4| [v.x, v.y, v.z, v.w];
        Self {
            planes: [
                p(r3 + r0), // left:   x >= -w
                p(r3 - r0), // right:  x <=  w
                p(r3 + r1), // bottom: y >= -w
                p(r3 - r1), // top:    y <=  w
                p(r2),      // near:   z >= 0
                p(r3 - r2), // far:    z <=  w
            ],
        }
    }

    /// True if all 8 corners of the AABB are outside one common plane.
    #[inline]
    pub fn is_aabb_outside(&self, min: Vec3, max: Vec3) -> bool {
        for pl in &self.planes {
            let x = if pl[0] >= 0.0 { max.x } else { min.x };
            let y = if pl[1] >= 0.0 { max.y } else { min.y };
            let z = if pl[2] >= 0.0 { max.z } else { min.z };
            if pl[0] * x + pl[1] * y + pl[2] * z + pl[3] < 0.0 {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::off_axis_view_proj;

    #[test]
    fn bluemap_lighting_uniforms_match_shader_formulas() {
        // Day: smoothstep -> 1, sky/tint fully lit, no night ambient, no dimming.
        let (sun, sky, night, tint) = bluemap_lighting_uniforms(1.0);
        assert!((sun - Vec3::new(1.12, 1.04, 0.92)).length() < 1e-5);
        assert!((sky - Vec3::new(0.56, 0.68, 0.88)).length() < 1e-5);
        assert!((night - Vec3::new(0.09, 0.12, 0.20) * 0.2).length() < 1e-5);
        assert!((tint - Vec3::new(1.02, 0.99, 0.94)).length() < 1e-5);
        // Night: smoothstep -> 0, sun contribution zero, sky dimmed to 1/4.
        let (sun, sky, night, tint) = bluemap_lighting_uniforms(0.0);
        assert!(sun.length() < 1e-6);
        assert!((sky - Vec3::new(0.24, 0.30, 0.48) * 0.25).length() < 1e-5);
        assert!((night - Vec3::new(0.09, 0.12, 0.20)).length() < 1e-5);
        assert!((tint - Vec3::new(0.20, 0.25, 0.42)).length() < 1e-5);
    }

    #[test]
    fn village_vertex_lighting_matches_normal_matrix_lighting() {
        // The vertex shader lights normals in model space using `village_light`
        // and `village_up`; it must match transforming normals by the model
        // rotation and lighting them in world space.
        let light_world = Vec3::new(0.38, 0.82, 0.42).normalize();
        for &(yaw, pitch) in &[(0.0_f32, 0.0_f32), (30.0, -12.0), (-75.0, 25.0), (140.0, -60.0)] {
            let rot = Mat4::from_rotation_x(-pitch.to_radians())
                * Mat4::from_rotation_y(-yaw.to_radians());
            let (light_m, up_m) = village_light_uniforms(yaw, pitch);
            for normal in [
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.3, -0.7, 0.648).normalize(),
            ] {
                let world = (Mat3::from_mat4(rot) * normal).normalize();
                let world_shade =
                    0.58 + 0.16 * world.y.clamp(0.0, 1.0) + 0.42 * world.dot(light_world).abs();
                let model_shade = 0.58
                    + 0.16 * normal.dot(up_m).clamp(0.0, 1.0)
                    + 0.42 * normal.dot(light_m).abs();
                assert!(
                    (world_shade - model_shade).abs() < 1e-4,
                    "shade mismatch {world_shade} vs {model_shade} yaw={yaw} pitch={pitch} n={normal:?}"
                );
            }
        }
    }

    #[test]
    fn marker_layout_stays_inside_portal() {
        for &(w, h) in &[(1.6_f32, 0.9_f32), (1.0, 1.0), (4.0, 0.6), (0.4, 1.2)] {
            let (hu, hv, cu, cv) = marker_layout_uv(w, h);
            assert!(hu > 0.0 && hv > 0.0);
            assert!(cu - hu >= 0.0 && cu + hu <= 0.5, "u out for {w}x{h}");
            assert!(cv - hv >= 0.0 && cv + hv <= 0.5, "v out for {w}x{h}");
            // Marker is physically square in metres.
            let sm = 2.0 * hu * w;
            let sh = 2.0 * hv * h;
            assert!((sm - sh).abs() < 1e-3, "not square {sm} vs {sh} for {w}x{h}");
        }
        // Default 1.6x0.9 window: frame-corner markers (as before the inset
        // experiment) so they stay outside the visible picture.
        let (hu, hv, cu, cv) = marker_layout_uv(1.6, 0.9);
        assert!((hu - 0.065).abs() < 1e-5);
        assert!((hv - 0.11555556).abs() < 1e-5);
        assert!((cu - 0.42).abs() < 1e-5);
        assert!((cv - 0.35777777).abs() < 1e-5);
    }

    #[test]
    fn frustum_planes_match_corner_test() {
        // Reference: per-corner test (outside only if one plane excludes all 8).
        fn corner_test(mvp: Mat4, min: Vec3, max: Vec3) -> bool {
            let corners = [
                Vec4::new(min.x, min.y, min.z, 1.0),
                Vec4::new(max.x, min.y, min.z, 1.0),
                Vec4::new(min.x, max.y, min.z, 1.0),
                Vec4::new(max.x, max.y, min.z, 1.0),
                Vec4::new(min.x, min.y, max.z, 1.0),
                Vec4::new(max.x, min.y, max.z, 1.0),
                Vec4::new(min.x, max.y, max.z, 1.0),
                Vec4::new(max.x, max.y, max.z, 1.0),
            ];
            let mut counts = [0u8; 6];
            for c in corners {
                let p = mvp * c;
                counts[0] += (p.x < -p.w) as u8;
                counts[1] += (p.x > p.w) as u8;
                counts[2] += (p.y < -p.w) as u8;
                counts[3] += (p.y > p.w) as u8;
                counts[4] += (p.z < 0.0) as u8;
                counts[5] += (p.z > p.w) as u8;
            }
            counts.iter().any(|&n| n == 8)
        }
        let vp = off_axis_view_proj(Vec3::new(0.0, 0.0, 2.0), 1.6, 0.9, 0.05, 600.0);
        let model = Mat4::from_translation(Vec3::new(0.0, -0.05, -0.25))
            * Mat4::from_scale(Vec3::splat(0.25))
            * Mat4::from_rotation_x(0.21)
            * Mat4::from_translation(Vec3::new(0.0, -30.0, -80.0));
        let mvp = vp * model;
        let frustum = Frustum::from_view_proj(mvp);
        let mut outside = 0;
        let mut inside = 0;
        for ix in 0..7 {
            for iy in 0..7 {
                for iz in 0..7 {
                    let min = Vec3::new(-160.0 + ix as f32 * 46.0, -5.0 + iy as f32 * 17.0, -180.0 + iz as f32 * 50.0);
                    let max = min + Vec3::new(35.0, 12.0, 30.0);
                    let a = corner_test(mvp, min, max);
                    let b = frustum.is_aabb_outside(min, max);
                    assert_eq!(a, b, "mismatch for box {min:?}..{max:?}");
                    if b { outside += 1; } else { inside += 1; }
                }
            }
        }
        assert!(outside > 10 && inside > 10, "outside={outside} inside={inside}");
    }

    #[test]
    fn village_focus_pos_centers_picked_point_for_any_eye_offset() {
        // With tracking-driven eye offsets, the old `hit - (-Z) * focus`
        // recentering left the picked point far off-center (up to ~0.4 NDC).
        // `village_focus_pos` must land it exactly at NDC (0, 0).
        let cases: [(f32, f32, Vec3, Vec3); 5] = [
            // yaw, pitch, eye, pos
            (0.0, 0.0, Vec3::new(0.0, 0.0, 2.0), Vec3::new(0.0, 30.0, 80.0)),
            (30.0, -12.0, Vec3::new(0.6, -0.3, 2.0), Vec3::new(-10.0, 20.0, 55.0)),
            (-75.0, 25.0, Vec3::new(-0.7, 0.4, 1.4), Vec3::new(40.0, 12.0, -30.0)),
            (140.0, -60.0, Vec3::new(0.8, 0.45, 2.0), Vec3::new(5.0, 40.0, 10.0)),
            (0.0, -12.0, Vec3::new(0.0, 0.0, 2.0), Vec3::new(0.0, 30.0, 80.0)),
        ];
        let scale = 0.2_f32;
        let portal_w = 1.6_f32;
        let portal_h = 0.9_f32;
        for (yaw, pitch, eye, start_pos) in cases {
            let rot = Mat4::from_rotation_x(-pitch.to_radians())
                * Mat4::from_rotation_y(-yaw.to_radians());
            let model_of = |pos: Vec3| {
                Mat4::from_translation(Vec3::new(0.0, -0.05, -0.25))
                    * Mat4::from_scale(Vec3::splat(scale))
                    * rot
                    * Mat4::from_translation(-pos)
            };
            // A point roughly 20 model units ahead of the current camera.
            let ahead = rot.inverse().transform_vector3(Vec3::NEG_Z);
            let hit = start_pos + ahead * 20.0;
            let focus = 12.0_f32;
            let new_pos = village_focus_pos(hit, yaw, pitch, eye, scale, focus);
            let vp = off_axis_view_proj(eye, portal_w, portal_h, 0.05, 600.0);
            let clip = vp * model_of(new_pos) * hit.extend(1.0);
            assert!(clip.w > 0.0, "point must stay in front of the camera");
            let ndc = clip.truncate() / clip.w;
            assert!(
                ndc.x.abs() < 1e-3 && ndc.y.abs() < 1e-3,
                "picked point off-center: ndc={ndc:?} for yaw={yaw} pitch={pitch} eye={eye:?}"
            );
            // The picked point must stay behind the wall plane (z < 0), never
            // in front of the portal where it would cover the window frame.
            let world = model_of(new_pos) * hit.extend(1.0);
            assert!(
                world.z < -0.05,
                "picked point in front of wall: z={} (focus={focus})",
                world.z
            );
        }
    }

    #[test]
    fn tile_radius_handles_inverted_and_nonfinite_rects() {
        // The full-tile radius test must match the shader's tile rect and
        // must never panic on malformed (inverted/NaN) bounds.
        assert!(rect_within_radius_xz([0.0, 0.0], [32.0, 32.0], 16.0, 16.0, 5.0));
        assert!(!rect_within_radius_xz([0.0, 0.0], [32.0, 32.0], 100.0, 16.0, 5.0));
        assert!(rect_within_radius_xz([32.0, 32.0], [0.0, 0.0], 50.0, 16.0, 20.0));
        assert!(!rect_within_radius_xz([f32::INFINITY, 0.0], [f32::NEG_INFINITY, 1.0], 0.0, 0.0, 1.0));
        assert!(!rect_within_radius_xz([f32::NAN, 0.0], [1.0, 1.0], 0.0, 0.0, 1.0));
        assert!(!rect_within_radius_xz([0.0, 0.0], [1.0, 1.0], f32::NAN, 0.0, 1.0));
    }
}
