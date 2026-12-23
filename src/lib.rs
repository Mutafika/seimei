//! Seimei — UI非依存 3D レンダリングライブラリ
//!
//! wgpu + glam ベースの PBR レンダラー。
//! egui / sabitori など特定の UI フレームワークに依存しない。

// math / ray は wgpu 非依存なので別クレートに出してある（型だけ借りる利用者に
// 描画スタックを引かせないため）。ここで再エクスポートするので seimei::math::Point3
// や crate::ray::Ray といった既存のパスは変わらない。
pub use seimei_math::math;
pub mod vertex;
pub mod light;
pub mod environment;
pub mod mesh;
pub use seimei_math::ray;
pub mod camera;
pub mod texture;
pub mod pipeline;
pub mod renderer;
pub mod quality;
pub mod ply;
pub mod splat;
pub mod shadow;
pub mod sky;
pub mod post_process;
pub mod dof;
pub mod ssr;
#[cfg(feature = "gltf")]
pub mod gltf;

// re-exports
pub use math::{Point3, BoundingBox, Transform};
pub use vertex::{GpuVertex, InstanceData, LineVertex};
pub use vertex::{
    MODEL_STANDARD, MODEL_SKIN, MODEL_HAIR, MODEL_EYE, MODEL_WATER, MODEL_FLUID, MODEL_GLASS,
    MODEL_JELLY, MODEL_GEL, MODEL_IRIDESCENT, MODEL_BAKED, MODEL_TOON, TOON_BAND_RANGE, pack_toon_band,
};
pub use light::{Light, LightKind, GpuLight, LightHeader, LightStorageData, LightUniform, MAX_LIGHTS};
pub use environment::Environment;
pub use mesh::{Vertex, RenderMesh};
pub use ray::{Ray, RayHit};
pub use camera::{Camera, CameraUniform};
pub use texture::{TextureManager, GpuTexture, TextureError, DEFAULT_TEXTURE_ID};
pub use pipeline::SHADER_SOURCE;
pub use pipeline::create_splat_pipeline;
pub use renderer::{Renderer, RendererError, MeshInstance, PointShadowCaster, RenderView, RenderViewOptions, MULTI_DRAW_FEATURES};
pub use renderer::{depth_to_gray, depth_to_gray_over};
pub use quality::{QualityPreset, QualitySettings, ShadowQuality, MsaaSamples};
pub use ply::{PlyLoader, PlyPointCloud, GaussianCloud, GaussianPoint, PlyError};
pub use splat::{GpuSplat, SplatCloudData, SPLAT_SHADER_SOURCE};
pub use shadow::{create_shadow_pipeline, SHADOW_MAP_SIZE};
pub use sky::{SkyPass, SkyUniform};
pub use post_process::{PostProcessPipeline, GBuffer, SsaoPass, BloomPass, EdgeBevelPass, PixelArtPass, PixelArtParams};
pub use dof::{DofPass, DofParams};
pub use ssr::SsrPass;
pub mod procedural;
#[cfg(feature = "gltf")]
pub use gltf::{load_gltf, load_gltf_from_bytes, GltfScene, GltfPrimitive, GltfMaterial, GltfError};
