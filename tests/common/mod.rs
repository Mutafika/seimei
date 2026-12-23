//! 実 GPU で描いて画素を比べるテストの共通部品。
//! アダプタが取れない環境では [`gpu`] が `None` を返すので、呼び出し側は何もせずに通す。
#![allow(dead_code)] // テストごとに使う部品が違う

use seimei::math::Point3;
use seimei::{Camera, InstanceData, Light, QualityPreset, QualitySettings, Renderer, MULTI_DRAW_FEATURES};
use std::sync::Arc;

/// 描く絵の一辺（px）
pub const N: u32 = 192;
pub const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];

pub type Gpu = (Arc<wgpu::Device>, Arc<wgpu::Queue>);

/// 一括描画の機能は、あれば付ける（付いていれば既定の経路が一括描画になる）
pub fn gpu() -> Option<Gpu> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: adapter.features() & MULTI_DRAW_FEATURES,
        ..Default::default()
    }))
    .ok()?;
    Some((Arc::new(device), Arc::new(queue)))
}

/// 影も後処理も無い素の設定（`Low` は全部切ってある）
pub fn plain() -> QualitySettings {
    QualitySettings::from_preset(QualityPreset::Low)
}

pub fn renderer(g: &Gpu, quality: QualitySettings) -> Renderer {
    let mut r = Renderer::new(g.0.clone(), g.1.clone(), wgpu::TextureFormat::Rgba8Unorm, N, N).expect("renderer");
    r.set_quality(quality).expect("quality");
    r.update_lights([0.25; 3], &[Light::directional([0.5, -0.4, 0.77], [1.0; 3], 2.0)], false);
    r
}

/// 原点を斜め上から見るカメラ。`d` は視点の各軸の離れ（世界単位）
pub fn camera(d: f64) -> Camera {
    let mut c = Camera::new();
    c.aspect = 1.0;
    c.position = Point3::new(d, -d * 1.25, d);
    c.target = Point3::new(0.0, 0.0, 0.0);
    c.near = d * 0.01;
    c.far = d * 100.0;
    c
}

pub fn at(id: &str, position: [f32; 3], color: [f32; 4]) -> (String, InstanceData) {
    (id.to_string(), InstanceData::from_transform(position, 0.0, [1.0; 3], color))
}

/// 全部を不透明として描く
pub fn draw(r: &mut Renderer, cam: &Camera, instances: &[(String, InstanceData)]) -> Vec<u8> {
    r.render_offscreen(cam, instances, instances.len(), N, N).expect("render")
}

/// 違う画素の数
pub fn differ(a: &[u8], b: &[u8]) -> usize {
    assert_eq!(a.len(), b.len(), "絵の大きさが違う");
    a.chunks_exact(4).zip(b.chunks_exact(4)).filter(|(x, y)| x != y).count()
}

/// 真ん中の画素の RGB
pub fn center(img: &[u8]) -> [u8; 3] {
    let i = ((N / 2 * N + N / 2) * 4) as usize;
    [img[i], img[i + 1], img[i + 2]]
}
