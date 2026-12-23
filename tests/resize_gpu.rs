//! 大きさ・内部の縮尺を変えた後も、どの品質でも描けるか。
//!
//! 描き先（深度・MSAA の色）は `set_quality` と `resize` の両方が作り直す。後処理は 1 サンプルの HDR へ描くので、
//! MSAA 4x と後処理を同時に頼む High / Ultra では、`resize` もサンプル数 1 で作らないと落ちる。

mod common;

use common::{at, camera, differ, gpu, plain, renderer, N, WHITE};
use seimei::{MsaaSamples, QualityPreset, QualitySettings};

#[test]
fn every_quality_draws_after_resize_and_rescale() {
    let Some(g) = gpu() else { return };
    let presets = QualityPreset::all().iter().map(|&p| QualitySettings::from_preset(p));
    let msaa_only = QualitySettings { msaa: MsaaSamples::X4, ..plain() };
    for q in presets.chain([msaa_only]) {
        let label = format!("{:?} msaa={:?}", q.preset, q.msaa);
        let mut r = renderer(&g, q.clone());
        r.add_mesh("cube", &seimei::procedural::cube(100.0), None);
        for (w, h, scale) in [(N, N, 1.0), (N / 2, N, 1.0), (N, N, 0.5), (N, N, 1.0)] {
            r.resize(w, h);
            r.set_render_scale(scale);
            assert_eq!(
                r.msaa_view().is_some(),
                r.scene_sample_count() > 1,
                "{label} {w}x{h}: MSAA の色はサンプル数が 2 以上のときだけある"
            );
            let mut cam = camera(200.0);
            cam.aspect = w as f64 / h as f64;
            let mut shot = |instances: &[_]| r.render_offscreen(&cam, instances, instances.len(), w, h).expect("render");
            let (with, without) = (shot(&[at("cube", [0.0; 3], WHITE)]), shot(&[]));
            assert!(differ(&with, &without) > 500, "{label} {w}x{h}x{scale}: 箱が写っていない");
        }
    }
}
