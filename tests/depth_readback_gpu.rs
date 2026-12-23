//! `render_offscreen_with_linear_depth` が返す深度が、視点からの実際の奥行き（世界単位）になるか。
//!
//! 深度バッファの値を戻す式は射影行列の逆で、片方だけ変えると黙ってずれる（値はもっともらしいまま）。
//! 位置の分かっている面を透視・正投影の両方で描いて、寸法と比べる。

mod common;

use common::{at, camera, gpu, plain, renderer, N, WHITE};
use seimei::math::Point3;

#[test]
fn linear_depth_is_the_distance_from_the_eye() {
    let Some(g) = gpu() else { return };
    let mut r = renderer(&g, plain());
    r.add_mesh("cube", &seimei::procedural::cube(100.0), None);
    // 視点は箱の中心から 1000 手前。箱の手前の面までは 950、右半分を隠さない所の奥の箱の面までは 1950
    let boxes = [at("cube", [0.0; 3], WHITE), at("cube", [150.0, 1000.0, 0.0], WHITE)];
    for is_orthographic in [false, true] {
        let mut cam = camera(1000.0);
        cam.position = Point3::new(0.0, -1000.0, 0.0);
        cam.is_orthographic = is_orthographic;
        cam.ortho_width = 500.0;
        cam.fov = 28.0; // 手前の箱の面で横幅が約 470
        let (_, depth) = r
            .render_offscreen_with_linear_depth(&cam, &boxes, boxes.len(), N, N)
            .expect("render");
        let read = |x: u32, y: u32| depth[(y * N + x) as usize];
        // 奥の箱の中心が写る横位置（正投影は幅 500 の中の 150、透視は 1950 先の幅の中の 150）
        let half_width = if is_orthographic { 250.0 } else { 1950.0 * (cam.fov.to_radians() / 2.0).tan() };
        let far_box = ((1.0 + 150.0 / half_width) * 0.5 * N as f64) as u32;
        for (what, got, want) in [("手前", read(N / 2, N / 2), 950.0), ("奥", read(far_box, N / 2), 1950.0)] {
            assert!((got - want).abs() < 0.5, "正投影={is_orthographic} {what}の面: {want} のはずが {got}");
        }
        assert!(read(0, 0).is_infinite(), "何も描いていない画素は無限遠");
    }
}
