//! 干渉膜（`MODEL_IRIDESCENT`）のテクスチャの a は膜厚で、透け具合ではない。
//! 膜の薄い所や無い所でも、物の本体は不透明のまま残ること。

mod common;

use common::{at, camera, center, gpu, plain, renderer, N};
use seimei::{MODEL_IRIDESCENT, MODEL_STANDARD};

const BLACK: f64 = 0.0;
const WHITE: f64 = 1.0;

#[test]
fn film_thickness_is_not_opacity() {
    let Some(g) = gpu() else { return };
    let mut r = renderer(&g, plain());
    // テクスチャの a が一様な立方体を、背景 `back` の上に描いた時の真ん中の色
    let mut over = |model: f32, texture_alpha: u8, opacity: f32, back: f64| {
        let id = format!("cube{texture_alpha}");
        r.register_texture_rgba(&id, 1, 1, &[120, 90, 60, texture_alpha]);
        r.add_mesh(&id, &seimei::procedural::cube(150.0), Some(id.clone()));
        r.set_clear_color(back, back, back);
        let mut cube = at(&id, [0.0; 3], [1.0, 1.0, 1.0, opacity]);
        cube.1.model_id = model;
        // z は干渉膜だと膜厚の倍率。標準材では別の意味（溶解）なので 0 のまま
        cube.1.material = [0.0, 0.4, if model == MODEL_IRIDESCENT { 2.0 } else { 0.0 }, 0.0];
        let opaque_count = usize::from(opacity >= 1.0);
        center(&r.render_offscreen(&camera(200.0), &[cube], opaque_count, N, N).expect("render"))
    };

    for film in [0, 3, 128, 255] {
        let (black, white) = (over(MODEL_IRIDESCENT, film, 1.0, BLACK), over(MODEL_IRIDESCENT, film, 1.0, WHITE));
        assert_eq!(black, white, "膜厚 {film} の所から背景が透ける");
    }

    // 透けるはずの物は、今までどおり透ける
    assert_ne!(over(MODEL_IRIDESCENT, 128, 0.5, BLACK), over(MODEL_IRIDESCENT, 128, 0.5, WHITE), "半透明の指定が効かない");
    assert_eq!(over(MODEL_STANDARD, 0, 1.0, WHITE), [255; 3], "普通の材質で、テクスチャの穴が抜けない");
}
