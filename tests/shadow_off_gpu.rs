//! 影を消した後の絵が、一度も影を点けていない絵に戻るか。
//!
//! 1 単位ほどの小さい場面（メートルで組んだ部屋など）で見る。単位行列のライト VP は世界座標 -1..1 を影の
//! テクスチャに写すので、「単位行列なら範囲外」は mm の大きな場面でしか成り立たない。

mod common;

use common::{at, camera, differ, draw, gpu, plain, renderer, WHITE};
use seimei::{QualitySettings, Renderer, ShadowQuality};

#[test]
fn turning_shadows_off_leaves_nothing_behind() {
    let Some(g) = gpu() else { return };
    let cam = camera(1.5);
    let ball = [at("ball", [0.0; 3], WHITE)];
    let shadowed = || QualitySettings { shadow: ShadowQuality::Low, ..plain() };
    let shot = |prepare: &dyn Fn(&mut Renderer)| {
        let mut r = renderer(&g, plain());
        r.add_mesh("ball", &seimei::procedural::icosphere(0.5, 4), None);
        prepare(&mut r);
        draw(&mut r, &cam, &ball)
    };
    let never = shot(&|_| {});
    let off_again = shot(&|r| {
        r.set_quality(shadowed()).expect("quality");
        r.set_quality(plain()).expect("quality");
    });
    assert_eq!(differ(&never, &off_again), 0, "点けて消した影が残る");
    let identity = shot(&|r| {
        r.set_quality(shadowed()).expect("quality");
        r.update_shadow_matrix(glam::Mat4::IDENTITY.to_cols_array_2d());
    });
    assert_eq!(differ(&never, &identity), 0, "単位行列は「影なし」のはず");
}
