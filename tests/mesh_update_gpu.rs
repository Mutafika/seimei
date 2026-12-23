//! メッシュの更新で、渡した物と前の設定が落ちないか。
//!
//! 更新は、前の範囲に収まればその場で書き直し、収まらなければ範囲を取り直す。どちらを通っても同じ絵・同じ設定になること。
//! 空の形を渡したら、前の形は（影も）消えること。

mod common;

use common::{at, camera, center, differ, draw, gpu, plain, renderer, Gpu, N, WHITE};
use seimei::procedural::{cube, icosphere};
use seimei::{InstanceData, RenderMesh, Renderer, ShadowQuality, MODEL_BAKED, MODEL_HAIR};

const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];

/// 光の当たり方によらず「頂点色 × 色」がそのまま出る置き方
fn baked(id: &str) -> Vec<(String, InstanceData)> {
    let (id, inst) = at(id, [0.0; 3], WHITE);
    vec![(id, InstanceData { model_id: MODEL_BAKED, ..inst })]
}

#[track_caller]
fn assert_red(r: &mut Renderer, id: &str, when: &str) {
    let [red, green, blue] = center(&draw(r, &camera(200.0), &baked(id)));
    assert!(red > 200 && green < 30 && blue < 30, "{when}: 赤のはずが {:?}", [red, green, blue]);
}

/// 入れ物より大きい形への更新でも、渡した頂点色と、前からのテクスチャ・塗布・カリングの設定が残る
#[test]
fn growing_update_keeps_colors_and_settings() {
    let Some(g) = gpu() else { return };
    let mut r = renderer(&g, plain());
    let big = icosphere(90.0, 4);
    let red = vec![RED; big.vertices.len()];

    r.register_texture_rgba("white", 1, 1, &[255; 4]);
    r.register_texture_rgba("no_paint", 1, 1, &[0; 4]);
    r.add_mesh("m", &cube(150.0), Some("white".into()));
    r.set_mesh_cull("m", false);
    r.set_mesh_paint("m", Some("no_paint".into()), Some("no_paint".into()));

    r.update_mesh_vertices_colored("m", &big, Some(&red));
    assert_red(&mut r, "m", "大きくなる更新");
    let m = r.get_mesh("m").unwrap();
    assert!(!m.cull, "カリングの設定が戻った");
    assert_eq!(m.texture_id.as_deref(), Some("white"));
    assert_eq!(m.paint_texture_id.as_deref(), Some("no_paint"));

    r.update_mesh_vertices_colored("m", &big, Some(&red));
    assert_red(&mut r, "m", "同じ大きさの更新");
    r.update_mesh_vertices_colored("new", &big, Some(&red));
    assert_red(&mut r, "new", "まだ無い id への更新");
}

/// 同じ id を `add_mesh` し直すのは置き換え: テクスチャは渡した物になり、塗布は外れる（カリングの設定は残る）
#[test]
fn adding_again_replaces_textures_and_paint() {
    let Some(g) = gpu() else { return };
    let mut r = renderer(&g, plain());
    r.register_texture_rgba("t", 1, 1, &[255; 4]);
    r.add_mesh("m", &cube(150.0), Some("t".into()));
    r.set_mesh_cull("m", false);
    r.set_mesh_paint("m", Some("t".into()), Some("t".into()));
    r.add_mesh("m", &cube(100.0), None);
    let m = r.get_mesh("m").unwrap();
    assert_eq!((m.texture_id.as_deref(), m.paint_texture_id.as_deref(), m.cull), (None, None, false));
}

/// 足しただけの形と、同じ形で更新した後の形は同じ絵になる（接線を読む髪の艶で見る）
#[test]
fn added_and_updated_meshes_look_the_same() {
    let Some(g) = gpu() else { return };
    let ball = icosphere(110.0, 5);
    let (id, inst) = at("ball", [0.0; 3], [0.35, 0.2, 0.12, 1.0]);
    let hair = [(id, InstanceData { model_id: MODEL_HAIR, ..inst })];
    let mut r = renderer(&g, plain());
    r.add_mesh("ball", &ball, None);
    let added = draw(&mut r, &camera(200.0), &hair);
    r.update_mesh_vertices("ball", &ball);
    let updated = draw(&mut r, &camera(200.0), &hair);
    assert_eq!(differ(&added, &updated), 0, "add_mesh と update_mesh_vertices で艶が違う");
}

/// 描画の経路ごと（一括描画・1 メッシュ 1 命令・WebGL2 のようにメッシュごとにつなぐ）の、影つきのレンダラー
fn renderers(g: &Gpu) -> impl Iterator<Item = (String, Renderer)> {
    [(true, true), (false, true), (false, false)].into_iter().map(|(multi_draw, base_vertex)| {
        let mut r = renderer(g, seimei::QualitySettings { shadow: ShadowQuality::Low, ..plain() });
        r.set_multi_draw(multi_draw);
        r.set_base_vertex(base_vertex);
        let eye = glam::Vec3::new(500.0, -400.0, 770.0);
        let light = glam::Mat4::orthographic_rh(-300.0, 300.0, -300.0, 300.0, 1.0, 3000.0)
            * glam::Mat4::look_at_rh(eye, glam::Vec3::ZERO, glam::Vec3::Z);
        r.update_shadow_matrix(light.to_cols_array_2d());
        r.add_mesh("floor", &cube(400.0), None);
        r.add_mesh("cube", &cube(80.0), None);
        (format!("multi_draw={multi_draw} base_vertex={base_vertex}"), r)
    })
}

/// 空の形を渡すと、その形は影ごと消える。形を渡し直せば元どおり
#[test]
fn empty_mesh_hides_the_previous_shape_and_its_shadow() {
    let Some(g) = gpu() else { return };
    let cam = camera(300.0);
    let floor = at("floor", [0.0, 0.0, -200.0], WHITE);
    let both = [floor.clone(), at("cube", [0.0, 0.0, 80.0], [0.9, 0.4, 0.3, 1.0])];
    for (path, mut r) in renderers(&g) {
        // 不透明と半透明の両方の描き方で見る
        for opaque in [both.len(), 1] {
            let shot = |r: &mut Renderer| r.render_offscreen(&cam, &both, opaque, N, N).expect("render");
            let shown = shot(&mut r);
            let without = draw(&mut r, &cam, std::slice::from_ref(&floor));
            assert!(differ(&shown, &without) > 500, "{path}: 箱と影が写っていない");

            r.update_mesh_vertices("cube", &RenderMesh::new());
            assert_eq!(differ(&shot(&mut r), &without), 0, "{path} 不透明 {opaque}: 空で更新しても前の形か影が残る");
            r.update_mesh_vertices("cube", &cube(80.0));
            assert_eq!(differ(&shot(&mut r), &shown), 0, "{path} 不透明 {opaque}: 形を渡し直しても戻らない");
            r.add_mesh("cube", &RenderMesh::new(), None);
            assert_eq!(differ(&shot(&mut r), &without), 0, "{path} 不透明 {opaque}: 空で置き換えても前の形か影が残る");
            r.add_mesh("cube", &cube(80.0), None);
        }
    }
}

/// 隠している間も登録と設定は残り、利用側が自前のパスでつなげる（wgpu は空の範囲をつなぐと panic する）。
/// 登録していない id に空の形を渡しても、id は増えない
#[test]
fn hidden_mesh_stays_registered_and_can_be_bound_by_outside_passes() {
    let Some(g) = gpu() else { return };
    let mut r = renderer(&g, plain());
    r.update_mesh_vertices("nobody", &RenderMesh::new());
    r.add_mesh("nobody", &RenderMesh::new(), None);
    assert!(!r.has_mesh("nobody"), "空の形で id が増えた");

    r.register_texture_rgba("t", 1, 1, &[255; 4]);
    r.add_mesh("m", &cube(50.0), Some("t".into()));
    r.set_mesh_cull("m", false);
    r.update_mesh_vertices("m", &RenderMesh::new());
    let m = r.get_mesh("m").expect("隠しても登録は残る");
    assert_eq!((m.index_count, m.texture_id.as_deref(), m.cull), (0, Some("t"), false));
    let mut enc = g.0.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: r.depth_view(),
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_vertex_buffer(0, m.vertex_slice());
        pass.set_index_buffer(m.index_slice(), wgpu::IndexFormat::Uint32);
    }
    g.1.submit([enc.finish()]);
}
