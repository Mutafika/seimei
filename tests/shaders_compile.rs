//! 同梱シェーダが WGSL として通ることを検証する。
//!
//! ⚠ シェーダは実行時までコンパイルされない。このテストが無いと、WGSL の構文エラーや
//!   型の食い違いは「起動したら画面が真っ黒」という形でしか出てこないので、
//!   原因がシェーダなのか、パイプラインなのか、データなのか分からなくなる。
//!
//! ここが落ちたら、パイプラインを疑う前にまずシェーダを疑うこと。

use naga::back::glsl;
use naga::front::wgsl;
use naga::valid::{Capabilities, ModuleInfo, ValidationFlags, Validator};

fn check(name: &str, src: &str) -> (naga::Module, ModuleInfo) {
    let module = match wgsl::parse_str(src) {
        Ok(m) => m,
        Err(e) => panic!("{name}: WGSL の構文が通らない:\n{}", e.emit_to_string(src)),
    };
    let mut v = Validator::new(ValidationFlags::all(), Capabilities::all());
    match v.validate(&module) {
        Ok(info) => (module, info),
        Err(e) => panic!("{name}: WGSL の検証に落ちた:\n{e:?}"),
    }
}

#[test]
fn pbr_compiles() {
    check("pbr.wgsl", seimei::SHADER_SOURCE);
}

/// 空＋体積雲の背景パス。**このテストが無いと、シェーダの構文ミスは起動時 panic でしか
/// 分からない**（実際に `if` の後ろへ return を足して「instructions after return」で落ちた）。
#[test]
fn sky_cloud_compiles() {
    check("sky_cloud.wgsl", include_str!("../shaders/sky_cloud.wgsl"));
}

#[test]
fn refraction_compiles() {
    check("refraction.wgsl", seimei::pipeline::SHADER_REFRACTION_SOURCE);
}

#[test]
fn wide_line_compiles() {
    check("wide line", seimei::pipeline::WIDE_LINE_SHADER_SOURCE);
}

#[test]
fn line_compiles() {
    check("line", seimei::pipeline::LINE_SHADER_SOURCE);
}

/// 本描画のシェーダが WebGL2（GLSL ES 3.00）へ訳せること。訳せない書き方はブラウザで動かすまで分からない
#[test]
fn pbr_translates_to_webgl2() {
    let (module, info) = check("pbr.wgsl", seimei::SHADER_SOURCE);
    let options = glsl::Options {
        version: glsl::Version::Embedded { version: 300, is_webgl: true },
        ..Default::default()
    };
    for (stage, entry) in [(naga::ShaderStage::Vertex, "vs_main"), (naga::ShaderStage::Fragment, "fs_main")] {
        let pipeline = glsl::PipelineOptions { shader_stage: stage, entry_point: entry.into(), multiview: None };
        let mut out = String::new();
        glsl::Writer::new(&mut out, &module, &info, &options, &pipeline, Default::default())
            .and_then(|mut w| w.write())
            .unwrap_or_else(|e| panic!("{entry}: WebGL2 へ訳せない: {e}"));
    }
}
