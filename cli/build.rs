//! Supply the Apple compiler runtime archive explicitly.
//!
//! The statically linked ONNX Runtime objects are compiled with a newer
//! deployment target and emit availability calls to `___isPlatformVersionAtLeast`,
//! which lives in `libclang_rt.osx.a`. Some dependency in this graph switches the
//! final link to `-nodefaultlibs`, which drops that archive, so add it back.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    let Ok(output) = std::process::Command::new("cc")
        .arg("--print-file-name=libclang_rt.osx.a")
        .output()
    else {
        return;
    };
    let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if std::path::Path::new(&path).is_file() {
        println!("cargo:rustc-link-arg={path}");
    }
}
