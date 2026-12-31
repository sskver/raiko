//! Compiles kernels/ to PTX. rustc writes it directly (--emit=asm), so no PTX linker and no CUDA toolkit is needed:
//! the driver turns PTX into machine code when raiko starts.

use std::env;
use std::process::Command;

mod barriers;

fn main() {
    ["kernels", "build.rs", "barriers.rs"].iter().for_each(|f| println!("cargo::rerun-if-changed={f}"));
    if env::var_os("CARGO_FEATURE_FLASH").is_some() {
        // only src/engine/flash.rs runs these so far. The others need what is made for the 35B's sizes
        compile("kernels", &["--cfg=feature=\"flash\""]);
        for name in ["lab", "stamps"] {
            std::fs::write(format!("{}/{name}.ptx", env::var("OUT_DIR").unwrap()), "").unwrap();
        }
        return;
    }
    compile("kernels", &[]);
    // the experiments, with the real kernels to compare them with
    compile("lab", &["--cfg=lab"]);
    // the same kernels, telling the time as they go
    compile("stamps", &["--cfg=stamps"]);
}

fn compile(name: &str, more: &[&str]) {
    let out = format!("{}/{name}.ptx", env::var("OUT_DIR").unwrap());
    let here = env::var("CARGO_MANIFEST_DIR").unwrap();
    let status = Command::new(env::var("RUSTC").unwrap())
        .args(["--edition=2024", "--crate-name=kernels", "--crate-type=rlib", "--target=nvptx64-nvidia-cuda"])
        .args(["-Ctarget-cpu=sm_70", "-Copt-level=3", "-Ccodegen-units=1", "-Cpanic=abort", "--check-cfg=cfg(lab)", "--check-cfg=cfg(stamps)", "--check-cfg=cfg(feature, values(\"flash\"))"])
        // arrays only become registers once every loop over them is unrolled
        .args(["-Cllvm-args=-unroll-threshold=100000"])
        .args(more)
        .arg(format!("--emit=asm={out}"))
        // rustc leaves files where it runs for a while, under names that another build has too
        .current_dir(env::var("OUT_DIR").unwrap())
        .arg(format!("--remap-path-prefix={here}/="))
        .arg(format!("{here}/kernels/lib.rs"))
        .status()
        .expect("running rustc");
    assert!(status.success(), "the kernels do not compile");
    // a panic, such as for a division by zero, has nowhere to go on the GPU
    let ptx = std::fs::read_to_string(&out).unwrap();
    let missing = ptx.lines().find(|l| l.contains("panic_const"));
    assert!(missing.is_none(), "a kernel can panic: {missing:?}");
    let wrong = barriers::check(&ptx);
    assert!(wrong.is_empty(), "{out}: these kernels may stand still forever, see barriers.rs:\n{}", wrong.join("\n"));
}
