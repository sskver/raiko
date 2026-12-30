//! Compiles kernels/ to PTX. rustc writes it directly (--emit=asm), so no PTX linker and no CUDA toolkit is needed:
//! the driver turns PTX into machine code when raiko starts.

use std::env;
use std::process::Command;

fn main() {
    println!("cargo::rerun-if-changed=kernels");
    compile("kernels", &[]);
    // the experiments, with the real kernels to compare them with
    compile("lab", &["--cfg=lab"]);
    // the same kernels, telling the time as they go
    compile("stamps", &["--cfg=stamps"]);
}

fn compile(name: &str, more: &[&str]) {
    let out = format!("{}/{name}.ptx", env::var("OUT_DIR").unwrap());
    let status = Command::new(env::var("RUSTC").unwrap())
        .args(["--edition=2024", "--crate-name=kernels", "--crate-type=rlib", "--target=nvptx64-nvidia-cuda"])
        .args(["-Ctarget-cpu=sm_70", "-Copt-level=3", "-Ccodegen-units=1", "-Cpanic=abort", "--check-cfg=cfg(lab)", "--check-cfg=cfg(stamps)"])
        // arrays only become registers once every loop over them is unrolled
        .args(["-Cllvm-args=-unroll-threshold=100000"])
        .args(more)
        .arg(format!("--emit=asm={out}"))
        .arg("kernels/lib.rs")
        .status()
        .expect("running rustc");
    assert!(status.success(), "the kernels do not compile");
    // a panic, such as for a division by zero, has nowhere to go on the GPU
    let ptx = std::fs::read_to_string(&out).unwrap();
    let missing = ptx.lines().find(|l| l.contains("panic_const"));
    assert!(missing.is_none(), "a kernel can panic: {missing:?}");
}
