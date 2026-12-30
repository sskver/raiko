//! The GPU kernels, for sm_70. build.rs compiles this file to PTX on its own.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
#![allow(clippy::missing_safety_doc)]

mod dense;
mod experts;
mod mix;
mod volta;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}
