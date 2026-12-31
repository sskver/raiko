//! The GPU kernels, for sm_70. build.rs compiles this file to PTX on its own.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
#![allow(clippy::missing_safety_doc)]

mod attention;
mod cells;
mod choose;
mod chunks;
mod dense;
mod dspine;
mod experts;
mod few;
#[cfg(lab)]
mod lab;
mod mix;
mod ngram;
mod read;
mod recurrent;
mod shape;
mod slots;
mod tensor;
mod tile;
mod top;
mod volta;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}
