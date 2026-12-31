//! The GPU kernels, for sm_70. build.rs compiles this file to PTX on its own.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
#![allow(clippy::missing_safety_doc)]
#![cfg_attr(feature = "flash", allow(dead_code))]

mod attention;
#[cfg(any(lab, feature = "flash"))]
mod books;
mod cells;
mod choose;
#[cfg(not(feature = "flash"))]
mod chunks;
mod dense;
#[cfg(not(feature = "flash"))]
mod dspine;
mod experts;
#[cfg(not(feature = "flash"))]
mod eye;
#[cfg(not(feature = "flash"))]
mod few;
#[cfg(lab)]
mod lab;
#[cfg(feature = "flash")]
mod flash;
mod mix;
mod ngram;
mod read;
mod recurrent;
mod shape;
mod slots;
mod tensor;
mod tile;
#[cfg(not(feature = "flash"))]
mod top;
mod volta;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}
