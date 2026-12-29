//! The Volta instructions Rust has no name for.

use core::arch::{asm, global_asm};

// all shared memory is sized at launch; addresses in it are byte offsets from `shared()`
global_asm!(".extern .shared .align 16 .b8 smem[];");

macro_rules! register {
    ($name:ident, $reg:literal) => {
        #[inline(always)]
        pub fn $name() -> usize {
            let v: u32;
            unsafe { asm!(concat!("mov.u32 {}, %", $reg, ";"), out(reg32) v, options(pure, nomem, nostack)) };
            v as usize
        }
    };
}
register!(thread, "tid.x");
register!(threads, "ntid.x");
register!(block, "ctaid.x");
register!(blocks, "nctaid.x");

#[inline(always)]
pub fn shared() -> usize {
    let v: u32;
    unsafe { asm!("mov.u32 {}, smem;", out(reg32) v, options(pure, nomem, nostack)) };
    v as usize
}

/// Every thread of the block waits here for the others.
#[inline(always)]
pub fn barrier() {
    unsafe { asm!("bar.sync 0;", options(nostack)) };
}

// global memory that does not change while the kernel runs
#[inline(always)]
pub unsafe fn load4(p: *const u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        asm!("ld.global.nc.v4.u32 {{{}, {}, {}, {}}}, [{}];",
            out(reg32) a, out(reg32) b, out(reg32) c, out(reg32) d, in(reg64) p, options(pure, readonly, nostack));
    }
    [a, b, c, d]
}
#[inline(always)]
pub unsafe fn load_f32(p: *const f32) -> f32 {
    let v: f32;
    unsafe { asm!("ld.global.nc.f32 {}, [{}];", out(reg32) v, in(reg64) p, options(pure, readonly, nostack)) };
    v
}
/// An f16 as f32.
#[inline(always)]
pub unsafe fn load_half(p: *const u16) -> f32 {
    let (h, v): (u16, f32);
    unsafe {
        asm!("ld.global.nc.b16 {}, [{}];", out(reg16) h, in(reg64) p, options(pure, readonly, nostack));
        asm!("cvt.f32.f16 {}, {};", out(reg32) v, in(reg16) h, options(pure, nomem, nostack));
    }
    v
}

#[inline(always)]
pub unsafe fn put4(at: usize, v: [u32; 4]) {
    unsafe {
        asm!("st.shared.v4.u32 [{}], {{{}, {}, {}, {}}};",
            in(reg32) at as u32, in(reg32) v[0], in(reg32) v[1], in(reg32) v[2], in(reg32) v[3], options(nostack));
    }
}
#[inline(always)]
pub unsafe fn get4(at: usize) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        asm!("ld.shared.v4.u32 {{{}, {}, {}, {}}}, [{}];",
            out(reg32) a, out(reg32) b, out(reg32) c, out(reg32) d, in(reg32) at as u32, options(readonly, nostack));
    }
    [a, b, c, d]
}
#[inline(always)]
pub unsafe fn put_f32(at: usize, v: f32) {
    unsafe { asm!("st.shared.f32 [{}], {};", in(reg32) at as u32, in(reg32) v, options(nostack)) };
}
#[inline(always)]
pub unsafe fn get_f32(at: usize) -> f32 {
    let v: f32;
    unsafe { asm!("ld.shared.f32 {}, [{}];", out(reg32) v, in(reg32) at as u32, options(readonly, nostack)) };
    v
}

/// Stores v if `yes`, without a branch. LLVM does not know that all lanes must run the same shuffle, and copies the
/// ones that follow an `if` into both of its sides: slower, and not safe. No branch may come between shuffles.
#[inline(always)]
pub unsafe fn store_if(yes: bool, p: *mut f32, v: f32) {
    unsafe {
        asm!("{{", ".reg .pred yes;", "setp.ne.s32 yes, {}, 0;", "@yes st.global.f32 [{}], {};", "}}",
            in(reg32) yes as u32, in(reg64) p, in(reg32) v, options(nostack));
    }
}

/// Four signed bytes . four signed bytes, plus c.
#[inline(always)]
pub fn dot4(a: u32, b: u32, c: i32) -> i32 {
    let v: i32;
    unsafe { asm!("dp4a.s32.s32 {}, {}, {}, {};", out(reg32) v, in(reg32) a, in(reg32) b, in(reg32) c, options(pure, nomem, nostack)) };
    v
}
#[inline(always)]
pub fn fma(a: f32, b: f32, c: f32) -> f32 {
    let v: f32;
    unsafe { asm!("fma.rn.f32 {}, {}, {}, {};", out(reg32) v, in(reg32) a, in(reg32) b, in(reg32) c, options(pure, nomem, nostack)) };
    v
}
#[inline(always)]
fn from_lane(v: f32, xor: u32) -> f32 {
    let r: f32;
    unsafe { asm!("shfl.sync.bfly.b32 {}, {}, {}, 31, -1;", out(reg32) r, in(reg32) v, in(reg32) xor, options(nostack)) };
    r
}
/// The sum over each group of `lanes` (a power of two) neighbouring lanes of the warp, in all of them.
#[inline(always)]
pub fn lane_sum(mut v: f32, lanes: usize) -> f32 {
    let mut o = lanes / 2;
    while o > 0 {
        v += from_lane(v, o as u32);
        o /= 2;
    }
    v
}
