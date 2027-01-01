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
pub unsafe fn put_f32_if(yes: bool, at: usize, v: f32) {
    unsafe {
        asm!("{{", ".reg .pred yes;", "setp.ne.s32 yes, {}, 0;", "@yes st.shared.f32 [{}], {};", "}}",
            in(reg32) yes as u32, in(reg32) at as u32, in(reg32) v, options(nostack));
    }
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

/// For each of the 4 lowest hex digits of `which` a byte: number 0 to 7 of a and then b. If the digit is 8 more, 8 copies of that
/// byte's highest bit.
#[inline(always)]
pub fn permute(a: u32, b: u32, which: u32) -> u32 {
    let v: u32;
    unsafe { asm!("prmt.b32 {}, {}, {}, {};", out(reg32) v, in(reg32) a, in(reg32) b, in(reg32) which, options(pure, nomem, nostack)) };
    v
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
/// The sum over the lanes below this one, and over all of them.
#[inline(always)]
pub fn lanes_below(v: f32) -> (f32, f32) {
    let lane = thread() as u32 % 32;
    let (mut below, mut all) = (0.0, v);
    let mut o = 1;
    while o < 32 {
        let other = from_lane(all, o);
        below += if lane & o != 0 { other } else { 0.0 };
        all += other;
        o *= 2;
    }
    (below, all)
}
/// The sum of a u32 over the warp's lanes below this one, and over the whole warp.
#[inline(always)]
pub fn lanes_below_u32(v: u32) -> (u32, u32) {
    let (mut all, mut below, lane, mut o) = (v, 0u32, (thread() % 32) as u32, 1u32);
    while o < 32 {
        let other: u32;
        unsafe { asm!("shfl.sync.bfly.b32 {}, {}, {}, 31, 0xffffffff;", out(reg32) other, in(reg32) all, in(reg32) o, options(nostack)) };
        below += if lane & o != 0 { other } else { 0 };
        all += other;
        o *= 2;
    }
    (below, all)
}
/// Tells ptxas that a warp-uniform predicate is the same for all 32 lanes (all lanes must agree).
#[inline(always)]
pub fn uniform(yes: bool) -> bool {
    let out: u32;
    unsafe {
        asm!(
            "{{ .reg .pred p, q; setp.ne.u32 p, {y}, 0; vote.sync.all.pred q, p, 0xffffffff; selp.u32 {o}, 1, 0, q; }}",
            y = in(reg32) yes as u32, o = out(reg32) out, options(nostack)
        );
    }
    out != 0
}
/// For a boolean per lane: how many lanes below this one are true, and how many in the warp are true.
#[inline(always)]
pub fn lanes_below_bool(yes: bool) -> (u32, u32) {
    let (mask, lt, below, all): (u32, u32, u32, u32);
    unsafe {
        asm!(
            "{{ .reg .pred p; setp.ne.u32 p, {y}, 0; vote.sync.ballot.b32 {m}, p, 0xffffffff; }}",
            "mov.u32 {lt}, %lanemask_lt;",
            y = in(reg32) yes as u32, m = out(reg32) mask, lt = out(reg32) lt,
            options(nostack)
        );
        asm!("popc.b32 {}, {};", out(reg32) below, in(reg32) mask & lt, options(pure, nomem, nostack));
        asm!("popc.b32 {}, {};", out(reg32) all, in(reg32) mask, options(pure, nomem, nostack));
    }
    (below, all)
}
/// Adds 1 to a counter in shared memory, if `yes`.
#[inline(always)]
pub unsafe fn count_if(yes: bool, at: usize) {
    unsafe {
        asm!("{{", ".reg .pred yes;", "setp.ne.s32 yes, {}, 0;", "@yes red.shared.add.u32 [{}], 1;", "}}",
            in(reg32) yes as u32, in(reg32) at as u32, options(nostack));
    }
}
/// Bitwise-ORs `bits` into a shared-memory word, if `yes`.
#[inline(always)]
pub unsafe fn or_shared_if(yes: bool, at: usize, bits: u32) {
    unsafe {
        asm!("{{ .reg .pred yes; setp.ne.s32 yes, {y}, 0; @yes red.shared.or.b32 [{a}], {b}; }}",
            y = in(reg32) yes as u32, a = in(reg32) at as u32, b = in(reg32) bits, options(nostack));
    }
}
/// Atomically adds `v` to a global u32 and returns its previous value.
#[inline(always)]
pub unsafe fn atomic_add_u32(p: *mut u32, v: u32) -> u32 {
    let old: u32;
    unsafe { asm!("atom.global.add.u32 {}, [{}], {};", out(reg32) old, in(reg64) p, in(reg32) v, options(nostack)) };
    old
}
/// Broadcasts `v` from `lane` to all lanes of the warp.
#[inline(always)]
pub fn shfl_idx_u32(v: u32, lane: u32) -> u32 {
    let out: u32;
    unsafe { asm!("shfl.sync.idx.b32 {}, {}, {}, 31, 0xffffffff;", out(reg32) out, in(reg32) v, in(reg32) lane, options(nostack)) };
    out
}
/// Exchanges a u32 with lane `lane ^ offset`.
#[inline(always)]
pub fn shfl_bfly_u32(v: u32, offset: u32) -> u32 {
    let out: u32;
    unsafe { asm!("shfl.sync.bfly.b32 {}, {}, {}, 31, 0xffffffff;", out(reg32) out, in(reg32) v, in(reg32) offset, options(nostack)) };
    out
}
/// Max of a u32 across all 32 lanes of a warp.
#[inline(always)]
pub fn lane_max_u32(mut v: u32) -> u32 {
    let mut o = 16u32;
    while o > 0 {
        let other: u32;
        unsafe { asm!("shfl.sync.bfly.b32 {}, {}, {}, 31, 0xffffffff;", out(reg32) other, in(reg32) v, in(reg32) o, options(nostack)) };
        if other > v {
            v = other;
        }
        o /= 2;
    }
    v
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

// ordinary global memory, which kernels write
#[inline(always)]
pub unsafe fn read(p: *const f32) -> f32 {
    let v: f32;
    unsafe { asm!("ld.global.f32 {}, [{}];", out(reg32) v, in(reg64) p, options(readonly, nostack)) };
    v
}
#[inline(always)]
pub unsafe fn read4_u32(p: *const u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        asm!("ld.global.v4.u32 {{{}, {}, {}, {}}}, [{}];",
            out(reg32) a, out(reg32) b, out(reg32) c, out(reg32) d, in(reg64) p, options(readonly, nostack));
    }
    [a, b, c, d]
}
#[inline(always)]
pub unsafe fn read2_u32(p: *const u32) -> [u32; 2] {
    let (a, b): (u32, u32);
    unsafe { asm!("ld.global.v2.u32 {{{}, {}}}, [{}];", out(reg32) a, out(reg32) b, in(reg64) p, options(readonly, nostack)) };
    [a, b]
}
#[inline(always)]
pub unsafe fn read_u16(p: *const u16) -> u32 {
    let v: u32;
    unsafe { asm!("ld.global.u16 {}, [{}];", out(reg32) v, in(reg64) p, options(readonly, nostack)) };
    v
}
/// Past the L1 cache: for what other blocks wrote during this launch.
#[inline(always)]
pub unsafe fn read_shared_l2(p: *const f32) -> f32 {
    let v: f32;
    unsafe { asm!("ld.global.cg.f32 {}, [{}];", out(reg32) v, in(reg64) p, options(readonly, nostack)) };
    v
}
#[inline(always)]
pub unsafe fn read4_shared_l2(p: *const u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        asm!("ld.global.cg.v4.u32 {{{}, {}, {}, {}}}, [{}];",
            out(reg32) a, out(reg32) b, out(reg32) c, out(reg32) d, in(reg64) p, options(readonly, nostack));
    }
    [a, b, c, d]
}
#[inline(always)]
pub unsafe fn store_byte_if(yes: bool, p: *mut i8, v: i32) {
    unsafe {
        asm!("{{", ".reg .pred yes;", "setp.ne.s32 yes, {}, 0;", "@yes st.global.b8 [{}], {};", "}}",
            in(reg32) yes as u32, in(reg64) p, in(reg32) v, options(nostack));
    }
}
#[inline(always)]
pub unsafe fn put_byte(at: usize, v: i32) {
    unsafe { asm!("st.shared.b8 [{}], {};", in(reg32) at as u32, in(reg32) v, options(nostack)) };
}

macro_rules! float_op {
    ($($name:ident: $op:literal;)*) => {$(
        #[inline(always)]
        pub fn $name(x: f32) -> f32 {
            let v: f32;
            unsafe { asm!(concat!($op, " {}, {};"), out(reg32) v, in(reg32) x, options(pure, nomem, nostack)) };
            v
        }
    )*};
}
float_op! {
    abs: "abs.f32";
    exp2: "ex2.approx.ftz.f32";
    inverse: "rcp.approx.ftz.f32";
    inverse_sqrt: "rsqrt.approx.ftz.f32";
}
#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    inverse(1.0 + exp2(x * -core::f32::consts::LOG2_E))
}
#[inline(always)]
pub fn round(x: f32) -> i32 {
    let v: i32;
    unsafe { asm!("cvt.rni.s32.f32 {}, {};", out(reg32) v, in(reg32) x, options(pure, nomem, nostack)) };
    v
}
#[inline(always)]
fn max(a: f32, b: f32) -> f32 {
    let v: f32;
    unsafe { asm!("max.f32 {}, {}, {};", out(reg32) v, in(reg32) a, in(reg32) b, options(pure, nomem, nostack)) };
    v
}
/// The warp's 32 values as whole numbers up to `most`, and their scale.
#[inline(always)]
pub fn quantize(x: f32, most: f32) -> (i32, f32) {
    let mut m = abs(x);
    let mut o = 16;
    while o > 0 {
        m = max(m, from_lane(m, o));
        o /= 2;
    }
    // the floor keeps a block of zeros at zero
    (round(x * inverse(max(m, 1e-30)) * most), m * inverse(most))
}
/// `quantize` to 15 bits, in two bytes: 128 high + low.
#[inline(always)]
pub fn quantize_fine(x: f32) -> (i32, i32, f32) {
    let (q, s) = quantize(x, 16192.0);
    let high = (q + 64) >> 7;
    (high, q - (high << 7), s)
}

/// x, but the compiler cannot tell. Two branches on the same thread number would let it give those threads a copy of
/// everything in between, shuffles and barriers too, and the block would hang.
#[inline(always)]
pub fn hidden(x: usize) -> usize {
    let v: u32;
    unsafe { asm!("mov.u32 {}, {};", out(reg32) v, in(reg32) x as u32, options(nostack)) };
    v as usize
}

/// The end of a loop that is to stay a loop. All others are unrolled, which arrays in registers need; but a scheduler
/// keeps only 12 KB of code at hand, and a loop over things in memory gains nothing.
#[inline(always)]
pub fn times(n: usize) -> usize {
    hidden(n)
}

/// Sums over `lanes` neighbouring lanes, for P values (a power of two) at once: every lane ends up with one of the sums,
/// and gets it with its number. The lanes whose number is a multiple of lanes / P hold them all, once each.
/// About P / log P times fewer shuffles than `lane_sum` for each.
#[inline(always)]
pub fn lane_sums<const P: usize>(mut v: [f32; P], lane: usize, lanes: usize) -> (usize, f32) {
    const { assert!(P.is_power_of_two() && P <= 32, "a warp has 32 lanes for the sums") };
    let (mut o, mut n, mut k) = (lanes / 2, P, 0);
    while n > 1 {
        n /= 2;
        let upper = lane & o != 0;
        let mut j = 0;
        while j < n {
            let (keep, send) = if upper { (v[j + n], v[j]) } else { (v[j], v[j + n]) };
            v[j] = keep + from_lane(send, o as u32);
            j += 1;
        }
        k += if upper { n } else { 0 };
        o /= 2;
    }
    (k, lane_sum(v[0], o * 2))
}

/// Every block of the launch waits here for the others. All of them must be on the GPU at once, and their number a
/// power of two. counter[0] counts arrivals and is never reset; counter[1] is set when a block gives up waiting.
#[inline(always)]
pub unsafe fn grid_barrier(counter: *mut u32, n: u32) {
    barrier();
    if hidden(thread()) == 0 {
        unsafe {
            let old: u32;
            asm!("membar.gl;", "atom.global.add.u32 {}, [{}], 1;", out(reg32) old, in(reg64) counter, options(nostack));
            let base = old & !(n - 1);
            let mut tries = 0u32;
            loop {
                let now: u32;
                asm!("ld.volatile.global.u32 {}, [{}];", out(reg32) now, in(reg64) counter, options(nostack));
                if now.wrapping_sub(base) >= n {
                    break;
                }
                tries += 1;
                if tries == 1 << 22 {
                    asm!("st.global.u32 [{}], {};", in(reg64) counter.add(1), in(reg32) 1, options(nostack));
                    break;
                }
            }
            asm!("membar.gl;", options(nostack));
        }
    }
    barrier();
}
/// The same for any number of blocks. Then no launch of another number may use the counter, and somebody has to reset it before
/// it is full.
#[inline(always)]
pub unsafe fn grid_barrier_any(counter: *mut u32, n: u32) {
    barrier();
    if hidden(thread()) == 0 {
        unsafe {
            let old: u32;
            asm!("membar.gl;", "atom.global.add.u32 {}, [{}], 1;", out(reg32) old, in(reg64) counter, options(nostack));
            core::hint::assert_unchecked(n > 0);
            let base = old - old % n;
            let mut tries = 0u32;
            loop {
                let now: u32;
                asm!("ld.volatile.global.u32 {}, [{}];", out(reg32) now, in(reg64) counter, options(nostack));
                if now.wrapping_sub(base) >= n {
                    break;
                }
                tries += 1;
                if tries == 1 << 22 {
                    asm!("st.global.u32 [{}], {};", in(reg64) counter.add(1), in(reg32) 1, options(nostack));
                    break;
                }
            }
            asm!("membar.gl;", options(nostack));
        }
    }
    barrier();
}

#[inline(always)]
pub unsafe fn load2(p: *const u32) -> [u32; 2] {
    let (a, b): (u32, u32);
    unsafe { asm!("ld.global.nc.v2.u32 {{{}, {}}}, [{}];", out(reg32) a, out(reg32) b, in(reg64) p, options(pure, readonly, nostack)) };
    [a, b]
}
#[inline(always)]
pub unsafe fn load_u32(p: *const u32) -> u32 {
    let v: u32;
    unsafe { asm!("ld.global.nc.u32 {}, [{}];", out(reg32) v, in(reg64) p, options(pure, readonly, nostack)) };
    v
}
#[inline(always)]
pub unsafe fn load_u16(p: *const u16) -> u32 {
    let v: u32;
    unsafe { asm!("ld.global.nc.u16 {}, [{}];", out(reg32) v, in(reg64) p, options(pure, readonly, nostack)) };
    v
}
/// The f16 in the low half of v.
#[inline(always)]
pub fn half(v: u32) -> f32 {
    let f: f32;
    unsafe { asm!("cvt.f32.f16 {}, {};", out(reg32) f, in(reg16) v as u16, options(pure, nomem, nostack)) };
    f
}
#[inline(always)]
pub unsafe fn put(at: usize, v: u32) {
    unsafe { asm!("st.shared.u32 [{}], {};", in(reg32) at as u32, in(reg32) v, options(nostack)) };
}
#[inline(always)]
pub unsafe fn get(at: usize) -> u32 {
    let v: u32;
    unsafe { asm!("ld.shared.u32 {}, [{}];", out(reg32) v, in(reg32) at as u32, options(readonly, nostack)) };
    v
}
#[inline(always)]
pub unsafe fn store_int_if(yes: bool, p: *mut i32, v: i32) {
    unsafe {
        asm!("{{", ".reg .pred yes;", "setp.ne.s32 yes, {}, 0;", "@yes st.global.u32 [{}], {};", "}}",
            in(reg32) yes as u32, in(reg64) p, in(reg32) v, options(nostack));
    }
}
#[inline(always)]
pub fn index_from_lane(v: u32, xor: u32) -> u32 {
    let r: u32;
    unsafe { asm!("shfl.sync.bfly.b32 {}, {}, {}, 31, -1;", out(reg32) r, in(reg32) v, in(reg32) xor, options(nostack)) };
    r
}
#[inline(always)]
pub fn value_from_lane(v: f32, xor: u32) -> f32 {
    from_lane(v, xor)
}
/// Two pieces of memory that the next kernel reads first: where, and how many bytes.
#[derive(Clone, Copy)]
pub struct Next(pub [*const u32; 2], pub [usize; 2]);
/// What a kernel's blocks from `main` on do: bring those to the L2 cache while the others are busy and the memory is not.
#[inline(always)]
pub unsafe fn fetch(main: usize, next: Next) {
    const AT_ONCE: usize = 8;
    unsafe {
        let all = next.1[0] + next.1[1];
        let (at, step) = (((block() - main) * threads() + thread()) * 16, (blocks() - main) * threads() * 16);
        let (mut sum, mut from) = (0, at);
        while from < all {
            let (mut v, mut i) = ([0; AT_ONCE], 0);
            while i < AT_ONCE {
                let p = from + i * step;
                let p = if p < all { p } else { from };
                let second = p >= next.1[0];
                v[i] = load4((if second { next.0[1] } else { next.0[0] }).byte_add(if second { p - next.1[0] } else { p }))[0];
                i += 1;
            }
            i = 0;
            while i < AT_ONCE {
                sum ^= v[i];
                i += 1;
            }
            from += AT_ONCE * step;
        }
        // so that the compiler does not leave the loads out: no block has that number
        store_if(sum == 0x1234_5678 && hidden(block()) == usize::MAX >> 32, next.0[0].cast_mut().cast(), 0.0);
    }
}
/// Waits until all `n` blocks have met at the next `grid_barrier`, or not much longer than they need for that.
#[inline(always)]
pub unsafe fn wait_for_others(counter: *const u32, n: u32) {
    if hidden(thread()) == 0 {
        let now = || unsafe {
            let v: u32;
            asm!("ld.volatile.global.u32 {}, [{}];", out(reg32) v, in(reg64) counter, options(nostack));
            v
        };
        let until = (now() | (n - 1)) + 1;
        let mut tries = 0;
        while (now().wrapping_sub(until) as i32) < 0 && tries < 40 {
            tries += 1;
        }
    }
    barrier();
}
/// True in one block only, the last to get here of the `of` that do; what the others wrote before is then visible.
/// `counter` starts at zero and is back at zero after.
#[inline(always)]
pub unsafe fn last_block(counter: *mut u32, flag: usize, of: usize) -> bool {
    barrier();
    if hidden(thread()) == 0 {
        unsafe {
            let old: u32;
            asm!("membar.gl;", "atom.global.inc.u32 {}, [{}], {};", "membar.gl;",
                out(reg32) old, in(reg64) counter, in(reg32) of as u32 - 1, options(nostack));
            put(flag, (old == of as u32 - 1) as u32);
        }
    }
    barrier();
    unsafe { get(flag) != 0 }
}

float_op! {
    log2: "lg2.approx.ftz.f32";
}
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    exp2(x * core::f32::consts::LOG2_E)
}
#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
#[inline(always)]
pub unsafe fn read4(p: *const f32) -> [f32; 4] {
    let (a, b, c, d): (f32, f32, f32, f32);
    unsafe {
        asm!("ld.global.v4.f32 {{{}, {}, {}, {}}}, [{}];",
            out(reg32) a, out(reg32) b, out(reg32) c, out(reg32) d, in(reg64) p, options(readonly, nostack));
    }
    [a, b, c, d]
}
#[inline(always)]
pub unsafe fn store4(p: *mut f32, v: [f32; 4]) {
    unsafe {
        asm!("st.global.v4.f32 [{}], {{{}, {}, {}, {}}};",
            in(reg64) p, in(reg32) v[0], in(reg32) v[1], in(reg32) v[2], in(reg32) v[3], options(nostack));
    }
}
#[inline(always)]
pub unsafe fn store_half_if(yes: bool, p: *mut u16, v: f32) {
    unsafe {
        asm!("{{", ".reg .pred yes;", ".reg .b16 h;", "cvt.rn.f16.f32 h, {};", "setp.ne.s32 yes, {}, 0;", "@yes st.global.b16 [{}], h;", "}}",
            in(reg32) v, in(reg32) yes as u32, in(reg64) p, options(nostack));
    }
}
#[inline(always)]
pub unsafe fn get4_f32(at: usize) -> [f32; 4] {
    unsafe { get4(at).map(f32::from_bits) }
}
#[inline(always)]
pub fn larger(a: f32, b: f32) -> f32 {
    max(a, b)
}
/// The largest of the warp's 32 values, in all lanes.
#[inline(always)]
pub fn lane_max(mut v: f32) -> f32 {
    let mut o = 16;
    while o > 0 {
        v = max(v, from_lane(v, o));
        o /= 2;
    }
    v
}

/// Waits for the other lanes of the warp, and for what they wrote to shared memory.
#[inline(always)]
pub fn warp_sync() {
    unsafe { asm!("bar.warp.sync 0xffffffff;", options(nostack)) }
}

/// Two values as f16.
#[inline(always)]
pub fn pack(a: f32, b: f32) -> u32 {
    let v: u32;
    unsafe {
        asm!("{{", ".reg .f16 a;", ".reg .f16 b;", "cvt.rn.f16.f32 a, {};", "cvt.rn.f16.f32 b, {};", "mov.b32 {}, {{a, b}};", "}}",
            in(reg32) a, in(reg32) b, lateout(reg32) v, options(pure, nomem, nostack))
    };
    v
}

/// 8 bytes to shared memory in one instruction.
#[inline(always)]
pub unsafe fn put2(at: usize, v: [u32; 2]) {
    unsafe { asm!("st.shared.v2.u32 [{}], {{{}, {}}};", in(reg32) at as u32, in(reg32) v[0], in(reg32) v[1], options(nostack)) }
}
/// 8 bytes from shared memory.
#[inline(always)]
pub unsafe fn get2(at: usize) -> [u32; 2] {
    let (a, b): (u32, u32);
    unsafe { asm!("ld.shared.v2.u32 {{{}, {}}}, [{}];", out(reg32) a, out(reg32) b, in(reg32) at as u32, options(readonly, nostack)) };
    [a, b]
}
/// 8 bytes to global memory in one instruction.
#[inline(always)]
pub unsafe fn store2(p: *mut u32, v: [u32; 2]) {
    unsafe { asm!("st.global.v2.u32 [{}], {{{}, {}}};", in(reg64) p, in(reg32) v[0], in(reg32) v[1], options(nostack)) }
}
/// As f16 to shared memory.
#[inline(always)]
pub unsafe fn put_half(at: usize, v: f32) {
    unsafe { asm!("{{", ".reg .b16 h;", "cvt.rn.f16.f32 h, {};", "st.shared.b16 [{}], h;", "}}", in(reg32) v, in(reg32) at as u32, options(nostack)) }
}
#[inline(always)]
pub unsafe fn put_half_if(yes: bool, at: usize, v: f32) {
    unsafe {
        asm!("{{", ".reg .pred yes;", ".reg .b16 h;", "cvt.rn.f16.f32 h, {};", "setp.ne.s32 yes, {}, 0;", "@yes st.shared.b16 [{}], h;", "}}",
            in(reg32) v, in(reg32) yes as u32, in(reg32) at as u32, options(nostack));
    }
}
#[inline(always)]
pub unsafe fn put_if(yes: bool, at: usize, v: u32) {
    unsafe {
        asm!("{{", ".reg .pred yes;", "setp.ne.s32 yes, {}, 0;", "@yes st.shared.u32 [{}], {};", "}}",
            in(reg32) yes as u32, in(reg32) at as u32, in(reg32) v, options(nostack));
    }
}
/// Sets bits of a word of shared memory; many threads may at once.
#[inline(always)]
pub unsafe fn put_bits_if(yes: bool, at: usize, bits: u32) {
    unsafe {
        asm!("{{", ".reg .pred yes;", ".reg .b32 old;", "setp.ne.s32 yes, {}, 0;", "@yes atom.shared.or.b32 old, [{}], {};", "}}",
            in(reg32) yes as u32, in(reg32) at as u32, in(reg32) bits, options(nostack));
    }
}
#[inline(always)]
pub unsafe fn put_short(at: usize, v: i32) {
    unsafe { asm!("st.shared.u16 [{}], {};", in(reg32) at as u32, in(reg16) v as u16, options(nostack)) }
}

/// What `stamp` writes: for each block its core, then the core's clock at up to 14 places, and the card's timer.
#[cfg(stamps)]
#[unsafe(no_mangle)]
pub static mut STAMPS: [u64; 16 * 512] = [0; 16 * 512];
/// Only in the build for `raiko stamps`: writes the clock of a block's first thread as number `i`, 1 to 14, once `v` is
/// there. 1 is for the start.
#[inline(always)]
pub fn stamp_after(i: usize, v: u32) {
    #[cfg(stamps)]
    unsafe {
        if hidden(thread()) == 0 {
            let at = (&raw mut STAMPS).cast::<u64>().add(block() * 16);
            if i == 1 {
                asm!("{{ .reg .b32 n; .reg .b64 w; .reg .b64 g; mov.u32 n, %smid; cvt.u64.u32 w, n; st.global.u64 [{0}], w; mov.u64 g, %globaltimer; st.global.u64 [{0}+120], g; }}", in(reg64) at, options(nostack));
            }
            asm!("{{ .reg .pred p; .reg .b64 c; setp.ne.u32 p, {1}, 2143363909; @p mov.u64 c, %clock64; @p st.global.u64 [{0}], c; }}", in(reg64) at.add(i), in(reg32) v, options(nostack));
        }
    }
    #[cfg(not(stamps))]
    let _ = (i, v);
}
#[inline(always)]
pub fn stamp(i: usize) {
    stamp_after(i, 0)
}
/// A load that sees what this kernel has stored: `load_u32` may not.
#[inline(always)]
pub unsafe fn read_u32(p: *const u32) -> u32 {
    let v: u32;
    unsafe { asm!("ld.global.u32 {}, [{}];", out(reg32) v, in(reg64) p, options(nostack)) };
    v
}
/// Puts `new` where `old` is, if `yes`. Of all threads that try, one hears that it did.
#[inline(always)]
pub unsafe fn claim_if(yes: bool, p: *mut u32, old: u32, new: u32) -> bool {
    let was: u32;
    unsafe {
        asm!("{{", ".reg .pred yes;", "setp.ne.s32 yes, {yes}, 0;", "mov.u32 {was}, {other};", "@yes atom.global.cas.b32 {was}, [{p}], {old}, {new};", "}}",
            yes = in(reg32) yes as u32, was = out(reg32) was, other = in(reg32) !old, p = in(reg64) p, old = in(reg32) old, new = in(reg32) new, options(nostack));
    }
    yes && was == old
}
/// A load that sees what blocks on other cores have stored: it goes past the L1, which may still have what was there before.
#[inline(always)]
pub unsafe fn read_again(p: *const u32) -> u32 {
    let v: u32;
    unsafe { asm!("ld.global.cv.u32 {}, [{}];", out(reg32) v, in(reg64) p, options(nostack)) };
    v
}
/// Counts one more, if `yes`, and says how many there were.
#[inline(always)]
pub unsafe fn next_global_if(yes: bool, p: *mut u32) -> u32 {
    let was: u32;
    unsafe {
        asm!("{{", ".reg .pred yes;", "setp.ne.s32 yes, {yes}, 0;", "mov.u32 {was}, 0;", "@yes atom.global.add.u32 {was}, [{p}], 1;", "}}",
            yes = in(reg32) yes as u32, was = out(reg32) was, p = in(reg64) p, options(nostack));
    }
    was
}
