//! The tensor cores: s += a b for 16 x 16 matrices of f16, a warp's work. a has its rows in shared memory one after the
//! other. b has its columns so (`load_weights`, `multiply`) or its rows (`load_values`, `multiply_values`). Pitches are
//! in values.

use core::arch::asm;

/// A warp's share of a 16 x 16 matrix.
pub type Piece = [u32; 8];
pub type Sums = [f32; 8];

macro_rules! load_piece {
    ($name:ident, $what:literal) => {
        #[inline(always)]
        pub unsafe fn $name(at: usize, pitch: usize) -> Piece {
            let (a, b, c, d, e, f, g, h);
            unsafe {
                asm!(
                    concat!("wmma.load.", $what, ".m16n16k16.shared.f16 {{{}, {}, {}, {}, {}, {}, {}, {}}}, [{}], {};"),
                    out(reg32) a, out(reg32) b, out(reg32) c, out(reg32) d, out(reg32) e, out(reg32) f, out(reg32) g, out(reg32) h,
                    in(reg32) at as u32, in(reg32) pitch as u32, options(nostack)
                )
            };
            [a, b, c, d, e, f, g, h]
        }
    };
}
load_piece!(load_inputs, "a.sync.aligned.row");
load_piece!(load_weights, "b.sync.aligned.col");
load_piece!(load_values, "b.sync.aligned.row");
// the first matrix by its columns: what lies in shared memory is turned
load_piece!(load_turned, "a.sync.aligned.col");

macro_rules! multiply {
    ($name:ident, $first:literal, $layout:literal) => {
#[inline(always)]
pub fn $name(a: Piece, b: Piece, s: &mut Sums) {
    unsafe {
        asm!(
            concat!("wmma.mma.sync.aligned.", $first, ".", $layout, ".m16n16k16.f32.f32 {{{0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}}}, \
             {{{8}, {9}, {10}, {11}, {12}, {13}, {14}, {15}}}, {{{16}, {17}, {18}, {19}, {20}, {21}, {22}, {23}}}, \
             {{{0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}}};"),
            inout(reg32) s[0], inout(reg32) s[1], inout(reg32) s[2], inout(reg32) s[3],
            inout(reg32) s[4], inout(reg32) s[5], inout(reg32) s[6], inout(reg32) s[7],
            in(reg32) a[0], in(reg32) a[1], in(reg32) a[2], in(reg32) a[3], in(reg32) a[4], in(reg32) a[5], in(reg32) a[6], in(reg32) a[7],
            in(reg32) b[0], in(reg32) b[1], in(reg32) b[2], in(reg32) b[3], in(reg32) b[4], in(reg32) b[5], in(reg32) b[6], in(reg32) b[7],
            options(nostack)
        )
    }
}
    };
}
multiply!(multiply, "row", "col");
multiply!(multiply_values, "row", "row");
multiply!(multiply_turned, "col", "row");
/// A lane's share of a 16 x 16 matrix of f32, as `multiply` lays out its sums. In shared memory: rows of 20, of which 16
/// count.
#[inline(always)]
pub unsafe fn load_sums(at: usize) -> Sums {
    let (a, b, c, d, e, f, g, h);
    unsafe {
        asm!(
            "wmma.load.c.sync.aligned.row.m16n16k16.shared.f32 {{{}, {}, {}, {}, {}, {}, {}, {}}}, [{}], 20;",
            out(reg32) a, out(reg32) b, out(reg32) c, out(reg32) d, out(reg32) e, out(reg32) f, out(reg32) g, out(reg32) h,
            in(reg32) at as u32, options(nostack)
        )
    };
    [a, b, c, d, e, f, g, h]
}
/// To shared memory as rows of 20 floats, of which 16 count.
#[inline(always)]
pub unsafe fn store_sums(at: usize, s: Sums) {
    unsafe { store_sums_strided(at, s, 20) }
}
/// To shared memory as rows of `pitch` floats (a multiple of 4), of which 16 count.
#[inline(always)]
pub unsafe fn store_sums_strided(at: usize, s: Sums, pitch: usize) {
    unsafe {
        asm!(
            "wmma.store.d.sync.aligned.row.m16n16k16.shared.f32 [{}], {{{}, {}, {}, {}, {}, {}, {}, {}}}, {};",
            in(reg32) at as u32, in(reg32) s[0], in(reg32) s[1], in(reg32) s[2], in(reg32) s[3],
            in(reg32) s[4], in(reg32) s[5], in(reg32) s[6], in(reg32) s[7], in(reg32) pitch as u32, options(nostack)
        )
    }
}
