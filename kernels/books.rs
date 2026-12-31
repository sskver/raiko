//! Weights of Qwen3.8-Flash-Next's experts, and an experiment: how fast can weights with code books (llama.cpp's IQ2_S, IQ3_XXS, IQ3_S), a table of 16 values (IQ4_NL, IQ4_XS) and 2
//! bits (Q2_0) be unpacked and multiplied? src/lab/books.rs says how they are laid out. A lane takes 64 weights of a row.

use crate::volta::*;

#[cfg(lab)]
pub const WIDTH: usize = 2048;
/// Weights of a lane, in quarters that have a scale each (or two or all four the same one).
const EACH: usize = 64;
/// Shared memory: the inputs of up to 4 tokens, the sums of 16 of them each, then the table.
#[cfg(lab)]
const SUMS: usize = 4 * WIDTH;
#[cfg(lab)]
const TABLE: usize = SUMS + 4 * WIDTH / 16 * 4;

pub const PLAIN: usize = 0; // 4 bits less 8, no table: what the others are compared with
pub const Q2: usize = 1;
pub const BOOK_2S: usize = 2;
pub const BOOK_3XXS: usize = 3;
pub const BOOK_3S: usize = 4;
pub const NL: usize = 5;
#[cfg(lab)]
const ONES: u32 = 0x0101_0101;

/// Four bytes of 1 to 127, each negated if its bit of `signs` is set.
#[inline(always)]
fn negated(v: u32, signs: u32) -> u32 {
    let ones = ((signs & 15).wrapping_mul(0x0020_4081)) & 0x0101_0101;
    // no byte is 0, so adding 1 carries nowhere
    (v ^ ones.wrapping_mul(255)).wrapping_add(ones)
}

/// Words of the table that a kind of weights is looked up in.
pub const fn table_words<const KIND: usize>() -> usize {
    match KIND {
        BOOK_2S => 2048,
        BOOK_3XXS => 256,
        BOOK_3S => 512,
        NL => 256,
        _ => 0,
    }
}

/// Weights as src/lab/books.rs lays them out. For 64 of them, main: which entries, or the bits themselves;
/// signs: a bit for each weight (3XXS: 7 for 8 weights, and a scale above 28 of them); more: what entries lack in bits, and packed scales;
/// d: the f16 scale of 256 weights (Q2: of 64; PLAIN and NL: two in `more`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Planes {
    pub main: *const u32,
    pub signs: *const u32,
    pub more: *const u32,
    pub d: *const u16,
}

/// 64 weights, a byte each, and a scale for each 16 of them. PLAIN is 8 too large, Q2 1.
#[derive(Clone, Copy)]
pub struct Unit {
    pub w: [u32; EACH / 4],
    pub scale: [f32; 4],
}

/// The weights from g * 64 on. table: where it is in shared memory.
#[inline(always)]
pub unsafe fn unit<const KIND: usize>(p: Planes, table: usize, g: usize) -> Unit {
    unsafe {
        let Planes { main, signs, more, d } = p;
        let (mut w, mut scale) = ([0u32; EACH / 4], [0f32; 4]);
        let at = |entry: u32, size: usize| table + entry as usize * size;
        match KIND {
            PLAIN | NL => {
                let (a, b, two) = (load4(main.add(g * 8)), load4(main.add(g * 8 + 4)), load_u32(more.add(g)));
                scale = [half(two), half(two), half(two >> 16), half(two >> 16)];
                let mut i = 0;
                while i < 16 {
                    let v = if i < 8 { a[i / 2] } else { b[(i - 8) / 2] } >> (i % 2 * 16);
                    w[i] = if KIND == NL {
                        // a byte is two neighbours
                        get(at(v & 255, 4)) | get(at(v >> 8 & 255, 4)) << 16
                    } else {
                        let v = (v & 0xff) | (v & 0xff00) << 8;
                        // 8 more than the value: taken off below
                        (v | v << 4) & 0x0f0f_0f0f
                    };
                    i += 1;
                }
            }
            Q2 => {
                let (a, one) = (load4(main.add(g * 4)), half(load_u16(d.add(g))));
                scale = [one; 4];
                let mut i = 0;
                while i < 16 {
                    let v = a[i / 4] >> (i % 4 * 8) & 255;
                    let v = (v | v << 12) & 0x000f_000f;
                    w[i] = (v | v << 6) & 0x0303_0303;
                    i += 1;
                }
            }
            BOOK_2S => {
                let (a, s, h, one) = (load2(main.add(g * 2)), load2(signs.add(g * 2)), load_u32(more.add(g)), half(load_u16(d.add(g / 4))));
                let mut i = 0;
                while i < 4 {
                    scale[i] = one * (0.5 + (h >> (16 + i * 4) & 15) as f32) * 0.25;
                    i += 1;
                }
                let mut i = 0;
                while i < 8 {
                    let e = a[i / 4] >> (i % 4 * 8) & 255 | (h >> (i * 2) & 3) << 8;
                    let v = get2(at(e, 8));
                    let s = s[i / 4] >> (i % 4 * 8);
                    w[i * 2] = negated(v[0], s);
                    w[i * 2 + 1] = negated(v[1], s >> 4);
                    i += 1;
                }
            }
            _ => {
                let (a, s, one) = (load4(main.add(g * 4)), load2(signs.add(g * 2)), half(load_u16(d.add(g / 4))));
                let mut h = 0;
                if KIND == BOOK_3S {
                    // a u16 for each lane, then a byte for each: 4 lanes share 3 words
                    let four = more.add(g / 4 * 3);
                    h = load_u16((four as *const u16).add(g % 4));
                    let b = load_u32(four.add(2)) >> (g % 4 * 8);
                    let (p, q) = (one * (1 + 2 * (b & 15)) as f32, one * (1 + 2 * (b >> 4 & 15)) as f32);
                    scale = [p, p, q, q];
                } else {
                    let (p, q) = (one * (0.5 + (s[0] >> 28) as f32) * 0.5, one * (0.5 + (s[1] >> 28) as f32) * 0.5);
                    scale = [p, p, q, q];
                }
                let mut i = 0;
                while i < 8 {
                    let eight = if KIND == BOOK_3S {
                        s[i / 4] >> (i % 4 * 8)
                    } else {
                        // the 8th sign makes their number even
                        let v = s[i / 4] >> (i % 4 * 7) & 127;
                        v | (v.count_ones() & 1) << 7
                    };
                    let two = a[i / 2] >> (i % 2 * 16);
                    let (mut e, mut f) = (two & 255, two >> 8 & 255);
                    if KIND == BOOK_3S {
                        e |= (h >> (i * 2) & 1) << 8;
                        f |= (h >> (i * 2 + 1) & 1) << 8;
                    }
                    w[i * 2] = negated(get(at(e, 4)), eight);
                    w[i * 2 + 1] = negated(get(at(f, 4)), eight >> 4);
                    i += 1;
                }
            }
        }
        Unit { w, scale }
    }
}

#[cfg(lab)]
/// y = W x for T int8 rows x. Grid blocks, block 256: each warp does rows of its own. The weights are Planes.
#[inline(always)]
unsafe fn books<const KIND: usize, const T: usize>(
    main: *const u32, signs: *const u32, more: *const u32, d: *const u16, table: *const u32, x: *const u32, y: *mut f32, rows: usize,
) {
    unsafe {
        let (t, sm) = (thread(), shared());
        let (warp, lane) = (t / 32, t % 32);
        let mut i = t;
        while i < T * WIDTH / 16 {
            let v = load4(x.add(i * 4));
            put4(sm + i * 16, v);
            put(sm + SUMS + i * 4, dot4(v[0], ONES, dot4(v[1], ONES, dot4(v[2], ONES, dot4(v[3], ONES, 0)))) as u32);
            i += threads();
        }
        let words = table_words::<KIND>();
        let mut i = t;
        while i < words / 4 {
            put4(sm + TABLE + i * 16, load4(table.add(i * 4)));
            i += threads();
        }
        barrier();
        let mut row = block() * 8 + warp;
        while row < rows {
            let g = row * (WIDTH / EACH) + lane;
            // 16 words of 4 weights
            let mut w = [0u32; EACH / 4];
            let Unit { w, scale } = unit::<KIND>(Planes { main, signs, more, d }, sm + TABLE, g);
            let mut k = 0;
            while k < T {
                let mut sum = 0.0;
                let less = get4(sm + SUMS + (k * WIDTH + lane * EACH) / 4);
                let mut j = 0;
                while j < 4 {
                    let v = get4(sm + k * WIDTH + lane * EACH + j * 16);
                    let mut whole = dot4(w[j * 4], v[0], dot4(w[j * 4 + 1], v[1], dot4(w[j * 4 + 2], v[2], dot4(w[j * 4 + 3], v[3], 0))));
                    // what the weights are too large by
                    whole -= match KIND {
                        PLAIN => less[j] as i32 * 8,
                        Q2 => less[j] as i32,
                        _ => 0,
                    };
                    sum += whole as f32 * scale[j];
                    j += 1;
                }
                let sum = lane_sum(sum, 32);
                store_if(lane == 0, y.add(row * T + k), sum);
                k += 1;
            }
            row += blocks() * 8;
        }
    }
}

#[cfg(lab)]
macro_rules! books {
    ($($name:ident: $kind:ident, $t:literal;)*) => {$(
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            main: *const u32, signs: *const u32, more: *const u32, d: *const u16, table: *const u32, x: *const u32, y: *mut f32, rows: u32,
        ) {
            unsafe { books::<$kind, $t>(main, signs, more, d, table, x, y, rows as usize) }
        }
    )*};
}
#[cfg(lab)]
books! {
    lab_books_plain_1: PLAIN, 1;
    lab_books_plain_2: PLAIN, 2;
    lab_books_plain_4: PLAIN, 4;
    lab_books_q2_1: Q2, 1;
    lab_books_q2_2: Q2, 2;
    lab_books_q2_4: Q2, 4;
    lab_books_2s_1: BOOK_2S, 1;
    lab_books_2s_2: BOOK_2S, 2;
    lab_books_2s_4: BOOK_2S, 4;
    lab_books_3xxs_1: BOOK_3XXS, 1;
    lab_books_3xxs_2: BOOK_3XXS, 2;
    lab_books_3xxs_4: BOOK_3XXS, 4;
    lab_books_3s_1: BOOK_3S, 1;
    lab_books_3s_2: BOOK_3S, 2;
    lab_books_3s_4: BOOK_3S, 4;
    lab_books_nl_1: NL, 1;
    lab_books_nl_2: NL, 2;
    lab_books_nl_4: NL, 4;
}
