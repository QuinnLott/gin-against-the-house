//! Ultra-fast bitboard card representation, exact deadwood via 8KB L1 suit LUT,
//! optimal meld extraction, and exact layoff defense calculation.

pub const PTS: [u8; 13] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10];
pub const RANKS: [&str; 13] = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"];
pub const SUITS: [&str; 4] = ["♠", "♥", "♦", "♣"];

#[inline(always)]
pub const fn card_pts(c: u8) -> u8 {
    PTS[(c % 13) as usize]
}

#[inline(always)]
pub const fn card_rank(c: u8) -> u8 {
    c % 13
}

#[inline(always)]
pub const fn card_suit(c: u8) -> u8 {
    c / 13
}

#[inline(always)]
pub const fn make_card(suit: u8, rank: u8) -> u8 {
    suit * 13 + rank
}

#[inline(always)]
pub const fn bit(c: u8) -> u64 {
    1u64 << c
}

pub fn card_name(c: u8) -> String {
    format!("{}{}", RANKS[(c % 13) as usize], SUITS[(c / 13) as usize])
}

/// Compile-time lookup table: for every 13-bit suit mask, minimum deadwood using runs only.
const fn build_suit_dw_table() -> [u8; 8192] {
    let mut tbl = [0u8; 8192];
    let mut m: usize = 0;
    while m < 8192 {
        let mut dw: u8 = 0;
        let mut r: usize = 0;
        while r < 13 {
            if (m & (1 << r)) == 0 {
                r += 1;
                continue;
            }
            let start = r;
            while r < 13 && (m & (1 << r)) != 0 {
                r += 1;
            }
            let len = r - start;
            if len < 3 {
                let mut k = start;
                while k < r {
                    dw += PTS[k];
                    k += 1;
                }
            }
        }
        tbl[m] = dw;
        m += 1;
    }
    tbl
}

/// Compile-time lookup table: for every 13-bit suit mask, bitmask of cards that are unmelded (deadwood).
const fn build_suit_dead_mask_table() -> [u16; 8192] {
    let mut tbl = [0u16; 8192];
    let mut m: usize = 0;
    while m < 8192 {
        let mut dead: u16 = 0;
        let mut r: usize = 0;
        while r < 13 {
            if (m & (1 << r)) == 0 {
                r += 1;
                continue;
            }
            let start = r;
            while r < 13 && (m & (1 << r)) != 0 {
                r += 1;
            }
            if r - start < 3 {
                let mut k = start;
                while k < r {
                    dead |= 1u16 << k;
                    k += 1;
                }
            }
        }
        tbl[m] = dead;
        m += 1;
    }
    tbl
}

pub static SUIT_DW: [u8; 8192] = build_suit_dw_table();
pub static SUIT_DEAD_MASK: [u16; 8192] = build_suit_dead_mask_table();

#[inline(always)]
pub fn hand_to_mask(hand: &[u8]) -> u64 {
    let mut m = 0u64;
    for &c in hand {
        m |= 1u64 << c;
    }
    m
}

pub fn mask_to_vec(mut mask: u64) -> Vec<u8> {
    let mut v = Vec::with_capacity(mask.count_ones() as usize);
    while mask != 0 {
        let c = mask.trailing_zeros() as u8;
        v.push(c);
        mask &= mask - 1;
    }
    v
}

#[inline(always)]
fn solve_sets_dw(m0: usize, m1: usize, m2: usize, m3: usize, cand: usize) -> u8 {
    if cand == 0 {
        return unsafe {
            *SUIT_DW.get_unchecked(m0)
                + *SUIT_DW.get_unchecked(m1)
                + *SUIT_DW.get_unchecked(m2)
                + *SUIT_DW.get_unchecked(m3)
        };
    }
    let r = cand.trailing_zeros() as usize;
    let b = 1usize << r;
    let rest = cand & (cand - 1);

    // Option 1: do not form a set at rank r
    let mut best = solve_sets_dw(m0, m1, m2, m3, rest);

    let has0 = (m0 & b) != 0;
    let has1 = (m1 & b) != 0;
    let has2 = (m2 & b) != 0;
    let has3 = (m3 & b) != 0;

    if has0 && has1 && has2 && has3 {
        // 4 of a kind: try 4-set, and each of the four 3-sets (leaving 1 card for a run)
        let d4 = solve_sets_dw(m0 ^ b, m1 ^ b, m2 ^ b, m3 ^ b, rest);
        if d4 < best {
            best = d4;
        }
        // Only try leaving suit s out if suit s actually has an adjacent card to potentially form a run!
        let adj = (b << 1) | (b >> 1);
        if (m0 & adj) != 0 {
            let d = solve_sets_dw(m0, m1 ^ b, m2 ^ b, m3 ^ b, rest);
            if d < best {
                best = d;
            }
        }
        if (m1 & adj) != 0 {
            let d = solve_sets_dw(m0 ^ b, m1, m2 ^ b, m3 ^ b, rest);
            if d < best {
                best = d;
            }
        }
        if (m2 & adj) != 0 {
            let d = solve_sets_dw(m0 ^ b, m1 ^ b, m2, m3 ^ b, rest);
            if d < best {
                best = d;
            }
        }
        if (m3 & adj) != 0 {
            let d = solve_sets_dw(m0 ^ b, m1 ^ b, m2 ^ b, m3, rest);
            if d < best {
                best = d;
            }
        }
    } else {
        // 3 of a kind: remove bit b from whichever 3 suits have it
        let d3 = solve_sets_dw(m0 & !b, m1 & !b, m2 & !b, m3 & !b, rest);
        if d3 < best {
            best = d3;
        }
    }
    best
}

/// Exact optimal deadwood of a card bitmask in ~5–25 nanoseconds.
#[inline(always)]
pub fn deadwood_mask(mask: u64) -> u8 {
    let m0 = (mask & 0x1FFF) as usize;
    let m1 = ((mask >> 13) & 0x1FFF) as usize;
    let m2 = ((mask >> 26) & 0x1FFF) as usize;
    let m3 = ((mask >> 39) & 0x1FFF) as usize;
    let cand = ((m0 & m1) & (m2 | m3)) | ((m2 & m3) & (m0 | m1));
    if cand == 0 {
        unsafe {
            *SUIT_DW.get_unchecked(m0)
                + *SUIT_DW.get_unchecked(m1)
                + *SUIT_DW.get_unchecked(m2)
                + *SUIT_DW.get_unchecked(m3)
        }
    } else {
        solve_sets_dw(m0, m1, m2, m3, cand)
    }
}

#[inline(always)]
pub fn deadwood_slice(hand: &[u8]) -> u8 {
    deadwood_mask(hand_to_mask(hand))
}

/// Returns (optimal_deadwood, deadwood_cards_mask) for fast evaluation of unmelded cards.
#[inline(always)]
pub fn deadwood_and_dead_mask(mask: u64) -> (u8, u64) {
    let m0 = (mask & 0x1FFF) as usize;
    let m1 = ((mask >> 13) & 0x1FFF) as usize;
    let m2 = ((mask >> 26) & 0x1FFF) as usize;
    let m3 = ((mask >> 39) & 0x1FFF) as usize;
    let cand = ((m0 & m1) & (m2 | m3)) | ((m2 & m3) & (m0 | m1));
    if cand == 0 {
        let dw = SUIT_DW[m0] + SUIT_DW[m1] + SUIT_DW[m2] + SUIT_DW[m3];
        let dm = (SUIT_DEAD_MASK[m0] as u64)
            | ((SUIT_DEAD_MASK[m1] as u64) << 13)
            | ((SUIT_DEAD_MASK[m2] as u64) << 26)
            | ((SUIT_DEAD_MASK[m3] as u64) << 39);
        return (dw, dm);
    }
    solve_sets_dw_and_dead(m0, m1, m2, m3, cand)
}

fn solve_sets_dw_and_dead(m0: usize, m1: usize, m2: usize, m3: usize, cand: usize) -> (u8, u64) {
    if cand == 0 {
        let dw = SUIT_DW[m0] + SUIT_DW[m1] + SUIT_DW[m2] + SUIT_DW[m3];
        let dm = (SUIT_DEAD_MASK[m0] as u64)
            | ((SUIT_DEAD_MASK[m1] as u64) << 13)
            | ((SUIT_DEAD_MASK[m2] as u64) << 26)
            | ((SUIT_DEAD_MASK[m3] as u64) << 39);
        return (dw, dm);
    }
    let r = cand.trailing_zeros() as usize;
    let b = 1usize << r;
    let rest = cand & (cand - 1);

    let mut best = solve_sets_dw_and_dead(m0, m1, m2, m3, rest);
    let has0 = (m0 & b) != 0;
    let has1 = (m1 & b) != 0;
    let has2 = (m2 & b) != 0;
    let has3 = (m3 & b) != 0;

    if has0 && has1 && has2 && has3 {
        let c4 = solve_sets_dw_and_dead(m0 ^ b, m1 ^ b, m2 ^ b, m3 ^ b, rest);
        if c4.0 < best.0 {
            best = c4;
        }
        let adj = (b << 1) | (b >> 1);
        if (m0 & adj) != 0 {
            let c = solve_sets_dw_and_dead(m0, m1 ^ b, m2 ^ b, m3 ^ b, rest);
            if c.0 < best.0 {
                best = c;
            }
        }
        if (m1 & adj) != 0 {
            let c = solve_sets_dw_and_dead(m0 ^ b, m1, m2 ^ b, m3 ^ b, rest);
            if c.0 < best.0 {
                best = c;
            }
        }
        if (m2 & adj) != 0 {
            let c = solve_sets_dw_and_dead(m0 ^ b, m1 ^ b, m2, m3 ^ b, rest);
            if c.0 < best.0 {
                best = c;
            }
        }
        if (m3 & adj) != 0 {
            let c = solve_sets_dw_and_dead(m0 ^ b, m1 ^ b, m2 ^ b, m3, rest);
            if c.0 < best.0 {
                best = c;
            }
        }
    } else {
        let c3 = solve_sets_dw_and_dead(m0 & !b, m1 & !b, m2 & !b, m3 & !b, rest);
        if c3.0 < best.0 {
            best = c3;
        }
    }
    best
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Meld {
    Set { rank: u8, suits_mask: u8 }, // 4-bit suit mask (popcount 3 or 4)
    Run { suit: u8, lo: u8, hi: u8 }, // inclusive ranks lo..=hi (hi - lo >= 2)
}

impl Meld {
    pub fn cards(&self) -> Vec<u8> {
        match *self {
            Meld::Set { rank, suits_mask } => {
                let mut v = Vec::with_capacity(4);
                for s in 0..4u8 {
                    if (suits_mask & (1 << s)) != 0 {
                        v.push(s * 13 + rank);
                    }
                }
                v
            }
            Meld::Run { suit, lo, hi } => (lo..=hi).map(|r| suit * 13 + r).collect(),
        }
    }

    pub fn mask(&self) -> u64 {
        match *self {
            Meld::Set { rank, suits_mask } => {
                let mut m = 0u64;
                for s in 0..4u8 {
                    if (suits_mask & (1 << s)) != 0 {
                        m |= 1u64 << (s * 13 + rank);
                    }
                }
                m
            }
            Meld::Run { suit, lo, hi } => {
                let len = hi - lo + 1;
                ((1u64 << len) - 1) << (suit * 13 + lo)
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct HandAnalysis {
    pub dw: u8,
    pub melds: Vec<Meld>,
    pub dead_mask: u64,
}

/// Extracts exact optimal melds and deadwood for a bitmask.
/// When tied on deadwood, prefers keeping 4-card sets/runs intact (fewer layoff openings).
pub fn analyze_mask(mask: u64) -> HandAnalysis {
    let m0 = (mask & 0x1FFF) as usize;
    let m1 = ((mask >> 13) & 0x1FFF) as usize;
    let m2 = ((mask >> 26) & 0x1FFF) as usize;
    let m3 = ((mask >> 39) & 0x1FFF) as usize;
    let cand = ((m0 & m1) & (m2 | m3)) | ((m2 & m3) & (m0 | m1));

    let mut best_dw = 255u8;
    let mut best_sets: Vec<(u8, u8)> = Vec::new();
    let mut best_rem = [m0, m1, m2, m3];
    let mut cur_sets: Vec<(u8, u8)> = Vec::new();

    fn rec(
        m: [usize; 4],
        cand: usize,
        cur_sets: &mut Vec<(u8, u8)>,
        best_dw: &mut u8,
        best_sets: &mut Vec<(u8, u8)>,
        best_rem: &mut [usize; 4],
    ) {
        if cand == 0 {
            let dw = SUIT_DW[m[0]] + SUIT_DW[m[1]] + SUIT_DW[m[2]] + SUIT_DW[m[3]];
            if dw < *best_dw {
                *best_dw = dw;
                *best_sets = cur_sets.clone();
                *best_rem = m;
            }
            return;
        }
        let r = cand.trailing_zeros() as usize;
        let b = 1usize << r;
        let rest = cand & (cand - 1);

        // Prefer runs first (matches index.html tie-break order)
        rec(m, rest, cur_sets, best_dw, best_sets, best_rem);

        let mut smask = 0u8;
        for s in 0..4 {
            if (m[s] & b) != 0 {
                smask |= 1 << s;
            }
        }
        if smask == 0b1111 {
            cur_sets.push((r as u8, 0b1111));
            rec([m[0] ^ b, m[1] ^ b, m[2] ^ b, m[3] ^ b], rest, cur_sets, best_dw, best_sets, best_rem);
            cur_sets.pop();
            for leave in 0..4u8 {
                let mut nm = m;
                let sub = 0b1111 ^ (1 << leave);
                for s in 0..4 {
                    if s as u8 != leave {
                        nm[s] ^= b;
                    }
                }
                cur_sets.push((r as u8, sub));
                rec(nm, rest, cur_sets, best_dw, best_sets, best_rem);
                cur_sets.pop();
            }
        } else {
            cur_sets.push((r as u8, smask));
            rec([m[0] & !b, m[1] & !b, m[2] & !b, m[3] & !b], rest, cur_sets, best_dw, best_sets, best_rem);
            cur_sets.pop();
        }
    }

    rec([m0, m1, m2, m3], cand, &mut cur_sets, &mut best_dw, &mut best_sets, &mut best_rem);

    let mut melds = Vec::with_capacity(4);
    let mut dead_mask = 0u64;
    for s in 0..4u8 {
        let sm = best_rem[s as usize];
        let mut r = 0u8;
        while r < 13 {
            if (sm & (1 << r)) == 0 {
                r += 1;
                continue;
            }
            let start = r;
            while r < 13 && (sm & (1 << r)) != 0 {
                r += 1;
            }
            if r - start >= 3 {
                melds.push(Meld::Run { suit: s, lo: start, hi: r - 1 });
            } else {
                for k in start..r {
                    dead_mask |= 1u64 << (s * 13 + k);
                }
            }
        }
    }
    for (rank, suits_mask) in best_sets {
        melds.push(Meld::Set { rank, suits_mask });
    }

    HandAnalysis {
        dw: best_dw,
        melds,
        dead_mask,
    }
}

/// Fast exact optimal defense against a knocker's melds: returns (best_def_dw, laid_off_mask).
pub fn defend_best_mask(def_mask: u64, k_melds: &[Meld]) -> (u8, u64) {
    // Collect layoff mask options per meld (at most 3 melds in a 10-card hand!).
    let mut opts_buf: [[u64; 64]; 4] = [[0u64; 64]; 4];
    let mut opts_len: [usize; 4] = [0; 4];
    let nm = k_melds.len().min(4);

    for (idx, meld) in k_melds.iter().take(nm).enumerate() {
        let mut n = 0usize;
        match *meld {
            Meld::Set { rank, suits_mask } => {
                opts_buf[idx][n] = 0;
                n += 1;
                if suits_mask.count_ones() == 3 {
                    let missing_suit = (!suits_mask & 0b1111).trailing_zeros() as u8;
                    let c = missing_suit * 13 + rank;
                    if (def_mask & (1u64 << c)) != 0 {
                        opts_buf[idx][n] = 1u64 << c;
                        n += 1;
                    }
                }
            }
            Meld::Run { suit, lo, hi } => {
                let base = suit * 13;
                let mut up = [0u64; 11];
                let mut up_n = 0usize;
                let mut r = hi + 1;
                while r < 13 && up_n < 11 {
                    let b = 1u64 << (base + r);
                    if (def_mask & b) == 0 {
                        break;
                    }
                    up[up_n] = if up_n == 0 { b } else { up[up_n - 1] | b };
                    up_n += 1;
                    r += 1;
                }
                let mut down = [0u64; 11];
                let mut down_n = 0usize;
                let mut r_i = lo as i8 - 1;
                while r_i >= 0 && down_n < 11 {
                    let b = 1u64 << (base + r_i as u8);
                    if (def_mask & b) == 0 {
                        break;
                    }
                    down[down_n] = if down_n == 0 { b } else { down[down_n - 1] | b };
                    down_n += 1;
                    r_i -= 1;
                }
                for a in 0..=up_n {
                    let um = if a == 0 { 0 } else { up[a - 1] };
                    for b in 0..=down_n {
                        let dm = if b == 0 { 0 } else { down[b - 1] };
                        if n < 64 {
                            opts_buf[idx][n] = um | dm;
                            n += 1;
                        }
                    }
                }
            }
        }
        opts_len[idx] = n;
    }

    let mut best_dw = 255u8;
    let mut best_laid = 0u64;

    fn rec(
        i: usize,
        nm: usize,
        def_mask: u64,
        laid: u64,
        opts_buf: &[[u64; 64]; 4],
        opts_len: &[usize; 4],
        best_dw: &mut u8,
        best_laid: &mut u64,
    ) {
        if i == nm {
            let dw = deadwood_mask(def_mask & !laid);
            if dw < *best_dw {
                *best_dw = dw;
                *best_laid = laid;
            }
            return;
        }
        for k in 0..opts_len[i] {
            let opt = opts_buf[i][k];
            if (opt & laid) == 0 {
                rec(i + 1, nm, def_mask, laid | opt, opts_buf, opts_len, best_dw, best_laid);
            }
        }
    }

    rec(0, nm, def_mask, 0, &opts_buf, &opts_len, &mut best_dw, &mut best_laid);
    (best_dw, best_laid)
}

/// Checks if card `c` forms a 3+ card meld with cards in `mask` (excluding `c` itself).
#[inline(always)]
pub fn melds3_mask(mask: u64, c: u8) -> bool {
    let r = c % 13;
    let s = c / 13;
    let other = mask & !(1u64 << c);
    // Check set: >= 2 other suits of same rank
    let mut same = 0u32;
    for os in 0..4u8 {
        if os != s && (other & (1u64 << (os * 13 + r))) != 0 {
            same += 1;
        }
    }
    if same >= 2 {
        return true;
    }
    // Check run in suit s
    let sm = ((other >> (s * 13)) & 0x1FFF) as u16;
    let lo1 = r >= 1 && (sm & (1 << (r - 1))) != 0;
    let lo2 = r >= 2 && (sm & (1 << (r - 2))) != 0;
    let hi1 = r <= 11 && (sm & (1 << (r + 1))) != 0;
    let hi2 = r <= 10 && (sm & (1 << (r + 2))) != 0;
    (lo1 && lo2) || (lo1 && hi1) || (hi1 && hi2)
}

/// Fast 64-bit xoshiro256** PRNG for lock-free thread-local simulation.
#[derive(Clone)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn from_seed(seed: u64) -> Self {
        // SplitMix64 seeding
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        };
        Self {
            s: [next(), next(), next(), next()],
        }
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline(always)]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline(always)]
    pub fn gen_range(&mut self, n: usize) -> usize {
        if n <= 1 {
            return 0;
        }
        ((self.next_u64() as u128 * n as u128) >> 64) as usize
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_deadwood(hand: &[u8]) -> u8 {
        let mut pos = [-1i8; 52];
        let mut total = 0u16;
        for (i, &c) in hand.iter().enumerate() {
            pos[c as usize] = i as i8;
            total += card_pts(c) as u16;
        }
        let mut masks = Vec::new();
        let mut vals = Vec::new();
        for s in 0..4usize {
            let base = s * 13;
            let mut r = 0;
            while r < 13 {
                if pos[base + r] < 0 {
                    r += 1;
                    continue;
                }
                let mut e = r;
                while e < 12 && pos[base + e + 1] >= 0 {
                    e += 1;
                }
                for a in r..=e.saturating_sub(2) {
                    let mut m = (1u32 << pos[base + a]) | (1u32 << pos[base + a + 1]);
                    let mut v = PTS[a] as u16 + PTS[a + 1] as u16;
                    for b in (a + 2)..=e {
                        m |= 1u32 << pos[base + b];
                        v += PTS[b] as u16;
                        masks.push(m);
                        vals.push(v);
                    }
                }
                r = e + 1;
            }
        }
        for r in 0..13usize {
            let mut m = 0u32;
            let mut k = 0;
            for s in 0..4usize {
                if pos[s * 13 + r] >= 0 {
                    m |= 1u32 << pos[s * 13 + r];
                    k += 1;
                }
            }
            if k < 3 {
                continue;
            }
            masks.push(m);
            vals.push(k as u16 * PTS[r] as u16);
            if k == 4 {
                for s in 0..4usize {
                    masks.push(m & !(1u32 << pos[s * 13 + r]));
                    vals.push(3 * PTS[r] as u16);
                }
            }
        }
        fn go(i: usize, used: u32, masks: &[u32], vals: &[u16]) -> u16 {
            let mut best = 0;
            for k in i..masks.len() {
                if (masks[k] & used) == 0 {
                    let v = vals[k] + go(k + 1, used | masks[k], masks, vals);
                    if v > best {
                        best = v;
                    }
                }
            }
            best
        }
        (total - go(0, 0, &masks, &vals)) as u8
    }

    #[test]
    fn verify_fast_deadwood_matches_bruteforce() {
        let mut rng = Rng::from_seed(123456789);
        let mut deck: Vec<u8> = (0..52).collect();
        for trial in 0..20_000 {
            rng.shuffle(&mut deck);
            let n = if trial % 2 == 0 { 10 } else { 11 };
            let h = &deck[..n];
            let mask = hand_to_mask(h);
            let fast = deadwood_mask(mask);
            let brute = brute_deadwood(h);
            assert_eq!(fast, brute, "mismatch on hand {:?}", h);
            let (dw2, dead_m) = deadwood_and_dead_mask(mask);
            assert_eq!(dw2, brute);
            let sum_dead: u8 = mask_to_vec(dead_m).iter().map(|&c| card_pts(c)).sum();
            assert_eq!(sum_dead, brute);
            if trial < 2000 {
                let an = analyze_mask(mask);
                assert_eq!(an.dw, brute);
                let mut used = 0u64;
                for m in &an.melds {
                    assert_eq!(used & m.mask(), 0);
                    used |= m.mask();
                }
                assert_eq!(used | an.dead_mask, mask);
                assert_eq!(used & an.dead_mask, 0);
            }
        }
    }

    #[test]
    fn verify_defend_best() {
        // Knocker has 3-4-5♠ and 7♠-7♥-7♦
        let k_melds = vec![
            Meld::Run { suit: 0, lo: 2, hi: 4 },
            Meld::Set { rank: 6, suits_mask: 0b0111 },
        ];
        // Defender holds 6♠, 7♣, 2♠, A♦, K♥ -> can lay off 6♠, 2♠, and 7♣, leaving A♦ (1) + K♥ (10) = 11
        let def = hand_to_mask(&[
            make_card(0, 5),  // 6♠
            make_card(3, 6),  // 7♣
            make_card(0, 1),  // 2♠
            make_card(2, 0),  // A♦
            make_card(1, 12), // K♥
        ]);
        let (dw, laid) = defend_best_mask(def, &k_melds);
        assert_eq!(dw, 11);
        assert_eq!(laid.count_ones(), 3);
    }
}
