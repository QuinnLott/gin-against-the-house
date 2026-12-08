//! Faithful 1:1 Rust port of the original index.html bots (`baseline`, `PLUS`, and original `makeBot` House)
//! for exact apples-to-apples head-to-head benchmarking.

use crate::belief::{partner_pairs, MatchOpponentProfile, PublicInfo};
use crate::cards::{card_pts, deadwood_mask, melds3_mask, Rng};
use crate::eval::MatchEquity;
use crate::game::{Action, FastState, Phase, PlayerView, ResultKind};

#[inline]
pub fn baseline_action(st: &FastState) -> Action {
    let p = st.turn as usize;
    let h = st.hands[p];
    match st.phase {
        Phase::Forced => Action::Stock,
        Phase::First | Phase::Draw => {
            let top = st.top_pile();
            if deadwood_mask(h | (1u64 << top)) <= deadwood_mask(h) {
                Action::Take
            } else if st.phase == Phase::First {
                Action::Pass
            } else {
                Action::Stock
            }
        }
        Phase::Disc => {
            let mut best = 0u8;
            let mut bd = 255u8;
            let mut m = h;
            while m != 0 {
                let c = m.trailing_zeros() as u8;
                m &= m - 1;
                if c as i8 == st.taken {
                    continue;
                }
                let d = deadwood_mask(h ^ (1u64 << c));
                if d < bd || (d == bd && card_pts(c) > card_pts(best)) {
                    bd = d;
                    best = c;
                }
            }
            Action::Disc {
                c: best,
                knock: bd <= st.knock_limit,
            }
        }
        Phase::Over => Action::Pass,
    }
}

/// Faithful port of `makePolicy(PLUS)` from original index.html (`hold: 10, slope: 10, floor: 0, keep: 3, keepFade: 0.1`).
#[inline]
pub fn plus_policy_action(st: &FastState) -> Action {
    let p = st.turn as usize;
    let h = st.hands[p];
    match st.phase {
        Phase::Forced => Action::Stock,
        Phase::First | Phase::Draw => {
            let top = st.top_pile();
            if deadwood_mask(h | (1u64 << top)) <= deadwood_mask(h) {
                Action::Take
            } else if st.phase == Phase::First {
                Action::Pass
            } else {
                Action::Stock
            }
        }
        Phase::Disc => {
            let stage = st.stage() as f64;
            let keep = (3.0 - 0.1 * stage).max(0.0);
            let all_dw = if keep > 0.0 { deadwood_mask(h) } else { 0 };
            let seen = h | st.pile_mask;

            let mut cards = [0u8; 11];
            let mut dws = [0u8; 11];
            let mut dead = [false; 11];
            let mut n = 0usize;
            let mut m = h;
            while m != 0 {
                let c = m.trailing_zeros() as u8;
                m &= m - 1;
                cards[n] = c;
                dws[n] = deadwood_mask(h ^ (1u64 << c));
                dead[n] = keep > 0.0 && dws[n] == all_dw.saturating_sub(card_pts(c));
                n += 1;
            }

            let live = |c: u8| -> f64 { if (seen & (1u64 << c)) != 0 { 0.0 } else { 1.0 } };
            let outs = |mut a: u8, mut b: u8| -> f64 {
                if a > b {
                    std::mem::swap(&mut a, &mut b);
                }
                let ra = a % 13;
                let rb = b % 13;
                if ra == rb {
                    let mut k = 0.0;
                    for s in 0..4u8 {
                        k += live(s * 13 + ra);
                    }
                    return k;
                }
                if a / 13 != b / 13 {
                    return 0.0;
                }
                if b - a == 1 {
                    (if ra > 0 { live(a - 1) } else { 0.0 }) + (if rb < 12 { live(b + 1) } else { 0.0 })
                } else if b - a == 2 {
                    live(a + 1)
                } else {
                    0.0
                }
            };

            let mut best = 0usize;
            let mut bs = f64::INFINITY;
            for i in 0..n {
                if cards[i] as i8 == st.taken {
                    continue;
                }
                let mut s = dws[i] as f64;
                if dead[i] {
                    for j in 0..n {
                        if j != i && dead[j] {
                            s += keep * outs(cards[i], cards[j]);
                        }
                    }
                }
                if s < bs || (s == bs && card_pts(cards[i]) > card_pts(cards[best])) {
                    bs = s;
                    best = i;
                }
            }
            let left = dws[best];
            let limit = (if stage <= 10.0 {
                10.0
            } else {
                (10.0 - 10.0 * (stage - 10.0)).max(0.0)
            })
            .min(st.knock_limit as f64);
            Action::Disc {
                c: cards[best],
                knock: left == 0 || (left as f64) <= limit,
            }
        }
        Phase::Over => Action::Pass,
    }
}

/// Faithful port of `makeBot()` from original index.html (scout:40, confirm:120, extra:3, keep:2, naive:0.5).
pub fn original_house_move(v: &PlayerView, rng: &mut Rng) -> Action {
    if v.phase == Phase::Forced {
        return Action::Stock;
    }
    let profile = MatchOpponentProfile::default();
    let info = PublicInfo::derive(v, &profile);

    let cands: Vec<Action> = if v.phase != Phase::Disc {
        vec![
            Action::Take,
            if v.phase == Phase::First {
                Action::Pass
            } else {
                Action::Stock
            },
        ]
    } else {
        let mut opts = Vec::with_capacity(11);
        let mut low = 255u8;
        for &c in &v.hand {
            if c as i8 == v.taken {
                continue;
            }
            let dw = deadwood_mask(v.hand_mask ^ (1u64 << c));
            if dw == 0 {
                return Action::Disc { c, knock: true };
            }
            if dw < low {
                low = dw;
            }
            opts.push((c, dw));
        }
        let mut cs = Vec::with_capacity(22);
        let legal_knock = v.knock_limit.min(10);
        for (c, dw) in opts {
            if dw <= legal_knock {
                cs.push(Action::Disc { c, knock: true });
            }
            if dw <= low + 12 {
                cs.push(Action::Disc { c, knock: false });
            }
        }
        cs
    };

    struct OrigWorld {
        opp_mask: u64,
        stock: [u8; 32],
        stock_len: usize,
        w: f64,
        naive: bool,
    }

    let sample_orig_worlds = |count: usize, rng: &mut Rng| -> Vec<OrigWorld> {
        let mut out = Vec::with_capacity(count);
        let pool = &info.unseen;
        let m = pool.len();
        let mut pairs = [[0u8; 2]; 12];
        for _ in 0..count {
            let naive = rng.next_f64() < 0.5;
            let mut h_mask = 0u64;
            let mut cards = [0u8; 11];
            let mut n = 0usize;
            for &c in &info.known_opp {
                if n < 10 {
                    cards[n] = c;
                    n += 1;
                    h_mask |= 1u64 << c;
                }
            }
            let locked = n;
            for &p in &info.known_opp {
                if rng.next_f64() > 0.85 {
                    continue;
                }
                let np = partner_pairs(p, info.free_mask | h_mask, &mut pairs);
                if np == 0 {
                    continue;
                }
                let chosen = pairs[rng.gen_range(np)];
                for &pc in &chosen {
                    if (h_mask & (1u64 << pc)) == 0 && n < 10 {
                        cards[n] = pc;
                        n += 1;
                        h_mask |= 1u64 << pc;
                    }
                }
            }
            while n < 10 && m > 0 {
                let c = pool[rng.gen_range(m)];
                if (h_mask & (1u64 << c)) == 0 {
                    cards[n] = c;
                    n += 1;
                    h_mask |= 1u64 << c;
                }
            }
            let rounds = info.opp_turns.min(12);
            for _ in 0..rounds {
                if m <= n.saturating_sub(locked) {
                    break;
                }
                let mut j = rng.gen_range(m);
                let mut tries = 0;
                while (h_mask & (1u64 << pool[j])) != 0 && tries < m {
                    j = (j + 1) % m;
                    tries += 1;
                }
                if tries >= m {
                    break;
                }
                let draw_c = pool[j];
                let h11 = h_mask | (1u64 << draw_c);
                cards[10] = draw_c;
                let mut bi = 10usize;
                let mut bd = deadwood_mask(h_mask);
                for i in locked..10 {
                    let d = deadwood_mask(h11 ^ (1u64 << cards[i]));
                    if d < bd || (d == bd && card_pts(cards[i]) > card_pts(cards[bi])) {
                        bd = d;
                        bi = i;
                    }
                }
                if bi != 10 {
                    h_mask = (h_mask & !(1u64 << cards[bi])) | (1u64 << draw_c);
                    cards[bi] = draw_c;
                }
            }
            let dw = deadwood_mask(h_mask);
            let mut w = 1.0f64;
            for td in &info.opp_discs {
                if melds3_mask(h_mask, td.c) {
                    w *= if info.log_len - td.log_idx <= 4 { 0.2 } else { 0.5 };
                }
            }
            for td in &info.opp_declined {
                if melds3_mask(h_mask, td.c) {
                    w *= if info.log_len - td.log_idx <= 4 { 0.3 } else { 0.6 };
                }
            }
            for &p in &info.known_opp {
                if !melds3_mask(h_mask, p) {
                    w *= 0.15;
                }
            }
            let sitting = !naive && dw > 0 && info.stage > 10;
            if info.opp_turns > 0 && dw <= v.knock_limit.min(10) && !sitting {
                w *= 0.03;
            }
            let mut stock = [0u8; 32];
            let mut sl = 0;
            for &c in pool {
                if (h_mask & (1u64 << c)) == 0 && sl < 32 {
                    stock[sl] = c;
                    sl += 1;
                }
            }
            rng.shuffle(&mut stock[..sl]);
            out.push(OrigWorld {
                opp_mask: h_mask,
                stock,
                stock_len: sl,
                w,
                naive,
            });
        }
        out
    };

    let eq = MatchEquity::global();
    let play_out = |world: &OrigWorld, first: Action| -> f64 {
        let mut st = FastState::from_view_and_world(v, world.opp_mask, &world.stock[..world.stock_len]);
        st.apply(first);
        let mut guard = 0;
        while st.phase != Phase::Over && guard < 200 {
            guard += 1;
            let a = if st.turn == v.me {
                plus_policy_action(&st)
            } else if world.naive {
                baseline_action(&st)
            } else {
                plus_policy_action(&st)
            };
            st.apply(a);
        }
        let r = match st.result {
            Some(r) => r,
            None => return eq.win_prob_to_target(v.score[0], v.score[1], v.target_score, v.dealer == v.me),
        };
        if r.kind == ResultKind::Void {
            eq.win_prob_to_target(v.score[0], v.score[1], v.target_score, v.dealer == v.me)
        } else if r.winner == v.me {
            eq.win_prob_to_target(v.score[0] + r.points, v.score[1], v.target_score, true)
        } else {
            eq.win_prob_to_target(v.score[0], v.score[1] + r.points, v.target_score, false)
        }
    };

    // Find PLUS baseline move
    let dummy_st = FastState::from_view_and_world(v, 0, &[]);
    let want = plus_policy_action(&dummy_st);
    let base = cands.iter().position(|&a| a == want).unwrap_or(0);
    let mut alts: Vec<usize> = (0..cands.len()).filter(|&i| i != base).collect();
    let mut confirm = 120usize;
    if alts.len() > 2 {
        let mut gain = vec![0.0f64; cands.len()];
        for w in sample_orig_worlds(40, rng) {
            let b = play_out(&w, cands[base]);
            for &i in &alts {
                gain[i] += w.w * (play_out(&w, cands[i]) - b);
            }
        }
        alts.sort_by(|&x, &y| gain[y].partial_cmp(&gain[x]).unwrap_or(std::cmp::Ordering::Equal));
        alts.truncate(2);
    } else {
        confirm += 40;
    }

    let mut s1 = vec![0.0f64; alts.len()];
    let mut s2 = vec![0.0f64; alts.len()];
    let mut sw = 0.0f64;
    let mut n = 0usize;
    for stage in 0..=3 {
        let batch = if stage == 0 { confirm } else { 120 };
        for w in sample_orig_worlds(batch, rng) {
            let b = play_out(&w, cands[base]);
            sw += w.w;
            n += 1;
            for (j, &ai) in alts.iter().enumerate() {
                let x = w.w * (play_out(&w, cands[ai]) - b);
                s1[j] += x;
                s2[j] += x * x;
            }
        }
        let mut open = false;
        for j in 0..alts.len() {
            let se = (s2[j] - s1[j] * s1[j] / n as f64).max(0.0).sqrt();
            if s1[j].abs() < 2.0 * se {
                open = true;
            }
        }
        if !open {
            break;
        }
    }

    let mut best = base;
    let mut top = 0.0;
    for (j, &ai) in alts.iter().enumerate() {
        let mean = s1[j] / sw.max(1e-12);
        let se = (s2[j] - s1[j] * s1[j] / n as f64).max(0.0).sqrt() / sw.max(1e-12);
        if mean > 0.5 * se && mean > top {
            top = mean;
            best = ai;
        }
    }
    cands[best]
}
