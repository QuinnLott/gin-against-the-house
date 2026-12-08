//! Exact Gin Rummy game state machine (100% parity with public/index.html)
//! plus a zero-allocation stack-allocated FastState for ultra-fast parallel rollouts.

use crate::cards::{analyze_mask, card_pts, deadwood_mask, defend_best_mask, hand_to_mask, Rng};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    First,
    Forced,
    Draw,
    Disc,
    Over,
}

impl Phase {
    pub fn as_str(&self) -> &'static str {
        match self {
            Phase::First => "first",
            Phase::Forced => "forced",
            Phase::Draw => "draw",
            Phase::Disc => "disc",
            Phase::Over => "over",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "first" => Some(Phase::First),
            "forced" => Some(Phase::Forced),
            "draw" => Some(Phase::Draw),
            "disc" => Some(Phase::Disc),
            "over" => Some(Phase::Over),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Action {
    Pass,
    Take,
    Stock,
    Disc { c: u8, knock: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LogEntry {
    pub p: u8,
    pub kind: LogKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogKind {
    Pass,
    Take(u8),
    Stock,
    Disc { c: u8, knock: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResultKind {
    Void,
    Gin,
    Knock,
    Undercut,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HandResult {
    pub kind: ResultKind,
    pub winner: u8, // meaningless if Void
    pub knocker: u8,
    pub points: i32,
    pub dw: [u8; 2],
}

/// Oklahoma Gin knock ceiling from the opening upcard:
/// Ace = 0 (Gin only), 2..=9 = face value, 10/J/Q/K = 10.
#[inline(always)]
pub const fn oklahoma_knock_limit(up: u8) -> u8 {
    if up % 13 == 0 {
        0
    } else {
        card_pts(up)
    }
}

/// Public + private view passed to any bot or coach evaluator (strictly imperfect info!).
#[derive(Clone, Debug)]
pub struct PlayerView {
    pub me: u8,
    pub hand: Vec<u8>,
    pub hand_mask: u64,
    pub pile: Vec<u8>,
    pub up: u8,
    pub log: Vec<LogEntry>,
    pub stock_count: usize,
    pub phase: Phase,
    pub taken: i8, // -1 if none
    pub dealer: u8,
    /// Match scores: [my_score, opp_score]
    pub score: [i32; 2],
    /// Maximum legal deadwood to knock on this hand (10 for Standard, 0..=10 for Oklahoma).
    pub knock_limit: u8,
    /// Match winning score target (100 for Standard, 250 for Long match).
    pub target_score: i32,
}

impl PlayerView {
    #[inline]
    pub fn top_pile(&self) -> u8 {
        *self.pile.last().unwrap_or(&self.up)
    }
}

/// Full game state used for tournaments, tests, and hand replay.
#[derive(Clone, Debug)]
pub struct GameState {
    pub hands: [u64; 2],
    pub pile: Vec<u8>,
    pub stock: Vec<u8>,
    pub up: u8,
    pub log: Vec<LogEntry>,
    pub dealer: u8,
    pub turn: u8,
    pub phase: Phase,
    pub passes: u8,
    pub taken: i8,
    pub knock_limit: u8,
    pub result: Option<HandResult>,
}

impl GameState {
    pub fn deal(deck: &[u8; 52], dealer: u8) -> Self {
        Self::deal_with_limit(deck, dealer, 10)
    }

    pub fn deal_oklahoma(deck: &[u8; 52], dealer: u8) -> Self {
        Self::deal_with_limit(deck, dealer, oklahoma_knock_limit(deck[20]))
    }

    pub fn deal_with_limit(deck: &[u8; 52], dealer: u8, knock_limit: u8) -> Self {
        let h0 = hand_to_mask(&deck[0..10]);
        let h1 = hand_to_mask(&deck[10..20]);
        let up = deck[20];
        Self {
            hands: [h0, h1],
            pile: vec![up],
            stock: deck[21..52].to_vec(),
            up,
            log: Vec::with_capacity(48),
            dealer,
            turn: 1 - dealer,
            phase: Phase::First,
            passes: 0,
            taken: -1,
            knock_limit: knock_limit.min(10),
            result: None,
        }
    }

    pub fn deal_random(rng: &mut Rng, dealer: u8) -> Self {
        let mut deck = [0u8; 52];
        for i in 0..52 {
            deck[i] = i as u8;
        }
        rng.shuffle(&mut deck);
        Self::deal(&deck, dealer)
    }

    pub fn deal_random_oklahoma(rng: &mut Rng, dealer: u8) -> Self {
        let mut deck = [0u8; 52];
        for i in 0..52 {
            deck[i] = i as u8;
        }
        rng.shuffle(&mut deck);
        Self::deal_oklahoma(&deck, dealer)
    }

    pub fn view(&self, p: u8, match_score: [i32; 2]) -> PlayerView {
        self.view_with_target(p, match_score, 100)
    }

    pub fn view_with_target(&self, p: u8, match_score: [i32; 2], target_score: i32) -> PlayerView {
        let mask = self.hands[p as usize];
        let mut hand = Vec::with_capacity(11);
        let mut m = mask;
        while m != 0 {
            let c = m.trailing_zeros() as u8;
            hand.push(c);
            m &= m - 1;
        }
        PlayerView {
            me: p,
            hand,
            hand_mask: mask,
            pile: self.pile.clone(),
            up: self.up,
            log: self.log.clone(),
            stock_count: self.stock.len(),
            phase: self.phase,
            taken: self.taken,
            dealer: self.dealer,
            score: [match_score[p as usize], match_score[(1 - p) as usize]],
            knock_limit: self.knock_limit,
            target_score: target_score.max(20),
        }
    }

    pub fn act(&mut self, a: Action) -> Result<(), String> {
        let p = self.turn as usize;
        match a {
            Action::Pass => {
                if self.phase != Phase::First {
                    return Err(format!("illegal pass in {:?}", self.phase));
                }
                self.log.push(LogEntry { p: self.turn, kind: LogKind::Pass });
                self.passes += 1;
                if self.passes == 2 {
                    self.phase = Phase::Forced;
                    self.turn = 1 - self.dealer;
                } else {
                    self.turn = self.dealer;
                }
            }
            Action::Take => {
                if self.phase != Phase::First && self.phase != Phase::Draw {
                    return Err(format!("illegal take in {:?}", self.phase));
                }
                let c = self.pile.pop().ok_or("empty pile")?;
                self.hands[p] |= 1u64 << c;
                self.taken = c as i8;
                self.log.push(LogEntry { p: self.turn, kind: LogKind::Take(c) });
                self.phase = Phase::Disc;
            }
            Action::Stock => {
                if self.phase != Phase::Draw && self.phase != Phase::Forced {
                    return Err(format!("illegal stock in {:?}", self.phase));
                }
                let c = self.stock.remove(0);
                self.hands[p] |= 1u64 << c;
                self.taken = -1;
                self.log.push(LogEntry { p: self.turn, kind: LogKind::Stock });
                self.phase = Phase::Disc;
            }
            Action::Disc { c, knock } => {
                if self.phase != Phase::Disc || (self.hands[p] & (1u64 << c)) == 0 || c as i8 == self.taken {
                    return Err(format!("illegal disc {} in {:?}", c, self.phase));
                }
                let next_mask = self.hands[p] & !(1u64 << c);
                if knock && deadwood_mask(next_mask) > self.knock_limit {
                    return Err(format!("illegal knock with deadwood > {}", self.knock_limit));
                }
                self.hands[p] = next_mask;
                self.pile.push(c);
                self.log.push(LogEntry { p: self.turn, kind: LogKind::Disc { c, knock } });
                if knock {
                    self.result = Some(settle_masks(self.hands[0], self.hands[1], self.turn));
                    self.phase = Phase::Over;
                } else if self.stock.len() <= 2 {
                    self.result = Some(HandResult {
                        kind: ResultKind::Void,
                        winner: 0,
                        knocker: self.turn,
                        points: 0,
                        dw: [deadwood_mask(self.hands[0]), deadwood_mask(self.hands[1])],
                    });
                    self.phase = Phase::Over;
                } else {
                    self.turn = 1 - self.turn;
                    self.phase = Phase::Draw;
                }
            }
        }
        Ok(())
    }
}

/// Settles a knock or gin given both players' 10-card masks and the knocker index (0 or 1).
#[inline]
pub fn settle_masks(h0: u64, h1: u64, knocker: u8) -> HandResult {
    let k = knocker as usize;
    let d = 1 - k;
    let hands = [h0, h1];
    let ka = analyze_mask(hands[k]);
    if ka.dw == 0 {
        let d_dw = deadwood_mask(hands[d]);
        let mut dw = [0u8; 2];
        dw[k] = 0;
        dw[d] = d_dw;
        return HandResult {
            kind: ResultKind::Gin,
            winner: knocker,
            knocker,
            points: 25 + d_dw as i32,
            dw,
        };
    }
    let (def_dw, _laid) = defend_best_mask(hands[d], &ka.melds);
    let mut dw = [0u8; 2];
    dw[k] = ka.dw;
    dw[d] = def_dw;
    if def_dw <= ka.dw {
        HandResult {
            kind: ResultKind::Undercut,
            winner: d as u8,
            knocker,
            points: 25 + (ka.dw - def_dw) as i32,
            dw,
        }
    } else {
        HandResult {
            kind: ResultKind::Knock,
            winner: knocker,
            knocker,
            points: (def_dw - ka.dw) as i32,
            dw,
        }
    }
}

/// Exact fast score delta from `me`'s perspective for an immediate knock with pre-analyzed `ka`!
#[inline]
pub fn settle_knock_fast(k_dw: u8, k_melds: &[crate::cards::Meld], def_mask: u64) -> i32 {
    if k_dw == 0 {
        return 25 + deadwood_mask(def_mask) as i32;
    }
    let (def_dw, _) = defend_best_mask(def_mask, k_melds);
    if def_dw <= k_dw {
        -(25 + (k_dw - def_dw) as i32)
    } else {
        (def_dw - k_dw) as i32
    }
}

/// Zero-allocation stack state for blazing-fast Monte Carlo rollouts.
#[derive(Clone, Copy)]
pub struct FastState {
    pub hands: [u64; 2],
    pub pile_mask: u64,
    pub pile_top: u8,
    pub pile_len: u8,
    pub pile_prev: u8, // card underneath top, used only if top is taken (actually we store small stack)
    pub pile: [u8; 52],
    pub stock: [u8; 32],
    pub stock_idx: u8,
    pub stock_len: u8,
    pub dealer: u8,
    pub turn: u8,
    pub phase: Phase,
    pub passes: u8,
    pub taken: i8,
    pub knock_limit: u8,
    pub target_score: i32,
    pub opp_taken_mask: [u64; 2], // known held taken cards of each player
    pub opp_disc_mask: [u64; 2],  // cards discarded by each player (for fast in-rollout defense!)
    pub opp_decl_mask: [u64; 2],  // cards declined by each player
    pub turns_played: [u8; 2],
    pub result: Option<HandResult>,
}

impl FastState {
    pub fn from_view_and_world(v: &PlayerView, opp_mask: u64, stock_cards: &[u8]) -> Self {
        let stock_len = if stock_cards.is_empty() {
            v.stock_count.min(32) as u8
        } else {
            stock_cards.len().min(32) as u8
        };
        let mut st = FastState {
            hands: [0, 0],
            pile_mask: 0,
            pile_top: 0,
            pile_len: 0,
            pile_prev: 0,
            pile: [0; 52],
            stock: [0; 32],
            stock_idx: 0,
            stock_len,
            dealer: v.dealer,
            turn: v.me,
            phase: v.phase,
            passes: if v.phase == Phase::First && v.me == v.dealer { 1 } else { 0 },
            taken: v.taken,
            knock_limit: v.knock_limit.min(10),
            target_score: v.target_score.max(20),
            opp_taken_mask: [0, 0],
            opp_disc_mask: [0, 0],
            opp_decl_mask: [0, 0],
            turns_played: [0, 0],
            result: None,
        };
        st.hands[v.me as usize] = v.hand_mask;
        st.hands[(1 - v.me) as usize] = opp_mask;

        for (i, &c) in v.pile.iter().enumerate() {
            if i < 52 {
                st.pile[i] = c;
                st.pile_mask |= 1u64 << c;
            }
        }
        st.pile_len = v.pile.len().min(52) as u8;
        if st.pile_len > 0 {
            st.pile_top = st.pile[(st.pile_len - 1) as usize];
        }
        for (i, &c) in stock_cards.iter().take(32).enumerate() {
            st.stock[i] = c;
        }

        // Reconstruct known taken / disc / declined masks from public log
        let mut sim_pile = Vec::with_capacity(v.pile.len() + 8);
        sim_pile.push(v.up);
        for e in &v.log {
            let p = e.p as usize;
            let top = *sim_pile.last().unwrap_or(&v.up);
            match e.kind {
                LogKind::Take(c) => {
                    sim_pile.pop();
                    st.opp_taken_mask[p] |= 1u64 << c;
                    st.turns_played[p] = st.turns_played[p].saturating_add(1);
                }
                LogKind::Disc { c, .. } => {
                    sim_pile.push(c);
                    st.opp_taken_mask[p] &= !(1u64 << c);
                    st.opp_disc_mask[p] |= 1u64 << c;
                }
                LogKind::Stock => {
                    st.opp_decl_mask[p] |= 1u64 << top;
                    st.turns_played[p] = st.turns_played[p].saturating_add(1);
                }
                LogKind::Pass => {
                    st.opp_decl_mask[p] |= 1u64 << top;
                }
            }
        }
        st
    }

    #[inline(always)]
    pub fn stock_remaining(&self) -> usize {
        (self.stock_len - self.stock_idx) as usize
    }

    #[inline(always)]
    pub fn stage(&self) -> usize {
        31usize.saturating_sub(self.stock_remaining())
    }

    #[inline(always)]
    pub fn top_pile(&self) -> u8 {
        self.pile_top
    }

    #[inline(always)]
    pub fn apply(&mut self, a: Action) {
        let p = self.turn as usize;
        match a {
            Action::Pass => {
                self.opp_decl_mask[p] |= 1u64 << self.pile_top;
                self.passes += 1;
                if self.passes == 2 {
                    self.phase = Phase::Forced;
                    self.turn = 1 - self.dealer;
                } else {
                    self.turn = self.dealer;
                }
            }
            Action::Take => {
                let c = self.pile_top;
                self.pile_len -= 1;
                self.pile_mask &= !(1u64 << c);
                if self.pile_len > 0 {
                    self.pile_top = self.pile[(self.pile_len - 1) as usize];
                }
                self.hands[p] |= 1u64 << c;
                self.opp_taken_mask[p] |= 1u64 << c;
                self.turns_played[p] = self.turns_played[p].saturating_add(1);
                self.taken = c as i8;
                self.phase = Phase::Disc;
            }
            Action::Stock => {
                if self.phase == Phase::Draw && self.pile_len > 0 {
                    self.opp_decl_mask[p] |= 1u64 << self.pile_top;
                }
                let c = self.stock[self.stock_idx as usize];
                self.stock_idx += 1;
                self.hands[p] |= 1u64 << c;
                self.turns_played[p] = self.turns_played[p].saturating_add(1);
                self.taken = -1;
                self.phase = Phase::Disc;
            }
            Action::Disc { c, knock } => {
                self.hands[p] &= !(1u64 << c);
                self.opp_taken_mask[p] &= !(1u64 << c);
                self.opp_disc_mask[p] |= 1u64 << c;
                self.pile[self.pile_len as usize] = c;
                self.pile_len += 1;
                self.pile_top = c;
                self.pile_mask |= 1u64 << c;
                if knock {
                    self.result = Some(settle_masks(self.hands[0], self.hands[1], self.turn));
                    self.phase = Phase::Over;
                } else if self.stock_remaining() <= 2 {
                    self.result = Some(HandResult {
                        kind: ResultKind::Void,
                        winner: 0,
                        knocker: self.turn,
                        points: 0,
                        dw: [0, 0],
                    });
                    self.phase = Phase::Over;
                } else {
                    self.turn = 1 - self.turn;
                    self.phase = Phase::Draw;
                }
            }
        }
    }
}

/// Computes optimal deadwood of a hand if a card `skip_c` is removed.
#[inline(always)]
pub fn dw_without_card(hand_mask: u64, skip_c: u8) -> u8 {
    deadwood_mask(hand_mask & !(1u64 << skip_c))
}

/// Checks legal manual layout validation (matching index.html `laidOut`).
pub fn manual_layout_dw(hand: &[u8], melds: &[Vec<u8>]) -> Option<u8> {
    let mut used = 0u64;
    let hmask = hand_to_mask(hand);
    for m in melds {
        if m.len() < 3 {
            return None;
        }
        let mut s = m.clone();
        s.sort_unstable();
        let is_set = s.iter().all(|&c| c % 13 == s[0] % 13) && s.len() <= 4;
        let is_run = s.iter().enumerate().all(|(i, &c)| c == s[0] + i as u8)
            && (s[0] / 13 == s[s.len() - 1] / 13);
        if !is_set && !is_run {
            return None;
        }
        for &c in &s {
            let b = 1u64 << c;
            if (hmask & b) == 0 || (used & b) != 0 {
                return None;
            }
            used |= b;
        }
    }
    let mut dw = 0u8;
    for &c in hand {
        if (used & (1u64 << c)) == 0 {
            dw += card_pts(c);
        }
    }
    Some(dw)
}
