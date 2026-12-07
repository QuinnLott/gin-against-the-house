//! Tier 3 ReBeL / Regularized CFR+ Imperfect-Information Subgame Solver
//! and Deep Online Exploitative Profiler.
//!
//! Solves the zero-sum subgame between our root candidate plans and the opponent's
//! strategic response regimes anchored to our Bayesian opponent prior:
//!   - Guards against worst-case counter-exploitation (anti-trap / anti-read).
//!   - Produces game-theoretically optimal mixed strategies on strategic knife-edges
//!     so even a world-class opponent cannot predict or exploit deterministic cutoffs.
//!   - Smoothly shifts toward maximum-EV Best Response when a human displays clear
//!     exploitable leaks across the match.

use crate::cards::Rng;

pub const NUM_REGIMES: usize = 4;

#[derive(Clone, Debug)]
pub struct CfrSolution {
    /// Average CFR+ equilibrium probability distribution over root candidate plans.
    pub strategy: Vec<f64>,
    /// Opponent's regularized counter-response distribution over the 4 regimes.
    pub opp_mix: [f64; NUM_REGIMES],
    /// Equilibrium value (Match Win Probability) of the public belief state!
    pub subgame_value: f64,
    /// Index of the action sampled (or argmax in deterministic coach mode).
    pub chosen_idx: usize,
    /// Entropy of our mixed strategy (0 = pure dominant move, >0 = genuine mixed strategy!).
    pub entropy: f64,
}

/// Runs Regularized CFR+ (Regret Matching+ with KL/prior anchoring on the opponent)
/// over payoff matrix `u[plan][regime]` (shape `m × 4`) and Bayesian opponent prior `prior[4]`.
///
/// - `exploit_trust` in `[0.0, 1.0]`:
///     - Near `0.0` (unknown / world-class opponent): opponent has higher freedom to adapt
///       (pushes solution toward unexploitable Nash minimax equilibrium!).
///     - Near `1.0` (well-observed exploitable human): anchors opponent tightly to `prior`
///       (pushes solution toward pure Bayesian Best Response against their leaks!).
/// - `deterministic`: if true (used by Mistake Coach), picks argmax; if false (live play),
///   samples from the sharpened equilibrium mix ONLY when two plans are genuinely tied in CFR!
pub fn solve_subgame_cfr(
    u: &[[f64; NUM_REGIMES]],
    prior: &[f64; NUM_REGIMES],
    exploit_trust: f64,
    iterations: usize,
    deterministic: bool,
    rng: &mut Rng,
) -> CfrSolution {
    let m = u.len();
    assert!(m >= 1);
    if m == 1 {
        let v: f64 = (0..NUM_REGIMES).map(|r| prior[r] * u[0][r]).sum();
        return CfrSolution {
            strategy: vec![1.0],
            opp_mix: *prior,
            subgame_value: v,
            chosen_idx: 0,
            entropy: 0.0,
        };
    }

    // Variance-safe regularization temperature: protects against worst-case regime traps
    // without letting finite-sample regime noise override a clear EV advantage!
    let tau_opp = 0.22 + 0.18 * exploit_trust.clamp(0.0, 1.0);

    let mut reg_me = vec![0.0f64; m];
    let mut strat_sum = vec![0.0f64; m];
    let mut opp_sum = [0.0f64; NUM_REGIMES];
    let mut cur_me = vec![1.0 / m as f64; m];
    let mut cur_opp = *prior;

    let mut total_w = 0.0f64;
    for t in 1..=iterations {
        // 1. Player 1 (Us) Regret Matching+
        let pos_sum: f64 = reg_me.iter().sum();
        if pos_sum > 1e-12 {
            for i in 0..m {
                cur_me[i] = reg_me[i] / pos_sum;
            }
        } else {
            // Warm-start proportional to prior-weighted EV
            let mut best_i = 0;
            let mut best_v = f64::NEG_INFINITY;
            for i in 0..m {
                let v: f64 = (0..NUM_REGIMES).map(|r| prior[r] * u[i][r]).sum();
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            cur_me.fill(0.0);
            cur_me[best_i] = 1.0;
        }

        // 2. Player 2 (Opponent) KL-regularized best response minimizing our equity:
        //    opp[r] ∝ prior[r] * exp(-E_me[U[:, r]] / tau_opp)
        let mut opp_ev = [0.0f64; NUM_REGIMES];
        let mut min_ev = f64::INFINITY;
        for r in 0..NUM_REGIMES {
            let mut s = 0.0;
            for i in 0..m {
                s += cur_me[i] * u[i][r];
            }
            opp_ev[r] = s;
            if s < min_ev {
                min_ev = s;
            }
        }
        let mut z = 0.0;
        for r in 0..NUM_REGIMES {
            let w = prior[r] * (-(opp_ev[r] - min_ev) / tau_opp).exp();
            cur_opp[r] = w;
            z += w;
        }
        if z > 1e-12 {
            for r in 0..NUM_REGIMES {
                cur_opp[r] /= z;
            }
        } else {
            cur_opp = *prior;
        }

        // 3. Compute immediate action values against cur_opp & update CFR+ regrets (clamped >= 0)
        let mut action_v = vec![0.0f64; m];
        let mut node_v = 0.0;
        for i in 0..m {
            let mut s = 0.0;
            for r in 0..NUM_REGIMES {
                s += cur_opp[r] * u[i][r];
            }
            action_v[i] = s;
            node_v += cur_me[i] * s;
        }
        for i in 0..m {
            reg_me[i] = (reg_me[i] + (action_v[i] - node_v)).max(0.0);
        }

        // Linear CFR+ averaging (weights later iterations heavier -> faster convergence!)
        let wt = t as f64;
        total_w += wt;
        for i in 0..m {
            strat_sum[i] += wt * cur_me[i];
        }
        for r in 0..NUM_REGIMES {
            opp_sum[r] += wt * cur_opp[r];
        }
    }

    let mut strategy = vec![0.0f64; m];
    for i in 0..m {
        strategy[i] = strat_sum[i] / total_w.max(1e-12);
    }
    let mut opp_mix = [0.0f64; NUM_REGIMES];
    for r in 0..NUM_REGIMES {
        opp_mix[r] = opp_sum[r] / total_w.max(1e-12);
    }

    // Equilibrium value under average strategies
    let mut subgame_value = 0.0;
    for i in 0..m {
        for r in 0..NUM_REGIMES {
            subgame_value += strategy[i] * opp_mix[r] * u[i][r];
        }
    }

    // Shannon entropy (in bits) of our equilibrium mix
    let mut entropy = 0.0;
    for &p in &strategy {
        if p > 1e-9 {
            entropy -= p * p.log2();
        }
    }

    // Choose action:
    // - If one move holds >= 78% of CFR+ weight (clear best move) or deterministic mode: pick argmax!
    // - If CFR+ genuinely mixes between 2+ near-equal equilibrium options: sample cleanly (dropping <10% dust)!
    let mut best_idx = 0usize;
    let mut best_p = -1.0f64;
    for (i, &p) in strategy.iter().enumerate() {
        if p > best_p {
            best_p = p;
            best_idx = i;
        }
    }

    let chosen_idx = if deterministic || best_p >= 0.58 {
        best_idx
    } else {
        // Only mix among actions whose prior-weighted EV is genuinely a statistical dead heat (<= 0.25% win prob)!
        let mut prior_evs = vec![0.0f64; m];
        let mut max_prior_ev = f64::NEG_INFINITY;
        for i in 0..m {
            let v: f64 = (0..NUM_REGIMES).map(|r| prior[r] * u[i][r]).sum();
            prior_evs[i] = v;
            if v > max_prior_ev {
                max_prior_ev = v;
            }
        }
        let mut keep_sum = 0.0;
        for (i, &p) in strategy.iter().enumerate() {
            if p >= 0.20 && (max_prior_ev - prior_evs[i]) <= 0.0025 {
                keep_sum += p;
            }
        }
        if keep_sum <= 1e-9 {
            best_idx
        } else {
            let mut r = rng.next_f64() * keep_sum;
            let mut pick = best_idx;
            for (i, &p) in strategy.iter().enumerate() {
                if p >= 0.20 && (max_prior_ev - prior_evs[i]) <= 0.0025 {
                    r -= p;
                    if r <= 0.0 {
                        pick = i;
                        break;
                    }
                }
            }
            pick
        }
    };

    CfrSolution {
        strategy,
        opp_mix,
        subgame_value,
        chosen_idx,
        entropy,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cfr_finds_dominant_and_mixed_equilibria() {
        let mut rng = Rng::from_seed(42);
        let prior = [0.46, 0.18, 0.22, 0.14];

        // Strictly dominant action 1
        let u_dom = [
            [0.48, 0.49, 0.47, 0.48],
            [0.56, 0.57, 0.55, 0.58],
        ];
        let sol = solve_subgame_cfr(&u_dom, &prior, 0.2, 40, false, &mut rng);
        assert_eq!(sol.chosen_idx, 1);
        assert!(sol.strategy[1] > 0.95);

        // Tradeoff matrix: Action 0 beats GinHunter/Aggressive, loses to Defensive; Action 1 opposite
        let u_mix = [
            [0.52, 0.72, 0.74, 0.05],
            [0.52, 0.18, 0.16, 0.92],
        ];
        let sol2 = solve_subgame_cfr(&u_mix, &prior, 0.0, 80, true, &mut rng);
        assert!(sol2.strategy[0] > 0.08 && sol2.strategy[1] > 0.08, "should mix: {:?}", sol2.strategy);
        assert!(sol2.entropy > 0.20);
    }
}
