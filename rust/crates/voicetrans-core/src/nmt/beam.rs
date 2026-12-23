//! Beam search over decoder log-probabilities (port of `BeamSearch.kt`).
//!
//! Greedy when `beams <= 1`. Otherwise each step expands every active hypothesis with its top `2 * beams` tokens,
//! scores them with the Hugging Face length penalty (`sum_log_probs / gen_len ^ length_penalty`), moves those ending
//! in eos to the finished list (best `beams` kept) and keeps the best `beams` others active.

use crate::error::CoreError;

use super::meta::NmtMeta;

/// Scores the next token for each beam.
pub trait StepScorer {
    /// `beam_tokens[b]` is beam `b`'s tokens so far, starting with the decoder start token. Returns one row of raw
    /// logits (or log-probabilities) over the vocabulary per beam, in the same order.
    fn log_probs(&mut self, beam_tokens: &[Vec<i64>]) -> Result<Vec<Vec<f32>>, CoreError>;

    /// Same as [`log_probs`](Self::log_probs), but replaces the contents of `out` with the rows back to back, all
    /// equally long. The search calls this one with the same buffer on every step, so a scorer that overrides it
    /// allocates nothing per step.
    fn logits_into(
        &mut self,
        beam_tokens: &[Vec<i64>],
        out: &mut Vec<f32>,
    ) -> Result<(), CoreError> {
        let rows = self.log_probs(beam_tokens)?;
        if rows.len() != beam_tokens.len() {
            return Err(CoreError::Inference(format!(
                "scorer returned {} rows for {} beams",
                rows.len(),
                beam_tokens.len()
            )));
        }
        if rows.iter().any(|r| r.len() != rows[0].len()) {
            return Err(CoreError::Inference(
                "scorer returned rows of different lengths".into(),
            ));
        }
        out.clear();
        rows.iter().for_each(|r| out.extend_from_slice(r));
        Ok(())
    }
}

/// A finished translation.
struct Hypothesis {
    tokens: Vec<i64>,
    score: f32,
}

/// A possible next token for beam `parent`; its token list is only built if it is kept.
struct Candidate {
    parent: usize,
    token: i64,
    sum_log_probs: f32,
    score: f32,
}

/// Generates up to `max_new_tokens` tokens after `meta.decoder_start`; the result excludes the start token and ends
/// with eos when the model emitted it.
pub fn beam_search(
    scorer: &mut dyn StepScorer,
    meta: &NmtMeta,
    beams: usize,
    max_new_tokens: usize,
) -> Result<Vec<i64>, CoreError> {
    if beams <= 1 {
        return greedy_search(scorer, meta, max_new_tokens);
    }

    // `active[b]` holds the scores of the hypothesis whose tokens are `beam_tokens[b]`.
    let mut beam_tokens = vec![vec![meta.decoder_start]];
    let mut active: Vec<Candidate> = vec![Candidate {
        parent: 0,
        token: meta.decoder_start,
        sum_log_probs: 0.0,
        score: 0.0,
    }];
    let mut finished: Vec<Hypothesis> = Vec::new();
    let mut logits = Vec::new();
    let mut top = Vec::with_capacity(2 * beams + 1);

    for step in 1..=max_new_tokens {
        let vocab = score_step(scorer, &beam_tokens, &mut logits)?;
        let forced = forced_token(meta, step, max_new_tokens);
        if let Some(id) = forced {
            index(id, vocab, "forced token")?;
        }
        // The new token is number `step` after the start token.
        let penalty = (step as f64).powf(f64::from(meta.length_penalty)) as f32;

        let mut candidates = Vec::with_capacity(active.len() * 2 * beams);
        for (parent, (hyp, row)) in active
            .iter()
            .zip(logits.chunks_exact_mut(vocab))
            .enumerate()
        {
            let mut push = |token: i64, log_prob: f32| {
                let sum = hyp.sum_log_probs + log_prob;
                candidates.push(Candidate {
                    parent,
                    token,
                    sum_log_probs: sum,
                    score: if penalty > 0.0 { sum / penalty } else { sum },
                });
            };
            if let Some(id) = forced {
                push(id, 0.0);
                continue;
            }
            // Bad words still count in the normalization; they just cannot be picked.
            let norm = log_sum_exp(row);
            ban_bad_words(row, &meta.bad_words);
            top_k(row, 2 * beams, &mut top);
            for &(token, logit) in &top {
                push(token as i64, logit - norm);
            }
        }

        // Stable, like Kotlin's sortByDescending.
        candidates.sort_by(|a, b| b.score.total_cmp(&a.score));

        let mut next_active = Vec::with_capacity(beams);
        for cand in candidates {
            if cand.token == meta.eos {
                // Only a candidate that makes the list is worth a token list (ties keep the older one).
                if finished.len() < beams
                    || finished.last().is_some_and(|w| cand.score.total_cmp(&w.score).is_gt())
                {
                    finished.push(Hypothesis {
                        tokens: extend(&beam_tokens[cand.parent], cand.token),
                        score: cand.score,
                    });
                    finished.sort_by(|a, b| b.score.total_cmp(&a.score));
                    finished.truncate(beams);
                }
            } else if next_active.len() < beams {
                next_active.push(cand);
            }
        }
        if next_active.is_empty() {
            active = next_active;
            break;
        }
        beam_tokens = next_active
            .iter()
            .map(|c| extend(&beam_tokens[c.parent], c.token))
            .collect();
        active = next_active;

        if meta.early_stopping && finished.len() >= beams {
            let worst_finished = finished[finished.len() - 1].score;
            let best_active = active[0].score;
            if worst_finished >= best_active {
                break;
            }
        }
    }

    // `active` is sorted, best first.
    let best = match finished.into_iter().next() {
        Some(h) => h.tokens,
        None if active.is_empty() => return Ok(Vec::new()),
        None => beam_tokens.swap_remove(0),
    };
    Ok(best[1..].to_vec())
}

/// The next token needs no probabilities, only the largest logit, so no softmax is computed.
fn greedy_search(
    scorer: &mut dyn StepScorer,
    meta: &NmtMeta,
    max_new_tokens: usize,
) -> Result<Vec<i64>, CoreError> {
    let mut beam = vec![Vec::with_capacity(max_new_tokens.min(512) + 1)];
    beam[0].push(meta.decoder_start);
    let mut logits = Vec::new();

    for step in 1..=max_new_tokens {
        score_step(scorer, &beam, &mut logits)?;
        let next = match forced_token(meta, step, max_new_tokens) {
            Some(id) => id,
            None => {
                ban_bad_words(&mut logits, &meta.bad_words);
                argmax(&logits) as i64
            }
        };
        beam[0].push(next);
        if next == meta.eos {
            break;
        }
    }

    Ok(beam[0][1..].to_vec())
}

/// Runs one step into `logits` and returns the vocabulary size (the row length).
fn score_step(
    scorer: &mut dyn StepScorer,
    beam_tokens: &[Vec<i64>],
    logits: &mut Vec<f32>,
) -> Result<usize, CoreError> {
    scorer.logits_into(beam_tokens, logits)?;
    if logits.is_empty() || logits.len() % beam_tokens.len() != 0 {
        return Err(CoreError::Inference(format!(
            "scorer returned {} logits for {} beams",
            logits.len(),
            beam_tokens.len()
        )));
    }
    Ok(logits.len() / beam_tokens.len())
}

/// The token the model configuration dictates at this step, if any.
fn forced_token(meta: &NmtMeta, step: usize, max_new_tokens: usize) -> Option<i64> {
    match meta.forced_bos {
        Some(bos) if step == 1 => Some(bos),
        _ if step == max_new_tokens && meta.forced_eos_at_max => Some(meta.eos),
        _ => None,
    }
}

fn extend(tokens: &[i64], next: i64) -> Vec<i64> {
    let mut out = Vec::with_capacity(tokens.len() + 1);
    out.extend_from_slice(tokens);
    out.push(next);
    out
}

fn index(id: i64, vocab: usize, what: &str) -> Result<usize, CoreError> {
    usize::try_from(id)
        .ok()
        .filter(|&i| i < vocab)
        .ok_or_else(|| {
            CoreError::Inference(format!("{what} id {id} outside the vocabulary of {vocab}"))
        })
}

/// Single-token bad words only, like the Kotlin port.
fn ban_bad_words(log_probs: &mut [f32], bad_words: &[Vec<i64>]) {
    for bw in bad_words {
        if let [id] = bw.as_slice() {
            if let Some(v) = usize::try_from(*id).ok().and_then(|i| log_probs.get_mut(i)) {
                *v = f32::NEG_INFINITY;
            }
        }
    }
}

/// Index of the first largest value (0 if there is none).
fn argmax(values: &[f32]) -> usize {
    let mut best = (0, f32::NEG_INFINITY);
    for (i, &v) in values.iter().enumerate() {
        if v > best.1 {
            best = (i, v);
        }
    }
    best.0
}

/// `ln(sum(exp(logits)))`: subtracting it turns a logit into a log-probability.
fn log_sum_exp(logits: &[f32]) -> f32 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        return 0.0;
    }
    let sum: f64 = logits.iter().map(|&v| f64::from(v - max).exp()).sum();
    (f64::from(max) + sum.ln()) as f32
}

/// Replaces `top` with the `k` largest finite values and their indices: largest first, equal values by index.
/// One pass; nearly every value fails the first comparison.
fn top_k(values: &[f32], k: usize, top: &mut Vec<(usize, f32)>) {
    top.clear();
    let mut floor = f32::NEG_INFINITY;
    for (i, &v) in values.iter().enumerate() {
        if v > floor {
            let at = top.partition_point(|&(_, t)| t >= v);
            top.insert(at, (i, v));
            top.truncate(k);
            if top.len() == k {
                floor = top[k - 1].1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn top(values: &[f32], k: usize) -> Vec<usize> {
        let mut out = vec![(99, 99.0)]; // stale contents must go
        top_k(values, k, &mut out);
        assert!(out.iter().all(|&(i, v)| values[i] == v));
        out.into_iter().map(|(i, _)| i).collect()
    }

    #[test]
    fn top_k_orders_by_value_then_index_and_skips_banned() {
        let inf = f32::NEG_INFINITY;
        assert_eq!(top(&[1.0, 3.0, 2.0, 3.0, inf], 3), [1, 3, 2]);
        assert_eq!(top(&[2.0, 2.0, 2.0], 2), [0, 1]);
        assert_eq!(top(&[inf, 1.0, inf], 3), [1]);
        assert!(top(&[inf, inf], 2).is_empty());
    }

    #[test]
    fn argmax_takes_the_first_of_equals() {
        assert_eq!(argmax(&[0.0, 2.0, 2.0, -1.0]), 1);
        assert_eq!(argmax(&[f32::NEG_INFINITY; 3]), 0);
    }

    #[test]
    fn log_sum_exp_normalizes_and_survives_large_logits() {
        assert!((log_sum_exp(&[0.0, 0.0]) - 2f32.ln()).abs() < 1e-6);
        assert!((log_sum_exp(&[1000.0, 1000.0, f32::NEG_INFINITY]) - (1000.0 + 2f32.ln())).abs() < 1e-3);
        assert_eq!(log_sum_exp(&[f32::NEG_INFINITY; 2]), 0.0);
    }
}
