//! Port of `BeamSearchTest.kt`: beam search against a fake scorer.

use voicetrans_core::error::CoreError;
use voicetrans_core::nmt::beam::{beam_search, StepScorer};
use voicetrans_core::nmt::NmtMeta;

struct Meta {
    eos: i64,
    pad: i64,
    decoder_start: i64,
    forced_bos: Option<i64>,
    bad_words: Vec<Vec<i64>>,
    forced_eos_at_max: bool,
    length_penalty: f32,
}

impl Default for Meta {
    fn default() -> Self {
        Meta {
            eos: 2,
            pad: 1,
            decoder_start: 2,
            forced_bos: None,
            bad_words: Vec::new(),
            forced_eos_at_max: false,
            length_penalty: 1.0,
        }
    }
}

impl Meta {
    fn build(self) -> NmtMeta {
        NmtMeta {
            model: "test".into(),
            eos: self.eos,
            pad: self.pad,
            unk: 3,
            decoder_start: self.decoder_start,
            forced_bos: self.forced_bos,
            src_lang_token: None,
            bad_words: self.bad_words,
            forced_eos_at_max: self.forced_eos_at_max,
            length_penalty: self.length_penalty,
            early_stopping: true,
            num_layers: 1,
            num_heads: 1,
            head_dim: 1,
            past_input_names: Vec::new(),
        }
    }
}

/// A scorer from a closure over one beam's tokens.
struct Fake<F: FnMut(&[i64]) -> Vec<f32>>(F);

impl<F: FnMut(&[i64]) -> Vec<f32>> StepScorer for Fake<F> {
    fn log_probs(&mut self, beam_tokens: &[Vec<i64>]) -> Result<Vec<Vec<f32>>, CoreError> {
        Ok(beam_tokens.iter().map(|t| (self.0)(t)).collect())
    }
}

#[test]
fn greedy_picks_argmax_until_eos() {
    let meta = Meta {
        eos: 2,
        decoder_start: 0,
        ..Default::default()
    }
    .build();
    // Vocab size 5: 0=start, 1=pad, 2=eos, 3=tokenA, 4=tokenB
    let mut scorer = Fake(|t: &[i64]| match t.len() {
        1 => vec![-10.0, -10.0, -10.0, 0.0, -1.0],
        2 => vec![-10.0, -10.0, -10.0, -1.0, 0.0],
        _ => vec![-10.0, -10.0, 0.0, -10.0, -10.0],
    });
    assert_eq!(
        beam_search(&mut scorer, &meta, 1, 10).unwrap(),
        vec![3, 4, 2]
    );
}

#[test]
fn beam_prefers_higher_final_score_over_greedy_prefix() {
    let meta = Meta {
        eos: 2,
        decoder_start: 0,
        ..Default::default()
    }
    .build();
    let score = |t: &[i64]| -> Vec<f32> {
        let last = *t.last().unwrap();
        match (t.len(), last) {
            (1, _) => vec![-10.0, -10.0, -10.0, 5.0, 4.0],
            (2, 3) => vec![-1.0, -1.0, -0.9, -1.0, -1.0],
            (2, 4) => vec![-10.0, -10.0, -10.0, 10.0, -10.0],
            (3, 3) => vec![-10.0, -10.0, 10.0, -10.0, -10.0],
            _ => vec![-10.0, -10.0, 0.0, -10.0, -10.0],
        }
    };
    assert_eq!(
        beam_search(&mut Fake(score), &meta, 1, 5).unwrap(),
        vec![3, 2]
    );
    assert_eq!(
        beam_search(&mut Fake(score), &meta, 2, 5).unwrap(),
        vec![4, 3, 2]
    );
}

#[test]
fn forced_bos_is_first_token() {
    let meta = Meta {
        eos: 2,
        decoder_start: 2,
        forced_bos: Some(256140),
        ..Default::default()
    }
    .build();
    let mut scorer = Fake(|_: &[i64]| {
        (0..256200)
            .map(|i| if i == 5 { 0.0 } else { -10.0 })
            .collect()
    });
    let result = beam_search(&mut scorer, &meta, 1, 1).unwrap();
    assert_eq!(result[0], 256140);
}

#[test]
fn forced_bos_is_first_token_with_beams() {
    let meta = Meta {
        eos: 2,
        decoder_start: 2,
        forced_bos: Some(256140),
        ..Default::default()
    }
    .build();
    let mut scorer = Fake(|_: &[i64]| {
        (0..256200)
            .map(|i| if i == 5 { 0.0 } else { -10.0 })
            .collect()
    });
    let result = beam_search(&mut scorer, &meta, 4, 3).unwrap();
    assert_eq!(result[0], 256140);
}

#[test]
fn bad_words_never_emitted() {
    let meta = Meta {
        eos: 0,
        pad: 65000,
        decoder_start: 65000,
        bad_words: vec![vec![65000]],
        ..Default::default()
    }
    .build();
    let logits: Vec<f32> = (0..65001)
        .map(|i| match i {
            65000 => 10.0,
            5 => 5.0,
            0 => 1.0,
            _ => -10.0,
        })
        .collect();
    let mut scorer = Fake(|_: &[i64]| logits.clone());
    let result = beam_search(&mut scorer, &meta, 1, 2).unwrap();
    assert_eq!(result[0], 5);
    let mut scorer = Fake(|_: &[i64]| logits.clone());
    let result = beam_search(&mut scorer, &meta, 4, 2).unwrap();
    assert!(!result.contains(&65000), "{result:?}");
}

#[test]
fn forced_eos_at_max_ends_with_eos() {
    let meta = Meta {
        eos: 0,
        pad: 65000,
        decoder_start: 65000,
        forced_eos_at_max: true,
        ..Default::default()
    }
    .build();
    let mut scorer = Fake(|_: &[i64]| {
        (0..65001)
            .map(|i| if i == 5 { 0.0 } else { -10.0 })
            .collect()
    });
    let result = beam_search(&mut scorer, &meta, 1, 3).unwrap();
    assert_eq!(result.len(), 3);
    assert_eq!(*result.last().unwrap(), 0);
}

#[test]
fn length_penalty_applied_as_hugging_face() {
    let high = Meta {
        eos: 2,
        decoder_start: 0,
        length_penalty: 2.0,
        ..Default::default()
    }
    .build();
    let low = Meta {
        eos: 2,
        decoder_start: 0,
        length_penalty: -2.0,
        ..Default::default()
    }
    .build();
    // Branch A: [3, eos], sumLogProbs -1.0; branch B: [4, 5, eos], sumLogProbs -1.2.
    let score = |t: &[i64]| -> Vec<f32> {
        let last = *t.last().unwrap();
        match (t.len(), last) {
            (1, _) => vec![-10.0, -10.0, -10.0, -0.5, -0.4, -10.0],
            (2, 3) => vec![-10.0, -10.0, -0.5, -10.0, -10.0, -10.0],
            (2, 4) => vec![-10.0, -10.0, -10.0, -10.0, -10.0, -0.4],
            (3, 5) => vec![-10.0, -10.0, -0.4, -10.0, -10.0, -10.0],
            _ => vec![-10.0, -10.0, 0.0, -10.0, -10.0, -10.0],
        }
    };
    assert_eq!(
        beam_search(&mut Fake(score), &high, 2, 4).unwrap(),
        vec![4, 5, 2]
    );
    assert_eq!(
        beam_search(&mut Fake(score), &low, 2, 4).unwrap(),
        vec![3, 2]
    );
}

#[test]
fn scorer_row_count_mismatch_is_an_error() {
    struct Bad;
    impl StepScorer for Bad {
        fn log_probs(&mut self, _: &[Vec<i64>]) -> Result<Vec<Vec<f32>>, CoreError> {
            Ok(Vec::new())
        }
    }
    let meta = Meta::default().build();
    assert!(matches!(
        beam_search(&mut Bad, &meta, 1, 3),
        Err(CoreError::Inference(_))
    ));
    assert!(matches!(
        beam_search(&mut Bad, &meta, 4, 3),
        Err(CoreError::Inference(_))
    ));
}

/// The search as first ported: full log-softmax per row, every candidate's token list built, full sort. The
/// optimized search must return the same tokens.
fn reference_search(
    score: &dyn Fn(&[i64]) -> Vec<f32>,
    meta: &NmtMeta,
    beams: usize,
    max_new_tokens: usize,
) -> Vec<i64> {
    let log_softmax = |logits: Vec<f32>| -> Vec<f32> {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f64 = logits.iter().map(|&v| f64::from(v - max).exp()).sum();
        let norm = (f64::from(max) + sum.ln()) as f32;
        logits.iter().map(|&v| v - norm).collect()
    };
    let mut active = vec![(vec![meta.decoder_start], 0f32, 0f32)];
    let mut finished: Vec<(Vec<i64>, f32, f32)> = Vec::new();
    for step in 1..=max_new_tokens {
        let mut candidates = Vec::new();
        for (tokens, sum, _) in &active {
            let mut lp = log_softmax(score(tokens));
            for bw in &meta.bad_words {
                lp[bw[0] as usize] = f32::NEG_INFINITY;
            }
            if step == max_new_tokens && meta.forced_eos_at_max {
                lp.fill(f32::NEG_INFINITY);
                lp[meta.eos as usize] = 0.0;
            }
            let mut order: Vec<usize> = (0..lp.len())
                .filter(|&i| lp[i] != f32::NEG_INFINITY)
                .collect();
            order.sort_by(|a, b| lp[*b].total_cmp(&lp[*a]).then(a.cmp(b)));
            for &t in order.iter().take(2 * beams) {
                let mut next = tokens.clone();
                next.push(t as i64);
                let sum = sum + lp[t];
                let penalty =
                    ((next.len() - 1) as f64).powf(f64::from(meta.length_penalty)) as f32;
                candidates.push((next, sum, sum / penalty));
            }
        }
        candidates.sort_by(|a, b| b.2.total_cmp(&a.2));
        let (ended, going): (Vec<_>, Vec<_>) = candidates
            .into_iter()
            .partition(|c| c.0.last() == Some(&meta.eos));
        finished.extend(ended);
        finished.sort_by(|a, b| b.2.total_cmp(&a.2));
        finished.truncate(beams);
        active = going.into_iter().take(beams).collect();
        if active.is_empty() || (finished.len() >= beams && finished[beams - 1].2 >= active[0].2) {
            break;
        }
    }
    let best = finished.first().or(active.first());
    best.map(|h| h.0[1..].to_vec()).unwrap_or_default()
}

/// Deterministic pseudo-random logits that depend on the whole prefix.
fn noise_logits(seed: u64, tokens: &[i64], vocab: usize) -> Vec<f32> {
    let mut h = tokens.iter().fold(seed ^ 0x9E37_79B9_7F4A_7C15, |h, &t| {
        (h ^ t as u64).wrapping_mul(0x0100_0000_01B3).rotate_left(17)
    });
    (0..vocab)
        .map(|_| {
            h ^= h << 13;
            h ^= h >> 7;
            h ^= h << 17;
            (h % 100_000) as f32 / 10_000.0
        })
        .collect()
}

#[test]
fn matches_the_reference_search() {
    for seed in 0..200u64 {
        let meta = Meta {
            eos: 2,
            decoder_start: 0,
            bad_words: vec![vec![0]],
            forced_eos_at_max: seed % 2 == 0,
            length_penalty: [1.0, 0.6, 2.0][seed as usize % 3],
            ..Default::default()
        }
        .build();
        let score = |t: &[i64]| noise_logits(seed, t, 40);
        for beams in [2, 4] {
            assert_eq!(
                beam_search(&mut Fake(score), &meta, beams, 12).unwrap(),
                reference_search(&score, &meta, beams, 12),
                "seed {seed}, {beams} beams"
            );
        }
        // One beam of the reference is not greedy (it keeps a finished list), so compare with a plain argmax.
        let mut greedy = vec![0i64];
        while greedy.len() <= 12 && greedy.last() != Some(&2) {
            let mut row = score(&greedy);
            row[0] = f32::NEG_INFINITY;
            let best = (0..row.len()).rev().max_by(|&a, &b| row[a].total_cmp(&row[b]));
            let forced = greedy.len() == 12 && meta.forced_eos_at_max;
            greedy.push(if forced { 2 } else { best.unwrap() as i64 });
        }
        assert_eq!(
            beam_search(&mut Fake(score), &meta, 1, 12).unwrap(),
            greedy[1..],
            "seed {seed}, greedy"
        );
    }
}

#[test]
fn search_reuses_one_logits_buffer_and_stops_at_eos() {
    /// Records the address and capacity of the buffer it is handed on each step.
    struct InPlace {
        seen: Vec<(*const f32, usize)>,
        eos_at: usize,
    }
    impl StepScorer for InPlace {
        fn log_probs(&mut self, _: &[Vec<i64>]) -> Result<Vec<Vec<f32>>, CoreError> {
            panic!("the search must use logits_into")
        }
        fn logits_into(
            &mut self,
            beam_tokens: &[Vec<i64>],
            out: &mut Vec<f32>,
        ) -> Result<(), CoreError> {
            if !self.seen.is_empty() {
                self.seen.push((out.as_ptr(), out.capacity()));
            }
            let best = if beam_tokens[0].len() == self.eos_at { 2 } else { 3 };
            out.clear();
            for _ in beam_tokens {
                out.extend((0..5).map(|i| if i == best { 9.0 } else { 0.0 }));
            }
            if self.seen.is_empty() {
                self.seen.push((out.as_ptr(), out.capacity()));
            }
            Ok(())
        }
    }
    let meta = Meta {
        decoder_start: 0,
        ..Default::default()
    }
    .build();
    let mut scorer = InPlace {
        seen: Vec::new(),
        eos_at: 6,
    };
    let out = beam_search(&mut scorer, &meta, 1, 64).unwrap();
    assert_eq!(out, vec![3, 3, 3, 3, 3, 2]);
    assert_eq!(scorer.seen.len(), 6, "one decoder run per token, none after eos");
    assert!(scorer.seen.iter().all(|s| *s == scorer.seen[0]), "{:?}", scorer.seen);
}

#[test]
fn rows_of_different_lengths_are_an_error() {
    let meta = Meta::default().build();
    let mut call = 0;
    let mut scorer = Fake(|_: &[i64]| {
        call += 1;
        vec![0.0; 4 + call % 2]
    });
    assert!(matches!(
        beam_search(&mut scorer, &meta, 4, 3),
        Err(CoreError::Inference(_))
    ));
}
