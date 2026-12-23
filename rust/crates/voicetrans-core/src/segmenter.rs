//! Turns VAD-labelled audio frames into speech segments for an offline recognizer (SenseVoice).
//!
//! An offline recognizer has no partial results of its own, so while a segment is open the segmenter asks for
//! a re-decode of its newest audio every [`SegmenterConfig::partial_every`] samples ([`SegmentEvent::Partial`]),
//! and when the speaker pauses for [`SegmenterConfig::min_silence`] (or the segment reaches
//! [`SegmenterConfig::max_segment`]) it hands over the whole segment once ([`SegmentEvent::Final`]). Only the
//! Final is translated. Android uses the same numbers with sherpa-onnx's own VAD (`SenseVoiceAsrEngine`).
//!
//! Pure logic, no model: the caller runs the VAD and the recognizer.

use std::collections::VecDeque;

pub const SAMPLE_RATE: usize = 16_000;

/// Segmentation rules, in samples at 16 kHz. The defaults come from the ASR benchmark (2026-12-24):
/// 0.5 s of silence ends a sentence (0.25 s split sentences at breaths), segments are capped at 10 s to bound
/// decode time, partials are re-decoded every 1 s from at most the last 6 s.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmenterConfig {
    /// Audio kept from before the VAD fired, so the first syllable is not cut.
    pub pre_roll: usize,
    /// Trailing silence that ends a segment.
    pub min_silence: usize,
    /// Segments with less voiced audio than this are dropped (clicks, coughs).
    pub min_speech: usize,
    /// Longest segment: a Final is forced at this length and a new segment starts.
    pub max_segment: usize,
    /// A Partial is asked for after this much new audio in the open segment.
    pub partial_every: usize,
    /// A Partial covers at most this much of the newest audio.
    pub partial_window: usize,
    /// Trailing silence kept at the end of a Final (the rest is cut).
    pub keep_trailing_silence: usize,
}

impl Default for SegmenterConfig {
    fn default() -> Self {
        SegmenterConfig {
            pre_roll: SAMPLE_RATE * 3 / 10,
            min_silence: SAMPLE_RATE / 2,
            min_speech: SAMPLE_RATE / 4,
            max_segment: SAMPLE_RATE * 10,
            partial_every: SAMPLE_RATE,
            partial_window: SAMPLE_RATE * 6,
            keep_trailing_silence: SAMPLE_RATE / 5,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum SegmentEvent {
    /// Re-decode these samples (the newest part of the open segment) and show the text as a partial.
    Partial(Vec<f32>),
    /// Decode these samples once: a finished sentence. `start`/`end` are sample positions in the stream.
    Final { samples: Vec<f32>, start: u64, end: u64 },
}

#[derive(Debug)]
pub struct Segmenter {
    cfg: SegmenterConfig,
    ring: VecDeque<f32>,
    segment: Vec<f32>,
    in_speech: bool,
    silence_run: usize,
    voiced: usize,
    since_partial: usize,
    position: u64,
    segment_start: u64,
}

impl Segmenter {
    pub fn new(cfg: SegmenterConfig) -> Self {
        Segmenter {
            cfg,
            ring: VecDeque::with_capacity(cfg.pre_roll + SAMPLE_RATE / 10),
            segment: Vec::new(),
            in_speech: false,
            silence_run: 0,
            voiced: 0,
            since_partial: 0,
            position: 0,
            segment_start: 0,
        }
    }

    /// True while a segment is open.
    pub fn in_speech(&self) -> bool {
        self.in_speech
    }

    /// Samples consumed so far.
    pub fn position(&self) -> u64 {
        self.position
    }

    /// Feeds one frame and the VAD's verdict for it. At most one event per frame; a Final wins over a Partial.
    pub fn push(&mut self, frame: &[f32], is_speech: bool) -> Option<SegmentEvent> {
        let frame_start = self.position;
        self.position += frame.len() as u64;
        if !self.in_speech {
            if !is_speech {
                self.ring.extend(frame);
                let excess = self.ring.len().saturating_sub(self.cfg.pre_roll);
                self.ring.drain(..excess);
                return None;
            }
            self.in_speech = true;
            self.segment_start = frame_start - self.ring.len() as u64;
            self.segment.clear();
            self.segment.extend(self.ring.drain(..));
            self.segment.extend_from_slice(frame);
            self.silence_run = 0;
            self.voiced = frame.len();
            self.since_partial = frame.len();
            return None;
        }

        self.segment.extend_from_slice(frame);
        self.since_partial += frame.len();
        if is_speech {
            self.silence_run = 0;
            self.voiced += frame.len();
        } else {
            self.silence_run += frame.len();
        }

        if self.silence_run >= self.cfg.min_silence {
            return self.close();
        }
        if self.segment.len() >= self.cfg.max_segment {
            // Forced cut: hand over what we have and keep listening in a fresh segment.
            let event = self.take_final();
            self.in_speech = true;
            self.segment_start = self.position;
            return event;
        }
        if self.since_partial >= self.cfg.partial_every {
            self.since_partial = 0;
            let from = self.segment.len().saturating_sub(self.cfg.partial_window);
            return Some(SegmentEvent::Partial(self.segment[from..].to_vec()));
        }
        None
    }

    /// The input ended: closes the open segment, if any.
    pub fn flush(&mut self) -> Option<SegmentEvent> {
        if self.in_speech {
            self.close()
        } else {
            None
        }
    }

    /// Drops the open segment and the pre-roll (source change, stop).
    pub fn reset(&mut self) {
        self.ring.clear();
        self.segment.clear();
        self.in_speech = false;
        self.silence_run = 0;
        self.voiced = 0;
        self.since_partial = 0;
    }

    /// Ends the segment after a pause; its trailing audio becomes the next pre-roll.
    fn close(&mut self) -> Option<SegmentEvent> {
        let tail_from = self.segment.len().saturating_sub(self.cfg.pre_roll);
        self.ring.clear();
        self.ring.extend(&self.segment[tail_from..]);
        let cut = self.silence_run.saturating_sub(self.cfg.keep_trailing_silence);
        let keep = self.segment.len().saturating_sub(cut);
        self.segment.truncate(keep);
        let event = self.take_final();
        self.in_speech = false;
        event
    }

    fn take_final(&mut self) -> Option<SegmentEvent> {
        let voiced = self.voiced;
        let samples = std::mem::take(&mut self.segment);
        let start = self.segment_start;
        self.silence_run = 0;
        self.voiced = 0;
        self.since_partial = 0;
        if voiced < self.cfg.min_speech || samples.is_empty() {
            return None;
        }
        let end = start + samples.len() as u64;
        Some(SegmentEvent::Final { samples, start, end })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const F: usize = 512;

    fn feed(s: &mut Segmenter, speech: bool, frames: usize) -> Vec<SegmentEvent> {
        (0..frames).filter_map(|_| s.push(&[if speech { 0.5 } else { 0.0 }; F], speech)).collect()
    }

    fn finals(events: &[SegmentEvent]) -> Vec<(usize, u64, u64)> {
        events
            .iter()
            .filter_map(|e| match e {
                SegmentEvent::Final { samples, start, end } => Some((samples.len(), *start, *end)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn silence_only_emits_nothing() {
        let mut s = Segmenter::new(SegmenterConfig::default());
        assert!(feed(&mut s, false, 200).is_empty());
        assert!(s.flush().is_none());
    }

    #[test]
    fn sentence_then_pause_gives_one_final_with_pre_roll() {
        let cfg = SegmenterConfig::default();
        let mut s = Segmenter::new(cfg);
        feed(&mut s, false, 20); // 10240 samples of silence, more than the pre-roll
        let mut ev = feed(&mut s, true, 47); // ~1.5 s of speech
        ev.extend(feed(&mut s, false, 20)); // ~0.64 s of silence ends it
        let f = finals(&ev);
        assert_eq!(f.len(), 1, "{ev:?}");
        let (len, start, end) = f[0];
        assert_eq!(start, (20 * F - cfg.pre_roll) as u64, "starts one pre-roll before the speech");
        // pre-roll + speech + trailing silence trimmed to keep_trailing_silence (in whole frames)
        let speech = 47 * F;
        assert!(len >= cfg.pre_roll + speech + cfg.keep_trailing_silence - F, "len {len}");
        assert!(len <= cfg.pre_roll + speech + cfg.keep_trailing_silence + F, "len {len}");
        assert_eq!(end, start + len as u64);
        assert!(!s.in_speech());
    }

    #[test]
    fn partials_every_second_and_capped_window() {
        let cfg = SegmenterConfig::default();
        let mut s = Segmenter::new(cfg);
        let ev = feed(&mut s, true, 32 * 9); // ~9.2 s of continuous speech
        let partials: Vec<usize> = ev
            .iter()
            .filter_map(|e| match e {
                SegmentEvent::Partial(p) => Some(p.len()),
                _ => None,
            })
            .collect();
        assert_eq!(partials.len(), 9, "{partials:?}");
        assert!(partials.iter().all(|&n| n <= cfg.partial_window));
        assert_eq!(*partials.last().unwrap(), cfg.partial_window);
        assert!(finals(&ev).is_empty());
    }

    #[test]
    fn long_speech_is_cut_at_max_segment_and_continues() {
        let cfg = SegmenterConfig::default();
        let mut s = Segmenter::new(cfg);
        let ev = feed(&mut s, true, 32 * 25); // ~25.6 s
        let f = finals(&ev);
        assert_eq!(f.len(), 2, "{f:?}");
        assert!(f.iter().all(|&(len, _, _)| len >= cfg.max_segment && len < cfg.max_segment + F));
        assert_eq!(f[1].1, f[0].2, "the second segment starts where the first ended");
        assert!(s.in_speech());
        let last = s.flush().expect("rest of the speech");
        assert!(matches!(last, SegmentEvent::Final { .. }));
    }

    #[test]
    fn blip_shorter_than_min_speech_is_dropped() {
        let mut s = Segmenter::new(SegmenterConfig::default());
        let mut ev = feed(&mut s, true, 3); // ~0.1 s
        ev.extend(feed(&mut s, false, 20));
        assert!(finals(&ev).is_empty(), "{ev:?}");
        assert!(!s.in_speech());
    }

    #[test]
    fn pre_roll_is_the_newest_audio_for_any_frame_size() {
        let cfg = SegmenterConfig { pre_roll: 10, min_silence: 8, min_speech: 1, ..Default::default() };
        for frame in [1usize, 3, 7, 10, 25] {
            let mut s = Segmenter::new(cfg);
            let mut n = 0u32;
            let mut next = |len: usize| -> Vec<f32> {
                (0..len).map(|_| { n += 1; n as f32 }).collect()
            };
            for _ in 0..30 {
                assert!(s.push(&next(frame), false).is_none());
            }
            s.push(&next(frame), true);
            let Some(SegmentEvent::Final { samples, start, end }) = s.flush() else { panic!("no final") };
            // Sample `k` of the stream has the value `k + 1`: the segment is one unbroken run of it.
            assert_eq!(samples.len(), 10 + frame);
            assert!(samples.iter().enumerate().all(|(i, &v)| v == (start as usize + i + 1) as f32));
            assert_eq!(end, (31 * frame) as u64);

            // The end of a closed segment is the pre-roll of the next one.
            s.push(&next(frame), true);
            let Some(SegmentEvent::Final { start: again, .. }) = s.flush() else { panic!("no final") };
            assert_eq!(again, end - 10);
        }
    }

    #[test]
    fn short_pause_does_not_split() {
        let mut s = Segmenter::new(SegmenterConfig::default());
        let mut ev = feed(&mut s, true, 20);
        ev.extend(feed(&mut s, false, 8)); // ~0.26 s breath
        ev.extend(feed(&mut s, true, 20));
        ev.extend(feed(&mut s, false, 20));
        assert_eq!(finals(&ev).len(), 1);
    }

    #[test]
    fn reset_drops_open_segment() {
        let mut s = Segmenter::new(SegmenterConfig::default());
        feed(&mut s, true, 20);
        s.reset();
        assert!(s.flush().is_none());
    }
}
