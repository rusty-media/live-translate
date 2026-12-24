//! Noise suppression for 16 kHz mono speech, run before the VAD and the segmenter. It has two outputs
//! ([`ProcessedAudio`]): a high-pass filter removes DC, hum and rumble, and that is what the recognizer hears;
//! RNNoise (`nnnoiseless`, pure Rust, weights built in) then removes background noise for the VAD only, because its
//! artifacts make SenseVoice worse while the VAD needs the noise gone to tell speech from it.
//!
//! RNNoise works on 10 ms frames at 48 kHz, so each 160-sample frame is resampled by exactly 3 on the way in and
//! out. The result is mixed with a little of the high-passed original, which keeps weak consonants audible.

use std::collections::VecDeque;
use std::f32::consts::PI;

use nnnoiseless::DenoiseState;

use crate::segmenter::SAMPLE_RATE;

const HIGH_PASS_HZ: f32 = 80.0;
/// Share of the denoised signal in [`ProcessedAudio::for_vad`]; the rest is the high-passed original.
const WET: f32 = 0.88;

const RATIO: usize = 3;
const FRAME_48K: usize = DenoiseState::FRAME_SIZE;
const FRAME_16K: usize = FRAME_48K / RATIO;
/// RNNoise wants samples in the `i16` range.
const PCM_SCALE: f32 = 32768.0;

/// Resampler low-pass length. Odd, with `FIR_TAPS - 1` a multiple of `2 * RATIO`: the filter then delays by a whole
/// number of 16 kHz samples.
const FIR_TAPS: usize = 193;
const FIR_CUTOFF_HZ: f32 = 7600.0;
/// Upsampling and downsampling together delay by `FIR_TAPS - 1` samples at 48 kHz.
const FIR_DELAY: usize = (FIR_TAPS - 1) / RATIO;
/// 16 kHz samples (48 kHz for the downsampler) the filters remember from earlier frames.
const UP_HISTORY: usize = (FIR_TAPS - 1) / RATIO;
const DOWN_HISTORY: usize = FIR_TAPS - 1;

/// How far the denoised signal lags behind its frame: the resampler, and RNNoise's one-frame overlap-add. The dry
/// signal is delayed by the same amount, or the mix would sound like a comb filter.
const WET_DELAY: usize = FIR_DELAY + FRAME_16K;

/// 2nd-order Butterworth high-pass (transposed direct form II).
struct HighPass {
    b0: f32,
    b1: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl HighPass {
    fn new(cutoff_hz: f32, sample_rate: f32) -> Self {
        let w0 = 2.0 * PI * cutoff_hz / sample_rate;
        let alpha = w0.sin() * std::f32::consts::FRAC_1_SQRT_2; // sin(w0) / (2 Q), Q = 1/sqrt(2)
        let a0 = 1.0 + alpha;
        let b0 = (1.0 + w0.cos()) / 2.0 / a0;
        Self {
            b0,
            b1: -2.0 * b0,
            a1: -2.0 * w0.cos() / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn next(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b0 * x - self.a2 * y;
        y
    }
}

/// Windowed-sinc low-pass at 48 kHz with unity gain at DC (Hamming window).
fn low_pass_taps() -> [f32; FIR_TAPS] {
    let fc = FIR_CUTOFF_HZ / (SAMPLE_RATE * RATIO) as f32;
    let mut taps: [f32; FIR_TAPS] = std::array::from_fn(|i| {
        let t = i as f32 - (FIR_TAPS - 1) as f32 / 2.0;
        let sinc = if t == 0.0 { 2.0 * fc } else { (2.0 * PI * fc * t).sin() / (PI * t) };
        sinc * (0.54 - 0.46 * (2.0 * PI * i as f32 / (FIR_TAPS - 1) as f32).cos())
    });
    let sum: f32 = taps.iter().sum();
    taps.iter_mut().for_each(|t| *t /= sum);
    taps
}

/// One stretch of audio in two versions of equal length, sample-aligned with each other: a VAD verdict on a piece of
/// `for_vad` holds for the same piece of `speech`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProcessedAudio {
    /// High-passed at 80 Hz and otherwise untouched: for the segmenter and the recognizer.
    pub speech: Vec<f32>,
    /// `speech` with the background noise suppressed: for the VAD only.
    pub for_vad: Vec<f32>,
}

/// Streaming noise suppressor for one 16 kHz mono stream in `[-1.0, 1.0]`.
///
/// [`process_split`](Self::process_split) takes chunks of any size and returns as many samples as it got, both
/// outputs delayed by [`LATENCY`](Self::LATENCY); a new stream starts with that many near-silent samples.
pub struct Denoiser {
    high_pass: HighPass,
    taps: [f32; FIR_TAPS],
    rnn: Box<DenoiseState<'static>>,
    /// The end of the previous frames, then the 16 kHz frame being filled.
    up: Vec<f32>,
    /// The end of the previous frames, then the denoised 48 kHz frame.
    down: Vec<f32>,
    dry: VecDeque<f32>,
    out_speech: VecDeque<f32>,
    out_vad: VecDeque<f32>,
}

impl Default for Denoiser {
    fn default() -> Self {
        Self::new()
    }
}

impl Denoiser {
    /// Samples (24 ms) by which the output lags behind the input.
    pub const LATENCY: usize = FRAME_16K + WET_DELAY;

    pub fn new() -> Self {
        Self {
            high_pass: HighPass::new(HIGH_PASS_HZ, SAMPLE_RATE as f32),
            taps: low_pass_taps(),
            rnn: DenoiseState::new(),
            up: vec![0.0; UP_HISTORY],
            down: vec![0.0; DOWN_HISTORY + FRAME_48K],
            dry: VecDeque::from(vec![0.0; WET_DELAY]),
            // One frame ahead, so a chunk that does not complete a frame still gets its samples.
            out_speech: VecDeque::from(vec![0.0; FRAME_16K]),
            out_vad: VecDeque::from(vec![0.0; FRAME_16K]),
        }
    }

    /// Forgets the stream so far. Call it before a new session.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Processes the next chunk; each output has exactly `samples.len()` finite samples in `[-1.0, 1.0]`.
    pub fn process_split(&mut self, samples: &[f32]) -> ProcessedAudio {
        for &s in samples {
            // A NaN would stay in the filters and the network for good.
            let s = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
            let s = self.high_pass.next(s);
            self.up.push(s);
            self.dry.push_back(s);
            if self.up.len() == UP_HISTORY + FRAME_16K {
                self.process_frame();
            }
        }
        ProcessedAudio {
            speech: self.out_speech.drain(..samples.len()).collect(),
            for_vad: self.out_vad.drain(..samples.len()).collect(),
        }
    }

    /// Ends the stream: returns the last [`LATENCY`](Self::LATENCY) samples still inside, and resets.
    pub fn flush(&mut self) -> ProcessedAudio {
        let tail = self.process_split(&[0.0; Self::LATENCY]);
        self.reset();
        tail
    }

    fn process_frame(&mut self) {
        // Upsample: each output sample uses every third tap, as the zeros stuffed between inputs add nothing.
        let mut noisy = [0.0f32; FRAME_48K];
        for (i, y) in noisy.iter_mut().enumerate() {
            let newest = UP_HISTORY + i / RATIO;
            let phase = self.taps[i % RATIO..].iter().step_by(RATIO);
            let sum: f32 = phase.zip(self.up[..=newest].iter().rev()).map(|(t, x)| t * x).sum();
            *y = sum * RATIO as f32 * PCM_SCALE;
        }
        self.up.drain(..FRAME_16K);

        self.down.copy_within(FRAME_48K.., 0);
        self.rnn.process_frame(&mut self.down[DOWN_HISTORY..], &noisy);

        for i in 0..FRAME_16K {
            let newest = DOWN_HISTORY + i * RATIO;
            let window = &self.down[newest + 1 - FIR_TAPS..=newest];
            // The taps are symmetric, so the window needs no reversing.
            let wet = window.iter().zip(&self.taps).map(|(x, t)| x * t).sum::<f32>() / PCM_SCALE;
            let dry = self.dry.pop_front().unwrap_or(0.0);
            let mixed = WET * wet + (1.0 - WET) * dry;
            self.out_speech.push_back(dry.clamp(-1.0, 1.0)); // the high-pass overshoots on loud steps
            self.out_vad.push_back(if mixed.is_finite() { mixed.clamp(-1.0, 1.0) } else { 0.0 });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: usize = SAMPLE_RATE as usize;

    impl Denoiser {
        /// The denoised output alone.
        fn process(&mut self, samples: &[f32]) -> Vec<f32> {
            self.process_split(samples).for_vad
        }
    }

    fn sine(hz: f32, amplitude: f32, len: usize) -> Vec<f32> {
        (0..len).map(|i| amplitude * (2.0 * PI * hz * i as f32 / RATE as f32).sin()).collect()
    }

    /// Uniform white noise from a fixed seed (xorshift).
    fn white(amplitude: f32, len: usize) -> Vec<f32> {
        let mut state = 0x2545_F491u32;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                amplitude * (state as f32 / u32::MAX as f32 * 2.0 - 1.0)
            })
            .collect()
    }

    /// Pink noise: white noise through Paul Kellet's economy filter.
    fn pink(amplitude: f32, len: usize) -> Vec<f32> {
        let (mut b0, mut b1, mut b2) = (0.0f32, 0.0f32, 0.0f32);
        white(1.0, len)
            .into_iter()
            .map(|w| {
                b0 = 0.99765 * b0 + w * 0.099_046;
                b1 = 0.963 * b1 + w * 0.296_516_4;
                b2 = 0.57 * b2 + w * 1.052_691_3;
                amplitude * (b0 + b1 + b2 + w * 0.1848) / 4.0
            })
            .collect()
    }

    fn mix(a: &[f32], b: &[f32]) -> Vec<f32> {
        a.iter().zip(b).map(|(a, b)| a + b).collect()
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|s| s * s).sum::<f32>() / x.len() as f32).sqrt()
    }

    /// Amplitude of the `hz` component.
    fn amplitude_at(x: &[f32], hz: f32) -> f32 {
        let (mut re, mut im) = (0.0f64, 0.0f64);
        for (i, &s) in x.iter().enumerate() {
            let w = 2.0 * std::f64::consts::PI * hz as f64 * i as f64 / RATE as f64;
            re += s as f64 * w.cos();
            im += s as f64 * w.sin();
        }
        (2.0 * re.hypot(im) / x.len() as f64) as f32
    }

    /// The output from 1 s on, once the network has heard the noise.
    fn settled(input: &[f32]) -> Vec<f32> {
        Denoiser::new().process(input)[RATE..].to_vec()
    }

    #[test]
    fn high_pass_removes_dc_and_rumble_and_keeps_speech() {
        let gain = |input: &[f32]| {
            let mut hp = HighPass::new(HIGH_PASS_HZ, RATE as f32);
            let out: Vec<f32> = input.iter().map(|&s| hp.next(s)).collect();
            rms(&out[RATE..]) / rms(&input[RATE..])
        };
        assert!(gain(&vec![0.5; 2 * RATE]) < 1e-3, "DC");
        assert!(gain(&sine(40.0, 0.5, 2 * RATE)) < 0.3, "40 Hz: a 2nd-order filter gives -12 dB one octave down");
        assert!(gain(&sine(20.0, 0.5, 2 * RATE)) < 0.08, "20 Hz");
        assert!((gain(&sine(80.0, 0.5, 2 * RATE)) - 0.707).abs() < 0.01, "-3 dB at the cutoff");
        assert!(gain(&sine(200.0, 0.5, 2 * RATE)) > 0.95, "200 Hz");
        assert!((gain(&sine(1000.0, 0.5, 2 * RATE)) - 1.0).abs() < 0.01, "1 kHz");
    }

    #[test]
    fn dc_and_rumble_are_gone_from_the_output() {
        let rumble: Vec<f32> = sine(40.0, 0.3, 3 * RATE).iter().map(|s| s + 0.2).collect();
        let out = settled(&rumble);
        assert!(rms(&out) < 0.25 * rms(&rumble), "{} of {}", rms(&out), rms(&rumble));
        assert!((out.iter().sum::<f32>() / out.len() as f32).abs() < 1e-3, "DC left");
    }

    #[test]
    fn background_noise_is_attenuated() {
        for (name, noise) in [("white", white(0.05, 4 * RATE)), ("pink", pink(0.05, 4 * RATE))] {
            let ratio = rms(&settled(&noise)) / rms(&noise);
            eprintln!("{name}: {:.1} dB", 20.0 * ratio.log10());
            assert!(ratio < 0.35, "{name} noise only fell to {ratio}");
        }
    }

    #[test]
    fn a_speech_band_tone_survives_while_the_noise_around_it_falls() {
        let tone = sine(1000.0, 0.3, 4 * RATE);
        let input = mix(&tone, &white(0.05, 4 * RATE));
        let out = settled(&input);
        let kept = amplitude_at(&out, 1000.0) / 0.3;
        // What is left once the tone is taken out of the power.
        let residue = |x: &[f32]| (rms(x).powi(2) - amplitude_at(x, 1000.0).powi(2) / 2.0).max(0.0).sqrt();
        let noise = residue(&out) / residue(&input[RATE..]);
        eprintln!("tone {kept}, noise {noise}");
        assert!(kept > 0.7, "tone kept at {kept}");
        assert!(noise < 0.7, "noise only fell to {noise}");
    }

    #[test]
    fn speech_keeps_the_1_khz_band_while_for_vad_loses_the_noise() {
        for (name, noise) in [("white", white(0.05, 4 * RATE)), ("pink", pink(0.05, 4 * RATE))] {
            let out = Denoiser::new().process_split(&noise);
            let (speech, for_vad) = (rms(&out.speech[RATE..]), rms(&out.for_vad[RATE..]));
            assert!(for_vad < 0.35 * speech, "{name}: for_vad {for_vad}, speech {speech}");

            let input = mix(&sine(1000.0, 0.3, 4 * RATE), &noise);
            let speech = Denoiser::new().process_split(&input).speech;
            let kept = amplitude_at(&speech[RATE..], 1000.0) / amplitude_at(&input[RATE..], 1000.0);
            assert!((kept - 1.0).abs() < 0.01, "{name}: 1 kHz kept at {kept}");
        }
    }

    /// `speech` is exactly the high-passed input, `LATENCY` later, so it lines up with `for_vad` (whose lag
    /// `the_output_lags_by_exactly_the_latency` checks). Chunk sizes and the flush do not change that.
    #[test]
    fn speech_is_the_high_passed_input_delayed_by_the_latency() {
        let input = mix(&sine(440.0, 0.4, RATE), &white(0.1, RATE));
        let mut hp = HighPass::new(HIGH_PASS_HZ, RATE as f32);
        let mut expected = vec![0.0; Denoiser::LATENCY];
        expected.extend(input.iter().map(|&s| hp.next(s)));
        for size in [1, 512, 1600] {
            let mut denoiser = Denoiser::new();
            let mut speech = Vec::new();
            for chunk in input.chunks(size) {
                let out = denoiser.process_split(chunk);
                assert_eq!((out.speech.len(), out.for_vad.len()), (chunk.len(), chunk.len()));
                speech.extend(out.speech);
            }
            speech.extend(denoiser.flush().speech);
            assert!(speech == expected, "chunks of {size}");
        }
    }

    #[test]
    fn any_chunk_size_returns_as_many_samples_and_the_same_audio() {
        let input = mix(&sine(440.0, 0.4, RATE / 2), &white(0.1, RATE / 2));
        let whole = Denoiser::new().process(&input);
        assert_eq!(whole.len(), input.len());
        for size in [1, 159, 160, 161, 512, 1000, 1600, 7777] {
            let mut denoiser = Denoiser::new();
            let mut out = Vec::new();
            for chunk in input.chunks(size) {
                let denoised = denoiser.process(chunk);
                assert_eq!(denoised.len(), chunk.len(), "chunks of {size}");
                out.extend(denoised);
            }
            assert!(out.iter().all(|s| s.is_finite() && s.abs() <= 1.0), "chunks of {size}");
            assert!(out == whole, "chunks of {size} change the audio");
        }
        assert!(Denoiser::new().process(&[]).is_empty());
    }

    #[test]
    fn bad_and_loud_samples_stay_finite_and_in_range() {
        let mut input = sine(300.0, 3.0, RATE);
        for (i, bad) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, f32::MIN].into_iter().enumerate() {
            input[1000 * (i + 1)] = bad;
        }
        let mut denoiser = Denoiser::new();
        for x in [input, vec![0.0; RATE], sine(300.0, 0.3, RATE)] {
            let out = denoiser.process_split(&x);
            assert!(out.speech.iter().chain(&out.for_vad).all(|s| s.is_finite() && s.abs() <= 1.0));
        }
    }

    /// Wet and dry must line up, or they cancel at some frequencies: the best match of the output with the input is
    /// at `LATENCY`, for the resampled and denoised signal alone as well as for the mix.
    #[test]
    fn the_output_lags_by_exactly_the_latency() {
        // Harmonics of a gliding pitch: speech-like enough for the network to keep.
        let mut phase = 0.0f32;
        let input: Vec<f32> = (0..3 * RATE / 2)
            .map(|i| {
                let t = i as f32 / RATE as f32;
                phase += 2.0 * PI * (150.0 + 40.0 * (2.0 * PI * 1.5 * t).sin()) / RATE as f32;
                (1..=20).map(|k| (phase * k as f32).sin() / k as f32).sum::<f32>() * 0.15
            })
            .collect();
        let out = Denoiser::new().process(&input);
        // The high-pass shifts phases a little, for wet and dry alike.
        let mut hp = HighPass::new(HIGH_PASS_HZ, RATE as f32);
        let input: Vec<f32> = input.iter().map(|&s| hp.next(s)).collect();
        let match_at = |signal: &[f32], lag: usize| -> f32 {
            (RATE..3 * RATE / 2).map(|i| signal[i] * input[i - lag]).sum()
        };
        let wet: Vec<f32> = (0..out.len())
            .map(|i| out[i] - (1.0 - WET) * if i >= Denoiser::LATENCY { input[i - Denoiser::LATENCY] } else { 0.0 })
            .collect();
        for (name, signal) in [("mix", &out), ("wet", &wet)] {
            let scores: Vec<f32> = (0..800).map(|lag| match_at(signal, lag)).collect();
            let best = (0..800).max_by(|&a, &b| scores[a].total_cmp(&scores[b])).unwrap();
            assert_eq!(best, Denoiser::LATENCY, "{name}");
        }
    }

    #[test]
    fn reset_starts_over_and_flush_returns_the_tail() {
        let input = mix(&sine(440.0, 0.4, RATE), &white(0.1, RATE));
        let mut denoiser = Denoiser::new();
        let first = denoiser.process(&input);
        denoiser.reset();
        assert!(denoiser.process(&input) == first, "state survived the reset");

        let tail = denoiser.flush().for_vad;
        let padded = Denoiser::new().process(&[&input[..], &[0.0; Denoiser::LATENCY]].concat());
        assert!(tail == padded[input.len()..], "the end of the audio is lost");
        assert!(rms(&tail) > 0.01);
        assert!(denoiser.process(&input) == first, "flush must reset");
    }
}
