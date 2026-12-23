package io.github.thanhngochoang.voicetrans.feature.asr

/**
 * SenseVoice and VAD settings. Sentence cutting (pre-roll, pause length, segment cap, partial cadence) is not here:
 * it lives in the shared Rust segmenter, so Android and the desktop cut sentences the same way.
 */
data class AsrConfig(
    val numThreads: Int = 2,
    /** Silero speech probability above which a frame counts as speech (lower than the 0.5 default for music beds). */
    val vadThreshold: Float = 0.35f,
)
