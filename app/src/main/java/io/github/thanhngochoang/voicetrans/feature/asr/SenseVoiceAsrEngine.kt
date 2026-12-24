package io.github.thanhngochoang.voicetrans.feature.asr

import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineSenseVoiceModelConfig
import com.k2fsa.sherpa.onnx.SileroVadModelConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import io.github.thanhngochoang.voicetrans.core.ffi.FfiNoiseFilter
import io.github.thanhngochoang.voicetrans.core.ffi.FfiProcessedAudio
import io.github.thanhngochoang.voicetrans.core.ffi.FfiSegmentEvent
import io.github.thanhngochoang.voicetrans.core.ffi.FfiSegmenter
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.FlowCollector
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn

/**
 * The shared Rust noise filter → Silero VAD → the shared Rust segmenter (`voicetrans_core::denoise` and `::segmenter`,
 * the same code the desktop app runs) → SenseVoice (sherpa-onnx offline recognizer, int8, cased and punctuated text).
 * Only the VAD hears the denoised audio; the segmenter and SenseVoice get the audio that is only high-passed at 80 Hz.
 *
 * SenseVoice has no streaming mode: while a sentence is being spoken the segmenter asks for a re-decode of its
 * newest audio every second (a [AsrEvent.Partial]); after a 0.5 s pause (or 10 s of speech) it hands over the
 * whole sentence once (the [AsrEvent.Final], the only text that gets translated).
 *
 * The models are read from [modelDir] (downloaded files, see ModelStore). Native objects are created on first use,
 * so building this class never needs the files, and they are used only on [dispatcher] (they are not thread-safe).
 */
class SenseVoiceAsrEngine(
    private val modelDir: File,
    private val config: AsrConfig = AsrConfig(),
) : AsrEngine {

    private val dispatcher = Executors.newSingleThreadExecutor { r -> Thread(r, "asr-engine") }.asCoroutineDispatcher()

    /** True once the native recognizer and VAD have been released. */
    @Volatile var isReleased = false
        private set

    private val recognizerLazy = lazy {
        OfflineRecognizer(
            config = OfflineRecognizerConfig(
                modelConfig = OfflineModelConfig(
                    senseVoice = OfflineSenseVoiceModelConfig(
                        model = File(modelDir, MODEL).path,
                        language = "",
                        useInverseTextNormalization = true,
                    ),
                    tokens = File(modelDir, TOKENS).path,
                    numThreads = config.numThreads,
                ),
            ),
        )
    }
    private val vadLazy = lazy {
        Vad(
            config = VadModelConfig(
                sileroVadModelConfig = SileroVadModelConfig(
                    model = File(modelDir, "vad/silero_vad.onnx").path,
                    threshold = config.vadThreshold,
                    // Only the speech flag is used; the segmenter decides when a pause ends a sentence.
                    minSilenceDuration = 0.1f,
                    minSpeechDuration = 0.1f,
                    maxSpeechDuration = 30f,
                ),
                sampleRate = SAMPLE_RATE,
                numThreads = 1,
            ),
        )
    }
    private val recognizer: OfflineRecognizer by recognizerLazy
    private val vad: Vad by vadLazy
    private val noiseFilterLazy = lazy { FfiNoiseFilter() }
    private val noiseFilter: FfiNoiseFilter by noiseFilterLazy

    override fun transcribe(frames: Flow<FloatArray>): Flow<AsrEvent> = flow {
        val segmenter = FfiSegmenter()
        vad.reset()
        noiseFilter.reset() // an earlier transcription may have been cancelled mid-stream
        var lastPartial = ""
        suspend fun FlowCollector<AsrEvent>.handle(event: FfiSegmentEvent) {
            when (event) {
                is FfiSegmentEvent.Partial -> {
                    val text = decode(event.pcm)
                    if (text.isNotEmpty() && text != lastPartial) {
                        lastPartial = text
                        emit(AsrEvent.Partial(text))
                    }
                }
                is FfiSegmentEvent.Final -> {
                    lastPartial = ""
                    val text = decode(event.pcm)
                    if (text.isNotEmpty()) {
                        android.util.Log.i("VT-ASR", "Final: $text [${event.startMs}..${event.endMs}ms]")
                        emit(AsrEvent.Final(text, event.startMs.toLong(), event.endMs.toLong()))
                    }
                }
            }
        }
        suspend fun FlowCollector<AsrEvent>.push(audio: FfiProcessedAudio) {
            vad.acceptWaveform(audio.forVad.toFloatArray())
            while (!vad.empty()) vad.pop() // only the detection flag is used
            segmenter.push(toPcm(audio.speech), vad.isSpeechDetected())?.let { handle(it) }
        }
        try {
            // Run the source on its own context behind an unlimited buffer so capture never waits for decoding.
            frames.flowOn(Dispatchers.Default).buffer(Channel.UNLIMITED).collect { frame ->
                push(noiseFilter.process(frame.asList()))
            }
            push(noiseFilter.flush())
            segmenter.flush()?.let { handle(it) }
        } finally {
            segmenter.close()
        }
    }.flowOn(dispatcher)

    private fun decode(pcm: ByteArray): String {
        val samples = FloatArray(pcm.size / 4)
        ByteBuffer.wrap(pcm).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(samples)
        val stream = recognizer.createStream()
        try {
            stream.acceptWaveform(samples, SAMPLE_RATE)
            recognizer.decode(stream)
            return recognizer.getResult(stream).text.trim()
        } finally {
            stream.release()
        }
    }

    override fun close() {
        // Run on the engine thread so it cannot overlap with a running transcribe().
        dispatcher.executor.execute {
            if (recognizerLazy.isInitialized()) recognizer.release()
            if (vadLazy.isInitialized()) vad.release()
            if (noiseFilterLazy.isInitialized()) noiseFilter.close()
            isReleased = true
        }
        (dispatcher.executor as java.util.concurrent.ExecutorService).shutdown()
    }

    companion object {
        /** SenseVoice files (catalog `files` group), relative to the models folder; the desktop uses the same. */
        const val MODEL = "asr-sv/model.int8.onnx"
        const val TOKENS = "asr-sv/tokens.txt"
        private const val SAMPLE_RATE = 16000

        private fun toPcm(samples: List<Float>): ByteArray {
            val bytes = ByteBuffer.allocate(samples.size * 4).order(ByteOrder.LITTLE_ENDIAN)
            samples.forEach(bytes::putFloat)
            return bytes.array()
        }
    }
}
