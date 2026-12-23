package io.github.thanhngochoang.voicetrans

import android.content.res.AssetManager
import androidx.test.platform.app.InstrumentationRegistry
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineSenseVoiceModelConfig
import io.github.thanhngochoang.voicetrans.feature.asr.SenseVoiceAsrEngine
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.assertTrue
import org.junit.Test

class SherpaSmokeTest {

    private val testAssets: AssetManager
        get() = InstrumentationRegistry.getInstrumentation().context.assets

    private fun newRecognizer(): OfflineRecognizer {
        val dir = TestModels.dir()
        val config = OfflineRecognizerConfig(
            modelConfig = OfflineModelConfig(
                senseVoice = OfflineSenseVoiceModelConfig(
                    model = java.io.File(dir, SenseVoiceAsrEngine.MODEL).path,
                    language = "",
                    useInverseTextNormalization = true,
                ),
                tokens = java.io.File(dir, SenseVoiceAsrEngine.TOKENS).path,
                numThreads = 2,
            ),
        )
        return OfflineRecognizer(config = config)
    }

    /** Reads a 16 kHz mono PCM16 WAV (44-byte header assumed to be standard; data chunk searched) as floats. */
    private fun readWav(name: String): FloatArray {
        val bytes = testAssets.open("wav/$name").use { it.readBytes() }
        var pos = 12
        while (pos + 8 <= bytes.size) {
            val id = String(bytes, pos, 4, Charsets.US_ASCII)
            val size = ByteBuffer.wrap(bytes, pos + 4, 4).order(ByteOrder.LITTLE_ENDIAN).int
            if (id == "data") {
                val n = minOf(size, bytes.size - pos - 8) / 2
                val sb = ByteBuffer.wrap(bytes, pos + 8, n * 2).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
                return FloatArray(n) { sb.get(it) / 32768f }
            }
            pos += 8 + size
        }
        error("no data chunk in $name")
    }

    private fun decode(wav: String): String {
        val recognizer = newRecognizer()
        try {
            val stream = recognizer.createStream()
            try {
                stream.acceptWaveform(readWav(wav), 16000)
                recognizer.decode(stream)
                return recognizer.getResult(stream).text
            } finally {
                stream.release()
            }
        } finally {
            recognizer.release()
        }
    }

    @Test
    fun decodesEnglishWav() {
        val text = decode("en_good_morning.wav")
        assertTrue("got: '$text'", text.lowercase().contains("morning"))
    }

    @Test
    fun decodesChineseWav() {
        val text = decode("zh_zaoshanghao.wav")
        assertTrue("got: '$text'", text.contains("早上好"))
    }
}
