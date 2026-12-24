package io.github.thanhngochoang.voicetrans.feature.translate.rust

import android.util.Log
import io.github.thanhngochoang.voicetrans.feature.translate.api.EngineState
import io.github.thanhngochoang.voicetrans.feature.translate.api.LangEngineState
import io.github.thanhngochoang.voicetrans.feature.translate.api.SourceLang
import io.github.thanhngochoang.voicetrans.feature.translate.api.TranslateMode
import io.github.thanhngochoang.voicetrans.feature.translate.api.Translator
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * [Translator] over the Rust core. The Rust side owns the engines: it loads each language on first use, keeps
 * translations sequential, and releases an idle engine; this class only waits for the model files, creates the native
 * translator once (lazily, so a JVM or a session that never translates loads no native code), runs the blocking calls
 * (creation, [translate]) on [ioDispatcher] and the ones that return at once on [scope], and mirrors the per-language
 * states that Rust reports through the callback. [scope] must not run on the main thread.
 */
class RustTranslator(
    private val modelsReady: suspend () -> Unit,
    private val createNative: ((SourceLang, LangEngineState) -> Unit) -> NativeTranslator,
    private val scope: CoroutineScope,
    private val ioDispatcher: CoroutineDispatcher,
) : Translator {

    private val _state = MutableStateFlow<EngineState>(EngineState.Loading)
    override val state: StateFlow<EngineState> = _state.asStateFlow()

    private val _engineStates = MutableStateFlow<Map<SourceLang, LangEngineState>>(
        SourceLang.entries.associateWith { LangEngineState.Unloaded },
    )
    override val engineStates: StateFlow<Map<SourceLang, LangEngineState>> = _engineStates.asStateFlow()

    /** Guards [native] and [closed]. */
    private val lock = Any()
    @Volatile private var native: NativeTranslator? = null
    @Volatile private var closed = false

    init {
        scope.launch {
            try {
                modelsReady()
                _state.value = EngineState.Ready
            } catch (e: CancellationException) {
                throw e
            } catch (t: Throwable) {
                Log.e(TAG, "models never became ready", t)
                _state.value = EngineState.Failed(t.message ?: "Models unavailable")
            }
        }
    }

    override suspend fun translate(text: String, from: SourceLang, mode: TranslateMode): Result<String> = runCatching {
        awaitModels()
        withContext(ioDispatcher) { obtainNative(from).translate(text, from, mode) }
    }.onFailure { if (it is CancellationException) throw it }

    override fun preload(lang: SourceLang) {
        // Japanese also needs the English engine; Rust checks each engine itself.
        val needed = if (lang == SourceLang.JA) listOf(SourceLang.JA, SourceLang.EN) else listOf(lang)
        if (closed || needed.all { _engineStates.value[it] == LangEngineState.Ready }) return
        scope.launch {
            try {
                awaitModels()
                val n = native ?: withContext(ioDispatcher) { obtainNative(lang) }
                n.preload(lang) // returns at once: Rust loads in the background
            } catch (e: CancellationException) {
                throw e
            } catch (t: Throwable) {
                // Published as Failed (by Rust, or by obtainNative); the next sentence retries.
                Log.w(TAG, "preload $lang failed", t)
            }
        }
    }

    /** No-op before the native translator exists: nothing is loaded yet, so there is nothing to release. */
    override fun retainOnly(lang: SourceLang) = offMain("retainOnly") { it.retainOnly(lang) }

    /** No-op before the native translator exists. */
    override fun trimMemory() = offMain("trimMemory") { it.trimMemory() }

    /**
     * Runs a Rust call that returns at once on [scope], off the caller's (often the main) thread and not on
     * [ioDispatcher], where it would wait behind a running translation.
     */
    private fun offMain(what: String, call: (NativeTranslator) -> Unit) {
        val n = native ?: return
        scope.launch {
            try {
                call(n)
            } catch (e: CancellationException) {
                throw e
            } catch (t: Throwable) {
                Log.w(TAG, "$what failed", t) // closed meanwhile, or a Rust error: nothing to undo
            }
        }
    }

    /** Waits for a running translation, releases both engines and frees the Rust object. Later calls fail. */
    override fun close() {
        val n = synchronized(lock) {
            closed = true
            native.also { native = null }
        }
        n?.close()
    }

    private suspend fun awaitModels() {
        val s = state.first { it !is EngineState.Loading }
        if (s is EngineState.Failed) error(s.message)
    }

    /** Creates the native translator on first use (blocking: loads ONNX Runtime). Runs on [ioDispatcher]. */
    private fun obtainNative(lang: SourceLang): NativeTranslator = synchronized(lock) {
        check(!closed) { "Translator is closed" }
        native ?: try {
            // Capture only the state flow: Rust holds this callback until shutdown.
            val states = _engineStates
            createNative { l, s -> states.update { it + (l to s) } }.also {
                native = it
                Log.i(TAG, "native translator created")
            }
        } catch (t: Throwable) {
            Log.e(TAG, "cannot create the native translator", t)
            _engineStates.update { it + (lang to LangEngineState.Failed(t.message ?: "Native translator unavailable")) }
            throw t
        }
    }

    private companion object {
        const val TAG = "RustTranslator"
    }
}
