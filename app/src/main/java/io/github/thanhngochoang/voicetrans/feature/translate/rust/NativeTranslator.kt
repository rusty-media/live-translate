package io.github.thanhngochoang.voicetrans.feature.translate.rust

import io.github.thanhngochoang.voicetrans.core.ffi.EngineStateListener
import io.github.thanhngochoang.voicetrans.core.ffi.FfiException
import io.github.thanhngochoang.voicetrans.core.ffi.FfiLangState
import io.github.thanhngochoang.voicetrans.core.ffi.FfiSourceLang
import io.github.thanhngochoang.voicetrans.core.ffi.FfiTranslateMode
import io.github.thanhngochoang.voicetrans.core.ffi.FfiTranslator
import io.github.thanhngochoang.voicetrans.core.ffi.initRuntime
import io.github.thanhngochoang.voicetrans.feature.translate.api.LangEngineState
import io.github.thanhngochoang.voicetrans.feature.translate.api.SourceLang
import io.github.thanhngochoang.voicetrans.feature.translate.api.TranslateMode
import java.io.Closeable
import java.io.File

/**
 * The blocking translator behind [RustTranslator]: the Rust core in the app, a fake in JVM tests (which must never load
 * JNA or `libvoicetrans_ffi.so`). Every call may block; [translate] throws on failure.
 */
interface NativeTranslator : Closeable {
    fun translate(text: String, from: SourceLang, mode: TranslateMode): String
    fun preload(lang: SourceLang)
    fun retainOnly(lang: SourceLang)
    fun trimMemory()
}

/**
 * [NativeTranslator] over the UniFFI bindings of `rust/crates/voicetrans-ffi`. Loads ONNX Runtime from [ortLib] first
 * ([initRuntime] returns at once when it already ran), then creates the Rust translator for [modelsDir], which loads
 * nothing until a language is used. [onState] runs on a Rust thread: keep it cheap.
 */
class FfiNativeTranslator(
    modelsDir: File,
    ortLib: File,
    onState: (SourceLang, LangEngineState) -> Unit,
) : NativeTranslator {

    private val ffi: FfiTranslator = mapErrors {
        initRuntime(ortLib.path)
        FfiTranslator(
            modelsDir.path,
            IDLE_UNLOAD_MS,
            object : EngineStateListener {
                override fun onState(lang: FfiSourceLang, state: FfiLangState) = onState(lang.toApi(), state.toApi())
            },
        )
    }

    override fun translate(text: String, from: SourceLang, mode: TranslateMode): String =
        mapErrors { ffi.translate(text, from.toFfi(), mode.toFfi()) }

    override fun preload(lang: SourceLang) = mapErrors { ffi.preload(lang.toFfi()) }

    override fun retainOnly(lang: SourceLang) = mapErrors { ffi.retainOnly(lang.toFfi()) }

    override fun trimMemory() = mapErrors { ffi.trimMemory() }

    /** Waits for a running translation, releases both engines (Rust `shutdown`), then frees the Rust object. */
    override fun close() {
        try {
            mapErrors { ffi.shutdown() }
        } finally {
            ffi.close()
        }
    }

    companion object {
        /** Global Constraints: an engine is released after 120 s without use. */
        val IDLE_UNLOAD_MS: ULong = 120_000uL

        /**
         * The ONNX Runtime library to pass as `ortLib`: `<nativeLibraryDir>/libonnxruntime.so` when the installer
         * extracted it, otherwise its bare soname. AGP keeps native libraries uncompressed inside the APK and the
         * installer does not extract them (minSdk >= 23, no legacy packaging), so the file usually does not exist; the
         * soname then makes Rust's `dlopen` resolve it from the APK in the app's linker namespace, where
         * [System.loadLibrary] has just loaded it. Device only (loads native code).
         */
        fun ortLibrary(nativeLibraryDir: String): File {
            val extracted = File(nativeLibraryDir, ORT_SONAME)
            if (extracted.isFile) return extracted
            System.loadLibrary("onnxruntime")
            return File(ORT_SONAME)
        }

        private const val ORT_SONAME = "libonnxruntime.so"

        internal fun SourceLang.toFfi(): FfiSourceLang = when (this) {
            SourceLang.EN -> FfiSourceLang.EN
            SourceLang.ZH -> FfiSourceLang.ZH
            SourceLang.JA -> FfiSourceLang.JA
        }

        internal fun FfiSourceLang.toApi(): SourceLang = when (this) {
            FfiSourceLang.EN -> SourceLang.EN
            FfiSourceLang.ZH -> SourceLang.ZH
            FfiSourceLang.JA -> SourceLang.JA
        }

        internal fun TranslateMode.toFfi(): FfiTranslateMode = when (this) {
            TranslateMode.FINAL -> FfiTranslateMode.FINAL
            TranslateMode.DRAFT -> FfiTranslateMode.DRAFT
        }

        internal fun FfiLangState.toApi(): LangEngineState = when (this) {
            FfiLangState.Unloaded -> LangEngineState.Unloaded
            FfiLangState.Loading -> LangEngineState.Loading
            FfiLangState.Ready -> LangEngineState.Ready
            is FfiLangState.Failed -> LangEngineState.Failed(message)
        }

        /**
         * Rethrows a Rust error as an [IllegalStateException] (the type the Kotlin engines threw) that keeps the
         * [FfiException] as its cause; its message is the Rust `Display` text, which already names the kind
         * ("model files: …", "runtime: …", "inference: …", "closed", "internal: …").
         */
        private inline fun <T> mapErrors(block: () -> T): T = try {
            block()
        } catch (e: FfiException) {
            throw IllegalStateException(e.message ?: kindOf(e), e)
        }

        private fun kindOf(e: FfiException): String = when (e) {
            is FfiException.ModelFiles -> "model files"
            is FfiException.Runtime -> "runtime"
            is FfiException.Inference -> "inference"
            is FfiException.Closed -> "closed"
            is FfiException.Internal -> "internal"
        }
    }
}
