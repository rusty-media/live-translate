package io.github.thanhngochoang.voicetrans.feature.translate.api

enum class SourceLang {
    EN,
    ZH,
    /** Translated through English: it uses its own ja-en model and the [EN] one. */
    JA,
}
