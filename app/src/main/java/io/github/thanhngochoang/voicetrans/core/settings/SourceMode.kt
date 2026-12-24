package io.github.thanhngochoang.voicetrans.core.settings

import io.github.thanhngochoang.voicetrans.feature.translate.api.SourceLang

/**
 * Source language of the video. [AUTO] detects EN/ZH/JA per sentence and loads each translation model when first heard;
 * [EN], [ZH] and [JA] fix the language, so only its models are ever loaded (envit5 int8 ~0.3 GB file, HachimiMT int8
 * ~0.08 GB; Japanese goes through English, so it loads OPUS-MT ja-en and envit5).
 */
enum class SourceMode(val fixed: SourceLang?) {
    AUTO(null),
    EN(SourceLang.EN),
    ZH(SourceLang.ZH),
    JA(SourceLang.JA),
    ;

    companion object {
        /** Initial value everywhere (stored setting default and UI placeholders). */
        val DEFAULT = ZH
    }
}
