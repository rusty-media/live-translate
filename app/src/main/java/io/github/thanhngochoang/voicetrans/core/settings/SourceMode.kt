package io.github.thanhngochoang.voicetrans.core.settings

import io.github.thanhngochoang.voicetrans.feature.translate.api.SourceLang

/**
 * Source language of the video. [AUTO] detects EN/ZH per sentence and loads each translation model when first heard;
 * [EN] and [ZH] fix the language, so only that model is ever loaded (envit5 int8 ~0.3 GB file, HachimiMT int8 ~0.08 GB).
 */
enum class SourceMode(val fixed: SourceLang?) {
    AUTO(null),
    EN(SourceLang.EN),
    ZH(SourceLang.ZH),
    ;

    companion object {
        /** Initial value everywhere (stored setting default and UI placeholders). */
        val DEFAULT = ZH
    }
}
