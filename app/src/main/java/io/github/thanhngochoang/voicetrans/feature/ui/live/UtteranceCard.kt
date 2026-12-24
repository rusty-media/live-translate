package io.github.thanhngochoang.voicetrans.feature.ui.live

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import io.github.thanhngochoang.voicetrans.R
import io.github.thanhngochoang.voicetrans.feature.session.Utterance
import io.github.thanhngochoang.voicetrans.feature.session.UtteranceKind
import io.github.thanhngochoang.voicetrans.feature.session.displayCase
import io.github.thanhngochoang.voicetrans.feature.translate.api.CjkFilter
import io.github.thanhngochoang.voicetrans.feature.translate.api.SourceLang

fun formatClock(ms: Long): String = "%d:%02d".format(ms / 60_000, ms / 1_000 % 60)

/** Local wall-clock time (HH:mm) in [zone]; the card must not show UTC. */
fun formatWallClock(epochMs: Long, zone: java.time.ZoneId = java.time.ZoneId.systemDefault()): String =
    java.time.Instant.ofEpochMilli(epochMs).atZone(zone).format(java.time.format.DateTimeFormatter.ofPattern("HH:mm"))

/** "Translating…", or "Loading the English/Chinese/Japanese model…" while that language's model loads. */
fun pendingText(lang: SourceLang, loadingModel: SourceLang?): Int = when {
    loadingModel != lang -> R.string.translating_placeholder
    else -> when (lang) {
        SourceLang.EN -> R.string.loading_model_en
        SourceLang.ZH -> R.string.loading_model_zh
        SourceLang.JA -> R.string.loading_model_ja
    }
}

@Composable
fun UtteranceCard(u: Utterance, subtitleSizeSp: Int, compact: Boolean = false, loadingModel: SourceLang? = null) {
    if (u.kind == UtteranceKind.MUSIC) {
        Text(
            stringResource(R.string.music_row, formatClock(u.endMs - u.timestampMs)),
            style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.testTag("music_row").padding(horizontal = 4.dp, vertical = 4.dp),
        )
        return
    }
    val (badge, sourceNameRes) = when (u.sourceLang) {
        SourceLang.EN -> "EN" to R.string.source_en
        SourceLang.ZH -> "ZH" to R.string.source_zh
        SourceLang.JA -> "JA" to R.string.source_ja
    }
    val sourceName = stringResource(sourceNameRes)
    val sameLanguage = u.translation != null && u.translation == u.source
    val shownSource = displayCase(u.source, u.sourceLang)
    val description = stringResource(R.string.card_desc, sourceName, shownSource, u.translation ?: "")
    Column(
        Modifier.testTag("utterance_card").fillMaxWidth().background(MaterialTheme.colorScheme.surface, RoundedCornerShape(12.dp))
            .padding(if (compact) 8.dp else 16.dp).semantics(mergeDescendants = true) { contentDescription = description },
        verticalArrangement = Arrangement.spacedBy(if (compact) 0.dp else 4.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(
                badge, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.primary,
                modifier = Modifier.background(MaterialTheme.colorScheme.background, RoundedCornerShape(6.dp)).padding(horizontal = 6.dp, vertical = 2.dp),
            )
            Text(if (u.wallClockMs > 0) formatWallClock(u.wallClockMs) else formatClock(u.timestampMs), style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            if (compact) Text(shownSource, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 1)
        }
        if (!compact) Text(shownSource, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        when {
            u.translationFailed -> Text(stringResource(R.string.translation_failed), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.error)
            sameLanguage -> Unit // source equals target: no second line
            u.translation == null -> Text(stringResource(pendingText(u.sourceLang, loadingModel)), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            else -> {
                val clean = CjkFilter.purgeCjk(u.translation)
                if (clean.any { it.isLetter() } && !CjkFilter.hasCjk(clean)) {
                    Text(
                        clean, color = MaterialTheme.colorScheme.onSurface, fontWeight = FontWeight.Medium,
                        style = MaterialTheme.typography.titleLarge.copy(fontSize = subtitleSizeSp.sp, lineHeight = (subtitleSizeSp * 1.4f).sp),
                    )
                } else {
                    Text(stringResource(R.string.translation_failed), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.error)
                }
            }
        }
    }
}
