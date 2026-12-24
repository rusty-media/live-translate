package io.github.thanhngochoang.voicetrans.core.model

import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.ParcelFileDescriptor
import java.io.InputStream

/**
 * Finds the other apps that share models ([SharedModels.ACTION], same signing key) and opens the file from each
 * one's provider. The file is read through the descriptor's stream: reopening it by path (`/proc/self/fd/<n>`)
 * would fail, because it belongs to another app.
 */
class ProviderPeerSource(private val context: Context) : PeerModelSource {
    override fun streams(sha256: String): Sequence<InputStream> = sequence {
        val pm = context.packageManager
        val self = context.packageName
        val providers = runCatching { pm.queryIntentContentProviders(Intent(SharedModels.ACTION), 0) }.getOrDefault(emptyList())
        for (info in providers) {
            val provider = info.providerInfo ?: continue
            if (provider.packageName == self) continue
            if (pm.checkSignatures(self, provider.packageName) != PackageManager.SIGNATURE_MATCH) continue
            val authority = provider.authority?.split(';')?.firstOrNull { it.endsWith(SharedModels.AUTHORITY_SUFFIX) } ?: continue
            val uri = Uri.parse("content://$authority/${SharedModels.uriPath(sha256)}")
            val pfd = runCatching { context.contentResolver.openFileDescriptor(uri, "r") }.getOrNull() ?: continue
            yield(ParcelFileDescriptor.AutoCloseInputStream(pfd))
        }
    }
}
