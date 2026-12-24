package io.github.thanhngochoang.voicetrans.core.model

import android.os.Build
import android.os.Environment
import java.io.File
import java.io.InputStream

/**
 * The cross-app model sharing contract (`docs/shared-models.md`). Other apps (same signing key) share model files
 * with this one by SHA-256, so every name here must stay exactly as it is.
 */
object SharedModels {
    /** Intent action on each app's provider, used to find the other apps. */
    const val ACTION = "io.github.thanhngochoang.action.SHARED_MODELS"

    /** Signature-level permission that guards the provider. */
    const val PERMISSION = "io.github.thanhngochoang.permission.SHARED_MODELS"

    /** The provider authority is `<applicationId>.sharedmodels`. */
    const val AUTHORITY_SUFFIX = ".sharedmodels"

    /** Shared folder, relative to the root of shared storage. Files in it are named by their SHA-256 alone. */
    const val SHARED_DIR = "SharedModels/sha256"

    private val SHA256 = Regex("[0-9a-f]{64}")

    fun isSha256(s: String) = SHA256.matches(s)

    /** Path of a file in a provider URI: `content://<authority>/sha256/<hex>`. */
    fun uriPath(sha256: String) = "sha256/$sha256"

    /** The shared folder when this app may read and write it (All files access, API 30+), else null. */
    fun storageDir(): File? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R || !Environment.isExternalStorageManager()) return null
        val dir = File(Environment.getExternalStorageDirectory(), SHARED_DIR)
        dir.mkdirs()
        return dir.takeIf { it.isDirectory && it.canWrite() }
    }

    fun hasStorageAccess(): Boolean = storageDir() != null
}

/** Other apps that can hand over a model file. Replaced by a fake in unit tests. */
fun interface PeerModelSource {
    /** One stream per app that has the file with this SHA-256, opened lazily as the sequence is walked. */
    fun streams(sha256: String): Sequence<InputStream>

    companion object {
        val NONE = PeerModelSource { emptySequence() }
    }
}

/**
 * Where model files may come from besides this app's own download: the shared folder (null when it can't be
 * used) and the other apps. [appId] keeps this app's `.part` files in the shared folder apart from other apps'.
 */
class ModelSharing(
    val sharedDir: () -> File?,
    val peers: PeerModelSource,
    val appId: String,
    val verified: VerifiedFiles,
) {
    companion object {
        val NONE = ModelSharing({ null }, PeerModelSource.NONE, "app", VerifiedFiles(null))
    }
}
