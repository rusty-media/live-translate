package io.github.thanhngochoang.voicetrans.core.model

import android.content.Intent
import android.net.Uri
import android.os.ParcelFileDescriptor
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.security.MessageDigest
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assume.assumeTrue
import org.junit.Test

/**
 * Model sharing between two installed apps (docs/shared-models.md). Needs a second install with the models, e.g.
 * `./gradlew assembleDebug -PappIdSuffix=.peer`; skipped when there is none. Run [peerCopy_needsNoNetwork] in
 * airplane mode to show the copy needs no network.
 */
class SharedModelPeerTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext
    private val catalog by lazy {
        ModelCatalog.parse(context.assets.open(ModelModule.CATALOG_ASSET).bufferedReader().use { it.readText() })
    }

    private fun peerAuthority(): String? = context.packageManager
        .queryIntentContentProviders(Intent(SharedModels.ACTION), 0)
        .mapNotNull { it.providerInfo }
        .firstOrNull { it.packageName != context.packageName }
        ?.authority

    private fun sha(bytes: ByteArray) = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

    @Test fun peerProvider_servesAVerifiedFileThroughItsDescriptor() {
        val authority = peerAuthority()
        assumeTrue("no second app that shares models is installed", authority != null)
        val f = catalog.files.minBy { it.size }
        val pfd = context.contentResolver.openFileDescriptor(Uri.parse("content://$authority/${SharedModels.uriPath(f.sha256)}"), "r")!!

        // Reopening the other app's file by path: expected to be refused (DAC/SELinux). Logged, not asserted.
        val byPath = runCatching { File("/proc/self/fd/${pfd.fd}").readBytes() }
        Log.i(TAG, "VT-SHARE reopen via /proc/self/fd: ${byPath.fold({ "allowed (${it.size} bytes)" }, { "refused: $it" })}")

        val bytes = ParcelFileDescriptor.AutoCloseInputStream(pfd).use { it.readBytes() }
        assertEquals(f.sha256, sha(bytes))
    }

    @Test fun peerProvider_refusesWritesAndUnknownFiles() {
        val authority = peerAuthority()
        assumeTrue("no second app that shares models is installed", authority != null)
        val f = catalog.files.minBy { it.size }
        val resolver = context.contentResolver
        val write = runCatching { resolver.openFileDescriptor(Uri.parse("content://$authority/${SharedModels.uriPath(f.sha256)}"), "w") }
        val unknown = runCatching { resolver.openFileDescriptor(Uri.parse("content://$authority/sha256/${"0".repeat(64)}"), "r") }
        val traversal = runCatching { resolver.openFileDescriptor(Uri.parse("content://$authority/sha256/..%2F..%2Fshared_prefs"), "r") }
        assert(write.isFailure) { "write mode must be refused" }
        assert(unknown.isFailure) { "an unknown SHA-256 must be refused" }
        assert(traversal.isFailure) { "a malformed path must be refused" }
    }

    @Test fun peerCopy_needsNoNetwork() = runBlocking {
        assumeTrue("no second app that shares models is installed", peerAuthority() != null)
        val store = ModelModule.modelStore(context)
        // A mid-sized file: removed here, then fetched again. With no shared folder it must come from the other app.
        val f = catalog.files.first { it.dest == "nmt/hachimi-zh-vi/encoder_model.onnx" }
        assumeTrue("needs a private copy (no All files access)", SharedModels.storageDir() == null)
        store.file(f.dest).delete()
        val t0 = System.currentTimeMillis()
        store.download()
        Log.i(TAG, "VT-SHARE peer copy of ${f.size} bytes in ${System.currentTimeMillis() - t0} ms, state ${store.state.value}")
        assertEquals(ModelState.Ready, store.state.value)
        assertEquals(f.size, store.file(f.dest).length())
    }

    private companion object {
        const val TAG = "SharedModelPeerTest"
    }
}
