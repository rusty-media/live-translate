package io.github.thanhngochoang.voicetrans.core.model

import java.io.ByteArrayInputStream
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.nio.file.Files
import java.security.MessageDigest
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

/** The cross-app part of [ModelStore]: shared folder, other apps' providers, symlinks (docs/shared-models.md). */
class SharedModelStoreTest {
    @get:Rule val tmp = TemporaryFolder()

    private val a = ByteArray(300_000) { (it % 251).toByte() }
    private val b = ByteArray(70_000) { (it % 13).toByte() }

    private fun sha(bytes: ByteArray) = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

    private fun entry(dest: String, bytes: ByteArray) = ModelFile(dest, "https://example.test/$dest", dest, sha(bytes), bytes.size.toLong())

    private val files = listOf(entry("asr/a.onnx", a), entry("nmt/m/b.onnx", b))
    private val content = mapOf(files[0].url to a, files[1].url to b)

    private class Downloader(private val content: Map<String, ByteArray>) : ModelDownloader {
        val calls = mutableListOf<String>()
        override fun open(url: String, offset: Long): ModelDownloader.Opened {
            calls += url
            val bytes = content[url] ?: throw IOException("HTTP 404 for $url")
            return ModelDownloader.Opened(ByteArrayInputStream(bytes, offset.toInt(), bytes.size - offset.toInt()), resumed = offset > 0)
        }
    }

    /** Each entry is one app; it serves the bytes it has for a SHA-256 (possibly wrong ones). */
    private class Peers(private val apps: List<Map<String, ByteArray>>) : PeerModelSource {
        val opened = mutableListOf<String>()
        override fun streams(sha256: String): Sequence<InputStream> = sequence {
            for (app in apps) {
                val bytes = app[sha256] ?: continue
                opened += sha256
                yield(ByteArrayInputStream(bytes))
            }
        }
    }

    private val root get() = File(tmp.root, "app/models")
    private val sharedDir get() = File(tmp.root, "SharedModels/sha256").apply { mkdirs() }

    private fun store(
        downloader: ModelDownloader,
        shared: File? = null,
        peers: PeerModelSource = PeerModelSource.NONE,
        verified: VerifiedFiles = VerifiedFiles(File(tmp.root, "app/verified.properties")),
    ) = ModelStore(
        root = root, catalog = { ModelCatalog("test", files) }, downloader = downloader, io = Dispatchers.Unconfined,
        freeBytes = { Long.MAX_VALUE },
        sharing = ModelSharing(sharedDir = { shared }, peers = peers, appId = "app.one", verified = verified),
    )

    private fun isLink(dest: String) = Files.isSymbolicLink(File(root, dest).toPath())

    @Test fun filesInTheSharedFolder_areLinkedWithoutAnyDownload() = runBlocking {
        val shared = sharedDir
        File(shared, sha(a)).writeBytes(a)
        File(shared, sha(b)).writeBytes(b)
        val downloader = Downloader(content)
        val store = store(downloader, shared)

        store.refresh()

        assertEquals(ModelState.Ready, store.state.value)
        assertTrue(isLink("asr/a.onnx") && isLink("nmt/m/b.onnx"))
        assertArrayEquals(a, store.file("asr/a.onnx").readBytes())
        assertTrue(downloader.calls.isEmpty())
    }

    @Test fun aTamperedSharedFile_isNotUsedAndGetsReplaced() = runBlocking {
        val shared = sharedDir
        File(shared, sha(a)).writeBytes(ByteArray(a.size) { 7 }) // right size, wrong bytes
        val downloader = Downloader(content)
        val store = store(downloader, shared)

        store.refresh()
        assertTrue(store.state.value is ModelState.Missing)
        assertFalse(File(shared, sha(a)).exists())

        store.download()
        assertEquals(ModelState.Ready, store.state.value)
        assertArrayEquals(a, File(shared, sha(a)).readBytes())
        assertArrayEquals(a, store.file("asr/a.onnx").readBytes())
    }

    @Test fun aSharedFileChangedAfterItWasChecked_isHashedAgain() = runBlocking {
        val shared = sharedDir
        File(shared, sha(a)).writeBytes(a)
        File(shared, sha(b)).writeBytes(b)
        val store = store(Downloader(content), shared)
        store.refresh()
        assertEquals(ModelState.Ready, store.state.value)

        val changed = File(shared, sha(a))
        changed.writeBytes(ByteArray(a.size) { 1 })
        changed.setLastModified(changed.lastModified() + 5_000)
        store.refresh()

        assertTrue(store.state.value is ModelState.Missing)
        assertFalse(isLink("asr/a.onnx"))
    }

    @Test fun withTheSharedFolder_downloadsGoThereOnceAndAreLinked() = runBlocking {
        val shared = sharedDir
        val store = store(Downloader(content), shared)

        store.download()

        assertEquals(ModelState.Ready, store.state.value)
        assertArrayEquals(a, File(shared, sha(a)).readBytes())
        assertArrayEquals(b, File(shared, sha(b)).readBytes())
        assertTrue(isLink("asr/a.onnx") && isLink("nmt/m/b.onnx"))
        assertTrue(shared.listFiles()!!.none { it.name.endsWith(".part") })
    }

    @Test fun anotherApp_isAskedBeforeTheNetwork() = runBlocking {
        val downloader = Downloader(content)
        val peers = Peers(listOf(mapOf(sha(a) to a, sha(b) to b)))
        val store = store(downloader, shared = null, peers = peers)

        store.download()

        assertEquals(ModelState.Ready, store.state.value)
        assertTrue(downloader.calls.isEmpty())
        assertFalse(isLink("asr/a.onnx")) // no shared folder: a private copy
        assertArrayEquals(b, store.file("nmt/m/b.onnx").readBytes())
    }

    @Test fun aWrongCopyFromAnotherApp_fallsThroughToTheNextAppThenTheNetwork() = runBlocking {
        val downloader = Downloader(content)
        val wrong = ByteArray(a.size) { 3 }
        val peers = Peers(listOf(mapOf(sha(a) to wrong, sha(b) to b.copyOf(10)), mapOf(sha(a) to a)))
        val store = store(downloader, shared = null, peers = peers)

        store.download()

        assertEquals(ModelState.Ready, store.state.value)
        assertArrayEquals(a, store.file("asr/a.onnx").readBytes()) // from the second app
        assertEquals(listOf(files[1].url), downloader.calls) // b: the only app had a broken copy
        assertArrayEquals(b, store.file("nmt/m/b.onnx").readBytes())
    }

    @Test fun privateCopies_moveIntoTheSharedFolderOnceItCanBeUsed() = runBlocking {
        store(Downloader(content)).download() // no shared folder yet: private copies
        assertFalse(isLink("asr/a.onnx"))

        val shared = sharedDir
        val store = store(Downloader(emptyMap()), shared)
        store.refresh()

        assertEquals(ModelState.Ready, store.state.value)
        assertTrue(isLink("asr/a.onnx") && isLink("nmt/m/b.onnx"))
        assertArrayEquals(a, File(shared, sha(a)).readBytes())
        assertArrayEquals(b, store.file("nmt/m/b.onnx").readBytes())
    }

    @Test fun servable_handsOutOnlyVerifiedFiles() = runBlocking {
        val shared = sharedDir
        File(shared, sha(a)).writeBytes(a)
        val store = store(Downloader(content), shared)
        assertNull(store.servable(sha(a))) // nothing checked yet

        store.download()

        assertEquals(File(shared, sha(a)).absoluteFile, store.servable(sha(a))) // shared, verified
        assertEquals(File(shared, sha(b)).absoluteFile, store.servable(sha(b)))
        assertNull(store.servable("0".repeat(64)))

        val privateStore = store(Downloader(content), shared = null, verified = VerifiedFiles(null))
        File(root, "asr/a.onnx").delete()
        privateStore.download()
        assertEquals(File(root, "asr/a.onnx"), privateStore.servable(sha(a))) // private copy
    }

    @Test fun anUnreadableSharedFile_countsAsAbsentAndIsLeftAlone() = runBlocking {
        val shared = sharedDir
        File(shared, sha(a)).writeBytes(a)
        File(shared, sha(b)).writeBytes(b)
        val store = store(Downloader(content), shared)
        store.refresh()
        assertEquals(ModelState.Ready, store.state.value)

        // Like another app's file without All files access: its size shows, but it cannot be opened.
        val locked = File(shared, sha(a))
        assumeTrue("needs a file system that honours permissions", locked.setReadable(false, false) && !locked.canRead())
        try {
            store.refresh()
            assertTrue(store.state.value is ModelState.Missing)
            assertTrue(locked.exists())
            assertNull(store.servable(sha(a)))
        } finally {
            locked.setReadable(true, false)
        }
    }

    @Test fun accessGrantedWhileRunning_linksTheSharedFilesOnTheNextResume() = runBlocking {
        val shared = sharedDir
        File(shared, sha(a)).writeBytes(a)
        File(shared, sha(b)).writeBytes(b)
        var access: File? = null
        val store = ModelStore(
            root = root, catalog = { ModelCatalog("test", files) }, downloader = Downloader(content), io = Dispatchers.Unconfined,
            freeBytes = { Long.MAX_VALUE },
            sharing = ModelSharing(sharedDir = { access }, peers = PeerModelSource.NONE, appId = "app.one", verified = VerifiedFiles(null)),
        )
        store.refresh()
        store.checkSharedAccess()
        assertTrue(store.state.value is ModelState.Missing)

        access = shared // the user turned on All files access in the system settings
        store.checkSharedAccess()
        store.startRefresh().join() // what checkSharedAccess started has finished; this one finds nothing new

        assertEquals(ModelState.Ready, store.state.value)
        assertTrue(isLink("asr/a.onnx") && isLink("nmt/m/b.onnx"))
    }

    @Test fun verifiedFiles_surviveARestart() {
        val f = File(tmp.root, "x.bin").apply { writeBytes(a) }
        val store = File(tmp.root, "v.properties")
        VerifiedFiles(store).mark(f, sha(a))
        assertTrue(VerifiedFiles(store).isVerified(f, sha(a)))
        assertFalse(VerifiedFiles(store).isVerified(f, sha(b)))
    }
}
