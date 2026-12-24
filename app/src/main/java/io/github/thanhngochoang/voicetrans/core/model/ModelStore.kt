package io.github.thanhngochoang.voicetrans.core.model

import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.concurrent.atomic.AtomicLong
import kotlin.coroutines.coroutineContext
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withContext

sealed interface ModelState {
    /** Not checked yet (app start). */
    data object Checking : ModelState

    /** Some files are not on the device; [bytes] is what is left to download. */
    data class Missing(val bytes: Long) : ModelState

    data class Downloading(val doneBytes: Long, val totalBytes: Long) : ModelState

    data object Ready : ModelState

    data class Failed(val reason: Reason, val bytes: Long) : ModelState

    enum class Reason { NETWORK, STORAGE, CORRUPT }
}

/**
 * The model files live in [root] (app-private storage), not in the APK. They are fetched once, on the user's request,
 * checked against the [ModelCatalog]'s SHA-256 and only then put in place. An interrupted download keeps its `.part`
 * file and continues from there next time.
 *
 * Other apps with the same models share them ([sharing], `docs/shared-models.md`): a file comes from, in order, this
 * app's own copy, the shared folder (All files access), another app's provider, then the catalog URL. With the
 * shared folder the file lives there once for every app and [root] holds a symlink to it, so the engines' paths do
 * not change; a private copy is moved there as soon as the folder can be used.
 */
class ModelStore(
    val root: File,
    catalog: () -> ModelCatalog,
    private val downloader: ModelDownloader,
    private val io: CoroutineDispatcher = Dispatchers.IO,
    private val freeBytes: (File) -> Long = { it.usableSpace },
    /** Outlives any screen, so leaving the download screen does not cancel the download. */
    private val scope: CoroutineScope = CoroutineScope(SupervisorJob() + io),
    private val parallelism: Int = DEFAULT_PARALLELISM,
    private val sharing: ModelSharing = ModelSharing.NONE,
) {
    private val catalog by lazy(catalog)
    private val mutex = Mutex()
    private val _state = MutableStateFlow<ModelState>(ModelState.Checking)
    val state: StateFlow<ModelState> = _state.asStateFlow()

    /** Absolute path of a model file. Only meaningful once [state] is [ModelState.Ready]. */
    fun file(dest: String): File = File(root, dest)

    /** [refresh] in the store's own scope (app start, and when the shared folder becomes usable). */
    fun startRefresh(): Job = scope.launch {
        try {
            refresh()
        } catch (e: IOException) {
            _state.value = ModelState.Missing(catalog.totalBytes) // storage trouble: offer the download again
        }
    }

    /** Whether the last look at the device could use the shared folder; null before the first look. */
    @Volatile private var sharedSeen: Boolean? = null

    /**
     * Called whenever the app comes to the front: All files access granted in the system settings meanwhile takes
     * effect in the running process, so the models move into (or are linked from) the shared folder right away.
     */
    fun checkSharedAccess() {
        val now = sharing.sharedDir() != null
        val before = sharedSeen
        sharedSeen = now
        if (now && before == false) startRefresh()
    }

    /** [download] in the store's own scope (the Download and Retry buttons). */
    fun startDownload(): Job = scope.launch { download() }

    /**
     * Looks at what is on the device, including the shared folder, and moves private copies into the shared folder
     * when it can be used. Does not touch the network.
     */
    suspend fun refresh() = withContext(io) {
        mutex.withLock {
            val shared = sharing.sharedDir()
            sharedSeen = shared != null
            val left = remaining(missing(shared), shared)
            _state.value = if (left == null) ModelState.Ready else ModelState.Missing(left)
            if (shared != null) shareLocalCopies(shared)
        }
    }

    /** Fetches every missing file in parallel. Ends in [ModelState.Ready] or [ModelState.Failed]; safe to call again. */
    suspend fun download() = withContext(io) {
        mutex.withLock {
            val shared = sharing.sharedDir()
            val todo = missing(shared)
            val left = remaining(todo, shared)
            if (left == null) {
                _state.value = ModelState.Ready
                return@withLock
            }
            root.mkdirs()
            if (freeBytes(shared ?: root) < left + STORAGE_MARGIN) {
                _state.value = ModelState.Failed(ModelState.Reason.STORAGE, left)
                return@withLock
            }
            val total = todo.sumOf { it.size }
            val doneBytes = AtomicLong(0L)
            val reportedBytes = AtomicLong(0L)
            _state.value = ModelState.Downloading(0, total)
            try {
                val semaphore = Semaphore(parallelism)
                // Sort by file size so small files (configs, spm, vad, tokens) finish quickly first
                val sortedTodo = todo.sortedBy { it.size }
                coroutineScope {
                    val deferreds = sortedTodo.map { f ->
                        async(io) {
                            semaphore.withPermit {
                                fetch(f, shared) { delta ->
                                    val currentDone = doneBytes.addAndGet(delta)
                                    val prev = reportedBytes.get()
                                    if (currentDone - prev >= PROGRESS_STEP && reportedBytes.compareAndSet(prev, currentDone)) {
                                        _state.value = ModelState.Downloading(currentDone.coerceIn(0, total), total)
                                    }
                                }
                            }
                        }
                    }
                    deferreds.awaitAll()
                }
                _state.value = ModelState.Ready
            } catch (e: CancellationException) {
                _state.value = ModelState.Missing(remaining(missing(shared), shared) ?: 0)
                throw e
            } catch (e: Exception) {
                val cause = generateSequence<Throwable>(e) { it.cause }
                    .firstOrNull { it is CorruptModelException || it is IOException } ?: e
                when (cause) {
                    is CorruptModelException -> _state.value = ModelState.Failed(ModelState.Reason.CORRUPT, remaining(missing(shared), shared) ?: 0)
                    is IOException -> _state.value = ModelState.Failed(ModelState.Reason.NETWORK, remaining(missing(shared), shared) ?: 0)
                    else -> throw e
                }
            }
        }
    }

    /**
     * The verified file this app can hand to another app ([SharedModelProvider]), or null. Never hashes: a private
     * file is only put in place after its check, and a shared one counts only while [VerifiedFiles] vouches for it.
     */
    fun servable(sha256: String): File? {
        val f = catalog.files.firstOrNull { it.sha256 == sha256 } ?: return null
        val local = file(f.dest)
        val path = local.toPath()
        if (!Files.isSymbolicLink(path)) return local.takeIf { it.isFile && it.length() == f.size }
        val target = linkTarget(path) ?: return null
        return target.takeIf { it.isFile && it.length() == f.size && sharing.verified.isVerified(it, f.sha256) && readable(it) }
    }

    private suspend fun missing(shared: File?): List<ModelFile> = catalog.files.filterNot { present(it, shared) }

    /** Whether [f] is usable here: a private copy, a symlink to a good shared file, or a good shared file to link to. */
    private suspend fun present(f: ModelFile, shared: File?): Boolean {
        val local = file(f.dest)
        val path = local.toPath()
        if (Files.isSymbolicLink(path)) {
            val target = linkTarget(path)
            if (target != null && sharedOk(target, f)) return true
            Files.deleteIfExists(path)
        } else if (local.isFile && local.length() == f.size) {
            return true
        }
        val candidate = shared?.let { File(it, f.sha256) } ?: return false
        if (!sharedOk(candidate, f)) return false
        link(local, candidate)
        return true
    }

    /**
     * A file outside private storage is used only after it hashed to [ModelFile.sha256]; a corrupt one is removed.
     * Without All files access another app's file still shows its size but cannot be opened: that counts as absent
     * (and is left alone), so the check always opens the file, even when [VerifiedFiles] vouches for it.
     */
    private suspend fun sharedOk(s: File, f: ModelFile): Boolean {
        if (!s.isFile || s.length() != f.size || !readable(s)) return false
        if (sharing.verified.isVerified(s, f.sha256)) return true
        val actual = try {
            sha256(s)
        } catch (e: IOException) {
            return false
        }
        if (actual == f.sha256) {
            sharing.verified.mark(s, f.sha256)
            return true
        }
        sharing.verified.forget(s)
        s.delete()
        return false
    }

    private fun readable(f: File): Boolean = try {
        f.inputStream().close()
        true
    } catch (e: IOException) {
        false
    }

    /** Moves verified private copies into the shared folder and links them, so the device keeps one copy. */
    private suspend fun shareLocalCopies(shared: File) {
        for (f in catalog.files) {
            val local = file(f.dest)
            if (Files.isSymbolicLink(local.toPath()) || !local.isFile || local.length() != f.size) continue
            val target = File(shared, f.sha256)
            try {
                if (!sharedOk(target, f)) {
                    if (freeBytes(shared) < f.size + STORAGE_MARGIN) continue
                    val part = sharedPart(shared, f)
                    copy(local, part)
                    if (sha256(part) != f.sha256 || !part.renameTo(target)) {
                        part.delete()
                        continue
                    }
                    sharing.verified.mark(target, f.sha256)
                }
                link(local, target)
            } catch (e: IOException) {
                // The private copy stays in use.
            }
        }
    }

    /** Bytes still to fetch for [todo], counting what the `.part` files already hold. Null when nothing is missing. */
    private fun remaining(todo: List<ModelFile>, shared: File?): Long? =
        if (todo.isEmpty()) null else todo.sumOf { it.size - part(it, shared).length().coerceIn(0, it.size) }

    private fun part(f: ModelFile, shared: File?) = if (shared != null) sharedPart(shared, f) else File(root, f.dest + ".part")

    /** Each app writes its own `.part` in the shared folder, so two apps fetching the same file never mix bytes. */
    private fun sharedPart(shared: File, f: ModelFile) = File(shared, "${f.sha256}.${sharing.appId}.part")

    private suspend fun fetch(f: ModelFile, shared: File?, onBytes: (Long) -> Unit) {
        val local = file(f.dest)
        local.parentFile?.mkdirs()
        val sharedTarget = shared?.let { File(it, f.sha256) }
        if (sharedTarget != null && sharedOk(sharedTarget, f)) { // another app finished it in the meantime
            link(local, sharedTarget)
            onBytes(f.size)
            return
        }
        val part = part(f, shared)
        part.parentFile?.mkdirs()
        if (!fromPeers(f, part, onBytes)) {
            fromNetwork(f, part, onBytes)
            if (sha256(part) != f.sha256) {
                part.delete()
                throw CorruptModelException(f.dest)
            }
        }
        if (sharedTarget == null) {
            Files.deleteIfExists(local.toPath())
            if (!part.renameTo(local)) throw IOException("Could not move ${part.name} into place")
            return
        }
        if (sharedOk(sharedTarget, f)) {
            part.delete() // another app put the same file there first
        } else {
            sharedTarget.delete()
            if (!part.renameTo(sharedTarget)) throw IOException("Could not move ${part.name} into the shared folder")
        }
        sharing.verified.mark(sharedTarget, f.sha256)
        link(local, sharedTarget)
    }

    /** Copies [f] from the first other app whose copy hashes right into [part]. False when none could. */
    private suspend fun fromPeers(f: ModelFile, part: File, onBytes: (Long) -> Unit): Boolean {
        for (stream in sharing.peers.streams(f.sha256)) {
            var copied = 0L
            try {
                stream.use { input ->
                    FileOutputStream(part, false).use { out ->
                        val buffer = ByteArray(BUFFER)
                        while (true) {
                            coroutineContext.ensureActive()
                            val n = input.read(buffer)
                            if (n < 0) break
                            copied += n
                            if (copied > f.size) throw CorruptModelException(f.dest)
                            out.write(buffer, 0, n)
                            onBytes(n.toLong())
                        }
                    }
                }
                if (copied == f.size && sha256(part) == f.sha256) return true
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                // Try the next app, then the network.
            }
            onBytes(-copied)
            part.delete()
        }
        return false
    }

    private suspend fun fromNetwork(f: ModelFile, part: File, onBytes: (Long) -> Unit) {
        if (part.length() > f.size) part.delete()
        var have = part.length()
        if (have >= f.size) {
            onBytes(have)
            return
        }
        val opened = downloader.open(f.url, have)
        if (!opened.resumed) have = 0
        onBytes(have)
        opened.stream.use { input ->
            FileOutputStream(part, have > 0).use { out ->
                val buffer = ByteArray(BUFFER)
                while (true) {
                    coroutineContext.ensureActive()
                    val n = input.read(buffer)
                    if (n < 0) break
                    have += n
                    if (have > f.size) {
                        part.delete()
                        throw CorruptModelException(f.dest)
                    }
                    out.write(buffer, 0, n)
                    onBytes(n.toLong())
                }
            }
        }
        if (have < f.size) throw IOException("Download of ${f.dest} ended early at $have of ${f.size} bytes")
    }

    private suspend fun copy(from: File, to: File) {
        from.inputStream().use { input ->
            FileOutputStream(to, false).use { out ->
                val buffer = ByteArray(BUFFER)
                while (true) {
                    coroutineContext.ensureActive()
                    val n = input.read(buffer)
                    if (n < 0) break
                    out.write(buffer, 0, n)
                }
            }
        }
    }

    /** Points [local] at [target] with a symlink, replacing whatever was there in one step. */
    private fun link(local: File, target: File) {
        local.parentFile?.mkdirs()
        val tmp = File(local.path + ".link").toPath()
        Files.deleteIfExists(tmp)
        Files.createSymbolicLink(tmp, target.absoluteFile.toPath())
        Files.move(tmp, local.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
    }

    private fun linkTarget(link: Path): File? = runCatching {
        val target = Files.readSymbolicLink(link)
        (if (target.isAbsolute) target else link.resolveSibling(target)).toFile()
    }.getOrNull()

    private suspend fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(BUFFER)
            while (true) {
                coroutineContext.ensureActive()
                val n = input.read(buffer)
                if (n < 0) break
                digest.update(buffer, 0, n)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    private class CorruptModelException(dest: String) : Exception("Checksum or size mismatch for $dest")

    private companion object {
        const val BUFFER = 1 shl 16
        const val PROGRESS_STEP = 1L shl 20
        const val STORAGE_MARGIN = 64L shl 20
        const val DEFAULT_PARALLELISM = 3
    }
}
