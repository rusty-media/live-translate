package io.github.thanhngochoang.voicetrans.core.model

import java.io.File
import java.util.Properties

/**
 * Remembers which files outside this app's private storage were hashed and matched their SHA-256, keyed by path,
 * and trusted only while their size and modification time stay the same. Any app with All files access can change
 * a file in the shared folder, so a changed file is hashed again before it is used. Kept in [file] (null: memory only).
 */
class VerifiedFiles(private val file: File?) {
    private val entries = Properties()

    init {
        file?.takeIf { it.isFile }?.let { f -> runCatching { f.inputStream().use { entries.load(it) } } }
    }

    @Synchronized
    fun isVerified(f: File, sha256: String): Boolean = entries.getProperty(f.absolutePath) == stamp(f, sha256)

    @Synchronized
    fun mark(f: File, sha256: String) {
        entries.setProperty(f.absolutePath, stamp(f, sha256))
        save()
    }

    @Synchronized
    fun forget(f: File) {
        if (entries.remove(f.absolutePath) != null) save()
    }

    private fun stamp(f: File, sha256: String) = "${f.length()}:${f.lastModified()}:$sha256"

    private fun save() {
        val target = file ?: return
        target.parentFile?.mkdirs()
        val tmp = File(target.path + ".tmp")
        runCatching {
            tmp.outputStream().use { entries.store(it, null) }
            if (!tmp.renameTo(target)) tmp.delete()
        }
    }
}
