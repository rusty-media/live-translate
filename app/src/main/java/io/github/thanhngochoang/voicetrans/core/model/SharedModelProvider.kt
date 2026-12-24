package io.github.thanhngochoang.voicetrans.core.model

import android.content.ContentProvider
import android.content.ContentValues
import android.database.Cursor
import android.net.Uri
import android.os.ParcelFileDescriptor
import dagger.hilt.EntryPoint
import dagger.hilt.InstallIn
import dagger.hilt.android.EntryPointAccessors
import dagger.hilt.components.SingletonComponent
import java.io.FileNotFoundException

/**
 * Hands this app's verified model files to the other apps that share models: `content://<applicationId>.sharedmodels/
 * sha256/<hex>`, read-only. The manifest guards it with the signature permission [SharedModels.PERMISSION].
 */
class SharedModelProvider : ContentProvider() {
    @EntryPoint
    @InstallIn(SingletonComponent::class)
    interface StoreEntryPoint {
        fun modelStore(): ModelStore
    }

    override fun onCreate(): Boolean = true

    override fun openFile(uri: Uri, mode: String): ParcelFileDescriptor {
        if (mode != "r") throw FileNotFoundException("Read-only")
        val segments = uri.pathSegments
        val sha256 = segments.getOrNull(1)
        if (segments.size != 2 || segments[0] != "sha256" || sha256 == null || !SharedModels.isSha256(sha256)) {
            throw FileNotFoundException("Unknown model URI")
        }
        val app = context?.applicationContext ?: throw FileNotFoundException("No context")
        val store = EntryPointAccessors.fromApplication(app, StoreEntryPoint::class.java).modelStore()
        val file = store.servable(sha256) ?: throw FileNotFoundException("No verified file for $sha256")
        return ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY)
    }

    override fun query(uri: Uri, projection: Array<out String>?, selection: String?, selectionArgs: Array<out String>?, sortOrder: String?): Cursor? = null

    override fun getType(uri: Uri): String? = null

    override fun insert(uri: Uri, values: ContentValues?): Uri? = null

    override fun delete(uri: Uri, selection: String?, selectionArgs: Array<out String>?): Int = 0

    override fun update(uri: Uri, values: ContentValues?, selection: String?, selectionArgs: Array<out String>?): Int = 0
}
