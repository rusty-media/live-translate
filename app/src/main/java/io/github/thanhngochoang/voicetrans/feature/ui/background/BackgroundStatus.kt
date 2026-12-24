package io.github.thanhngochoang.voicetrans.feature.ui.background

import android.content.Context
import android.os.PowerManager
import android.provider.Settings
import androidx.core.app.NotificationManagerCompat
import io.github.thanhngochoang.voicetrans.core.model.SharedModels

data class BackgroundStatus(
    val notificationsGranted: Boolean,
    val batteryUnrestricted: Boolean,
    val overlayGranted: Boolean,
    /** All files access: models live once in the shared folder for all of the user's apps. */
    val sharedModels: Boolean = false,
)

fun readBackgroundStatus(context: Context): BackgroundStatus = BackgroundStatus(
    notificationsGranted = NotificationManagerCompat.from(context).areNotificationsEnabled(),
    batteryUnrestricted = (context.getSystemService(Context.POWER_SERVICE) as PowerManager).isIgnoringBatteryOptimizations(context.packageName),
    overlayGranted = Settings.canDrawOverlays(context),
    sharedModels = SharedModels.hasStorageAccess(),
)
