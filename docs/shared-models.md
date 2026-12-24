# Model files shared between apps

The user's apps (VoiceTrans, the stream player, and later ones) use the same model files. Whichever app gets a
file first, the others reuse it instead of downloading it again. This page is the contract between the apps: every
name, path and format below must stay exactly as it is, in every app.

Implementations: Android `app/src/main/java/.../core/model/` (`ModelStore`, `SharedModels`, `SharedModelProvider`,
`ProviderPeerSource`, `VerifiedFiles`), desktop `rust/crates/voicetrans-desktop/src/shared_store.rs`.

## Rules for every platform

- A file is identified by its SHA-256 (64 lowercase hex characters), never by its name. Apps share only files with
  the same SHA-256, so apps that need the same model use the same file from the VoiceTrans catalog
  (`app/src/main/assets/models/models.json`).
- Never trust another app's file: hash it before its first use. The result may be remembered in the app's private
  storage, keyed by path and valid while the size and modification time stay the same.
- Shared files are read-only. A new file is written under a temporary name, checked, then renamed into place.
- Order of lookup: (1) the app's own copy, (2) the shared folder, (3) another app's provider (Android only),
  (4) the catalog URL. When the shared folder can be written, downloads go there so the other apps can reuse them.

## Android

### Shared folder (one copy for all apps)

- `Environment.getExternalStorageDirectory()/SharedModels/sha256/<hex>` (normally
  `/storage/emulated/0/SharedModels/sha256/<hex>`), file name = the hex digest, no extension.
- Used only with All files access (`MANAGE_EXTERNAL_STORAGE`, API 30+, `Environment.isExternalStorageManager()`).
  The permission is optional; the app asks for it from Settings
  (`Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION`).
- Writing: `<hex>.<applicationId>.part`, check the SHA-256, rename to `<hex>`. If `<hex>` appeared meanwhile, delete
  the `.part`.
- The app's engines read a symlink in private storage: `filesDir/models/<dest>` →
  `/storage/emulated/0/SharedModels/sha256/<hex>`. Engine code keeps using `filesDir/models/<dest>`.
- As soon as the folder can be used, verified private copies move there and are replaced by symlinks, so the device
  keeps one copy.

What the platform does (measured on an API 35 emulator, 2026-12-25):

| Situation | Behaviour |
|---|---|
| No All files access, file created by **another** app | `isFile` is true and the size shows, but `open` fails with `EACCES`. Always open the file before counting it as present. |
| No All files access, file created by **this** app | Still readable (MediaProvider keeps the owner's access). |
| Access granted while the app runs | Works in the same process at once (no restart): check again in `Activity.onResume`. |
| Access revoked | Android kills the app; at the next start the links point at unreadable files and are dropped. |

### Provider (copy between apps, no permission from the user)

- Manifest, names unchanged:
  - `<permission android:name="io.github.thanhngochoang.permission.SHARED_MODELS" android:protectionLevel="signature"/>`
  - `<uses-permission android:name="io.github.thanhngochoang.permission.SHARED_MODELS"/>`
  - Provider: `android:authorities="${applicationId}.sharedmodels"`, `android:exported="true"`,
    `android:permission="io.github.thanhngochoang.permission.SHARED_MODELS"`, with
    `<intent-filter><action android:name="io.github.thanhngochoang.action.SHARED_MODELS"/></intent-filter>`.
  - `<queries><intent><action android:name="io.github.thanhngochoang.action.SHARED_MODELS"/></intent></queries>`.
- URI `content://<authority>/sha256/<hex>`; only `openFile(uri, "r")`, returning
  `ParcelFileDescriptor.open(file, MODE_READ_ONLY)` for a file the app has verified. Anything else (unknown digest,
  malformed path, a mode other than `"r"`) throws `FileNotFoundException`.
- Client: `queryIntentContentProviders(Intent(ACTION), 0)`, skip itself, keep apps with
  `checkSignatures(self, other) == SIGNATURE_MATCH`, open the URI, copy the stream into its own `.part`, check the
  SHA-256, rename. A missing or bad copy moves on to the next app, then to the network.
- Read the descriptor's stream. Reopening it by path (`/proc/self/fd/<n>`) fails: the file belongs to another app,
  and SELinux refuses the open (`avc: denied { open } ... app_data_file:s0:c209 ... untrusted_app:s0:c207`).
- All apps must be signed with the same key (debug builds share only with debug builds from the same machine).

## Desktop (macOS, Windows, Linux)

- Shared folder `<base>/sha256/<hex>`:
  - macOS: `~/Library/Application Support/io.github.thanhngochoang.SharedModels`
  - Windows: `%LOCALAPPDATA%\thanhngochoang\SharedModels`
  - Linux: `${XDG_DATA_HOME:-~/.local/share}/thanhngochoang-shared-models`
- Downloading: hold the OS exclusive lock on `<hex>.lock` for the whole download, write `<hex>.part` (resumable with
  HTTP Range), check the SHA-256, rename to `<hex>`, release the lock. An app that finds the lock held waits, then
  uses the finished file.
- The app's own models folder gets a hard link `<models>/<dest>` → `<base>/sha256/<hex>` (no extra space); a copy
  when the two are on different volumes. An existing verified private copy is hard-linked into the shared folder.
- Cleaning up: delete `<base>/sha256/<hex>` only when its link count is 1 (no app links to it any more).

## Testing two apps on one device

`./gradlew assembleDebug -PappIdSuffix=.peer` builds a second install (`io.github.thanhngochoang.voicetrans.peer`)
signed with the same debug key. `SharedModelPeerTest` (instrumented) checks the provider against it, and copies a
model from it in airplane mode.
