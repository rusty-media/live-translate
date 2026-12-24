//! Model files shared with the user's other apps on this computer (`docs/shared-models.md`). Each file lives once
//! in `<base>/sha256/<hex>`, named by its SHA-256; every app keeps a hard link to it in its own models folder, so
//! the engines' paths do not change and the file costs no extra space. The first app to need a file downloads it
//! under `<hex>.lock` into `<hex>.part`, checks it and renames it; the others wait for the lock and reuse it.
//! The names and paths are a contract with the other apps: keep them.

use std::ffi::OsString;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

/// `<base>` of the shared folder: one per user, the same for every app.
pub fn base_dir() -> Option<PathBuf> {
    let local = directories::BaseDirs::new()?.data_local_dir().to_path_buf();
    #[cfg(target_os = "macos")]
    let base = local.join("io.github.thanhngochoang.SharedModels");
    #[cfg(target_os = "windows")]
    let base = local.join("thanhngochoang").join("SharedModels");
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let base = local.join("thanhngochoang-shared-models");
    Some(base)
}

/// `<base>/sha256`, created if needed; `None` when it can't be (the app then keeps private copies).
pub fn shared_dir() -> Option<PathBuf> {
    let dir = base_dir()?.join("sha256");
    fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

/// Puts the file with this SHA-256 at `dest`: linked from the shared folder when it is there and `verify` passes,
/// otherwise fetched into the shared folder first. `fetch` fills the `.part` path it is given (and may resume it).
pub fn place(
    dest: &Path,
    sha256: &str,
    shared: &Path,
    verify: &dyn Fn(&Path) -> bool,
    fetch: &mut dyn FnMut(&Path) -> Result<(), String>,
) -> Result<(), String> {
    let target = shared.join(sha256);
    if !(target.is_file() && verify(&target)) {
        let _lock = lock(shared, sha256)?;
        // Another app may have finished it while we waited for the lock.
        if !(target.is_file() && verify(&target)) {
            let _ = fs::remove_file(&target);
            let part = shared.join(format!("{sha256}.part"));
            fetch(&part)?;
            if !verify(&part) {
                let _ = fs::remove_file(&part);
                return Err(format!("SHA-256 không khớp cho {sha256}"));
            }
            fs::rename(&part, &target).map_err(|e| format!("Không đưa được file vào thư mục chung: {e}"))?;
        }
    }
    link(&target, dest)
}

/// For a private copy at `dest` that already passed its check: hands it to the shared folder (a hard link, no copy)
/// when the folder lacks it, or swaps it for a link to the shared file, so the computer keeps one copy. Best effort:
/// on any error the private copy stays.
pub fn share_existing(dest: &Path, sha256: &str, shared: &Path, verify: &dyn Fn(&Path) -> bool) {
    let target = shared.join(sha256);
    if target.is_file() && verify(&target) {
        if !same_file(dest, &target) {
            let _ = link(&target, dest);
        }
        return;
    }
    let Ok(_lock) = lock(shared, sha256) else { return };
    if target.is_file() && verify(&target) {
        let _ = link(&target, dest);
        return;
    }
    let _ = fs::remove_file(&target);
    if fs::hard_link(dest, &target).is_ok() {
        return;
    }
    // Another volume: copy, check, then rename.
    let part = shared.join(format!("{sha256}.part"));
    if fs::copy(dest, &part).is_ok() && verify(&part) && fs::rename(&part, &target).is_ok() {
        let _ = link(&target, dest);
    } else {
        let _ = fs::remove_file(&part);
    }
}

/// Holds the OS lock on `<hex>.lock` until dropped.
fn lock(shared: &Path, sha256: &str) -> Result<File, String> {
    let file = File::create(shared.join(format!("{sha256}.lock")))
        .map_err(|e| format!("Không tạo được khoá trong thư mục chung: {e}"))?;
    file.lock().map_err(|e| format!("Không khoá được {sha256}: {e}"))?;
    Ok(file)
}

/// Makes `dest` a hard link to `target` (a copy when the two are on different volumes), replacing it in one step.
fn link(target: &Path, dest: &Path) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut tmp: OsString = dest.as_os_str().to_owned();
    tmp.push(".link-tmp");
    let tmp = PathBuf::from(tmp);
    let _ = fs::remove_file(&tmp);
    if fs::hard_link(target, &tmp).is_err() {
        fs::copy(target, &tmp).map_err(|e| format!("Không chép được model từ thư mục chung: {e}"))?;
    }
    fs::rename(&tmp, dest).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("Không đặt được model vào chỗ: {e}")
    })
}

#[cfg(unix)]
fn same_file(a: &Path, b: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (fs::metadata(a), fs::metadata(b)) {
        (Ok(x), Ok(y)) => x.dev() == y.dev() && x.ino() == y.ino(),
        _ => false,
    }
}

/// Windows has no stable inode query in std; relinking an already linked file is harmless.
#[cfg(not(unix))]
fn same_file(_a: &Path, _b: &Path) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("vt-shared-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            TempDir(dir)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    const SHA: &str = "aa00000000000000000000000000000000000000000000000000000000000000";
    const GOOD: &[u8] = b"model bytes";

    fn verify(p: &Path) -> bool {
        fs::read(p).map(|b| b == GOOD).unwrap_or(false)
    }

    #[cfg(unix)]
    fn links(p: &Path) -> u64 {
        use std::os::unix::fs::MetadataExt;
        fs::metadata(p).unwrap().nlink()
    }

    #[test]
    fn the_first_app_downloads_into_the_shared_folder_and_the_second_reuses_it() {
        let t = TempDir::new("reuse");
        let shared = t.0.join("sha256");
        fs::create_dir_all(&shared).unwrap();
        let calls = Cell::new(0);
        let mut fetch = |part: &Path| {
            calls.set(calls.get() + 1);
            fs::write(part, GOOD).map_err(|e| e.to_string())
        };
        let app_a = t.0.join("a/models/asr/m.onnx");
        let app_b = t.0.join("b/models/asr/m.onnx");

        place(&app_a, SHA, &shared, &verify, &mut fetch).unwrap();
        place(&app_b, SHA, &shared, &verify, &mut fetch).unwrap();

        assert_eq!(calls.get(), 1);
        assert_eq!(fs::read(&app_b).unwrap(), GOOD);
        assert!(!shared.join(format!("{SHA}.part")).exists());
        #[cfg(unix)]
        assert_eq!(links(&shared.join(SHA)), 3, "one file, two hard links");
    }

    #[test]
    fn a_corrupt_shared_file_is_fetched_again_and_a_bad_download_is_refused() {
        let t = TempDir::new("corrupt");
        let shared = t.0.join("sha256");
        fs::create_dir_all(&shared).unwrap();
        fs::write(shared.join(SHA), b"tampered").unwrap();
        let dest = t.0.join("app/m.onnx");

        let mut bad = |part: &Path| fs::write(part, b"still wrong").map_err(|e| e.to_string());
        assert!(place(&dest, SHA, &shared, &verify, &mut bad).is_err());
        assert!(!dest.exists());
        assert!(!shared.join(format!("{SHA}.part")).exists());

        let mut good = |part: &Path| fs::write(part, GOOD).map_err(|e| e.to_string());
        place(&dest, SHA, &shared, &verify, &mut good).unwrap();
        assert_eq!(fs::read(shared.join(SHA)).unwrap(), GOOD);
        assert_eq!(fs::read(&dest).unwrap(), GOOD);
    }

    #[test]
    fn an_existing_private_copy_is_handed_to_the_shared_folder_without_a_copy() {
        let t = TempDir::new("existing");
        let shared = t.0.join("sha256");
        fs::create_dir_all(&shared).unwrap();
        let dest = t.0.join("app/m.onnx");
        fs::create_dir_all(dest.parent().unwrap()).unwrap();
        fs::write(&dest, GOOD).unwrap();

        share_existing(&dest, SHA, &shared, &verify);

        assert_eq!(fs::read(shared.join(SHA)).unwrap(), GOOD);
        #[cfg(unix)]
        assert!(same_file(&dest, &shared.join(SHA)));

        // A second app with its own copy swaps it for a link to the shared file.
        let other = t.0.join("other/m.onnx");
        fs::create_dir_all(other.parent().unwrap()).unwrap();
        fs::write(&other, GOOD).unwrap();
        share_existing(&other, SHA, &shared, &verify);
        #[cfg(unix)]
        assert_eq!(links(&shared.join(SHA)), 3);
    }

    #[test]
    fn the_shared_folder_is_per_user_and_outside_any_app() {
        let base = base_dir().unwrap();
        let s = base.to_string_lossy();
        #[cfg(target_os = "macos")]
        assert!(s.ends_with("Library/Application Support/io.github.thanhngochoang.SharedModels"), "{s}");
        #[cfg(target_os = "windows")]
        assert!(s.ends_with("thanhngochoang\\SharedModels"), "{s}");
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        assert!(s.ends_with("thanhngochoang-shared-models"), "{s}");
    }
}
