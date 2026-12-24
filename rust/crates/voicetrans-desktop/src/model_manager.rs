use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, PartialEq)]
pub enum EngineState {
    Checking,
    Missing(Vec<String>),
    Downloading { progress: f32, detail: String },
    Ready,
    Error(String),
}

/// `models.json`: `files` (ASR, VAD, tagging) and `nmt` (the offline translation models) are plain files;
/// `archives` (empty since catalog v2) are tar.bz2 members.
#[derive(Debug, Deserialize)]
struct ModelsConfig {
    #[serde(default)]
    archives: Vec<ArchiveEntry>,
    files: Vec<FileEntry>,
    #[serde(default)]
    nmt: Vec<FileEntry>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ArchiveEntry {
    id: String,
    url: String,
    sha256: String,
    inner_dir: String,
    files: Vec<ArchiveMember>,
}

#[derive(Debug, Deserialize)]
struct ArchiveMember {
    inner: String,
    dest: String,
    sha256: String,
}

#[derive(Debug, Deserialize)]
struct FileEntry {
    id: String,
    url: String,
    sha256: String,
    dest: String,
    /// Bytes; only weighs the progress bar.
    #[serde(default)]
    size: u64,
}

static MODELS_JSON_DEFAULT: &str =
    include_str!("../../../../app/src/main/assets/models/models.json");

/// The catalog: `models_dir/models.json` when present and readable, otherwise the one built into the binary.
fn load_catalog(models_dir: &Path) -> Result<ModelsConfig, String> {
    if let Some(cfg) = fs::read_to_string(models_dir.join("models.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
    {
        return Ok(cfg);
    }
    serde_json::from_str(MODELS_JSON_DEFAULT).map_err(|e| format!("Lỗi đọc models.json: {e}"))
}

/// Relative paths of the offline translation model files (`nmt` group of the catalog).
pub fn nmt_dests(models_dir: &Path) -> Vec<String> {
    load_catalog(models_dir)
        .map(|cfg| cfg.nmt.into_iter().map(|f| f.dest).collect())
        .unwrap_or_default()
}

/// The translation model files that are not on disk yet.
pub fn missing_nmt_files(models_dir: &Path) -> Vec<String> {
    nmt_dests(models_dir)
        .into_iter()
        .filter(|rel| !models_dir.join(rel).exists())
        .collect()
}

#[cfg(target_os = "windows")]
pub fn ort_lib_filename() -> &'static str {
    "onnxruntime.dll"
}
#[cfg(target_os = "linux")]
pub fn ort_lib_filename() -> &'static str {
    "libonnxruntime.so"
}
#[cfg(target_os = "macos")]
pub fn ort_lib_filename() -> &'static str {
    "libonnxruntime.dylib"
}

#[cfg(target_os = "windows")]
pub fn sherpa_c_api_filename() -> &'static str {
    "sherpa-onnx-c-api.dll"
}
#[cfg(target_os = "linux")]
pub fn sherpa_c_api_filename() -> &'static str {
    "libsherpa-onnx-c-api.so"
}
#[cfg(target_os = "macos")]
pub fn sherpa_c_api_filename() -> &'static str {
    "libsherpa-onnx-c-api.dylib"
}

pub fn resolve_models_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join("models");
            if candidate.exists() {
                return candidate;
            }
        }
    }
    let repo_models = PathBuf::from("app/src/main/assets/models");
    if repo_models.exists() {
        return repo_models;
    }
    if let Some(proj) = directories::ProjectDirs::from("io.github", "thanhngochoang", "VoiceTrans")
    {
        return proj.data_local_dir().join("models");
    }
    PathBuf::from("models")
}

pub fn resolve_ort_lib_path(models_dir: &Path) -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let beside_exe = dir.join(ort_lib_filename());
            if beside_exe.exists() {
                return beside_exe;
            }
        }
    }
    models_dir.join(ort_lib_filename())
}

pub fn resolve_sherpa_c_api_path(models_dir: &Path) -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let beside_exe = dir.join(sherpa_c_api_filename());
            if beside_exe.exists() {
                return beside_exe;
            }
        }
    }
    models_dir.join(sherpa_c_api_filename())
}

/// SenseVoice files (catalog `files` group), relative to the models folder.
pub const ASR_MODEL: &str = "asr-sv/model.int8.onnx";
pub const ASR_TOKENS: &str = "asr-sv/tokens.txt";

pub fn check_missing_components(models_dir: &Path) -> Vec<String> {
    let mut missing = Vec::new();
    let ort_path = resolve_ort_lib_path(models_dir);
    if !ort_path.exists() {
        missing.push(ort_lib_filename().to_string());
    }
    let sherpa_path = resolve_sherpa_c_api_path(models_dir);
    if !sherpa_path.exists() {
        missing.push(sherpa_c_api_filename().to_string());
    }
    let required = [
        "vad/silero_vad.onnx",
        ASR_MODEL,
        ASR_TOKENS,
    ];
    for rel in required {
        if !models_dir.join(rel).exists() {
            missing.push(rel.to_string());
        }
    }
    missing.extend(missing_nmt_files(models_dir));
    missing
}

/// Folders inside the models folder that hold downloaded models (`asr` is left over from older catalogs).
const MODEL_DIRS: [&str; 5] = ["asr", "asr-sv", "vad", "tagging", "nmt"];
/// Endings of partial downloads and of archives that are only needed until they are unpacked.
const TEMP_SUFFIXES: [&str; 4] = [".part", ".tmp", ".zip", ".tar.bz2"];
const ENGINE_SUFFIXES: [&str; 3] = [".dll", ".so", ".dylib"];

/// Disk use of the models folder, in bytes. Files the app did not download (`models.json` included) are not
/// counted, and never deleted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    /// Partial downloads and leftover archives.
    pub temp_bytes: u64,
    /// Models plus the engine libraries.
    pub models_bytes: u64,
    /// The part of `models_bytes` taken by the engine libraries, which [`clear_all_models_cache`] keeps.
    pub engine_bytes: u64,
    pub total_bytes: u64,
}

impl CacheStats {
    /// What [`clear_all_models_cache`] would free.
    pub fn removable_bytes(&self) -> u64 {
        self.total_bytes - self.engine_bytes
    }
}

fn has_suffix(path: &Path, suffixes: &[&str]) -> bool {
    let name = path.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
    suffixes.iter().any(|s| name.ends_with(s))
}

/// The regular files directly in `dir`, or in its whole tree if `recursive`, with their sizes. Symbolic links are
/// not followed, so nothing outside the models folder is ever counted or deleted.
fn list_files(dir: &Path, recursive: bool, out: &mut Vec<(PathBuf, u64)>) {
    if !fs::symlink_metadata(dir).is_ok_and(|m| m.is_dir()) {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        // `DirEntry::metadata` does not follow links either.
        let Ok(meta) = entry.metadata() else { continue };
        if meta.is_file() {
            out.push((entry.path(), meta.len()));
        } else if recursive && meta.is_dir() {
            list_files(&entry.path(), true, out);
        }
    }
}

fn files_in_model_dirs(models_dir: &Path) -> Vec<(PathBuf, u64)> {
    let mut files = Vec::new();
    for name in MODEL_DIRS {
        list_files(&models_dir.join(name), true, &mut files);
    }
    files
}

fn files_in_root(models_dir: &Path) -> Vec<(PathBuf, u64)> {
    let mut files = Vec::new();
    // The models folder itself may be a link the user made.
    if let Ok(root) = models_dir.canonicalize() {
        list_files(&root, false, &mut files);
    }
    files
}

pub fn inspect_cache(models_dir: &Path) -> CacheStats {
    let mut stats = CacheStats::default();
    for (path, size) in files_in_model_dirs(models_dir) {
        if has_suffix(&path, &TEMP_SUFFIXES) {
            stats.temp_bytes += size;
        } else {
            stats.models_bytes += size;
        }
    }
    for (path, size) in files_in_root(models_dir) {
        if has_suffix(&path, &TEMP_SUFFIXES) {
            stats.temp_bytes += size;
        } else if has_suffix(&path, &ENGINE_SUFFIXES) {
            stats.models_bytes += size;
            stats.engine_bytes += size;
        }
    }
    stats.total_bytes = stats.temp_bytes + stats.models_bytes;
    stats
}

/// Deletes partial downloads and leftover archives, and returns the bytes freed. Not to be called during a
/// download. A file that cannot be deleted does not keep the others from being deleted.
pub fn clear_temp_cache(models_dir: &Path) -> Result<u64, String> {
    let mut freed = 0;
    let mut failures = Vec::new();
    for (path, size) in files_in_root(models_dir).into_iter().chain(files_in_model_dirs(models_dir)) {
        if !has_suffix(&path, &TEMP_SUFFIXES) {
            continue;
        }
        match fs::remove_file(&path) {
            Ok(()) => freed += size,
            Err(e) => failures.push(format!("{}: {e}", path.display())),
        }
    }
    cleared(freed, failures)
}

/// Deletes every downloaded model and all temp files, and returns the bytes freed. Not to be called while
/// capturing or downloading. Keeps `models.json` and the engine libraries, which stay loaded in this process once
/// a session has run.
pub fn clear_all_models_cache(models_dir: &Path) -> Result<u64, String> {
    let mut failures = Vec::new();
    let mut freed = clear_temp_cache(models_dir).unwrap_or_else(|e| {
        failures.push(e);
        0
    });
    for name in MODEL_DIRS {
        let dir = models_dir.join(name);
        let mut files = Vec::new();
        list_files(&dir, true, &mut files);
        match fs::remove_dir_all(&dir) {
            Ok(()) => freed += files.iter().map(|(_, size)| size).sum::<u64>(),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => failures.push(format!("{}: {e}", dir.display())),
        }
    }
    cleared(freed, failures)
}

fn cleared(freed: u64, failures: Vec<String>) -> Result<u64, String> {
    if failures.is_empty() {
        Ok(freed)
    } else {
        Err(format!("Không xóa được {}", failures.join("; ")))
    }
}

pub fn spawn_download_missing(
    models_dir: PathBuf,
    state: Arc<Mutex<EngineState>>,
    on_update: impl Fn() + Send + 'static,
) {
    // Set before the thread starts: it first hashes the files on disk, and they must not be cleared meanwhile.
    if let Ok(mut guard) = state.lock() {
        *guard = EngineState::Downloading { progress: 0.0, detail: "Đang chuẩn bị tải model…".into() };
    }
    std::thread::spawn(move || {
        let set_state = |s: EngineState| {
            if let Ok(mut guard) = state.lock() {
                *guard = s;
            }
            on_update();
        };

        if let Err(err) = download_all_missing(&models_dir, &|progress, detail| {
            set_state(EngineState::Downloading { progress, detail });
        }) {
            set_state(EngineState::Error(err));
        } else {
            set_state(EngineState::Ready);
        }
    });
}

fn download_all_missing(
    models_dir: &Path,
    on_progress: &dyn Fn(f32, String),
) -> Result<(), String> {
    fs::create_dir_all(models_dir).map_err(|e| format!("Không tạo được thư mục models: {e}"))?;

    // 1. Download Sherpa ASR Engine & ONNX Runtime shared libraries if missing
    let ort_path = resolve_ort_lib_path(models_dir);
    let sherpa_path = resolve_sherpa_c_api_path(models_dir);
    if !ort_path.exists() || !sherpa_path.exists() {
        download_sherpa_engine(models_dir, on_progress)?;
    }

    // 2. Parse models.json
    let cfg = load_catalog(models_dir)?;

    // 3. Direct files (ASR, VAD, tagging), then the offline translation models (~800 MB)
    download_files(models_dir, &cfg.files, 0.15, 0.15, on_progress)?;
    download_files(models_dir, &cfg.nmt, 0.30, 0.55, on_progress)?;

    // 4. Archives (none since catalog v2)
    for arch in &cfg.archives {
        let all_ok = arch
            .files
            .iter()
            .all(|m| verify_sha256(&models_dir.join(&m.dest), &m.sha256));
        if all_ok {
            continue;
        }

        let tmp_arch = models_dir.join(format!("{}.tar.bz2.tmp", arch.id));
        on_progress(0.85, format!("Đang tải {}...", arch.id));
        download_to_file(&arch.url, &tmp_arch, &|frac| {
            on_progress(
                0.85 + frac * 0.05,
                format!("Đang tải {} ({:.0}%)...", arch.id, frac * 100.0),
            );
        })?;

        on_progress(0.86, format!("Đang kiểm tra SHA-256 {}...", arch.id));
        if !verify_sha256(&tmp_arch, &arch.sha256) {
            let _ = fs::remove_file(&tmp_arch);
            return Err(format!("Sai mã kiểm tra SHA-256 cho {}", arch.id));
        }

        on_progress(0.90, format!("Đang giải nén {}...", arch.id));
        extract_tar_bz2_members(&tmp_arch, &arch.inner_dir, &arch.files, models_dir)?;
        let _ = fs::remove_file(&tmp_arch);
    }

    let still_missing = check_missing_components(models_dir);
    if !still_missing.is_empty() {
        return Err(format!("Vẫn còn thiếu file: {}", still_missing.join(", ")));
    }
    on_progress(1.0, "Engine & Model đã sẵn sàng.".into());
    Ok(())
}

/// Downloads every entry whose file is missing or fails its SHA-256 check. Progress runs from `base` to
/// `base + span`, weighted by the entries' sizes.
fn download_files(
    models_dir: &Path,
    entries: &[FileEntry],
    base: f32,
    span: f32,
    on_progress: &dyn Fn(f32, String),
) -> Result<(), String> {
    let total: u64 = entries.iter().map(|f| f.size.max(1)).sum::<u64>().max(1);
    let mut done = 0u64;
    let mut failures: Vec<String> = Vec::new();
    for f in entries {
        let weight = f.size.max(1);
        let dest = models_dir.join(&f.dest);
        if verify_sha256(&dest, &f.sha256) {
            done += weight;
            continue;
        }
        let at = |frac: f32| base + span * ((done as f32 + frac * weight as f32) / total as f32);
        on_progress(at(0.0), format!("Đang tải {}...", f.id));
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let tmp = dest.with_extension("tmp");
        // A network error on one file keeps its partial .tmp (resumed next run) and the files already
        // verified; the remaining files are still attempted.
        if let Err(e) = download_to_file(&f.url, &tmp, &|frac| {
            on_progress(at(frac), format!("Đang tải {} ({:.0}%)...", f.id, frac * 100.0));
        }) {
            failures.push(format!("{}: {e}", f.id));
            continue;
        }
        if !verify_sha256(&tmp, &f.sha256) {
            let _ = fs::remove_file(&tmp);
            failures.push(format!("Sai mã kiểm tra SHA-256 cho {}", f.id));
            continue;
        }
        fs::rename(&tmp, &dest).map_err(|e| e.to_string())?;
        done += weight;
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

fn download_sherpa_engine(models_dir: &Path, on_progress: &dyn Fn(f32, String)) -> Result<(), String> {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let (url, sha256_expected, inner_prefix) = (
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.1/sherpa-onnx-v2.0.1-win-x64-shared-MD-Release-lib.tar.bz2",
        "c3c78220db8bebf97d5f932496165bb3897b163410427d7c021013439c80f183",
        "sherpa-onnx-v2.0.1-win-x64-shared-MD-Release-lib/lib",
    );
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let (url, sha256_expected, inner_prefix) = (
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.1/sherpa-onnx-v2.0.1-linux-x64-shared-lib.tar.bz2",
        "532c45bbd41036d83cd70606797529aa8086c2053395a58967736c727625b120",
        "sherpa-onnx-v2.0.1-linux-x64-shared-lib/lib",
    );
    #[cfg(target_os = "macos")]
    let (url, sha256_expected, inner_prefix) = (
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.1/sherpa-onnx-v2.0.1-osx-universal2-shared-lib.tar.bz2",
        "a3aa3e8a6c78bc06d98f8a5792a924e3d2a7c308c76db68aef358b9278366ac7",
        "sherpa-onnx-v2.0.1-osx-universal2-shared-lib/lib",
    );

    fs::create_dir_all(models_dir).map_err(|e| e.to_string())?;
    let tmp = models_dir.join("sherpa_engine.tar.bz2.tmp");
    on_progress(0.02, "Đang tải Sherpa Engine & ONNX Runtime (7 MB)...".into());
    download_to_file(url, &tmp, &|frac| {
        on_progress(
            0.02 + frac * 0.13,
            format!("Đang tải ASR Engine ({:.0}%)...", frac * 100.0),
        );
    })?;

    if !verify_sha256(&tmp, sha256_expected) {
        let _ = fs::remove_file(&tmp);
        return Err("Mã kiểm tra SHA-256 không khớp cho Sherpa ASR Engine.".into());
    }

    on_progress(0.15, "Đang giải nén Sherpa Engine & ONNX Runtime...".into());
    let file = File::open(&tmp).map_err(|e| e.to_string())?;
    let bz = bzip2_rs::DecoderReader::new(file);
    let mut tar = tar::Archive::new(bz);
    for entry in tar.entries().map_err(|e| format!("Lỗi đọc tar.bz2: {e}"))? {
        let mut entry = entry.map_err(|e| e.to_string())?;
        let path_str = entry
            .path()
            .map_err(|e| e.to_string())?
            .to_string_lossy()
            .replace('\\', "/");
        if path_str.starts_with(inner_prefix) {
            let filename = Path::new(&path_str).file_name().unwrap_or_default();
            let fname_str = filename.to_string_lossy();
            if fname_str.ends_with(".dll") || fname_str.ends_with(".so") || fname_str.ends_with(".dylib") {
                let dest = models_dir.join(filename);
                let mut out = File::create(&dest).map_err(|e| e.to_string())?;
                io::copy(&mut entry, &mut out).map_err(|e| e.to_string())?;
            }
        }
    }
    let _ = fs::remove_file(&tmp);
    Ok(())
}

fn https_agent() -> Result<ureq::Agent, String> {
    let connector = native_tls::TlsConnector::new()
        .map_err(|e| format!("Lỗi khởi tạo TLS: {e}"))?;
    Ok(ureq::AgentBuilder::new()
        .tls_connector(Arc::new(connector))
        .build())
}

/// `Range` header value that continues a partial download of `existing` bytes; `None` when nothing is there yet.
fn range_header(existing: u64) -> Option<String> {
    (existing > 0).then(|| format!("bytes={existing}-"))
}

/// What to do with the `.tmp` file given the server's answer to a ranged request.
#[derive(Debug, PartialEq, Eq)]
enum ResumeAction {
    /// 206: keep the bytes and append the body.
    Append,
    /// 200 (range ignored): truncate and write the whole body.
    Restart,
    /// 416: the tmp file already holds the whole file; go to verification.
    Complete,
}

fn resume_action(status: u16) -> Option<ResumeAction> {
    match status {
        206 => Some(ResumeAction::Append),
        200 => Some(ResumeAction::Restart),
        416 => Some(ResumeAction::Complete),
        _ => None,
    }
}

/// Downloads `url` into `dest`, continuing from the bytes already in `dest` (a leftover `.tmp`). Progress counts
/// the bytes already present. The partial file is kept on a network error so the next run resumes.
fn download_to_file(
    url: &str,
    dest: &Path,
    on_progress: &dyn Fn(f32),
) -> Result<(), String> {
    let agent = https_agent()?;
    let existing = fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
    let mut req = agent.get(url);
    if let Some(range) = range_header(existing) {
        req = req.set("Range", &range);
    }
    let resp = match req.call() {
        Ok(r) => r,
        Err(ureq::Error::Status(416, _)) if existing > 0 => {
            on_progress(1.0);
            return Ok(());
        }
        Err(e) => return Err(format!("Lỗi kết nối tải model: {e}")),
    };
    let action = resume_action(resp.status())
        .ok_or_else(|| format!("Máy chủ trả về mã {}", resp.status()))?;
    let (mut downloaded, mut out) = match action {
        ResumeAction::Complete => {
            on_progress(1.0);
            return Ok(());
        }
        ResumeAction::Append => (
            existing,
            fs::OpenOptions::new()
                .append(true)
                .open(dest)
                .map_err(|e| format!("Lỗi ghi file: {e}"))?,
        ),
        ResumeAction::Restart => (0, File::create(dest).map_err(|e| format!("Lỗi ghi file: {e}"))?),
    };
    let body_len: Option<u64> = resp
        .header("Content-Length")
        .and_then(|s| s.parse::<u64>().ok());
    let total = body_len.map(|l| l + downloaded);

    let mut reader = resp.into_reader();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf).map_err(|e| format!("Lỗi đọc stream: {e}"))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n]).map_err(|e| format!("Lỗi ghi đĩa: {e}"))?;
        downloaded += n as u64;
        if let Some(tot) = total.filter(|&t| t > 0) {
            on_progress((downloaded as f32 / tot as f32).clamp(0.0, 1.0));
        }
    }
    out.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn extract_tar_bz2_members(
    archive_path: &Path,
    inner_dir: &str,
    members: &[ArchiveMember],
    models_dir: &Path,
) -> Result<(), String> {
    let file = File::open(archive_path).map_err(|e| e.to_string())?;
    let bz = bzip2_rs::DecoderReader::new(file);
    let mut tar = tar::Archive::new(bz);

    for entry in tar.entries().map_err(|e| format!("Lỗi đọc tar.bz2: {e}"))? {
        let mut entry = entry.map_err(|e| e.to_string())?;
        let path_str = entry
            .path()
            .map_err(|e| e.to_string())?
            .to_string_lossy()
            .replace('\\', "/");

        for m in members {
            let expected = format!("{inner_dir}/{}", m.inner);
            if path_str == expected {
                let dest = models_dir.join(&m.dest);
                if let Some(parent) = dest.parent() {
                    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
                let mut out = File::create(&dest).map_err(|e| e.to_string())?;
                io::copy(&mut entry, &mut out).map_err(|e| e.to_string())?;
                if !verify_sha256(&dest, &m.sha256) {
                    let _ = fs::remove_file(&dest);
                    return Err(format!("SHA-256 không khớp sau giải nén: {}", m.dest));
                }
            }
        }
    }
    Ok(())
}

fn verify_sha256(path: &Path, expected_hex: &str) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        match f.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => hasher.update(&buf[..n]),
            Err(_) => return false,
        }
    }
    let digest = hasher.finalize();
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    hex.eq_ignore_ascii_case(expected_hex)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("voicetrans-mm-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn range_header_from_existing_length() {
        assert_eq!(range_header(0), None);
        assert_eq!(range_header(1024).as_deref(), Some("bytes=1024-"));
    }

    #[test]
    fn resume_action_by_status() {
        assert_eq!(resume_action(206), Some(ResumeAction::Append));
        assert_eq!(resume_action(200), Some(ResumeAction::Restart));
        assert_eq!(resume_action(416), Some(ResumeAction::Complete));
        assert_eq!(resume_action(500), None);
    }

    #[test]
    fn catalog_has_the_nmt_group() {
        let cfg: ModelsConfig = serde_json::from_str(MODELS_JSON_DEFAULT).unwrap();
        assert!(!cfg.nmt.is_empty());
        let dests: Vec<&str> = cfg.nmt.iter().map(|f| f.dest.as_str()).collect();
        assert!(dests.contains(&"nmt/hachimi-zh-vi/encoder_model.onnx"));
        assert!(dests.contains(&"nmt/envit5/decoder_model_merged.onnx"));
        assert!(cfg.nmt.iter().all(|f| f.size > 0 && f.sha256.len() == 64));
    }

    #[test]
    fn missing_components_include_nmt_files() {
        let dir = empty_dir("missing");
        let missing = check_missing_components(&dir);
        assert!(missing.iter().any(|m| m == "nmt/hachimi-zh-vi/meta.json"));
        assert!(missing.iter().any(|m| m == "nmt/envit5/spiece.model"));
        assert!(missing.iter().any(|m| m == ASR_MODEL));
        assert!(missing.iter().any(|m| m == "vad/silero_vad.onnx"));

        for rel in nmt_dests(&dir) {
            let p = dir.join(&rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, b"x").unwrap();
        }
        let missing = check_missing_components(&dir);
        assert!(missing.iter().all(|m| !m.starts_with("nmt/")), "{missing:?}");
        let _ = fs::remove_dir_all(&dir);
    }

    /// A models folder with models (30 bytes), an engine library (7), temp files (15) and files to keep.
    fn filled_dir(name: &str) -> PathBuf {
        let dir = empty_dir(name);
        for (rel, size) in [
            ("asr/old.onnx", 1),
            (ASR_MODEL, 10),
            ("vad/silero_vad.onnx", 4),
            ("tagging/model.int8.onnx", 5),
            ("nmt/envit5/encoder_model.onnx", 10),
            (ort_lib_filename(), 7),
            ("nmt/envit5/decoder_model_merged.tmp", 8),
            ("asr-sv/model.int8.onnx.part", 1),
            ("sherpa_engine.tar.bz2.tmp", 2),
            ("old.tar.bz2", 3),
            ("old.ZIP", 1),
            ("models.json", 100),
            ("config.json", 100),
            ("my-stuff/backup.zip", 100),
        ] {
            let path = dir.join(rel);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, vec![0u8; size]).unwrap();
        }
        dir
    }

    fn assert_kept(dir: &Path) {
        for rel in ["models.json", "config.json", "my-stuff/backup.zip", ort_lib_filename()] {
            assert!(dir.join(rel).exists(), "{rel} was deleted");
        }
    }

    #[test]
    fn inspect_cache_splits_temp_files_from_models() {
        let dir = filled_dir("inspect");
        let stats = inspect_cache(&dir);
        let expected = CacheStats { temp_bytes: 15, models_bytes: 37, engine_bytes: 7, total_bytes: 52 };
        assert_eq!(stats, expected);
        assert_eq!(stats.removable_bytes(), 45);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_missing_models_folder_is_an_empty_cache() {
        let dir = empty_dir("absent").join("models");
        assert_eq!(inspect_cache(&dir), CacheStats::default());
        assert_eq!(clear_temp_cache(&dir), Ok(0));
        assert_eq!(clear_all_models_cache(&dir), Ok(0));
        fs::remove_dir_all(dir.parent().unwrap()).unwrap();
    }

    #[test]
    fn clear_temp_cache_keeps_the_models() {
        let dir = filled_dir("temp");
        assert_eq!(clear_temp_cache(&dir), Ok(15));
        let stats = inspect_cache(&dir);
        assert_eq!((stats.temp_bytes, stats.models_bytes), (0, 37));
        assert_kept(&dir);
        assert_eq!(clear_temp_cache(&dir), Ok(0));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn clear_all_models_cache_keeps_the_engine_and_other_files() {
        let dir = filled_dir("all");
        assert_eq!(clear_all_models_cache(&dir), Ok(45));
        assert_eq!(inspect_cache(&dir).removable_bytes(), 0);
        assert!(MODEL_DIRS.iter().all(|d| !dir.join(d).exists()));
        assert_kept(&dir);
        assert!(check_missing_components(&dir).iter().any(|m| m == ASR_MODEL));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn clearing_never_follows_links_out_of_the_models_folder() {
        let dir = empty_dir("link");
        let outside = dir.join("outside");
        let models = dir.join("models");
        fs::create_dir_all(&outside).unwrap();
        fs::create_dir_all(models.join("nmt")).unwrap();
        fs::write(outside.join("a.onnx"), b"x").unwrap();
        fs::write(outside.join("a.tmp"), b"x").unwrap();
        std::os::unix::fs::symlink(&outside, models.join("vad")).unwrap();
        std::os::unix::fs::symlink(&outside, models.join("nmt/linked")).unwrap();
        assert_eq!(inspect_cache(&models), CacheStats::default());
        assert_eq!(clear_all_models_cache(&models), Ok(0));
        assert!(!models.join("vad").exists());
        assert!(outside.join("a.onnx").exists() && outside.join("a.tmp").exists());
        fs::remove_dir_all(&dir).unwrap();
    }
}
