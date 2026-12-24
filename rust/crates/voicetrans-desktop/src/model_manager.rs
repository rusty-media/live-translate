use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use voicetrans_core::translate::SourceMode;

use crate::shared_store;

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

/// Every engine and model file that is not on disk, whichever languages are in use.
pub fn check_missing_components(models_dir: &Path) -> Vec<String> {
    let mut missing = missing_speech_files(models_dir);
    missing.extend(missing_nmt_files(models_dir));
    missing
}

/// The engine libraries and speech models that are not on disk.
fn missing_speech_files(models_dir: &Path) -> Vec<String> {
    let mut missing = Vec::new();
    let ort_path = resolve_ort_lib_path(models_dir);
    if !ort_path.exists() {
        missing.push(ort_lib_filename().to_string());
    }
    let sherpa_path = resolve_sherpa_c_api_path(models_dir);
    if !sherpa_path.exists() {
        missing.push(sherpa_c_api_filename().to_string());
    }
    for rel in ["vad/silero_vad.onnx", ASR_MODEL, ASR_TOKENS] {
        if !models_dir.join(rel).exists() {
            missing.push(rel.to_string());
        }
    }
    missing
}

/// A group of models the user can download and delete on its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelPackId {
    SpeechCore,
    NmtEnVi,
    NmtZhVi,
    NmtJaEn,
}

impl ModelPackId {
    pub const ALL: [Self; 4] = [Self::SpeechCore, Self::NmtEnVi, Self::NmtZhVi, Self::NmtJaEn];

    pub fn name(self) -> &'static str {
        match self {
            Self::SpeechCore => "Nhận diện giọng nói & VAD (SenseVoice)",
            Self::NmtEnVi => "Dịch Anh → Việt (envit5)",
            Self::NmtZhVi => "Dịch Trung → Việt (HachimiMT)",
            Self::NmtJaEn => "Dịch Nhật → Anh (OPUS-MT)",
        }
    }

    /// The folders that hold this pack's files and nothing else, relative to the models folder.
    fn dirs(self) -> &'static [&'static str] {
        match self {
            Self::SpeechCore => &["asr-sv", "vad", "tagging"],
            Self::NmtEnVi => &["nmt/envit5"],
            Self::NmtZhVi => &["nmt/hachimi-zh-vi"],
            Self::NmtJaEn => &["nmt/opus-mt-ja-en"],
        }
    }

    /// Whether the catalog file saved at `dest` is part of this pack.
    fn owns(self, dest: &str) -> bool {
        self.dirs().iter().any(|dir| Path::new(dest).starts_with(dir))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelPackStatus {
    pub id: ModelPackId,
    pub name: &'static str,
    pub quantization: &'static str,
    /// Size of the whole pack in the catalog.
    pub expected_bytes: u64,
    /// What the pack takes on disk, without partial downloads.
    pub disk_bytes: u64,
    /// Everything a session needs from this pack is on disk.
    pub installed: bool,
}

/// The catalog's files that belong to `packs`.
fn pack_files(cfg: ModelsConfig, packs: &[ModelPackId]) -> Vec<FileEntry> {
    cfg.files.into_iter().chain(cfg.nmt).filter(|f| packs.iter().any(|p| p.owns(&f.dest))).collect()
}

fn pack_installed(models_dir: &Path, pack: ModelPackId) -> bool {
    if pack == ModelPackId::SpeechCore {
        return missing_speech_files(models_dir).is_empty();
    }
    let mut dests = nmt_dests(models_dir).into_iter().filter(|d| pack.owns(d)).peekable();
    dests.peek().is_some() && dests.all(|d| models_dir.join(d).exists())
}

pub fn inspect_model_packs(models_dir: &Path) -> Vec<ModelPackStatus> {
    let status = |id: ModelPackId| {
        let mut on_disk = Vec::new();
        for dir in id.dirs() {
            list_files(&models_dir.join(dir), true, &mut on_disk);
        }
        ModelPackStatus {
            id,
            name: id.name(),
            quantization: "int8",
            expected_bytes: load_catalog(models_dir)
                .map(|cfg| pack_files(cfg, &[id]).iter().map(|f| f.size).sum())
                .unwrap_or(0),
            disk_bytes: on_disk.iter().filter(|(path, _)| !has_suffix(path, &TEMP_SUFFIXES)).map(|(_, size)| size).sum(),
            installed: pack_installed(models_dir, id),
        }
    };
    ModelPackId::ALL.into_iter().map(status).collect()
}

/// The packs a session in `mode` cannot start without and that are not installed. `Auto` starts with English or
/// Chinese alone; the ja-en model is no substitute, since Japanese reaches Vietnamese through the English one.
pub fn missing_packs(models_dir: &Path, mode: SourceMode) -> Vec<ModelPackId> {
    use ModelPackId::*;
    let missing = |packs: &[ModelPackId]| -> Vec<ModelPackId> {
        packs.iter().copied().filter(|p| !pack_installed(models_dir, *p)).collect()
    };
    match mode {
        SourceMode::En => missing(&[SpeechCore, NmtEnVi]),
        SourceMode::Zh => missing(&[SpeechCore, NmtZhVi]),
        SourceMode::Ja => missing(&[SpeechCore, NmtJaEn, NmtEnVi]),
        SourceMode::Auto => {
            let mut packs = missing(&[SpeechCore]);
            let translation = missing(&[NmtEnVi, NmtZhVi]);
            if translation.len() == 2 {
                packs.extend(translation);
            }
            packs
        }
    }
}

/// What the app downloads on its own: everything on the first run, when no model is on disk; later only what
/// `mode` needs, so the packs the user deleted stay deleted.
pub fn packs_to_download(models_dir: &Path, mode: SourceMode) -> Vec<ModelPackId> {
    if inspect_model_packs(models_dir).iter().all(|p| p.disk_bytes == 0) {
        ModelPackId::ALL.to_vec()
    } else {
        missing_packs(models_dir, mode)
    }
}

/// Folders inside the models folder that hold downloaded models (`asr` is left over from older catalogs).
const MODEL_DIRS: [&str; 5] = ["asr", "asr-sv", "vad", "tagging", "nmt"];
/// Endings of partial downloads and of archives that are only needed until they are unpacked.
const TEMP_SUFFIXES: [&str; 4] = [".part", ".tmp", ".zip", ".tar.bz2"];
/// The engine archive while it downloads, in the models folder itself.
const ENGINE_ARCHIVE_TMP: &str = "sherpa_engine.tar.bz2.tmp";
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
    freed += remove_dirs(models_dir, &MODEL_DIRS, &mut failures);
    cleared(freed, failures)
}

/// Deletes one pack with its partial downloads, and returns the bytes freed. Not to be called while capturing or
/// downloading. Like [`clear_all_models_cache`], keeps the engine libraries.
pub fn delete_model_pack(models_dir: &Path, pack: ModelPackId) -> Result<u64, String> {
    let nmt = models_dir.join("nmt");
    if pack != ModelPackId::SpeechCore && fs::symlink_metadata(&nmt).is_ok_and(|m| m.is_symlink()) {
        // Its folders are outside the models folder.
        return Err(format!("Không xóa được {}: đây là liên kết", nmt.display()));
    }
    let mut failures = Vec::new();
    let mut freed = remove_dirs(models_dir, pack.dirs(), &mut failures);
    if pack == ModelPackId::SpeechCore {
        let archive = models_dir.join(ENGINE_ARCHIVE_TMP);
        let size = fs::metadata(&archive).map_or(0, |m| m.len());
        match fs::remove_file(&archive) {
            Ok(()) => freed += size,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => failures.push(format!("{}: {e}", archive.display())),
        }
    }
    cleared(freed, failures)
}

/// Deletes these folders of the models folder, and returns the bytes freed.
fn remove_dirs(models_dir: &Path, names: &[&str], failures: &mut Vec<String>) -> u64 {
    let mut freed = 0;
    for name in names {
        let dir = models_dir.join(name);
        let mut files = Vec::new();
        list_files(&dir, true, &mut files);
        match fs::remove_dir_all(&dir) {
            Ok(()) => freed += files.iter().map(|(_, size)| size).sum::<u64>(),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => failures.push(format!("{}: {e}", dir.display())),
        }
    }
    freed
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
    spawn_download(state, on_update, move |on_progress| download_all_missing(&models_dir, on_progress));
}

/// Downloads the files of `packs` that are missing or damaged.
pub fn spawn_download_packs(
    models_dir: PathBuf,
    packs: Vec<ModelPackId>,
    state: Arc<Mutex<EngineState>>,
    wake_ui: impl Fn() + Send + Sync + 'static,
) {
    spawn_download(state, wake_ui, move |on_progress| download_packs(&models_dir, &packs, false, on_progress));
}

pub fn spawn_download_pack(
    models_dir: PathBuf,
    pack: ModelPackId,
    state: Arc<Mutex<EngineState>>,
    wake_ui: impl Fn() + Send + Sync + 'static,
) {
    spawn_download_packs(models_dir, vec![pack], state, wake_ui);
}

/// Downloads the whole pack again. Each installed file stays until its new copy is verified, so a failed download
/// (no network) leaves the pack usable. Not to be called while capturing.
pub fn force_redownload_pack(
    models_dir: PathBuf,
    pack: ModelPackId,
    state: Arc<Mutex<EngineState>>,
    wake_ui: impl Fn() + Send + Sync + 'static,
) {
    spawn_download(state, wake_ui, move |on_progress| download_packs(&models_dir, &[pack], true, on_progress));
}

/// Runs `job` on its own thread and keeps `state` up to date. Does nothing while another download runs: both would
/// write the same partial files.
fn spawn_download(
    state: Arc<Mutex<EngineState>>,
    on_update: impl Fn() + Send + 'static,
    job: impl FnOnce(&dyn Fn(f32, String)) -> Result<(), String> + Send + 'static,
) {
    // Set before the thread starts: it first hashes the files on disk, and they must not be cleared meanwhile.
    if let Ok(mut guard) = state.lock() {
        if matches!(*guard, EngineState::Downloading { .. }) {
            return;
        }
        *guard = EngineState::Downloading { progress: 0.0, detail: "Đang chuẩn bị tải model…".into() };
    }
    std::thread::spawn(move || {
        let set_state = |s: EngineState| {
            if let Ok(mut guard) = state.lock() {
                *guard = s;
            }
            on_update();
        };
        let result = job(&|progress, detail| set_state(EngineState::Downloading { progress, detail }));
        set_state(match result {
            Ok(()) => EngineState::Ready,
            Err(err) => EngineState::Error(err),
        });
    });
}

fn download_packs(
    models_dir: &Path,
    packs: &[ModelPackId],
    force: bool,
    on_progress: &dyn Fn(f32, String),
) -> Result<(), String> {
    fs::create_dir_all(models_dir).map_err(|e| format!("Không tạo được thư mục models: {e}"))?;
    let mut base = 0.0;
    if packs.contains(&ModelPackId::SpeechCore) && !engine_installed(models_dir) {
        download_sherpa_engine(models_dir, on_progress)?;
        base = 0.15;
    }
    let files = pack_files(load_catalog(models_dir)?, packs);
    download_files(models_dir, &files, base, 1.0 - base, force, on_progress)?;

    let missing: Vec<&str> = packs.iter().filter(|p| !pack_installed(models_dir, **p)).map(|p| p.name()).collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(format!("Vẫn còn thiếu file: {}", missing.join(", ")))
    }
}

fn engine_installed(models_dir: &Path) -> bool {
    resolve_ort_lib_path(models_dir).exists() && resolve_sherpa_c_api_path(models_dir).exists()
}

fn download_all_missing(
    models_dir: &Path,
    on_progress: &dyn Fn(f32, String),
) -> Result<(), String> {
    fs::create_dir_all(models_dir).map_err(|e| format!("Không tạo được thư mục models: {e}"))?;

    // 1. Download Sherpa ASR Engine & ONNX Runtime shared libraries if missing
    if !engine_installed(models_dir) {
        download_sherpa_engine(models_dir, on_progress)?;
    }

    // 2. Parse models.json
    let cfg = load_catalog(models_dir)?;

    // 3. Direct files (ASR, VAD, tagging), then the offline translation models (~800 MB)
    download_files(models_dir, &cfg.files, 0.15, 0.15, false, on_progress)?;
    download_files(models_dir, &cfg.nmt, 0.30, 0.55, false, on_progress)?;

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

/// Downloads every entry whose file is missing or fails its SHA-256 check, or every entry if `force`. Progress runs from `base` to
/// `base + span`, weighted by the entries' sizes.
fn download_files(
    models_dir: &Path,
    entries: &[FileEntry],
    base: f32,
    span: f32,
    force: bool,
    on_progress: &dyn Fn(f32, String),
) -> Result<(), String> {
    let total: u64 = entries.iter().map(|f| f.size.max(1)).sum::<u64>().max(1);
    let mut done = 0u64;
    let mut failures: Vec<String> = Vec::new();
    // Files shared with the user's other apps (docs/shared-models.md); None: private copies only.
    let shared = shared_store::shared_dir();
    for f in entries {
        let weight = f.size.max(1);
        let dest = models_dir.join(&f.dest);
        let verify = |p: &Path| verify_sha256(p, &f.sha256);
        if !force && verify(&dest) {
            if let Some(shared) = &shared {
                shared_store::share_existing(&dest, &f.sha256, shared, &verify);
            }
            done += weight;
            continue;
        }
        let at = |frac: f32| base + span * ((done as f32 + frac * weight as f32) / total as f32);
        on_progress(at(0.0), format!("Đang tải {}...", f.id));
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        // A forced download skips the shared folder and fetches a fresh private copy.
        if let Some(shared) = shared.as_ref().filter(|_| !force) {
            // From the shared folder when another app has it; otherwise downloaded there (resumable) and linked.
            let mut fetch = |part: &Path| {
                download_to_file(&f.url, part, &|frac| {
                    on_progress(at(frac), format!("Đang tải {} ({:.0}%)...", f.id, frac * 100.0));
                })
            };
            match shared_store::place(&dest, &f.sha256, shared, &verify, &mut fetch) {
                Ok(()) => done += weight,
                Err(e) => failures.push(format!("{}: {e}", f.id)),
            }
            continue;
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
    let tmp = models_dir.join(ENGINE_ARCHIVE_TMP);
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

    /// Creates every file `pack` needs (the engine libraries too), one byte each.
    fn install(dir: &Path, pack: ModelPackId) {
        let cfg = load_catalog(dir).unwrap();
        let mut rels: Vec<String> = pack_files(cfg, &[pack]).into_iter().map(|f| f.dest).collect();
        if pack == ModelPackId::SpeechCore {
            rels.extend([ort_lib_filename().to_owned(), sherpa_c_api_filename().to_owned()]);
        }
        for rel in rels {
            let path = dir.join(rel);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, b"x").unwrap();
        }
    }

    fn installed(dir: &Path) -> Vec<ModelPackId> {
        inspect_model_packs(dir).into_iter().filter(|p| p.installed).map(|p| p.id).collect()
    }

    #[test]
    fn every_catalog_file_belongs_to_exactly_one_pack() {
        let cfg: ModelsConfig = serde_json::from_str(MODELS_JSON_DEFAULT).unwrap();
        for f in cfg.files.iter().chain(&cfg.nmt) {
            let owners: Vec<_> = ModelPackId::ALL.into_iter().filter(|p| p.owns(&f.dest)).collect();
            assert_eq!(owners.len(), 1, "{} belongs to {owners:?}", f.dest);
        }
        assert!(ModelPackId::SpeechCore.owns("tagging/model.int8.onnx"));
        assert!(ModelPackId::NmtEnVi.owns("nmt/envit5/meta.json"));
        assert!(!ModelPackId::NmtEnVi.owns("nmt/envit5-large/meta.json"), "whole folder names only");
    }

    #[test]
    fn inspect_model_packs_reports_sizes_and_what_is_installed() {
        let dir = empty_dir("packs");
        let packs = inspect_model_packs(&dir);
        assert_eq!(packs.iter().map(|p| p.id).collect::<Vec<_>>(), ModelPackId::ALL);
        assert!(packs.iter().all(|p| !p.installed && p.disk_bytes == 0 && p.quantization == "int8"));
        assert_eq!(packs[0].expected_bytes, 239233841 + 315894 + 643854 + 6133417 + 14675);
        assert_eq!(packs[1].expected_bytes, 2143 + 124127916 + 191560982 + 1102207);

        install(&dir, ModelPackId::NmtEnVi);
        fs::write(dir.join("nmt/envit5/decoder_model_merged.tmp"), [0; 50]).unwrap();
        fs::write(dir.join("nmt/envit5/x.onnx.part"), [0; 50]).unwrap();
        let en = inspect_model_packs(&dir).remove(1);
        assert!(en.installed);
        assert_eq!(en.disk_bytes, 4, "partial downloads are not counted");

        fs::remove_file(dir.join("nmt/envit5/meta.json")).unwrap();
        assert!(installed(&dir).is_empty(), "one missing file is enough");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_speech_pack_needs_the_engine_libraries() {
        let dir = empty_dir("engine");
        install(&dir, ModelPackId::SpeechCore);
        assert_eq!(installed(&dir), [ModelPackId::SpeechCore]);
        fs::remove_file(dir.join(sherpa_c_api_filename())).unwrap();
        assert!(installed(&dir).is_empty());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_catalog_without_a_pack_does_not_count_it_as_installed() {
        let dir = empty_dir("old-catalog");
        fs::write(dir.join("models.json"), r#"{"files": [], "nmt": []}"#).unwrap();
        assert!(!installed(&dir).contains(&ModelPackId::NmtJaEn));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn deleting_a_pack_keeps_the_other_packs_and_the_engine() {
        for pack in ModelPackId::ALL {
            let dir = empty_dir("delete-pack");
            for p in ModelPackId::ALL {
                install(&dir, p);
                fs::write(dir.join(p.dirs()[0]).join("rest.part"), b"xx").unwrap();
                fs::write(dir.join(p.dirs()[0]).join("rest.tmp"), b"xx").unwrap();
            }
            fs::write(dir.join("models.json"), MODELS_JSON_DEFAULT).unwrap();
            fs::write(dir.join("config.json"), b"{}").unwrap();
            fs::write(dir.join(ENGINE_ARCHIVE_TMP), b"xxx").unwrap();
            let files = inspect_model_packs(&dir).into_iter().find(|p| p.id == pack).unwrap().disk_bytes;
            let archive = if pack == ModelPackId::SpeechCore { 3 } else { 0 };

            assert_eq!(delete_model_pack(&dir, pack), Ok(files + 4 + archive));

            let others: Vec<_> = ModelPackId::ALL.into_iter().filter(|p| *p != pack).collect();
            assert_eq!(installed(&dir), others);
            assert!(pack.dirs().iter().all(|d| !dir.join(d).exists()));
            for p in others {
                assert!(dir.join(p.dirs()[0]).join("rest.part").exists(), "{p:?} lost its partial download");
            }
            for rel in ["models.json", "config.json", ort_lib_filename(), sherpa_c_api_filename()] {
                assert!(dir.join(rel).exists(), "{rel} was deleted");
            }
            assert_eq!(dir.join(ENGINE_ARCHIVE_TMP).exists(), archive == 0);
            assert_eq!(delete_model_pack(&dir, pack), Ok(0), "again");
            fs::remove_dir_all(&dir).unwrap();
        }
    }

    #[cfg(unix)]
    #[test]
    fn deleting_a_pack_never_follows_links_out_of_the_models_folder() {
        let dir = empty_dir("pack-link");
        let (models, outside) = (dir.join("models"), dir.join("outside"));
        fs::create_dir_all(outside.join("envit5")).unwrap();
        fs::create_dir_all(&models).unwrap();
        fs::write(outside.join("envit5/a.onnx"), b"x").unwrap();
        std::os::unix::fs::symlink(&outside, models.join("nmt")).unwrap();
        assert!(delete_model_pack(&models, ModelPackId::NmtEnVi).is_err());
        assert!(outside.join("envit5/a.onnx").exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_session_needs_only_the_packs_of_its_source_language() {
        use ModelPackId::*;
        let dir = empty_dir("mode");
        assert_eq!(missing_packs(&dir, SourceMode::Zh), [SpeechCore, NmtZhVi]);
        assert_eq!(missing_packs(&dir, SourceMode::En), [SpeechCore, NmtEnVi]);
        // Japanese is translated through English.
        assert_eq!(missing_packs(&dir, SourceMode::Ja), [SpeechCore, NmtJaEn, NmtEnVi]);
        assert_eq!(missing_packs(&dir, SourceMode::Auto), [SpeechCore, NmtEnVi, NmtZhVi]);

        install(&dir, SpeechCore);
        install(&dir, NmtJaEn);
        assert_eq!(missing_packs(&dir, SourceMode::Auto), [NmtEnVi, NmtZhVi], "ja-en alone gives no Vietnamese");
        install(&dir, NmtZhVi);
        assert!(missing_packs(&dir, SourceMode::Auto).is_empty(), "one language is enough for Auto");
        assert!(missing_packs(&dir, SourceMode::Zh).is_empty());
        assert_eq!(missing_packs(&dir, SourceMode::Ja), [NmtEnVi]);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_first_run_downloads_everything_and_later_only_what_is_needed() {
        use ModelPackId::*;
        let dir = empty_dir("first-run");
        assert_eq!(packs_to_download(&dir, SourceMode::Zh), ModelPackId::ALL);
        install(&dir, SpeechCore);
        assert_eq!(packs_to_download(&dir, SourceMode::Zh), [NmtZhVi]);
        install(&dir, NmtZhVi);
        assert!(packs_to_download(&dir, SourceMode::Zh).is_empty(), "deleted packs stay deleted");
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Serves `body` for every request on a local port, and counts the requests.
    fn serve(body: &'static [u8]) -> (String, Arc<std::sync::atomic::AtomicUsize>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let count = hits.clone();
        std::thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let mut request = Vec::new();
                let mut buf = [0; 1024];
                while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                    match stream.read(&mut buf) {
                        Ok(n) if n > 0 => request.extend_from_slice(&buf[..n]),
                        _ => break,
                    }
                }
                count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
                let _ = stream.write_all(head.as_bytes()).and_then(|()| stream.write_all(body));
            }
        });
        (url, hits)
    }

    /// A catalog with one file ("new", from `url`) in each of the en-vi and zh-vi packs.
    fn write_catalog(dir: &Path, url: &str) {
        let sha: String = Sha256::digest(b"new").iter().map(|b| format!("{b:02x}")).collect();
        let entry = |dest: &str| format!(r#"{{"id":"{dest}","url":"{url}/{dest}","sha256":"{sha}","dest":"{dest}","size":3}}"#);
        let nmt = [entry("nmt/envit5/m.onnx"), entry("nmt/hachimi-zh-vi/m.onnx")].join(",");
        fs::write(dir.join("models.json"), format!(r#"{{"files":[],"nmt":[{nmt}]}}"#)).unwrap();
    }

    fn wait_for_download(state: &Mutex<EngineState>) -> EngineState {
        for _ in 0..1000 {
            let now = state.lock().unwrap().clone();
            if !matches!(now, EngineState::Downloading { .. }) {
                return now;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("the download did not end");
    }

    #[test]
    fn downloading_a_pack_fetches_only_that_pack() {
        let dir = empty_dir("download-pack");
        let (url, hits) = serve(b"new");
        write_catalog(&dir, &url);
        let state = Arc::new(Mutex::new(EngineState::Checking));
        spawn_download_pack(dir.clone(), ModelPackId::NmtEnVi, state.clone(), || {});
        assert!(!matches!(*state.lock().unwrap(), EngineState::Checking), "busy at once");
        assert_eq!(wait_for_download(&state), EngineState::Ready);
        assert_eq!(fs::read(dir.join("nmt/envit5/m.onnx")).unwrap(), b"new");
        assert!(!dir.join("nmt/hachimi-zh-vi").exists());
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 1);

        // The file is already good: only a forced download fetches it again.
        spawn_download_pack(dir.clone(), ModelPackId::NmtEnVi, state.clone(), || {});
        assert_eq!(wait_for_download(&state), EngineState::Ready);
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 1);
        force_redownload_pack(dir.clone(), ModelPackId::NmtEnVi, state.clone(), || {});
        assert_eq!(wait_for_download(&state), EngineState::Ready);
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 2);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_failed_redownload_keeps_the_installed_files() {
        let dir = empty_dir("redownload-fails");
        let (url, _) = serve(b"not what the catalog says");
        write_catalog(&dir, &url);
        fs::create_dir_all(dir.join("nmt/envit5")).unwrap();
        fs::write(dir.join("nmt/envit5/m.onnx"), b"old").unwrap();
        let state = Arc::new(Mutex::new(EngineState::Ready));
        force_redownload_pack(dir.clone(), ModelPackId::NmtEnVi, state.clone(), || {});
        assert!(matches!(wait_for_download(&state), EngineState::Error(_)));
        assert_eq!(fs::read(dir.join("nmt/envit5/m.onnx")).unwrap(), b"old");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_second_download_does_not_start_while_one_runs() {
        let dir = empty_dir("second-download");
        let (url, hits) = serve(b"new");
        write_catalog(&dir, &url);
        let running = EngineState::Downloading { progress: 0.5, detail: "first".into() };
        let state = Arc::new(Mutex::new(running.clone()));
        spawn_download_pack(dir.clone(), ModelPackId::NmtEnVi, state.clone(), || {});
        std::thread::sleep(std::time::Duration::from_millis(150));
        assert_eq!(*state.lock().unwrap(), running);
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 0);
        fs::remove_dir_all(&dir).unwrap();
    }
}
