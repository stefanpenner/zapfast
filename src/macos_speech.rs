//! On-device Apple Speech voice-note transcription (`Speech.framework`).
//!
//! Decodes WhatsApp `.ogg`/Opus (or other supported audio) voice messages into a
//! temporary 16 kHz mono 16-bit PCM `.wav` file guarded by [`TempWavGuard`],
//! hands its file URL to `SFSpeechURLRecognitionRequest` with
//! `requiresOnDeviceRecognition = YES` strictly enforced, and removes the
//! temporary `.wav` immediately when recognition finishes or fails.
//!
//! Privacy guarantee: audio is NEVER sent to Apple's servers or any third
//! party. If the user's locale lacks an on-device model or speech recognition
//! permission is denied/restricted, transcription refuses with a local error.
//!
//! Non-macOS targets compile clean no-op stubs so UI code stays uncluttered.

use std::fmt;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Sample rate written to the temporary PCM WAV fed to Apple Speech (16 kHz).
pub const WAV_SAMPLE_RATE: u32 = 16_000;

/// Returns `true` when on-device speech transcription is supported on this
/// platform (`macOS`).
pub const fn is_supported() -> bool {
    cfg!(target_os = "macos")
}

/// Local error returned when voice-note transcription cannot complete.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpeechError {
    PermissionDenied,
    Restricted,
    OnDeviceUnavailable,
    NoSpeechDetected,
    UnreadableAudio(String),
    RecognitionFailed(String),
    Unavailable,
}

impl SpeechError {
    /// Short, user-facing inline status message.
    pub fn user_message(&self) -> String {
        match self {
            Self::PermissionDenied => {
                "Speech recognition permission denied. Allow ZapFast in System Settings > Privacy & Security > Speech Recognition."
                    .to_owned()
            }
            Self::Restricted => "Speech recognition is restricted on this Mac.".to_owned(),
            Self::OnDeviceUnavailable => {
                "On-device speech recognition is unavailable for this language.".to_owned()
            }
            Self::NoSpeechDetected => "No speech detected in this voice message.".to_owned(),
            Self::UnreadableAudio(_) => "Could not decode this voice message.".to_owned(),
            Self::RecognitionFailed(detail) if !detail.is_empty() => detail.clone(),
            Self::RecognitionFailed(_) => "Could not transcribe this voice message.".to_owned(),
            Self::Unavailable => "On-device speech transcription is unavailable.".to_owned(),
        }
    }
}

impl fmt::Display for SpeechError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.user_message())
    }
}

/// Downsamples mono 48 kHz `f32` samples (in `[-1.0, 1.0]`) to mono 16 kHz
/// signed 16-bit PCM using a 3-tap box average (exact 48 kHz -> 16 kHz 3:1
/// integer ratio).
pub fn downsample_48k_to_16k_i16(samples_48k: &[f32]) -> Vec<i16> {
    const FACTOR: usize = (crate::voice::RATE / WAV_SAMPLE_RATE) as usize;
    const _: () = assert!(crate::voice::RATE == WAV_SAMPLE_RATE * 3);

    let full_groups = samples_48k.len() / FACTOR;
    let remainder = samples_48k.len() % FACTOR;
    let mut out = Vec::with_capacity(full_groups + usize::from(remainder > 0));

    let to_i16 = |sample: f32| -> i16 {
        let clamped = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        (clamped * 32767.0).round() as i16
    };

    for chunk in samples_48k.as_chunks::<FACTOR>().0 {
        let sum = chunk
            .iter()
            .copied()
            .map(|s| {
                if s.is_finite() {
                    s.clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            })
            .sum::<f32>();
        out.push(to_i16(sum / FACTOR as f32));
    }

    if remainder > 0 {
        let tail = &samples_48k[full_groups * FACTOR..];
        let sum = tail
            .iter()
            .copied()
            .map(|s| {
                if s.is_finite() {
                    s.clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            })
            .sum::<f32>();
        out.push(to_i16(sum / tail.len() as f32));
    }

    out
}

/// Writes mono 16 kHz 16-bit PCM samples as a canonical 44-byte-header RIFF
/// WAVE file to `out`.
pub fn write_pcm16_wav(samples_16k: &[i16], out: &mut impl Write) -> Result<(), String> {
    if samples_16k.is_empty() {
        return Err("audio clip is empty".to_owned());
    }
    let data_bytes = samples_16k
        .len()
        .checked_mul(2)
        .and_then(|bytes| u32::try_from(bytes).ok())
        .ok_or_else(|| "audio clip exceeds WAV size limit".to_owned())?;
    let riff_size = data_bytes
        .checked_add(36)
        .ok_or_else(|| "audio clip exceeds WAV size limit".to_owned())?;

    let channels: u16 = 1;
    let bits_per_sample: u16 = 16;
    let block_align: u16 = channels * (bits_per_sample / 8);
    let byte_rate: u32 = WAV_SAMPLE_RATE * u32::from(block_align);

    let mut header = [0u8; 44];
    header[0..4].copy_from_slice(b"RIFF");
    header[4..8].copy_from_slice(&riff_size.to_le_bytes());
    header[8..12].copy_from_slice(b"WAVE");
    header[12..16].copy_from_slice(b"fmt ");
    header[16..20].copy_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    header[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM format tag
    header[22..24].copy_from_slice(&channels.to_le_bytes());
    header[24..28].copy_from_slice(&WAV_SAMPLE_RATE.to_le_bytes());
    header[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    header[32..34].copy_from_slice(&block_align.to_le_bytes());
    header[34..36].copy_from_slice(&bits_per_sample.to_le_bytes());
    header[36..40].copy_from_slice(b"data");
    header[40..44].copy_from_slice(&data_bytes.to_le_bytes());

    out.write_all(&header)
        .map_err(|err| format!("failed to write WAV header: {err}"))?;
    let mut pcm_bytes = Vec::with_capacity(samples_16k.len().min(4096) * 2);
    for chunk in samples_16k.chunks(4096) {
        pcm_bytes.clear();
        for &sample in chunk {
            pcm_bytes.extend_from_slice(&sample.to_le_bytes());
        }
        out.write_all(&pcm_bytes)
            .map_err(|err| format!("failed to write WAV samples: {err}"))?;
    }
    out.flush()
        .map_err(|err| format!("failed to flush WAV file: {err}"))
}

/// Downsamples mono 48 kHz `f32` PCM and writes a 16 kHz mono 16-bit WAV.
pub fn write_pcm16_wav_from_48k(samples_48k: &[f32], out: &mut impl Write) -> Result<(), String> {
    let pcm = downsample_48k_to_16k_i16(samples_48k);
    write_pcm16_wav(&pcm, out)
}

/// RAII guard owning a private temporary `.wav` file inside
/// [`std::env::temp_dir`]. The file is unlinked immediately on drop.
#[derive(Debug)]
pub struct TempWavGuard {
    path: PathBuf,
}

impl TempWavGuard {
    /// Creates a new private `.wav` file inside `std::env::temp_dir()` from
    /// mono 48 kHz `f32` PCM samples.
    pub fn from_48k_pcm(samples_48k: &[f32]) -> Result<Self, String> {
        let pcm = downsample_48k_to_16k_i16(samples_48k);
        Self::from_16k_pcm(&pcm)
    }

    /// Creates a new private `.wav` file inside `std::env::temp_dir()` from
    /// mono 16 kHz `i16` PCM samples.
    pub fn from_16k_pcm(samples_16k: &[i16]) -> Result<Self, String> {
        if samples_16k.is_empty() {
            return Err("audio clip is empty".to_owned());
        }
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir();
        let pid = std::process::id();

        let mut last_err = None;
        for _ in 0..16 {
            let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let mut nonce = [0u8; 8];
            let _ = getrandom::fill(&mut nonce);
            let rand_hex = u64::from_le_bytes(nonce);
            let path = dir.join(format!("zapfast-speech-{pid}-{seq}-{rand_hex:016x}.wav"));

            let mut opts = std::fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            match opts.open(&path) {
                Ok(mut file) => {
                    let guard = Self { path };
                    if let Err(err) = write_pcm16_wav(samples_16k, &mut file) {
                        drop(file);
                        drop(guard);
                        return Err(err);
                    }
                    return Ok(guard);
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                    last_err = Some(err);
                    continue;
                }
                Err(err) => return Err(format!("could not create temporary WAV: {err}")),
            }
        }
        Err(format!(
            "could not allocate unique temporary WAV path: {:?}",
            last_err
        ))
    }

    /// Path to the temporary `.wav` file on disk.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempWavGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Decodes a downloaded voice note (`.ogg`/Opus or other format supported by
/// `crate::audio::decode_file`) into a RAII-guarded temporary 16 kHz mono WAV.
pub fn decode_audio_to_temp_wav(path: &Path) -> Result<TempWavGuard, SpeechError> {
    if !path.is_file() {
        return Err(SpeechError::UnreadableAudio(
            "audio file is missing".to_owned(),
        ));
    }
    let samples_48k = crate::audio::decode_file(path).map_err(SpeechError::UnreadableAudio)?;
    if samples_48k.is_empty() {
        return Err(SpeechError::UnreadableAudio(
            "decoded audio is empty".to_owned(),
        ));
    }
    TempWavGuard::from_48k_pcm(&samples_48k).map_err(SpeechError::UnreadableAudio)
}

/// Runs strictly on-device Apple Speech recognition on a downloaded voice note
/// file. Must be called from a background worker thread (never the UI thread).
pub fn transcribe_audio_file(path: &Path) -> Result<String, SpeechError> {
    imp::transcribe_audio_file(path)
}

#[cfg(target_os = "macos")]
mod imp {
    use std::ffi::c_void;
    use std::path::Path;
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::{Duration, Instant};

    use objc2::rc::{Retained, autoreleasepool};
    use objc2::runtime::{AnyClass, AnyObject, Bool, NSObject, NSObjectProtocol};
    use objc2::{AnyThread, DefinedClass, class, define_class, msg_send, sel};
    use objc2_foundation::NSString;

    use super::{SpeechError, decode_audio_to_temp_wav};

    /// `SFSpeechRecognizerAuthorizationStatus` (`<Speech/SFSpeechRecognizer.h>`).
    const AUTH_NOT_DETERMINED: isize = 0;
    const AUTH_DENIED: isize = 1;
    const AUTH_RESTRICTED: isize = 2;
    const AUTH_AUTHORIZED: isize = 3;

    /// Apple Speech error codes documented in `<Speech/SFSpeechRecognitionTask.h>`.
    const ERR_ASSETS_NOT_INSTALLED: isize = 102;
    const ERR_DICTATION_DISABLED: isize = 201;
    const ERR_NO_SPEECH_DETECTED: isize = 1110;
    const ERR_NOT_AUTHORIZED: isize = 1700;

    /// Wait bound for the macOS TCC permission sheet.
    const AUTH_TIMEOUT: Duration = Duration::from_secs(60);
    /// Wait bound for on-device recognition of one voice note.
    const RECOGNITION_TIMEOUT: Duration = Duration::from_secs(90);

    /// Clang Block ABI flag indicating `copy_helper` and `dispose_helper` are present.
    const BLOCK_HAS_COPY_DISPOSE: i32 = 1 << 25;

    #[link(name = "Speech", kind = "framework")]
    unsafe extern "C" {}

    #[link(name = "Foundation", kind = "framework")]
    unsafe extern "C" {}

    unsafe extern "C" {
        /// Address of Objective-C's stack block class symbol in `libSystem`.
        static _NSConcreteStackBlock: c_void;
    }

    /// Serializes Apple Speech recognition tasks so concurrent transcriptions
    /// never trigger `kAFAssistantErrorDomain` code 1100 (active instance clash).
    static SPEECH_LOCK: Mutex<()> = Mutex::new(());

    /// Wrapper with Objective-C block type encoding (`@?`) so `objc2`'s
    /// debug-mode method-encoding verification matches `void (^)(NSInteger)`.
    #[repr(transparent)]
    #[derive(Clone, Copy)]
    struct ObjcBlockPtr(*const c_void);

    // SAFETY: An Objective-C block pointer has runtime encoding `@?` (`Encoding::Block`).
    unsafe impl objc2::encode::Encode for ObjcBlockPtr {
        const ENCODING: objc2::encode::Encoding = objc2::encode::Encoding::Block;
    }

    // =========================================================================
    // Authorization block (Clang Block ABI)
    // =========================================================================

    struct AuthWaiter {
        status: Mutex<Option<isize>>,
        ready: Condvar,
    }

    impl AuthWaiter {
        fn new() -> Self {
            Self {
                status: Mutex::new(None),
                ready: Condvar::new(),
            }
        }

        fn complete(&self, status: isize) {
            let mut guard = self.status.lock().unwrap_or_else(|p| p.into_inner());
            *guard = Some(status);
            self.ready.notify_all();
        }

        fn wait(&self, timeout: Duration) -> Option<isize> {
            let deadline = Instant::now() + timeout;
            let mut guard = self.status.lock().unwrap_or_else(|p| p.into_inner());
            while guard.is_none() {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                let (next, res) = self
                    .ready
                    .wait_timeout(guard, remaining)
                    .unwrap_or_else(|p| p.into_inner());
                guard = next;
                if res.timed_out() {
                    break;
                }
            }
            *guard
        }
    }

    /// Read by Clang's Objective-C block runtime across FFI.
    #[allow(dead_code)]
    #[repr(C)]
    struct AuthBlockDescriptor {
        reserved: usize,
        size: usize,
        copy_helper: unsafe extern "C" fn(dst: *mut c_void, src: *const c_void),
        dispose_helper: unsafe extern "C" fn(src: *mut c_void),
    }

    /// Read by Clang's Objective-C block runtime across FFI.
    #[allow(dead_code)]
    #[repr(C)]
    struct AuthBlock {
        isa: *const c_void,
        flags: i32,
        reserved: i32,
        invoke: unsafe extern "C" fn(block: *const AuthBlock, status: isize),
        descriptor: *const AuthBlockDescriptor,
        waiter: *const AuthWaiter,
    }

    unsafe extern "C" fn auth_block_copy(dst: *mut c_void, src: *const c_void) {
        // SAFETY: Clang's block runtime passes aligned `AuthBlock` pointers.
        unsafe {
            let src_block = &*src.cast::<AuthBlock>();
            let dst_block = &mut *dst.cast::<AuthBlock>();
            Arc::increment_strong_count(src_block.waiter);
            dst_block.waiter = src_block.waiter;
        }
    }

    unsafe extern "C" fn auth_block_dispose(src: *mut c_void) {
        // SAFETY: Called once when the heap-copied block is released, matching
        // `Arc::increment_strong_count` in `auth_block_copy`.
        unsafe {
            let block = &*src.cast::<AuthBlock>();
            Arc::decrement_strong_count(block.waiter);
        }
    }

    unsafe extern "C" fn auth_block_invoke(block: *const AuthBlock, status: isize) {
        // SAFETY: `waiter` is kept alive either by the stack `Arc` (if invoked
        // synchronously) or by the `Arc` strong count taken in `auth_block_copy`.
        unsafe {
            let waiter = &*(*block).waiter;
            waiter.complete(status);
        }
    }

    static AUTH_BLOCK_DESCRIPTOR: AuthBlockDescriptor = AuthBlockDescriptor {
        reserved: 0,
        size: std::mem::size_of::<AuthBlock>(),
        copy_helper: auth_block_copy,
        dispose_helper: auth_block_dispose,
    };

    fn ensure_authorization(recognizer_cls: &AnyClass) -> Result<(), SpeechError> {
        // SAFETY: `+authorizationStatus` is a standard class method on `SFSpeechRecognizer`.
        let status: isize = unsafe { msg_send![recognizer_cls, authorizationStatus] };
        let resolved = match status {
            AUTH_AUTHORIZED => return Ok(()),
            AUTH_DENIED => return Err(SpeechError::PermissionDenied),
            AUTH_RESTRICTED => return Err(SpeechError::Restricted),
            AUTH_NOT_DETERMINED => {
                let waiter = Arc::new(AuthWaiter::new());
                let block = AuthBlock {
                    isa: &raw const _NSConcreteStackBlock,
                    flags: BLOCK_HAS_COPY_DISPOSE,
                    reserved: 0,
                    invoke: auth_block_invoke,
                    descriptor: &raw const AUTH_BLOCK_DESCRIPTOR,
                    waiter: Arc::as_ptr(&waiter),
                };
                let block_ptr = ObjcBlockPtr((&raw const block).cast::<c_void>());
                // SAFETY: `block` conforms to the Clang Block ABI for
                // `void (^)(SFSpeechRecognizerAuthorizationStatus)` and stays
                // valid on the stack for the duration of this call; if Speech
                // copies it to the heap, `auth_block_copy` retains `waiter`.
                unsafe {
                    let _: () = msg_send![recognizer_cls, requestAuthorization: block_ptr];
                }
                waiter.wait(AUTH_TIMEOUT).unwrap_or(AUTH_DENIED)
            }
            _ => AUTH_DENIED,
        };

        match resolved {
            AUTH_AUTHORIZED => Ok(()),
            AUTH_RESTRICTED => Err(SpeechError::Restricted),
            _ => Err(SpeechError::PermissionDenied),
        }
    }

    // =========================================================================
    // SFSpeechRecognitionTaskDelegate
    // =========================================================================

    struct RecognitionState {
        final_text: Option<String>,
        hypothesis: Option<String>,
        outcome: Option<Result<String, SpeechError>>,
    }

    struct RecognitionWaiter {
        state: Mutex<RecognitionState>,
        done: Condvar,
    }

    impl RecognitionWaiter {
        fn new() -> Self {
            Self {
                state: Mutex::new(RecognitionState {
                    final_text: None,
                    hypothesis: None,
                    outcome: None,
                }),
                done: Condvar::new(),
            }
        }

        fn set_hypothesis(&self, text: String) {
            let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
            guard.hypothesis = Some(text);
        }

        fn set_final_text(&self, text: String) {
            let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
            guard.final_text = Some(text);
        }

        fn finish_success(&self) {
            let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if guard.outcome.is_none() {
                let text = guard
                    .final_text
                    .take()
                    .or_else(|| guard.hypothesis.take())
                    .unwrap_or_default();
                let trimmed = text.trim().to_owned();
                guard.outcome = Some(if trimmed.is_empty() {
                    Err(SpeechError::NoSpeechDetected)
                } else {
                    Ok(trimmed)
                });
                self.done.notify_all();
            }
        }

        fn finish_error(&self, err: SpeechError) {
            let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if guard.outcome.is_none() {
                guard.outcome = Some(Err(err));
                self.done.notify_all();
            }
        }

        fn wait(&self, timeout: Duration) -> Option<Result<String, SpeechError>> {
            let deadline = Instant::now() + timeout;
            let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
            while guard.outcome.is_none() {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                let (next, res) = self
                    .done
                    .wait_timeout(guard, remaining)
                    .unwrap_or_else(|p| p.into_inner());
                guard = next;
                if res.timed_out() {
                    break;
                }
            }
            guard.outcome.take()
        }
    }

    fn formatted_string_of(transcription: &AnyObject) -> Option<String> {
        // SAFETY: `formattedString` returns an `NSString *` on `SFTranscription`.
        let text: *mut NSString = unsafe { msg_send![transcription, formattedString] };
        if text.is_null() {
            return None;
        }
        // SAFETY: `text` is a valid autoreleased `NSString`.
        Some(unsafe { (&*text).to_string() })
    }

    fn extract_task_error(task: &AnyObject) -> Option<SpeechError> {
        // SAFETY: `error` returns a nullable `NSError *` on `SFSpeechRecognitionTask`.
        let err: *mut AnyObject = unsafe { msg_send![task, error] };
        if err.is_null() {
            return None;
        }
        // SAFETY: `code` returns `NSInteger` and `localizedDescription` returns `NSString *`.
        let code: isize = unsafe { msg_send![err, code] };
        let mapped = match code {
            ERR_NO_SPEECH_DETECTED => SpeechError::NoSpeechDetected,
            ERR_ASSETS_NOT_INSTALLED | ERR_DICTATION_DISABLED => SpeechError::OnDeviceUnavailable,
            ERR_NOT_AUTHORIZED => SpeechError::PermissionDenied,
            _ => {
                let desc: *mut NSString = unsafe { msg_send![err, localizedDescription] };
                let detail = if desc.is_null() {
                    "Speech recognition failed".to_owned()
                } else {
                    // SAFETY: `desc` is a valid autoreleased `NSString`.
                    unsafe { (&*desc).to_string() }
                };
                SpeechError::RecognitionFailed(detail)
            }
        };
        Some(mapped)
    }

    struct SpeechDelegateIvars {
        waiter: Arc<RecognitionWaiter>,
    }

    define_class!(
        // SAFETY:
        // - `NSObject` has no subclassing requirements.
        // - `SpeechTaskDelegate` does not implement `Drop`.
        #[unsafe(super(NSObject))]
        #[ivars = SpeechDelegateIvars]
        struct SpeechTaskDelegate;

        impl SpeechTaskDelegate {
            #[unsafe(method(speechRecognitionTask:didHypothesizeTranscription:))]
            fn did_hypothesize(
                &self,
                _task: Option<&AnyObject>,
                transcription: Option<&AnyObject>,
            ) {
                if let Some(transcription) = transcription
                    && let Some(text) = formatted_string_of(transcription)
                    && !text.is_empty()
                {
                    self.ivars().waiter.set_hypothesis(text);
                }
            }

            #[unsafe(method(speechRecognitionTask:didFinishRecognition:))]
            fn did_finish_recognition(
                &self,
                _task: Option<&AnyObject>,
                result: Option<&AnyObject>,
            ) {
                if let Some(result) = result {
                    // SAFETY: `bestTranscription` returns an `SFTranscription *`.
                    let best: *mut AnyObject = unsafe { msg_send![result, bestTranscription] };
                    // SAFETY: `best` is a valid `SFTranscription` when non-null.
                    if let Some(best) = unsafe { best.as_ref() }
                        && let Some(text) = formatted_string_of(best)
                    {
                        self.ivars().waiter.set_final_text(text);
                    }
                }
            }

            #[unsafe(method(speechRecognitionTaskWasCancelled:))]
            fn was_cancelled(&self, _task: Option<&AnyObject>) {
                self.ivars()
                    .waiter
                    .finish_error(SpeechError::RecognitionFailed(
                        "Transcription was cancelled.".to_owned(),
                    ));
            }

            #[unsafe(method(speechRecognitionTask:didFinishSuccessfully:))]
            fn did_finish_successfully(&self, task: Option<&AnyObject>, successfully: Bool) {
                if successfully.as_bool() {
                    self.ivars().waiter.finish_success();
                } else {
                    let err = task
                        .and_then(extract_task_error)
                        .unwrap_or_else(|| {
                            SpeechError::RecognitionFailed(
                                "Speech recognition failed.".to_owned(),
                            )
                        });
                    self.ivars().waiter.finish_error(err);
                }
            }
        }

        unsafe impl NSObjectProtocol for SpeechTaskDelegate {}
    );

    // SAFETY: `SpeechTaskDelegate`'s only ivar is `Arc<RecognitionWaiter>` (`Send + Sync`).
    unsafe impl Send for SpeechTaskDelegate {}
    unsafe impl Sync for SpeechTaskDelegate {}

    impl SpeechTaskDelegate {
        fn new(waiter: Arc<RecognitionWaiter>) -> Retained<Self> {
            let this = Self::alloc().set_ivars(SpeechDelegateIvars { waiter });
            // SAFETY: `NSObject`'s designated `init` on a freshly allocated instance.
            unsafe { msg_send![super(this), init] }
        }
    }

    pub fn transcribe_audio_file(path: &Path) -> Result<String, SpeechError> {
        if !path.is_file() {
            return Err(SpeechError::UnreadableAudio(
                "audio file is unavailable".to_owned(),
            ));
        }

        let _speech_guard = SPEECH_LOCK.lock().unwrap_or_else(|p| p.into_inner());

        autoreleasepool(|_pool| {
            let Some(recognizer_cls) = AnyClass::get(c"SFSpeechRecognizer") else {
                return Err(SpeechError::Unavailable);
            };
            let Some(request_cls) = AnyClass::get(c"SFSpeechURLRecognitionRequest") else {
                return Err(SpeechError::Unavailable);
            };

            ensure_authorization(recognizer_cls)?;

            // SAFETY: Allocates and initializes an `SFSpeechRecognizer` for the
            // user's current locale.
            let recognizer: Option<Retained<AnyObject>> = unsafe {
                let raw: *mut AnyObject = msg_send![recognizer_cls, alloc];
                let init: *mut AnyObject = msg_send![raw, init];
                Retained::from_raw(init)
            };
            let Some(recognizer) = recognizer else {
                return Err(SpeechError::OnDeviceUnavailable);
            };

            // Strictly require on-device recognition before touching audio or
            // starting any task. Apple documents that `requiresOnDeviceRecognition`
            // is only honored when `supportsOnDeviceRecognition` is YES.
            // SAFETY: Standard properties on `SFSpeechRecognizer`.
            let supports_on_device: Bool =
                unsafe { msg_send![&*recognizer, supportsOnDeviceRecognition] };
            if !supports_on_device.as_bool() {
                return Err(SpeechError::OnDeviceUnavailable);
            }
            let available: Bool = unsafe { msg_send![&*recognizer, isAvailable] };
            if !available.as_bool() {
                return Err(SpeechError::OnDeviceUnavailable);
            }

            // Deliver delegate callbacks on a background queue so waiting here
            // never deadlocks on the main thread.
            let op_queue_cls = class!(NSOperationQueue);
            // SAFETY: Allocates and initializes a background `NSOperationQueue`.
            let queue: Option<Retained<AnyObject>> = unsafe {
                let raw: *mut AnyObject = msg_send![op_queue_cls, alloc];
                let init: *mut AnyObject = msg_send![raw, init];
                Retained::from_raw(init)
            };
            if let Some(ref queue) = queue {
                // SAFETY: `setQueue:` is a standard `SFSpeechRecognizer` property.
                unsafe {
                    let _: () = msg_send![&*recognizer, setQueue: &**queue];
                }
            }

            // Decode the `.ogg`/audio voice note into a RAII-guarded temp `.wav`.
            let temp_wav = decode_audio_to_temp_wav(path)?;
            let Some(wav_str) = temp_wav.path().to_str() else {
                return Err(SpeechError::UnreadableAudio(
                    "temporary WAV path is not valid UTF-8".to_owned(),
                ));
            };
            let ns_path = NSString::from_str(wav_str);
            let url_cls = class!(NSURL);
            // SAFETY: Creates an autoreleased file `NSURL`.
            let url: *mut AnyObject = unsafe { msg_send![url_cls, fileURLWithPath: &*ns_path] };
            if url.is_null() {
                return Err(SpeechError::UnreadableAudio(
                    "could not create file URL for temporary WAV".to_owned(),
                ));
            }

            // SAFETY: Allocates and initializes `SFSpeechURLRecognitionRequest`.
            let request: Option<Retained<AnyObject>> = unsafe {
                let raw: *mut AnyObject = msg_send![request_cls, alloc];
                let init: *mut AnyObject = msg_send![raw, initWithURL: url];
                Retained::from_raw(init)
            };
            let Some(request) = request else {
                return Err(SpeechError::RecognitionFailed(
                    "Could not create speech recognition request.".to_owned(),
                ));
            };

            // Strictly force on-device recognition; never allow cloud fallback.
            // SAFETY: Standard properties on `SFSpeechRecognitionRequest`.
            unsafe {
                let _: () = msg_send![&*request, setRequiresOnDeviceRecognition: Bool::YES];
                let _: () = msg_send![&*request, setShouldReportPartialResults: Bool::NO];
                let has_punct: Bool =
                    msg_send![&*request, respondsToSelector: sel!(setAddsPunctuation:)];
                if has_punct.as_bool() {
                    let _: () = msg_send![&*request, setAddsPunctuation: Bool::YES];
                }
            }
            // Belt-and-suspenders verification that on-device mode stuck.
            let enforced: Bool = unsafe { msg_send![&*request, requiresOnDeviceRecognition] };
            if !enforced.as_bool() {
                return Err(SpeechError::OnDeviceUnavailable);
            }

            let waiter = Arc::new(RecognitionWaiter::new());
            let delegate = SpeechTaskDelegate::new(Arc::clone(&waiter));
            let delegate_ref: &NSObject = &delegate;

            // SAFETY: Starts recognition with our retained delegate; Apple
            // documents that the task does not retain its delegate, so we keep
            // `delegate` alive until after `task` finishes and is dropped.
            let task: Option<Retained<AnyObject>> = unsafe {
                msg_send![
                    &*recognizer,
                    recognitionTaskWithRequest: &*request,
                    delegate: delegate_ref
                ]
            };
            let Some(task) = task else {
                return Err(SpeechError::RecognitionFailed(
                    "Could not start speech recognition task.".to_owned(),
                ));
            };

            let result = match waiter.wait(RECOGNITION_TIMEOUT) {
                Some(outcome) => outcome,
                None => {
                    // SAFETY: Cancels a timed-out recognition task cleanly.
                    unsafe {
                        let _: () = msg_send![&*task, cancel];
                    }
                    Err(SpeechError::RecognitionFailed(
                        "Transcription timed out.".to_owned(),
                    ))
                }
            };

            drop(task);
            drop(delegate);
            drop(request);
            drop(recognizer);
            drop(queue);
            drop(temp_wav);
            result
        })
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use std::path::Path;

    use super::SpeechError;

    pub fn transcribe_audio_file(_path: &Path) -> Result<String, SpeechError> {
        Err(SpeechError::Unavailable)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcm_to_wav_writes_valid_16khz_mono_16bit_header_and_samples() {
        // 300 samples at 48 kHz -> 100 samples at 16 kHz.
        let mut samples_48k = Vec::with_capacity(300);
        for i in 0..100 {
            let val = if i == 0 {
                1.0
            } else if i == 1 {
                -1.0
            } else if i == 2 {
                0.0
            } else if i == 3 {
                f32::NAN
            } else if i == 4 {
                2.5 // clamped to 1.0
            } else {
                0.5
            };
            samples_48k.extend_from_slice(&[val, val, val]);
        }

        let mut wav = Vec::new();
        write_pcm16_wav_from_48k(&samples_48k, &mut wav).expect("writes WAV");

        assert_eq!(wav.len(), 44 + 100 * 2);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(wav[4..8].try_into().unwrap()), 36 + 200);
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[12..16], b"fmt ");
        assert_eq!(u32::from_le_bytes(wav[16..20].try_into().unwrap()), 16);
        assert_eq!(u16::from_le_bytes(wav[20..22].try_into().unwrap()), 1); // PCM
        assert_eq!(u16::from_le_bytes(wav[22..24].try_into().unwrap()), 1); // Mono
        assert_eq!(
            u32::from_le_bytes(wav[24..28].try_into().unwrap()),
            WAV_SAMPLE_RATE
        );
        assert_eq!(u32::from_le_bytes(wav[28..32].try_into().unwrap()), 32_000);
        assert_eq!(u16::from_le_bytes(wav[32..34].try_into().unwrap()), 2);
        assert_eq!(u16::from_le_bytes(wav[34..36].try_into().unwrap()), 16);
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()), 200);

        let sample = |idx: usize| -> i16 {
            let off = 44 + idx * 2;
            i16::from_le_bytes([wav[off], wav[off + 1]])
        };
        assert_eq!(sample(0), 32767);
        assert_eq!(sample(1), -32767);
        assert_eq!(sample(2), 0);
        assert_eq!(sample(3), 0); // NaN sanitized
        assert_eq!(sample(4), 32767); // clamped
        assert!((sample(5) - 16384).abs() <= 1);
    }

    #[test]
    fn empty_pcm_is_rejected_by_wav_writer() {
        let mut wav = Vec::new();
        assert!(write_pcm16_wav(&[], &mut wav).is_err());
        assert!(write_pcm16_wav_from_48k(&[], &mut wav).is_err());
        assert!(TempWavGuard::from_48k_pcm(&[]).is_err());
    }

    #[test]
    fn temp_wav_guard_creates_private_file_and_deletes_on_drop() {
        let samples: Vec<f32> = (0..4800).map(|i| ((i as f32) * 0.05).sin() * 0.4).collect();
        let path = {
            let guard = TempWavGuard::from_48k_pcm(&samples).expect("creates temp wav");
            let path = guard.path().to_path_buf();
            assert!(path.is_file(), "temp wav should exist while guard is alive");
            assert!(
                path.starts_with(std::env::temp_dir()),
                "temp wav must live in temp_dir"
            );
            assert_eq!(path.extension().and_then(|e| e.to_str()), Some("wav"));
            let bytes = std::fs::read(&path).expect("reads temp wav");
            assert_eq!(&bytes[0..4], b"RIFF");
            assert_eq!(bytes.len(), 44 + 1600 * 2);
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
                assert_eq!(mode, 0o600, "temp wav must be owner-only readable");
            }
            path
        };
        assert!(
            !path.exists(),
            "temp wav must be removed immediately on drop"
        );
    }

    #[test]
    fn decode_ogg_opus_to_temp_wav_and_reject_invalid_audio() {
        let dir = tempfile::tempdir().expect("tempdir");

        // Valid OGG/Opus voice note round-trips to a 16 kHz WAV and cleans up on drop.
        let tone: Vec<f32> = (0..crate::voice::RATE as usize / 2)
            .map(|i| {
                (i as f32 * 440.0 * std::f32::consts::TAU / crate::voice::RATE as f32).sin() * 0.5
            })
            .collect();
        let ogg_bytes = crate::voice::encode(&tone).expect("encodes opus");
        let ogg_path = dir.path().join("voice.ogg");
        std::fs::write(&ogg_path, &ogg_bytes).expect("writes ogg");

        let wav_path = {
            let guard = decode_audio_to_temp_wav(&ogg_path).expect("decodes ogg to temp wav");
            let p = guard.path().to_path_buf();
            assert!(p.is_file());
            let bytes = std::fs::read(&p).expect("reads wav");
            assert_eq!(&bytes[0..4], b"RIFF");
            assert_eq!(&bytes[8..12], b"WAVE");
            assert!(bytes.len() > 44 + 8_000, "half-second 16 kHz PCM expected");
            p
        };
        assert!(!wav_path.exists(), "temp wav deleted on drop");

        // Missing file -> UnreadableAudio.
        let missing = dir.path().join("does-not-exist.ogg");
        assert!(matches!(
            decode_audio_to_temp_wav(&missing),
            Err(SpeechError::UnreadableAudio(_))
        ));

        // Corrupt bytes -> UnreadableAudio.
        let corrupt = dir.path().join("corrupt.ogg");
        std::fs::write(&corrupt, b"not valid audio bytes").expect("writes corrupt");
        assert!(matches!(
            decode_audio_to_temp_wav(&corrupt),
            Err(SpeechError::UnreadableAudio(_))
        ));

        // Empty file -> UnreadableAudio.
        let empty = dir.path().join("empty.ogg");
        std::fs::write(&empty, b"").expect("writes empty");
        assert!(matches!(
            decode_audio_to_temp_wav(&empty),
            Err(SpeechError::UnreadableAudio(_))
        ));
    }

    #[test]
    fn macos_packaging_declares_speech_recognition_usage_description() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let plist = std::fs::read_to_string(root.join("packaging/macos/Info.plist"))
            .expect("reads packaging/macos/Info.plist");
        assert!(
            plist.contains("NSSpeechRecognitionUsageDescription"),
            "Info.plist must declare NSSpeechRecognitionUsageDescription"
        );
        let bundle = std::fs::read_to_string(root.join("packaging/macos/bundle.sh"))
            .expect("reads packaging/macos/bundle.sh");
        assert!(
            bundle.contains("NSSpeechRecognitionUsageDescription"),
            "bundle.sh must verify NSSpeechRecognitionUsageDescription"
        );
    }
}
