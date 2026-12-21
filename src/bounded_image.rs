//! A size-bounded replacement for egui_extras' still-image loader.
//!
//! egui_extras' `ImageCrateLoader` decodes a raster image with no size limit:
//! it hands the bytes straight to `image::DynamicImage::from_decoder`, which
//! does not enforce even the `image` crate's own default 512 MiB allocation
//! ceiling (that ceiling is only applied by `ImageReader::decode`, a path the
//! loader never takes). A received message carries an inline `jpeg_thumbnail`
//! whose bytes the sender fully controls, and the tile draws it through this
//! loader the moment the chat opens. A few dozen bytes declaring, say, a
//! 50000x50000 image make the loader reserve gigabytes and abort the process,
//! with no action from the reader beyond opening the chat: a zero-click denial
//! of service. The downloaded full image, shown as a tile through the same
//! loader, has the same exposure.
//!
//! This loader mirrors `ImageCrateLoader` (same background decode and cache)
//! but decodes through `image::Limits`, rejecting a source that would allocate
//! past a ceiling before any pixel buffer is reserved, exactly as
//! [`crate::animation`] already does for downloaded posters. It is installed on
//! top of egui_extras' loaders. egui tries image loaders in reverse insertion
//! order, so the last one added wins: this one takes over the still-raster path
//! (JPEG, PNG, ...).
//!
//! Routing is decided by the bytes' own format, never by the URI extension or
//! the MIME, so a bomb cannot be smuggled past the limit by mislabelling it:
//! only genuine GIF, animated WebP, and content the `image` crate does not
//! recognise at all (SVG), are deferred to egui_extras' own GifLoader,
//! WebPLoader and SvgLoader, which keep rendering those unchanged. Still WebP
//! images are decoded, colour-managed, and bounded right here alongside JPEG
//! and PNG.
//!
//! Decoding within a bound is not the whole of it. The GPU takes no texture
//! with a side past the limit the backend reports, and egui_glow asserts on a
//! larger one, which ends the process: a 6400x2160 screenshot picked to send
//! took ZapFast down on a GPU that takes 4096 (#1087). So nothing decoded here
//! is uploaded past that side. `BoundedImageLoader` scales its own decodes down
//! to it on the decode thread; `FittedImageLoader` sits above every loader and
//! does the same for what the others decode, GIF and WebP among them.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::Poll;

use egui::ColorImage;
use egui::load::{Bytes, BytesPoll, ImageLoadResult, ImageLoader, ImagePoll, LoadError, SizeHint};
use image::{ImageDecoder, ImageFormat};

/// The bound applied before a source is decoded: a per-side pixel cap and a
/// decoded-buffer allowance, both enforced before any buffer is reserved.
#[derive(Clone, Copy)]
struct Bound {
    max_side: u32,
    max_alloc: u64,
}

/// Inline thumbnails (`bytes://`) are tiny by nature, so they get a tight
/// bound that matches [`crate::animation`]'s poster limits. This is the exact
/// zero-click vector (the `jpeg_thumbnail` drawn on opening a chat).
const THUMBNAIL: Bound = Bound {
    max_side: 4096,
    max_alloc: 64 * 1024 * 1024,
};

/// Downloaded full photos (`file://`) get a generous bound: the `image`
/// crate's own default 512 MiB ceiling (the one the egui_extras path skips),
/// plus a per-side cap far above any real photo that still blocks an absurdly
/// thin, long image which would slip under the allocation ceiling.
const PHOTO: Bound = Bound {
    max_side: 30_000,
    max_alloc: 512 * 1024 * 1024,
};

fn bound_for(uri: &str) -> Bound {
    if uri.starts_with("bytes://") {
        THUMBNAIL
    } else {
        PHOTO
    }
}

fn limits(bound: Bound) -> image::Limits {
    let mut limits = image::Limits::no_limits();
    limits.max_image_width = Some(bound.max_side);
    limits.max_image_height = Some(bound.max_side);
    limits.max_alloc = Some(bound.max_alloc);
    limits
}

/// The largest side of a texture the GPU takes, as the backend reports it
/// with each frame. This is what egui_glow asserts on.
fn texture_side(ctx: &egui::Context) -> u32 {
    let side = ctx.input(|input| input.max_texture_side);
    u32::try_from(side).unwrap_or(u32::MAX)
}

type Answer = Poll<Result<Arc<ColorImage>, String>>;

/// One request's place in the cache: what it answers, and which request it
/// is, so that a worker whose request was forgotten and asked for again in
/// the meantime stores nothing over the newer one. A file's URI stays the
/// same when the file is replaced, so that would show the old picture.
#[derive(Clone)]
struct Slot {
    request: u64,
    answer: Answer,
}

type Cache = Arc<Mutex<HashMap<String, Slot>>>;

/// Image work started on threads, kept by URI until it is forgotten.
#[derive(Default)]
struct Work {
    cache: Cache,
    /// Numbers the requests, so that a worker can tell its own place.
    next_request: AtomicU64,
}

impl Work {
    /// Starts `work` on a thread of its own; the URI answers `Pending` until
    /// it is done. The thread's handle is handed back.
    #[cfg(test)]
    fn start(
        &self,
        ctx: &egui::Context,
        uri: &str,
        name: String,
        work: impl FnOnce() -> Result<ColorImage, String> + Send + 'static,
    ) -> std::thread::JoinHandle<()> {
        let request = self.begin(ctx, uri);
        std::thread::Builder::new()
            .name(name)
            .spawn(move || request.finish(work()))
            .expect("failed to spawn image thread")
    }

    /// Takes a place for a new request for the URI, which answers `Pending`
    /// until the request is finished.
    fn begin(&self, ctx: &egui::Context, uri: &str) -> Request {
        let request = self.next_request.fetch_add(1, Ordering::Relaxed);
        self.locked().insert(
            uri.to_owned(),
            Slot {
                request,
                answer: Poll::Pending,
            },
        );
        Request {
            ctx: ctx.clone(),
            cache: Arc::clone(&self.cache),
            uri: uri.to_owned(),
            request,
        }
    }

    /// What the URI answers now, if its work has been started.
    fn answer(&self, uri: &str) -> Option<ImageLoadResult> {
        self.locked()
            .get(uri)
            .cloned()
            .map(|slot| match slot.answer {
                Poll::Ready(Ok(image)) => Ok(ImagePoll::Ready { image }),
                Poll::Ready(Err(err)) => Err(LoadError::Loading(err)),
                Poll::Pending => Ok(ImagePoll::Pending { size: None }),
            })
    }

    fn locked(&self) -> MutexGuard<'_, HashMap<String, Slot>> {
        self.cache
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn byte_size(&self) -> usize {
        self.locked()
            .values()
            .map(|slot| match &slot.answer {
                Poll::Ready(Ok(image)) => std::mem::size_of_val(image.pixels()),
                Poll::Ready(Err(err)) => err.len(),
                Poll::Pending => 0,
            })
            .sum()
    }

    fn has_pending(&self) -> bool {
        self.locked().values().any(|slot| slot.answer.is_pending())
    }
}

/// A request [`Work::begin`] took a place for, to be finished on whichever
/// thread does the work.
struct Request {
    ctx: egui::Context,
    cache: Cache,
    uri: String,
    request: u64,
}

impl Request {
    fn finish(self, result: Result<ColorImage, String>) {
        let result = result.map(Arc::new);
        // The draw site may have forgotten the image while it worked, or
        // asked for it again and started a newer worker: only the place this
        // request still holds is waiting for the result.
        let repaint = {
            let mut cache = self
                .cache
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            match cache.entry(self.uri) {
                Entry::Occupied(mut entry) if entry.get().request == self.request => {
                    entry.get_mut().answer = Poll::Ready(result);
                    true
                }
                _ => false,
            }
        };
        if repaint {
            self.ctx.request_repaint();
        }
    }
}

/// The scheme of a picture decoded at the size it is shown at
/// ([`scaled_uri`]): `zapfast-scaled://<width>x<height>/<file URI>`.
const SCALED: &str = "zapfast-scaled://";

/// The scheme of a PDF first-page thumbnail rendered off the UI thread
/// ([`pdf_thumb_uri`]): `zapfast-pdf://<max_edge>/<file URI>`.
const PDF_THUMB: &str = "zapfast-pdf://";

/// Scaled boxes round up to this many pixels a side, so a window resized by a
/// few points reuses the texture it has.
const SCALE_STEP: u32 = 64;

/// The URI of the picture at `path`, decoded no larger than it takes to cover
/// `size` points at `pixels_per_point` on both sides (as a crop that fills
/// the box needs) instead of at full resolution: a phone photo is 48 MB of
/// pixels decoded whole, and a bubble shows a few hundred thousand of them.
/// The texture still reports the picture's own size, so layout is unchanged.
///
/// GIF, WebP and SVG files keep their plain URI: egui animates the first two
/// by their extension, and only egui_extras' loader draws the third.
pub fn scaled_uri(path: &std::path::Path, size: egui::Vec2, pixels_per_point: f32) -> String {
    let file = crate::util::image_uri(path);
    let keep = path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            ["gif", "webp", "svg"]
                .iter()
                .any(|kept| extension.eq_ignore_ascii_case(kept))
        });
    if keep {
        return file;
    }
    let side = |points: f32| {
        let pixels = (points * pixels_per_point).ceil().clamp(1.0, 65_536.0) as u32;
        pixels.div_ceil(SCALE_STEP) * SCALE_STEP
    };
    format!("{SCALED}{}x{}/{file}", side(size.x), side(size.y))
}

/// The URI of a downloaded PDF's first-page thumbnail rendered at up to
/// `max_edge` pixels on its longest side (macOS CoreGraphics).
pub fn pdf_thumb_uri(path: &std::path::Path, max_edge: u32) -> String {
    let clamped = max_edge.clamp(64, 2048);
    let step = clamped.div_ceil(SCALE_STEP) * SCALE_STEP;
    format!("{PDF_THUMB}{step}/{}", crate::util::image_uri(path))
}

/// The file URI an image URI reads: itself, or the file of a [`scaled_uri`]
/// or [`pdf_thumb_uri`].
pub fn file_of(uri: &str) -> &str {
    if let Some((_, file)) = parse_scaled(uri) {
        file
    } else if let Some((_, file)) = parse_pdf_thumb(uri) {
        file
    } else {
        uri
    }
}

/// The box and the file URI of a [`scaled_uri`].
fn parse_scaled(uri: &str) -> Option<([u32; 2], &str)> {
    let (size, file) = uri.strip_prefix(SCALED)?.split_once('/')?;
    let (width, height) = size.split_once('x')?;
    Some(([width.parse().ok()?, height.parse().ok()?], file))
}

/// The max edge and file URI of a [`pdf_thumb_uri`].
fn parse_pdf_thumb(uri: &str) -> Option<(u32, &str)> {
    let (edge, file) = uri.strip_prefix(PDF_THUMB)?.split_once('/')?;
    Some((edge.parse().ok()?, file))
}

/// Installs egui_extras' loaders, the bounded loader on top of them, and a
/// loader on top of both that keeps what they decode inside the largest
/// texture the backend takes.
///
/// Call this in place of [`egui_extras::install_image_loaders`].
pub fn install(ctx: &egui::Context) {
    egui_extras::install_image_loaders(ctx);
    if !ctx.is_loader_installed(BoundedImageLoader::ID) {
        ctx.add_image_loader(Arc::new(BoundedImageLoader::default()));
    }
    if !ctx.is_loader_installed(FittedImageLoader::ID) {
        // egui tries the loader added last first, so this one answers first
        // and sees what each of the others decodes.
        let below = ctx.loaders().image.lock().clone();
        ctx.add_image_loader(Arc::new(FittedImageLoader {
            below,
            work: Work::default(),
        }));
    }
}

#[derive(Default)]
struct BoundedImageLoader {
    work: Work,
}

/// Priority lane for [`Decoders`]: tiny archive thumbnails jump ahead of
/// full-resolution photo decodes so galleries and chat lists never stall behind
/// 12 MP decodes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DecodePriority {
    Fast,
    Normal,
}

impl BoundedImageLoader {
    const ID: &'static str = concat!(module_path!(), "::BoundedImageLoader");

    fn spawn_decode(
        &self,
        ctx: &egui::Context,
        uri: &str,
        bound: Bound,
        cover: Option<[u32; 2]>,
        bytes: &Bytes,
        side: u32,
    ) {
        let bytes = bytes.clone();
        let request = self.work.begin(ctx, uri);
        let ctx = ctx.clone();
        let uri = uri.to_owned();
        let priority = if bound.max_side <= THUMBNAIL.max_side
            || cover.is_some_and(|[w, h]| w.max(h) <= 384)
        {
            DecodePriority::Fast
        } else {
            DecodePriority::Normal
        };
        decode_later_with_priority(
            priority,
            Box::new(move |scratch| {
                let result = decode_into(&bytes, bound, cover, side, scratch);
                if let Ok(image) = &result {
                    crate::image_cache::sized(&ctx, &uri, std::mem::size_of_val(image.pixels()));
                }
                request.finish(result);
            }),
        );
    }
}

/// A decode waiting for a worker, given the worker's scratch buffer.
type Job = Box<dyn FnOnce(&mut Vec<u8>) + Send>;

/// Number of long-lived worker threads that decode and scale pictures.
/// A thread per picture gave each picture its own short-lived buffers of
/// full-size pixels, which glibc's heap kept once freed: 200 photos scrolled
/// past left 35 MB of free heap held. A bounded pool of `2..=6` workers
/// scales with CPU cores so 2x2 albums, media grids, and viewer photos decode
/// in parallel while reusing each worker's scratch buffer and releasing it
/// once no picture is waiting.
fn decoder_threads() -> usize {
    (std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4)
        / 2)
    .clamp(2, 8)
}

/// The most scratch a decoder keeps between pictures: a 12-megapixel photo's
/// pixels. A larger one is decoded into a buffer let go afterwards.
const SCRATCH_KEPT: usize = 4096 * 3072 * 4;

/// How long the decoders stay idle before handing freed memory back, so the
/// trim, which locks every heap, never lands among the frames of a scroll.
const QUIET: std::time::Duration = std::time::Duration::from_secs(1);

struct QueueState {
    fast: std::collections::VecDeque<Job>,
    normal: std::collections::VecDeque<Job>,
    closed: bool,
}

/// The decoder threads and their two-lane priority queue.
struct Decoders {
    queue: (Mutex<QueueState>, std::sync::Condvar),
    /// Pictures waiting for a decoder.
    queued: AtomicUsize,
    /// Decoders working on a picture.
    busy: AtomicUsize,
    /// Pictures ever queued, and the count when memory was last handed
    /// back: one trim per quiet period, however many decoders wait for it.
    arrivals: AtomicUsize,
    trimmed_at: AtomicUsize,
    /// Woken by each new picture, to cancel a pending trim.
    arrived: (Mutex<()>, std::sync::Condvar),
    quiet: std::time::Duration,
    /// Times the decoders handed memory back.
    trims: AtomicUsize,
}

impl Drop for Decoders {
    fn drop(&mut self) {
        let (lock, ready) = &self.queue;
        let mut state = lock.lock().unwrap_or_else(|poison| poison.into_inner());
        state.closed = true;
        ready.notify_all();
    }
}

impl Decoders {
    fn start(quiet: std::time::Duration) -> Arc<Self> {
        let decoders = Arc::new(Self {
            queue: (
                Mutex::new(QueueState {
                    fast: std::collections::VecDeque::new(),
                    normal: std::collections::VecDeque::new(),
                    closed: false,
                }),
                std::sync::Condvar::new(),
            ),
            queued: AtomicUsize::new(0),
            busy: AtomicUsize::new(0),
            arrivals: AtomicUsize::new(0),
            trimmed_at: AtomicUsize::new(usize::MAX),
            arrived: (Mutex::new(()), std::sync::Condvar::new()),
            quiet,
            trims: AtomicUsize::new(0),
        });
        for index in 0..decoder_threads() {
            // Workers hold the pool weakly, so a test's pool ends with it.
            let weak = Arc::downgrade(&decoders);
            std::thread::Builder::new()
                .name(format!("zapfast::bounded_image::decoder-{index}"))
                .spawn(move || {
                    #[cfg(target_os = "macos")]
                    crate::macos_photo::set_decoder_qos();
                    let mut scratch = Vec::new();
                    loop {
                        let Some(decoders) = weak.upgrade() else {
                            return;
                        };
                        let job = {
                            let (lock, ready) = &decoders.queue;
                            let mut state =
                                lock.lock().unwrap_or_else(|poison| poison.into_inner());
                            loop {
                                if let Some(job) =
                                    state.fast.pop_front().or_else(|| state.normal.pop_front())
                                {
                                    break Some(job);
                                }
                                if state.closed || Arc::strong_count(&decoders) <= 1 {
                                    break None;
                                }
                                state = ready
                                    .wait(state)
                                    .unwrap_or_else(|poison| poison.into_inner());
                            }
                        };
                        let Some(job) = job else { return };
                        decoders.busy.fetch_add(1, Ordering::AcqRel);
                        decoders.queued.fetch_sub(1, Ordering::AcqRel);
                        job(&mut scratch);
                        // Once no picture is left for it, nothing holds a
                        // photo's pixels until the next one.
                        if decoders.queued.load(Ordering::Acquire) == 0
                            || scratch.capacity() > SCRATCH_KEPT
                        {
                            scratch = Vec::new();
                        }
                        if decoders.busy.fetch_sub(1, Ordering::AcqRel) == 1 {
                            decoders.trim_when_quiet();
                        }
                    }
                })
                .expect("failed to spawn a picture decoder");
        }
        decoders
    }

    /// The last busy decoder has finished: if the decoders stay idle for the
    /// quiet period, hand the pages their freed buffers left in glibc's
    /// heaps back to the system. A picture arriving meanwhile cancels it.
    fn trim_when_quiet(&self) {
        let (lock, arrived) = &self.arrived;
        let guard = lock.lock().unwrap_or_else(|poison| poison.into_inner());
        let since = self.arrivals.load(Ordering::Acquire);
        if self.queued.load(Ordering::Acquire) != 0 {
            return;
        }
        let (_guard, waited) = arrived
            .wait_timeout_while(guard, self.quiet, |_| {
                self.arrivals.load(Ordering::Acquire) == since
            })
            .unwrap_or_else(|poison| poison.into_inner());
        // A decoder still at work goes through here itself when it is done.
        if !waited.timed_out()
            || self.busy.load(Ordering::Acquire) != 0
            || self.trimmed_at.swap(since, Ordering::AcqRel) == since
        {
            return;
        }
        self.trims.fetch_add(1, Ordering::AcqRel);
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        // SAFETY: malloc_trim only releases free memory and may be called
        // from any thread at any time.
        unsafe {
            libc::malloc_trim(0);
        }
        #[cfg(target_os = "macos")]
        crate::macos_photo::trim_heap();
    }

    #[cfg(test)]
    fn push(&self, job: Job) {
        self.push_with_priority(DecodePriority::Normal, job);
    }

    fn push_with_priority(&self, priority: DecodePriority, job: Job) {
        self.queued.fetch_add(1, Ordering::AcqRel);
        self.arrivals.fetch_add(1, Ordering::AcqRel);
        {
            let (lock, ready) = &self.queue;
            let mut state = lock.lock().unwrap_or_else(|poison| poison.into_inner());
            match priority {
                DecodePriority::Fast => state.fast.push_back(job),
                DecodePriority::Normal => state.normal.push_back(job),
            }
            ready.notify_one();
        }
        let (lock, arrived) = &self.arrived;
        // Taken so a decoder about to wait cannot miss the wakeup.
        drop(lock.lock().unwrap_or_else(|poison| poison.into_inner()));
        arrived.notify_all();
    }
}

fn decode_later(job: Job) {
    decode_later_with_priority(DecodePriority::Normal, job);
}

fn decode_later_with_priority(priority: DecodePriority, job: Job) {
    static DECODERS: std::sync::OnceLock<Arc<Decoders>> = std::sync::OnceLock::new();
    DECODERS
        .get_or_init(|| Decoders::start(QUIET))
        .push_with_priority(priority, job);
}

/// [`decode_into`] with a scratch buffer of its own.
#[cfg(test)]
fn decode_bounded(
    bytes: &[u8],
    bound: Bound,
    cover: Option<[u32; 2]>,
    texture_side: u32,
) -> Result<ColorImage, String> {
    decode_into(bytes, bound, cover, texture_side, &mut Vec::new())
}

/// Opens a bounded decoder for `input`, enforcing `bound` on both dimensions
/// and total decoded byte allocation before any pixel buffer is reserved, and
/// reads its EXIF orientation.
fn open_decoder<'a, R: std::io::BufRead + std::io::Seek + 'a>(
    input: R,
    bound: Bound,
) -> Result<(impl ImageDecoder + 'a, image::metadata::Orientation), String> {
    let mut reader = image::ImageReader::new(input)
        .with_guessed_format()
        .map_err(|err| err.to_string())?;
    reader.limits(limits(bound));
    let mut decoder = reader.into_decoder().map_err(|err| err.to_string())?;
    let orientation = decoder.orientation().map_err(|err| err.to_string())?;
    let mut lim = limits(bound);
    lim.reserve(decoder.total_bytes())
        .map_err(|err| err.to_string())?;
    decoder.set_limits(lim).map_err(|err| err.to_string())?;
    Ok((decoder, orientation))
}

#[cfg(target_os = "macos")]
fn macos_decoded_to_color_image(decoded: crate::macos_photo::DecodedRgba8) -> ColorImage {
    ColorImage::from_rgba_premultiplied(
        [decoded.width as usize, decoded.height as usize],
        &decoded.rgba,
    )
    .with_source_size(egui::vec2(
        decoded.source_width as f32,
        decoded.source_height as f32,
    ))
}

/// Decodes a still raster image, rejecting one that would allocate past the
/// bound before reserving the buffer, applying EXIF orientation and ICC/CICP
/// colour management, and scaling down once in linear light when `cover` or
/// `texture_side` is smaller than the picture. Mirrors [`crate::animation`]'s
/// poster decode: bound the reader (which rejects an oversized header before
/// pixels), then reserve the decoded size against the allowance.
fn decode_into(
    bytes: &[u8],
    bound: Bound,
    cover: Option<[u32; 2]>,
    texture_side: u32,
    scratch: &mut Vec<u8>,
) -> Result<ColorImage, String> {
    // Local `file://` HEIC/HEIF photos always use Apple's ImageIO (which the
    // `image` crate does not decode). Local `file://` JPEGs requested at small
    // gallery/avatar thumbnail sizes (`cover <= 384 px`) also use ImageIO's
    // hardware DCT / EXIF thumbnail downscaler (~20-40x faster than decoding a
    // full 12 MP JPEG in software). Untrusted zero-click `bytes://` thumbnails
    // and full-size / bubble photos stay on the memory-safe pure-Rust pipeline.
    #[cfg(target_os = "macos")]
    if bound.max_side > THUMBNAIL.max_side {
        let is_heic = crate::macos_photo::is_heic_bytes(bytes);
        let is_small_jpeg_thumb = cover.is_some_and(|[w, h]| w.max(h) <= 384)
            && bytes.len() >= 3
            && bytes[0] == 0xFF
            && bytes[1] == 0xD8
            && bytes[2] == 0xFF;
        if is_heic {
            return crate::macos_photo::decode_rgba8(
                bytes,
                bound.max_side,
                bound.max_alloc,
                cover,
                texture_side,
            )
            .map(macos_decoded_to_color_image)
            .ok_or_else(|| "could not decode HEIC image".to_owned());
        }
        if is_small_jpeg_thumb
            && let Some(decoded) = crate::macos_photo::decode_rgba8(
                bytes,
                bound.max_side,
                bound.max_alloc,
                cover,
                texture_side,
            )
        {
            return Ok(macos_decoded_to_color_image(decoded));
        }
    }

    let (mut decoder, orientation) = open_decoder(std::io::Cursor::new(bytes), bound)?;
    let icc = decoder.icc_profile().ok().flatten();
    let cicp = crate::photo_color::extract_png_cicp(bytes);
    let (width, height) = decoder.dimensions();
    let channels = match decoder.color_type() {
        image::ColorType::L8 => Some(1),
        image::ColorType::La8 => Some(2),
        image::ColorType::Rgb8 => Some(3),
        image::ColorType::Rgba8 => Some(4),
        _ => None,
    };
    if let Some(channels) = channels {
        let total = usize::try_from(decoder.total_bytes()).map_err(|err| err.to_string())?;
        scratch.clear();
        scratch.resize(total, 0);
        decoder
            .read_image(&mut scratch[..total])
            .map_err(|err| err.to_string())?;
        return Ok(scaled(
            &scratch[..total],
            [width, height],
            channels,
            cover,
            texture_side,
            orientation,
            icc.as_deref(),
            cicp,
        ));
    }

    let image = image::DynamicImage::from_decoder(decoder).map_err(|err| err.to_string())?;
    let (shown_width, shown_height, out_width, out_height) = target_dimensions(
        [image.width(), image.height()],
        cover,
        texture_side,
        orientation,
    );
    let decoded = crate::photo_color::process_dynamic_image(
        &image,
        [out_width, out_height],
        icc.as_deref(),
        cicp,
        egui::vec2(shown_width as f32, shown_height as f32),
    );
    Ok(orient_color_image(decoded, orientation))
}

/// Computes aspect-preserving dimensions that fit inside `side x side`,
/// matching `image::DynamicImage::resize` and clamping strictly to `1..=side`.
fn fit_dimensions(width: u32, height: u32, side: u32) -> (u32, u32) {
    let side = side.max(1);
    if width == 0 || height == 0 {
        return (1, 1);
    }
    let ratio = (f64::from(side) / f64::from(width)).min(f64::from(side) / f64::from(height));
    let out_w = ((f64::from(width) * ratio).round() as u32).clamp(1, side);
    let out_h = ((f64::from(height) * ratio).round() as u32).clamp(1, side);
    (out_w, out_h)
}

/// Whether `orientation` swaps a picture's width and height.
fn swaps_axes(orientation: image::metadata::Orientation) -> bool {
    use image::metadata::Orientation;
    matches!(
        orientation,
        Orientation::Rotate90
            | Orientation::Rotate270
            | Orientation::Rotate90FlipH
            | Orientation::Rotate270FlipH
    )
}

fn decode_oriented_reader<'a, R: std::io::BufRead + std::io::Seek + 'a>(
    input: R,
) -> Result<(image::DynamicImage, image::metadata::Orientation), String> {
    let (decoder, orientation) = open_decoder(input, PHOTO)?;
    let mut image = image::DynamicImage::from_decoder(decoder).map_err(|err| err.to_string())?;
    image.apply_orientation(orientation);
    Ok((image, orientation))
}

/// Reads a picture's EXIF-oriented dimensions within [`PHOTO`] limits without
/// decoding its pixels.
pub(crate) fn oriented_dimensions(bytes: &[u8]) -> Result<(u32, u32), String> {
    #[cfg(target_os = "macos")]
    if crate::macos_photo::is_heic_bytes(bytes) {
        return crate::macos_photo::decode_rgba8(
            bytes,
            PHOTO.max_side,
            PHOTO.max_alloc,
            Some([64, 64]),
            64,
        )
        .map(|decoded| (decoded.source_width, decoded.source_height))
        .ok_or_else(|| "This picture could not be read".to_owned());
    }
    let (decoder, orientation) = open_decoder(std::io::Cursor::new(bytes), PHOTO)?;
    let (width, height) = decoder.dimensions();
    Ok(if swaps_axes(orientation) {
        (height, width)
    } else {
        (width, height)
    })
}

/// Decodes a still picture from memory within [`PHOTO`] limits and applies its
/// EXIF orientation, returning both the oriented image and the orientation
/// applied.
pub(crate) fn decode_oriented(
    bytes: &[u8],
) -> Result<(image::DynamicImage, image::metadata::Orientation), String> {
    #[cfg(target_os = "macos")]
    if crate::macos_photo::is_heic_bytes(bytes) {
        return crate::macos_photo::decode_heic_to_dynamic_image(bytes, PHOTO.max_side)
            .map(|image| (image, image::metadata::Orientation::NoTransforms));
    }
    decode_oriented_reader(std::io::Cursor::new(bytes))
}

/// Streams and decodes a still picture from `path` within [`PHOTO`] limits and
/// applies its EXIF orientation, returning both the oriented image and the
/// orientation applied.
pub(crate) fn decode_oriented_file(
    path: &std::path::Path,
) -> Result<(image::DynamicImage, image::metadata::Orientation), String> {
    let mut file = std::fs::File::open(path).map_err(|err| err.to_string())?;
    #[cfg(target_os = "macos")]
    {
        use std::io::{Read as _, Seek as _};
        let mut head = [0u8; 32];
        let n = file.read(&mut head).map_err(|err| err.to_string())?;
        file.seek(std::io::SeekFrom::Start(0))
            .map_err(|err| err.to_string())?;
        if crate::macos_photo::is_heic_bytes(&head[..n]) {
            let mut bytes = Vec::new();
            file.read_to_end(&mut bytes)
                .map_err(|err| err.to_string())?;
            return crate::macos_photo::decode_heic_to_dynamic_image(&bytes, PHOTO.max_side)
                .map(|image| (image, image::metadata::Orientation::NoTransforms));
        }
    }
    decode_oriented_reader(std::io::BufReader::new(file))
}

/// Computes `(shown_width, shown_height, out_width, out_height)` before EXIF
/// orientation, combining `cover` and `texture_side` so wide panoramas resample
/// once instead of twice.
fn target_dimensions(
    [width, height]: [u32; 2],
    cover: Option<[u32; 2]>,
    texture_side: u32,
    orientation: image::metadata::Orientation,
) -> (u32, u32, u32, u32) {
    let (shown_width, shown_height) = if swaps_axes(orientation) {
        (height, width)
    } else {
        (width, height)
    };
    let (mut out_width, mut out_height) = if let Some([cover_width, cover_height]) = cover {
        let scale = (cover_width as f32 / shown_width as f32)
            .max(cover_height as f32 / shown_height as f32)
            .min(1.0);
        (
            ((width as f32 * scale).round() as u32).clamp(1, width.max(1)),
            ((height as f32 * scale).round() as u32).clamp(1, height.max(1)),
        )
    } else {
        (width, height)
    };
    if out_width > texture_side || out_height > texture_side {
        (out_width, out_height) = fit_dimensions(out_width, out_height, texture_side);
    }
    (shown_width, shown_height, out_width, out_height)
}

/// Applies an EXIF [`image::metadata::Orientation`] to `image`, preserving its
/// `source_size`.
fn orient_color_image(image: ColorImage, orientation: image::metadata::Orientation) -> ColorImage {
    use image::metadata::Orientation;
    if orientation == Orientation::NoTransforms {
        return image;
    }
    let w = image.width();
    let h = image.height();
    let src = image.pixels();
    let source_size = image.source_size();
    let (dw, dh) = match orientation {
        Orientation::Rotate90
        | Orientation::Rotate270
        | Orientation::Rotate90FlipH
        | Orientation::Rotate270FlipH => (h, w),
        _ => (w, h),
    };
    let mut dst = vec![egui::Color32::TRANSPARENT; dw * dh];
    for y in 0..h {
        for x in 0..w {
            let (dx, dy) = match orientation {
                Orientation::NoTransforms => (x, y),
                Orientation::FlipHorizontal => (w - 1 - x, y),
                Orientation::Rotate180 => (w - 1 - x, h - 1 - y),
                Orientation::FlipVertical => (x, h - 1 - y),
                Orientation::Rotate90FlipH => (y, x),
                Orientation::Rotate90 => (h - 1 - y, x),
                Orientation::Rotate270FlipH => (h - 1 - y, w - 1 - x),
                Orientation::Rotate270 => (y, w - 1 - x),
            };
            dst[dy * dw + dx] = src[y * w + x];
        }
    }
    ColorImage::new([dw, dh], dst).with_source_size(source_size)
}

/// `image` scaled down to `side` on a side in linear light, keeping its
/// proportions and the size it reports, which the viewer counts actual size and
/// zoom from: the texture is smaller, the picture it shows is not.
///
/// Pixels are premultiplied and resampled in linear light so transparent edges
/// keep their colour and bright details never darken in gamma space.
fn fit(image: &ColorImage, side: u32) -> ColorImage {
    let (out_w, out_h) = fit_dimensions(image.width() as u32, image.height() as u32, side);
    crate::photo_color::resize_color_image_linear(image, out_w, out_h)
}

/// Color-manages decoded 8-bit pixels in their source ICC/CICP space, scales
/// them down once in linear light to satisfy `cover` and `texture_side` (never
/// up), and orients the result. The source size is the oriented picture's own.
#[allow(clippy::too_many_arguments)]
fn scaled(
    pixels: &[u8],
    dims: [u32; 2],
    channels: usize,
    cover: Option<[u32; 2]>,
    texture_side: u32,
    orientation: image::metadata::Orientation,
    icc: Option<&[u8]>,
    cicp: Option<moxcms::CicpProfile>,
) -> ColorImage {
    let (shown_width, shown_height, out_width, out_height) =
        target_dimensions(dims, cover, texture_side, orientation);
    let decoded = crate::photo_color::process_srgb_bytes(
        pixels,
        dims,
        channels,
        [out_width, out_height],
        icc,
        cicp,
        egui::vec2(shown_width as f32, shown_height as f32),
    );
    orient_color_image(decoded, orientation)
}

/// Whether to leave these bytes to egui_extras' own loaders, decided by the
/// content's signature alone so a mislabelled extension or MIME cannot route a
/// bomb around the limit. Every still raster the `image` crate recognises
/// (including still WebP) is bounded and colour-managed here; only genuine GIF,
/// animated WebP, and unrecognised formats (SVG) are deferred.
fn deferred(bytes: &[u8]) -> bool {
    #[cfg(target_os = "macos")]
    if crate::macos_photo::is_heic_bytes(bytes) {
        return false;
    }
    match image::guess_format(bytes) {
        Ok(ImageFormat::Gif) => true,
        Ok(ImageFormat::WebP) => crate::animation::webp_moves(bytes),
        Ok(_) => false,
        Err(_) => true,
    }
}

impl ImageLoader for BoundedImageLoader {
    fn id(&self) -> &str {
        Self::ID
    }

    fn load(&self, ctx: &egui::Context, uri: &str, _: SizeHint) -> ImageLoadResult {
        // egui appends a frame index to animated URIs; strip it as the
        // original loader does so the base URI matches the cache.
        let uri = egui::decode_animated_image_uri(uri).map_or(uri, |(uri, _frame)| uri);

        if let Some(result) = self.work.answer(uri) {
            return result;
        }

        if let Some((max_edge, file_uri)) = parse_pdf_thumb(uri) {
            let Some(raw_path) = file_uri.strip_prefix("file://") else {
                return Err(LoadError::Loading("invalid PDF URI".to_owned()));
            };
            let path = std::path::PathBuf::from(raw_path);
            let limit = max_edge.min(texture_side(ctx));
            let request = self.work.begin(ctx, uri);
            let sized_ctx = ctx.clone();
            let sized_uri = uri.to_owned();
            decode_later(Box::new(move |_scratch| {
                let result = crate::macos_native::render_pdf_first_page(&path, limit)
                    .map(|thumb| {
                        let image = ColorImage::from_rgba_premultiplied(
                            [thumb.width as usize, thumb.height as usize],
                            &thumb.rgba,
                        );
                        crate::image_cache::sized(
                            &sized_ctx,
                            &sized_uri,
                            std::mem::size_of_val(image.pixels()),
                        );
                        image
                    })
                    .ok_or_else(|| "PDF preview unavailable".to_owned());
                request.finish(result);
            }));
            return Ok(ImagePoll::Pending { size: None });
        }

        let (cover, file) = match parse_scaled(uri) {
            Some((cover, file)) => (Some(cover), file),
            None => (None, uri),
        };
        // Fast path for small local gallery/avatar thumbnails on macOS: unless
        // the URI was pre-included in memory (e.g. tests via `include_bytes`),
        // bypass `egui_extras::FileLoader`'s full-file read + thread spawn and
        // decode straight from disk via `CGImageSourceCreateWithURL` on the
        // `Fast` priority lane (~0.5 ms per tile, 8 in parallel).
        #[cfg(target_os = "macos")]
        if let Some(cover_box) = cover
            && cover_box[0].max(cover_box[1]) <= 384
            && let Some(raw_path) = file.strip_prefix("file://")
        {
            let in_memory = ctx.loaders().bytes.lock().iter().any(|loader| {
                loader.id().contains("DefaultBytesLoader")
                    && matches!(loader.load(ctx, file), Ok(BytesPoll::Ready { .. }))
            });
            if !in_memory {
                let path = std::path::PathBuf::from(raw_path);
                let bound = bound_for(file);
                let side = texture_side(ctx);
                let request = self.work.begin(ctx, uri);
                let sized_ctx = ctx.clone();
                let sized_uri = uri.to_owned();
                decode_later_with_priority(
                    DecodePriority::Fast,
                    Box::new(move |scratch| {
                        let result = if let Some(decoded) = crate::macos_photo::decode_url_thumbnail(
                            &path,
                            bound.max_side,
                            bound.max_alloc,
                            Some(cover_box),
                            side,
                        ) {
                            Ok(macos_decoded_to_color_image(decoded))
                        } else {
                            std::fs::read(&path)
                                .map_err(|err| err.to_string())
                                .and_then(|bytes| {
                                    decode_into(&bytes, bound, Some(cover_box), side, scratch)
                                })
                        };
                        if let Ok(image) = &result {
                            crate::image_cache::sized(
                                &sized_ctx,
                                &sized_uri,
                                std::mem::size_of_val(image.pixels()),
                            );
                        }
                        request.finish(result);
                    }),
                );
                return Ok(ImagePoll::Pending { size: None });
            }
        }
        match ctx.try_load_bytes(file) {
            Ok(BytesPoll::Ready { bytes, .. }) => {
                // Only this loader reads a scaled URI, and the image crate
                // decodes a still frame of any format it recognises.
                if cover.is_none() && deferred(&bytes) {
                    return Err(LoadError::NotSupported);
                }
                self.spawn_decode(ctx, uri, bound_for(file), cover, &bytes, texture_side(ctx));
                if cover.is_some() {
                    // The file's bytes are read for this decode alone: the
                    // texture is made from the scaled pixels, and a full-size
                    // view reads the file again under its own URI.
                    for loader in ctx.loaders().bytes.lock().iter() {
                        loader.forget(file);
                    }
                }
                Ok(ImagePoll::Pending { size: None })
            }
            Ok(BytesPoll::Pending { size }) => Ok(ImagePoll::Pending { size }),
            Err(err) => Err(err),
        }
    }

    fn forget(&self, uri: &str) {
        self.work.locked().remove(uri);
    }

    fn forget_all(&self) {
        self.work.locked().clear();
    }

    fn byte_size(&self) -> usize {
        self.work.byte_size()
    }

    fn has_pending(&self) -> bool {
        self.work.has_pending()
    }
}

/// Sits above the loaders installed before it and scales down what any of
/// them decodes past the largest texture side the backend takes.
///
/// [`BoundedImageLoader`] fits what it decodes itself. GIF and WebP are
/// deferred to egui_extras' own loaders, which decode a frame at any size, so
/// a wide WebP picked to send would meet the same assertion; those are fitted
/// here, on a thread as well.
#[derive(Default)]
struct FittedImageLoader {
    /// The loaders installed before this one, in egui's order: the last is
    /// asked first.
    below: Vec<Arc<dyn ImageLoader + Send + Sync>>,
    work: Work,
}

impl FittedImageLoader {
    const ID: &'static str = concat!(module_path!(), "::FittedImageLoader");
}

/// Whether the GPU can take `image` as one texture.
fn exceeds(image: &ColorImage, side: u32) -> bool {
    image.width() > side as usize || image.height() > side as usize
}

impl ImageLoader for FittedImageLoader {
    fn id(&self) -> &str {
        Self::ID
    }

    fn load(&self, ctx: &egui::Context, uri: &str, size_hint: SizeHint) -> ImageLoadResult {
        if let Some(result) = self.work.answer(uri) {
            return result;
        }
        let side = texture_side(ctx);
        // As egui asks them in `Context::try_load_image`, which cannot be
        // called here: it would ask this loader again. The loader added last
        // is asked first, and one that does not support the image steps aside.
        let mut format = None;
        for loader in self.below.iter().rev() {
            let result = loader.load(ctx, uri, size_hint);
            if let Ok(ImagePoll::Ready { image }) = &result
                && exceeds(image, side)
            {
                let image = Arc::clone(image);
                let request = self.work.begin(ctx, uri);
                decode_later(Box::new(move |_scratch| {
                    request.finish(Ok(fit(&image, side)));
                }));
                return Ok(ImagePoll::Pending { size: None });
            }
            match result {
                Err(LoadError::NotSupported) => {}
                Err(LoadError::FormatNotSupported { detected_format }) => {
                    format = format.or(detected_format);
                }
                result => return result,
            }
        }
        Err(LoadError::NoMatchingImageLoader {
            detected_format: format,
        })
    }

    fn forget(&self, uri: &str) {
        // A frame is asked for under `uri` with its index appended.
        let frame = format!("{uri}#");
        self.work
            .locked()
            .retain(|key, _| key != uri && !key.starts_with(&frame));
    }

    fn forget_all(&self) {
        self.work.locked().clear();
    }

    fn byte_size(&self) -> usize {
        self.work.byte_size()
    }

    fn has_pending(&self) -> bool {
        self.work.has_pending()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// The side a desktop GPU reports; no picture here comes near it.
    const LARGE: u32 = 16_384;

    /// The narrowest side a test can have the backend report: egui's font
    /// atlas takes no texture under 1024.
    const NARROW: usize = 1024;

    /// What a 1280x432 picture, the report's proportions, comes to on it.
    const FITTED: [usize; 2] = [1024, 346];

    fn encode_png(width: u32, height: u32) -> Vec<u8> {
        let mut bytes = Vec::new();
        image::RgbImage::from_pixel(width, height, image::Rgb([80, 120, 180]))
            .write_to(
                &mut std::io::Cursor::new(&mut bytes),
                image::ImageFormat::Png,
            )
            .unwrap();
        bytes
    }

    /// A solid frame of `width`x`height`, in the pixels a GIF encoder takes.
    fn frame(width: u32, height: u32) -> Vec<u8> {
        image::RgbaImage::from_pixel(width, height, image::Rgba([80, 120, 180, 255])).into_raw()
    }

    /// The same as a still GIF.
    fn gif(width: u32, height: u32) -> Vec<u8> {
        let mut bytes = Vec::new();
        image::codecs::gif::GifEncoder::new(&mut bytes)
            .encode(
                &frame(width, height),
                width,
                height,
                image::ExtendedColorType::Rgba8,
            )
            .unwrap();
        bytes
    }

    /// A genuine two-frame animated WebP (`VP8X` + `ANIM` chunks).
    fn animated_webp(width: u32, height: u32) -> Vec<u8> {
        let mut encoder = webp_animation::Encoder::new((width, height)).unwrap();
        let frame_a = image::RgbaImage::from_pixel(width, height, image::Rgba([80, 120, 180, 255]));
        let frame_b = image::RgbaImage::from_pixel(width, height, image::Rgba([180, 120, 80, 255]));
        encoder.add_frame(&frame_a, 0).unwrap();
        encoder.add_frame(&frame_b, 100).unwrap();
        encoder.finalize(200).unwrap().to_vec()
    }

    /// A tiny valid PNG whose IHDR is patched to declare `side`x`side` pixels,
    /// the pixel bomb an attacker sends: a few bytes that decode to gigabytes.
    fn pixel_bomb_png(side: u32) -> Vec<u8> {
        let mut bytes = encode_png(8, 8);
        bytes[16..20].copy_from_slice(&side.to_be_bytes());
        bytes[20..24].copy_from_slice(&side.to_be_bytes());
        let mut crc = u32::MAX;
        for byte in &bytes[12..29] {
            crc ^= u32::from(*byte);
            for _ in 0..8 {
                crc = (crc >> 1) ^ ((crc & 1).wrapping_neg() & 0xedb8_8320);
            }
        }
        bytes[29..33].copy_from_slice(&(!crc).to_be_bytes());
        bytes
    }

    /// Drives the loader to a terminal result, as repeated frames would.
    fn resolve(loader: &BoundedImageLoader, ctx: &egui::Context, uri: &str) -> ImageLoadResult {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            match loader.load(ctx, uri, SizeHint::default()) {
                Ok(ImagePoll::Pending { .. }) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(2));
                }
                other => return other,
            }
        }
    }

    /// Lets `ctx` know the backend's largest texture side, as a frame's input
    /// does before anything is drawn.
    fn report(ctx: &egui::Context, side: usize) {
        let mut output = ctx.run_ui(
            egui::RawInput {
                max_texture_side: Some(side),
                ..Default::default()
            },
            |_| {},
        );
        output.textures_delta.clear();
    }

    /// What the installed loaders decode `uri` to, once they are done.
    fn loaded(ctx: &egui::Context, uri: &str) -> Arc<ColorImage> {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            match ctx.try_load_image(uri, SizeHint::default()) {
                Ok(ImagePoll::Pending { .. }) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(2));
                }
                Ok(ImagePoll::Ready { image }) => return image,
                Ok(ImagePoll::Pending { .. }) => panic!("{uri} timed out decoding"),
                Err(err) => panic!("{uri} should decode, got error: {err}"),
            }
        }
    }

    #[test]
    fn a_received_thumbnail_declaring_huge_dimensions_is_rejected_before_allocating() {
        let bomb = pixel_bomb_png(50_000);
        // The header is a valid 50000x50000, so without a limit this allocates
        // ~10 GB. The bounded decode must refuse it instead of reserving it.
        assert_eq!(
            image::ImageReader::new(std::io::Cursor::new(&bomb))
                .with_guessed_format()
                .unwrap()
                .into_dimensions()
                .unwrap(),
            (50_000, 50_000),
            "a valid oversized header"
        );
        assert!(
            decode_bounded(&bomb, THUMBNAIL, None, LARGE).is_err(),
            "the pixel bomb must be rejected under the thumbnail bound"
        );
        assert!(
            decode_bounded(&bomb, PHOTO, None, LARGE).is_err(),
            "the pixel bomb must be rejected under the photo bound too"
        );
    }

    #[test]
    fn a_normal_thumbnail_still_decodes() {
        let image = decode_bounded(&encode_png(64, 48), THUMBNAIL, None, LARGE)
            .expect("a real thumbnail decodes");
        assert_eq!(image.resolution(), [64, 48]);
    }

    /// The report's 6400x2160 picture at a tenth, on a GPU that takes 4096.
    #[test]
    fn a_picture_past_the_texture_side_is_scaled_down_to_fit_it() {
        for (width, height, fitted) in [
            (640, 216, [409, 138]),
            (216, 640, [138, 409]),
            (640, 640, [409, 409]),
        ] {
            let image = decode_bounded(&encode_png(width, height), PHOTO, None, 409)
                .expect("a picture within the bound decodes");
            assert_eq!(image.resolution(), fitted, "{width}x{height}");
            assert_eq!(image.source_size(), egui::vec2(width as f32, height as f32));
        }
        // Up to the side, a picture keeps its own pixels.
        let image = decode_bounded(&encode_png(409, 138), PHOTO, None, 409).unwrap();
        assert_eq!(image.resolution(), [409, 138]);
        assert_eq!(image.source_size(), egui::vec2(409.0, 138.0));
    }

    /// A picture's transparent edge keeps its colour when the picture is
    /// scaled down on decoding: its pixels are premultiplied before they are
    /// resampled, as `fit` does.
    #[test]
    fn a_scaled_picture_keeps_the_colour_of_its_transparent_edges() {
        // Opaque red beside fully transparent blue, halved to one pixel.
        let mut picture = image::RgbaImage::new(2, 1);
        picture.put_pixel(0, 0, image::Rgba([255, 0, 0, 255]));
        picture.put_pixel(1, 0, image::Rgba([0, 0, 255, 0]));
        let mut png = Vec::new();
        picture
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let image = decode_bounded(&png, PHOTO, None, 1).expect("a picture decodes");
        assert_eq!(image.resolution(), [1, 1]);
        let [pixel] = image.pixels()[..] else {
            panic!("one pixel fits a side of one");
        };
        assert!(
            (i32::from(pixel.a()) - 128).abs() <= 2,
            "half covered: {pixel:?}"
        );
        assert!(
            (i32::from(pixel.r()) - i32::from(pixel.a())).abs() <= 2
                && pixel.g() == 0
                && pixel.b() == 0,
            "as red as it is covered: {pixel:?}"
        );
    }

    /// The side the backend reports is read when a picture is decoded: one
    /// past it comes back fitted, from a thumbnail and from a file picked to
    /// send.
    #[test]
    fn the_loaders_fit_a_picture_to_the_texture_side_the_backend_reports() {
        let ctx = egui::Context::default();
        report(&ctx, NARROW);
        egui_extras::install_image_loaders(&ctx);
        let loader = BoundedImageLoader::default();

        let wide = encode_png(1280, 432);
        ctx.include_bytes("bytes://thumb-wide".to_owned(), wide.clone());
        match resolve(&loader, &ctx, "bytes://thumb-wide") {
            Ok(ImagePoll::Ready { image }) => {
                assert_eq!(image.resolution(), FITTED);
                // Smaller as a texture, not as a picture.
                assert_eq!(image.source_size(), egui::vec2(1280.0, 432.0));
            }
            Ok(ImagePoll::Pending { .. }) => panic!("the thumbnail timed out decoding"),
            Err(err) => panic!("the thumbnail should decode, got error: {err}"),
        }

        // The report's own path: a picture picked to send is previewed from
        // its file.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("panorama.png");
        std::fs::write(&path, wide).unwrap();
        match resolve(&loader, &ctx, &crate::util::image_uri(&path)) {
            Ok(ImagePoll::Ready { image }) => assert_eq!(image.resolution(), FITTED),
            Ok(ImagePoll::Pending { .. }) => panic!("the picture timed out decoding"),
            Err(err) => panic!("the picture should decode, got error: {err}"),
        }

        // A thumbnail that fits is not touched.
        ctx.include_bytes("bytes://thumb-small".to_owned(), encode_png(64, 48));
        match resolve(&loader, &ctx, "bytes://thumb-small") {
            Ok(ImagePoll::Ready { image }) => assert_eq!(image.resolution(), [64, 48]),
            Ok(ImagePoll::Pending { .. }) => panic!("the thumbnail timed out decoding"),
            Err(err) => panic!("a real thumbnail should decode, got error: {err}"),
        }
    }

    #[test]
    fn a_fitted_image_keeps_its_proportions_and_its_transparent_edge() {
        let image = ColorImage::from_rgba_unmultiplied([320, 108], &frame(320, 108));
        let fitted = fit(&image, 205);
        assert_eq!(fitted.resolution(), [205, 69]);
        assert_eq!(fitted.source_size(), image.source_size());

        // Opaque red beside clear: the one pixel over both stays red under
        // its alpha instead of darkening, as it would if the transparent
        // pixel's stored colour were averaged in.
        let striped = ColorImage::new(
            [2, 1],
            vec![
                egui::Color32::from_rgba_unmultiplied(255, 0, 0, 255),
                egui::Color32::TRANSPARENT,
            ],
        );
        let [pixel] = fit(&striped, 1).pixels()[..] else {
            panic!("one pixel fits a side of one");
        };
        assert!(
            (i32::from(pixel.a()) - 128).abs() <= 2,
            "half covered: {pixel:?}"
        );
        assert!(
            (i32::from(pixel.r()) - i32::from(pixel.a())).abs() <= 2
                && pixel.g() == 0
                && pixel.b() == 0,
            "as red as it is covered: {pixel:?}"
        );
    }

    /// Through every installed loader, as a draw would ask. GIF and WebP are
    /// deferred to egui_extras' own loaders, which decode a frame at any size,
    /// so the loader above them is what keeps those inside the texture side.
    #[test]
    fn the_installed_loaders_fit_what_egui_extras_decodes_to_the_texture_side() {
        let ctx = egui::Context::default();
        report(&ctx, NARROW);
        install(&ctx);
        let wide = gif(1280, 432);

        // Without a frame index in its name, as a received thumbnail's URI is,
        // a GIF is decoded by egui_extras' own image loader.
        ctx.include_bytes("bytes://wide-still".to_owned(), wide.clone());
        let image = loaded(&ctx, "bytes://wide-still");
        assert_eq!(image.resolution(), FITTED);
        assert_eq!(image.source_size(), egui::vec2(1280.0, 432.0));

        // A `.gif` or `.webp` name is asked for frame by frame.
        ctx.include_bytes("bytes://wide.gif".to_owned(), wide);
        assert_eq!(loaded(&ctx, "bytes://wide.gif#0").resolution(), FITTED);
        ctx.include_bytes("bytes://wide.webp".to_owned(), animated_webp(1280, 432));
        assert_eq!(loaded(&ctx, "bytes://wide.webp#0").resolution(), FITTED);

        // What fits goes on as it came.
        ctx.include_bytes("bytes://small.gif".to_owned(), gif(64, 48));
        assert_eq!(loaded(&ctx, "bytes://small.gif#0").resolution(), [64, 48]);
    }

    /// A fitted frame is kept under the name it was asked by, and goes with
    /// the image it belongs to.
    #[test]
    fn a_forgotten_image_takes_its_fitted_frames_with_it() {
        let ctx = egui::Context::default();
        report(&ctx, NARROW);
        install(&ctx);
        ctx.include_bytes("bytes://wide.gif".to_owned(), gif(1280, 432));
        assert_eq!(loaded(&ctx, "bytes://wide.gif#0").resolution(), FITTED);

        let fitted = ctx
            .loaders()
            .image
            .lock()
            .clone()
            .into_iter()
            .find(|loader| loader.id() == FittedImageLoader::ID)
            .unwrap();
        assert!(fitted.byte_size() > 0, "the fitted frame is kept");
        fitted.forget("bytes://wide.gif");
        assert_eq!(
            fitted.byte_size(),
            0,
            "forgetting the image frees its frames"
        );
    }

    /// A worker whose request was forgotten while it worked keeps nothing.
    #[test]
    fn a_result_from_a_forgotten_request_is_not_kept() {
        let ctx = egui::Context::default();
        let loader = FittedImageLoader::default();
        let (release, wait) = std::sync::mpsc::channel::<()>();
        let worker = loader.work.start(
            &ctx,
            "bytes://gone.png",
            "forgotten".to_owned(),
            move || {
                wait.recv().expect("the test lets the worker finish");
                Ok(ColorImage::new([1, 1], vec![egui::Color32::RED]))
            },
        );
        ImageLoader::forget(&loader, "bytes://gone.png");
        release.send(()).expect("the worker is waiting");
        worker.join().expect("the worker ends");
        assert!(
            loader.work.answer("bytes://gone.png").is_none(),
            "a forgotten URI answers nothing"
        );
        assert_eq!(loader.work.byte_size(), 0);
    }

    /// A worker whose request was forgotten and asked for again meanwhile
    /// stores nothing over the newer request's result: a file's URI stays the
    /// same when the file is replaced, so that would show the old picture.
    #[test]
    fn a_result_from_a_replaced_request_stores_nothing_over_the_newer_one() {
        let ctx = egui::Context::default();
        let loader = FittedImageLoader::default();
        let (release, wait) = std::sync::mpsc::channel::<()>();
        let slow = loader
            .work
            .start(&ctx, "bytes://same.png", "slow".to_owned(), move || {
                wait.recv().expect("the test lets the worker finish");
                Ok(ColorImage::new([1, 1], vec![egui::Color32::RED]))
            });
        // Asked for again meanwhile, and that request is done at once.
        ImageLoader::forget(&loader, "bytes://same.png");
        loader
            .work
            .start(&ctx, "bytes://same.png", "quick".to_owned(), move || {
                Ok(ColorImage::new([1, 1], vec![egui::Color32::BLUE]))
            })
            .join()
            .expect("the quick worker ends");
        release.send(()).expect("the slow worker is waiting");
        slow.join().expect("the slow worker ends");

        match loader.work.answer("bytes://same.png") {
            Some(Ok(ImagePoll::Ready { image })) => assert_eq!(
                image.pixels(),
                [egui::Color32::BLUE],
                "the newer request's picture"
            ),
            _ => panic!("the URI answers the newer request"),
        }
    }

    #[test]
    fn a_mislabelled_bomb_cannot_slip_past_the_limit() {
        // Routing is by content: PNG bytes are never deferred, whatever a URI
        // extension or MIME might claim, so they cannot reach an unbounded
        // loader. Only genuine GIF/WebP/SVG are deferred.
        assert!(
            !deferred(&pixel_bomb_png(50_000)),
            "a PNG is always bounded here"
        );

        let mut gif = Vec::new();
        {
            let mut encoder = image::codecs::gif::GifEncoder::new(&mut gif);
            encoder
                .encode(&[10, 20, 30, 255], 1, 1, image::ExtendedColorType::Rgba8)
                .unwrap();
        }
        assert!(deferred(&gif), "a real GIF is deferred to the GIF loader");

        let mut still_webp = b"RIFF\0\0\0\0WEBPVP8 ".to_vec();
        still_webp.extend_from_slice(&[0_u8; 16]);
        let riff_size = (still_webp.len() - 8) as u32;
        still_webp[4..8].copy_from_slice(&riff_size.to_le_bytes());
        assert!(
            !deferred(&still_webp),
            "a still WebP is bounded and colour-managed here"
        );
        assert!(
            deferred(&animated_webp(8, 8)),
            "an animated WebP is deferred to the animated WebP loader"
        );

        assert!(
            deferred(b"<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>"),
            "an SVG is deferred to the SVG loader"
        );

        // A PNG that carries SVG-looking text near its start is still a PNG.
        let mut tagged = pixel_bomb_png(50_000);
        tagged.extend_from_slice(b"<?xml <svg");
        assert!(!deferred(&tagged), "text inside a PNG does not defer it");
    }

    /// A bubble's photo is decoded only as large as it is drawn: scaled to
    /// cover its box on both sides, never up, and reporting its own size.
    #[test]
    fn a_scaled_picture_decodes_to_cover_its_box() {
        let image = decode_bounded(&encode_png(4000, 3000), PHOTO, Some([448, 448]), LARGE)
            .expect("a photo decodes");
        assert_eq!(
            image.resolution(),
            [597, 448],
            "the shorter side covers the box"
        );
        assert_eq!(image.source_size(), egui::vec2(4000.0, 3000.0));

        let small = decode_bounded(&encode_png(200, 100), PHOTO, Some([448, 448]), LARGE).unwrap();
        assert_eq!(
            small.resolution(),
            [200, 100],
            "a small picture is never enlarged"
        );
    }

    /// A box can ask for more than the GPU takes, as a long panorama drawn
    /// to cover a tall bubble does: the picture still fits the texture side.
    #[test]
    fn a_scaled_picture_still_fits_the_texture_side() {
        let image = decode_bounded(&encode_png(4000, 1000), PHOTO, Some([2048, 2048]), 1024)
            .expect("a photo decodes");
        assert_eq!(image.resolution(), [1024, 256]);
        assert_eq!(image.source_size(), egui::vec2(4000.0, 1000.0));
    }

    /// Runs `count` pictures through `decoders` and waits for them.
    fn burst(decoders: &Decoders, count: usize) {
        let (done, finished) = std::sync::mpsc::channel();
        for _ in 0..count {
            let done = done.clone();
            decoders.push(Box::new(move |scratch| {
                scratch.resize(1 << 20, 0);
                let _ = done.send(());
            }));
        }
        for _ in 0..count {
            finished
                .recv_timeout(std::time::Duration::from_secs(10))
                .expect("a queued picture decodes");
        }
    }

    /// The decoders hand memory back only once they have stayed idle for the
    /// quiet period: more pictures within it put the trim off.
    #[test]
    fn the_decoders_trim_only_after_a_quiet_period() {
        use std::time::{Duration, Instant};
        let quiet = Duration::from_millis(600);
        let decoders = Decoders::start(quiet);
        let start = Instant::now();
        burst(&decoders, 4);
        std::thread::sleep(quiet / 3);
        burst(&decoders, 4);
        std::thread::sleep(quiet / 3);
        burst(&decoders, 4);
        // Each burst came within the quiet period of the one before.
        if start.elapsed() < quiet {
            assert_eq!(
                decoders.trims.load(Ordering::Acquire),
                0,
                "trimmed while pictures kept coming"
            );
        }
        let deadline = Instant::now() + Duration::from_secs(10);
        while decoders.trims.load(Ordering::Acquire) == 0 {
            assert!(Instant::now() < deadline, "never trimmed once quiet");
            std::thread::sleep(Duration::from_millis(10));
        }
        std::thread::sleep(quiet * 2);
        assert_eq!(
            decoders.trims.load(Ordering::Acquire),
            1,
            "one trim for the quiet period, not one per burst"
        );
    }

    /// Scaling resamples in linear light with premultiplied alpha so a
    /// transparent neighbour never darkens colour, mid-tone averaging follows
    /// physical luminance (~159 instead of gamma 150), and a turned picture
    /// covers its box and reports its size as shown.
    #[test]
    fn scaling_averages_by_area_and_follows_orientation() {
        use image::metadata::Orientation;
        // Transparent edge beside opaque red stays red under half alpha.
        let red_edge: Vec<u8> = [
            [255, 0, 0, 255],
            [0, 0, 0, 0],
            [255, 0, 0, 255],
            [0, 0, 0, 0],
        ]
        .into_iter()
        .flatten()
        .collect();
        let edge_image = scaled(
            &red_edge,
            [2, 2],
            4,
            Some([1, 1]),
            LARGE,
            Orientation::NoTransforms,
            None,
            None,
        );
        assert_eq!(edge_image.resolution(), [1, 1]);
        assert_eq!(
            edge_image.pixels()[0],
            egui::Color32::from_rgba_unmultiplied(255, 0, 0, 128),
            "red stays red beside transparency"
        );

        // In linear light, averaging sRGB 100 (~0.1274) and sRGB 200 (~0.5776)
        // yields linear ~0.3525 -> sRGB ~159 (not gamma-space 150).
        let greys: Vec<u8> = [
            [100, 100, 100, 255],
            [200, 200, 200, 255],
            [100, 100, 100, 255],
            [200, 200, 200, 255],
        ]
        .into_iter()
        .flatten()
        .collect();
        let grey_image = scaled(
            &greys,
            [2, 2],
            4,
            Some([1, 1]),
            LARGE,
            Orientation::NoTransforms,
            None,
            None,
        );
        assert_eq!(grey_image.resolution(), [1, 1]);
        let g = grey_image.pixels()[0].r();
        assert!(
            (i16::from(g) - 159).abs() <= 1,
            "linear-light average of 100 and 200 is ~159, got {g}"
        );

        let turned = scaled(
            &vec![9; 400 * 200 * 3],
            [400, 200],
            3,
            Some([50, 50]),
            LARGE,
            Orientation::Rotate90,
            None,
            None,
        );
        assert_eq!(turned.source_size(), egui::vec2(200.0, 400.0));
        assert_eq!(
            turned.resolution(),
            [50, 100],
            "the shown width covers the box"
        );
    }

    #[test]
    fn orient_color_image_matches_dynamic_image_across_all_eight_orientations() {
        use image::metadata::Orientation;
        // Asymmetric 3x2 image with 6 distinct opaque pixels.
        let raw: Vec<u8> = [
            [10, 20, 30, 255],
            [40, 50, 60, 255],
            [70, 80, 90, 255],
            [110, 120, 130, 255],
            [140, 150, 160, 255],
            [170, 180, 190, 255],
        ]
        .into_iter()
        .flatten()
        .collect();
        let source_size = egui::vec2(30.0, 20.0);
        for orientation in [
            Orientation::NoTransforms,
            Orientation::FlipHorizontal,
            Orientation::Rotate180,
            Orientation::FlipVertical,
            Orientation::Rotate90FlipH,
            Orientation::Rotate90,
            Orientation::Rotate270FlipH,
            Orientation::Rotate270,
        ] {
            let mut expected = image::DynamicImage::ImageRgba8(
                image::RgbaImage::from_raw(3, 2, raw.clone()).unwrap(),
            );
            expected.apply_orientation(orientation);
            let expected_rgba = expected.into_rgba8();
            let expected_img = ColorImage::from_rgba_unmultiplied(
                [
                    expected_rgba.width() as usize,
                    expected_rgba.height() as usize,
                ],
                expected_rgba.as_raw(),
            )
            .with_source_size(source_size);

            let input =
                ColorImage::from_rgba_unmultiplied([3, 2], &raw).with_source_size(source_size);
            let actual = orient_color_image(input, orientation);
            assert_eq!(
                actual.resolution(),
                expected_img.resolution(),
                "{orientation:?}"
            );
            assert_eq!(actual.source_size(), source_size, "{orientation:?}");
            assert_eq!(actual.pixels(), expected_img.pixels(), "{orientation:?}");
        }
    }

    #[test]
    fn still_and_animated_webp_routing_uses_webp_moves() {
        // A 1-frame WebP from webp_animation::Encoder is emitted as a static WebP
        // and stays bounded here; a 2-frame WebP carries ANIM/VP8X and is deferred.
        let mut still_encoder = webp_animation::Encoder::new((16, 16)).unwrap();
        let single_frame = image::RgbaImage::from_pixel(16, 16, image::Rgba([80, 120, 180, 255]));
        still_encoder.add_frame(&single_frame, 0).unwrap();
        let still_webp = still_encoder.finalize(200).unwrap().to_vec();
        assert!(!deferred(&still_webp));
        let decoded = decode_bounded(&still_webp, PHOTO, None, LARGE)
            .expect("static WebP decodes through bounded_image");
        assert_eq!(decoded.resolution(), [16, 16]);

        let anim = animated_webp(16, 16);
        assert!(deferred(&anim));

        // Truncated VP8X / ANIM headers stay bounded instead of deferring to egui_extras.
        assert!(!deferred(b"RIFF\x0d\0\0\0WEBPVP8X\x0a\0\0\0\x02"));
        assert!(!deferred(b"RIFF\x08\0\0\0WEBPANIM"));
    }

    #[test]
    fn decode_bounded_applies_png_cicp_and_linear_downscale() {
        // 2x2 black/white checkerboard PNG scaled to 1x1 averages in linear light (~188).
        let mut checker = image::RgbImage::new(2, 2);
        for y in 0..2 {
            for x in 0..2 {
                let v = if (x + y) % 2 == 0 { 0 } else { 255 };
                checker.put_pixel(x, y, image::Rgb([v, v, v]));
            }
        }
        let mut png = Vec::new();
        checker
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let scaled_img = decode_bounded(&png, PHOTO, Some([1, 1]), LARGE).unwrap();
        assert_eq!(scaled_img.resolution(), [1, 1]);
        let px = scaled_img.pixels()[0];
        assert!(
            (186..=189).contains(&px.r()),
            "expected linear checkerboard average ~188, got {px:?}"
        );

        // PNG with BT.2020 PQ cICP chunk decodes through the HDR SDR tone-mapping path.
        let mut pq_png = Vec::new();
        image::RgbImage::from_pixel(2, 2, image::Rgb([148, 148, 148]))
            .write_to(
                &mut std::io::Cursor::new(&mut pq_png),
                image::ImageFormat::Png,
            )
            .unwrap();
        let mut chunk = Vec::with_capacity(16);
        chunk.extend_from_slice(&4_u32.to_be_bytes());
        chunk.extend_from_slice(b"cICP");
        chunk.extend_from_slice(&[9, 16, 0, 1]);
        let mut crc = u32::MAX;
        for byte in &chunk[4..12] {
            crc ^= u32::from(*byte);
            for _ in 0..8 {
                crc = (crc >> 1) ^ ((crc & 1).wrapping_neg() & 0xedb8_8320);
            }
        }
        chunk.extend_from_slice(&(!crc).to_be_bytes());
        let mut tagged = Vec::with_capacity(pq_png.len() + chunk.len());
        tagged.extend_from_slice(&pq_png[..33]);
        tagged.extend_from_slice(&chunk);
        tagged.extend_from_slice(&pq_png[33..]);

        let decoded = decode_bounded(&tagged, PHOTO, None, LARGE).unwrap();
        assert_eq!(decoded.resolution(), [2, 2]);
        assert!(
            decoded.pixels()[0].r() >= 200,
            "PQ SDR white should tone-map bright, got {:?}",
            decoded.pixels()[0]
        );
    }

    #[test]
    fn fast_lane_thumbnails_preempt_normal_decode_queue() {
        let decoders = Decoders::start(Duration::from_secs(60));
        let (block_tx, block_rx) = std::sync::mpsc::channel::<()>();
        let block_rx = Arc::new(Mutex::new(block_rx));
        let threads = decoder_threads();
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        // Occupy every worker thread so subsequent jobs sit in the queue.
        for _ in 0..threads {
            let rx = Arc::clone(&block_rx);
            let started = started_tx.clone();
            decoders.push(Box::new(move |_| {
                let _ = started.send(());
                let _ = rx.lock().unwrap().recv();
            }));
        }
        for _ in 0..threads {
            started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        }

        let order = Arc::new(Mutex::new(Vec::new()));
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let o1 = Arc::clone(&order);
        let d1 = done_tx.clone();
        decoders.push_with_priority(
            DecodePriority::Normal,
            Box::new(move |_| {
                o1.lock().unwrap().push("normal");
                let _ = d1.send(());
            }),
        );
        let o2 = Arc::clone(&order);
        let d2 = done_tx.clone();
        decoders.push_with_priority(
            DecodePriority::Fast,
            Box::new(move |_| {
                o2.lock().unwrap().push("fast");
                let _ = d2.send(());
            }),
        );

        // Release one worker first so the queued fast job runs before normal.
        block_tx.send(()).unwrap();
        done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        for _ in 1..threads {
            let _ = block_tx.send(());
        }
        done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(*order.lock().unwrap(), vec!["fast", "normal"]);
    }

    #[test]
    fn small_jpeg_thumbnail_decodes_to_cover_box() {
        let mut jpeg = Vec::new();
        image::RgbImage::from_pixel(1600, 1200, image::Rgb([40, 140, 210]))
            .write_to(
                &mut std::io::Cursor::new(&mut jpeg),
                image::ImageFormat::Jpeg,
            )
            .unwrap();
        let decoded = decode_bounded(&jpeg, PHOTO, Some([128, 128]), LARGE).unwrap();
        assert_eq!(decoded.source_size(), egui::vec2(1600.0, 1200.0));
        assert!(decoded.width() <= 200 && decoded.height() <= 200);
        assert!(decoded.width() >= 128 && decoded.height() >= 128);
    }

    #[test]
    fn a_scaled_uri_names_its_box_and_file() {
        let path = std::path::Path::new("/media/photo.jpg");
        let uri = scaled_uri(path, egui::vec2(330.0, 440.0), 2.0);
        assert_eq!(
            parse_scaled(&uri),
            Some(([704, 896], crate::util::image_uri(path).as_str())),
            "{uri}"
        );
        assert_eq!(
            scaled_uri(path, egui::vec2(331.0, 440.0), 2.0),
            uri,
            "a few points more reuse the same texture"
        );
        for kept in ["/media/a.gif", "/media/a.WEBP", "/media/a.svg"] {
            let path = std::path::Path::new(kept);
            assert_eq!(
                scaled_uri(path, egui::vec2(100.0, 100.0), 1.0),
                crate::util::image_uri(path),
                "{kept} keeps its own loader"
            );
        }
    }

    #[test]
    fn the_loader_decodes_a_scaled_uri_small_and_drops_the_file_bytes() {
        let ctx = egui::Context::default();
        let loader = BoundedImageLoader::default();
        let path = std::path::Path::new("/media/big.png");
        let file = crate::util::image_uri(path);
        ctx.include_bytes(file.clone(), encode_png(2000, 1000));
        let uri = scaled_uri(path, egui::vec2(100.0, 100.0), 1.0);
        match resolve(&loader, &ctx, &uri) {
            Ok(ImagePoll::Ready { image }) => {
                assert_eq!(image.resolution(), [256, 128]);
                assert_eq!(image.source_size(), egui::vec2(2000.0, 1000.0));
            }
            Ok(ImagePoll::Pending { .. }) => panic!("the scaled picture timed out decoding"),
            Err(err) => panic!("the scaled picture should decode, got error: {err}"),
        }
        assert!(
            ctx.try_load_bytes(&file).is_err(),
            "the file's bytes are not kept once read"
        );
    }

    #[test]
    fn the_loader_rejects_a_bomb_and_decodes_a_real_thumbnail() {
        let ctx = egui::Context::default();
        let loader = BoundedImageLoader::default();

        let bomb_uri = "bytes://thumb-bomb";
        ctx.include_bytes(bomb_uri.to_owned(), pixel_bomb_png(50_000));
        assert!(
            matches!(resolve(&loader, &ctx, bomb_uri), Err(LoadError::Loading(_))),
            "the bomb never becomes a texture"
        );

        let ok_uri = "bytes://thumb-ok";
        ctx.include_bytes(ok_uri.to_owned(), encode_png(80, 60));
        match resolve(&loader, &ctx, ok_uri) {
            Ok(ImagePoll::Ready { image }) => assert_eq!(image.resolution(), [80, 60]),
            Ok(ImagePoll::Pending { .. }) => panic!("a real thumbnail timed out decoding"),
            Err(err) => panic!("a real thumbnail should decode, got error: {err}"),
        }
    }

    /// Through every installed loader, as a draw would ask: a bomb that would
    /// once have been deferred by its text still never reaches an unbounded one.
    #[test]
    fn the_installed_loaders_reject_a_bomb() {
        let ctx = egui::Context::default();
        install(&ctx);
        let uri = "bytes://thumb-tagged-bomb";
        let mut bomb = pixel_bomb_png(50_000);
        bomb.extend_from_slice(b"<svg");
        ctx.include_bytes(uri.to_owned(), bomb);
        let deadline = Instant::now() + Duration::from_secs(10);
        let result = loop {
            match ctx.try_load_image(uri, SizeHint::default()) {
                Ok(ImagePoll::Pending { .. }) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(2));
                }
                other => break other,
            }
        };
        assert!(
            matches!(result, Err(LoadError::Loading(_))),
            "the bounded loader answers for the bomb"
        );
    }

    #[test]
    fn oriented_helpers_handle_all_eight_exif_orientations() {
        use image::ImageEncoder as _;

        const RED: image::Rgba<u8> = image::Rgba([255, 0, 0, 255]);
        const GREEN: image::Rgba<u8> = image::Rgba([0, 255, 0, 255]);
        const BLUE: image::Rgba<u8> = image::Rgba([0, 0, 255, 255]);
        const YELLOW: image::Rgba<u8> = image::Rgba([255, 255, 0, 255]);

        // 4x2 lossless PNG with four distinct corners:
        // (0,0)=RED, (3,0)=GREEN, (0,1)=BLUE, (3,1)=YELLOW.
        let mut source = image::RgbaImage::from_pixel(4, 2, image::Rgba([128, 128, 128, 255]));
        source.put_pixel(0, 0, RED);
        source.put_pixel(3, 0, GREEN);
        source.put_pixel(0, 1, BLUE);
        source.put_pixel(3, 1, YELLOW);

        let dir = tempfile::tempdir().unwrap();
        let cases = [
            // (tag, expected dims, [top-left, top-right, bottom-left, bottom-right])
            (1u8, (4, 2), [RED, GREEN, BLUE, YELLOW]),
            (2, (4, 2), [GREEN, RED, YELLOW, BLUE]),
            (3, (4, 2), [YELLOW, BLUE, GREEN, RED]),
            (4, (4, 2), [BLUE, YELLOW, RED, GREEN]),
            (5, (2, 4), [RED, BLUE, GREEN, YELLOW]),
            (6, (2, 4), [BLUE, RED, YELLOW, GREEN]),
            (7, (2, 4), [YELLOW, GREEN, BLUE, RED]),
            (8, (2, 4), [GREEN, YELLOW, RED, BLUE]),
        ];

        for (tag, expected_dims, [tl, tr, bl, br]) in cases {
            let mut png = Vec::new();
            let mut encoder = image::codecs::png::PngEncoder::new(&mut png);
            encoder
                .set_exif_metadata(vec![
                    0x49, 0x49, 42, 0, 8, 0, 0, 0, 1, 0, 0x12, 1, 3, 0, 1, 0, 0, 0, tag, 0, 0, 0,
                    0, 0, 0, 0,
                ])
                .expect("sets PNG eXIf orientation");
            encoder
                .write_image(&source, 4, 2, image::ExtendedColorType::Rgba8)
                .expect("encodes PNG");

            assert_eq!(
                oriented_dimensions(&png).expect("reads dims"),
                expected_dims,
                "oriented_dimensions for tag {tag}"
            );

            let (decoded, orientation) = decode_oriented(&png).expect("decodes oriented");
            assert_eq!(
                orientation == image::metadata::Orientation::NoTransforms,
                tag == 1
            );
            let rgba = decoded.into_rgba8();
            let (w, h) = expected_dims;
            assert_eq!(
                rgba.dimensions(),
                expected_dims,
                "decoded dims for tag {tag}"
            );
            assert_eq!(
                [
                    *rgba.get_pixel(0, 0),
                    *rgba.get_pixel(w - 1, 0),
                    *rgba.get_pixel(0, h - 1),
                    *rgba.get_pixel(w - 1, h - 1),
                ],
                [tl, tr, bl, br],
                "corners for tag {tag}"
            );

            // Streaming file decode matches in-memory decode.
            let path = dir.path().join(format!("orient-{tag}.png"));
            std::fs::write(&path, &png).unwrap();
            let (file_decoded, file_orientation) =
                decode_oriented_file(&path).expect("decodes oriented file");
            assert_eq!(file_orientation, orientation);
            assert_eq!(file_decoded.into_rgba8().as_raw(), rgba.as_raw());
        }
    }

    #[test]
    fn oriented_helpers_reject_side_and_allocation_bombs() {
        // Exceeds PHOTO.max_side (30,000 px).
        let side_bomb = pixel_bomb_png(PHOTO.max_side + 1);
        assert!(oriented_dimensions(&side_bomb).is_err());
        assert!(decode_oriented(&side_bomb).is_err());

        // Within PHOTO.max_side, but 25,000 x 25,000 x 4 bytes (2.5 GiB) exceeds
        // PHOTO.max_alloc (512 MiB) and must be rejected before pixel decoding.
        let alloc_bomb = pixel_bomb_png(25_000);
        assert!(oriented_dimensions(&alloc_bomb).is_err());
        assert!(decode_oriented(&alloc_bomb).is_err());
    }

    #[test]
    fn decoder_pool_scales_within_bounds_and_runs_jobs_in_parallel() {
        let threads = decoder_threads();
        assert!(
            (2..=8).contains(&threads),
            "decoder_threads() must stay in 2..=8, got {threads}"
        );
        let decoders = Decoders::start(Duration::from_secs(5));
        let barrier = Arc::new(std::sync::Barrier::new(threads));
        let (done, finished) = std::sync::mpsc::channel();
        for _ in 0..threads {
            let barrier = Arc::clone(&barrier);
            let done = done.clone();
            decoders.push(Box::new(move |_| {
                barrier.wait();
                let _ = done.send(());
            }));
        }
        for _ in 0..threads {
            finished
                .recv_timeout(Duration::from_secs(5))
                .expect("all decoder threads should make progress in parallel");
        }
    }

    #[test]
    fn pdf_thumb_uri_rounds_and_resolves_base_file_uri() {
        let path = std::path::Path::new("/tmp/spec.pdf");
        let uri = pdf_thumb_uri(path, 300);
        assert!(uri.starts_with(PDF_THUMB));
        let (edge, file) = parse_pdf_thumb(&uri).expect("parses pdf thumb uri");
        assert_eq!(edge, 320); // rounded up to SCALE_STEP (64)
        assert_eq!(file, crate::util::image_uri(path));
        assert_eq!(file_of(&uri), crate::util::image_uri(path));
        assert_eq!(parse_pdf_thumb(&pdf_thumb_uri(path, 0)).unwrap().0, 64);
        assert_eq!(
            parse_pdf_thumb(&pdf_thumb_uri(path, 99_999)).unwrap().0,
            2048
        );
    }
}
