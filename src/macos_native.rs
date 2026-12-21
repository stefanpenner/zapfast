//! Native macOS desktop craft:
//!
//! - Force Touch trackpad haptics (`NSHapticFeedbackManager`)
//! - On-device Live Text OCR (`VNRecognizeTextRequest` in Apple's `Vision` framework)
//! - Native Share Sheet (`NSSharingServicePicker`, AirDrop / Messages / Mail / Photos)
//! - Native file drag-out (`NSView::beginDraggingSessionWithItems:event:source:`)
//! - Bounded PDF first-page thumbnails (`CGPDFDocument` + `CGContext`)
//! - Inline Quick Look toggle (`qlmanage -p`, managed child process)
//!
//! Every entry point exposes a clean cross-platform stub on non-macOS targets so
//! callers never scatter platform `#[cfg]` blocks throughout UI code.

use std::path::Path;

/// Decoded first-page PDF thumbnail in premultiplied sRGB RGBA8 layout.
#[derive(Debug, Clone)]
pub struct DecodedPdfThumb {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub page_count: usize,
}

/// Returns `true` when a downloaded attachment is a PDF by file extension or MIME type.
pub fn is_pdf_document(path: &Path, mime: &str) -> bool {
    let ext_pdf = path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("pdf"));
    let mime_pdf = mime
        .split(';')
        .next()
        .map(str::trim)
        .is_some_and(|base| base.eq_ignore_ascii_case("application/pdf"));
    ext_pdf || mime_pdf
}

/// Computes bounded pixel dimensions for a PDF page box (accounting for page
/// rotation in degrees) that fit inside `max_edge` while preserving aspect ratio.
pub(crate) fn pdf_target_dimensions(
    box_width: f64,
    box_height: f64,
    rotation_degrees: i32,
    max_edge: u32,
) -> Option<(u32, u32)> {
    if !box_width.is_finite()
        || !box_height.is_finite()
        || box_width <= 0.0
        || box_height <= 0.0
        || max_edge == 0
    {
        return None;
    }
    let quarter_turns = rotation_degrees.rem_euclid(360) / 90;
    let (w, h) = if quarter_turns % 2 == 1 {
        (box_height, box_width)
    } else {
        (box_width, box_height)
    };
    let limit = f64::from(max_edge.min(2048));
    let scale = (limit / w).min(limit / h);
    let out_w = (w * scale).round().clamp(1.0, limit) as u32;
    let out_h = (h * scale).round().clamp(1.0, limit) as u32;
    Some((out_w, out_h))
}

/// Clamps an egui top-left logical pointer coordinate into an AppKit view's
/// coordinate space (handling both flipped and non-flipped views safely).
pub(crate) fn clamp_view_point(
    pointer: Option<egui::Pos2>,
    view_width: f64,
    view_height: f64,
    is_flipped: bool,
) -> (f64, f64) {
    let w = if view_width.is_finite() && view_width > 0.0 {
        view_width
    } else {
        1.0
    };
    let h = if view_height.is_finite() && view_height > 0.0 {
        view_height
    } else {
        1.0
    };
    let (px, py) = match pointer {
        Some(pos) if pos.x.is_finite() && pos.y.is_finite() => (f64::from(pos.x), f64::from(pos.y)),
        _ => (w * 0.5, h * 0.5),
    };
    let x = px.clamp(1.0, (w - 2.0).max(1.0));
    let y_top = py.clamp(1.0, (h - 2.0).max(1.0));
    let y = if is_flipped { y_top } else { h - y_top };
    (x, y.clamp(1.0, (h - 2.0).max(1.0)))
}

/// Triggers a subtle Force Touch alignment haptic (snap-to-fit, swipe step).
pub fn haptic_alignment() {
    imp::haptic_alignment();
}

/// Triggers a subtle Force Touch generic haptic (reaction toggle/drop).
pub fn haptic_generic() {
    imp::haptic_generic();
}

/// Runs on-device Apple Vision text recognition (`VNRecognizeTextRequest`) on
/// `path`. Must be called on a background thread; never blocks the UI thread.
pub fn recognize_text_from_image(path: &Path) -> Result<String, String> {
    imp::recognize_text_from_image(path)
}

/// Presents macOS's native `NSSharingServicePicker` (AirDrop, Messages, Mail,
/// Photos, etc.) anchored at `pointer_pos` in window logical coordinates.
pub fn show_share_sheet(path: &Path, pointer_pos: Option<egui::Pos2>) -> Result<(), String> {
    imp::show_share_sheet(path, pointer_pos)
}

/// Starts a native macOS drag-out session for a file from `origin_rect` in
/// window logical coordinates. Returns `true` if a drag session was initiated.
pub fn begin_file_drag(path: &Path, origin_rect: egui::Rect) -> bool {
    imp::begin_file_drag(path, origin_rect)
}

/// Renders only page 1 of a local PDF into a bounded sRGB premultiplied RGBA8
/// thumbnail. Returns `None` for invalid, empty, encrypted/locked, or huge files.
pub fn render_pdf_first_page(path: &Path, max_edge: u32) -> Option<DecodedPdfThumb> {
    imp::render_pdf_first_page(path, max_edge)
}

/// Toggles macOS Quick Look (`qlmanage -p`) for `path`. Returns `Ok(true)` when
/// opened and `Ok(false)` when toggled closed for the same path.
pub fn toggle_quick_look(path: &Path) -> Result<bool, String> {
    imp::toggle_quick_look(path)
}

/// Closes any active Quick Look preview spawned by ZapFast.
pub fn close_quick_look() {
    imp::close_quick_look();
}

#[cfg(target_os = "macos")]
mod imp {
    use std::ffi::{c_int, c_void};
    use std::os::unix::ffi::OsStrExt;
    use std::path::{Path, PathBuf};
    use std::process::{Child, Command, Stdio};
    use std::ptr;
    use std::sync::{Mutex, OnceLock};

    use objc2::rc::{Retained, autoreleasepool};
    use objc2::runtime::{AnyClass, AnyObject, Bool, NSObject, NSObjectProtocol};
    use objc2::{AnyThread, MainThreadMarker, class, define_class, msg_send, sel};
    use objc2_app_kit::{NSApplication, NSView};
    use objc2_foundation::{NSPoint, NSRect, NSSize, NSString};

    use super::{DecodedPdfThumb, clamp_view_point, pdf_target_dimensions};

    /// `NSHapticFeedbackPatternGeneric = 0` (`<AppKit/NSHapticFeedback.h>`).
    const HAPTIC_PATTERN_GENERIC: isize = 0;
    /// `NSHapticFeedbackPatternAlignment = 1` (`<AppKit/NSHapticFeedback.h>`).
    const HAPTIC_PATTERN_ALIGNMENT: isize = 1;
    /// `NSHapticFeedbackPerformanceTimeNow = 1` (`<AppKit/NSHapticFeedback.h>`).
    const HAPTIC_TIME_NOW: usize = 1;

    /// `VNRequestTextRecognitionLevelAccurate = 0` (`<Vision/VNRecognizeTextRequest.h>`).
    const VN_RECOGNITION_LEVEL_ACCURATE: isize = 0;

    /// `NSRectEdgeMinY = 1` (`<Foundation/NSGeometry.h>`).
    const NS_RECT_EDGE_MIN_Y: usize = 1;
    /// `NSDragOperationCopy = 1` (`<AppKit/NSDragging.h>`).
    const NS_DRAG_OPERATION_COPY: usize = 1;
    /// `NSEventTypeLeftMouseDown = 1`, `NSEventTypeLeftMouseDragged = 6`.
    const NS_EVENT_LEFT_MOUSE_DOWN: usize = 1;
    const NS_EVENT_LEFT_MOUSE_DRAGGED: usize = 6;

    /// `kCGPDFMediaBox = 0`, `kCGPDFCropBox = 1` (`<CoreGraphics/CGPDFPage.h>`).
    const CG_PDF_MEDIA_BOX: c_int = 0;
    const CG_PDF_CROP_BOX: c_int = 1;
    /// `kCGImageAlphaPremultipliedLast = 1`.
    const CG_IMAGE_ALPHA_PREMULTIPLIED_LAST: u32 = 1;
    /// `kCGInterpolationHigh = 3`.
    const CG_INTERPOLATION_HIGH: c_int = 3;
    /// `kCFNumberSInt32Type = 3`, `kCFNumberSInt64Type = 4`.
    const CF_NUMBER_SINT32_TYPE: isize = 3;
    const CF_NUMBER_SINT64_TYPE: isize = 4;

    /// Max file size accepted for OCR or PDF thumbnail rendering (64 MiB).
    const MAX_INPUT_FILE_BYTES: u64 = 64 * 1024 * 1024;
    /// Max dimension handed to Vision OCR (keeps memory bounded on huge photos).
    const MAX_OCR_EDGE: u32 = 4096;
    /// Max declared pixel dimension accepted before ImageIO decoding for OCR.
    const MAX_OCR_SOURCE_SIDE: u32 = 30_000;
    /// Max decoded byte budget for OCR source image (512 MiB).
    const MAX_OCR_ALLOC: u64 = 512 * 1024 * 1024;
    /// Max PDF thumbnail pixel buffer size (16 MiB).
    const MAX_PDF_THUMB_BYTES: usize = 16 * 1024 * 1024;

    #[repr(C)]
    struct CfTypeCallBacks {
        _opaque: [u8; 0],
    }

    #[repr(C)]
    struct CgImage {
        _opaque: [u8; 0],
    }

    // SAFETY: CoreGraphics `CGImage` has Objective-C encoding `{CGImage=}` and
    // is passed by opaque pointer (`^{CGImage=}`) to Vision's `initWithCGImage:`.
    unsafe impl objc2::encode::Encode for CgImage {
        const ENCODING: objc2::encode::Encoding = objc2::encode::Encoding::Struct("CGImage", &[]);
    }

    // SAFETY: Pointer encoding for `CGImageRef` (`^{CGImage=}`).
    unsafe impl objc2::encode::RefEncode for CgImage {
        const ENCODING_REF: objc2::encode::Encoding =
            objc2::encode::Encoding::Pointer(&<Self as objc2::encode::Encode>::ENCODING);
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CgPoint {
        x: f64,
        y: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CgSize {
        width: f64,
        height: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CgRect {
        origin: CgPoint,
        size: CgSize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CgAffineTransform {
        a: f64,
        b: f64,
        c: f64,
        d: f64,
        tx: f64,
        ty: f64,
    }

    #[link(name = "Vision", kind = "framework")]
    unsafe extern "C" {}

    #[link(name = "ImageIO", kind = "framework")]
    unsafe extern "C" {}

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {}

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        static kCFAllocatorNull: *const c_void;
        static kCFBooleanTrue: *const c_void;
        static kCFTypeDictionaryKeyCallBacks: CfTypeCallBacks;
        static kCFTypeDictionaryValueCallBacks: CfTypeCallBacks;

        static kCGColorSpaceSRGB: *const c_void;
        static kCGImagePropertyPixelWidth: *const c_void;
        static kCGImagePropertyPixelHeight: *const c_void;
        static kCGImageSourceCreateThumbnailFromImageAlways: *const c_void;
        static kCGImageSourceThumbnailMaxPixelSize: *const c_void;
        static kCGImageSourceCreateThumbnailWithTransform: *const c_void;

        fn CFRelease(cf: *const c_void);
        fn CFGetTypeID(cf: *const c_void) -> usize;
        fn CFNumberGetTypeID() -> usize;
        fn CFNumberCreate(
            allocator: *const c_void,
            the_type: isize,
            value_ptr: *const c_void,
        ) -> *const c_void;
        fn CFNumberGetValue(number: *const c_void, the_type: isize, value_ptr: *mut c_void) -> u8;
        fn CFDictionaryCreate(
            allocator: *const c_void,
            keys: *const *const c_void,
            values: *const *const c_void,
            num_values: isize,
            key_callbacks: *const c_void,
            value_callbacks: *const c_void,
        ) -> *const c_void;
        fn CFDictionaryGetValue(the_dict: *const c_void, key: *const c_void) -> *const c_void;
        fn CFDataCreateWithBytesNoCopy(
            allocator: *const c_void,
            bytes: *const u8,
            length: isize,
            bytes_deallocator: *const c_void,
        ) -> *mut c_void;
        fn CFURLCreateFromFileSystemRepresentation(
            allocator: *const c_void,
            buffer: *const u8,
            buf_len: isize,
            is_directory: u8,
        ) -> *mut c_void;

        fn CGColorSpaceCreateWithName(name: *const c_void) -> *mut c_void;
        fn CGImageSourceCreateWithData(data: *const c_void, options: *const c_void) -> *mut c_void;
        fn CGImageSourceCopyPropertiesAtIndex(
            isrc: *mut c_void,
            index: usize,
            options: *const c_void,
        ) -> *mut c_void;
        fn CGImageSourceCreateThumbnailAtIndex(
            isrc: *mut c_void,
            index: usize,
            options: *const c_void,
        ) -> *mut c_void;

        fn CGPDFDocumentCreateWithURL(url: *const c_void) -> *mut c_void;
        fn CGPDFDocumentIsEncrypted(document: *mut c_void) -> bool;
        fn CGPDFDocumentIsUnlocked(document: *mut c_void) -> bool;
        fn CGPDFDocumentGetNumberOfPages(document: *mut c_void) -> usize;
        fn CGPDFDocumentGetPage(document: *mut c_void, page_number: usize) -> *mut c_void;
        fn CGPDFPageGetBoxRect(page: *mut c_void, box_kind: c_int) -> CgRect;
        fn CGPDFPageGetRotationAngle(page: *mut c_void) -> c_int;
        fn CGPDFPageGetDrawingTransform(
            page: *mut c_void,
            box_kind: c_int,
            rect: CgRect,
            rotate: c_int,
            preserve_aspect_ratio: bool,
        ) -> CgAffineTransform;

        fn CGBitmapContextCreate(
            data: *mut c_void,
            width: usize,
            height: usize,
            bits_per_component: usize,
            bytes_per_row: usize,
            space: *mut c_void,
            bitmap_info: u32,
        ) -> *mut c_void;
        fn CGContextSetInterpolationQuality(ctx: *mut c_void, quality: c_int);
        fn CGContextSetRGBFillColor(ctx: *mut c_void, r: f64, g: f64, b: f64, a: f64);
        fn CGContextFillRect(ctx: *mut c_void, rect: CgRect);
        fn CGContextConcatCTM(ctx: *mut c_void, transform: CgAffineTransform);
        fn CGContextDrawPDFPage(ctx: *mut c_void, page: *mut c_void);
    }

    struct CfRef(*mut c_void);

    impl CfRef {
        fn new(ptr: *mut c_void) -> Option<Self> {
            if ptr.is_null() { None } else { Some(Self(ptr)) }
        }

        fn as_ptr(&self) -> *mut c_void {
            self.0
        }
    }

    impl Drop for CfRef {
        fn drop(&mut self) {
            // SAFETY: `self.0` is a non-null CoreFoundation object owned by `self`.
            unsafe { CFRelease(self.0.cast_const()) };
        }
    }

    // =========================================================================
    // Force Touch Haptics
    // =========================================================================

    fn perform_haptic(pattern: isize) {
        if MainThreadMarker::new().is_none() {
            return;
        }
        autoreleasepool(|_pool| {
            let Some(manager) = AnyClass::get(c"NSHapticFeedbackManager") else {
                return;
            };
            // SAFETY: `defaultPerformer` is a standard AppKit class method on
            // `NSHapticFeedbackManager`, called on the main thread.
            let performer: *mut AnyObject = unsafe { msg_send![manager, defaultPerformer] };
            if performer.is_null() {
                return;
            }
            // SAFETY: `performFeedbackPattern:performanceTime:` is a standard
            // `NSHapticFeedbackPerformer` protocol method; safe no-op on hardware
            // without Force Touch.
            unsafe {
                let _: () = msg_send![
                    performer,
                    performFeedbackPattern: pattern,
                    performanceTime: HAPTIC_TIME_NOW
                ];
            }
        });
    }

    pub fn haptic_alignment() {
        perform_haptic(HAPTIC_PATTERN_ALIGNMENT);
    }

    pub fn haptic_generic() {
        perform_haptic(HAPTIC_PATTERN_GENERIC);
    }

    // =========================================================================
    // Vision On-Device Live Text OCR
    // =========================================================================

    unsafe fn cf_dict_u32(dict: *const c_void, key: *const c_void) -> Option<u32> {
        // SAFETY: Caller passes a valid `CFDictionaryRef` and `CFStringRef`.
        let val = unsafe { CFDictionaryGetValue(dict, key) };
        if val.is_null() {
            return None;
        }
        // SAFETY: `val` is a non-null CoreFoundation object.
        if unsafe { CFGetTypeID(val) != CFNumberGetTypeID() } {
            return None;
        }
        let mut out: i64 = 0;
        // SAFETY: Verified `val` is a `CFNumberRef`.
        let ok = unsafe { CFNumberGetValue(val, CF_NUMBER_SINT64_TYPE, (&raw mut out).cast()) };
        if ok == 0 {
            return None;
        }
        u32::try_from(out).ok()
    }

    /// Creates a bounded, EXIF-oriented `CGImageRef` from raw image bytes for
    /// Vision OCR, preventing pixel bombs or huge images from exhausting memory.
    fn bounded_cg_image_for_ocr(bytes: &[u8]) -> Result<CfRef, String> {
        if bytes.is_empty() {
            return Err("empty image file".to_owned());
        }
        let len = isize::try_from(bytes.len()).map_err(|_| "image too large".to_owned())?;
        // SAFETY: `bytes` stays alive for the lifetime of `data` and `src`.
        let data = CfRef::new(unsafe {
            CFDataCreateWithBytesNoCopy(ptr::null(), bytes.as_ptr(), len, kCFAllocatorNull)
        })
        .ok_or_else(|| "could not wrap image bytes".to_owned())?;
        // SAFETY: `data` is a valid `CFDataRef`.
        let src = CfRef::new(unsafe {
            CGImageSourceCreateWithData(data.as_ptr().cast_const(), ptr::null())
        })
        .ok_or_else(|| "could not open image source".to_owned())?;
        // SAFETY: `src` is a valid `CGImageSourceRef`.
        let props =
            CfRef::new(unsafe { CGImageSourceCopyPropertiesAtIndex(src.as_ptr(), 0, ptr::null()) })
                .ok_or_else(|| "could not inspect image metadata".to_owned())?;
        let dict = props.as_ptr().cast_const();
        // SAFETY: `dict` is a valid `CFDictionaryRef` and keys are static constants.
        let (w, h) = unsafe {
            (
                cf_dict_u32(dict, kCGImagePropertyPixelWidth),
                cf_dict_u32(dict, kCGImagePropertyPixelHeight),
            )
        };
        let (Some(w), Some(h)) = (w, h) else {
            return Err("image has no dimensions".to_owned());
        };
        if w == 0
            || h == 0
            || w > MAX_OCR_SOURCE_SIDE
            || h > MAX_OCR_SOURCE_SIDE
            || u64::from(w)
                .checked_mul(u64::from(h))
                .and_then(|px| px.checked_mul(4))
                .is_none_or(|alloc| alloc > MAX_OCR_ALLOC)
        {
            return Err("image exceeds OCR size bounds".to_owned());
        }

        let max_px = i32::try_from(w.max(h).min(MAX_OCR_EDGE)).unwrap_or(MAX_OCR_EDGE as i32);
        // SAFETY: `max_px` is a valid `i32` on the stack.
        let cf_max_px = CfRef::new(unsafe {
            CFNumberCreate(
                ptr::null(),
                CF_NUMBER_SINT32_TYPE,
                (&raw const max_px).cast(),
            )
            .cast_mut()
        })
        .ok_or_else(|| "could not build OCR decode options".to_owned())?;
        // SAFETY: Static CoreFoundation/ImageIO keys and valid `cf_max_px`.
        let opts = CfRef::new(unsafe {
            let keys = [
                kCGImageSourceCreateThumbnailFromImageAlways,
                kCGImageSourceThumbnailMaxPixelSize,
                kCGImageSourceCreateThumbnailWithTransform,
            ];
            let values = [
                kCFBooleanTrue,
                cf_max_px.as_ptr().cast_const(),
                kCFBooleanTrue,
            ];
            CFDictionaryCreate(
                ptr::null(),
                keys.as_ptr(),
                values.as_ptr(),
                3,
                (&raw const kCFTypeDictionaryKeyCallBacks).cast(),
                (&raw const kCFTypeDictionaryValueCallBacks).cast(),
            )
            .cast_mut()
        })
        .ok_or_else(|| "could not create OCR options dictionary".to_owned())?;

        // SAFETY: `src` and `opts` are valid CoreFoundation objects.
        let cg = CfRef::new(unsafe {
            CGImageSourceCreateThumbnailAtIndex(src.as_ptr(), 0, opts.as_ptr().cast_const())
        })
        .ok_or_else(|| "could not decode image for OCR".to_owned())?;
        drop(opts);
        drop(cf_max_px);
        drop(props);
        drop(src);
        drop(data);
        Ok(cg)
    }

    /// Serializes Apple Vision `VNRecognizeTextRequest` execution so concurrent
    /// invocations never contend on CoreML/Espresso model initialization or
    /// spike memory with simultaneous high-res OCR buffers.
    static OCR_LOCK: Mutex<()> = Mutex::new(());

    pub fn recognize_text_from_image(path: &Path) -> Result<String, String> {
        let meta = std::fs::metadata(path).map_err(|err| err.to_string())?;
        if !meta.is_file() {
            return Err("path is not a regular file".to_owned());
        }
        if meta.len() == 0 {
            return Err("image file is empty".to_owned());
        }
        if meta.len() > MAX_INPUT_FILE_BYTES {
            return Err("image file is too large for OCR".to_owned());
        }
        let bytes = std::fs::read(path).map_err(|err| err.to_string())?;
        let _ocr_guard = OCR_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());

        autoreleasepool(|_pool| {
            let cg = bounded_cg_image_for_ocr(&bytes)?;
            let Some(handler_cls) = AnyClass::get(c"VNImageRequestHandler") else {
                return Err("Vision framework unavailable".to_owned());
            };
            let Some(request_cls) = AnyClass::get(c"VNRecognizeTextRequest") else {
                return Err("VNRecognizeTextRequest unavailable".to_owned());
            };
            let dict_cls = class!(NSDictionary);
            let array_cls = class!(NSArray);

            // SAFETY: Empty NSDictionary for Vision handler options.
            let empty_dict: *mut AnyObject = unsafe { msg_send![dict_cls, dictionary] };
            if empty_dict.is_null() {
                return Err("could not allocate Vision options".to_owned());
            }

            // SAFETY: Allocates and initializes a `VNImageRequestHandler` with
            // our valid `CGImageRef` and empty options dictionary.
            let cg_ref: *const CgImage = cg.as_ptr().cast();
            let handler: Option<Retained<AnyObject>> = unsafe {
                let raw: *mut AnyObject = msg_send![handler_cls, alloc];
                let init: *mut AnyObject =
                    msg_send![raw, initWithCGImage: cg_ref, options: empty_dict];
                Retained::from_raw(init)
            };
            let Some(handler) = handler else {
                return Err("could not create Vision image handler".to_owned());
            };

            // SAFETY: Allocates and initializes a `VNRecognizeTextRequest`.
            let request: Option<Retained<AnyObject>> = unsafe {
                let raw: *mut AnyObject = msg_send![request_cls, alloc];
                let init: *mut AnyObject = msg_send![raw, init];
                Retained::from_raw(init)
            };
            let Some(request) = request else {
                return Err("could not create Vision text request".to_owned());
            };

            // SAFETY: Standard `VNRecognizeTextRequest` configuration properties.
            unsafe {
                let _: () =
                    msg_send![&*request, setRecognitionLevel: VN_RECOGNITION_LEVEL_ACCURATE];
                let _: () = msg_send![&*request, setUsesLanguageCorrection: Bool::YES];
                let supports_auto: Bool = msg_send![
                    &*request,
                    respondsToSelector: sel!(setAutomaticallyDetectsLanguage:)
                ];
                if supports_auto.as_bool() {
                    let _: () = msg_send![&*request, setAutomaticallyDetectsLanguage: Bool::YES];
                }
            }

            let req_ptr: *const AnyObject = &*request;
            // SAFETY: Creates an autoreleased single-element `NSArray`.
            let requests: *mut AnyObject =
                unsafe { msg_send![array_cls, arrayWithObject: req_ptr] };
            if requests.is_null() {
                return Err("could not create Vision request array".to_owned());
            }

            let mut err_ptr: *mut AnyObject = ptr::null_mut();
            // SAFETY: Synchronously executes Vision text recognition on this
            // background thread; `err_ptr` receives any autoreleased `NSError`.
            let ok: Bool =
                unsafe { msg_send![&*handler, performRequests: requests, error: &mut err_ptr] };
            if !ok.as_bool() {
                let detail = if !err_ptr.is_null() {
                    // SAFETY: `err_ptr` is a valid `NSError` populated by Vision.
                    let desc: *mut NSString = unsafe { msg_send![err_ptr, localizedDescription] };
                    if desc.is_null() {
                        "Vision OCR failed".to_owned()
                    } else {
                        // SAFETY: `desc` is a valid autoreleased `NSString`.
                        unsafe { (&*desc).to_string() }
                    }
                } else {
                    "Vision OCR failed".to_owned()
                };
                return Err(detail);
            }

            // SAFETY: `results` returns an autoreleased `NSArray<VNRecognizedTextObservation *> *`.
            let results: *mut AnyObject = unsafe { msg_send![&*request, results] };
            if results.is_null() {
                return Ok(String::new());
            }
            // SAFETY: `results` is a valid `NSArray`.
            let count: usize = unsafe { msg_send![results, count] };
            let mut lines = Vec::with_capacity(count);
            for idx in 0..count {
                // SAFETY: `idx < count` in `results`.
                let obs: *mut AnyObject = unsafe { msg_send![results, objectAtIndex: idx] };
                if obs.is_null() {
                    continue;
                }
                // SAFETY: `topCandidates:1` returns `NSArray<VNRecognizedText *> *`.
                let candidates: *mut AnyObject = unsafe { msg_send![obs, topCandidates: 1usize] };
                if candidates.is_null() {
                    continue;
                }
                // SAFETY: `firstObject` returns nullable `VNRecognizedText *`.
                let best: *mut AnyObject = unsafe { msg_send![candidates, firstObject] };
                if best.is_null() {
                    continue;
                }
                // SAFETY: `string` returns an autoreleased `NSString *`.
                let text: *mut NSString = unsafe { msg_send![best, string] };
                if text.is_null() {
                    continue;
                }
                // SAFETY: `text` is a valid `NSString`.
                let line = unsafe { (&*text).to_string() };
                let trimmed = line.trim();
                if !trimmed.is_empty() {
                    lines.push(trimmed.to_owned());
                }
            }
            drop(handler);
            drop(request);
            drop(cg);
            Ok(lines.join("\n"))
        })
    }

    // =========================================================================
    // Native Share Sheet (NSSharingServicePicker)
    // =========================================================================

    fn key_content_view(mtm: MainThreadMarker) -> Option<Retained<NSView>> {
        let app = NSApplication::sharedApplication(mtm);
        let window = app.keyWindow().or_else(|| app.mainWindow())?;
        window.contentView()
    }

    pub fn show_share_sheet(path: &Path, pointer_pos: Option<egui::Pos2>) -> Result<(), String> {
        let Some(mtm) = MainThreadMarker::new() else {
            return Err("share sheet requires the main thread".to_owned());
        };
        if !path.is_file() {
            return Err("file is unavailable".to_owned());
        }
        let Some(path_str) = path.to_str() else {
            return Err("file path is not valid UTF-8".to_owned());
        };
        autoreleasepool(|_pool| {
            let Some(view) = key_content_view(mtm) else {
                return Err("no active window".to_owned());
            };
            let Some(picker_cls) = AnyClass::get(c"NSSharingServicePicker") else {
                return Err("NSSharingServicePicker unavailable".to_owned());
            };
            let ns_path = NSString::from_str(path_str);
            let url_cls = class!(NSURL);
            let array_cls = class!(NSArray);

            // SAFETY: Creates an autoreleased file `NSURL` from `ns_path`.
            let url: *mut AnyObject = unsafe { msg_send![url_cls, fileURLWithPath: &*ns_path] };
            if url.is_null() {
                return Err("could not create file URL".to_owned());
            }
            // SAFETY: Wraps `url` in an autoreleased `NSArray`.
            let items: *mut AnyObject = unsafe { msg_send![array_cls, arrayWithObject: url] };
            if items.is_null() {
                return Err("could not create share items".to_owned());
            }
            // SAFETY: Allocates and initializes an `NSSharingServicePicker`.
            let picker: Option<Retained<AnyObject>> = unsafe {
                let raw: *mut AnyObject = msg_send![picker_cls, alloc];
                let init: *mut AnyObject = msg_send![raw, initWithItems: items];
                Retained::from_raw(init)
            };
            let Some(picker) = picker else {
                return Err("could not initialize share picker".to_owned());
            };

            let bounds = view.bounds();
            let is_flipped = view.isFlipped();
            let (x, y) = clamp_view_point(
                pointer_pos,
                bounds.size.width,
                bounds.size.height,
                is_flipped,
            );
            let anchor = NSRect::new(NSPoint::new(x, y), NSSize::new(1.0, 1.0));
            let view_ptr: *const NSView = &*view;
            // SAFETY: Presents the native AppKit sharing menu relative to `anchor`
            // on the main thread. AppKit retains the menu while visible.
            unsafe {
                let _: () = msg_send![
                    &*picker,
                    showRelativeToRect: anchor,
                    ofView: view_ptr,
                    preferredEdge: NS_RECT_EDGE_MIN_Y
                ];
            }
            Ok(())
        })
    }

    // =========================================================================
    // Native File Drag-Out (NSDraggingSession)
    // =========================================================================

    define_class!(
        // SAFETY: `NSObject` has no subclassing requirements and `DragSource`
        // has no `Drop` implementation or ivars.
        #[unsafe(super(NSObject))]
        struct DragSource;

        impl DragSource {
            #[unsafe(method(draggingSession:sourceOperationMaskForDraggingContext:))]
            fn source_operation_mask(
                &self,
                _session: Option<&AnyObject>,
                _context: isize,
            ) -> usize {
                NS_DRAG_OPERATION_COPY
            }
        }

        unsafe impl NSObjectProtocol for DragSource {}
    );

    // SAFETY: `DragSource` holds zero mutable state and only returns a constant.
    unsafe impl Send for DragSource {}
    unsafe impl Sync for DragSource {}

    fn shared_drag_source() -> &'static DragSource {
        static SOURCE: OnceLock<Retained<DragSource>> = OnceLock::new();
        SOURCE.get_or_init(|| {
            let this = DragSource::alloc().set_ivars(());
            // SAFETY: `NSObject`'s designated `init` on a freshly allocated instance.
            unsafe { msg_send![super(this), init] }
        })
    }

    pub fn begin_file_drag(path: &Path, origin_rect: egui::Rect) -> bool {
        let Some(mtm) = MainThreadMarker::new() else {
            return false;
        };
        if !path.is_file() {
            return false;
        }
        let Some(path_str) = path.to_str() else {
            return false;
        };
        autoreleasepool(|_pool| {
            let app = NSApplication::sharedApplication(mtm);
            // SAFETY: `currentEvent` is a standard `NSApplication` property.
            let event: *mut AnyObject = unsafe { msg_send![&*app, currentEvent] };
            if event.is_null() {
                return false;
            }
            // SAFETY: `type` returns `NSEventType` (`NSUInteger`).
            let event_type: usize = unsafe { msg_send![event, type] };
            if event_type != NS_EVENT_LEFT_MOUSE_DOWN && event_type != NS_EVENT_LEFT_MOUSE_DRAGGED {
                return false;
            }
            let Some(view) = key_content_view(mtm) else {
                return false;
            };
            let Some(drag_item_cls) = AnyClass::get(c"NSDraggingItem") else {
                return false;
            };
            let Some(ns_image_cls) = AnyClass::get(c"NSImage") else {
                return false;
            };
            let ns_path = NSString::from_str(path_str);
            let url_cls = class!(NSURL);
            let array_cls = class!(NSArray);

            // SAFETY: Creates a file `NSURL` (which conforms to `NSPasteboardWriting`).
            let url: *mut AnyObject = unsafe { msg_send![url_cls, fileURLWithPath: &*ns_path] };
            if url.is_null() {
                return false;
            }

            // SAFETY: Allocates and initializes an `NSDraggingItem` with the file URL.
            let drag_item: Option<Retained<AnyObject>> = unsafe {
                let raw: *mut AnyObject = msg_send![drag_item_cls, alloc];
                let init: *mut AnyObject = msg_send![raw, initWithPasteboardWriter: url];
                Retained::from_raw(init)
            };
            let Some(drag_item) = drag_item else {
                return false;
            };

            // Build a lightweight preview image for the drag badge (thumbnail of
            // the image itself, falling back to Finder's file icon).
            // SAFETY: `initWithContentsOfFile:` returns a retained `NSImage` or nil.
            let preview_image: Option<Retained<AnyObject>> = unsafe {
                let raw: *mut AnyObject = msg_send![ns_image_cls, alloc];
                let init: *mut AnyObject = msg_send![raw, initWithContentsOfFile: &*ns_path];
                Retained::from_raw(init)
            };
            let preview_ptr: *mut AnyObject = match &preview_image {
                Some(img) => (&**img as *const AnyObject).cast_mut(),
                None => {
                    let ws = objc2_app_kit::NSWorkspace::sharedWorkspace();
                    // SAFETY: `iconForFile:` returns an autoreleased `NSImage`.
                    unsafe { msg_send![&*ws, iconForFile: &*ns_path] }
                }
            };

            let bounds = view.bounds();
            let is_flipped = view.isFlipped();
            let max_side = 140.0_f64;
            let orig_w = f64::from(origin_rect.width().max(48.0));
            let orig_h = f64::from(origin_rect.height().max(48.0));
            let scale = (max_side / orig_w).min(max_side / orig_h).min(1.0);
            let drag_w = (orig_w * scale).clamp(48.0, max_side);
            let drag_h = (orig_h * scale).clamp(48.0, max_side);
            let (cx, cy) = clamp_view_point(
                Some(origin_rect.center()),
                bounds.size.width,
                bounds.size.height,
                is_flipped,
            );
            let drag_frame = NSRect::new(
                NSPoint::new(cx - drag_w * 0.5, cy - drag_h * 0.5),
                NSSize::new(drag_w, drag_h),
            );
            // SAFETY: `setDraggingFrame:contents:` configures the drag preview
            // image and bounds on our retained `NSDraggingItem`.
            unsafe {
                let _: () = msg_send![
                    &*drag_item,
                    setDraggingFrame: drag_frame,
                    contents: preview_ptr
                ];
            }

            let item_ptr: *const AnyObject = &*drag_item;
            // SAFETY: Wraps `drag_item` in an autoreleased `NSArray`.
            let items: *mut AnyObject = unsafe { msg_send![array_cls, arrayWithObject: item_ptr] };
            if items.is_null() {
                return false;
            }

            let source: &AnyObject = shared_drag_source();
            // SAFETY: Starts an AppKit file dragging session from the key view on
            // the main thread with a valid mouse event and `NSDraggingSource`.
            let session: *mut AnyObject = unsafe {
                msg_send![
                    &*view,
                    beginDraggingSessionWithItems: items,
                    event: event,
                    source: source
                ]
            };
            !session.is_null()
        })
    }

    // =========================================================================
    // Bounded PDF First-Page Thumbnails (CGPDFDocument + CGContext)
    // =========================================================================

    pub fn render_pdf_first_page(path: &Path, max_edge: u32) -> Option<DecodedPdfThumb> {
        if max_edge == 0 {
            return None;
        }
        let meta = std::fs::metadata(path).ok()?;
        if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_INPUT_FILE_BYTES {
            return None;
        }
        let raw_path = path.as_os_str().as_bytes();
        let path_len = isize::try_from(raw_path.len()).ok()?;
        if path_len <= 0 {
            return None;
        }

        autoreleasepool(|_pool| {
            // SAFETY: `raw_path` is a valid byte slice of `path_len` bytes.
            let url = CfRef::new(unsafe {
                CFURLCreateFromFileSystemRepresentation(ptr::null(), raw_path.as_ptr(), path_len, 0)
            })?;
            // SAFETY: `url` is a valid `CFURLRef`.
            let doc = CfRef::new(unsafe { CGPDFDocumentCreateWithURL(url.as_ptr().cast_const()) })?;

            // Never render or prompt on password-protected / locked PDFs.
            // SAFETY: `doc` is a valid `CGPDFDocumentRef`.
            if unsafe {
                CGPDFDocumentIsEncrypted(doc.as_ptr()) && !CGPDFDocumentIsUnlocked(doc.as_ptr())
            } {
                return None;
            }
            // SAFETY: `doc` is a valid `CGPDFDocumentRef`.
            let page_count = unsafe { CGPDFDocumentGetNumberOfPages(doc.as_ptr()) };
            if page_count == 0 {
                return None;
            }
            // Render ONLY page 1 (1-indexed in CoreGraphics), never scanning all pages.
            // SAFETY: `doc` is valid and `page_count >= 1`; the returned `CGPDFPageRef`
            // is owned by `doc` and stays valid while `doc` is alive.
            let page = unsafe { CGPDFDocumentGetPage(doc.as_ptr(), 1) };
            if page.is_null() {
                return None;
            }

            // Prefer crop box; fall back to media box if empty or degenerate.
            // SAFETY: `page` is a valid `CGPDFPageRef`.
            let crop = unsafe { CGPDFPageGetBoxRect(page, CG_PDF_CROP_BOX) };
            let (box_kind, page_box) = if crop.size.width.is_finite()
                && crop.size.height.is_finite()
                && crop.size.width > 0.0
                && crop.size.height > 0.0
            {
                (CG_PDF_CROP_BOX, crop)
            } else {
                // SAFETY: `page` is a valid `CGPDFPageRef`.
                let media = unsafe { CGPDFPageGetBoxRect(page, CG_PDF_MEDIA_BOX) };
                (CG_PDF_MEDIA_BOX, media)
            };
            // SAFETY: `page` is a valid `CGPDFPageRef`.
            let rotation = unsafe { CGPDFPageGetRotationAngle(page) };
            let (dst_w, dst_h) = pdf_target_dimensions(
                page_box.size.width,
                page_box.size.height,
                rotation,
                max_edge,
            )?;

            let w = usize::try_from(dst_w).ok()?;
            let h = usize::try_from(dst_h).ok()?;
            let bpr = w.checked_mul(4)?;
            let total = bpr.checked_mul(h)?;
            if total == 0 || total > MAX_PDF_THUMB_BYTES {
                return None;
            }

            // SAFETY: `kCGColorSpaceSRGB` is a static CoreGraphics constant.
            let space = CfRef::new(unsafe { CGColorSpaceCreateWithName(kCGColorSpaceSRGB) })?;
            let mut rgba = vec![0u8; total];
            // SAFETY: `rgba` remains exclusively owned and pinned in memory
            // until `ctx` is dropped.
            let ctx = CfRef::new(unsafe {
                CGBitmapContextCreate(
                    rgba.as_mut_ptr().cast(),
                    w,
                    h,
                    8,
                    bpr,
                    space.as_ptr(),
                    CG_IMAGE_ALPHA_PREMULTIPLIED_LAST,
                )
            })?;

            let dst_rect = CgRect {
                origin: CgPoint { x: 0.0, y: 0.0 },
                size: CgSize {
                    width: f64::from(dst_w),
                    height: f64::from(dst_h),
                },
            };
            // SAFETY: `ctx` and `page` are valid CoreGraphics handles; draws white
            // paper backing followed by page 1 scaled to `dst_rect`.
            unsafe {
                CGContextSetInterpolationQuality(ctx.as_ptr(), CG_INTERPOLATION_HIGH);
                CGContextSetRGBFillColor(ctx.as_ptr(), 1.0, 1.0, 1.0, 1.0);
                CGContextFillRect(ctx.as_ptr(), dst_rect);
                let transform = CGPDFPageGetDrawingTransform(page, box_kind, dst_rect, 0, true);
                CGContextConcatCTM(ctx.as_ptr(), transform);
                CGContextDrawPDFPage(ctx.as_ptr(), page);
            }
            drop(ctx);
            drop(space);
            drop(doc);
            drop(url);

            Some(DecodedPdfThumb {
                width: dst_w,
                height: dst_h,
                rgba,
                page_count,
            })
        })
    }

    // =========================================================================
    // Inline Quick Look (qlmanage -p)
    // =========================================================================

    static QUICK_LOOK: Mutex<Option<(PathBuf, Child)>> = Mutex::new(None);

    pub fn toggle_quick_look(path: &Path) -> Result<bool, String> {
        if !path.is_file() {
            return Err("file is unavailable".to_owned());
        }
        let mut guard = QUICK_LOOK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Some((prev_path, mut child)) = guard.take() {
            let still_running = matches!(child.try_wait(), Ok(None));
            if still_running {
                let _ = child.kill();
                let _ = child.wait();
                if prev_path == path {
                    return Ok(false);
                }
            }
        }
        let child = Command::new("/usr/bin/qlmanage")
            .arg("-p")
            .arg(path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|err| format!("could not launch Quick Look: {err}"))?;
        *guard = Some((path.to_path_buf(), child));
        Ok(true)
    }

    pub fn close_quick_look() {
        let mut guard = QUICK_LOOK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Some((_, mut child)) = guard.take() {
            if matches!(child.try_wait(), Ok(None)) {
                let _ = child.kill();
            }
            let _ = child.wait();
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use std::path::Path;

    use super::DecodedPdfThumb;

    pub fn haptic_alignment() {}

    pub fn haptic_generic() {}

    pub fn recognize_text_from_image(_path: &Path) -> Result<String, String> {
        Err("Live Text is only available on macOS".to_owned())
    }

    pub fn show_share_sheet(_path: &Path, _pointer_pos: Option<egui::Pos2>) -> Result<(), String> {
        Err("Native Share Sheet is only available on macOS".to_owned())
    }

    pub fn begin_file_drag(_path: &Path, _origin_rect: egui::Rect) -> bool {
        false
    }

    pub fn render_pdf_first_page(_path: &Path, _max_edge: u32) -> Option<DecodedPdfThumb> {
        None
    }

    pub fn toggle_quick_look(_path: &Path) -> Result<bool, String> {
        Err("Quick Look is only available on macOS".to_owned())
    }

    pub fn close_quick_look() {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_pdf_document_matches_extension_and_mime() {
        assert!(is_pdf_document(Path::new("/tmp/report.pdf"), ""));
        assert!(is_pdf_document(
            Path::new("/tmp/REPORT.PDF"),
            "application/octet-stream"
        ));
        assert!(is_pdf_document(Path::new("/tmp/blob"), "application/pdf"));
        assert!(is_pdf_document(
            Path::new("/tmp/blob"),
            "APPLICATION/PDF; charset=utf-8"
        ));
        assert!(!is_pdf_document(Path::new("/tmp/photo.jpg"), "image/jpeg"));
        assert!(!is_pdf_document(
            Path::new("/tmp/doc.pdf.txt"),
            "text/plain"
        ));
    }

    #[test]
    fn pdf_target_dimensions_handles_aspect_rotation_and_degenerate_boxes() {
        assert_eq!(
            pdf_target_dimensions(612.0, 792.0, 0, 400),
            Some((309, 400))
        );
        assert_eq!(
            pdf_target_dimensions(612.0, 792.0, 90, 400),
            Some((400, 309))
        );
        assert_eq!(
            pdf_target_dimensions(612.0, 792.0, 270, 400),
            Some((400, 309))
        );
        assert_eq!(
            pdf_target_dimensions(612.0, 792.0, 180, 400),
            Some((309, 400))
        );
        assert_eq!(pdf_target_dimensions(0.0, 792.0, 0, 400), None);
        assert_eq!(pdf_target_dimensions(612.0, f64::NAN, 0, 400), None);
        assert_eq!(pdf_target_dimensions(612.0, f64::INFINITY, 0, 400), None);
        assert_eq!(pdf_target_dimensions(612.0, 792.0, 0, 0), None);
    }

    #[test]
    fn clamp_view_point_handles_flipped_unflipped_and_out_of_bounds_pointers() {
        assert_eq!(
            clamp_view_point(Some(egui::pos2(100.0, 40.0)), 800.0, 600.0, true),
            (100.0, 40.0)
        );
        assert_eq!(
            clamp_view_point(Some(egui::pos2(100.0, 40.0)), 800.0, 600.0, false),
            (100.0, 560.0)
        );
        // Out-of-bounds pointer clamps safely inside view bounds.
        assert_eq!(
            clamp_view_point(Some(egui::pos2(-50.0, 900.0)), 800.0, 600.0, true),
            (1.0, 598.0)
        );
        // Missing or NaN pointer centers cleanly.
        assert_eq!(clamp_view_point(None, 800.0, 600.0, false), (400.0, 300.0));
        assert_eq!(
            clamp_view_point(Some(egui::pos2(f32::NAN, 10.0)), 800.0, 600.0, true),
            (400.0, 300.0)
        );
    }

    #[test]
    fn haptics_are_safe_noops_off_main_thread() {
        haptic_alignment();
        haptic_generic();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn pdf_renderer_handles_valid_empty_corrupt_multipage_and_encrypted_pdfs() {
        let dir = tempfile::tempdir().expect("tempdir");

        // 1. Non-existent file.
        assert!(render_pdf_first_page(&dir.path().join("missing.pdf"), 240).is_none());

        // 2. 0-byte PDF.
        let empty = dir.path().join("empty.pdf");
        std::fs::write(&empty, b"").unwrap();
        assert!(render_pdf_first_page(&empty, 240).is_none());

        // 3. Corrupted / garbage bytes.
        let corrupt = dir.path().join("corrupt.pdf");
        std::fs::write(&corrupt, b"%PDF-1.4\nnot actually a pdf").unwrap();
        assert!(render_pdf_first_page(&corrupt, 240).is_none());

        // 4. Valid synthetic 50-page PDF — renders ONLY page 1 cleanly!
        let multipage = dir.path().join("fifty_pages.pdf");
        std::fs::write(&multipage, build_synthetic_pdf(50, false)).unwrap();
        let thumb = render_pdf_first_page(&multipage, 240).expect("render page 1 of 50-page PDF");
        assert_eq!(thumb.page_count, 50);
        assert!(thumb.width > 0 && thumb.width <= 240);
        assert!(thumb.height > 0 && thumb.height <= 240);
        assert_eq!(
            thumb.rgba.len(),
            thumb.width as usize * thumb.height as usize * 4
        );
        // White paper background plus colored rectangle drawn on page 1.
        assert!(thumb.rgba.as_chunks::<4>().0.iter().any(|px| px[3] == 255));

        // 5. Encrypted (password-locked) PDF — safely returns None without hanging.
        let encrypted = dir.path().join("encrypted.pdf");
        std::fs::write(&encrypted, build_synthetic_pdf(1, true)).unwrap();
        assert!(render_pdf_first_page(&encrypted, 240).is_none());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn vision_ocr_handles_missing_empty_blank_and_text_images() {
        let dir = tempfile::tempdir().expect("tempdir");

        // 1. Missing file.
        assert!(recognize_text_from_image(&dir.path().join("nope.png")).is_err());

        // 2. Empty file.
        let empty = dir.path().join("empty.png");
        std::fs::write(&empty, b"").unwrap();
        assert!(recognize_text_from_image(&empty).is_err());

        // 3. Corrupted image bytes.
        let corrupt = dir.path().join("corrupt.png");
        std::fs::write(&corrupt, b"not a png").unwrap();
        assert!(recognize_text_from_image(&corrupt).is_err());

        // 4. Blank solid image -> Ok("") (no text found).
        let blank = dir.path().join("blank.png");
        let img = image::RgbaImage::from_pixel(128, 128, image::Rgba([245, 245, 245, 255]));
        img.save(&blank).unwrap();
        let text = recognize_text_from_image(&blank).expect("OCR on blank image succeeds");
        assert!(
            text.is_empty(),
            "expected no text on blank image, got {text:?}"
        );

        // 5. Synthetic high-contrast text rendered via CoreGraphics PDF -> PNG -> Vision OCR.
        let text_pdf = dir.path().join("text.pdf");
        std::fs::write(&text_pdf, build_synthetic_text_pdf("ZAPFAST 2026")).unwrap();
        let rendered = render_pdf_first_page(&text_pdf, 640).expect("render text PDF page 1");
        let text_png = dir.path().join("text.png");
        let rgba_img =
            image::RgbaImage::from_raw(rendered.width, rendered.height, rendered.rgba).unwrap();
        rgba_img.save(&text_png).unwrap();
        let recognized = recognize_text_from_image(&text_png).expect("OCR on rendered text");
        assert!(
            recognized.to_ascii_uppercase().contains("ZAPFAST"),
            "expected Vision OCR to recognize rendered text, got {recognized:?}"
        );

        // 6. Concurrent invocations never crash or leak.
        let handles: Vec<_> = (0..3)
            .map(|_| {
                let p = blank.clone();
                std::thread::spawn(move || recognize_text_from_image(&p))
            })
            .collect();
        for h in handles {
            assert!(h.join().unwrap().is_ok());
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn share_sheet_drag_and_quick_look_reject_missing_files_safely() {
        let missing = Path::new("/nonexistent/zapfast-test-file.jpg");
        assert!(show_share_sheet(missing, Some(egui::pos2(10.0, 10.0))).is_err());
        assert!(!begin_file_drag(
            missing,
            egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(100.0, 100.0))
        ));
        assert!(toggle_quick_look(missing).is_err());
        close_quick_look();
    }

    /// Generates a minimal, spec-valid PDF with `pages` pages (and optional
    /// `/Encrypt` trailer dictionary to test password-locked handling).
    #[cfg(target_os = "macos")]
    fn build_synthetic_pdf(pages: usize, encrypted: bool) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"%PDF-1.4\n");
        let mut offsets = Vec::new();

        let content_stream = b"0.15 0.55 0.35 rg 40 40 200 120 re f\n";
        let catalog_id = 1usize;
        let pages_id = 2usize;
        let content_id = 3usize;
        let first_page_id = 4usize;
        let encrypt_id = first_page_id + pages;

        // Object 1: Catalog
        offsets.push(out.len());
        out.extend_from_slice(
            format!("{catalog_id} 0 obj\n<< /Type /Catalog /Pages {pages_id} 0 R >>\nendobj\n")
                .as_bytes(),
        );

        // Object 2: Pages
        offsets.push(out.len());
        let kids: Vec<String> = (0..pages)
            .map(|i| format!("{} 0 R", first_page_id + i))
            .collect();
        out.extend_from_slice(
            format!(
                "{pages_id} 0 obj\n<< /Type /Pages /Kids [{}] /Count {pages} >>\nendobj\n",
                kids.join(" ")
            )
            .as_bytes(),
        );

        // Object 3: Shared content stream
        offsets.push(out.len());
        out.extend_from_slice(
            format!(
                "{content_id} 0 obj\n<< /Length {} >>\nstream\n",
                content_stream.len()
            )
            .as_bytes(),
        );
        out.extend_from_slice(content_stream);
        out.extend_from_slice(b"endstream\nendobj\n");

        // Page objects
        for i in 0..pages {
            offsets.push(out.len());
            let id = first_page_id + i;
            out.extend_from_slice(
                format!(
                    "{id} 0 obj\n<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 300 400] /Contents {content_id} 0 R >>\nendobj\n"
                )
                .as_bytes(),
            );
        }

        if encrypted {
            offsets.push(out.len());
            out.extend_from_slice(
                format!(
                    "{encrypt_id} 0 obj\n<< /Filter /Standard /V 1 /R 2 /O <0000000000000000000000000000000000000000000000000000000000000000> /U <1111111111111111111111111111111111111111111111111111111111111111> /P -4 >>\nendobj\n"
                )
                .as_bytes(),
            );
        }

        let xref_pos = out.len();
        let total_objs = offsets.len() + 1;
        out.extend_from_slice(format!("xref\n0 {total_objs}\n0000000000 65535 f \n").as_bytes());
        for off in &offsets {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        let encrypt_entry = if encrypted {
            format!(" /Encrypt {encrypt_id} 0 R /ID [<0123456789ABCDEF> <0123456789ABCDEF>]")
        } else {
            String::new()
        };
        out.extend_from_slice(
            format!(
                "trailer\n<< /Size {total_objs} /Root {catalog_id} 0 R{encrypt_entry} >>\nstartxref\n{xref_pos}\n%%EOF\n"
            )
            .as_bytes(),
        );
        out
    }

    /// Generates a minimal single-page PDF drawing `text` in built-in Type1
    /// Helvetica so Vision OCR can be verified end-to-end with zero fixtures.
    #[cfg(target_os = "macos")]
    fn build_synthetic_text_pdf(text: &str) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"%PDF-1.4\n");
        let mut offsets = Vec::new();
        let stream = format!("0 0 0 rg BT /F1 48 Tf 40 160 Td ({text}) Tj ET\n");

        offsets.push(out.len());
        out.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
        offsets.push(out.len());
        out.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");
        offsets.push(out.len());
        out.extend_from_slice(
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 300] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>\nendobj\n",
        );
        offsets.push(out.len());
        out.extend_from_slice(
            format!(
                "4 0 obj\n<< /Length {} >>\nstream\n{stream}endstream\nendobj\n",
                stream.len()
            )
            .as_bytes(),
        );
        offsets.push(out.len());
        out.extend_from_slice(
            b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        );

        let xref_pos = out.len();
        out.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
        for off in &offsets {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n")
                .as_bytes(),
        );
        out
    }
}
