//! macOS HEIC/HEIF decoding via Apple `ImageIO` / `CoreGraphics` and Apple
//! Silicon thread QoS / allocator pressure relief helpers.

use std::ffi::{c_char, c_int, c_void};
use std::path::Path;
use std::ptr;
use std::sync::OnceLock;

/// `QOS_CLASS_USER_INITIATED` from `<sys/qos.h>`.
const QOS_CLASS_USER_INITIATED: u32 = 0x19;
/// `RTLD_DEFAULT` from `<dlfcn.h>` on Darwin (`(void *)-2`).
const RTLD_DEFAULT: *mut c_void = (-2isize) as *mut c_void;

/// `kCGImageAlphaPremultipliedLast` (`CGImageAlphaInfo`).
const CG_IMAGE_ALPHA_PREMULTIPLIED_LAST: u32 = 1;
/// `kCGBitmapFloatComponents` (`kCGImageComponentFloat = 1 << 8`).
const CG_BITMAP_FLOAT_COMPONENTS: u32 = 1 << 8;
/// `kCGBitmapByteOrder16Host`: `1 << 12` on little-endian, `3 << 12` on big-endian.
const CG_BITMAP_BYTE_ORDER_16_HOST: u32 = if cfg!(target_endian = "big") {
    3 << 12
} else {
    1 << 12
};
/// `RGBA16F` half-float premultiplied bitmap info for `CGBitmapContextCreate`.
const BITMAP_INFO_RGBA16F: u32 =
    CG_BITMAP_FLOAT_COMPONENTS | CG_IMAGE_ALPHA_PREMULTIPLIED_LAST | CG_BITMAP_BYTE_ORDER_16_HOST;
/// `kCGInterpolationHigh` (`CGInterpolationQuality`).
const CG_INTERPOLATION_HIGH: c_int = 3;

/// `kCFNumberSInt32Type` from `<CoreFoundation/CFNumber.h>`.
const CF_NUMBER_SINT32_TYPE: isize = 3;
/// `kCFNumberSInt64Type` from `<CoreFoundation/CFNumber.h>`.
const CF_NUMBER_SINT64_TYPE: isize = 4;

/// Default decoded-buffer ceiling for [`decode_heic_to_dynamic_image`] (512 MiB,
/// matching ZapFast's full-photo allowance).
const MAX_HEIC_ALLOC: u64 = 512 * 1024 * 1024;

#[repr(C)]
struct CfTypeCallBacks {
    _opaque: [u8; 0],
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

unsafe extern "C" {
    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: c_int) -> c_int;
    fn malloc_zone_pressure_relief(zone: *mut c_void, goal: usize) -> usize;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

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
    static kCGColorSpaceExtendedLinearSRGB: *const c_void;

    static kCGImagePropertyPixelWidth: *const c_void;
    static kCGImagePropertyPixelHeight: *const c_void;
    static kCGImagePropertyOrientation: *const c_void;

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
    fn CGImageSourceCreateWithURL(url: *const c_void, options: *const c_void) -> *mut c_void;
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
    fn CGImageSourceCreateImageAtIndex(
        isrc: *mut c_void,
        index: usize,
        options: *const c_void,
    ) -> *mut c_void;

    fn CGImageGetWidth(image: *mut c_void) -> usize;
    fn CGImageGetHeight(image: *mut c_void) -> usize;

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
    fn CGContextConcatCTM(ctx: *mut c_void, transform: CgAffineTransform);
    fn CGContextDrawImage(ctx: *mut c_void, rect: CgRect, image: *mut c_void);
}

/// Owned CoreFoundation handle that calls `CFRelease` on drop.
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

/// Marks the current worker thread as `QOS_CLASS_USER_INITIATED` so on-screen
/// photo decodes run on Apple Silicon performance cores.
pub fn set_decoder_qos() {
    // SAFETY: `pthread_set_qos_class_self_np` operates on the calling thread
    // with a valid QoS class constant and relative priority 0.
    unsafe {
        let _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    }
}

/// Advises macOS's `libmalloc` zones to return idle free pages to the OS
/// (the macOS counterpart of glibc's `malloc_trim(0)`).
pub fn trim_heap() {
    // SAFETY: Passing NULL relieves pressure across all malloc zones; goal 0
    // requests releasing as many idle pages as possible.
    unsafe {
        let _ = malloc_zone_pressure_relief(ptr::null_mut(), 0);
    }
}

/// Fast magic-byte check for HEIF/HEIC/AVIF ISOBMFF `ftyp` containers,
/// independent of filename extension.
pub fn is_heic_bytes(bytes: &[u8]) -> bool {
    const BRANDS: &[[u8; 4]] = &[
        *b"heic", *b"heix", *b"hevc", *b"hevx", *b"mif1", *b"msf1", *b"avif",
    ];
    if bytes.len() < 12 || &bytes[4..8] != b"ftyp" {
        return false;
    }
    let raw_size = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let (major_offset, compat_offset, box_end) = if raw_size == 1 {
        if bytes.len() < 24 {
            return false;
        }
        let ext_size = u64::from_be_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        if ext_size < 24 {
            return false;
        }
        let end = usize::try_from(ext_size)
            .unwrap_or(bytes.len())
            .min(bytes.len())
            .min(256);
        (16usize, 24usize, end)
    } else if raw_size == 0 {
        (8usize, 16usize, bytes.len().min(256))
    } else if raw_size < 12 {
        return false;
    } else {
        (
            8usize,
            16usize,
            (raw_size as usize).min(bytes.len()).min(256),
        )
    };

    if box_end < major_offset + 4 {
        return false;
    }
    let major = &bytes[major_offset..major_offset + 4];
    if BRANDS.iter().any(|brand| brand.as_slice() == major) {
        return true;
    }
    if box_end < compat_offset + 4 {
        return false;
    }
    bytes[compat_offset..box_end]
        .as_chunks::<4>()
        .0
        .iter()
        .any(|brand| BRANDS.iter().any(|known| known == brand))
}

/// Returns `true` when `path` has a `.heic` or `.heif` extension
/// (case-insensitive).
pub fn is_heic_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("heic") || ext.eq_ignore_ascii_case("heif"))
}

/// Decoded 8-bit sRGB image in **premultiplied** RGBA8 layout, matching
/// `egui::ColorImage::from_rgba_premultiplied` directly with zero extra pass.
#[derive(Debug, Clone)]
pub struct DecodedRgba8 {
    /// Width of the decoded `rgba` buffer in pixels.
    pub width: u32,
    /// Height of the decoded `rgba` buffer in pixels.
    pub height: u32,
    /// Oriented pixel width of the original image before downscaling.
    pub source_width: u32,
    /// Oriented pixel height of the original image before downscaling.
    pub source_height: u32,
    /// Premultiplied sRGB RGBA8 pixels (`width * height * 4` bytes).
    pub rgba: Vec<u8>,
}

/// Decoded half-float (`RGBA16F`, 8 bytes/pixel) image in Apple's Extended
/// Linear sRGB color space (`kCGColorSpaceExtendedLinearSRGB`), premultiplied
/// alpha, native-endian IEEE 754 binary16 components.
#[derive(Debug, Clone)]
pub struct DecodedLinear16F {
    /// Width of the decoded `rgba16f` buffer in pixels.
    pub width: u32,
    /// Height of the decoded `rgba16f` buffer in pixels.
    pub height: u32,
    /// Oriented pixel width of the original image before downscaling.
    pub source_width: u32,
    /// Oriented pixel height of the original image before downscaling.
    pub source_height: u32,
    /// Premultiplied Extended Linear sRGB half-float pixels (`width * height * 8` bytes).
    pub rgba16f: Vec<u8>,
    /// `true` if a strided sample found any finite RGB component exceeding `1.02`
    /// (above SDR white).
    pub has_hdr: bool,
}

/// Dynamically resolves `kCGImageSourceDecodeRequest` and
/// `kCGImageSourceDecodeToHDR` (introduced in macOS 14) so binaries built on a
/// newer SDK still run safely on macOS 13.
fn hdr_decode_keys() -> Option<(*const c_void, *const c_void)> {
    static KEYS: OnceLock<Option<(usize, usize)>> = OnceLock::new();
    let &(req, hdr) = KEYS
        .get_or_init(|| {
            // SAFETY: `dlsym(RTLD_DEFAULT, ...)` probes exported ImageIO globals.
            // Each symbol has C type `const CFStringRef`, so its address is a
            // pointer to a `CFStringRef` (`*const *const c_void`).
            unsafe {
                let req_sym = dlsym(RTLD_DEFAULT, c"kCGImageSourceDecodeRequest".as_ptr());
                let hdr_sym = dlsym(RTLD_DEFAULT, c"kCGImageSourceDecodeToHDR".as_ptr());
                if req_sym.is_null() || hdr_sym.is_null() {
                    return None;
                }
                let req = *(req_sym.cast::<*const c_void>());
                let hdr = *(hdr_sym.cast::<*const c_void>());
                if req.is_null() || hdr.is_null() {
                    return None;
                }
                Some((req as usize, hdr as usize))
            }
        })
        .as_ref()?;
    Some((req as *const c_void, hdr as *const c_void))
}

unsafe fn cf_dict_u32(dict: *const c_void, key: *const c_void) -> Option<u32> {
    // SAFETY: Caller passes a valid `CFDictionaryRef` and `CFStringRef` key.
    let val = unsafe { CFDictionaryGetValue(dict, key) };
    if val.is_null() {
        return None;
    }
    // SAFETY: `val` is a non-null CoreFoundation object from `dict`.
    if unsafe { CFGetTypeID(val) != CFNumberGetTypeID() } {
        return None;
    }
    let mut out: i64 = 0;
    // SAFETY: Verified `val` is a `CFNumberRef`; `out` is valid for `i64`.
    let ok = unsafe { CFNumberGetValue(val, CF_NUMBER_SINT64_TYPE, (&raw mut out).cast()) };
    if ok == 0 {
        return None;
    }
    u32::try_from(out).ok()
}

struct SourceMeta {
    raw_width: u32,
    raw_height: u32,
    source_width: u32,
    source_height: u32,
    orientation: u16,
}

unsafe fn inspect_source(src: *mut c_void) -> Option<SourceMeta> {
    // SAFETY: Caller passes a valid `CGImageSourceRef`.
    let props = CfRef::new(unsafe { CGImageSourceCopyPropertiesAtIndex(src, 0, ptr::null()) })?;
    let dict = props.as_ptr().cast_const();
    // SAFETY: `dict` is a valid `CFDictionaryRef`; keys are static ImageIO constants.
    let raw_width = unsafe { cf_dict_u32(dict, kCGImagePropertyPixelWidth) }?;
    // SAFETY: Same as above.
    let raw_height = unsafe { cf_dict_u32(dict, kCGImagePropertyPixelHeight) }?;
    if raw_width == 0 || raw_height == 0 {
        return None;
    }
    // SAFETY: Same as above.
    let orientation = unsafe { cf_dict_u32(dict, kCGImagePropertyOrientation) }
        .and_then(|value| u16::try_from(value).ok())
        .filter(|value| (1..=8).contains(value))
        .unwrap_or(1);
    let (source_width, source_height) = if (5..=8).contains(&orientation) {
        (raw_height, raw_width)
    } else {
        (raw_width, raw_height)
    };
    Some(SourceMeta {
        raw_width,
        raw_height,
        source_width,
        source_height,
        orientation,
    })
}

fn check_bounds(width: u32, height: u32, max_side: u32, max_alloc: u64, bpp: u64) -> bool {
    if width == 0 || height == 0 || width > max_side || height > max_side {
        return false;
    }
    u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|pixels| pixels.checked_mul(bpp))
        .is_some_and(|bytes| bytes <= max_alloc)
}

fn target_dimensions_rgba8(
    source_w: u32,
    source_h: u32,
    cover: Option<[u32; 2]>,
    texture_side: u32,
) -> Option<(u32, u32)> {
    if source_w == 0 || source_h == 0 || texture_side == 0 {
        return None;
    }
    let mut w = source_w;
    let mut h = source_h;
    if let Some([cw, ch]) = cover
        && cw > 0
        && ch > 0
    {
        let scale = (f64::from(cw) / f64::from(w)).max(f64::from(ch) / f64::from(h));
        if scale < 1.0 {
            w = ((f64::from(w) * scale).round() as u32).max(1);
            h = ((f64::from(h) * scale).round() as u32).max(1);
        }
    }
    if w > texture_side || h > texture_side {
        let scale =
            (f64::from(texture_side) / f64::from(w)).min(f64::from(texture_side) / f64::from(h));
        w = ((f64::from(w) * scale).round() as u32).clamp(1, texture_side);
        h = ((f64::from(h) * scale).round() as u32).clamp(1, texture_side);
    }
    Some((w, h))
}

fn target_dimensions_max_edge(
    source_w: u32,
    source_h: u32,
    max_edge: Option<u32>,
) -> Option<(u32, u32)> {
    if source_w == 0 || source_h == 0 {
        return None;
    }
    let Some(limit) = max_edge else {
        return Some((source_w, source_h));
    };
    if limit == 0 {
        return None;
    }
    if source_w <= limit && source_h <= limit {
        return Some((source_w, source_h));
    }
    let scale =
        (f64::from(limit) / f64::from(source_w)).min(f64::from(limit) / f64::from(source_h));
    let w = ((f64::from(source_w) * scale).round() as u32).clamp(1, limit);
    let h = ((f64::from(source_h) * scale).round() as u32).clamp(1, limit);
    Some((w, h))
}

/// Builds a Quartz CTM for EXIF orientations `2..=8` in a bottom-left origin
/// bitmap context drawing a rectangle of `(draw_w, draw_h)`.
fn orientation_transform(orient: u16, draw_w: f64, draw_h: f64) -> Option<CgAffineTransform> {
    Some(match orient {
        2 => CgAffineTransform {
            a: -1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            tx: draw_w,
            ty: 0.0,
        },
        3 => CgAffineTransform {
            a: -1.0,
            b: 0.0,
            c: 0.0,
            d: -1.0,
            tx: draw_w,
            ty: draw_h,
        },
        4 => CgAffineTransform {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: -1.0,
            tx: 0.0,
            ty: draw_h,
        },
        5 => CgAffineTransform {
            a: 0.0,
            b: -1.0,
            c: -1.0,
            d: 0.0,
            tx: draw_h,
            ty: draw_w,
        },
        6 => CgAffineTransform {
            a: 0.0,
            b: -1.0,
            c: 1.0,
            d: 0.0,
            tx: 0.0,
            ty: draw_w,
        },
        7 => CgAffineTransform {
            a: 0.0,
            b: 1.0,
            c: 1.0,
            d: 0.0,
            tx: 0.0,
            ty: 0.0,
        },
        8 => CgAffineTransform {
            a: 0.0,
            b: 1.0,
            c: -1.0,
            d: 0.0,
            tx: draw_h,
            ty: 0.0,
        },
        _ => return None,
    })
}

unsafe fn make_thumbnail_options(
    max_edge: u32,
    hdr_keys: Option<(*const c_void, *const c_void)>,
) -> Option<CfRef> {
    let max_px = i32::try_from(max_edge.clamp(1, i32::MAX as u32)).ok()?;
    // SAFETY: `max_px` is a valid `i32` on the stack for `CFNumberCreate`.
    let cf_max_px = CfRef::new(unsafe {
        CFNumberCreate(
            ptr::null(),
            CF_NUMBER_SINT32_TYPE,
            (&raw const max_px).cast(),
        )
        .cast_mut()
    })?;
    let mut keys: [*const c_void; 4] = [ptr::null(); 4];
    let mut values: [*const c_void; 4] = [ptr::null(); 4];
    // SAFETY: Static ImageIO/CoreFoundation constants.
    unsafe {
        keys[0] = kCGImageSourceCreateThumbnailFromImageAlways;
        values[0] = kCFBooleanTrue;
        keys[1] = kCGImageSourceThumbnailMaxPixelSize;
        values[1] = cf_max_px.as_ptr().cast_const();
        keys[2] = kCGImageSourceCreateThumbnailWithTransform;
        values[2] = kCFBooleanTrue;
    }
    let count = if let Some((req_key, hdr_val)) = hdr_keys {
        keys[3] = req_key;
        values[3] = hdr_val;
        4isize
    } else {
        3isize
    };
    // SAFETY: `keys` and `values` hold `count` valid CoreFoundation pointers;
    // `CFDictionaryCreate` retains every key and value before `cf_max_px` drops.
    CfRef::new(unsafe {
        CFDictionaryCreate(
            ptr::null(),
            keys.as_ptr(),
            values.as_ptr(),
            count,
            (&raw const kCFTypeDictionaryKeyCallBacks).cast(),
            (&raw const kCFTypeDictionaryValueCallBacks).cast(),
        )
        .cast_mut()
    })
}

unsafe fn make_hdr_image_options(hdr_keys: (*const c_void, *const c_void)) -> Option<CfRef> {
    let keys = [hdr_keys.0];
    let values = [hdr_keys.1];
    // SAFETY: `hdr_keys` are valid `CFStringRef` constants resolved from ImageIO.
    CfRef::new(unsafe {
        CFDictionaryCreate(
            ptr::null(),
            keys.as_ptr(),
            values.as_ptr(),
            1,
            (&raw const kCFTypeDictionaryKeyCallBacks).cast(),
            (&raw const kCFTypeDictionaryValueCallBacks).cast(),
        )
        .cast_mut()
    })
}

struct BitmapSpec {
    bpc: usize,
    bpp: usize,
    color_space_name: *const c_void,
    bitmap_info: u32,
}

unsafe fn draw_cg_into_buffer(
    cg: *mut c_void,
    dst_w: u32,
    dst_h: u32,
    orient: u16,
    spec: BitmapSpec,
    max_alloc: u64,
) -> Option<Vec<u8>> {
    if cg.is_null() || dst_w == 0 || dst_h == 0 || spec.color_space_name.is_null() {
        return None;
    }
    let total_u64 = u64::from(dst_w)
        .checked_mul(u64::from(dst_h))?
        .checked_mul(u64::try_from(spec.bpp).ok()?)?;
    if total_u64 > max_alloc {
        return None;
    }
    let w = usize::try_from(dst_w).ok()?;
    let h = usize::try_from(dst_h).ok()?;
    let bpr = w.checked_mul(spec.bpp)?;
    let len = bpr.checked_mul(h)?;

    // SAFETY: `spec.color_space_name` is a valid CoreGraphics color-space constant.
    let space = CfRef::new(unsafe { CGColorSpaceCreateWithName(spec.color_space_name) })?;
    let mut buffer = vec![0u8; len];
    // SAFETY: `buffer` stays alive and unmodified for the entire lifetime of
    // `ctx`, which is dropped before `buffer` is returned.
    let ctx = CfRef::new(unsafe {
        CGBitmapContextCreate(
            buffer.as_mut_ptr().cast(),
            w,
            h,
            spec.bpc,
            bpr,
            space.as_ptr(),
            spec.bitmap_info,
        )
    })?;

    // SAFETY: `ctx` is a valid `CGContextRef`.
    unsafe { CGContextSetInterpolationQuality(ctx.as_ptr(), CG_INTERPOLATION_HIGH) };

    let (draw_w, draw_h) = if (5..=8).contains(&orient) {
        (f64::from(dst_h), f64::from(dst_w))
    } else {
        (f64::from(dst_w), f64::from(dst_h))
    };
    if let Some(transform) = orientation_transform(orient, draw_w, draw_h) {
        // SAFETY: `ctx` is a valid `CGContextRef`.
        unsafe { CGContextConcatCTM(ctx.as_ptr(), transform) };
    }
    let rect = CgRect {
        origin: CgPoint { x: 0.0, y: 0.0 },
        size: CgSize {
            width: draw_w,
            height: draw_h,
        },
    };
    // SAFETY: `ctx` and `cg` are valid CoreGraphics handles, and `buffer` is
    // uniquely owned here for the duration of the draw.
    unsafe { CGContextDrawImage(ctx.as_ptr(), rect, cg) };
    drop(ctx);
    drop(space);
    Some(buffer)
}

/// Decodes an image through Apple's hardware-accelerated `ImageIO`
/// (`CGImageSource`) into a **premultiplied** sRGB RGBA8 buffer.
///
/// Inspects dimensions and EXIF orientation via
/// `CGImageSourceCopyPropertiesAtIndex` before decoding any pixels, enforcing
/// `max_side` and `max_alloc` so oversized images and pixel bombs are rejected
/// before any decode buffer is allocated.
///
/// When `cover` requests a smaller image or either side exceeds `texture_side`,
/// uses `CGImageSourceCreateThumbnailAtIndex` with transform enabled so the
/// hardware JPEG/HEIC media engine downscales and orients during decode.
///
/// Returns `None` if ImageIO cannot decode the bytes or if bounds are exceeded,
/// letting callers fall back cleanly to pure-Rust decoders.
unsafe fn decode_rgba8_from_source(
    src: *mut c_void,
    max_side: u32,
    max_alloc: u64,
    cover: Option<[u32; 2]>,
    texture_side: u32,
) -> Option<DecodedRgba8> {
    // SAFETY: Caller passes a valid `CGImageSourceRef`.
    let meta = unsafe { inspect_source(src) }?;
    if !check_bounds(meta.raw_width, meta.raw_height, max_side, max_alloc, 4) {
        return None;
    }
    let (target_w, target_h) =
        target_dimensions_rgba8(meta.source_width, meta.source_height, cover, texture_side)?;
    let needs_downscale = target_w < meta.source_width || target_h < meta.source_height;

    let (cg, dst_w, dst_h, draw_orient) = if needs_downscale {
        let max_edge = target_w.max(target_h);
        // SAFETY: Creates a temporary options dictionary for thumbnail decode.
        let opts = unsafe { make_thumbnail_options(max_edge, None) }?;
        // SAFETY: `src` and `opts` are valid CoreFoundation objects.
        let thumb = CfRef::new(unsafe {
            CGImageSourceCreateThumbnailAtIndex(src, 0, opts.as_ptr().cast_const())
        });
        if let Some(thumb) = thumb {
            // SAFETY: `thumb` is a valid `CGImageRef`.
            let (cw, ch) = unsafe {
                (
                    CGImageGetWidth(thumb.as_ptr()),
                    CGImageGetHeight(thumb.as_ptr()),
                )
            };
            let (cw, ch) = (u32::try_from(cw).ok()?, u32::try_from(ch).ok()?);
            if cw == 0 || ch == 0 {
                return None;
            }
            let (w, h) = target_dimensions_max_edge(cw, ch, Some(texture_side))?;
            (thumb, w, h, 1u16)
        } else {
            // SAFETY: `src` is a valid `CGImageSourceRef`.
            let full = CfRef::new(unsafe { CGImageSourceCreateImageAtIndex(src, 0, ptr::null()) })?;
            (full, target_w, target_h, meta.orientation)
        }
    } else {
        // SAFETY: `src` is a valid `CGImageSourceRef`.
        let full = CfRef::new(unsafe { CGImageSourceCreateImageAtIndex(src, 0, ptr::null()) })?;
        (
            full,
            meta.source_width,
            meta.source_height,
            meta.orientation,
        )
    };

    // SAFETY: `cg` is a valid `CGImageRef` and `kCGColorSpaceSRGB` is a
    // static CoreGraphics color-space constant.
    let rgba = unsafe {
        draw_cg_into_buffer(
            cg.as_ptr(),
            dst_w,
            dst_h,
            draw_orient,
            BitmapSpec {
                bpc: 8,
                bpp: 4,
                color_space_name: kCGColorSpaceSRGB,
                bitmap_info: CG_IMAGE_ALPHA_PREMULTIPLIED_LAST,
            },
            max_alloc,
        )
    }?;
    drop(cg);

    Some(DecodedRgba8 {
        width: dst_w,
        height: dst_h,
        source_width: meta.source_width,
        source_height: meta.source_height,
        rgba,
    })
}

pub fn decode_rgba8(
    bytes: &[u8],
    max_side: u32,
    max_alloc: u64,
    cover: Option<[u32; 2]>,
    texture_side: u32,
) -> Option<DecodedRgba8> {
    if bytes.is_empty() || max_side == 0 || max_alloc == 0 || texture_side == 0 {
        return None;
    }
    let len = isize::try_from(bytes.len()).ok()?;

    objc2::rc::autoreleasepool(|_pool| {
        // SAFETY: `bytes` outlives `data` and `src`, both of which are dropped
        // before this closure returns.
        let data = CfRef::new(unsafe {
            CFDataCreateWithBytesNoCopy(ptr::null(), bytes.as_ptr(), len, kCFAllocatorNull)
        })?;
        // SAFETY: `data` is a valid `CFDataRef`.
        let src = CfRef::new(unsafe {
            CGImageSourceCreateWithData(data.as_ptr().cast_const(), ptr::null())
        })?;
        // SAFETY: `src` is a valid `CGImageSourceRef` backed by live `data`.
        let decoded = unsafe {
            decode_rgba8_from_source(src.as_ptr(), max_side, max_alloc, cover, texture_side)
        };
        drop(src);
        drop(data);
        decoded
    })
}

/// Decodes a local image file directly into a small premultiplied sRGB RGBA8
/// thumbnail via `CGImageSourceCreateWithURL` without reading the entire full
/// file into memory first.
pub fn decode_url_thumbnail(
    path: &Path,
    max_side: u32,
    max_alloc: u64,
    cover: Option<[u32; 2]>,
    texture_side: u32,
) -> Option<DecodedRgba8> {
    use std::os::unix::ffi::OsStrExt;
    if max_side == 0 || max_alloc == 0 || texture_side == 0 {
        return None;
    }
    let raw = path.as_os_str().as_bytes();
    if raw.is_empty() {
        return None;
    }
    let len = isize::try_from(raw.len()).ok()?;

    objc2::rc::autoreleasepool(|_pool| {
        // SAFETY: `raw` points to `len` valid UTF-8/OS filesystem bytes.
        let url = CfRef::new(unsafe {
            CFURLCreateFromFileSystemRepresentation(ptr::null(), raw.as_ptr(), len, 0)
        })?;
        // SAFETY: `url` is a valid `CFURLRef`.
        let src = CfRef::new(unsafe {
            CGImageSourceCreateWithURL(url.as_ptr().cast_const(), ptr::null())
        })?;
        // SAFETY: `src` is a valid `CGImageSourceRef`.
        let decoded = unsafe {
            decode_rgba8_from_source(src.as_ptr(), max_side, max_alloc, cover, texture_side)
        };
        drop(src);
        drop(url);
        decoded
    })
}

/// Decodes an image through Apple's `ImageIO` into an `RGBA16F` half-float
/// buffer in Extended Linear sRGB (`kCGColorSpaceExtendedLinearSRGB`).
///
/// On macOS 14+, requests `kCGImageSourceDecodeToHDR` (resolved dynamically via
/// `dlsym` so macOS 13 remains binary-compatible) to reconstruct ISO 21496-1 /
/// Apple HDR gain maps directly into linear HDR values above `1.0`.
///
/// Sets [`DecodedLinear16F::has_hdr`] by sampling decoded pixels for any finite
/// RGB component exceeding `1.02`.
pub fn decode_linear_hdr(
    bytes: &[u8],
    max_side: u32,
    max_alloc: u64,
    target_max_edge: Option<u32>,
) -> Option<DecodedLinear16F> {
    if bytes.is_empty() || max_side == 0 || max_alloc == 0 {
        return None;
    }
    let len = isize::try_from(bytes.len()).ok()?;
    let hdr_keys = hdr_decode_keys();

    objc2::rc::autoreleasepool(|_pool| {
        // SAFETY: `bytes` outlives `data`, `src`, and `cg`, all of which are
        // dropped before this closure returns.
        let data = CfRef::new(unsafe {
            CFDataCreateWithBytesNoCopy(ptr::null(), bytes.as_ptr(), len, kCFAllocatorNull)
        })?;
        // SAFETY: `data` is a valid `CFDataRef`.
        let src = CfRef::new(unsafe {
            CGImageSourceCreateWithData(data.as_ptr().cast_const(), ptr::null())
        })?;
        // SAFETY: `src` is a valid `CGImageSourceRef`.
        let meta = unsafe { inspect_source(src.as_ptr()) }?;
        if !check_bounds(meta.raw_width, meta.raw_height, max_side, max_alloc, 4) {
            return None;
        }
        let (target_w, target_h) =
            target_dimensions_max_edge(meta.source_width, meta.source_height, target_max_edge)?;
        if !check_bounds(target_w, target_h, max_side, max_alloc, 8) {
            return None;
        }
        let needs_downscale = target_w < meta.source_width || target_h < meta.source_height;

        let (cg, dst_w, dst_h, draw_orient) = if needs_downscale {
            let max_edge = target_w.max(target_h);
            // SAFETY: Builds thumbnail + optional HDR decode options dictionary.
            let opts = unsafe { make_thumbnail_options(max_edge, hdr_keys) }?;
            // SAFETY: `src` and `opts` are valid CoreFoundation objects.
            let thumb = CfRef::new(unsafe {
                CGImageSourceCreateThumbnailAtIndex(src.as_ptr(), 0, opts.as_ptr().cast_const())
            });
            if let Some(thumb) = thumb {
                // SAFETY: `thumb` is a valid `CGImageRef`.
                let (cw, ch) = unsafe {
                    (
                        CGImageGetWidth(thumb.as_ptr()),
                        CGImageGetHeight(thumb.as_ptr()),
                    )
                };
                let (cw, ch) = (u32::try_from(cw).ok()?, u32::try_from(ch).ok()?);
                if cw == 0 || ch == 0 {
                    return None;
                }
                let (w, h) = target_dimensions_max_edge(cw, ch, target_max_edge)?;
                (thumb, w, h, 1u16)
            } else {
                // SAFETY: Optional HDR decode options dictionary.
                let full_opts = hdr_keys.and_then(|keys| unsafe { make_hdr_image_options(keys) });
                let opts_ptr = full_opts
                    .as_ref()
                    .map_or(ptr::null(), |dict| dict.as_ptr().cast_const());
                // SAFETY: `src` is valid and `opts_ptr` is either valid or NULL.
                let full = CfRef::new(unsafe {
                    CGImageSourceCreateImageAtIndex(src.as_ptr(), 0, opts_ptr)
                })?;
                (full, target_w, target_h, meta.orientation)
            }
        } else {
            // SAFETY: Optional HDR decode options dictionary.
            let full_opts = hdr_keys.and_then(|keys| unsafe { make_hdr_image_options(keys) });
            let opts_ptr = full_opts
                .as_ref()
                .map_or(ptr::null(), |dict| dict.as_ptr().cast_const());
            // SAFETY: `src` is valid and `opts_ptr` is either valid or NULL.
            let full =
                CfRef::new(unsafe { CGImageSourceCreateImageAtIndex(src.as_ptr(), 0, opts_ptr) })?;
            (
                full,
                meta.source_width,
                meta.source_height,
                meta.orientation,
            )
        };

        // SAFETY: `cg` is a valid `CGImageRef` and
        // `kCGColorSpaceExtendedLinearSRGB` is a static CoreGraphics constant.
        let rgba16f = unsafe {
            draw_cg_into_buffer(
                cg.as_ptr(),
                dst_w,
                dst_h,
                draw_orient,
                BitmapSpec {
                    bpc: 16,
                    bpp: 8,
                    color_space_name: kCGColorSpaceExtendedLinearSRGB,
                    bitmap_info: BITMAP_INFO_RGBA16F,
                },
                max_alloc,
            )
        }?;
        drop(cg);
        drop(src);
        drop(data);

        let has_hdr = detect_hdr_rgba16f(&rgba16f);
        Some(DecodedLinear16F {
            width: dst_w,
            height: dst_h,
            source_width: meta.source_width,
            source_height: meta.source_height,
            rgba16f,
            has_hdr,
        })
    })
}

/// Decodes HEIC (or any ImageIO-supported) bytes with EXIF orientation and sRGB
/// color matching into an unpremultiplied `image::DynamicImage`.
pub fn decode_heic_to_dynamic_image(
    bytes: &[u8],
    max_side: u32,
) -> Result<image::DynamicImage, String> {
    if max_side == 0 {
        return Err("invalid maximum image side".to_owned());
    }
    let mut decoded = decode_rgba8(bytes, max_side, MAX_HEIC_ALLOC, None, max_side)
        .ok_or_else(|| "macOS ImageIO could not decode image".to_owned())?;
    unpremultiply_rgba8(&mut decoded.rgba);
    let image = image::RgbaImage::from_raw(decoded.width, decoded.height, decoded.rgba)
        .ok_or_else(|| "decoded image dimensions did not match buffer length".to_owned())?;
    Ok(image::DynamicImage::ImageRgba8(image))
}

fn unpremultiply_rgba8(rgba: &mut [u8]) {
    if rgba.as_chunks::<4>().0.iter().all(|px| px[3] == 255) {
        return;
    }
    for px in rgba.as_chunks_mut::<4>().0 {
        let a = px[3];
        if a == 0 {
            px[0] = 0;
            px[1] = 0;
            px[2] = 0;
        } else if a < 255 {
            let a_u32 = u32::from(a);
            let half = a_u32 / 2;
            px[0] = ((u32::from(px[0]) * 255 + half) / a_u32).min(255) as u8;
            px[1] = ((u32::from(px[1]) * 255 + half) / a_u32).min(255) as u8;
            px[2] = ((u32::from(px[2]) * 255 + half) / a_u32).min(255) as u8;
        }
    }
}

/// Converts an IEEE 754 binary16 (half-float) bit pattern into `f32`.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

/// Scans a strided sample of native-endian RGBA16F pixels for any finite RGB
/// channel above `1.02` (SDR diffuse white plus rounding margin).
fn detect_hdr_rgba16f(rgba16f: &[u8]) -> bool {
    const HDR_THRESHOLD: f32 = 1.02;
    const TARGET_SAMPLES: usize = 4096;

    let pixel_count = rgba16f.len() / 8;
    if pixel_count == 0 {
        return false;
    }
    let stride = (pixel_count / TARGET_SAMPLES).max(1);
    let mut index = 0;
    while index < pixel_count {
        let base = index * 8;
        for channel in 0..3 {
            let offset = base + channel * 2;
            let bits = u16::from_ne_bytes([rgba16f[offset], rgba16f[offset + 1]]);
            let value = f16_to_f32(bits);
            if value.is_finite() && value > HDR_THRESHOLD {
                return true;
            }
        }
        index += stride;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn encode_png(image: &image::RgbaImage) -> Vec<u8> {
        let mut out = Vec::new();
        image::DynamicImage::ImageRgba8(image.clone())
            .write_to(&mut Cursor::new(&mut out), image::ImageFormat::Png)
            .expect("encode synthetic PNG");
        out
    }

    fn encode_jpeg(image: &image::RgbImage) -> Vec<u8> {
        let mut out = Vec::new();
        image::DynamicImage::ImageRgb8(image.clone())
            .write_to(&mut Cursor::new(&mut out), image::ImageFormat::Jpeg)
            .expect("encode synthetic JPEG");
        out
    }

    fn make_ftyp(major: &[u8; 4], compatible: &[[u8; 4]]) -> Vec<u8> {
        let size = (16 + compatible.len() * 4) as u32;
        let mut out = Vec::with_capacity(size as usize);
        out.extend_from_slice(&size.to_be_bytes());
        out.extend_from_slice(b"ftyp");
        out.extend_from_slice(major);
        out.extend_from_slice(&0u32.to_be_bytes());
        for brand in compatible {
            out.extend_from_slice(brand);
        }
        out
    }

    #[test]
    fn qos_and_trim_heap_smoke_test() {
        set_decoder_qos();
        trim_heap();
    }

    #[test]
    fn is_heic_bytes_sniffs_major_and_compatible_brands() {
        for brand in [
            b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1", b"avif",
        ] {
            assert!(
                is_heic_bytes(&make_ftyp(brand, &[])),
                "expected brand {brand:?} to match"
            );
            assert!(
                is_heic_bytes(&make_ftyp(b"isom", &[*b"mp41", *brand])),
                "expected compatible brand {brand:?} to match"
            );
        }

        // 64-bit extended box size (`size == 1`) with `heic` brand.
        let mut ext = Vec::new();
        ext.extend_from_slice(&1u32.to_be_bytes());
        ext.extend_from_slice(b"ftyp");
        ext.extend_from_slice(&28u64.to_be_bytes());
        ext.extend_from_slice(b"heic");
        ext.extend_from_slice(&0u32.to_be_bytes());
        ext.extend_from_slice(b"mif1");
        assert!(is_heic_bytes(&ext));

        // Non-HEIC containers and truncated inputs must not match.
        assert!(!is_heic_bytes(&make_ftyp(b"isom", &[*b"mp42", *b"avc1"])));
        assert!(!is_heic_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"));
        assert!(!is_heic_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF"));
        assert!(!is_heic_bytes(b""));
        assert!(!is_heic_bytes(b"\x00\x00\x00\x10ftyp"));
    }

    #[test]
    fn is_heic_path_matches_case_insensitively() {
        assert!(is_heic_path(Path::new("/tmp/IMG_0001.HEIC")));
        assert!(is_heic_path(Path::new("photo.heic")));
        assert!(is_heic_path(Path::new("photo.HeIf")));
        assert!(!is_heic_path(Path::new("photo.jpg")));
        assert!(!is_heic_path(Path::new("photo.png")));
        assert!(!is_heic_path(Path::new("heic")));
    }

    #[test]
    fn decode_rgba8_decodes_synthetic_png_and_jpeg() {
        let mut png_img = image::RgbaImage::new(16, 12);
        for pixel in png_img.pixels_mut() {
            *pixel = image::Rgba([200, 100, 40, 255]);
        }
        let png_bytes = encode_png(&png_img);
        let decoded = decode_rgba8(&png_bytes, 4096, 64 * 1024 * 1024, None, 4096)
            .expect("decode synthetic PNG");
        assert_eq!(decoded.width, 16);
        assert_eq!(decoded.height, 12);
        assert_eq!(decoded.source_width, 16);
        assert_eq!(decoded.source_height, 12);
        assert_eq!(decoded.rgba.len(), 16 * 12 * 4);
        assert!((i16::from(decoded.rgba[0]) - 200).abs() <= 2);
        assert!((i16::from(decoded.rgba[1]) - 100).abs() <= 2);
        assert!((i16::from(decoded.rgba[2]) - 40).abs() <= 2);
        assert_eq!(decoded.rgba[3], 255);

        let mut jpg_img = image::RgbImage::new(32, 24);
        for pixel in jpg_img.pixels_mut() {
            *pixel = image::Rgb([30, 160, 220]);
        }
        let jpg_bytes = encode_jpeg(&jpg_img);
        let decoded_jpg = decode_rgba8(&jpg_bytes, 4096, 64 * 1024 * 1024, None, 4096)
            .expect("decode synthetic JPEG");
        assert_eq!(decoded_jpg.width, 32);
        assert_eq!(decoded_jpg.height, 24);
        assert_eq!(decoded_jpg.source_width, 32);
        assert_eq!(decoded_jpg.source_height, 24);
        assert_eq!(decoded_jpg.rgba.len(), 32 * 24 * 4);
        assert!((i16::from(decoded_jpg.rgba[0]) - 30).abs() <= 6);
        assert!((i16::from(decoded_jpg.rgba[1]) - 160).abs() <= 6);
        assert!((i16::from(decoded_jpg.rgba[2]) - 220).abs() <= 6);
        assert_eq!(decoded_jpg.rgba[3], 255);
    }

    #[test]
    fn decode_rgba8_downscales_for_cover_and_texture_side() {
        let img = image::RgbaImage::from_pixel(200, 100, image::Rgba([80, 140, 200, 255]));
        let bytes = encode_png(&img);

        let covered = decode_rgba8(&bytes, 4096, 64 * 1024 * 1024, Some([80, 80]), 4096)
            .expect("decode cover thumbnail");
        assert_eq!(covered.source_width, 200);
        assert_eq!(covered.source_height, 100);
        assert!(covered.width <= 160 && covered.width >= 158);
        assert!(covered.height <= 80 && covered.height >= 78);
        assert_eq!(
            covered.rgba.len(),
            covered.width as usize * covered.height as usize * 4
        );

        let capped = decode_rgba8(&bytes, 4096, 64 * 1024 * 1024, None, 50)
            .expect("decode texture_side capped");
        assert_eq!(capped.source_width, 200);
        assert_eq!(capped.source_height, 100);
        assert!(capped.width <= 50);
        assert!(capped.height <= 50);
    }

    #[test]
    fn decode_rgba8_rejects_pixel_bombs_before_decode() {
        let img = image::RgbaImage::from_pixel(64, 64, image::Rgba([10, 20, 30, 255]));
        let bytes = encode_png(&img);

        // Exceeds `max_side`.
        assert!(decode_rgba8(&bytes, 32, 64 * 1024 * 1024, None, 4096).is_none());
        // Exceeds `max_alloc` (64 * 64 * 4 = 16384 bytes).
        assert!(decode_rgba8(&bytes, 4096, 16_000, None, 4096).is_none());
        // Exact allowance succeeds.
        assert!(decode_rgba8(&bytes, 64, 16_384, None, 4096).is_some());
        // Garbage bytes return `None`.
        assert!(decode_rgba8(b"not an image", 4096, 64 * 1024 * 1024, None, 4096).is_none());
    }

    #[test]
    fn decode_linear_hdr_decodes_synthetic_png_and_respects_bounds() {
        let mut img = image::RgbaImage::new(32, 16);
        for (x, _, pixel) in img.enumerate_pixels_mut() {
            *pixel = if x < 16 {
                image::Rgba([255, 255, 255, 255])
            } else {
                image::Rgba([0, 0, 0, 255])
            };
        }
        let bytes = encode_png(&img);

        let decoded =
            decode_linear_hdr(&bytes, 4096, 64 * 1024 * 1024, None).expect("decode linear RGBA16F");
        assert_eq!(decoded.width, 32);
        assert_eq!(decoded.height, 16);
        assert_eq!(decoded.source_width, 32);
        assert_eq!(decoded.source_height, 16);
        assert_eq!(decoded.rgba16f.len(), 32 * 16 * 8);
        assert!(!decoded.has_hdr);

        // First pixel (white) should be ~1.0 linear; rightmost pixel (black) ~0.0.
        let white_r = f16_to_f32(u16::from_ne_bytes([decoded.rgba16f[0], decoded.rgba16f[1]]));
        assert!(
            (white_r - 1.0).abs() < 0.02,
            "expected white ~1.0 linear, got {white_r}"
        );
        let black_off = 31 * 8;
        let black_r = f16_to_f32(u16::from_ne_bytes([
            decoded.rgba16f[black_off],
            decoded.rgba16f[black_off + 1],
        ]));
        assert!(
            black_r.abs() < 0.01,
            "expected black ~0.0 linear, got {black_r}"
        );

        let downscaled = decode_linear_hdr(&bytes, 4096, 64 * 1024 * 1024, Some(16))
            .expect("downscaled linear RGBA16F");
        assert!(downscaled.width <= 16);
        assert!(downscaled.height <= 16);
        assert_eq!(downscaled.source_width, 32);
        assert_eq!(downscaled.source_height, 16);

        // Rejects oversized bounds before decode.
        assert!(decode_linear_hdr(&bytes, 16, 64 * 1024 * 1024, None).is_none());
        assert!(decode_linear_hdr(&bytes, 4096, 32 * 16 * 8 - 1, None).is_none());
    }

    #[test]
    fn f16_conversion_and_hdr_detection() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0x4000), 2.0);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert!((f16_to_f32(0x0001) - 2.0f32.powi(-24)).abs() < 1e-12);
        assert!(f16_to_f32(0x7C00).is_infinite());
        assert!(f16_to_f32(0x7E00).is_nan());

        // 1.0 white pixel -> not HDR.
        let mut sdr = Vec::new();
        for bits in [0x3C00u16, 0x3C00, 0x3C00, 0x3C00] {
            sdr.extend_from_slice(&bits.to_ne_bytes());
        }
        assert!(!detect_hdr_rgba16f(&sdr));

        // 2.0 linear red pixel -> HDR.
        let mut hdr = Vec::new();
        for bits in [0x4000u16, 0x3C00, 0x3C00, 0x3C00] {
            hdr.extend_from_slice(&bits.to_ne_bytes());
        }
        assert!(detect_hdr_rgba16f(&hdr));

        // NaN / +Inf alone must not trigger HDR.
        let mut non_finite = Vec::new();
        for bits in [0x7C00u16, 0x7E00, 0x3C00, 0x3C00] {
            non_finite.extend_from_slice(&bits.to_ne_bytes());
        }
        assert!(!detect_hdr_rgba16f(&non_finite));
    }

    #[test]
    fn decode_heic_to_dynamic_image_recovers_straight_alpha() {
        let img = image::RgbaImage::from_pixel(8, 8, image::Rgba([200, 100, 50, 128]));
        let bytes = encode_png(&img);
        let dynamic = decode_heic_to_dynamic_image(&bytes, 4096).expect("decode to DynamicImage");
        let rgba = dynamic.to_rgba8();
        assert_eq!(rgba.dimensions(), (8, 8));
        let px = rgba.get_pixel(0, 0).0;
        assert!((i16::from(px[0]) - 200).abs() <= 3);
        assert!((i16::from(px[1]) - 100).abs() <= 3);
        assert!((i16::from(px[2]) - 50).abs() <= 3);
        assert_eq!(px[3], 128);
    }
}
