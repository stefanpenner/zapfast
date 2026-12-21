#![cfg(target_os = "macos")]
//! Native macOS VideoToolbox hardware H.264 and HEVC (H.265) codec support.
//!
//! Uses Apple's `VideoToolbox`, `CoreMedia`, `CoreVideo`, and `CoreFoundation`
//! frameworks directly with zero additional crates:
//!
//! - [`HwDecoder`] decodes length-prefixed AVCC (H.264) and HVCC (HEVC/H.265)
//!   MP4 samples directly to 32-bit BGRA (converted to RGBA [`DecodedFrame`])
//!   with presentation-order B-frame reordering, handling 8-bit and 10-bit
//!   sources as well as BT.601/BT.709 color matrices in hardware.
//! - [`AnnexBHwDecoder`] wraps [`HwDecoder`] for streaming Annex-B H.264 byte
//!   streams (such as live video calls), extracting in-band SPS/PPS parameter
//!   sets and rebuilding the hardware session whenever stream parameters
//!   change.
//! - [`HwEncoder`] provides a low-latency, real-time Constrained Baseline
//!   H.264 hardware encoder accepting planar I420 frames and emitting Annex-B
//!   access units (with SPS/PPS prepended before IDR slices) and dynamic
//!   mid-call bitrate updates.

use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ffi::{c_int, c_void};
use std::ptr::{self, NonNull};
use std::slice;
use std::sync::Mutex;

use egui::{Color32, ColorImage};

// ---------------------------------------------------------------------------
// CoreFoundation / CoreVideo / CoreMedia / VideoToolbox FFI bindings
// ---------------------------------------------------------------------------

type OSStatus = i32;
type CVReturn = i32;
type OSType = u32;
type CFIndex = isize;
type CMItemCount = CFIndex;
type Boolean = u8;
type CVOptionFlags = u64;
type CVPixelBufferLockFlags = CVOptionFlags;
type VTDecodeFrameFlags = u32;
type VTDecodeInfoFlags = u32;
type VTEncodeInfoFlags = u32;
type CMBlockBufferFlags = u32;

type CFAllocatorRef = *const c_void;
type CFTypeRef = *const c_void;
type CFStringRef = *const c_void;
type CFBooleanRef = *const c_void;
type CFNumberRef = *const c_void;
type CFDictionaryRef = *const c_void;
type CFArrayRef = *const c_void;
type CVPixelBufferRef = *mut c_void;
type CVImageBufferRef = *mut c_void;
type CMFormatDescriptionRef = *const c_void;
type CMVideoFormatDescriptionRef = CMFormatDescriptionRef;
type CMBlockBufferRef = *mut c_void;
type CMSampleBufferRef = *mut c_void;
type VTSessionRef = *mut c_void;
type VTDecompressionSessionRef = *mut c_void;
type VTCompressionSessionRef = *mut c_void;

const K_CF_NUMBER_SINT32_TYPE: CFIndex = 3;

const K_CM_TIME_FLAGS_VALID: u32 = 1 << 0;
const K_CM_BLOCK_BUFFER_ASSURE_MEMORY_NOW_FLAG: CMBlockBufferFlags = 1 << 0;
const K_CV_PIXEL_BUFFER_LOCK_READ_ONLY: CVPixelBufferLockFlags = 0x0000_0001;
const K_VT_DECODE_INFO_FRAME_DROPPED: VTDecodeInfoFlags = 1 << 1;

const K_CM_VIDEO_CODEC_TYPE_H264: OSType = u32::from_be_bytes(*b"avc1");
const K_CV_PIXEL_FORMAT_TYPE_32BGRA: OSType = u32::from_be_bytes(*b"BGRA");
const K_CV_PIXEL_FORMAT_TYPE_420_YPCBCR8_PLANAR: OSType = u32::from_be_bytes(*b"y420");

const DEFAULT_REORDER_DEPTH: usize = 8;
const MAX_DIMENSION: u32 = 16_384;

#[repr(C)]
struct CFDictionaryKeyCallBacks {
    _private: [u8; 0],
}

#[repr(C)]
struct CFDictionaryValueCallBacks {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct CMTime {
    value: i64,
    timescale: i32,
    flags: u32,
    epoch: i64,
}

impl CMTime {
    const INVALID: Self = Self {
        value: 0,
        timescale: 0,
        flags: 0,
        epoch: 0,
    };

    const fn make(value: i64, timescale: i32) -> Self {
        Self {
            value,
            timescale,
            flags: K_CM_TIME_FLAGS_VALID,
            epoch: 0,
        }
    }

    const fn from_micros(us: i64) -> Self {
        Self::make(us, 1_000_000)
    }

    fn to_micros(self) -> i64 {
        if (self.flags & K_CM_TIME_FLAGS_VALID) == 0 || self.timescale <= 0 {
            return 0;
        }
        if self.timescale == 1_000_000 {
            return self.value;
        }
        ((i128::from(self.value) * 1_000_000) / i128::from(self.timescale)) as i64
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct CMSampleTimingInfo {
    duration: CMTime,
    presentation_time_stamp: CMTime,
    decode_time_stamp: CMTime,
}

type VTDecompressionOutputCallback = unsafe extern "C" fn(
    decompression_output_ref_con: *mut c_void,
    source_frame_ref_con: *mut c_void,
    status: OSStatus,
    info_flags: VTDecodeInfoFlags,
    image_buffer: CVImageBufferRef,
    presentation_time_stamp: CMTime,
    presentation_duration: CMTime,
);

#[repr(C)]
struct VTDecompressionOutputCallbackRecord {
    decompression_output_callback: Option<VTDecompressionOutputCallback>,
    decompression_output_ref_con: *mut c_void,
}

type VTCompressionOutputCallback = unsafe extern "C" fn(
    output_callback_ref_con: *mut c_void,
    source_frame_ref_con: *mut c_void,
    status: OSStatus,
    info_flags: VTEncodeInfoFlags,
    sample_buffer: CMSampleBufferRef,
);

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    static kCFBooleanTrue: CFBooleanRef;
    static kCFBooleanFalse: CFBooleanRef;
    static kCFTypeDictionaryKeyCallBacks: CFDictionaryKeyCallBacks;
    static kCFTypeDictionaryValueCallBacks: CFDictionaryValueCallBacks;

    fn CFRelease(cf: CFTypeRef);
    fn CFNumberCreate(
        allocator: CFAllocatorRef,
        the_type: CFIndex,
        value_ptr: *const c_void,
    ) -> CFNumberRef;
    fn CFDictionaryCreate(
        allocator: CFAllocatorRef,
        keys: *const *const c_void,
        values: *const *const c_void,
        num_values: CFIndex,
        key_callbacks: *const c_void,
        value_callbacks: *const c_void,
    ) -> CFDictionaryRef;
    fn CFDictionaryGetValueIfPresent(
        the_dict: CFDictionaryRef,
        key: *const c_void,
        value: *mut *const c_void,
    ) -> Boolean;
    fn CFArrayGetCount(the_array: CFArrayRef) -> CFIndex;
    fn CFArrayGetValueAtIndex(the_array: CFArrayRef, idx: CFIndex) -> *const c_void;
}

#[link(name = "CoreVideo", kind = "framework")]
unsafe extern "C" {
    static kCVPixelBufferPixelFormatTypeKey: CFStringRef;

    fn CVPixelBufferCreate(
        allocator: CFAllocatorRef,
        width: usize,
        height: usize,
        pixel_format_type: OSType,
        pixel_buffer_attributes: CFDictionaryRef,
        pixel_buffer_out: *mut CVPixelBufferRef,
    ) -> CVReturn;
    fn CVPixelBufferRelease(texture: CVPixelBufferRef);
    fn CVPixelBufferLockBaseAddress(
        pixel_buffer: CVPixelBufferRef,
        lock_flags: CVPixelBufferLockFlags,
    ) -> CVReturn;
    fn CVPixelBufferUnlockBaseAddress(
        pixel_buffer: CVPixelBufferRef,
        unlock_flags: CVPixelBufferLockFlags,
    ) -> CVReturn;
    fn CVPixelBufferGetWidth(pixel_buffer: CVPixelBufferRef) -> usize;
    fn CVPixelBufferGetHeight(pixel_buffer: CVPixelBufferRef) -> usize;
    fn CVPixelBufferGetBytesPerRow(pixel_buffer: CVPixelBufferRef) -> usize;
    fn CVPixelBufferGetBaseAddress(pixel_buffer: CVPixelBufferRef) -> *mut c_void;
    fn CVPixelBufferGetBaseAddressOfPlane(
        pixel_buffer: CVPixelBufferRef,
        plane_index: usize,
    ) -> *mut c_void;
    fn CVPixelBufferGetBytesPerRowOfPlane(
        pixel_buffer: CVPixelBufferRef,
        plane_index: usize,
    ) -> usize;
    fn CVPixelBufferGetHeightOfPlane(pixel_buffer: CVPixelBufferRef, plane_index: usize) -> usize;
}

#[link(name = "CoreMedia", kind = "framework")]
unsafe extern "C" {
    static kCMSampleAttachmentKey_NotSync: CFStringRef;

    fn CMVideoFormatDescriptionCreateFromH264ParameterSets(
        allocator: CFAllocatorRef,
        parameter_set_count: usize,
        parameter_set_pointers: *const *const u8,
        parameter_set_sizes: *const usize,
        nal_unit_header_length: c_int,
        format_description_out: *mut CMVideoFormatDescriptionRef,
    ) -> OSStatus;
    fn CMVideoFormatDescriptionCreateFromHEVCParameterSets(
        allocator: CFAllocatorRef,
        parameter_set_count: usize,
        parameter_set_pointers: *const *const u8,
        parameter_set_sizes: *const usize,
        nal_unit_header_length: c_int,
        extensions: CFDictionaryRef,
        format_description_out: *mut CMVideoFormatDescriptionRef,
    ) -> OSStatus;
    fn CMVideoFormatDescriptionGetH264ParameterSetAtIndex(
        video_desc: CMFormatDescriptionRef,
        parameter_set_index: usize,
        parameter_set_pointer_out: *mut *const u8,
        parameter_set_size_out: *mut usize,
        parameter_set_count_out: *mut usize,
        nal_unit_header_length_out: *mut c_int,
    ) -> OSStatus;
    #[cfg(test)]
    fn CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
        video_desc: CMFormatDescriptionRef,
        parameter_set_index: usize,
        parameter_set_pointer_out: *mut *const u8,
        parameter_set_size_out: *mut usize,
        parameter_set_count_out: *mut usize,
        nal_unit_header_length_out: *mut c_int,
    ) -> OSStatus;

    fn CMBlockBufferCreateWithMemoryBlock(
        structure_allocator: CFAllocatorRef,
        memory_block: *mut c_void,
        block_length: usize,
        block_allocator: CFAllocatorRef,
        custom_block_source: *const c_void,
        offset_to_data: usize,
        data_length: usize,
        flags: CMBlockBufferFlags,
        block_buffer_out: *mut CMBlockBufferRef,
    ) -> OSStatus;
    fn CMBlockBufferReplaceDataBytes(
        source_bytes: *const c_void,
        destination_buffer: CMBlockBufferRef,
        offset_into_destination: usize,
        data_length: usize,
    ) -> OSStatus;
    fn CMBlockBufferCopyDataBytes(
        the_source_buffer: CMBlockBufferRef,
        offset_to_data: usize,
        data_length: usize,
        destination: *mut c_void,
    ) -> OSStatus;
    fn CMBlockBufferGetDataLength(the_buffer: CMBlockBufferRef) -> usize;

    fn CMSampleBufferCreateReady(
        allocator: CFAllocatorRef,
        data_buffer: CMBlockBufferRef,
        format_description: CMFormatDescriptionRef,
        num_samples: CMItemCount,
        num_sample_timing_entries: CMItemCount,
        sample_timing_array: *const CMSampleTimingInfo,
        num_sample_size_entries: CMItemCount,
        sample_size_array: *const usize,
        sample_buffer_out: *mut CMSampleBufferRef,
    ) -> OSStatus;
    fn CMSampleBufferGetFormatDescription(sbuf: CMSampleBufferRef) -> CMFormatDescriptionRef;
    fn CMSampleBufferGetDataBuffer(sbuf: CMSampleBufferRef) -> CMBlockBufferRef;
    fn CMSampleBufferGetSampleAttachmentsArray(
        sbuf: CMSampleBufferRef,
        create_if_necessary: Boolean,
    ) -> CFArrayRef;
}

#[link(name = "VideoToolbox", kind = "framework")]
unsafe extern "C" {
    static kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder: CFStringRef;
    static kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder: CFStringRef;
    static kVTCompressionPropertyKey_RealTime: CFStringRef;
    static kVTCompressionPropertyKey_AllowFrameReordering: CFStringRef;
    static kVTCompressionPropertyKey_ProfileLevel: CFStringRef;
    static kVTProfileLevel_H264_ConstrainedBaseline_AutoLevel: CFStringRef;
    static kVTProfileLevel_H264_Baseline_AutoLevel: CFStringRef;
    static kVTCompressionPropertyKey_AverageBitRate: CFStringRef;
    static kVTCompressionPropertyKey_ExpectedFrameRate: CFStringRef;
    static kVTCompressionPropertyKey_MaxKeyFrameInterval: CFStringRef;
    static kVTEncodeFrameOptionKey_ForceKeyFrame: CFStringRef;

    fn VTDecompressionSessionCreate(
        allocator: CFAllocatorRef,
        video_format_description: CMVideoFormatDescriptionRef,
        video_decoder_specification: CFDictionaryRef,
        destination_image_buffer_attributes: CFDictionaryRef,
        output_callback: *const VTDecompressionOutputCallbackRecord,
        decompression_session_out: *mut VTDecompressionSessionRef,
    ) -> OSStatus;
    fn VTDecompressionSessionDecodeFrame(
        session: VTDecompressionSessionRef,
        sample_buffer: CMSampleBufferRef,
        decode_flags: VTDecodeFrameFlags,
        source_frame_ref_con: *mut c_void,
        info_flags_out: *mut VTDecodeInfoFlags,
    ) -> OSStatus;
    fn VTDecompressionSessionWaitForAsynchronousFrames(
        session: VTDecompressionSessionRef,
    ) -> OSStatus;
    fn VTDecompressionSessionInvalidate(session: VTDecompressionSessionRef);

    fn VTCompressionSessionCreate(
        allocator: CFAllocatorRef,
        width: i32,
        height: i32,
        codec_type: OSType,
        encoder_specification: CFDictionaryRef,
        source_image_buffer_attributes: CFDictionaryRef,
        compressed_data_allocator: CFAllocatorRef,
        output_callback: Option<VTCompressionOutputCallback>,
        output_callback_ref_con: *mut c_void,
        compression_session_out: *mut VTCompressionSessionRef,
    ) -> OSStatus;
    fn VTCompressionSessionPrepareToEncodeFrames(session: VTCompressionSessionRef) -> OSStatus;
    fn VTCompressionSessionEncodeFrame(
        session: VTCompressionSessionRef,
        image_buffer: CVImageBufferRef,
        presentation_time_stamp: CMTime,
        duration: CMTime,
        frame_properties: CFDictionaryRef,
        source_frame_refcon: *mut c_void,
        info_flags_out: *mut VTEncodeInfoFlags,
    ) -> OSStatus;
    fn VTCompressionSessionCompleteFrames(
        session: VTCompressionSessionRef,
        complete_until_presentation_time_stamp: CMTime,
    ) -> OSStatus;
    fn VTCompressionSessionInvalidate(session: VTCompressionSessionRef);

    fn VTSessionSetProperty(
        session: VTSessionRef,
        property_key: CFStringRef,
        property_value: CFTypeRef,
    ) -> OSStatus;
}

// ---------------------------------------------------------------------------
// RAII wrappers for CoreFoundation / CoreVideo handles
// ---------------------------------------------------------------------------

/// Owned CoreFoundation object released with `CFRelease` on drop.
struct CfRef(NonNull<c_void>);

impl CfRef {
    /// Takes ownership of a CoreFoundation object created with a +1 retain count.
    unsafe fn from_owned(ptr: *const c_void) -> Option<Self> {
        NonNull::new(ptr.cast_mut()).map(Self)
    }

    fn as_ptr(&self) -> *const c_void {
        self.0.as_ptr().cast_const()
    }
}

impl Drop for CfRef {
    fn drop(&mut self) {
        // SAFETY: `self.0` holds a valid owned CoreFoundation reference.
        unsafe {
            CFRelease(self.0.as_ptr().cast_const());
        }
    }
}

/// Owned `CVPixelBufferRef` released with `CVPixelBufferRelease` on drop.
struct OwnedPixelBuffer(NonNull<c_void>);

impl OwnedPixelBuffer {
    fn as_ptr(&self) -> CVPixelBufferRef {
        self.0.as_ptr()
    }
}

impl Drop for OwnedPixelBuffer {
    fn drop(&mut self) {
        // SAFETY: `self.0` holds a valid owned `CVPixelBufferRef`.
        unsafe {
            CVPixelBufferRelease(self.0.as_ptr());
        }
    }
}

/// Unlocks a locked `CVPixelBuffer` automatically on scope exit.
struct PixelBufferLock {
    buffer: CVPixelBufferRef,
    flags: CVPixelBufferLockFlags,
}

impl PixelBufferLock {
    /// Locks `buffer` with `flags`, returning a guard that unlocks it on drop.
    unsafe fn lock(
        buffer: CVPixelBufferRef,
        flags: CVPixelBufferLockFlags,
    ) -> Result<Self, CVReturn> {
        // SAFETY: Caller guarantees `buffer` is a valid non-null `CVPixelBufferRef`.
        let status = unsafe { CVPixelBufferLockBaseAddress(buffer, flags) };
        if status == 0 {
            Ok(Self { buffer, flags })
        } else {
            Err(status)
        }
    }
}

impl Drop for PixelBufferLock {
    fn drop(&mut self) {
        // SAFETY: `self.buffer` was locked with `self.flags` in `Self::lock`.
        unsafe {
            CVPixelBufferUnlockBaseAddress(self.buffer, self.flags);
        }
    }
}

fn cf_number_i32(value: i32) -> Result<CfRef, String> {
    // SAFETY: Passing a stack `i32` pointer matching `K_CF_NUMBER_SINT32_TYPE`.
    let ptr = unsafe {
        CFNumberCreate(
            ptr::null(),
            K_CF_NUMBER_SINT32_TYPE,
            (&raw const value).cast::<c_void>(),
        )
    };
    // SAFETY: `CFNumberCreate` returns a +1 retained object or null.
    unsafe { CfRef::from_owned(ptr) }.ok_or_else(|| "CFNumberCreate(i32) failed".to_owned())
}

/// Creates a `CFDictionary` from parallel key and value slices of valid CF objects.
unsafe fn cf_dictionary(keys: &[*const c_void], values: &[*const c_void]) -> Result<CfRef, String> {
    debug_assert_eq!(keys.len(), values.len());
    // SAFETY: Caller guarantees every key and value is a valid CoreFoundation object.
    let ptr = unsafe {
        CFDictionaryCreate(
            ptr::null(),
            keys.as_ptr(),
            values.as_ptr(),
            keys.len() as CFIndex,
            (&raw const kCFTypeDictionaryKeyCallBacks).cast(),
            (&raw const kCFTypeDictionaryValueCallBacks).cast(),
        )
    };
    // SAFETY: `CFDictionaryCreate` returns a +1 retained dictionary or null.
    unsafe { CfRef::from_owned(ptr) }.ok_or_else(|| "CFDictionaryCreate failed".to_owned())
}

// ---------------------------------------------------------------------------
// Public decoded frame type
// ---------------------------------------------------------------------------

/// A decoded video frame in tightly packed 8-bit unmultiplied RGBA order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl DecodedFrame {
    /// Converts this decoded frame into an [`egui::ColorImage`], rotating it
    /// clockwise by `turns` quarter-turns and downscaling so its longest side
    /// does not exceed `max_side` (pass `0` to keep the native resolution).
    pub fn to_color_image(self, turns: u8, max_side: u32) -> Option<ColorImage> {
        let (out_width, out_height) = fitted(self.width, self.height, max_side);
        self.to_color_image_fitted(out_width, out_height, turns)
    }

    /// Converts this decoded frame into an [`egui::ColorImage`] at explicit
    /// pre-rotation dimensions `(out_width, out_height)` and rotates clockwise
    /// by `turns` quarter-turns.
    pub fn to_color_image_fitted(
        self,
        out_width: u32,
        out_height: u32,
        turns: u8,
    ) -> Option<ColorImage> {
        let width = self.width as usize;
        let height = self.height as usize;
        let out_w = out_width as usize;
        let out_h = out_height as usize;
        if width == 0 || height == 0 || out_w == 0 || out_h == 0 {
            return None;
        }
        let expected = width.checked_mul(height)?.checked_mul(4)?;
        if self.rgba.len() < expected {
            return None;
        }
        let turns = turns & 3;
        if turns == 0 && out_w == width && out_h == height {
            return Some(ColorImage::from_rgba_unmultiplied(
                [width, height],
                &self.rgba[..expected],
            ));
        }

        let turned = if turns % 2 == 1 {
            [out_h, out_w]
        } else {
            [out_w, out_h]
        };
        let scaling = out_w != width || out_h != height;
        let mut pixels = vec![Color32::BLACK; out_w.checked_mul(out_h)?];
        let src = &self.rgba[..expected];

        for oy in 0..out_h {
            let sy = (oy * height / out_h).min(height - 1);
            let below = if scaling {
                (sy + 1).min(height - 1)
            } else {
                sy
            };
            let row0 = sy * width * 4;
            let row1 = below * width * 4;
            for ox in 0..out_w {
                let sx = (ox * width / out_w).min(width - 1);
                let color = if scaling {
                    let right = (sx + 1).min(width - 1);
                    let p00 = row0 + sx * 4;
                    let p01 = row0 + right * 4;
                    let p10 = row1 + sx * 4;
                    let p11 = row1 + right * 4;
                    let r = (u32::from(src[p00])
                        + u32::from(src[p01])
                        + u32::from(src[p10])
                        + u32::from(src[p11])
                        + 2)
                        >> 2;
                    let g = (u32::from(src[p00 + 1])
                        + u32::from(src[p01 + 1])
                        + u32::from(src[p10 + 1])
                        + u32::from(src[p11 + 1])
                        + 2)
                        >> 2;
                    let b = (u32::from(src[p00 + 2])
                        + u32::from(src[p01 + 2])
                        + u32::from(src[p10 + 2])
                        + u32::from(src[p11 + 2])
                        + 2)
                        >> 2;
                    let a = (u32::from(src[p00 + 3])
                        + u32::from(src[p01 + 3])
                        + u32::from(src[p10 + 3])
                        + u32::from(src[p11 + 3])
                        + 2)
                        >> 2;
                    Color32::from_rgba_unmultiplied(r as u8, g as u8, b as u8, a as u8)
                } else {
                    let p = row0 + sx * 4;
                    Color32::from_rgba_unmultiplied(src[p], src[p + 1], src[p + 2], src[p + 3])
                };
                let (tx, ty) = match turns {
                    1 => (out_h - 1 - oy, ox),
                    2 => (out_w - 1 - ox, out_h - 1 - oy),
                    3 => (oy, out_w - 1 - ox),
                    _ => (ox, oy),
                };
                pixels[ty * turned[0] + tx] = color;
            }
        }
        Some(ColorImage::new(turned, pixels))
    }
}

/// Computes dimensions fitting `width` × `height` within `max_side` on its
/// longest side, preserving aspect ratio. `max_side == 0` disables scaling.
fn fitted(width: u32, height: u32, max_side: u32) -> (u32, u32) {
    let longest = width.max(height);
    if max_side == 0 || longest <= max_side || longest == 0 {
        return (width, height);
    }
    (
        (u64::from(width) * u64::from(max_side) / u64::from(longest)).max(1) as u32,
        (u64::from(height) * u64::from(max_side) / u64::from(longest)).max(1) as u32,
    )
}

// ---------------------------------------------------------------------------
// Hardware Decoder (H.264 & HEVC)
// ---------------------------------------------------------------------------

/// Codec parameter sets used to initialize [`HwDecoder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Codec {
    /// H.264 / AVC parameter sets (raw NAL payloads without start codes).
    H264 { sps: Vec<u8>, pps: Vec<u8> },
    /// H.265 / HEVC parameter sets (raw NAL payloads without start codes).
    Hevc {
        vps: Vec<u8>,
        sps: Vec<u8>,
        pps: Vec<u8>,
    },
}

struct DecoderSink {
    state: Mutex<DecoderSinkState>,
}

struct DecoderSinkState {
    frames: Vec<(i64, DecodedFrame)>,
    last_error: Option<OSStatus>,
}

/// Reorder queue entry sorted by ascending `(pts_us, sequence)`.
struct ReorderEntry {
    pts_us: i64,
    sequence: u64,
    frame: DecodedFrame,
}

impl PartialEq for ReorderEntry {
    fn eq(&self, other: &Self) -> bool {
        (self.pts_us, self.sequence) == (other.pts_us, other.sequence)
    }
}

impl Eq for ReorderEntry {}

impl PartialOrd for ReorderEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ReorderEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (self.pts_us, self.sequence).cmp(&(other.pts_us, other.sequence))
    }
}

/// Hardware-accelerated VideoToolbox decoder for H.264 and HEVC (H.265).
pub struct HwDecoder {
    session: VTDecompressionSessionRef,
    format_desc: CMVideoFormatDescriptionRef,
    /// Active codec parameter sets so in-band H.264 SPS/PPS updates can rebuild
    /// the format description and VideoToolbox session (including VUI colour matrix).
    codec: Codec,
    /// Heap-allocated callback state. Destroyed only after the session is
    /// invalidated and released in [`Drop`].
    sink: NonNull<DecoderSink>,
    /// NAL length prefix size in incoming samples (1, 2, or 4 bytes; default 4).
    length_size: usize,
    /// Presentation-order reorder queue for MP4 B-frame streams.
    reorder: BinaryHeap<Reverse<ReorderEntry>>,
    /// Maximum frames held in `reorder` before emitting the earliest PTS.
    reorder_depth: usize,
    /// Monotonic tie-breaker for frames with identical timestamps.
    next_sequence: u64,
}

// SAFETY: `VTDecompressionSessionRef` and `CMVideoFormatDescriptionRef` are
// thread-safe CoreFoundation objects, and all `&mut self` methods serialize
// caller access while `DecoderSink` synchronizes callback access via `Mutex`.
unsafe impl Send for HwDecoder {}

impl HwDecoder {
    /// Creates a new hardware-accelerated decoder from H.264 or HEVC parameter
    /// sets, requesting 32-bit BGRA hardware color conversion output.
    pub fn new(codec: Codec) -> Result<Self, String> {
        let format_desc = create_format_description(&codec)?;

        let sink_box = Box::new(DecoderSink {
            state: Mutex::new(DecoderSinkState {
                frames: Vec::new(),
                last_error: None,
            }),
        });
        let sink_raw = Box::into_raw(sink_box);
        let Some(sink) = NonNull::new(sink_raw) else {
            return Err("failed to allocate decoder sink".to_owned());
        };

        let session = match create_decompression_session(format_desc.as_ptr(), sink) {
            Ok(session) => session,
            Err(err) => {
                // SAFETY: Session creation failed so VideoToolbox holds no reference to `sink`.
                unsafe { drop(Box::from_raw(sink_raw)) };
                return Err(err);
            }
        };

        // Transfer ownership of `format_desc` into `Self` without running `CfRef::drop`.
        let format_desc_ptr = format_desc.as_ptr();
        std::mem::forget(format_desc);

        Ok(Self {
            session,
            format_desc: format_desc_ptr,
            codec,
            sink,
            length_size: 4,
            reorder: BinaryHeap::new(),
            reorder_depth: DEFAULT_REORDER_DEPTH,
            next_sequence: 0,
        })
    }

    /// Creates a streaming Annex-B H.264 hardware decoder suitable for live
    /// video calls where SPS/PPS arrive in-band.
    pub fn new_annex_b() -> AnnexBHwDecoder {
        AnnexBHwDecoder::new()
    }

    /// Configures the input NAL length prefix size (`1`, `2`, or `4` bytes).
    /// MP4 AVCC/HVCC samples default to `4` bytes.
    pub fn with_length_size(mut self, length_size: usize) -> Result<Self, String> {
        if !matches!(length_size, 1 | 2 | 4) {
            return Err(format!(
                "unsupported NAL length prefix size: {length_size} (expected 1, 2, or 4)"
            ));
        }
        self.length_size = length_size;
        Ok(self)
    }

    /// Overrides the presentation-order reorder buffer depth used by
    /// [`Self::decode_avcc_sample`] (defaults to 8 frames).
    pub fn with_reorder_depth(mut self, depth: usize) -> Self {
        self.reorder_depth = depth;
        self
    }

    /// Synchronously decodes a single length-prefixed AVCC/HVCC sample without
    /// B-frame reorder buffering.
    pub fn decode_length_prefixed(
        &mut self,
        sample: &[u8],
    ) -> Result<Option<DecodedFrame>, String> {
        let frames = self.decode_sample_raw(sample, 0)?;
        Ok(frames.into_iter().last().map(|(_, frame)| frame))
    }

    /// Decodes a length-prefixed AVCC/HVCC MP4 sample tagged with its
    /// presentation timestamp `pts_us` (in microseconds) and reorders B-frames
    /// into ascending presentation order.
    ///
    /// Call [`Self::flush`] at end-of-stream to retrieve the remaining buffered
    /// frames in exact presentation order.
    pub fn decode_avcc_sample(
        &mut self,
        sample: &[u8],
        pts_us: i64,
    ) -> Result<Option<(i64, DecodedFrame)>, String> {
        let decoded = self.decode_sample_raw(sample, pts_us)?;
        for (frame_pts, frame) in decoded {
            let sequence = self.next_sequence;
            self.next_sequence = self.next_sequence.wrapping_add(1);
            self.reorder.push(Reverse(ReorderEntry {
                pts_us: frame_pts,
                sequence,
                frame,
            }));
        }
        if self.reorder.len() > self.reorder_depth {
            Ok(self
                .reorder
                .pop()
                .map(|Reverse(entry)| (entry.pts_us, entry.frame)))
        } else {
            Ok(None)
        }
    }

    /// Flushes any pending frames from the hardware session and drains the
    /// reorder buffer in exact ascending presentation timestamp order.
    pub fn flush(&mut self) -> Vec<(i64, DecodedFrame)> {
        // SAFETY: `self.session` is a live `VTDecompressionSessionRef`.
        let _ = unsafe { VTDecompressionSessionWaitForAsynchronousFrames(self.session) };
        let drained = {
            // SAFETY: `self.sink` is alive for the entire lifetime of `self`.
            let sink = unsafe { self.sink.as_ref() };
            let mut guard = sink.state.lock().unwrap_or_else(|p| p.into_inner());
            guard.last_error = None;
            std::mem::take(&mut guard.frames)
        };
        for (pts_us, frame) in drained {
            let sequence = self.next_sequence;
            self.next_sequence = self.next_sequence.wrapping_add(1);
            self.reorder.push(Reverse(ReorderEntry {
                pts_us,
                sequence,
                frame,
            }));
        }
        let mut out = Vec::with_capacity(self.reorder.len());
        while let Some(Reverse(entry)) = self.reorder.pop() {
            out.push((entry.pts_us, entry.frame));
        }
        out
    }

    /// Rebuilds the VideoToolbox session if an H.264 AVCC sample carries an
    /// in-band SPS (NAL 7) or PPS (NAL 8) that differs from the active format
    /// description (e.g. an updated VUI colour matrix or resolution).
    fn maybe_update_h264_params(
        &mut self,
        normalized: &[u8],
    ) -> Result<(Vec<(i64, DecodedFrame)>, bool), String> {
        let Codec::H264 { sps, pps } = &self.codec else {
            return Ok((Vec::new(), true));
        };
        let mut new_sps: Option<&[u8]> = None;
        let mut new_pps: Option<&[u8]> = None;
        let mut has_non_param = false;
        let mut rest = normalized;
        while rest.len() >= 4 {
            let len = u32::from_be_bytes([rest[0], rest[1], rest[2], rest[3]]) as usize;
            rest = &rest[4..];
            if len == 0 || len > rest.len() {
                break;
            }
            let nal = &rest[..len];
            rest = &rest[len..];
            match nal[0] & 0x1F {
                7 => new_sps = Some(nal),
                8 => new_pps = Some(nal),
                _ => has_non_param = true,
            }
        }
        let sps_changed = new_sps.is_some_and(|nal| nal != sps.as_slice());
        let pps_changed = new_pps.is_some_and(|nal| nal != pps.as_slice());
        if !sps_changed && !pps_changed {
            return Ok((Vec::new(), has_non_param));
        }

        let next_codec = Codec::H264 {
            sps: new_sps.map_or_else(|| sps.clone(), ToOwned::to_owned),
            pps: new_pps.map_or_else(|| pps.clone(), ToOwned::to_owned),
        };
        let new_format_desc = create_format_description(&next_codec)?;
        let new_session = create_decompression_session(new_format_desc.as_ptr(), self.sink)?;

        // SAFETY: Drain and invalidate the previous session before releasing it.
        unsafe {
            let _ = VTDecompressionSessionWaitForAsynchronousFrames(self.session);
            VTDecompressionSessionInvalidate(self.session);
            CFRelease(self.session.cast_const());
            CFRelease(self.format_desc);
        }
        let pre_frames = {
            // SAFETY: `self.sink` is alive for the entire lifetime of `self`.
            let sink = unsafe { self.sink.as_ref() };
            let mut guard = sink.state.lock().unwrap_or_else(|p| p.into_inner());
            guard.last_error = None;
            std::mem::take(&mut guard.frames)
        };

        self.session = new_session;
        self.format_desc = new_format_desc.as_ptr();
        std::mem::forget(new_format_desc);
        self.codec = next_codec;
        Ok((pre_frames, has_non_param))
    }

    /// Submits one normalized 4-byte length-prefixed sample synchronously to
    /// VideoToolbox and returns all frames delivered to the callback.
    fn decode_sample_raw(
        &mut self,
        sample: &[u8],
        pts_us: i64,
    ) -> Result<Vec<(i64, DecodedFrame)>, String> {
        let normalized = normalize_length_prefixed(sample, self.length_size)?;
        let (mut frames, has_non_param) = self.maybe_update_h264_params(&normalized)?;
        if !has_non_param {
            return Ok(frames);
        }
        let sample_buf = create_sample_buffer(self.format_desc, &normalized, pts_us)?;

        {
            // SAFETY: `self.sink` is alive for the entire lifetime of `self`.
            let sink = unsafe { self.sink.as_ref() };
            let mut guard = sink.state.lock().unwrap_or_else(|p| p.into_inner());
            guard.last_error = None;
        }

        let mut info_flags: VTDecodeInfoFlags = 0;
        // `decode_flags = 0` performs synchronous decompression so the callback
        // runs before `VTDecompressionSessionDecodeFrame` returns.
        // SAFETY: `self.session` and `sample_buf` are valid CoreFoundation handles.
        let status = unsafe {
            VTDecompressionSessionDecodeFrame(
                self.session,
                sample_buf.as_ptr().cast_mut(),
                0,
                ptr::null_mut(),
                &raw mut info_flags,
            )
        };
        if status != 0 {
            return Err(format!(
                "VTDecompressionSessionDecodeFrame failed (OSStatus {status})"
            ));
        }

        // Wait in case the hardware decoder dispatched work asynchronously.
        // SAFETY: `self.session` is a live `VTDecompressionSessionRef`.
        let wait_status = unsafe { VTDecompressionSessionWaitForAsynchronousFrames(self.session) };
        if wait_status != 0 {
            return Err(format!(
                "VTDecompressionSessionWaitForAsynchronousFrames failed (OSStatus {wait_status})"
            ));
        }

        // SAFETY: `self.sink` is alive for the entire lifetime of `self`.
        let sink = unsafe { self.sink.as_ref() };
        let mut guard = sink.state.lock().unwrap_or_else(|p| p.into_inner());
        let error = guard.last_error.take();
        let decoded = std::mem::take(&mut guard.frames);
        drop(guard);

        if let Some(cb_status) = error {
            return Err(format!(
                "VideoToolbox decode callback error (OSStatus {cb_status})"
            ));
        }
        frames.extend(decoded);
        Ok(frames)
    }
}

impl Drop for HwDecoder {
    fn drop(&mut self) {
        // SAFETY: Drain and invalidate the session and release its CF handles
        // before freeing `self.sink`, guaranteeing no callback can fire after
        // `sink` is dropped.
        unsafe {
            let _ = VTDecompressionSessionWaitForAsynchronousFrames(self.session);
            VTDecompressionSessionInvalidate(self.session);
            CFRelease(self.session.cast_const());
            CFRelease(self.format_desc);
            drop(Box::from_raw(self.sink.as_ptr()));
        }
    }
}

/// Creates a hardware-accelerated `VTDecompressionSession` outputting 32-bit
/// BGRA frames into `sink`.
fn create_decompression_session(
    format_desc: CMVideoFormatDescriptionRef,
    sink: NonNull<DecoderSink>,
) -> Result<VTDecompressionSessionRef, String> {
    let decoder_spec = {
        // SAFETY: Both keys and values are valid CoreFoundation globals.
        unsafe {
            cf_dictionary(
                &[kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder],
                &[kCFBooleanTrue],
            )
        }
    }?;
    let bgra_num = cf_number_i32(K_CV_PIXEL_FORMAT_TYPE_32BGRA as i32)?;
    let dest_attrs = {
        // SAFETY: Key is a valid CoreVideo global and value is an owned CFNumber.
        unsafe { cf_dictionary(&[kCVPixelBufferPixelFormatTypeKey], &[bgra_num.as_ptr()]) }
    }?;
    let callback_record = VTDecompressionOutputCallbackRecord {
        decompression_output_callback: Some(decompression_output_callback),
        decompression_output_ref_con: sink.as_ptr().cast::<c_void>(),
    };

    let mut session: VTDecompressionSessionRef = ptr::null_mut();
    // SAFETY: All pointers are valid for the duration of this call;
    // `callback_record` is copied by `VTDecompressionSessionCreate`, and
    // `sink` stays alive until after `VTDecompressionSessionInvalidate`.
    let status = unsafe {
        VTDecompressionSessionCreate(
            ptr::null(),
            format_desc,
            decoder_spec.as_ptr(),
            dest_attrs.as_ptr(),
            &raw const callback_record,
            &raw mut session,
        )
    };
    if status != 0 || session.is_null() {
        return Err(format!(
            "VTDecompressionSessionCreate failed (OSStatus {status})"
        ));
    }
    Ok(session)
}

/// Creates a `CMVideoFormatDescription` from H.264 or HEVC parameter sets with
/// a 4-byte NAL length prefix.
fn create_format_description(codec: &Codec) -> Result<CfRef, String> {
    let mut format_desc: CMVideoFormatDescriptionRef = ptr::null();
    match codec {
        Codec::H264 { sps, pps } => {
            let sps = strip_start_code(sps);
            let pps = strip_start_code(pps);
            if sps.is_empty() || pps.is_empty() {
                return Err("H.264 SPS and PPS parameter sets must be non-empty".to_owned());
            }
            let ptrs = [sps.as_ptr(), pps.as_ptr()];
            let sizes = [sps.len(), pps.len()];
            // SAFETY: Both pointers and sizes match live slices for this call.
            let status = unsafe {
                CMVideoFormatDescriptionCreateFromH264ParameterSets(
                    ptr::null(),
                    ptrs.len(),
                    ptrs.as_ptr(),
                    sizes.as_ptr(),
                    4,
                    &raw mut format_desc,
                )
            };
            if status != 0 || format_desc.is_null() {
                return Err(format!(
                    "CMVideoFormatDescriptionCreateFromH264ParameterSets failed (OSStatus {status})"
                ));
            }
        }
        Codec::Hevc { vps, sps, pps } => {
            let vps = strip_start_code(vps);
            let sps = strip_start_code(sps);
            let pps = strip_start_code(pps);
            if vps.is_empty() || sps.is_empty() || pps.is_empty() {
                return Err("HEVC VPS, SPS, and PPS parameter sets must be non-empty".to_owned());
            }
            let ptrs = [vps.as_ptr(), sps.as_ptr(), pps.as_ptr()];
            let sizes = [vps.len(), sps.len(), pps.len()];
            // SAFETY: All three pointers and sizes match live slices for this call.
            let status = unsafe {
                CMVideoFormatDescriptionCreateFromHEVCParameterSets(
                    ptr::null(),
                    ptrs.len(),
                    ptrs.as_ptr(),
                    sizes.as_ptr(),
                    4,
                    ptr::null(),
                    &raw mut format_desc,
                )
            };
            if status != 0 || format_desc.is_null() {
                return Err(format!(
                    "CMVideoFormatDescriptionCreateFromHEVCParameterSets failed (OSStatus {status})"
                ));
            }
        }
    }
    // SAFETY: `format_desc` was created with +1 retain count and checked non-null.
    unsafe { CfRef::from_owned(format_desc) }
        .ok_or_else(|| "CMVideoFormatDescription creation returned null".to_owned())
}

/// Allocates a CoreMedia-owned `CMSampleBuffer` containing a copy of `avcc`
/// tagged with `pts_us` microseconds.
fn create_sample_buffer(
    format_desc: CMVideoFormatDescriptionRef,
    avcc: &[u8],
    pts_us: i64,
) -> Result<CfRef, String> {
    let mut block_buf: CMBlockBufferRef = ptr::null_mut();
    // Allocate memory owned by CoreMedia so it remains valid even if the
    // decoder retains the sample buffer internally.
    // SAFETY: CoreMedia allocates and manages the backing memory block.
    let status = unsafe {
        CMBlockBufferCreateWithMemoryBlock(
            ptr::null(),
            ptr::null_mut(),
            avcc.len(),
            ptr::null(),
            ptr::null(),
            0,
            avcc.len(),
            K_CM_BLOCK_BUFFER_ASSURE_MEMORY_NOW_FLAG,
            &raw mut block_buf,
        )
    };
    if status != 0 || block_buf.is_null() {
        return Err(format!(
            "CMBlockBufferCreateWithMemoryBlock failed (OSStatus {status})"
        ));
    }
    // SAFETY: `block_buf` is an owned +1 CF object.
    let block_guard = unsafe { CfRef::from_owned(block_buf.cast_const()) }
        .ok_or_else(|| "CMBlockBufferCreateWithMemoryBlock returned null".to_owned())?;

    // SAFETY: `block_buf` has `avcc.len()` bytes allocated.
    let copy_status = unsafe {
        CMBlockBufferReplaceDataBytes(avcc.as_ptr().cast::<c_void>(), block_buf, 0, avcc.len())
    };
    if copy_status != 0 {
        return Err(format!(
            "CMBlockBufferReplaceDataBytes failed (OSStatus {copy_status})"
        ));
    }

    let timing = CMSampleTimingInfo {
        duration: CMTime::INVALID,
        presentation_time_stamp: CMTime::from_micros(pts_us),
        decode_time_stamp: CMTime::INVALID,
    };
    let sample_size = avcc.len();
    let mut sample_buf: CMSampleBufferRef = ptr::null_mut();
    // SAFETY: `block_guard`, `format_desc`, `timing`, and `sample_size` are valid.
    let sb_status = unsafe {
        CMSampleBufferCreateReady(
            ptr::null(),
            block_guard.as_ptr().cast_mut(),
            format_desc,
            1,
            1,
            &raw const timing,
            1,
            &raw const sample_size,
            &raw mut sample_buf,
        )
    };
    if sb_status != 0 || sample_buf.is_null() {
        return Err(format!(
            "CMSampleBufferCreateReady failed (OSStatus {sb_status})"
        ));
    }
    // SAFETY: `sample_buf` is an owned +1 CF object and retains `block_buf` itself.
    unsafe { CfRef::from_owned(sample_buf.cast_const()) }
        .ok_or_else(|| "CMSampleBufferCreateReady returned null".to_owned())
}

/// VideoToolbox decompression output callback invoked with a BGRA pixel buffer.
unsafe extern "C" fn decompression_output_callback(
    decompression_output_ref_con: *mut c_void,
    _source_frame_ref_con: *mut c_void,
    status: OSStatus,
    info_flags: VTDecodeInfoFlags,
    image_buffer: CVImageBufferRef,
    presentation_time_stamp: CMTime,
    _presentation_duration: CMTime,
) {
    if decompression_output_ref_con.is_null() {
        return;
    }
    // SAFETY: `decompression_output_ref_con` is the `DecoderSink` owned by `HwDecoder`,
    // which invalidates the session before freeing it.
    let sink = unsafe { &*decompression_output_ref_con.cast::<DecoderSink>() };

    if status != 0 {
        let mut guard = sink.state.lock().unwrap_or_else(|p| p.into_inner());
        if guard.last_error.is_none() {
            guard.last_error = Some(status);
        }
        return;
    }
    if image_buffer.is_null() || (info_flags & K_VT_DECODE_INFO_FRAME_DROPPED) != 0 {
        return;
    }

    // SAFETY: `image_buffer` is a valid non-null `CVPixelBufferRef` for the callback's duration.
    let Ok(_lock) =
        (unsafe { PixelBufferLock::lock(image_buffer, K_CV_PIXEL_BUFFER_LOCK_READ_ONLY) })
    else {
        return;
    };

    // SAFETY: `image_buffer` is locked read-only.
    let (width, height, bytes_per_row, base) = unsafe {
        (
            CVPixelBufferGetWidth(image_buffer),
            CVPixelBufferGetHeight(image_buffer),
            CVPixelBufferGetBytesPerRow(image_buffer),
            CVPixelBufferGetBaseAddress(image_buffer),
        )
    };
    let Some(row_bytes) = width.checked_mul(4) else {
        return;
    };
    if width == 0
        || height == 0
        || width > MAX_DIMENSION as usize
        || height > MAX_DIMENSION as usize
        || base.is_null()
        || bytes_per_row < row_bytes
    {
        return;
    }
    let Some(total_rgba) = row_bytes.checked_mul(height) else {
        return;
    };

    let mut rgba = vec![0u8; total_rgba];
    for y in 0..height {
        // SAFETY: `base` is locked read-only and has at least `height * bytes_per_row` bytes.
        let src_row =
            unsafe { slice::from_raw_parts(base.cast::<u8>().add(y * bytes_per_row), row_bytes) };
        let dst_row = &mut rgba[y * row_bytes..(y + 1) * row_bytes];
        for (src, dst) in src_row
            .as_chunks::<4>()
            .0
            .iter()
            .zip(dst_row.as_chunks_mut::<4>().0.iter_mut())
        {
            *dst = [src[2], src[1], src[0], 0xFF];
        }
    }

    let frame = DecodedFrame {
        width: width as u32,
        height: height as u32,
        rgba,
    };
    let pts_us = presentation_time_stamp.to_micros();
    let mut guard = sink.state.lock().unwrap_or_else(|p| p.into_inner());
    guard.frames.push((pts_us, frame));
}

// ---------------------------------------------------------------------------
// Streaming Annex-B H.264 Hardware Decoder (for live calls)
// ---------------------------------------------------------------------------

/// Streaming Annex-B H.264 hardware decoder that lazily builds and rebuilds
/// [`HwDecoder`] whenever in-band SPS (NAL 7) or PPS (NAL 8) units arrive.
pub struct AnnexBHwDecoder {
    sps: Option<Vec<u8>>,
    pps: Option<Vec<u8>>,
    decoder: Option<HwDecoder>,
    avcc_scratch: Vec<u8>,
}

impl Default for AnnexBHwDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl AnnexBHwDecoder {
    /// Creates an uninitialized Annex-B decoder; its hardware session starts as
    /// soon as both SPS and PPS have been seen in the byte stream.
    pub fn new() -> Self {
        Self {
            sps: None,
            pps: None,
            decoder: None,
            avcc_scratch: Vec::new(),
        }
    }

    /// Resets cached parameter sets and tears down the active hardware session.
    pub fn reset(&mut self) {
        self.sps = None;
        self.pps = None;
        self.decoder = None;
        self.avcc_scratch.clear();
    }

    /// Feeds one Annex-B H.264 access unit (with 3-byte or 4-byte start codes)
    /// and returns a decoded frame if the unit contained slice data and the
    /// stream has been initialized with SPS and PPS.
    pub fn decode(&mut self, annex_b: &[u8]) -> Result<Option<DecodedFrame>, String> {
        if annex_b.is_empty() {
            return Ok(None);
        }
        let nalus = split_annex_b(annex_b);
        if nalus.is_empty() {
            return Ok(None);
        }

        let mut params_changed = false;
        self.avcc_scratch.clear();
        let mut has_vcl = false;

        for nal in nalus {
            if nal.is_empty() {
                continue;
            }
            let nal_type = nal[0] & 0x1F;
            match nal_type {
                // SPS
                7 => {
                    if self.sps.as_deref() != Some(nal) {
                        self.sps = Some(nal.to_vec());
                        params_changed = true;
                    }
                }
                // PPS
                8 => {
                    if self.pps.as_deref() != Some(nal) {
                        self.pps = Some(nal.to_vec());
                        params_changed = true;
                    }
                }
                // VCL coded slices (non-IDR 1, partitions 2..=4, IDR 5)
                1..=5 => {
                    let Ok(len) = u32::try_from(nal.len()) else {
                        return Err("H.264 NAL unit exceeds 4 GiB".to_owned());
                    };
                    self.avcc_scratch.extend_from_slice(&len.to_be_bytes());
                    self.avcc_scratch.extend_from_slice(nal);
                    has_vcl = true;
                }
                // Skip AUD (9), SEI (6), filler (12), and other non-VCL units.
                _ => {}
            }
        }

        if (params_changed || self.decoder.is_none())
            && let (Some(sps), Some(pps)) = (&self.sps, &self.pps)
        {
            self.decoder = Some(HwDecoder::new(Codec::H264 {
                sps: sps.clone(),
                pps: pps.clone(),
            })?);
        }

        if !has_vcl {
            return Ok(None);
        }
        let Some(decoder) = self.decoder.as_mut() else {
            return Ok(None);
        };
        decoder.decode_length_prefixed(&self.avcc_scratch)
    }
}

// ---------------------------------------------------------------------------
// Hardware Real-Time H.264 Encoder (for video calls)
// ---------------------------------------------------------------------------

struct EncoderSink {
    state: Mutex<EncoderSinkState>,
}

struct EncoderSinkState {
    output: Option<Vec<u8>>,
    last_error: Option<OSStatus>,
}

/// Real-time Constrained Baseline H.264 hardware encoder backed by
/// `VTCompressionSession`, emitting Annex-B byte streams compatible with
/// WhatsApp WebRTC calls.
pub struct HwEncoder {
    session: VTCompressionSessionRef,
    /// Heap-allocated callback state. Destroyed only after the session is
    /// invalidated and released in [`Drop`].
    sink: NonNull<EncoderSink>,
    width: u32,
    height: u32,
    fps: u32,
    bitrate: u32,
    frame_index: i64,
}

// SAFETY: `VTCompressionSessionRef` is a thread-safe CoreFoundation handle,
// caller methods require `&mut self`, and `EncoderSink` uses a `Mutex`.
unsafe impl Send for HwEncoder {}

impl HwEncoder {
    /// Creates a real-time, zero-B-frame Constrained Baseline H.264 hardware
    /// encoder at `width` × `height`, `fps` frames per second, and target
    /// `bitrate` bits per second.
    pub fn new(width: u32, height: u32, fps: u32, bitrate: u32) -> Result<Self, String> {
        if width == 0
            || height == 0
            || !width.is_multiple_of(2)
            || !height.is_multiple_of(2)
            || width > MAX_DIMENSION
            || height > MAX_DIMENSION
        {
            return Err(format!(
                "invalid encoder dimensions {width}x{height} (must be positive, even, and <= {MAX_DIMENSION})"
            ));
        }
        let fps = fps.max(1);
        let bitrate = bitrate.max(1);

        let sink_box = Box::new(EncoderSink {
            state: Mutex::new(EncoderSinkState {
                output: None,
                last_error: None,
            }),
        });
        let sink_raw = Box::into_raw(sink_box);
        let Some(sink) = NonNull::new(sink_raw) else {
            return Err("failed to allocate encoder sink".to_owned());
        };

        let encoder_spec = {
            // SAFETY: Key and value are valid CoreFoundation globals.
            unsafe {
                cf_dictionary(
                    &[kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder],
                    &[kCFBooleanTrue],
                )
            }
        };
        let encoder_spec = match encoder_spec {
            Ok(dict) => dict,
            Err(err) => {
                // SAFETY: `sink_raw` was not passed to any session yet.
                unsafe { drop(Box::from_raw(sink_raw)) };
                return Err(err);
            }
        };

        let i420_num = match cf_number_i32(K_CV_PIXEL_FORMAT_TYPE_420_YPCBCR8_PLANAR as i32) {
            Ok(num) => num,
            Err(err) => {
                // SAFETY: `sink_raw` was not passed to any session yet.
                unsafe { drop(Box::from_raw(sink_raw)) };
                return Err(err);
            }
        };
        let source_attrs = {
            // SAFETY: Key is a valid CoreVideo global and value is an owned CFNumber.
            unsafe { cf_dictionary(&[kCVPixelBufferPixelFormatTypeKey], &[i420_num.as_ptr()]) }
        };
        let source_attrs = match source_attrs {
            Ok(dict) => dict,
            Err(err) => {
                // SAFETY: `sink_raw` was not passed to any session yet.
                unsafe { drop(Box::from_raw(sink_raw)) };
                return Err(err);
            }
        };

        let mut session: VTCompressionSessionRef = ptr::null_mut();
        // SAFETY: All pointers are valid; `sink` remains allocated until after
        // `VTCompressionSessionInvalidate` in `Drop`.
        let status = unsafe {
            VTCompressionSessionCreate(
                ptr::null(),
                width as i32,
                height as i32,
                K_CM_VIDEO_CODEC_TYPE_H264,
                encoder_spec.as_ptr(),
                source_attrs.as_ptr(),
                ptr::null(),
                Some(compression_output_callback),
                sink.as_ptr().cast::<c_void>(),
                &raw mut session,
            )
        };
        if status != 0 || session.is_null() {
            // SAFETY: Session creation failed so VideoToolbox holds no reference to `sink`.
            unsafe { drop(Box::from_raw(sink_raw)) };
            return Err(format!(
                "VTCompressionSessionCreate failed (OSStatus {status})"
            ));
        }

        // Construct `Self` immediately so any error below releases the session cleanly via `Drop`.
        let encoder = Self {
            session,
            sink,
            width,
            height,
            fps,
            bitrate,
            frame_index: 0,
        };

        // Configure low-latency real-time Constrained Baseline encoding.
        // SAFETY: `encoder.session` is valid and all keys/values are valid CF objects.
        unsafe {
            let _ = VTSessionSetProperty(
                encoder.session,
                kVTCompressionPropertyKey_RealTime,
                kCFBooleanTrue,
            );
            let _ = VTSessionSetProperty(
                encoder.session,
                kVTCompressionPropertyKey_AllowFrameReordering,
                kCFBooleanFalse,
            );
            let profile_status = VTSessionSetProperty(
                encoder.session,
                kVTCompressionPropertyKey_ProfileLevel,
                kVTProfileLevel_H264_ConstrainedBaseline_AutoLevel,
            );
            if profile_status != 0 {
                let _ = VTSessionSetProperty(
                    encoder.session,
                    kVTCompressionPropertyKey_ProfileLevel,
                    kVTProfileLevel_H264_Baseline_AutoLevel,
                );
            }
        }

        let fps_num = cf_number_i32(i32::try_from(fps).unwrap_or(i32::MAX))?;
        let gop_num = cf_number_i32(i32::try_from(fps.saturating_mul(5)).unwrap_or(i32::MAX))?;
        // SAFETY: `encoder.session` and owned CFNumber handles are valid.
        unsafe {
            let _ = VTSessionSetProperty(
                encoder.session,
                kVTCompressionPropertyKey_ExpectedFrameRate,
                fps_num.as_ptr(),
            );
            let _ = VTSessionSetProperty(
                encoder.session,
                kVTCompressionPropertyKey_MaxKeyFrameInterval,
                gop_num.as_ptr(),
            );
        }

        encoder.apply_bitrate(bitrate);

        // SAFETY: `encoder.session` is a live `VTCompressionSessionRef`.
        let prep_status = unsafe { VTCompressionSessionPrepareToEncodeFrames(encoder.session) };
        if prep_status != 0 {
            return Err(format!(
                "VTCompressionSessionPrepareToEncodeFrames failed (OSStatus {prep_status})"
            ));
        }

        Ok(encoder)
    }

    /// Configured picture width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Configured picture height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Dynamically updates the target encoding bitrate (in bits per second)
    /// without restarting the session or forcing a keyframe.
    pub fn set_bitrate(&mut self, bitrate: u32) -> bool {
        let bitrate = bitrate.max(1);
        let ok = self.apply_bitrate(bitrate);
        if ok {
            self.bitrate = bitrate;
        }
        ok
    }

    fn apply_bitrate(&self, bitrate: u32) -> bool {
        let Ok(avg_num) = cf_number_i32(i32::try_from(bitrate).unwrap_or(i32::MAX)) else {
            return false;
        };
        // SAFETY: `self.session` and `avg_num` are valid CF objects.
        let avg_status = unsafe {
            VTSessionSetProperty(
                self.session,
                kVTCompressionPropertyKey_AverageBitRate,
                avg_num.as_ptr(),
            )
        };

        avg_status == 0
    }

    /// Encodes one tightly packed planar I420 frame (`y` = `w*h`, `u` = `w/2*h/2`,
    /// `v` = `w/2*h/2`) synchronously into an H.264 Annex-B byte stream.
    ///
    /// On keyframes, SPS and PPS NAL units are automatically prepended before
    /// the IDR slice using 4-byte `00 00 00 01` start codes.
    pub fn encode_i420(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        force_keyframe: bool,
    ) -> Result<Vec<u8>, String> {
        let w = self.width as usize;
        self.encode_i420_strided(y, u, v, (w, w / 2, w / 2), force_keyframe)
    }

    /// Encodes one strided planar I420 frame synchronously into an H.264 Annex-B
    /// byte stream.
    pub fn encode_i420_strided(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        strides: (usize, usize, usize),
        force_keyframe: bool,
    ) -> Result<Vec<u8>, String> {
        let w = self.width as usize;
        let h = self.height as usize;
        let uv_w = w / 2;
        let uv_h = h / 2;
        let (y_stride, u_stride, v_stride) = strides;

        if y_stride < w || u_stride < uv_w || v_stride < uv_w {
            return Err("I420 plane stride is smaller than plane width".to_owned());
        }
        let need_y = (h - 1)
            .checked_mul(y_stride)
            .and_then(|n| n.checked_add(w))
            .ok_or_else(|| "Y plane size overflow".to_owned())?;
        let need_u = (uv_h - 1)
            .checked_mul(u_stride)
            .and_then(|n| n.checked_add(uv_w))
            .ok_or_else(|| "U plane size overflow".to_owned())?;
        let need_v = (uv_h - 1)
            .checked_mul(v_stride)
            .and_then(|n| n.checked_add(uv_w))
            .ok_or_else(|| "V plane size overflow".to_owned())?;
        if y.len() < need_y || u.len() < need_u || v.len() < need_v {
            return Err("I420 plane buffer is smaller than frame dimensions".to_owned());
        }

        let pixel_buf = create_i420_pixel_buffer(w, h, y, u, v, strides)?;

        let frame_props = if force_keyframe {
            // SAFETY: Key and value are valid CoreFoundation globals.
            Some(unsafe {
                cf_dictionary(&[kVTEncodeFrameOptionKey_ForceKeyFrame], &[kCFBooleanTrue])
            }?)
        } else {
            None
        };

        {
            // SAFETY: `self.sink` is alive for the entire lifetime of `self`.
            let sink = unsafe { self.sink.as_ref() };
            let mut guard = sink.state.lock().unwrap_or_else(|p| p.into_inner());
            guard.output = None;
            guard.last_error = None;
        }

        let timescale = i32::try_from(self.fps).unwrap_or(30);
        let pts = CMTime::make(self.frame_index, timescale);
        let duration = CMTime::make(1, timescale);
        self.frame_index = self.frame_index.wrapping_add(1);

        let props_ptr = frame_props.as_ref().map_or(ptr::null(), CfRef::as_ptr);
        // SAFETY: `self.session`, `pixel_buf`, and optional `props_ptr` are valid.
        let encode_status = unsafe {
            VTCompressionSessionEncodeFrame(
                self.session,
                pixel_buf.as_ptr(),
                pts,
                duration,
                props_ptr,
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        if encode_status != 0 {
            return Err(format!(
                "VTCompressionSessionEncodeFrame failed (OSStatus {encode_status})"
            ));
        }

        // Complete up through `pts` (not `CMTime::INVALID`, which resets
        // VideoToolbox's rate-control state between frames).
        // SAFETY: `self.session` is a live `VTCompressionSessionRef`.
        let complete_status = unsafe { VTCompressionSessionCompleteFrames(self.session, pts) };
        if complete_status != 0 {
            return Err(format!(
                "VTCompressionSessionCompleteFrames failed (OSStatus {complete_status})"
            ));
        }

        // SAFETY: `self.sink` is alive for the entire lifetime of `self`.
        let sink = unsafe { self.sink.as_ref() };
        let mut guard = sink.state.lock().unwrap_or_else(|p| p.into_inner());
        let error = guard.last_error.take();
        let output = guard.output.take();
        drop(guard);

        if let Some(cb_status) = error {
            return Err(format!(
                "VideoToolbox encode callback error (OSStatus {cb_status})"
            ));
        }
        output.ok_or_else(|| "VideoToolbox encoder produced no output frame".to_owned())
    }
}

impl Drop for HwEncoder {
    fn drop(&mut self) {
        // SAFETY: Complete and invalidate the session and release its handle
        // before freeing `self.sink`, ensuring no callback can fire afterward.
        unsafe {
            let _ = VTCompressionSessionCompleteFrames(self.session, CMTime::INVALID);
            VTCompressionSessionInvalidate(self.session);
            CFRelease(self.session.cast_const());
            drop(Box::from_raw(self.sink.as_ptr()));
        }
    }
}

/// Allocates a planar `kCVPixelFormatType_420YpCbCr8Planar` pixel buffer and
/// copies the Y, U, and V planes row-by-row.
fn create_i420_pixel_buffer(
    width: usize,
    height: usize,
    y: &[u8],
    u: &[u8],
    v: &[u8],
    strides: (usize, usize, usize),
) -> Result<OwnedPixelBuffer, String> {
    let mut pb: CVPixelBufferRef = ptr::null_mut();
    // SAFETY: Standard CoreVideo pixel buffer allocation.
    let status = unsafe {
        CVPixelBufferCreate(
            ptr::null(),
            width,
            height,
            K_CV_PIXEL_FORMAT_TYPE_420_YPCBCR8_PLANAR,
            ptr::null(),
            &raw mut pb,
        )
    };
    if status != 0 || pb.is_null() {
        return Err(format!("CVPixelBufferCreate failed (CVReturn {status})"));
    }
    let owned = NonNull::new(pb)
        .map(OwnedPixelBuffer)
        .ok_or_else(|| "CVPixelBufferCreate returned null".to_owned())?;

    // SAFETY: `owned` holds a valid non-null `CVPixelBufferRef`.
    let _lock = unsafe { PixelBufferLock::lock(owned.as_ptr(), 0) }
        .map_err(|err| format!("CVPixelBufferLockBaseAddress failed (CVReturn {err})"))?;

    let (y_stride, u_stride, v_stride) = strides;
    copy_plane(owned.as_ptr(), 0, y, width, height, y_stride)?;
    copy_plane(owned.as_ptr(), 1, u, width / 2, height / 2, u_stride)?;
    copy_plane(owned.as_ptr(), 2, v, width / 2, height / 2, v_stride)?;

    Ok(owned)
}

fn copy_plane(
    pb: CVPixelBufferRef,
    plane_index: usize,
    src: &[u8],
    plane_width: usize,
    plane_height: usize,
    src_stride: usize,
) -> Result<(), String> {
    // SAFETY: `pb` is locked for writing and is a 3-plane planar pixel buffer.
    let (dst_base, dst_stride, dst_height) = unsafe {
        (
            CVPixelBufferGetBaseAddressOfPlane(pb, plane_index),
            CVPixelBufferGetBytesPerRowOfPlane(pb, plane_index),
            CVPixelBufferGetHeightOfPlane(pb, plane_index),
        )
    };
    if dst_base.is_null() || dst_stride < plane_width || dst_height < plane_height {
        return Err(format!("invalid CVPixelBuffer plane {plane_index} layout"));
    }
    for row in 0..plane_height {
        let src_row = &src[row * src_stride..row * src_stride + plane_width];
        // SAFETY: `dst_base` has at least `dst_height * dst_stride` writable bytes.
        let dst_row = unsafe {
            slice::from_raw_parts_mut(dst_base.cast::<u8>().add(row * dst_stride), plane_width)
        };
        dst_row.copy_from_slice(src_row);
    }
    Ok(())
}

/// VideoToolbox compression output callback converting AVCC samples into an
/// Annex-B byte stream (with SPS and PPS prepended on keyframes).
unsafe extern "C" fn compression_output_callback(
    output_callback_ref_con: *mut c_void,
    _source_frame_ref_con: *mut c_void,
    status: OSStatus,
    _info_flags: VTEncodeInfoFlags,
    sample_buffer: CMSampleBufferRef,
) {
    if output_callback_ref_con.is_null() {
        return;
    }
    // SAFETY: `output_callback_ref_con` is the `EncoderSink` owned by `HwEncoder`,
    // which invalidates the session before freeing it.
    let sink = unsafe { &*output_callback_ref_con.cast::<EncoderSink>() };

    if status != 0 || sample_buffer.is_null() {
        let mut guard = sink.state.lock().unwrap_or_else(|p| p.into_inner());
        guard.last_error = Some(if status != 0 { status } else { -1 });
        return;
    }

    // Absence of `kCMSampleAttachmentKey_NotSync` (or false) means sync/keyframe.
    let mut is_keyframe = true;
    // SAFETY: `sample_buffer` is a valid non-null `CMSampleBufferRef`.
    let attachments = unsafe { CMSampleBufferGetSampleAttachmentsArray(sample_buffer, 0) };
    if !attachments.is_null() && unsafe { CFArrayGetCount(attachments) } > 0 {
        // SAFETY: Index 0 is within bounds of `attachments`.
        let dict = unsafe { CFArrayGetValueAtIndex(attachments, 0) };
        if !dict.is_null() {
            let mut not_sync_val: *const c_void = ptr::null();
            // SAFETY: `dict` is a CFDictionaryRef from the sample attachments array.
            let present = unsafe {
                CFDictionaryGetValueIfPresent(
                    dict,
                    kCMSampleAttachmentKey_NotSync,
                    &raw mut not_sync_val,
                )
            };
            if present != 0 && not_sync_val == unsafe { kCFBooleanTrue } {
                is_keyframe = false;
            }
        }
    }

    let mut annex_b = Vec::new();
    let mut nal_header_len: usize = 4;

    // SAFETY: `sample_buffer` is valid for the duration of this callback.
    let fmt_desc = unsafe { CMSampleBufferGetFormatDescription(sample_buffer) };
    if !fmt_desc.is_null() {
        let mut param_count: usize = 0;
        let mut raw_header_len: c_int = 4;
        // SAFETY: Querying parameter set count and NAL header length with null out pointers.
        let desc_status = unsafe {
            CMVideoFormatDescriptionGetH264ParameterSetAtIndex(
                fmt_desc,
                0,
                ptr::null_mut(),
                ptr::null_mut(),
                &raw mut param_count,
                &raw mut raw_header_len,
            )
        };
        if desc_status == 0 {
            if matches!(raw_header_len, 1 | 2 | 4) {
                nal_header_len = raw_header_len as usize;
            }
            if is_keyframe {
                for idx in 0..param_count {
                    let mut ps_ptr: *const u8 = ptr::null();
                    let mut ps_size: usize = 0;
                    // SAFETY: `idx < param_count` on a valid H.264 format description.
                    let ps_status = unsafe {
                        CMVideoFormatDescriptionGetH264ParameterSetAtIndex(
                            fmt_desc,
                            idx,
                            &raw mut ps_ptr,
                            &raw mut ps_size,
                            ptr::null_mut(),
                            ptr::null_mut(),
                        )
                    };
                    if ps_status == 0 && !ps_ptr.is_null() && ps_size > 0 {
                        // SAFETY: `ps_ptr` points to `ps_size` valid bytes inside `fmt_desc`.
                        let ps = unsafe { slice::from_raw_parts(ps_ptr, ps_size) };
                        annex_b.extend_from_slice(&[0, 0, 0, 1]);
                        annex_b.extend_from_slice(ps);
                    }
                }
            }
        }
    }

    // SAFETY: `sample_buffer` is valid for the duration of this callback.
    let block_buf = unsafe { CMSampleBufferGetDataBuffer(sample_buffer) };
    if block_buf.is_null() {
        let mut guard = sink.state.lock().unwrap_or_else(|p| p.into_inner());
        guard.last_error = Some(-1);
        return;
    }

    // SAFETY: `block_buf` is a valid non-null `CMBlockBufferRef`.
    let total_len = unsafe { CMBlockBufferGetDataLength(block_buf) };
    if total_len > 0 {
        let mut avcc = vec![0u8; total_len];
        // SAFETY: `avcc` has `total_len` writable bytes.
        let copy_status = unsafe {
            CMBlockBufferCopyDataBytes(block_buf, 0, total_len, avcc.as_mut_ptr().cast::<c_void>())
        };
        if copy_status != 0 {
            let mut guard = sink.state.lock().unwrap_or_else(|p| p.into_inner());
            guard.last_error = Some(copy_status);
            return;
        }
        append_length_prefixed_as_annex_b(&mut annex_b, &avcc, nal_header_len);
    }

    let mut guard = sink.state.lock().unwrap_or_else(|p| p.into_inner());
    guard.output = Some(annex_b);
}

// ---------------------------------------------------------------------------
// Bitstream helpers (Annex-B <-> length-prefixed AVCC/HVCC)
// ---------------------------------------------------------------------------

/// Strips a single leading 3-byte (`00 00 01`) or 4-byte (`00 00 00 01`)
/// Annex-B start code if present.
fn strip_start_code(nal: &[u8]) -> &[u8] {
    if let Some(rest) = nal.strip_prefix(&[0, 0, 0, 1]) {
        rest
    } else if let Some(rest) = nal.strip_prefix(&[0, 0, 1]) {
        rest
    } else {
        nal
    }
}

/// Splits an Annex-B byte stream into individual NAL unit payloads without
/// start codes, supporting both 3-byte (`00 00 01`) and 4-byte (`00 00 00 01`)
/// start codes.
fn split_annex_b(data: &[u8]) -> Vec<&[u8]> {
    let mut nalus = Vec::new();
    let mut i = 0;
    let mut nal_start: Option<usize> = None;

    while i < data.len() {
        let start_code_len = if i + 4 <= data.len() && data[i..i + 4] == [0, 0, 0, 1] {
            4
        } else if i + 3 <= data.len() && data[i..i + 3] == [0, 0, 1] {
            3
        } else {
            0
        };

        if start_code_len > 0 {
            if let Some(start) = nal_start
                && start < i
            {
                nalus.push(&data[start..i]);
            }
            i += start_code_len;
            nal_start = Some(i);
        } else {
            i += 1;
        }
    }

    if let Some(start) = nal_start
        && start < data.len()
    {
        nalus.push(&data[start..]);
    }
    nalus
}

/// Validates a length-prefixed AVCC/HVCC sample and normalizes 1-byte or 2-byte
/// length prefixes to 4-byte big-endian prefixes required by our format
/// description.
fn normalize_length_prefixed(sample: &[u8], length_size: usize) -> Result<Cow<'_, [u8]>, String> {
    if sample.is_empty() {
        return Err("empty video sample".to_owned());
    }
    if !matches!(length_size, 1 | 2 | 4) {
        return Err(format!("unsupported NAL length size: {length_size}"));
    }

    if length_size == 4 {
        let mut rest = sample;
        let mut count = 0usize;
        while !rest.is_empty() {
            if rest.len() < 4 {
                return Err("truncated 4-byte NAL length prefix".to_owned());
            }
            let len = u32::from_be_bytes([rest[0], rest[1], rest[2], rest[3]]) as usize;
            rest = &rest[4..];
            if len == 0 || len > rest.len() {
                return Err("malformed NAL length prefix in video sample".to_owned());
            }
            rest = &rest[len..];
            count += 1;
        }
        if count == 0 {
            return Err("video sample contains no NAL units".to_owned());
        }
        return Ok(Cow::Borrowed(sample));
    }

    let mut out = Vec::with_capacity(sample.len() + 16);
    let mut rest = sample;
    while !rest.is_empty() {
        if rest.len() < length_size {
            return Err("truncated NAL length prefix".to_owned());
        }
        let len = match length_size {
            1 => usize::from(rest[0]),
            2 => usize::from(u16::from_be_bytes([rest[0], rest[1]])),
            _ => unreachable!(),
        };
        rest = &rest[length_size..];
        if len == 0 || len > rest.len() {
            return Err("malformed NAL length prefix in video sample".to_owned());
        }
        out.extend_from_slice(&(len as u32).to_be_bytes());
        out.extend_from_slice(&rest[..len]);
        rest = &rest[len..];
    }
    if out.is_empty() {
        return Err("video sample contains no NAL units".to_owned());
    }
    Ok(Cow::Owned(out))
}

/// Converts a length-prefixed AVCC/HVCC buffer into 4-byte Annex-B start codes.
fn append_length_prefixed_as_annex_b(out: &mut Vec<u8>, avcc: &[u8], length_size: usize) {
    if !matches!(length_size, 1 | 2 | 4) {
        return;
    }
    let mut rest = avcc;
    while rest.len() >= length_size {
        let len = match length_size {
            1 => usize::from(rest[0]),
            2 => usize::from(u16::from_be_bytes([rest[0], rest[1]])),
            4 => u32::from_be_bytes([rest[0], rest[1], rest[2], rest[3]]) as usize,
            _ => unreachable!(),
        };
        rest = &rest[length_size..];
        if len == 0 || len > rest.len() {
            break;
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&rest[..len]);
        rest = &rest[len..];
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

/// One VideoToolbox-encoded HEVC keyframe plus its parameter sets, used by
/// macOS unit tests to construct genuine `hvc1` MP4 fixtures in memory.
#[cfg(test)]
pub(crate) struct HevcTestKeyframe {
    pub vps: Vec<u8>,
    pub sps: Vec<u8>,
    pub pps: Vec<u8>,
    pub sample: Vec<u8>,
}

/// Encodes a synthetic red/green/blue vertical color-bar frame to HEVC (`hvc1`)
/// with Apple VideoToolbox for end-to-end thumbnail/poster unit tests.
#[cfg(test)]
pub(crate) fn encode_hevc_test_keyframe(
    width: u32,
    height: u32,
) -> Result<HevcTestKeyframe, String> {
    const K_CM_VIDEO_CODEC_TYPE_HEVC: OSType = u32::from_be_bytes(*b"hvc1");

    struct HevcSink {
        result: Mutex<Option<Result<HevcTestKeyframe, String>>>,
    }

    unsafe extern "C" fn hevc_callback(
        ref_con: *mut c_void,
        _source_frame_ref_con: *mut c_void,
        status: OSStatus,
        _info_flags: VTEncodeInfoFlags,
        sample_buffer: CMSampleBufferRef,
    ) {
        if ref_con.is_null() {
            return;
        }
        // SAFETY: `ref_con` is our live `HevcSink` until session invalidation.
        let sink = unsafe { &*ref_con.cast::<HevcSink>() };
        if status != 0 || sample_buffer.is_null() {
            let mut guard = sink.result.lock().unwrap_or_else(|p| p.into_inner());
            *guard = Some(Err(format!("HEVC encode callback failed ({status})")));
            return;
        }
        // SAFETY: Valid `CMSampleBufferRef` delivered by VideoToolbox.
        let format_desc = unsafe { CMSampleBufferGetFormatDescription(sample_buffer) };
        let data_buf = unsafe { CMSampleBufferGetDataBuffer(sample_buffer) };
        if format_desc.is_null() || data_buf.is_null() {
            return;
        }
        let mut count: usize = 0;
        let count_status = unsafe {
            CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
                format_desc,
                0,
                ptr::null_mut(),
                ptr::null_mut(),
                &raw mut count,
                ptr::null_mut(),
            )
        };
        if count_status != 0 || count < 3 {
            return;
        }
        let mut vps = None;
        let mut sps = None;
        let mut pps = None;
        for idx in 0..count {
            let mut ptr_out: *const u8 = ptr::null();
            let mut size_out: usize = 0;
            let ps_status = unsafe {
                CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
                    format_desc,
                    idx,
                    &raw mut ptr_out,
                    &raw mut size_out,
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            };
            if ps_status == 0 && !ptr_out.is_null() && size_out > 0 {
                // SAFETY: CoreMedia returns a valid byte slice of `size_out`.
                let slice = unsafe { slice::from_raw_parts(ptr_out, size_out) };
                match (slice[0] >> 1) & 0x3F {
                    32 if vps.is_none() => vps = Some(slice.to_vec()),
                    33 if sps.is_none() => sps = Some(slice.to_vec()),
                    34 if pps.is_none() => pps = Some(slice.to_vec()),
                    _ => {}
                }
            }
        }
        let data_len = unsafe { CMBlockBufferGetDataLength(data_buf) };
        let mut sample = vec![0u8; data_len];
        let copy_status = unsafe {
            CMBlockBufferCopyDataBytes(data_buf, 0, data_len, sample.as_mut_ptr().cast::<c_void>())
        };
        if copy_status != 0 {
            return;
        }
        if let (Some(vps), Some(sps), Some(pps)) = (vps, sps, pps) {
            let mut guard = sink.result.lock().unwrap_or_else(|p| p.into_inner());
            *guard = Some(Ok(HevcTestKeyframe {
                vps,
                sps,
                pps,
                sample,
            }));
        }
    }

    let w = width as usize;
    let h = height as usize;
    let mut y = vec![0u8; w * h];
    let mut u = vec![128u8; (w / 2) * (h / 2)];
    let mut v = vec![128u8; (w / 2) * (h / 2)];
    // Left third red, middle green, right blue (BT.601 YUV).
    for row in 0..h {
        for col in 0..w {
            let (ly, lu, lv) = if col < w / 3 {
                (82u8, 90u8, 240u8)
            } else if col < (2 * w) / 3 {
                (145u8, 54u8, 34u8)
            } else {
                (41u8, 240u8, 110u8)
            };
            y[row * w + col] = ly;
            if row % 2 == 0 && col % 2 == 0 {
                let idx = (row / 2) * (w / 2) + (col / 2);
                u[idx] = lu;
                v[idx] = lv;
            }
        }
    }
    let pixel_buf = create_i420_pixel_buffer(w, h, &y, &u, &v, (w, w / 2, w / 2))?;

    let sink_raw = Box::into_raw(Box::new(HevcSink {
        result: Mutex::new(None),
    }));
    let mut session: VTCompressionSessionRef = ptr::null_mut();
    let status = unsafe {
        VTCompressionSessionCreate(
            ptr::null(),
            width as i32,
            height as i32,
            K_CM_VIDEO_CODEC_TYPE_HEVC,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            Some(hevc_callback),
            sink_raw.cast::<c_void>(),
            &raw mut session,
        )
    };
    if status != 0 || session.is_null() {
        unsafe { drop(Box::from_raw(sink_raw)) };
        return Err(format!(
            "VTCompressionSessionCreate(HEVC) failed ({status})"
        ));
    }

    let _ = unsafe {
        VTSessionSetProperty(
            session,
            kVTCompressionPropertyKey_AllowFrameReordering,
            kCFBooleanFalse,
        )
    };
    let _ = unsafe { VTCompressionSessionPrepareToEncodeFrames(session) };

    let pts = CMTime::make(0, 30);
    let dur = CMTime::make(1, 30);
    let enc_status = unsafe {
        VTCompressionSessionEncodeFrame(
            session,
            pixel_buf.as_ptr(),
            pts,
            dur,
            ptr::null(),
            ptr::null_mut(),
            ptr::null_mut(),
        )
    };
    let _ = unsafe { VTCompressionSessionCompleteFrames(session, CMTime::INVALID) };
    unsafe {
        VTCompressionSessionInvalidate(session);
        CFRelease(session.cast_const());
    }
    // SAFETY: Session is invalidated and released; no further callbacks can fire.
    let sink = unsafe { Box::from_raw(sink_raw) };
    if enc_status != 0 {
        return Err(format!(
            "VTCompressionSessionEncodeFrame(HEVC) failed ({enc_status})"
        ));
    }
    sink.result
        .into_inner()
        .unwrap_or_else(|p| p.into_inner())
        .ok_or_else(|| "HEVC encoder produced no keyframe".to_owned())?
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Generates a synthetic I420 frame with three vertical BT.601 limited-range
    /// color bars: red (left), green (middle), blue (right).
    fn color_bars_i420(width: usize, height: usize, shift: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        // Limited-range BT.601 (Y, U, V) for pure red, green, and blue.
        const RED: (u8, u8, u8) = (81, 90, 240);
        const GREEN: (u8, u8, u8) = (145, 54, 34);
        const BLUE: (u8, u8, u8) = (41, 240, 110);

        let bar = |x: usize| {
            let sx = (x + shift) % width;
            if sx < width / 3 {
                RED
            } else if sx < (width * 2) / 3 {
                GREEN
            } else {
                BLUE
            }
        };

        let mut y = vec![0u8; width * height];
        for row in 0..height {
            for col in 0..width {
                y[row * width + col] = bar(col).0;
            }
        }

        let uv_w = width / 2;
        let uv_h = height / 2;
        let mut u = vec![0u8; uv_w * uv_h];
        let mut v = vec![0u8; uv_w * uv_h];
        for row in 0..uv_h {
            for col in 0..uv_w {
                let (_, cb, cr) = bar(col * 2);
                u[row * uv_w + col] = cb;
                v[row * uv_w + col] = cr;
            }
        }
        (y, u, v)
    }

    fn pixel_at(frame: &DecodedFrame, x: u32, y: u32) -> [u8; 4] {
        let idx = ((y * frame.width + x) * 4) as usize;
        [
            frame.rgba[idx],
            frame.rgba[idx + 1],
            frame.rgba[idx + 2],
            frame.rgba[idx + 3],
        ]
    }

    #[test]
    fn round_trip_encode_and_decode_color_bars() {
        let width = 320u32;
        let height = 180u32;
        let (y, u, v) = color_bars_i420(width as usize, height as usize, 0);

        let mut encoder =
            HwEncoder::new(width, height, 25, 400_000).expect("HwEncoder::new should succeed");
        let annex_b = encoder
            .encode_i420(&y, &u, &v, true)
            .expect("keyframe encode should succeed");

        let nalus = split_annex_b(&annex_b);
        let nal_types: Vec<u8> = nalus.iter().map(|n| n[0] & 0x1F).collect();
        assert!(
            nal_types.contains(&7),
            "expected SPS (NAL 7) in keyframe, got {nal_types:?}"
        );
        assert!(
            nal_types.contains(&8),
            "expected PPS (NAL 8) in keyframe, got {nal_types:?}"
        );
        assert!(
            nal_types.contains(&5),
            "expected IDR slice (NAL 5) in keyframe, got {nal_types:?}"
        );

        let mut decoder = HwDecoder::new_annex_b();
        let frame = decoder
            .decode(&annex_b)
            .expect("Annex-B decode should succeed")
            .expect("keyframe should yield a decoded frame");

        assert_eq!(frame.width, width);
        assert_eq!(frame.height, height);
        assert_eq!(frame.rgba.len(), (width * height * 4) as usize);

        // Sample well inside each vertical color bar to avoid compression edge ringing.
        let red = pixel_at(&frame, width / 6, height / 2);
        let green = pixel_at(&frame, width / 2, height / 2);
        let blue = pixel_at(&frame, (width * 5) / 6, height / 2);

        assert!(
            red[0] > 180 && red[1] < 80 && red[2] < 80 && red[3] == 255,
            "left bar should be red, got {red:?}"
        );
        assert!(
            green[1] > 180 && green[0] < 80 && green[2] < 80 && green[3] == 255,
            "middle bar should be green, got {green:?}"
        );
        assert!(
            blue[2] > 180 && blue[0] < 80 && blue[1] < 80 && blue[3] == 255,
            "right bar should be blue, got {blue:?}"
        );

        let rotated = frame
            .clone()
            .to_color_image(1, 0)
            .expect("rotation should succeed");
        assert_eq!(rotated.resolution(), [height as usize, width as usize]);

        let scaled = frame
            .to_color_image(0, 160)
            .expect("scaling should succeed");
        assert_eq!(scaled.resolution(), [160, 90]);
    }

    #[test]
    fn dynamic_bitrate_change_and_p_frame_encode() {
        let width = 320u32;
        let height = 180u32;
        let (y0, u0, v0) = color_bars_i420(width as usize, height as usize, 0);
        let (y1, u1, v1) = color_bars_i420(width as usize, height as usize, 24);

        let mut encoder =
            HwEncoder::new(width, height, 25, 500_000).expect("HwEncoder::new should succeed");
        let idr = encoder
            .encode_i420(&y0, &u0, &v0, true)
            .expect("initial keyframe should encode");

        assert!(
            encoder.set_bitrate(250_000),
            "dynamic set_bitrate should succeed"
        );

        let delta = encoder
            .encode_i420(&y1, &u1, &v1, false)
            .expect("subsequent P-frame should encode cleanly");
        assert!(!delta.is_empty(), "P-frame output should be non-empty");
        let delta_types: Vec<u8> = split_annex_b(&delta).iter().map(|n| n[0] & 0x1F).collect();
        assert!(
            delta_types.iter().any(|&t| matches!(t, 1..=5)),
            "P-frame should contain a coded slice NAL, got {delta_types:?}"
        );

        let mut decoder = AnnexBHwDecoder::new();
        let f0 = decoder
            .decode(&idr)
            .expect("IDR decode should succeed")
            .expect("IDR should produce frame");
        let f1 = decoder
            .decode(&delta)
            .expect("P-frame decode should succeed")
            .expect("P-frame should produce frame");
        assert_eq!((f0.width, f0.height), (width, height));
        assert_eq!((f1.width, f1.height), (width, height));
    }

    #[test]
    fn mp4_avcc_decode_and_presentation_order_reorder() {
        let width = 320u32;
        let height = 180u32;
        let mut encoder =
            HwEncoder::new(width, height, 25, 400_000).expect("HwEncoder::new should succeed");

        let mut sps = None;
        let mut pps = None;
        let mut avcc_samples = Vec::new();
        for step in 0..4usize {
            let (y, u, v) = color_bars_i420(width as usize, height as usize, step * 16);
            let annex_b = encoder
                .encode_i420(&y, &u, &v, step == 0)
                .expect("encode should succeed");
            let mut sample = Vec::new();
            for nal in split_annex_b(&annex_b) {
                match nal[0] & 0x1F {
                    7 => sps = Some(nal.to_vec()),
                    8 => pps = Some(nal.to_vec()),
                    1..=5 => {
                        sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                        sample.extend_from_slice(nal);
                    }
                    _ => {}
                }
            }
            assert!(!sample.is_empty());
            avcc_samples.push(sample);
        }

        let mut decoder = HwDecoder::new(Codec::H264 {
            sps: sps.expect("SPS present"),
            pps: pps.expect("PPS present"),
        })
        .expect("HwDecoder::new should succeed")
        .with_reorder_depth(2);

        // Feed frames with out-of-order presentation timestamps to exercise reordering.
        let feed_pts = [0_i64, 120_000, 40_000, 80_000];
        let mut emitted = Vec::new();
        for (sample, pts) in avcc_samples.iter().zip(feed_pts) {
            if let Some((out_pts, frame)) = decoder
                .decode_avcc_sample(sample, pts)
                .expect("AVCC decode should succeed")
            {
                assert_eq!((frame.width, frame.height), (width, height));
                emitted.push(out_pts);
            }
        }
        for (out_pts, frame) in decoder.flush() {
            assert_eq!((frame.width, frame.height), (width, height));
            emitted.push(out_pts);
        }

        assert_eq!(emitted, vec![0, 40_000, 80_000, 120_000]);
    }

    #[test]
    fn malformed_and_empty_inputs_are_safe() {
        assert!(
            HwDecoder::new(Codec::H264 {
                sps: Vec::new(),
                pps: Vec::new(),
            })
            .is_err()
        );
        assert!(
            HwDecoder::new(Codec::Hevc {
                vps: Vec::new(),
                sps: vec![1, 2],
                pps: vec![3, 4],
            })
            .is_err()
        );
        assert!(HwEncoder::new(0, 180, 25, 400_000).is_err());
        assert!(HwEncoder::new(321, 180, 25, 400_000).is_err());

        let mut encoder = HwEncoder::new(320, 180, 25, 400_000).expect("valid encoder");
        assert!(encoder.encode_i420(&[], &[], &[], true).is_err());

        let mut annex_b = AnnexBHwDecoder::new();
        assert!(annex_b.decode(&[]).expect("empty is Ok(None)").is_none());
        assert!(
            annex_b
                .decode(&[0xDE, 0xAD, 0xBE, 0xEF])
                .expect("no start codes is Ok(None)")
                .is_none()
        );
        // Truncated slice without SPS/PPS returns Ok(None) safely.
        assert!(
            annex_b
                .decode(&[0, 0, 0, 1, 0x65, 0xFF, 0x00])
                .expect("slice before SPS/PPS is Ok(None)")
                .is_none()
        );

        // Corrupt SPS/PPS fails gracefully without panicking.
        let corrupt = [0, 0, 0, 1, 0x67, 0x00, 0, 0, 0, 1, 0x68, 0x00];
        let _ = annex_b.decode(&corrupt);

        // Length-prefix normalization rejects empty, truncated, and overflowing samples.
        assert!(normalize_length_prefixed(&[], 4).is_err());
        assert!(normalize_length_prefixed(&[0, 0, 1], 4).is_err());
        assert!(normalize_length_prefixed(&[0, 0, 0, 99, 1, 2], 4).is_err());
        assert!(normalize_length_prefixed(&[0, 0, 0, 0], 4).is_err());
        assert!(normalize_length_prefixed(&[1, 2], 3).is_err());

        // 1-byte and 2-byte length prefixes normalize cleanly to 4-byte prefixes.
        let one_byte = [2, 0xAA, 0xBB, 1, 0xCC];
        assert_eq!(
            normalize_length_prefixed(&one_byte, 1)
                .expect("1-byte prefix")
                .as_ref(),
            &[0, 0, 0, 2, 0xAA, 0xBB, 0, 0, 0, 1, 0xCC]
        );
        let two_byte = [0, 2, 0x11, 0x22];
        assert_eq!(
            normalize_length_prefixed(&two_byte, 2)
                .expect("2-byte prefix")
                .as_ref(),
            &[0, 0, 0, 2, 0x11, 0x22]
        );
    }

    #[test]
    fn decoded_frame_rotations_and_bounds() {
        // 2x1 frame: left pixel red, right pixel blue.
        let frame = DecodedFrame {
            width: 2,
            height: 1,
            rgba: vec![255, 0, 0, 255, 0, 0, 255, 255],
        };

        let r0 = frame.clone().to_color_image(0, 0).expect("0 deg");
        assert_eq!(r0.resolution(), [2, 1]);
        assert_eq!(r0.pixels()[0], Color32::from_rgb(255, 0, 0));
        assert_eq!(r0.pixels()[1], Color32::from_rgb(0, 0, 255));

        let r1 = frame.clone().to_color_image(1, 0).expect("90 deg CW");
        assert_eq!(r1.resolution(), [1, 2]);
        assert_eq!(r1.pixels()[0], Color32::from_rgb(255, 0, 0));
        assert_eq!(r1.pixels()[1], Color32::from_rgb(0, 0, 255));

        let r2 = frame.clone().to_color_image(2, 0).expect("180 deg");
        assert_eq!(r2.resolution(), [2, 1]);
        assert_eq!(r2.pixels()[0], Color32::from_rgb(0, 0, 255));
        assert_eq!(r2.pixels()[1], Color32::from_rgb(255, 0, 0));

        let r3 = frame.clone().to_color_image(3, 0).expect("270 deg CW");
        assert_eq!(r3.resolution(), [1, 2]);
        assert_eq!(r3.pixels()[0], Color32::from_rgb(0, 0, 255));
        assert_eq!(r3.pixels()[1], Color32::from_rgb(255, 0, 0));

        let invalid = DecodedFrame {
            width: 4,
            height: 4,
            rgba: vec![0; 4],
        };
        assert!(invalid.to_color_image(0, 0).is_none());
    }
}
