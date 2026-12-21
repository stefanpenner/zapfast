//! macOS HDR (Extended Dynamic Range) photo rendering pipeline.
//!
//! Queries live `NSScreen` EDR headroom (`maximumExtendedDynamicRangeColorComponentValue`),
//! enables `wantsExtendedDynamicRangeOpenGLSurface` on the host `NSView`, and renders
//! HDR photos decoded via [`crate::macos_photo::decode_linear_hdr`] (`RGBA16F` in
//! Extended Linear sRGB) through a linear-mipmapped `GL_RGBA16F` `egui_glow::CallbackFn`
//! running SpaceTime's headroom-aware `photo_output` shader.
//!
//! ## Swapchain constraint under `--locked`
//! `glutin 0.32` supports `NSOpenGLPFAColorFloat`, but locked `eframe`
//! (`crmne/egui@b6bb69b`) constructs `ConfigTemplateBuilder::new()` without
//! `.with_float_pixels(true)` and exposes no option for it. At runtime this
//! module probes `GL_FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE`:
//! - When the bound framebuffer is floating-point (`GL_FLOAT`) and EDR headroom
//!   exceeds `1.05`, the shader outputs uncapped Extended Linear values rolled
//!   smoothly into `[0, edr_max]` using SpaceTime's `photo_output` Display-P3
//!   highlight knee (`knee = 1.0 + 0.9 * (h - 1.0)`).
//! - When the bound framebuffer is 8-bit integer (`RGBA8`, as on locked
//!   `eframe`), the shader still runs full linear-light hardware mipmapping on
//!   the `GL_RGBA16F` HDR gain-map texture and applies SpaceTime's smooth
//!   highlight shoulder + gamut protection + exact sRGB OETF + 2D IGN dithering,
//!   avoiding dark downscale fringes and highlight clipping while remaining
//!   automatically ready for true >1.0 EDR pass-through whenever `eframe`
//!   enables float surfaces.

use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};

/// Clamps raw `NSScreen` EDR headroom values to a safe finite range `[1.0, 16.0]`.
pub fn clamp_edr_headroom(raw: f64) -> f32 {
    if !raw.is_finite() || raw < 1.0 {
        1.0
    } else if raw > 16.0 {
        16.0
    } else {
        raw as f32
    }
}

/// Cached live EDR headroom (`f32::to_bits`) for the active window's screen.
static LIVE_EDR_HEADROOM: AtomicU32 = AtomicU32::new(1.0_f32.to_bits());
/// Cached potential EDR headroom (`f32::to_bits`) for the active window's screen.
static POTENTIAL_EDR_HEADROOM: AtomicU32 = AtomicU32::new(1.0_f32.to_bits());

/// Returns the most recently sampled live display EDR headroom (`>= 1.0`).
pub fn current_edr_headroom() -> f32 {
    f32::from_bits(LIVE_EDR_HEADROOM.load(Ordering::Relaxed)).max(1.0)
}

/// Returns `(current, potential)` EDR headroom for the active window's screen.
pub fn current_edr_bounds() -> (f32, f32) {
    (
        current_edr_headroom(),
        f32::from_bits(POTENTIAL_EDR_HEADROOM.load(Ordering::Relaxed)).max(1.0),
    )
}

/// Refreshes live EDR headroom from the window's `NSScreen` and requests an
/// extended-dynamic-range OpenGL surface on the host `NSView` once per view.
/// Cheap to call every frame; safe no-op on non-macOS and headless tests.
pub fn update_window(frame: &eframe::Frame) {
    imp::update_window(frame);
}

/// Attempts to render `path` into `rect` via the `GL_RGBA16F` linear-mipmapped
/// HDR photo pipeline. Returns `true` when the HDR callback was scheduled, or
/// `false` to fall back seamlessly to egui's standard texture path (SDR photos,
/// still-decoding photos, non-macOS, or headless tests).
pub fn paint_photo(ui: &egui::Ui, path: &Path, rect: egui::Rect) -> bool {
    imp::paint_photo(ui, path, rect)
}

/// Drops cached HDR decode buffers (for example when the viewer closes).
pub fn clear_cache() {
    imp::clear_cache();
}

#[cfg(target_os = "macos")]
mod imp {
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::UNIX_EPOCH;

    use eframe::egui_glow;
    use eframe::glow::{self, HasContext};
    use objc2::rc::autoreleasepool;
    use objc2::runtime::{AnyObject, Bool};
    use objc2::{MainThreadMarker, class, msg_send, sel};
    use objc2_app_kit::NSView;
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};

    use crate::macos_photo::DecodedLinear16F;

    use super::{
        LIVE_EDR_HEADROOM, POTENTIAL_EDR_HEADROOM, clamp_edr_headroom, current_edr_headroom,
    };

    /// Maximum number of decoded HDR photos retained in the viewer cache.
    const MAX_HDR_CACHE_ENTRIES: usize = 3;
    /// Maximum file size eligible for background HDR decode (64 MiB).
    const MAX_HDR_FILE_BYTES: u64 = 64 * 1024 * 1024;
    /// Maximum decoded side handed to `decode_linear_hdr` (matches GPU limits).
    const MAX_HDR_EDGE: u32 = 8192;
    /// Maximum decoded RGBA16F allocation (512 MiB).
    const MAX_HDR_ALLOC: u64 = 512 * 1024 * 1024;

    /// Last `NSView` pointer on which `wantsExtendedDynamicRangeOpenGLSurface`
    /// was requested, avoiding redundant AppKit mutations each frame.
    static EDR_VIEW_CONFIGURED: AtomicU64 = AtomicU64::new(0);

    pub fn update_window(frame: &eframe::Frame) {
        if MainThreadMarker::new().is_none() {
            return;
        }
        let Ok(handle) = frame.window_handle() else {
            return;
        };
        let RawWindowHandle::AppKit(handle) = handle.as_raw() else {
            return;
        };
        let view_ptr = handle.ns_view.as_ptr().cast::<NSView>();
        if view_ptr.is_null() {
            return;
        }
        autoreleasepool(|_pool| {
            // SAFETY: eframe provides a live `NSView` on the main thread.
            let view = unsafe { &*view_ptr };
            let view_addr = view_ptr as u64;
            if EDR_VIEW_CONFIGURED.load(Ordering::Relaxed) != view_addr {
                // SAFETY: Checks selector availability before requesting EDR
                // surface support on the host `NSView`.
                unsafe {
                    let responds: Bool = msg_send![
                        view,
                        respondsToSelector: sel!(setWantsExtendedDynamicRangeOpenGLSurface:)
                    ];
                    if responds.as_bool() {
                        let _: () =
                            msg_send![view, setWantsExtendedDynamicRangeOpenGLSurface: Bool::YES];
                    }
                }
                EDR_VIEW_CONFIGURED.store(view_addr, Ordering::Relaxed);
            }

            // Query live & potential EDR headroom from the window's NSScreen.
            // SAFETY: Standard AppKit `NSView.window` and `NSWindow.screen` getters.
            let screen: *mut AnyObject = unsafe {
                let win: *mut AnyObject = msg_send![view, window];
                if !win.is_null() {
                    let s: *mut AnyObject = msg_send![win, screen];
                    if !s.is_null() {
                        s
                    } else {
                        msg_send![class!(NSScreen), mainScreen]
                    }
                } else {
                    msg_send![class!(NSScreen), mainScreen]
                }
            };
            if screen.is_null() {
                LIVE_EDR_HEADROOM.store(1.0_f32.to_bits(), Ordering::Relaxed);
                POTENTIAL_EDR_HEADROOM.store(1.0_f32.to_bits(), Ordering::Relaxed);
                return;
            }
            // SAFETY: Standard `NSScreen` EDR headroom properties (macOS 10.15+).
            let (cur, pot): (f64, f64) = unsafe {
                let cur: f64 = msg_send![screen, maximumExtendedDynamicRangeColorComponentValue];
                let pot_ok: Bool = msg_send![
                    screen,
                    respondsToSelector: sel!(maximumPotentialExtendedDynamicRangeColorComponentValue)
                ];
                let pot = if pot_ok.as_bool() {
                    msg_send![
                        screen,
                        maximumPotentialExtendedDynamicRangeColorComponentValue
                    ]
                } else {
                    cur
                };
                (cur, pot)
            };
            LIVE_EDR_HEADROOM.store(clamp_edr_headroom(cur).to_bits(), Ordering::Relaxed);
            POTENTIAL_EDR_HEADROOM.store(clamp_edr_headroom(pot).to_bits(), Ordering::Relaxed);
        });
    }

    // =========================================================================
    // Async RGBA16F HDR Decode Cache
    // =========================================================================

    #[derive(Clone, PartialEq, Eq, Hash)]
    struct FileKey {
        path: PathBuf,
        len: u64,
        modified_ns: u128,
    }

    impl FileKey {
        fn from_path(path: &Path) -> Option<Self> {
            let meta = std::fs::metadata(path).ok()?;
            if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_HDR_FILE_BYTES {
                return None;
            }
            let modified_ns = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            Some(Self {
                path: path.to_path_buf(),
                len: meta.len(),
                modified_ns,
            })
        }
    }

    #[derive(Clone)]
    struct HdrPhoto {
        id: u64,
        decoded: Arc<DecodedLinear16F>,
        peak: f32,
    }

    enum CacheSlot {
        Pending,
        NotHdr,
        Ready(HdrPhoto),
    }

    struct CacheEntry {
        last_used: u64,
        slot: CacheSlot,
    }

    static HDR_CACHE: Mutex<Option<HashMap<FileKey, CacheEntry>>> = Mutex::new(None);
    static NEXT_PHOTO_ID: AtomicU64 = AtomicU64::new(1);
    static USE_TICK: AtomicU64 = AtomicU64::new(1);

    pub fn clear_cache() {
        if let Ok(mut guard) = HDR_CACHE.lock()
            && let Some(map) = guard.as_mut()
        {
            map.clear();
        }
    }

    /// Estimates the peak finite linear RGB component of an `RGBA16F` buffer
    /// (strided sample matching `macos_photo`) for highlight-shoulder scaling.
    pub(super) fn estimate_peak_rgba16f(rgba16f: &[u8]) -> f32 {
        let pixels = rgba16f.len() / 8;
        if pixels == 0 {
            return 1.0;
        }
        let stride = (pixels / 4096).max(1);
        let mut peak = 1.0_f32;
        let mut idx = 0usize;
        while idx < pixels {
            let base = idx * 8;
            for ch in 0..3 {
                let bits = u16::from_ne_bytes([rgba16f[base + ch * 2], rgba16f[base + ch * 2 + 1]]);
                let v = f16_bits_to_f32(bits);
                if v.is_finite() && v > peak {
                    peak = v.min(16.0);
                }
            }
            idx += stride;
        }
        peak
    }

    /// Converts IEEE 754 binary16 bits to `f32`.
    #[inline]
    pub(super) fn f16_bits_to_f32(bits: u16) -> f32 {
        let sign = u32::from(bits & 0x8000) << 16;
        let exp = u32::from((bits >> 10) & 0x1F);
        let mant = u32::from(bits & 0x03FF);
        let out = if exp == 0 {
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
        } else if exp == 31 {
            sign | 0x7F80_0000 | (mant << 13)
        } else {
            sign | ((exp + 112) << 23) | (mant << 13)
        };
        f32::from_bits(out)
    }

    fn lookup_or_schedule(ctx: &egui::Context, path: &Path) -> Option<HdrPhoto> {
        let key = FileKey::from_path(path)?;
        let tick = USE_TICK.fetch_add(1, Ordering::Relaxed);
        let mut guard = HDR_CACHE
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let map = guard.get_or_insert_with(HashMap::new);
        if let Some(entry) = map.get_mut(&key) {
            entry.last_used = tick;
            return match &entry.slot {
                CacheSlot::Ready(photo) => Some(photo.clone()),
                CacheSlot::Pending | CacheSlot::NotHdr => None,
            };
        }

        // Evict oldest entries to keep RGBA16F memory strictly bounded.
        while map.len() >= MAX_HDR_CACHE_ENTRIES {
            let oldest = map
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(k, _)| k.clone());
            if let Some(oldest) = oldest {
                map.remove(&oldest);
            } else {
                break;
            }
        }

        map.insert(
            key.clone(),
            CacheEntry {
                last_used: tick,
                slot: CacheSlot::Pending,
            },
        );
        drop(guard);

        let max_side = u32::try_from(ctx.input(|i| i.max_texture_side))
            .unwrap_or(MAX_HDR_EDGE)
            .clamp(256, MAX_HDR_EDGE);
        let ctx_clone = ctx.clone();
        let _ = std::thread::Builder::new()
            .name("zapfast-hdr-decode".to_owned())
            .spawn(move || {
                crate::macos_photo::set_decoder_qos();
                let decoded = std::fs::read(&key.path).ok().and_then(|bytes| {
                    crate::macos_photo::decode_linear_hdr(
                        &bytes,
                        30_000,
                        MAX_HDR_ALLOC,
                        Some(max_side),
                    )
                });
                let next_slot = match decoded {
                    Some(photo) if photo.has_hdr => {
                        let peak = estimate_peak_rgba16f(&photo.rgba16f);
                        CacheSlot::Ready(HdrPhoto {
                            id: NEXT_PHOTO_ID.fetch_add(1, Ordering::Relaxed),
                            decoded: Arc::new(photo),
                            peak,
                        })
                    }
                    _ => CacheSlot::NotHdr,
                };
                let became_hdr = matches!(next_slot, CacheSlot::Ready(_));
                if let Ok(mut guard) = HDR_CACHE.lock()
                    && let Some(map) = guard.as_mut()
                    && let Some(entry) = map.get_mut(&key)
                {
                    entry.slot = next_slot;
                }
                if became_hdr {
                    ctx_clone.request_repaint();
                }
            });
        None
    }

    pub fn paint_photo(ui: &egui::Ui, path: &Path, rect: egui::Rect) -> bool {
        if !rect.is_positive() {
            return false;
        }
        let Some(photo) = lookup_or_schedule(ui.ctx(), path) else {
            return false;
        };
        let edr_max = current_edr_headroom();
        let callback = egui::Shape::Callback(egui::PaintCallback {
            rect,
            callback: Arc::new(egui_glow::CallbackFn::new(move |info, painter| {
                let gl = painter.gl();
                let mut renderer = HDR_RENDERER
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner());
                let stale = renderer
                    .as_ref()
                    .is_none_or(|(made_for, _)| !Arc::ptr_eq(made_for, gl));
                if stale {
                    // SAFETY: Called on the OpenGL paint thread with `gl` current.
                    *renderer = Some((Arc::clone(gl), unsafe { HdrRenderer::new(gl) }));
                }
                if let Some((_, Some(r))) = renderer.as_mut() {
                    // SAFETY: Called on the OpenGL paint thread with `gl` current.
                    unsafe { r.draw(gl, &info, &photo, edr_max) };
                }
            })),
        });
        ui.painter().add(callback);
        true
    }

    // =========================================================================
    // OpenGL RGBA16F Linear-Mipmapped Renderer (SpaceTime `photo_output` shader)
    // =========================================================================

    static HDR_RENDERER: Mutex<Option<(Arc<glow::Context>, Option<HdrRenderer>)>> =
        Mutex::new(None);

    struct HdrRenderer {
        program: glow::Program,
        vao: glow::VertexArray,
        texture: glow::Texture,
        uploaded_id: u64,
        float_framebuffer: bool,
    }

    const VERTEX_SRC: &str = r"
out vec2 v_uv;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    // CoreGraphics bitmap buffer row 0 is top-left; GL UV.y=0 is bottom.
    v_uv = vec2(p.x, 1.0 - p.y);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
";

    /// SpaceTime's `photo_output` headroom-aware tone-mapping shader ported to
    /// GLSL, sampling an `RGBA16F` linear-mipmapped texture.
    const FRAGMENT_SRC: &str = r"
uniform sampler2D u_photo;
uniform float u_edr_max;
uniform float u_peak;
uniform float u_float_target;
in vec2 v_uv;
out vec4 o_color;

vec3 srgb_to_p3(vec3 rgb) {
    return vec3(
        0.82246197 * rgb.r + 0.17753803 * rgb.g,
        0.03319420 * rgb.r + 0.96680580 * rgb.g,
        0.01708263 * rgb.r + 0.07239744 * rgb.g + 0.91051993 * rgb.b
    );
}

vec3 p3_to_srgb(vec3 rgb) {
    return vec3(
        1.22494018 * rgb.r - 0.22494018 * rgb.g,
        -0.04205695 * rgb.r + 1.04205695 * rgb.g,
        -0.01963755 * rgb.r - 0.07863604 * rgb.g + 1.09827359 * rgb.b
    );
}

vec3 photo_output_edr(vec3 rgb, float edr_max) {
    vec3 p3 = srgb_to_p3(rgb);
    float h = max(edr_max, 1.0);
    float knee = 1.0 + 0.9 * (h - 1.0);
    float peak = max(p3.r, max(p3.g, p3.b));
    if (peak > knee) {
        float span = max(h - knee, 1e-4);
        float over = peak - knee;
        float mapped = knee + span * (over / (over + span));
        p3 *= mapped / peak;
    }
    float low = min(p3.r, min(p3.g, p3.b));
    if (low < 0.0) {
        float y = max(dot(p3, vec3(0.22897456, 0.69173852, 0.07928691)), 0.0);
        p3 = mix(p3, vec3(y), -low / max(y - low, 1e-6));
    }
    return p3_to_srgb(p3);
}

vec3 photo_output_sdr(vec3 rgb, float peak_img) {
    vec3 out_rgb = rgb;
    float y = dot(out_rgb, vec3(0.2126, 0.7152, 0.0722));
    if (peak_img > 1.001 && y > 1e-6) {
        float t_peak = clamp((peak_img - 1.0) / 3.0, 0.0, 1.0);
        float knee = 0.98 - 0.26 * t_peak;
        if (y > knee) {
            float span = max(1.0 - knee, 1e-4);
            float over = y - knee;
            float s = (knee + span * (over / (over + span))) / y;
            out_rgb *= s;
        }
    }
    float low = min(out_rgb.r, min(out_rgb.g, out_rgb.b));
    if (low < 0.0) {
        float l = max(dot(out_rgb, vec3(0.2126, 0.7152, 0.0722)), 0.0);
        out_rgb = mix(out_rgb, vec3(l), -low / max(l - low, 1e-6));
    }
    return clamp(out_rgb, 0.0, 1.0);
}

float linear_to_srgb_ch(float c) {
    c = clamp(c, 0.0, 1.0);
    return (c <= 0.0031308) ? (12.92 * c) : (1.055 * pow(c, 1.0 / 2.4) - 0.055);
}

vec3 linear_to_srgb(vec3 c) {
    return vec3(linear_to_srgb_ch(c.r), linear_to_srgb_ch(c.g), linear_to_srgb_ch(c.b));
}

void main() {
    vec4 texel = texture(u_photo, v_uv);
    float a = clamp(texel.a, 0.0, 1.0);
    vec3 straight = (a > 1e-4) ? (texel.rgb / a) : vec3(0.0);

    vec3 mapped;
    if (u_float_target > 0.5 && u_edr_max > 1.05) {
        mapped = photo_output_edr(straight, u_edr_max);
    } else {
        vec3 sdr_lin = photo_output_sdr(straight, u_peak);
        vec3 srgb = linear_to_srgb(sdr_lin);
        // 2D Jimenez Interleaved Gradient Noise sub-LSB dithering for 8-bit targets.
        float ign = fract(52.982918 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
        mapped = clamp(srgb + (ign - 0.5) / 255.0, 0.0, 1.0);
    }
    o_color = vec4(mapped * a, a);
}
";

    impl HdrRenderer {
        unsafe fn new(gl: &glow::Context) -> Option<Self> {
            let version = egui_glow::ShaderVersion::get(gl);
            if !version.is_new_shader_interface() {
                return None;
            }
            let header = version.version_declaration();
            // SAFETY: Valid current OpenGL 3.2+/4.1 Core context.
            unsafe {
                let program = compile_program(gl, header, VERTEX_SRC, FRAGMENT_SRC)?;
                let vao = gl.create_vertex_array().ok()?;
                let texture = gl.create_texture().ok()?;
                gl.bind_texture(glow::TEXTURE_2D, Some(texture));
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D,
                    glow::TEXTURE_MIN_FILTER,
                    glow::LINEAR_MIPMAP_LINEAR as i32,
                );
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D,
                    glow::TEXTURE_MAG_FILTER,
                    glow::LINEAR as i32,
                );
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D,
                    glow::TEXTURE_WRAP_S,
                    glow::CLAMP_TO_EDGE as i32,
                );
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D,
                    glow::TEXTURE_WRAP_T,
                    glow::CLAMP_TO_EDGE as i32,
                );
                gl.bind_texture(glow::TEXTURE_2D, None);

                let comp_type = gl.get_framebuffer_attachment_parameter_i32(
                    glow::DRAW_FRAMEBUFFER,
                    glow::BACK_LEFT,
                    glow::FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE,
                );
                let float_framebuffer = comp_type == glow::FLOAT as i32;
                log::debug!(
                    "macOS HDR photo renderer ready (float_framebuffer={float_framebuffer}, comp_type=0x{comp_type:x})"
                );

                Some(Self {
                    program,
                    vao,
                    texture,
                    uploaded_id: 0,
                    float_framebuffer,
                })
            }
        }

        unsafe fn draw(
            &mut self,
            gl: &glow::Context,
            info: &egui::PaintCallbackInfo,
            photo: &HdrPhoto,
            edr_max: f32,
        ) {
            let vp = info.viewport_in_pixels();
            let clip = info.clip_rect_in_pixels();
            if vp.width_px <= 0 || vp.height_px <= 0 {
                return;
            }
            // SAFETY: Valid current OpenGL context with `self`'s objects owned by `gl`.
            unsafe {
                gl.active_texture(glow::TEXTURE0);
                gl.bind_texture(glow::TEXTURE_2D, Some(self.texture));
                if self.uploaded_id != photo.id {
                    let w = photo.decoded.width as i32;
                    let h = photo.decoded.height as i32;
                    gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 2);
                    gl.tex_image_2d(
                        glow::TEXTURE_2D,
                        0,
                        glow::RGBA16F as i32,
                        w,
                        h,
                        0,
                        glow::RGBA,
                        glow::HALF_FLOAT,
                        glow::PixelUnpackData::Slice(Some(&photo.decoded.rgba16f)),
                    );
                    gl.generate_mipmap(glow::TEXTURE_2D);
                    self.uploaded_id = photo.id;
                }

                gl.viewport(vp.left_px, vp.from_bottom_px, vp.width_px, vp.height_px);
                gl.enable(glow::SCISSOR_TEST);
                gl.scissor(
                    clip.left_px,
                    clip.from_bottom_px,
                    clip.width_px,
                    clip.height_px,
                );
                gl.enable(glow::BLEND);
                gl.blend_func(glow::ONE, glow::ONE_MINUS_SRC_ALPHA);

                gl.use_program(Some(self.program));
                gl.bind_vertex_array(Some(self.vao));
                gl.uniform_1_i32(gl.get_uniform_location(self.program, "u_photo").as_ref(), 0);
                gl.uniform_1_f32(
                    gl.get_uniform_location(self.program, "u_edr_max").as_ref(),
                    edr_max,
                );
                gl.uniform_1_f32(
                    gl.get_uniform_location(self.program, "u_peak").as_ref(),
                    photo.peak,
                );
                gl.uniform_1_f32(
                    gl.get_uniform_location(self.program, "u_float_target")
                        .as_ref(),
                    if self.float_framebuffer { 1.0 } else { 0.0 },
                );
                gl.draw_arrays(glow::TRIANGLES, 0, 3);
                gl.bind_texture(glow::TEXTURE_2D, None);
            }
        }
    }

    unsafe fn compile_program(
        gl: &glow::Context,
        header: &str,
        vertex: &str,
        fragment: &str,
    ) -> Option<glow::Program> {
        unsafe {
            let program = gl.create_program().ok()?;
            let mut shaders = Vec::with_capacity(2);
            for (kind, src) in [
                (glow::VERTEX_SHADER, vertex),
                (glow::FRAGMENT_SHADER, fragment),
            ] {
                let shader = gl.create_shader(kind).ok()?;
                gl.shader_source(shader, &format!("{header}\n{src}"));
                gl.compile_shader(shader);
                if !gl.get_shader_compile_status(shader) {
                    log::warn!(
                        "HDR shader compile error: {}",
                        gl.get_shader_info_log(shader)
                    );
                    gl.delete_shader(shader);
                    for prev in shaders {
                        gl.delete_shader(prev);
                    }
                    gl.delete_program(program);
                    return None;
                }
                gl.attach_shader(program, shader);
                shaders.push(shader);
            }
            gl.link_program(program);
            let linked = gl.get_program_link_status(program);
            if !linked {
                log::warn!(
                    "HDR shader link error: {}",
                    gl.get_program_info_log(program)
                );
            }
            for shader in shaders {
                gl.detach_shader(program, shader);
                gl.delete_shader(shader);
            }
            if linked {
                Some(program)
            } else {
                gl.delete_program(program);
                None
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use std::path::Path;

    pub fn update_window(_frame: &eframe::Frame) {}

    pub fn paint_photo(_ui: &egui::Ui, _path: &Path, _rect: egui::Rect) -> bool {
        false
    }

    pub fn clear_cache() {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_edr_headroom_bounds_all_inputs() {
        assert_eq!(clamp_edr_headroom(f64::NAN), 1.0);
        assert_eq!(clamp_edr_headroom(f64::INFINITY), 1.0);
        assert_eq!(clamp_edr_headroom(f64::NEG_INFINITY), 1.0);
        assert_eq!(clamp_edr_headroom(0.0), 1.0);
        assert_eq!(clamp_edr_headroom(-3.0), 1.0);
        assert_eq!(clamp_edr_headroom(1.0), 1.0);
        assert!((clamp_edr_headroom(2.5) - 2.5).abs() < 1e-6);
        assert_eq!(clamp_edr_headroom(40.0), 16.0);
    }

    #[test]
    fn default_edr_bounds_are_at_least_sdr_unity() {
        let (cur, pot) = current_edr_bounds();
        assert!((1.0..=16.0).contains(&cur));
        assert!((1.0..=16.0).contains(&pot));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn f16_decoder_and_peak_estimator_detect_hdr_values() {
        // 1.0 = 0x3C00, 2.0 = 0x4000, 4.0 = 0x4400
        assert!((imp::f16_bits_to_f32(0x3C00) - 1.0).abs() < 1e-5);
        assert!((imp::f16_bits_to_f32(0x4000) - 2.0).abs() < 1e-5);
        assert!((imp::f16_bits_to_f32(0x4400) - 4.0).abs() < 1e-5);
        assert_eq!(imp::f16_bits_to_f32(0x0000), 0.0);

        let mut buf = Vec::new();
        for bits in [0x4400u16, 0x3C00u16, 0x3C00u16, 0x3C00u16] {
            buf.extend_from_slice(&bits.to_ne_bytes());
        }
        assert!((imp::estimate_peak_rgba16f(&buf) - 4.0).abs() < 1e-5);
        assert_eq!(imp::estimate_peak_rgba16f(&[]), 1.0);
    }
}
