//! Photo metadata (EXIF, GPS, dimensions, format, and color space) reader for
//! the in-app image viewer inspector.
//!
//! Uses Apple `ImageIO` on macOS (covering HEIC/HEIF/DNG/TIFF as well as
//! JPEG/PNG/WebP without decoding pixel data) and includes a pure-Rust
//! TIFF/IFD + ICC/CICP reader used cross-platform and as a fallback.

use std::collections::HashSet;
use std::io::Cursor;
use std::path::Path;

use image::ImageDecoder as _;

/// Upper bound on file bytes read into memory by the pure-Rust parser (64 MiB).
const MAX_READ_BYTES: u64 = 64 * 1024 * 1024;
/// Upper bound on reassembled ICC profile bytes (4 MiB).
const MAX_ICC_BYTES: usize = 4 * 1024 * 1024;
/// Maximum entries read from a single TIFF IFD (defends against hostile files).
const MAX_IFD_ENTRIES: usize = 256;
/// Maximum nested IFD depth (IFD0 -> ExifIFD / GPSIFD).
const MAX_IFD_DEPTH: usize = 4;

const ICC_PARSING_OPTIONS: moxcms::ParsingOptions = moxcms::ParsingOptions {
    max_profile_size: MAX_ICC_BYTES,
    max_allowed_clut_size: 2 * 1024 * 1024,
    max_allowed_trc_size: 8_192,
};

/// Human-oriented photo metadata displayed in the image viewer's inspector.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhotoExif {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub file_size: Option<u64>,
    pub format: Option<String>,
    pub color_space: Option<String>,
    pub color_badge: Option<String>,
    pub camera: Option<String>,
    pub lens: Option<String>,
    pub focal_length: Option<String>,
    pub aperture: Option<String>,
    pub shutter: Option<String>,
    pub iso: Option<u32>,
    pub exposure_bias: Option<String>,
    pub white_balance: Option<String>,
    pub captured: Option<String>,
    pub gps: Option<(f64, f64)>,
}

impl PhotoExif {
    /// Whether at least one optical exposure field is populated.
    pub fn has_exposure(&self) -> bool {
        self.focal_length.is_some()
            || self.aperture.is_some()
            || self.shutter.is_some()
            || self.iso.is_some()
    }

    /// Non-empty exposure items in standard photographic order.
    pub fn exposure_parts(&self) -> Vec<String> {
        let mut parts = Vec::with_capacity(4);
        if let Some(focal) = &self.focal_length {
            parts.push(focal.clone());
        }
        if let Some(aperture) = &self.aperture {
            parts.push(aperture.clone());
        }
        if let Some(shutter) = &self.shutter {
            parts.push(shutter.clone());
        }
        if let Some(iso) = self.iso {
            parts.push(format!("ISO {iso}"));
        }
        parts
    }

    /// Formatted resolution such as `"4032 × 3024 (12.2 MP)"`.
    pub fn resolution_text(&self, fallback: Option<[u32; 2]>) -> Option<String> {
        let (w, h) = match (self.width, self.height) {
            (Some(w), Some(h)) if w > 0 && h > 0 => (w, h),
            _ => {
                let [w, h] = fallback?;
                if w == 0 || h == 0 {
                    return None;
                }
                (w, h)
            }
        };
        let pixels = u64::from(w) * u64::from(h);
        if pixels >= 1_000_000 {
            let mp = pixels as f64 / 1_000_000.0;
            Some(format!("{w} × {h} ({mp:.1} MP)"))
        } else {
            Some(format!("{w} × {h}"))
        }
    }

    /// Formatted file size and format such as `"2.4 MB · HEIC"`.
    pub fn file_size_text(&self) -> Option<String> {
        match (self.file_size, self.format.as_deref()) {
            (Some(size), Some(fmt)) => Some(format!("{} · {fmt}", crate::util::bytes(size))),
            (Some(size), None) => Some(crate::util::bytes(size)),
            (None, Some(fmt)) => Some(fmt.to_owned()),
            (None, None) => None,
        }
    }

    /// Formats signed `(latitude, longitude)` degrees as `"28.573°N, 80.649°W"`.
    pub fn format_gps(lat: f64, lon: f64) -> String {
        let ns = if lat >= 0.0 { 'N' } else { 'S' };
        let ew = if lon >= 0.0 { 'E' } else { 'W' };
        format!("{:.3}°{ns}, {:.3}°{ew}", lat.abs(), lon.abs())
    }

    /// External map link for opening GPS coordinates in the system browser/Maps.
    pub fn map_url(lat: f64, lon: f64) -> String {
        #[cfg(target_os = "macos")]
        {
            format!("https://maps.apple.com/?ll={lat:.6},{lon:.6}")
        }
        #[cfg(not(target_os = "macos"))]
        {
            format!(
                "https://www.openstreetmap.org/?mlat={lat:.6}&mlon={lon:.6}#map=16/{lat:.6}/{lon:.6}"
            )
        }
    }

    /// Multi-line plain-text summary copied by the inspector's Copy button.
    pub fn summary_text(&self, file_name: Option<&str>, hd: bool, sender: Option<&str>) -> String {
        let mut lines = Vec::new();
        if let Some(camera) = &self.camera {
            lines.push(camera.clone());
        } else if let Some(name) = file_name {
            lines.push(name.to_owned());
        }
        if let Some(lens) = &self.lens {
            lines.push(lens.clone());
        }
        let mut exposure = self.exposure_parts();
        if let Some(bias) = &self.exposure_bias {
            exposure.push(bias.clone());
        }
        if let Some(wb) = &self.white_balance {
            exposure.push(format!("WB {wb}"));
        }
        if !exposure.is_empty() {
            lines.push(exposure.join(" · "));
        }
        if let Some(res) = self.resolution_text(None) {
            lines.push(format!("Resolution: {res}"));
        }
        if let Some(size) = self.file_size_text() {
            if hd {
                lines.push(format!("File: {size} · HD"));
            } else {
                lines.push(format!("File: {size}"));
            }
        } else if hd {
            lines.push("Quality: HD".to_owned());
        }
        if let Some(cs) = &self.color_space {
            lines.push(format!("Color space: {cs}"));
        }
        if let Some(captured) = &self.captured {
            lines.push(format!("Captured: {captured}"));
        }
        if let Some((lat, lon)) = self.gps {
            lines.push(format!("Location: {}", Self::format_gps(lat, lon)));
        }
        if let Some(sender) = sender.filter(|s| !s.is_empty()) {
            lines.push(format!("Sent by: {sender}"));
        }
        if self.camera.is_some()
            && let Some(name) = file_name.filter(|s| !s.is_empty())
        {
            lines.push(format!("Filename: {name}"));
        }
        lines.join("\n")
    }

    fn merge_missing(&mut self, fallback: Self) {
        if self.width.is_none() || self.height.is_none() {
            self.width = self.width.or(fallback.width);
            self.height = self.height.or(fallback.height);
        }
        if self.file_size.is_none() {
            self.file_size = fallback.file_size;
        }
        if self.format.is_none() {
            self.format = fallback.format;
        }
        if self.color_space.is_none() {
            self.color_space = fallback.color_space;
            self.color_badge = self.color_badge.take().or(fallback.color_badge);
        } else if self.color_badge.is_none() {
            self.color_badge = fallback.color_badge;
        }
        if self.camera.is_none() {
            self.camera = fallback.camera;
        }
        if self.lens.is_none() {
            self.lens = fallback.lens;
        }
        if self.focal_length.is_none() {
            self.focal_length = fallback.focal_length;
        }
        if self.aperture.is_none() {
            self.aperture = fallback.aperture;
        }
        if self.shutter.is_none() {
            self.shutter = fallback.shutter;
        }
        if self.iso.is_none() {
            self.iso = fallback.iso;
        }
        if self.exposure_bias.is_none() {
            self.exposure_bias = fallback.exposure_bias;
        }
        if self.white_balance.is_none() {
            self.white_balance = fallback.white_balance;
        }
        if self.captured.is_none() {
            self.captured = fallback.captured;
        }
        if self.gps.is_none() {
            self.gps = fallback.gps;
        }
    }
}

/// Reads photo metadata from `path`. Intended to be called on a background
/// thread, never synchronously on the UI thread.
pub fn read_photo_exif(path: &Path) -> PhotoExif {
    let file_size = std::fs::metadata(path).ok().map(|meta| meta.len());
    let ext = path.extension().and_then(|e| e.to_str());

    #[cfg(target_os = "macos")]
    {
        if let Some(mut info) = macos_imageio::read_via_imageio(path, file_size) {
            // PNG cICP HDR tags or WebP EXIF/ICC chunks are sometimes omitted
            // by older ImageIO builds; enrich only when color_space/EXIF might
            // benefit and the file is within our read ceiling.
            let maybe_enrich = matches!(info.format.as_deref(), Some("PNG" | "WebP"))
                && (info.color_badge.is_none() || !info.has_exposure());
            if maybe_enrich && let Some(bytes) = read_bounded_bytes(path) {
                let rust_info = parse_photo_exif_bytes(&bytes, file_size, ext);
                // Prefer explicit CICP HDR classification when present.
                if rust_info.color_badge.as_deref() == Some("HDR") {
                    info.color_space = rust_info.color_space.clone();
                    info.color_badge = rust_info.color_badge.clone();
                }
                info.merge_missing(rust_info);
            }
            if info.format.is_none() {
                info.format = format_from_extension(ext);
            }
            return info;
        }
    }

    let Some(bytes) = read_bounded_bytes(path) else {
        return PhotoExif {
            file_size,
            format: format_from_extension(ext),
            ..Default::default()
        };
    };
    parse_photo_exif_bytes(&bytes, file_size, ext)
}

fn read_bounded_bytes(path: &Path) -> Option<Vec<u8>> {
    use std::io::Read as _;
    let file = std::fs::File::open(path).ok()?;
    let mut bytes = Vec::new();
    file.take(MAX_READ_BYTES).read_to_end(&mut bytes).ok()?;
    Some(bytes)
}

/// Pure-Rust photo metadata parser covering JPEG, PNG, WebP, GIF, TIFF, and
/// ISOBMFF containers (HEIC/AVIF magic detection).
pub fn parse_photo_exif_bytes(
    bytes: &[u8],
    file_size: Option<u64>,
    ext: Option<&str>,
) -> PhotoExif {
    let mut info = PhotoExif {
        file_size: file_size.or_else(|| u64::try_from(bytes.len()).ok()),
        format: detect_format(bytes, ext),
        ..Default::default()
    };

    let mut exif_orientation: Option<u16> = None;
    let mut exif_color_space_tag: Option<u16> = None;
    let mut icc_bytes: Option<Vec<u8>> = None;
    let mut icc_name_hint: Option<String> = None;
    let mut cicp: Option<moxcms::CicpProfile> = None;

    if is_jpeg(bytes) {
        let jpeg = scan_jpeg(bytes);
        if let Some(tiff) = jpeg.exif {
            let parsed = parse_tiff_exif(tiff);
            exif_orientation = parsed.orientation;
            exif_color_space_tag = parsed.color_space_tag;
            apply_tiff_exif(&mut info, parsed);
        }
        icc_bytes = jpeg.icc;
        if let Ok(dims) =
            image::ImageReader::with_format(Cursor::new(bytes), image::ImageFormat::Jpeg)
                .into_dimensions()
        {
            let (w, h) = apply_orientation_dims(dims.0, dims.1, exif_orientation.unwrap_or(1));
            info.width = Some(w);
            info.height = Some(h);
        }
    } else if is_png(bytes) {
        cicp = crate::photo_color::extract_png_cicp(bytes);
        let png = scan_png(bytes);
        if let Some((w, h)) = png.dimensions {
            info.width = Some(w);
            info.height = Some(h);
        }
        if let Some(tiff) = png.exif {
            let parsed = parse_tiff_exif(tiff);
            exif_orientation = parsed.orientation;
            exif_color_space_tag = parsed.color_space_tag;
            apply_tiff_exif(&mut info, parsed);
            if let (Some(w), Some(h)) = (info.width, info.height) {
                let (ow, oh) = apply_orientation_dims(w, h, exif_orientation.unwrap_or(1));
                info.width = Some(ow);
                info.height = Some(oh);
            }
        }
        icc_name_hint = png.icc_name;
        if let Ok(mut decoder) = image::codecs::png::PngDecoder::new(Cursor::new(bytes)) {
            if info.width.is_none() || info.height.is_none() {
                let (w, h) = decoder.dimensions();
                info.width = Some(w);
                info.height = Some(h);
            }
            if let Ok(Some(profile)) = decoder.icc_profile() {
                icc_bytes = Some(profile);
            }
        }
    } else if is_webp(bytes) {
        let webp = scan_webp(bytes);
        if let Some(tiff) = webp.exif {
            let tiff = tiff.strip_prefix(b"Exif\0\0").unwrap_or(tiff);
            let parsed = parse_tiff_exif(tiff);
            exif_orientation = parsed.orientation;
            exif_color_space_tag = parsed.color_space_tag;
            apply_tiff_exif(&mut info, parsed);
        }
        icc_bytes = webp.icc.map(ToOwned::to_owned);
        if let Ok(dims) =
            image::ImageReader::with_format(Cursor::new(bytes), image::ImageFormat::WebP)
                .into_dimensions()
        {
            let (w, h) = apply_orientation_dims(dims.0, dims.1, exif_orientation.unwrap_or(1));
            info.width = Some(w);
            info.height = Some(h);
        }
    } else if is_gif(bytes) {
        if let Ok(dims) =
            image::ImageReader::with_format(Cursor::new(bytes), image::ImageFormat::Gif)
                .into_dimensions()
        {
            info.width = Some(dims.0);
            info.height = Some(dims.1);
        }
    } else if is_tiff(bytes) {
        let parsed = parse_tiff_exif(bytes);
        exif_color_space_tag = parsed.color_space_tag;
        apply_tiff_exif(&mut info, parsed);
    }

    let (cs, badge) = classify_color_space(
        cicp,
        icc_bytes.as_deref(),
        icc_name_hint.as_deref(),
        exif_color_space_tag,
    );
    info.color_space = cs;
    info.color_badge = badge;

    info
}

// ============================================================================
// Format detection & formatting helpers
// ============================================================================

fn is_jpeg(bytes: &[u8]) -> bool {
    bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF
}

fn is_png(bytes: &[u8]) -> bool {
    const SIG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    bytes.len() >= 8 && bytes[..8] == SIG
}

fn is_webp(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP"
}

fn is_gif(bytes: &[u8]) -> bool {
    bytes.len() >= 6 && (&bytes[0..6] == b"GIF87a" || &bytes[0..6] == b"GIF89a")
}

fn is_tiff(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && ((&bytes[0..4] == b"II\x2A\x00") || (&bytes[0..4] == b"MM\x00\x2A"))
}

fn detect_isobmff_format(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() < 12 || &bytes[4..8] != b"ftyp" {
        return None;
    }
    let major = &bytes[8..12];
    match major {
        b"heic" | b"heix" | b"hevc" | b"hevx" | b"mif1" | b"msf1" => Some("HEIC"),
        b"avif" | b"avis" => Some("AVIF"),
        _ => {
            let end = (u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize)
                .min(bytes.len())
                .min(256);
            if end >= 20 {
                for brand in bytes[16..end].as_chunks::<4>().0 {
                    match brand {
                        b"heic" | b"heix" | b"hevc" | b"hevx" | b"mif1" | b"msf1" => {
                            return Some("HEIC");
                        }
                        b"avif" | b"avis" => return Some("AVIF"),
                        _ => {}
                    }
                }
            }
            None
        }
    }
}

fn detect_format(bytes: &[u8], ext: Option<&str>) -> Option<String> {
    if is_jpeg(bytes) {
        Some("JPEG".to_owned())
    } else if is_png(bytes) {
        Some("PNG".to_owned())
    } else if is_webp(bytes) {
        Some("WebP".to_owned())
    } else if is_gif(bytes) {
        Some("GIF".to_owned())
    } else if let Some(iso) = detect_isobmff_format(bytes) {
        Some(iso.to_owned())
    } else if is_tiff(bytes) {
        if ext.is_some_and(|e| e.eq_ignore_ascii_case("dng")) {
            Some("DNG".to_owned())
        } else {
            Some("TIFF".to_owned())
        }
    } else {
        format_from_extension(ext)
    }
}

fn format_from_extension(ext: Option<&str>) -> Option<String> {
    let ext = ext?.trim();
    if ext.is_empty() {
        return None;
    }
    Some(match ext.to_ascii_lowercase().as_str() {
        "jpg" | "jpeg" | "jpe" => "JPEG".to_owned(),
        "heic" | "heif" => "HEIC".to_owned(),
        "png" => "PNG".to_owned(),
        "webp" => "WebP".to_owned(),
        "gif" => "GIF".to_owned(),
        "avif" => "AVIF".to_owned(),
        "tif" | "tiff" => "TIFF".to_owned(),
        "dng" => "DNG".to_owned(),
        other => other.to_ascii_uppercase(),
    })
}

fn apply_orientation_dims(width: u32, height: u32, orientation: u16) -> (u32, u32) {
    if (5..=8).contains(&orientation) {
        (height, width)
    } else {
        (width, height)
    }
}

fn clean_text(raw: &str) -> Option<String> {
    let cleaned = raw
        .trim_matches(|c: char| c == '\0' || c.is_whitespace() || c.is_control())
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    (!cleaned.is_empty()).then_some(cleaned)
}

fn normalize_make(make: &str) -> &str {
    match make.to_ascii_uppercase().as_str() {
        "APPLE" => "Apple",
        "CANON" => "Canon",
        "FUJIFILM" => "Fujifilm",
        "SONY" => "Sony",
        "NIKON" | "NIKON CORPORATION" => "Nikon",
        "OLYMPUS" | "OLYMPUS CORPORATION" | "OLYMPUS IMAGING CORP." => "Olympus",
        "OM DIGITAL SOLUTIONS" => "OM System",
        "PANASONIC" => "Panasonic",
        "LEICA" | "LEICA CAMERA AG" => "Leica",
        "RICOH" | "RICOH IMAGING COMPANY, LTD." => "Ricoh",
        "PENTAX" | "PENTAX CORPORATION" => "Pentax",
        "HASSELBLAD" => "Hasselblad",
        "GOOGLE" => "Google",
        "SAMSUNG" => "Samsung",
        "SIGMA" => "Sigma",
        _ => make,
    }
}

/// Combines camera Make and Model without duplicating Make when Model already
/// starts with it.
pub(crate) fn format_camera(make: Option<&str>, model: Option<&str>) -> Option<String> {
    let make = make.and_then(clean_text);
    let model = model.and_then(clean_text);
    match (make, model) {
        (Some(make), Some(model)) => {
            let norm_make = normalize_make(&make);
            let model_lower = model.to_ascii_lowercase();
            let make_lower = norm_make.to_ascii_lowercase();
            let raw_make_lower = make.to_ascii_lowercase();
            let first_word = norm_make
                .split_whitespace()
                .next()
                .unwrap_or(norm_make)
                .to_ascii_lowercase();
            if model_lower.starts_with(&make_lower)
                || model_lower.starts_with(&raw_make_lower)
                || (!first_word.is_empty()
                    && model_lower
                        .strip_prefix(&first_word)
                        .is_some_and(|rest| rest.is_empty() || rest.starts_with([' ', '-', '_'])))
            {
                // Replace all-caps make prefix with normalized capitalization if it matches.
                if let Some(rest) = model
                    .get(..first_word.len())
                    .filter(|prefix| prefix.eq_ignore_ascii_case(norm_make))
                    .and_then(|_| model.get(first_word.len()..))
                {
                    Some(format!("{norm_make}{rest}"))
                } else {
                    Some(model)
                }
            } else {
                Some(format!("{norm_make} {model}"))
            }
        }
        (None, Some(model)) => Some(model),
        (Some(make), None) => Some(normalize_make(&make).to_owned()),
        (None, None) => None,
    }
}

fn format_lens(raw: Option<&str>) -> Option<String> {
    let text = clean_text(raw?)?;
    Some(text.replace(" f/", " ƒ/"))
}

fn format_focal_length(focal_35mm: Option<u32>, focal_optical: Option<f64>) -> Option<String> {
    if let Some(mm35) = focal_35mm.filter(|&v| v > 0 && v < 10_000) {
        return Some(format!("{mm35} mm"));
    }
    let mm = focal_optical.filter(|v| v.is_finite() && *v > 0.0 && *v < 10_000.0)?;
    if (mm - mm.round()).abs() < 0.05 {
        Some(format!("{:.0} mm", mm.round()))
    } else {
        Some(format!("{mm:.1} mm"))
    }
}

fn format_aperture(f_number: Option<f64>, apex_aperture: Option<f64>) -> Option<String> {
    let f = f_number
        .filter(|v| v.is_finite() && *v > 0.0 && *v < 256.0)
        .or_else(|| {
            let av = apex_aperture.filter(|v| v.is_finite() && *v >= -4.0 && *v <= 20.0)?;
            let derived = 2.0_f64.powf(av / 2.0);
            (derived.is_finite() && derived > 0.0 && derived < 256.0).then_some(derived)
        })?;
    let rounded = (f * 100.0).round() / 100.0;
    let formatted = format!("{rounded:.2}");
    let trimmed = formatted.trim_end_matches('0').trim_end_matches('.');
    Some(format!("ƒ/{trimmed}"))
}

fn format_shutter(exposure_time: Option<f64>, apex_shutter: Option<f64>) -> Option<String> {
    let t = exposure_time
        .filter(|v| v.is_finite() && *v > 0.0 && *v < 36_000.0)
        .or_else(|| {
            let tv = apex_shutter.filter(|v| v.is_finite() && *v >= -16.0 && *v <= 24.0)?;
            let derived = 2.0_f64.powf(-tv);
            (derived.is_finite() && derived > 0.0 && derived < 36_000.0).then_some(derived)
        })?;
    if t < 0.5 {
        let denom = (1.0 / t).round().max(1.0) as u64;
        Some(format!("1/{denom} s"))
    } else if (t - t.round()).abs() < 0.05 {
        Some(format!("{:.0} s", t.round()))
    } else {
        Some(format!("{t:.1} s"))
    }
}

fn format_exposure_bias(bias: Option<f64>) -> Option<String> {
    let b = bias.filter(|v| v.is_finite() && v.abs() >= 0.01 && v.abs() <= 20.0)?;
    Some(format!("{b:+.1} EV"))
}

fn format_white_balance(wb: Option<u16>) -> Option<String> {
    match wb? {
        0 => Some("Auto".to_owned()),
        1 => Some("Manual".to_owned()),
        _ => None,
    }
}

/// Formats an EXIF datetime string (`"YYYY:MM:DD HH:MM:SS"`) for display.
pub(crate) fn format_exif_datetime(raw: &str, twelve_hour: bool) -> Option<String> {
    let raw = clean_text(raw)?;
    let (date_part, time_part) = raw.split_once(' ').or_else(|| raw.split_once('T'))?;
    let mut d_parts = date_part.split([':', '-']);
    let year: i32 = d_parts.next()?.parse().ok()?;
    let month: u32 = d_parts.next()?.parse().ok()?;
    let day: u32 = d_parts.next()?.parse().ok()?;
    if !(1900..=2200).contains(&year) || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let mut t_parts = time_part.split(':');
    let hour: u32 = t_parts.next()?.parse().ok()?;
    let minute: u32 = t_parts.next()?.parse().ok()?;
    if hour > 23 || minute > 59 {
        return None;
    }
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let month_name = MONTHS[(month - 1) as usize];
    let time_str = if twelve_hour {
        let (h12, meridiem) = match hour {
            0 => (12, "AM"),
            1..=11 => (hour, "AM"),
            12 => (12, "PM"),
            _ => (hour - 12, "PM"),
        };
        format!("{h12}:{minute:02} {meridiem}")
    } else {
        format!("{hour:02}:{minute:02}")
    };
    Some(format!("{month_name} {day}, {year} · {time_str}"))
}

fn valid_gps(lat: f64, lon: f64) -> Option<(f64, f64)> {
    if !lat.is_finite()
        || !lon.is_finite()
        || !(-90.0..=90.0).contains(&lat)
        || !(-180.0..=180.0).contains(&lon)
    {
        return None;
    }
    Some((lat, lon))
}

// ============================================================================
// Color space & badge classification
// ============================================================================

fn classify_cicp(cicp: moxcms::CicpProfile) -> (Option<String>, Option<String>) {
    match cicp.transfer_characteristics {
        moxcms::TransferCharacteristics::Smpte2084 => {
            return (Some("HDR PQ".to_owned()), Some("HDR".to_owned()));
        }
        moxcms::TransferCharacteristics::Hlg => {
            return (Some("HDR HLG".to_owned()), Some("HDR".to_owned()));
        }
        _ => {}
    }
    match cicp.color_primaries {
        moxcms::CicpColorPrimaries::Smpte431 | moxcms::CicpColorPrimaries::Smpte432 => {
            (Some("Display P3".to_owned()), Some("P3".to_owned()))
        }
        moxcms::CicpColorPrimaries::Bt2020 => {
            (Some("Rec. 2020".to_owned()), Some("BT.2020".to_owned()))
        }
        moxcms::CicpColorPrimaries::Bt709 => (Some("sRGB".to_owned()), None),
        _ => (None, None),
    }
}

fn profile_description(profile: &moxcms::ColorProfile) -> Option<String> {
    let desc = profile.description.as_ref()?;
    match desc {
        moxcms::ProfileText::PlainString(s) => clean_text(s),
        moxcms::ProfileText::Localizable(items) => items
            .iter()
            .find(|item| item.language.eq_ignore_ascii_case("en"))
            .or_else(|| items.first())
            .and_then(|item| clean_text(&item.value)),
        moxcms::ProfileText::Description(d) => clean_text(&d.unicode_string)
            .or_else(|| clean_text(&d.ascii_string))
            .or_else(|| clean_text(&d.mac_string)),
    }
}

pub(crate) fn classify_profile_name(name: &str) -> (Option<String>, Option<String>) {
    let lower = name.to_ascii_lowercase();
    if lower.contains("2100") && lower.contains("pq")
        || lower.contains("2084")
        || lower.contains("hdr pq")
    {
        (Some("HDR PQ".to_owned()), Some("HDR".to_owned()))
    } else if lower.contains("2100") && lower.contains("hlg") || lower.contains("hlg") {
        (Some("HDR HLG".to_owned()), Some("HDR".to_owned()))
    } else if lower.contains("display p3")
        || lower.contains("dci-p3")
        || lower.contains("dci p3")
        || lower == "p3"
        || lower.contains(" p3")
    {
        (Some("Display P3".to_owned()), Some("P3".to_owned()))
    } else if lower.contains("2020") {
        (Some("Rec. 2020".to_owned()), Some("BT.2020".to_owned()))
    } else if lower.contains("adobe rgb") || lower.contains("adobergb") {
        (Some("Adobe RGB".to_owned()), Some("Adobe".to_owned()))
    } else if lower.contains("prophoto") {
        (Some("ProPhoto RGB".to_owned()), Some("ProPhoto".to_owned()))
    } else if lower.contains("srgb") || lower.contains("iec61966") || lower.contains("rec. 709") {
        (Some("sRGB".to_owned()), None)
    } else {
        (clean_text(name), None)
    }
}

fn classify_color_space(
    cicp: Option<moxcms::CicpProfile>,
    icc: Option<&[u8]>,
    icc_name_hint: Option<&str>,
    exif_color_space: Option<u16>,
) -> (Option<String>, Option<String>) {
    if let Some(cicp) = cicp {
        let (cs, badge) = classify_cicp(cicp);
        if cs.is_some() {
            return (cs, badge);
        }
    }
    if let Some(icc) = icc
        && !icc.is_empty()
        && let Ok(profile) =
            moxcms::ColorProfile::new_from_slice_with_options(icc, ICC_PARSING_OPTIONS)
    {
        if let Some(profile_cicp) = profile.cicp {
            let (cs, badge) = classify_cicp(profile_cicp);
            if cs.is_some() {
                return (cs, badge);
            }
        }
        if let Some(desc) = profile_description(&profile) {
            let (cs, badge) = classify_profile_name(&desc);
            if cs.is_some() {
                return (cs, badge);
            }
        }
    }
    if let Some(hint) = icc_name_hint {
        let (cs, badge) = classify_profile_name(hint);
        if cs.is_some() {
            return (cs, badge);
        }
    }
    if exif_color_space == Some(1) {
        return (Some("sRGB".to_owned()), None);
    }
    (Some("sRGB".to_owned()), None)
}

// ============================================================================
// Pure-Rust container scanners (JPEG, PNG, WebP)
// ============================================================================

struct JpegScan<'a> {
    exif: Option<&'a [u8]>,
    icc: Option<Vec<u8>>,
}

fn scan_jpeg(bytes: &[u8]) -> JpegScan<'_> {
    let mut exif = None;
    let mut icc_chunks: Vec<(u8, &[u8])> = Vec::new();
    let mut icc_total: Option<u8> = None;

    let mut pos = 2usize;
    while pos + 2 <= bytes.len() {
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;

        // End of image or start of entropy-coded scan data.
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        // Standalone markers with no payload length.
        if marker == 0x00 || marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if pos + 2 > bytes.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if seg_len < 2 {
            break;
        }
        let payload_start = pos + 2;
        let Some(next) = pos.checked_add(seg_len) else {
            break;
        };
        if next > bytes.len() {
            break;
        }
        let payload = &bytes[payload_start..next];

        if marker == 0xE1
            && exif.is_none()
            && let Some(tiff) = payload.strip_prefix(b"Exif\0\0")
        {
            exif = Some(tiff);
        } else if marker == 0xE2
            && let Some(rest) = payload.strip_prefix(b"ICC_PROFILE\0")
            && rest.len() >= 2
        {
            let seq = rest[0];
            let count = rest[1];
            if seq >= 1 && count >= 1 && seq <= count {
                icc_total = Some(count);
                icc_chunks.push((seq, &rest[2..]));
            }
        }
        pos = next;
    }

    let icc = icc_total.and_then(|total| {
        icc_chunks.sort_by_key(|(seq, _)| *seq);
        icc_chunks.dedup_by_key(|(seq, _)| *seq);
        if icc_chunks.len() != usize::from(total) {
            return None;
        }
        let total_len: usize = icc_chunks
            .iter()
            .try_fold(0usize, |acc, (_, chunk)| acc.checked_add(chunk.len()))?;
        if total_len == 0 || total_len > MAX_ICC_BYTES {
            return None;
        }
        let mut out = Vec::with_capacity(total_len);
        for (_, chunk) in icc_chunks {
            out.extend_from_slice(chunk);
        }
        Some(out)
    });

    JpegScan { exif, icc }
}

struct PngScan<'a> {
    dimensions: Option<(u32, u32)>,
    exif: Option<&'a [u8]>,
    icc_name: Option<String>,
}

fn scan_png(bytes: &[u8]) -> PngScan<'_> {
    let mut dimensions = None;
    let mut exif = None;
    let mut icc_name = None;

    let mut pos = 8usize;
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let kind = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let Some(data_end) = data_start.checked_add(len) else {
            break;
        };
        let Some(next) = data_end.checked_add(4) else {
            break;
        };
        if next > bytes.len() {
            break;
        }
        let payload = &bytes[data_start..data_end];
        match kind {
            b"IHDR" if payload.len() >= 8 && dimensions.is_none() => {
                let w = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                let h = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
                if w > 0 && h > 0 {
                    dimensions = Some((w, h));
                }
            }
            b"eXIf" if exif.is_none() => {
                exif = Some(payload);
            }
            b"iCCP" if icc_name.is_none() => {
                if let Some(nul) = payload.iter().position(|&b| b == 0)
                    && let Ok(name) = std::str::from_utf8(&payload[..nul])
                {
                    icc_name = clean_text(name);
                }
            }
            b"IEND" => break,
            _ => {}
        }
        pos = next;
    }

    PngScan {
        dimensions,
        exif,
        icc_name,
    }
}

struct WebpScan<'a> {
    exif: Option<&'a [u8]>,
    icc: Option<&'a [u8]>,
}

fn scan_webp(bytes: &[u8]) -> WebpScan<'_> {
    let mut exif = None;
    let mut icc = None;
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let fourcc = &bytes[pos..pos + 4];
        let len = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let data_start = pos + 8;
        let Some(data_end) = data_start.checked_add(len) else {
            break;
        };
        if data_end > bytes.len() {
            break;
        }
        let payload = &bytes[data_start..data_end];
        match fourcc {
            b"EXIF" if exif.is_none() => exif = Some(payload),
            b"ICCP" if icc.is_none() && payload.len() <= MAX_ICC_BYTES => icc = Some(payload),
            _ => {}
        }
        let padded = len.saturating_add(len & 1);
        let Some(next) = data_start.checked_add(padded) else {
            break;
        };
        pos = next;
    }
    WebpScan { exif, icc }
}

// ============================================================================
// Strictly bounds-checked pure-Rust TIFF / EXIF IFD reader
// ============================================================================

#[derive(Clone, Copy)]
enum Endian {
    Little,
    Big,
}

impl Endian {
    fn u16(self, bytes: &[u8]) -> Option<u16> {
        let arr: [u8; 2] = bytes.get(..2)?.try_into().ok()?;
        Some(match self {
            Endian::Little => u16::from_le_bytes(arr),
            Endian::Big => u16::from_be_bytes(arr),
        })
    }

    fn u32(self, bytes: &[u8]) -> Option<u32> {
        let arr: [u8; 4] = bytes.get(..4)?.try_into().ok()?;
        Some(match self {
            Endian::Little => u32::from_le_bytes(arr),
            Endian::Big => u32::from_be_bytes(arr),
        })
    }

    fn i32(self, bytes: &[u8]) -> Option<i32> {
        let arr: [u8; 4] = bytes.get(..4)?.try_into().ok()?;
        Some(match self {
            Endian::Little => i32::from_le_bytes(arr),
            Endian::Big => i32::from_be_bytes(arr),
        })
    }
}

#[derive(Default)]
struct RawExif {
    make: Option<String>,
    model: Option<String>,
    lens: Option<String>,
    orientation: Option<u16>,
    pixel_x: Option<u32>,
    pixel_y: Option<u32>,
    focal_35mm: Option<u32>,
    focal_optical: Option<f64>,
    f_number: Option<f64>,
    aperture_value: Option<f64>,
    exposure_time: Option<f64>,
    shutter_speed_value: Option<f64>,
    iso: Option<u32>,
    exposure_bias: Option<f64>,
    white_balance: Option<u16>,
    date_original: Option<String>,
    date_digitized: Option<String>,
    date_modified: Option<String>,
    color_space_tag: Option<u16>,
    gps_lat_ref: Option<String>,
    gps_lat: Option<[f64; 3]>,
    gps_lon_ref: Option<String>,
    gps_lon: Option<[f64; 3]>,
}

fn tiff_type_size(ty: u16) -> Option<usize> {
    match ty {
        1 | 2 | 6 | 7 => Some(1),
        3 | 8 => Some(2),
        4 | 9 | 11 => Some(4),
        5 | 10 | 12 => Some(8),
        _ => None,
    }
}

fn value_slice<'a>(tiff: &'a [u8], endian: Endian, entry: &'a [u8]) -> Option<&'a [u8]> {
    let ty = endian.u16(entry.get(2..4)?)?;
    let count = endian.u32(entry.get(4..8)?)? as usize;
    let unit = tiff_type_size(ty)?;
    let byte_len = count.checked_mul(unit)?;
    if byte_len == 0 || byte_len > 65_536 {
        return None;
    }
    if byte_len <= 4 {
        entry.get(8..8 + byte_len)
    } else {
        let offset = endian.u32(entry.get(8..12)?)? as usize;
        let end = offset.checked_add(byte_len)?;
        tiff.get(offset..end)
    }
}

fn read_ascii(tiff: &[u8], endian: Endian, entry: &[u8]) -> Option<String> {
    let ty = endian.u16(entry.get(2..4)?)?;
    if ty != 2 && ty != 7 {
        return None;
    }
    let slice = value_slice(tiff, endian, entry)?;
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    let text = std::str::from_utf8(&slice[..end]).ok()?;
    clean_text(text)
}

fn read_u16_or_u32(tiff: &[u8], endian: Endian, entry: &[u8]) -> Option<u32> {
    let ty = endian.u16(entry.get(2..4)?)?;
    let slice = value_slice(tiff, endian, entry)?;
    match ty {
        3 => endian.u16(slice).map(u32::from),
        4 => endian.u32(slice),
        _ => None,
    }
}

fn read_urational(tiff: &[u8], endian: Endian, entry: &[u8]) -> Option<f64> {
    let ty = endian.u16(entry.get(2..4)?)?;
    let slice = value_slice(tiff, endian, entry)?;
    match ty {
        5 => {
            let num = endian.u32(slice.get(0..4)?)?;
            let den = endian.u32(slice.get(4..8)?)?;
            (den != 0).then_some(f64::from(num) / f64::from(den))
        }
        10 => {
            let num = endian.i32(slice.get(0..4)?)?;
            let den = endian.i32(slice.get(4..8)?)?;
            (den != 0).then_some(f64::from(num) / f64::from(den))
        }
        _ => None,
    }
}

fn read_srational(tiff: &[u8], endian: Endian, entry: &[u8]) -> Option<f64> {
    let ty = endian.u16(entry.get(2..4)?)?;
    let slice = value_slice(tiff, endian, entry)?;
    match ty {
        10 => {
            let num = endian.i32(slice.get(0..4)?)?;
            let den = endian.i32(slice.get(4..8)?)?;
            (den != 0).then_some(f64::from(num) / f64::from(den))
        }
        5 => {
            let num = endian.u32(slice.get(0..4)?)?;
            let den = endian.u32(slice.get(4..8)?)?;
            (den != 0).then_some(f64::from(num) / f64::from(den))
        }
        _ => None,
    }
}

fn read_urational_3(tiff: &[u8], endian: Endian, entry: &[u8]) -> Option<[f64; 3]> {
    let ty = endian.u16(entry.get(2..4)?)?;
    if ty != 5 {
        return None;
    }
    let slice = value_slice(tiff, endian, entry)?;
    if slice.len() < 24 {
        return None;
    }
    let mut out = [0.0; 3];
    for (i, slot) in out.iter_mut().enumerate() {
        let base = i * 8;
        let num = endian.u32(slice.get(base..base + 4)?)?;
        let den = endian.u32(slice.get(base + 4..base + 8)?)?;
        if den == 0 {
            return None;
        }
        *slot = f64::from(num) / f64::from(den);
    }
    Some(out)
}

#[derive(Clone, Copy)]
enum IfdKind {
    Ifd0,
    Exif,
    Gps,
}

fn parse_tiff_exif(tiff: &[u8]) -> RawExif {
    let mut out = RawExif::default();
    if tiff.len() < 8 {
        return out;
    }
    let endian = match &tiff[0..2] {
        b"II" => Endian::Little,
        b"MM" => Endian::Big,
        _ => return out,
    };
    if endian.u16(&tiff[2..4]) != Some(42) {
        return out;
    }
    let Some(ifd0_offset) = endian.u32(&tiff[4..8]).map(|v| v as usize) else {
        return out;
    };
    let mut visited = HashSet::new();
    walk_ifd(
        tiff,
        endian,
        ifd0_offset,
        IfdKind::Ifd0,
        0,
        &mut visited,
        &mut out,
    );
    out
}

fn walk_ifd(
    tiff: &[u8],
    endian: Endian,
    offset: usize,
    kind: IfdKind,
    depth: usize,
    visited: &mut HashSet<usize>,
    out: &mut RawExif,
) {
    if depth >= MAX_IFD_DEPTH || !visited.insert(offset) {
        return;
    }
    let Some(count_slice) = offset.checked_add(2).and_then(|end| tiff.get(offset..end)) else {
        return;
    };
    let Some(raw_count) = endian.u16(count_slice).map(usize::from) else {
        return;
    };
    let count = raw_count.min(MAX_IFD_ENTRIES);
    let mut exif_ptr = None;
    let mut gps_ptr = None;

    for i in 0..count {
        let Some(entry_start) = offset
            .checked_add(2)
            .and_then(|base| base.checked_add(i.checked_mul(12)?))
        else {
            break;
        };
        let Some(entry) = entry_start
            .checked_add(12)
            .and_then(|end| tiff.get(entry_start..end))
        else {
            break;
        };
        let Some(tag) = endian.u16(&entry[0..2]) else {
            break;
        };
        match kind {
            IfdKind::Ifd0 => match tag {
                0x010F => out.make = out.make.take().or_else(|| read_ascii(tiff, endian, entry)),
                0x0110 => out.model = out.model.take().or_else(|| read_ascii(tiff, endian, entry)),
                0x0112 => {
                    out.orientation = out.orientation.or_else(|| {
                        read_u16_or_u32(tiff, endian, entry)
                            .and_then(|v| u16::try_from(v).ok())
                            .filter(|v| (1..=8).contains(v))
                    });
                }
                0x0132 => {
                    out.date_modified = out
                        .date_modified
                        .take()
                        .or_else(|| read_ascii(tiff, endian, entry));
                }
                0x8769 => exif_ptr = read_u16_or_u32(tiff, endian, entry).map(|v| v as usize),
                0x8825 => gps_ptr = read_u16_or_u32(tiff, endian, entry).map(|v| v as usize),
                _ => {}
            },
            IfdKind::Exif => match tag {
                0x829A => {
                    out.exposure_time = out
                        .exposure_time
                        .or_else(|| read_urational(tiff, endian, entry))
                }
                0x829D => {
                    out.f_number = out.f_number.or_else(|| read_urational(tiff, endian, entry))
                }
                0x8827 => {
                    out.iso = out
                        .iso
                        .or_else(|| read_u16_or_u32(tiff, endian, entry).filter(|&v| v > 0));
                }
                0x9003 => {
                    out.date_original = out
                        .date_original
                        .take()
                        .or_else(|| read_ascii(tiff, endian, entry));
                }
                0x9004 => {
                    out.date_digitized = out
                        .date_digitized
                        .take()
                        .or_else(|| read_ascii(tiff, endian, entry));
                }
                0x9201 => {
                    out.shutter_speed_value = out
                        .shutter_speed_value
                        .or_else(|| read_srational(tiff, endian, entry));
                }
                0x9202 => {
                    out.aperture_value = out
                        .aperture_value
                        .or_else(|| read_urational(tiff, endian, entry));
                }
                0x9204 => {
                    out.exposure_bias = out
                        .exposure_bias
                        .or_else(|| read_srational(tiff, endian, entry));
                }
                0x920A => {
                    out.focal_optical = out
                        .focal_optical
                        .or_else(|| read_urational(tiff, endian, entry));
                }
                0xA001 => {
                    out.color_space_tag = out.color_space_tag.or_else(|| {
                        read_u16_or_u32(tiff, endian, entry).and_then(|v| u16::try_from(v).ok())
                    });
                }
                0xA002 => {
                    out.pixel_x = out
                        .pixel_x
                        .or_else(|| read_u16_or_u32(tiff, endian, entry).filter(|&v| v > 0));
                }
                0xA003 => {
                    out.pixel_y = out
                        .pixel_y
                        .or_else(|| read_u16_or_u32(tiff, endian, entry).filter(|&v| v > 0));
                }
                0xA403 => {
                    out.white_balance = out.white_balance.or_else(|| {
                        read_u16_or_u32(tiff, endian, entry).and_then(|v| u16::try_from(v).ok())
                    });
                }
                0xA405 => {
                    out.focal_35mm = out
                        .focal_35mm
                        .or_else(|| read_u16_or_u32(tiff, endian, entry).filter(|&v| v > 0));
                }
                0xA434 => out.lens = out.lens.take().or_else(|| read_ascii(tiff, endian, entry)),
                _ => {}
            },
            IfdKind::Gps => match tag {
                0x0001 => {
                    out.gps_lat_ref = out
                        .gps_lat_ref
                        .take()
                        .or_else(|| read_ascii(tiff, endian, entry));
                }
                0x0002 => {
                    out.gps_lat = out
                        .gps_lat
                        .or_else(|| read_urational_3(tiff, endian, entry))
                }
                0x0003 => {
                    out.gps_lon_ref = out
                        .gps_lon_ref
                        .take()
                        .or_else(|| read_ascii(tiff, endian, entry));
                }
                0x0004 => {
                    out.gps_lon = out
                        .gps_lon
                        .or_else(|| read_urational_3(tiff, endian, entry))
                }
                _ => {}
            },
        }
    }

    if let Some(ptr) = exif_ptr {
        walk_ifd(tiff, endian, ptr, IfdKind::Exif, depth + 1, visited, out);
    }
    if let Some(ptr) = gps_ptr {
        walk_ifd(tiff, endian, ptr, IfdKind::Gps, depth + 1, visited, out);
    }
}

fn dms_to_decimal(dms: [f64; 3], reference: Option<&str>, negative_ref: char) -> f64 {
    let mut value = dms[0] + dms[1] / 60.0 + dms[2] / 3600.0;
    if reference.is_some_and(|r| r.eq_ignore_ascii_case(&negative_ref.to_string())) {
        value = -value.abs();
    }
    value
}

fn apply_tiff_exif(info: &mut PhotoExif, raw: RawExif) {
    if info.width.is_none()
        && info.height.is_none()
        && let (Some(w), Some(h)) = (raw.pixel_x, raw.pixel_y)
    {
        let (ow, oh) = apply_orientation_dims(w, h, raw.orientation.unwrap_or(1));
        info.width = Some(ow);
        info.height = Some(oh);
    }
    info.camera = format_camera(raw.make.as_deref(), raw.model.as_deref());
    info.lens = format_lens(raw.lens.as_deref());
    info.focal_length = format_focal_length(raw.focal_35mm, raw.focal_optical);
    info.aperture = format_aperture(raw.f_number, raw.aperture_value);
    info.shutter = format_shutter(raw.exposure_time, raw.shutter_speed_value);
    info.iso = raw.iso;
    info.exposure_bias = format_exposure_bias(raw.exposure_bias);
    info.white_balance = format_white_balance(raw.white_balance);
    let twelve = crate::util::twelve_hour_clock();
    info.captured = raw
        .date_original
        .as_deref()
        .or(raw.date_digitized.as_deref())
        .or(raw.date_modified.as_deref())
        .and_then(|dt| format_exif_datetime(dt, twelve));
    if let (Some(lat_dms), Some(lon_dms)) = (raw.gps_lat, raw.gps_lon) {
        let lat = dms_to_decimal(lat_dms, raw.gps_lat_ref.as_deref(), 'S');
        let lon = dms_to_decimal(lon_dms, raw.gps_lon_ref.as_deref(), 'W');
        info.gps = valid_gps(lat, lon);
    }
}

// ============================================================================
// macOS ImageIO reader (HEIC/HEIF/JPEG/PNG/TIFF/DNG without pixel decode)
// ============================================================================

#[cfg(target_os = "macos")]
mod macos_imageio {
    use std::ffi::{c_char, c_void};
    use std::os::unix::ffi::OsStrExt as _;
    use std::path::Path;
    use std::ptr;

    use super::*;

    const CF_NUMBER_SINT64_TYPE: isize = 4;
    const CF_NUMBER_FLOAT64_TYPE: isize = 6;
    const CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;

    #[link(name = "ImageIO", kind = "framework")]
    unsafe extern "C" {
        static kCGImagePropertyPixelWidth: *const c_void;
        static kCGImagePropertyPixelHeight: *const c_void;
        static kCGImagePropertyOrientation: *const c_void;
        static kCGImagePropertyProfileName: *const c_void;
        static kCGImagePropertyTIFFDictionary: *const c_void;
        static kCGImagePropertyExifDictionary: *const c_void;
        static kCGImagePropertyGPSDictionary: *const c_void;

        static kCGImagePropertyTIFFMake: *const c_void;
        static kCGImagePropertyTIFFModel: *const c_void;
        static kCGImagePropertyTIFFDateTime: *const c_void;

        static kCGImagePropertyExifLensModel: *const c_void;
        static kCGImagePropertyExifFocalLenIn35mmFilm: *const c_void;
        static kCGImagePropertyExifFocalLength: *const c_void;
        static kCGImagePropertyExifFNumber: *const c_void;
        static kCGImagePropertyExifApertureValue: *const c_void;
        static kCGImagePropertyExifExposureTime: *const c_void;
        static kCGImagePropertyExifShutterSpeedValue: *const c_void;
        static kCGImagePropertyExifISOSpeedRatings: *const c_void;
        static kCGImagePropertyExifExposureBiasValue: *const c_void;
        static kCGImagePropertyExifWhiteBalance: *const c_void;
        static kCGImagePropertyExifDateTimeOriginal: *const c_void;
        static kCGImagePropertyExifDateTimeDigitized: *const c_void;

        static kCGImagePropertyGPSLatitude: *const c_void;
        static kCGImagePropertyGPSLatitudeRef: *const c_void;
        static kCGImagePropertyGPSLongitude: *const c_void;
        static kCGImagePropertyGPSLongitudeRef: *const c_void;

        fn CGImageSourceCreateWithURL(url: *const c_void, options: *const c_void) -> *mut c_void;
        fn CGImageSourceGetType(isrc: *mut c_void) -> *const c_void;
        fn CGImageSourceCopyPropertiesAtIndex(
            isrc: *mut c_void,
            index: usize,
            options: *const c_void,
        ) -> *mut c_void;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFRelease(cf: *const c_void);
        fn CFGetTypeID(cf: *const c_void) -> usize;
        fn CFNumberGetTypeID() -> usize;
        fn CFStringGetTypeID() -> usize;
        fn CFDictionaryGetTypeID() -> usize;
        fn CFArrayGetTypeID() -> usize;
        fn CFURLCreateFromFileSystemRepresentation(
            allocator: *const c_void,
            buffer: *const u8,
            buf_len: isize,
            is_directory: u8,
        ) -> *mut c_void;
        fn CFDictionaryGetValue(the_dict: *const c_void, key: *const c_void) -> *const c_void;
        fn CFNumberGetValue(number: *const c_void, the_type: isize, value_ptr: *mut c_void) -> u8;
        fn CFStringGetLength(the_string: *const c_void) -> isize;
        fn CFStringGetMaximumSizeForEncoding(length: isize, encoding: u32) -> isize;
        fn CFStringGetCString(
            the_string: *const c_void,
            buffer: *mut c_char,
            buffer_size: isize,
            encoding: u32,
        ) -> u8;
        fn CFArrayGetCount(the_array: *const c_void) -> isize;
        fn CFArrayGetValueAtIndex(the_array: *const c_void, idx: isize) -> *const c_void;
    }

    struct CfRef(*mut c_void);

    impl CfRef {
        fn new(ptr: *mut c_void) -> Option<Self> {
            // Not `then_some`: it would build `Self(NULL)` and drop it.
            if ptr.is_null() { None } else { Some(Self(ptr)) }
        }

        fn as_ptr(&self) -> *mut c_void {
            self.0
        }
    }

    impl Drop for CfRef {
        fn drop(&mut self) {
            // SAFETY: `self.0` is an owned non-null CoreFoundation object.
            unsafe { CFRelease(self.0.cast_const()) };
        }
    }

    unsafe fn cf_string(cf: *const c_void) -> Option<String> {
        if cf.is_null() {
            return None;
        }
        // SAFETY: `cf` is a valid CoreFoundation object.
        if unsafe { CFGetTypeID(cf) != CFStringGetTypeID() } {
            return None;
        }
        // SAFETY: Verified `cf` is a `CFStringRef`.
        let len = unsafe { CFStringGetLength(cf) };
        if len <= 0 {
            return None;
        }
        // SAFETY: Computes upper bound in UTF-8 bytes including NUL terminator.
        let max_size = unsafe { CFStringGetMaximumSizeForEncoding(len, CF_STRING_ENCODING_UTF8) }
            .checked_add(1)?;
        let cap = usize::try_from(max_size).ok()?;
        let mut buf = vec![0u8; cap];
        // SAFETY: `buf` has length `max_size`.
        let ok = unsafe {
            CFStringGetCString(
                cf,
                buf.as_mut_ptr().cast(),
                max_size,
                CF_STRING_ENCODING_UTF8,
            )
        };
        if ok == 0 {
            return None;
        }
        let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        let text = std::str::from_utf8(&buf[..nul]).ok()?;
        clean_text(text)
    }

    unsafe fn cf_i64(cf: *const c_void) -> Option<i64> {
        if cf.is_null() {
            return None;
        }
        // SAFETY: `cf` is a valid CoreFoundation object.
        if unsafe { CFGetTypeID(cf) != CFNumberGetTypeID() } {
            return None;
        }
        let mut out: i64 = 0;
        // SAFETY: Verified `cf` is a `CFNumberRef`.
        let ok = unsafe { CFNumberGetValue(cf, CF_NUMBER_SINT64_TYPE, (&raw mut out).cast()) };
        (ok != 0).then_some(out)
    }

    unsafe fn cf_f64(cf: *const c_void) -> Option<f64> {
        if cf.is_null() {
            return None;
        }
        // SAFETY: `cf` is a valid CoreFoundation object.
        if unsafe { CFGetTypeID(cf) != CFNumberGetTypeID() } {
            return None;
        }
        let mut out: f64 = 0.0;
        // SAFETY: Verified `cf` is a `CFNumberRef`.
        let ok = unsafe { CFNumberGetValue(cf, CF_NUMBER_FLOAT64_TYPE, (&raw mut out).cast()) };
        (ok != 0 && out.is_finite()).then_some(out)
    }

    unsafe fn dict_val(dict: *const c_void, key: *const c_void) -> *const c_void {
        if dict.is_null() || key.is_null() {
            return ptr::null();
        }
        // SAFETY: Caller passes a valid `CFDictionaryRef` and `CFStringRef`.
        unsafe { CFDictionaryGetValue(dict, key) }
    }

    unsafe fn dict_subdict(dict: *const c_void, key: *const c_void) -> Option<*const c_void> {
        // SAFETY: `dict` is a valid `CFDictionaryRef`.
        let val = unsafe { dict_val(dict, key) };
        if val.is_null() {
            return None;
        }
        // SAFETY: `val` is a non-null CoreFoundation object.
        (unsafe { CFGetTypeID(val) == CFDictionaryGetTypeID() }).then_some(val)
    }

    unsafe fn dict_str(dict: *const c_void, key: *const c_void) -> Option<String> {
        // SAFETY: `dict` is a valid `CFDictionaryRef`.
        let val = unsafe { dict_val(dict, key) };
        unsafe { cf_string(val) }
    }

    unsafe fn dict_u32(dict: *const c_void, key: *const c_void) -> Option<u32> {
        // SAFETY: `dict` is a valid `CFDictionaryRef`.
        let val = unsafe { dict_val(dict, key) };
        unsafe { cf_i64(val) }.and_then(|v| u32::try_from(v).ok())
    }

    unsafe fn dict_f64(dict: *const c_void, key: *const c_void) -> Option<f64> {
        // SAFETY: `dict` is a valid `CFDictionaryRef`.
        let val = unsafe { dict_val(dict, key) };
        unsafe { cf_f64(val) }
    }

    unsafe fn dict_first_iso(dict: *const c_void, key: *const c_void) -> Option<u32> {
        // SAFETY: `dict` is a valid `CFDictionaryRef`.
        let val = unsafe { dict_val(dict, key) };
        if val.is_null() {
            return None;
        }
        // SAFETY: `val` is a non-null CoreFoundation object.
        let type_id = unsafe { CFGetTypeID(val) };
        if type_id == unsafe { CFArrayGetTypeID() } {
            // SAFETY: Verified `val` is a `CFArrayRef`.
            let count = unsafe { CFArrayGetCount(val) };
            if count <= 0 {
                return None;
            }
            // SAFETY: Index 0 is within bounds (`count > 0`).
            let first = unsafe { CFArrayGetValueAtIndex(val, 0) };
            unsafe { cf_i64(first) }
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| v > 0)
        } else {
            unsafe { cf_i64(val) }
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| v > 0)
        }
    }

    fn format_from_uti(uti: &str) -> Option<String> {
        match uti {
            "public.jpeg" | "public.jpeg-2000" => Some("JPEG".to_owned()),
            "public.heic" | "public.heif" | "public.heif-standard" => Some("HEIC".to_owned()),
            "public.png" => Some("PNG".to_owned()),
            "org.webmproject.webp" => Some("WebP".to_owned()),
            "com.compuserve.gif" => Some("GIF".to_owned()),
            "public.avif" => Some("AVIF".to_owned()),
            "public.tiff" => Some("TIFF".to_owned()),
            "com.adobe.raw-image" => Some("DNG".to_owned()),
            _ => None,
        }
    }

    pub(super) fn read_via_imageio(path: &Path, file_size: Option<u64>) -> Option<PhotoExif> {
        let raw_bytes = path.as_os_str().as_bytes();
        let len = isize::try_from(raw_bytes.len()).ok()?;
        if len == 0 {
            return None;
        }

        objc2::rc::autoreleasepool(|_pool| {
            // SAFETY: `raw_bytes` is a valid POSIX path slice of length `len`.
            let url = CfRef::new(unsafe {
                CFURLCreateFromFileSystemRepresentation(ptr::null(), raw_bytes.as_ptr(), len, 0)
            })?;
            // SAFETY: `url` is a valid `CFURLRef`.
            let src = CfRef::new(unsafe {
                CGImageSourceCreateWithURL(url.as_ptr().cast_const(), ptr::null())
            })?;
            // SAFETY: `src` is a valid `CGImageSourceRef`.
            let uti = unsafe { cf_string(CGImageSourceGetType(src.as_ptr())) };
            // SAFETY: `src` is a valid `CGImageSourceRef`.
            let props = CfRef::new(unsafe {
                CGImageSourceCopyPropertiesAtIndex(src.as_ptr(), 0, ptr::null())
            })?;
            let root = props.as_ptr().cast_const();

            let mut info = PhotoExif {
                file_size,
                format: uti.as_deref().and_then(format_from_uti),
                ..Default::default()
            };

            // SAFETY: `root` is a valid `CFDictionaryRef` and keys are ImageIO constants.
            let raw_w = unsafe { dict_u32(root, kCGImagePropertyPixelWidth) };
            let raw_h = unsafe { dict_u32(root, kCGImagePropertyPixelHeight) };
            let orient = unsafe { dict_u32(root, kCGImagePropertyOrientation) }
                .and_then(|v| u16::try_from(v).ok())
                .filter(|v| (1..=8).contains(v))
                .unwrap_or(1);
            if let (Some(w), Some(h)) = (raw_w, raw_h)
                && w > 0
                && h > 0
            {
                let (ow, oh) = apply_orientation_dims(w, h, orient);
                info.width = Some(ow);
                info.height = Some(oh);
            }

            // SAFETY: `root` is a valid `CFDictionaryRef`.
            let profile_name = unsafe { dict_str(root, kCGImagePropertyProfileName) };

            let mut make = None;
            let mut model = None;
            let mut tiff_date = None;
            if let Some(tiff) = unsafe { dict_subdict(root, kCGImagePropertyTIFFDictionary) } {
                make = unsafe { dict_str(tiff, kCGImagePropertyTIFFMake) };
                model = unsafe { dict_str(tiff, kCGImagePropertyTIFFModel) };
                tiff_date = unsafe { dict_str(tiff, kCGImagePropertyTIFFDateTime) };
            }
            info.camera = format_camera(make.as_deref(), model.as_deref());

            if let Some(exif) = unsafe { dict_subdict(root, kCGImagePropertyExifDictionary) } {
                let lens = unsafe { dict_str(exif, kCGImagePropertyExifLensModel) };
                info.lens = format_lens(lens.as_deref());
                let f35 = unsafe { dict_u32(exif, kCGImagePropertyExifFocalLenIn35mmFilm) };
                let f_opt = unsafe { dict_f64(exif, kCGImagePropertyExifFocalLength) };
                info.focal_length = format_focal_length(f35, f_opt);
                let f_num = unsafe { dict_f64(exif, kCGImagePropertyExifFNumber) };
                let av = unsafe { dict_f64(exif, kCGImagePropertyExifApertureValue) };
                info.aperture = format_aperture(f_num, av);
                let exp = unsafe { dict_f64(exif, kCGImagePropertyExifExposureTime) };
                let tv = unsafe { dict_f64(exif, kCGImagePropertyExifShutterSpeedValue) };
                info.shutter = format_shutter(exp, tv);
                info.iso = unsafe { dict_first_iso(exif, kCGImagePropertyExifISOSpeedRatings) };
                let bias = unsafe { dict_f64(exif, kCGImagePropertyExifExposureBiasValue) };
                info.exposure_bias = format_exposure_bias(bias);
                let wb = unsafe { dict_u32(exif, kCGImagePropertyExifWhiteBalance) }
                    .and_then(|v| u16::try_from(v).ok());
                info.white_balance = format_white_balance(wb);
                let orig = unsafe { dict_str(exif, kCGImagePropertyExifDateTimeOriginal) };
                let digi = unsafe { dict_str(exif, kCGImagePropertyExifDateTimeDigitized) };
                let twelve = crate::util::twelve_hour_clock();
                info.captured = orig
                    .as_deref()
                    .or(digi.as_deref())
                    .or(tiff_date.as_deref())
                    .and_then(|dt| format_exif_datetime(dt, twelve));
            } else if let Some(dt) = tiff_date.as_deref() {
                info.captured = format_exif_datetime(dt, crate::util::twelve_hour_clock());
            }

            if let Some(gps) = unsafe { dict_subdict(root, kCGImagePropertyGPSDictionary) } {
                let lat = unsafe { dict_f64(gps, kCGImagePropertyGPSLatitude) };
                let lat_ref = unsafe { dict_str(gps, kCGImagePropertyGPSLatitudeRef) };
                let lon = unsafe { dict_f64(gps, kCGImagePropertyGPSLongitude) };
                let lon_ref = unsafe { dict_str(gps, kCGImagePropertyGPSLongitudeRef) };
                if let (Some(mut lat), Some(mut lon)) = (lat, lon) {
                    if lat_ref
                        .as_deref()
                        .is_some_and(|r| r.eq_ignore_ascii_case("S"))
                    {
                        lat = -lat.abs();
                    }
                    if lon_ref
                        .as_deref()
                        .is_some_and(|r| r.eq_ignore_ascii_case("W"))
                    {
                        lon = -lon.abs();
                    }
                    info.gps = valid_gps(lat, lon);
                }
            }

            let (cs, badge) = if let Some(name) = profile_name.as_deref() {
                classify_profile_name(name)
            } else {
                (Some("sRGB".to_owned()), None)
            };
            info.color_space = cs;
            info.color_badge = badge;

            Some(info)
        })
    }
}

/// Injects an EXIF APP1 block (and optional ICC APP2 block) into an existing
/// JPEG buffer right after its `FF D8` SOI marker. Used by tests and the demo
/// viewer fixture so real EXIF/GPS/color-profile metadata travels through the
/// full production pipeline.
#[cfg(any(test, feature = "demo"))]
pub(crate) fn inject_jpeg_metadata(
    jpeg: &[u8],
    tiff_exif: Option<&[u8]>,
    icc_profile: Option<&[u8]>,
) -> Vec<u8> {
    assert!(is_jpeg(jpeg), "expected valid JPEG starting with SOI");
    let mut out = Vec::with_capacity(
        jpeg.len()
            + tiff_exif.map_or(0, |b| b.len() + 10)
            + icc_profile.map_or(0, |b| b.len() + 20),
    );
    out.extend_from_slice(&jpeg[..2]);
    if let Some(tiff) = tiff_exif {
        let payload_len = 6 + tiff.len();
        assert!(payload_len + 2 <= u16::MAX as usize);
        out.extend_from_slice(&[0xFF, 0xE1]);
        out.extend_from_slice(&((payload_len + 2) as u16).to_be_bytes());
        out.extend_from_slice(b"Exif\0\0");
        out.extend_from_slice(tiff);
    }
    if let Some(icc) = icc_profile {
        const CHUNK_CAP: usize = 60_000;
        let chunks: Vec<&[u8]> = icc.chunks(CHUNK_CAP).collect();
        let count = chunks.len() as u8;
        for (idx, chunk) in chunks.into_iter().enumerate() {
            let payload_len = 12 + 2 + chunk.len();
            out.extend_from_slice(&[0xFF, 0xE2]);
            out.extend_from_slice(&((payload_len + 2) as u16).to_be_bytes());
            out.extend_from_slice(b"ICC_PROFILE\0");
            out.push((idx + 1) as u8);
            out.push(count);
            out.extend_from_slice(chunk);
        }
    }
    out.extend_from_slice(&jpeg[2..]);
    out
}

#[cfg(any(test, feature = "demo"))]
pub(crate) type SampleGpsDms = (char, [(u32, u32); 3], char, [(u32, u32); 3]);

/// Builds a compact little-endian TIFF EXIF block for tests and demo fixtures.
#[cfg(any(test, feature = "demo"))]
pub(crate) struct SampleExif<'a> {
    pub make: &'a str,
    pub model: &'a str,
    pub lens: &'a str,
    pub focal_35mm: u16,
    pub focal_mm: (u32, u32),
    pub f_number: (u32, u32),
    pub exposure_time: (u32, u32),
    pub iso: u16,
    pub datetime_original: &'a str,
    pub gps: Option<SampleGpsDms>,
}

#[cfg(any(test, feature = "demo"))]
pub(crate) fn build_sample_tiff(sample: &SampleExif<'_>) -> Vec<u8> {
    struct Entry {
        tag: u16,
        ty: u16,
        count: u32,
        data: Vec<u8>,
    }

    fn ascii_entry(tag: u16, value: &str) -> Entry {
        let mut data = value.as_bytes().to_vec();
        data.push(0);
        Entry {
            tag,
            ty: 2,
            count: data.len() as u32,
            data,
        }
    }
    fn short_entry(tag: u16, value: u16) -> Entry {
        Entry {
            tag,
            ty: 3,
            count: 1,
            data: value.to_le_bytes().to_vec(),
        }
    }
    fn long_entry(tag: u16, value: u32) -> Entry {
        Entry {
            tag,
            ty: 4,
            count: 1,
            data: value.to_le_bytes().to_vec(),
        }
    }
    fn rat_entry(tag: u16, num: u32, den: u32) -> Entry {
        let mut data = Vec::with_capacity(8);
        data.extend_from_slice(&num.to_le_bytes());
        data.extend_from_slice(&den.to_le_bytes());
        Entry {
            tag,
            ty: 5,
            count: 1,
            data,
        }
    }
    fn rat3_entry(tag: u16, vals: [(u32, u32); 3]) -> Entry {
        let mut data = Vec::with_capacity(24);
        for (num, den) in vals {
            data.extend_from_slice(&num.to_le_bytes());
            data.extend_from_slice(&den.to_le_bytes());
        }
        Entry {
            tag,
            ty: 5,
            count: 3,
            data,
        }
    }

    fn write_ifd(buf: &mut Vec<u8>, entries: &[Entry]) -> usize {
        let start = buf.len();
        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        let mut patch_positions = Vec::new();
        for e in entries {
            buf.extend_from_slice(&e.tag.to_le_bytes());
            buf.extend_from_slice(&e.ty.to_le_bytes());
            buf.extend_from_slice(&e.count.to_le_bytes());
            if e.data.len() <= 4 {
                let mut inline = [0u8; 4];
                inline[..e.data.len()].copy_from_slice(&e.data);
                buf.extend_from_slice(&inline);
            } else {
                patch_positions.push((buf.len(), &e.data));
                buf.extend_from_slice(&0u32.to_le_bytes());
            }
        }
        // Next IFD offset = 0
        buf.extend_from_slice(&0u32.to_le_bytes());
        for (pos, data) in patch_positions {
            let offset = buf.len() as u32;
            buf[pos..pos + 4].copy_from_slice(&offset.to_le_bytes());
            buf.extend_from_slice(data);
            if buf.len() % 2 == 1 {
                buf.push(0);
            }
        }
        start
    }

    let mut buf = Vec::new();
    // TIFF header: II, 42, IFD0 offset = 8
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());

    let mut ifd0 = vec![
        ascii_entry(0x010F, sample.make),
        ascii_entry(0x0110, sample.model),
        short_entry(0x0112, 1),
        long_entry(0x8769, 0), // ExifIFD pointer patched below
    ];
    if sample.gps.is_some() {
        ifd0.push(long_entry(0x8825, 0)); // GPSIFD pointer patched below
    }
    let ifd0_start = write_ifd(&mut buf, &ifd0);

    let exif_entries = vec![
        rat_entry(0x829A, sample.exposure_time.0, sample.exposure_time.1),
        rat_entry(0x829D, sample.f_number.0, sample.f_number.1),
        short_entry(0x8827, sample.iso),
        ascii_entry(0x9003, sample.datetime_original),
        rat_entry(0x920A, sample.focal_mm.0, sample.focal_mm.1),
        short_entry(0xA403, 0),
        short_entry(0xA405, sample.focal_35mm),
        ascii_entry(0xA434, sample.lens),
    ];
    let exif_start = write_ifd(&mut buf, &exif_entries) as u32;
    // Patch ExifIFD pointer (entry index 3 in IFD0).
    let exif_ptr_pos = ifd0_start + 2 + 3 * 12 + 8;
    buf[exif_ptr_pos..exif_ptr_pos + 4].copy_from_slice(&exif_start.to_le_bytes());

    if let Some((lat_ref, lat, lon_ref, lon)) = sample.gps {
        let lat_s = lat_ref.to_string();
        let lon_s = lon_ref.to_string();
        let gps_entries = vec![
            ascii_entry(0x0001, &lat_s),
            rat3_entry(0x0002, lat),
            ascii_entry(0x0003, &lon_s),
            rat3_entry(0x0004, lon),
        ];
        let gps_start = write_ifd(&mut buf, &gps_entries) as u32;
        let gps_ptr_pos = ifd0_start + 2 + 4 * 12 + 8;
        buf[gps_ptr_pos..gps_ptr_pos + 4].copy_from_slice(&gps_start.to_le_bytes());
    }

    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_jpeg(width: u32, height: u32) -> Vec<u8> {
        let mut out = Cursor::new(Vec::new());
        image::RgbImage::from_pixel(width, height, image::Rgb([30, 80, 140]))
            .write_to(&mut out, image::ImageFormat::Jpeg)
            .expect("encodes jpeg");
        out.into_inner()
    }

    fn png_with_cicp(width: u32, height: u32, cicp: [u8; 4]) -> Vec<u8> {
        let mut out = Cursor::new(Vec::new());
        image::RgbImage::from_pixel(width, height, image::Rgb([20, 40, 60]))
            .write_to(&mut out, image::ImageFormat::Png)
            .expect("encodes png");
        let raw = out.into_inner();
        // Insert cICP chunk immediately after IHDR (offset 8 + 25 = 33).
        let mut result = Vec::with_capacity(raw.len() + 16);
        result.extend_from_slice(&raw[..33]);
        result.extend_from_slice(&4u32.to_be_bytes());
        result.extend_from_slice(b"cICP");
        result.extend_from_slice(&cicp);
        // CRC32 isn't validated by our scanner; placeholder 4 bytes is fine for chunk framing.
        result.extend_from_slice(&[0u8; 4]);
        result.extend_from_slice(&raw[33..]);
        result
    }

    fn rich_sample_jpeg() -> Vec<u8> {
        let base = minimal_jpeg(64, 48);
        let tiff = build_sample_tiff(&SampleExif {
            make: "Apple",
            model: "iPhone 16 Pro",
            lens: "iPhone 16 Pro back triple camera 6.765mm f/1.78",
            focal_35mm: 24,
            focal_mm: (6765, 1000),
            f_number: (178, 100),
            exposure_time: (1, 1250),
            iso: 64,
            datetime_original: "2025:12:20 21:11:04",
            gps: Some((
                'N',
                [(28, 1), (34, 1), (2280, 100)],
                'W',
                [(80, 1), (38, 1), (5640, 100)],
            )),
        });
        let p3_icc = moxcms::ColorProfile::new_display_p3()
            .encode()
            .expect("encodes p3 icc");
        inject_jpeg_metadata(&base, Some(&tiff), Some(&p3_icc))
    }

    #[test]
    fn parses_synthetic_jpeg_with_full_exif_gps_and_display_p3_icc() {
        let bytes = rich_sample_jpeg();
        let exif = parse_photo_exif_bytes(&bytes, Some(2_516_582), Some("jpg"));

        assert_eq!(exif.width, Some(64));
        assert_eq!(exif.height, Some(48));
        assert_eq!(exif.file_size, Some(2_516_582));
        assert_eq!(exif.format.as_deref(), Some("JPEG"));
        assert_eq!(exif.camera.as_deref(), Some("Apple iPhone 16 Pro"));
        assert_eq!(
            exif.lens.as_deref(),
            Some("iPhone 16 Pro back triple camera 6.765mm ƒ/1.78")
        );
        assert_eq!(exif.focal_length.as_deref(), Some("24 mm"));
        assert_eq!(exif.aperture.as_deref(), Some("ƒ/1.78"));
        assert_eq!(exif.shutter.as_deref(), Some("1/1250 s"));
        assert_eq!(exif.iso, Some(64));
        assert_eq!(exif.white_balance.as_deref(), Some("Auto"));
        assert_eq!(exif.color_space.as_deref(), Some("Display P3"));
        assert_eq!(exif.color_badge.as_deref(), Some("P3"));
        assert!(
            exif.captured
                .as_deref()
                .is_some_and(|s| s.starts_with("Dec 20, 2025 · "))
        );

        let (lat, lon) = exif.gps.expect("gps parsed");
        assert!((lat - 28.573).abs() < 0.001, "lat={lat}");
        assert!((lon - (-80.649)).abs() < 0.001, "lon={lon}");
        assert_eq!(PhotoExif::format_gps(lat, lon), "28.573°N, 80.649°W");

        let summary = exif.summary_text(Some("launch.jpg"), true, Some("Ada Lovelace"));
        assert!(summary.contains("Apple iPhone 16 Pro"));
        assert!(summary.contains("24 mm · ƒ/1.78 · 1/1250 s · ISO 64"));
        assert!(summary.contains("Display P3"));
        assert!(summary.contains("28.573°N, 80.649°W"));
        assert!(summary.contains("HD"));
    }

    #[test]
    fn parses_png_cicp_hdr_pq_hlg_and_p3() {
        // BT.2020 (9), PQ/SMPTE2084 (16), Identity (0), Full range (1)
        let pq_png = png_with_cicp(32, 16, [9, 16, 0, 1]);
        let pq = parse_photo_exif_bytes(&pq_png, None, Some("png"));
        assert_eq!(pq.format.as_deref(), Some("PNG"));
        assert_eq!(pq.width, Some(32));
        assert_eq!(pq.height, Some(16));
        assert_eq!(pq.color_space.as_deref(), Some("HDR PQ"));
        assert_eq!(pq.color_badge.as_deref(), Some("HDR"));

        // BT.2020 (9), HLG (18), Identity (0), Full range (1)
        let hlg_png = png_with_cicp(16, 16, [9, 18, 0, 1]);
        let hlg = parse_photo_exif_bytes(&hlg_png, None, Some("png"));
        assert_eq!(hlg.color_space.as_deref(), Some("HDR HLG"));
        assert_eq!(hlg.color_badge.as_deref(), Some("HDR"));

        // Display P3 (12), sRGB (13), Identity (0), Full range (1)
        let p3_png = png_with_cicp(16, 16, [12, 13, 0, 1]);
        let p3 = parse_photo_exif_bytes(&p3_png, None, Some("png"));
        assert_eq!(p3.color_space.as_deref(), Some("Display P3"));
        assert_eq!(p3.color_badge.as_deref(), Some("P3"));
    }

    #[test]
    fn survives_truncated_and_cyclic_malicious_tiffs() {
        // Empty / short / garbage inputs
        for bad in [
            &[][..],
            b"II",
            b"II*\0\xFF\xFF\xFF\xFF",
            b"MM\0*\0\0\0\x08\xFF\xFF",
        ] {
            let parsed = parse_tiff_exif(bad);
            assert!(parsed.make.is_none());
        }

        // Cyclic IFD: IFD0 at offset 8 has ExifIFD pointer pointing right back to offset 8!
        let mut cyclic = Vec::new();
        cyclic.extend_from_slice(b"II");
        cyclic.extend_from_slice(&42u16.to_le_bytes());
        cyclic.extend_from_slice(&8u32.to_le_bytes());
        // 2 entries: ExifIFD -> 8, GPSIFD -> 8
        cyclic.extend_from_slice(&2u16.to_le_bytes());
        cyclic.extend_from_slice(&0x8769u16.to_le_bytes());
        cyclic.extend_from_slice(&4u16.to_le_bytes());
        cyclic.extend_from_slice(&1u32.to_le_bytes());
        cyclic.extend_from_slice(&8u32.to_le_bytes());
        cyclic.extend_from_slice(&0x8825u16.to_le_bytes());
        cyclic.extend_from_slice(&4u16.to_le_bytes());
        cyclic.extend_from_slice(&1u32.to_le_bytes());
        cyclic.extend_from_slice(&8u32.to_le_bytes());
        cyclic.extend_from_slice(&0u32.to_le_bytes());

        let parsed = parse_tiff_exif(&cyclic);
        assert!(parsed.make.is_none());

        // Huge entry count + out-of-bounds offset in JPEG APP1
        let mut hostile_jpeg = minimal_jpeg(8, 8);
        let hostile_tiff =
            b"II\x2A\x00\x08\x00\x00\x00\xFF\xFF\x0F\x01\x02\x00\xFF\xFF\xFF\x7F\xFF\xFF\xFF\x7F";
        hostile_jpeg = inject_jpeg_metadata(&hostile_jpeg, Some(hostile_tiff), None);
        let exif = parse_photo_exif_bytes(&hostile_jpeg, None, Some("jpg"));
        assert_eq!(exif.width, Some(8));
        assert_eq!(exif.height, Some(8));
        assert!(exif.camera.is_none());
    }

    #[test]
    fn formats_camera_make_and_model_without_duplication() {
        assert_eq!(
            format_camera(Some("Apple"), Some("iPhone 16 Pro")).as_deref(),
            Some("Apple iPhone 16 Pro")
        );
        assert_eq!(
            format_camera(Some("Canon"), Some("Canon EOS R5")).as_deref(),
            Some("Canon EOS R5")
        );
        assert_eq!(
            format_camera(Some("FUJIFILM"), Some("X100VI")).as_deref(),
            Some("Fujifilm X100VI")
        );
        assert_eq!(
            format_camera(Some("NIKON CORPORATION"), Some("NIKON Z 8")).as_deref(),
            Some("Nikon Z 8")
        );
        assert_eq!(
            format_camera(None, Some("Pixel 9 Pro")).as_deref(),
            Some("Pixel 9 Pro")
        );
    }

    #[test]
    fn formats_exposure_and_datetime_values() {
        assert_eq!(
            format_shutter(Some(1.0 / 1250.0), None).as_deref(),
            Some("1/1250 s")
        );
        assert_eq!(format_shutter(Some(2.5), None).as_deref(), Some("2.5 s"));
        assert_eq!(format_shutter(Some(2.0), None).as_deref(), Some("2 s"));
        assert_eq!(format_aperture(Some(1.78), None).as_deref(), Some("ƒ/1.78"));
        assert_eq!(format_aperture(Some(2.0), None).as_deref(), Some("ƒ/2"));
        assert_eq!(
            format_focal_length(Some(24), Some(6.765)).as_deref(),
            Some("24 mm")
        );
        assert_eq!(
            format_focal_length(None, Some(50.0)).as_deref(),
            Some("50 mm")
        );
        assert_eq!(
            format_exif_datetime("2025:12:20 21:11:04", true).as_deref(),
            Some("Dec 20, 2025 · 9:11 PM")
        );
        assert_eq!(
            format_exif_datetime("2025:12:20 21:11:04", false).as_deref(),
            Some("Dec 20, 2025 · 21:11")
        );
    }

    /// ImageIO answers null for these, and `CFRelease(NULL)` ends the process.
    #[cfg(target_os = "macos")]
    #[test]
    fn macos_imageio_answers_none_for_an_unreadable_picture() {
        let dir = tempfile::tempdir().expect("tempdir");
        assert_eq!(
            macos_imageio::read_via_imageio(&dir.path().join("missing.jpg"), None),
            None
        );
        for (name, bytes) in [("empty.jpg", &b""[..]), ("broken.jpg", b"not a picture")] {
            let path = dir.path().join(name);
            std::fs::write(&path, bytes).expect("writes the file");
            assert_eq!(macos_imageio::read_via_imageio(&path, None), None, "{name}");
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_imageio_reads_synthetic_jpeg_exif_gps_and_p3() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("sample.jpg");
        let bytes = rich_sample_jpeg();
        std::fs::write(&path, &bytes).expect("writes sample jpeg");

        let exif = read_photo_exif(&path);
        assert_eq!(exif.width, Some(64));
        assert_eq!(exif.height, Some(48));
        assert_eq!(exif.file_size, Some(bytes.len() as u64));
        assert_eq!(exif.format.as_deref(), Some("JPEG"));
        assert_eq!(exif.camera.as_deref(), Some("Apple iPhone 16 Pro"));
        assert_eq!(exif.focal_length.as_deref(), Some("24 mm"));
        assert_eq!(exif.aperture.as_deref(), Some("ƒ/1.78"));
        assert_eq!(exif.shutter.as_deref(), Some("1/1250 s"));
        assert_eq!(exif.iso, Some(64));
        assert_eq!(exif.color_space.as_deref(), Some("Display P3"));
        assert_eq!(exif.color_badge.as_deref(), Some("P3"));
        let (lat, lon) = exif.gps.expect("gps from ImageIO");
        assert!((lat - 28.573).abs() < 0.001, "lat={lat}");
        assert!((lon - (-80.649)).abs() < 0.001, "lon={lon}");
    }
}
