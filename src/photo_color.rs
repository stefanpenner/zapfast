//! Scales decoded pictures down in linear light with premultiplied alpha, so
//! fine bright detail keeps its brightness and transparent edges their colour.

use std::sync::LazyLock;

static SRGB_U8_TO_LINEAR_LUT: LazyLock<[f32; 256]> =
    LazyLock::new(|| std::array::from_fn(|i| srgb_to_linear(i as f32 / 255.0)));

static LINEAR_TO_SRGB_U8_LUT: LazyLock<[u8; 4096]> = LazyLock::new(|| {
    std::array::from_fn(|i| {
        (linear_to_srgb(i as f32 / 4095.0) * 255.0)
            .round()
            .clamp(0.0, 255.0) as u8
    })
});

/// Exact IEC 61966-2-1 sRGB EOTF (companded `[0, 1]` -> linear `[0, 1]`).
#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    if !c.is_finite() {
        return 0.0;
    }
    let c = c.clamp(0.0, 1.0);
    if c <= 0.040_45 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Exact IEC 61966-2-1 sRGB OETF (linear `[0, 1]` -> companded `[0, 1]`).
#[inline]
fn linear_to_srgb(c: f32) -> f32 {
    if !c.is_finite() {
        return 0.0;
    }
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn linear_to_srgb_u8_with_lut(v: f32, lut: &[u8; 4096]) -> u8 {
    if !v.is_finite() || v <= 0.0 {
        return 0;
    }
    if v >= 1.0 {
        return 255;
    }
    let idx = ((v * 4095.0 + 0.5) as usize).min(4095);
    lut[idx]
}

#[inline]
fn sinc(x: f32) -> f32 {
    let ax = x.abs();
    if ax < 1e-6 {
        1.0
    } else {
        let px = std::f32::consts::PI * ax;
        px.sin() / px
    }
}

#[inline]
fn lanczos3(x: f32) -> f32 {
    let ax = x.abs();
    if ax >= 3.0 {
        0.0
    } else {
        sinc(ax) * sinc(ax / 3.0)
    }
}

struct FilterPlan {
    spans: Vec<(usize, usize, usize)>,
    weights: Vec<f32>,
}

impl FilterPlan {
    fn new(src_len: usize, dst_len: usize) -> Self {
        let ratio = src_len as f32 / dst_len as f32;
        let mut spans = Vec::with_capacity(dst_len);
        let mut weights = Vec::new();

        for dst in 0..dst_len {
            let (start, end, fallback) = if ratio > 3.0 {
                let x0 = dst as f32 * ratio;
                let x1 = (dst + 1) as f32 * ratio;
                let start = (x0.floor() as isize).clamp(0, src_len as isize - 1) as usize;
                let end = (x1.ceil() as isize).clamp(start as isize + 1, src_len as isize) as usize;
                (start, end, start)
            } else {
                let scale = ratio.max(1.0);
                let center = (dst as f32 + 0.5) * ratio - 0.5;
                let start = (center - 3.0 * scale).floor().max(0.0) as usize;
                let end = (((center + 3.0 * scale).ceil().max(0.0) as usize) + 1)
                    .min(src_len)
                    .max((start + 1).min(src_len));
                let nearest = (center.round() as isize).clamp(0, src_len as isize - 1) as usize;
                (start, end, nearest)
            };

            let w_off = weights.len();
            let mut sum = 0.0_f32;
            if ratio > 3.0 {
                let (x0, x1) = (dst as f32 * ratio, (dst + 1) as f32 * ratio);
                for sx in start..end {
                    let w = (x1.min((sx + 1) as f32) - x0.max(sx as f32)).max(0.0);
                    weights.push(w);
                    sum += w;
                }
            } else {
                let scale = ratio.max(1.0);
                let center = (dst as f32 + 0.5) * ratio - 0.5;
                for sx in start..end {
                    let w = lanczos3((sx as f32 - center) / scale);
                    weights.push(w);
                    sum += w;
                }
            }

            let count = end - start;
            if sum.abs() > 1e-8 {
                let inv = 1.0 / sum;
                for w in &mut weights[w_off..w_off + count] {
                    *w *= inv;
                }
                spans.push((start, w_off, count));
            } else {
                weights.truncate(w_off);
                weights.push(1.0);
                spans.push((fallback, w_off, 1));
            }
        }

        Self { spans, weights }
    }

    fn max_taps(&self) -> usize {
        self.spans
            .iter()
            .map(|&(_, _, count)| count)
            .max()
            .unwrap_or(1)
            .max(1)
    }
}

/// Streams premultiplied linear rows through a bounded ring buffer (`cap = 1`
/// for `>3x` continuous area downscales, `cap <= 20` for `<=3x` Lanczos3) and
/// delivers each finished output row to `write_row`.
fn stream_resample_premultiplied(
    src_w: usize,
    src_h: usize,
    out_w: usize,
    out_h: usize,
    mut read_premul_row: impl FnMut(usize, &mut [[f32; 4]]),
    mut write_row: impl FnMut(usize, &[[f32; 4]]),
) {
    let h_plan = FilterPlan::new(src_w, out_w);
    let v_plan = FilterPlan::new(src_h, out_h);
    let cap = if (src_h as f32 / out_h as f32) > 3.0 {
        1
    } else {
        v_plan.max_taps()
    };

    let mut src_row = vec![[0.0_f32; 4]; src_w];
    let mut ring = vec![[0.0_f32; 4]; cap * out_w];
    let mut ring_y: Vec<Option<usize>> = vec![None; cap];
    let mut acc_row = vec![[0.0_f32; 4]; out_w];

    for (out_y, &(start, w_off, count)) in v_plan.spans.iter().enumerate() {
        acc_row.fill([0.0_f32; 4]);
        for (dy, &vw) in v_plan.weights[w_off..w_off + count].iter().enumerate() {
            let src_y = start + dy;
            let slot = src_y % cap;
            let h_row = &mut ring[slot * out_w..(slot + 1) * out_w];
            if ring_y[slot] != Some(src_y) {
                read_premul_row(src_y, &mut src_row);
                for (out_px, &(hx, hw_off, hcount)) in h_row.iter_mut().zip(&h_plan.spans) {
                    let srcs = &src_row[hx..hx + hcount];
                    let weights = &h_plan.weights[hw_off..hw_off + hcount];
                    let (mut r, mut g, mut b, mut a) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                    for i in 0..hcount {
                        let px = srcs[i];
                        let hw = weights[i];
                        r += px[0] * hw;
                        g += px[1] * hw;
                        b += px[2] * hw;
                        a += px[3] * hw;
                    }
                    *out_px = [r, g, b, a];
                }
                ring_y[slot] = Some(src_y);
            }
            for i in 0..out_w {
                let s = h_row[i];
                let d = &mut acc_row[i];
                d[0] += s[0] * vw;
                d[1] += s[1] * vw;
                d[2] += s[2] * vw;
                d[3] += s[3] * vw;
            }
        }
        write_row(out_y, &acc_row);
    }
}

/// Unpremultiplies a resampled linear pixel by its unclamped finite alpha
/// (preventing bright halos when Lanczos3 overshoots `alpha > 1.0`), clamping
/// alpha only when quantizing to `u8`.
#[inline]
fn unpremul_linear_pixel(px: [f32; 4]) -> ([f32; 3], u8) {
    let raw_a = if px[3].is_finite() { px[3] } else { 0.0 };
    if raw_a <= 1e-6 {
        return ([0.0; 3], 0);
    }
    let inv_a = 1.0 / raw_a;
    let rgb = [px[0] * inv_a, px[1] * inv_a, px[2] * inv_a];
    let au = (raw_a.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    (rgb, au)
}

#[inline]
fn unpack_u8(px: &[u8]) -> (u8, u8, u8, u8) {
    match *px {
        [l] => (l, l, l, 255),
        [l, a] => (l, l, l, a),
        [r, g, b] => (r, g, b, 255),
        [r, g, b, a] => (r, g, b, a),
        _ => (0, 0, 0, 255),
    }
}

/// Scales raw 8-bit sRGB pixels (`1..=4` channels, straight alpha) to `out`
/// in linear light. `pixels` holds at least `width * height * channels` bytes,
/// and no size is zero.
pub(crate) fn process_srgb_bytes(
    pixels: &[u8],
    [width, height]: [u32; 2],
    channels: usize,
    [out_w, out_h]: [u32; 2],
    source_size: egui::Vec2,
) -> egui::ColorImage {
    let (w, h, ow, oh) = (
        width as usize,
        height as usize,
        out_w as usize,
        out_h as usize,
    );
    let data = &pixels[..w * h * channels];
    if w == ow && h == oh {
        let image = match channels {
            1 => egui::ColorImage::from_gray([ow, oh], data),
            3 => egui::ColorImage::from_rgb([ow, oh], data),
            4 => egui::ColorImage::from_rgba_unmultiplied([ow, oh], data),
            _ => {
                let out: Vec<egui::Color32> = data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&[l, a]| egui::Color32::from_rgba_unmultiplied(l, l, l, a))
                    .collect();
                egui::ColorImage::new([ow, oh], out)
            }
        };
        return image.with_source_size(source_size);
    }
    let lut = &*SRGB_U8_TO_LINEAR_LUT;
    let stride = w * channels;
    resample_to_color_image([w, h], [ow, oh], source_size, |y, dst_row| {
        let row = &data[y * stride..(y + 1) * stride];
        for (out, px) in dst_row.iter_mut().zip(row.chunks_exact(channels)) {
            let (r, g, b, a) = unpack_u8(px);
            let a = f32::from(a) / 255.0;
            *out = [
                lut[usize::from(r)] * a,
                lut[usize::from(g)] * a,
                lut[usize::from(b)] * a,
                a,
            ];
        }
    })
}

/// Resamples premultiplied linear rows into an sRGB image.
fn resample_to_color_image(
    [w, h]: [usize; 2],
    [ow, oh]: [usize; 2],
    source_size: egui::Vec2,
    read_premul_row: impl FnMut(usize, &mut [[f32; 4]]),
) -> egui::ColorImage {
    let to_srgb = &*LINEAR_TO_SRGB_U8_LUT;
    let mut pixels = Vec::with_capacity(ow.saturating_mul(oh));
    stream_resample_premultiplied(w, h, ow, oh, read_premul_row, |_out_y, acc_row| {
        for &px in acc_row {
            let (rgb, au) = unpremul_linear_pixel(px);
            pixels.push(if au == 0 {
                egui::Color32::TRANSPARENT
            } else {
                egui::Color32::from_rgba_unmultiplied(
                    linear_to_srgb_u8_with_lut(rgb[0], to_srgb),
                    linear_to_srgb_u8_with_lut(rgb[1], to_srgb),
                    linear_to_srgb_u8_with_lut(rgb[2], to_srgb),
                    au,
                )
            });
        }
    });
    egui::ColorImage::new([ow, oh], pixels).with_source_size(source_size)
}

/// Resizes an [`egui::ColorImage`] (sRGB-premultiplied [`egui::Color32`] pixels)
/// row-by-row in linear light with premultiplied alpha, preserving `source_size`.
pub(crate) fn resize_color_image_linear(
    image: &egui::ColorImage,
    out_w: u32,
    out_h: u32,
) -> egui::ColorImage {
    let (w, h) = (image.width(), image.height());
    let (ow, oh) = ((out_w as usize).max(1), (out_h as usize).max(1));
    if w == 0 || h == 0 {
        return egui::ColorImage::filled([ow, oh], egui::Color32::TRANSPARENT)
            .with_source_size(image.source_size());
    }
    if w == ow && h == oh {
        return image.clone();
    }
    let src_pixels = image.pixels();
    let to_lin = &*SRGB_U8_TO_LINEAR_LUT;
    resample_to_color_image([w, h], [ow, oh], image.source_size(), |y, dst_row| {
        for (dst, px) in dst_row.iter_mut().zip(&src_pixels[y * w..(y + 1) * w]) {
            let [r, g, b, a] = px.to_srgba_unmultiplied();
            let a_lin = f32::from(a) / 255.0;
            *dst = [
                to_lin[usize::from(r)] * a_lin,
                to_lin[usize::from(g)] * a_lin,
                to_lin[usize::from(b)] * a_lin,
                a_lin,
            ];
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_downscale_checkerboard_alpha_edges_and_lanczos_overshoot() {
        // 2x2 black/white checkerboard -> 1x1 averages to linear 0.5 -> sRGB ~188 (not 128).
        let checker_2x2: Vec<u8> = vec![
            0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 255,
        ];
        let out = process_srgb_bytes(&checker_2x2, [2, 2], 4, [1, 1], egui::vec2(2.0, 2.0));
        let px = out.pixels()[0].to_srgba_unmultiplied();
        assert!(
            (186..=189).contains(&px[0]) && px[0] == px[1] && px[1] == px[2] && px[3] == 255,
            "expected ~188 linear average, got {px:?}"
        );

        // Large downscale (>3x continuous area filter): 8x8 checkerboard -> 2x2.
        let mut checker_8x8 = Vec::with_capacity(8 * 8 * 3);
        for y in 0..8 {
            for x in 0..8 {
                let v = if (x + y) % 2 == 0 { 0_u8 } else { 255_u8 };
                checker_8x8.extend_from_slice(&[v, v, v]);
            }
        }
        let out_2x2 = process_srgb_bytes(&checker_8x8, [8, 8], 3, [2, 2], egui::vec2(8.0, 8.0));
        for px in out_2x2.pixels() {
            assert!(
                (186..=189).contains(&px.r()),
                "8x8->2x2 linear area average should be ~188, got {px:?}"
            );
        }

        // Opaque red beside transparent blue stays pure red with ~50% alpha.
        let edge_2x1: Vec<u8> = vec![255, 0, 0, 255, 0, 0, 255, 0];
        let src_size = egui::vec2(200.0, 100.0);
        let color_img =
            egui::ColorImage::from_rgba_unmultiplied([2, 1], &edge_2x1).with_source_size(src_size);
        let resized = resize_color_image_linear(&color_img, 1, 1);
        assert_eq!(resized.resolution(), [1, 1]);
        assert_eq!(resized.source_size(), src_size);
        let unmul = resized.pixels()[0].to_srgba_unmultiplied();
        assert!(unmul[0] >= 250 && unmul[2] <= 2 && (126..=129).contains(&unmul[3]));

        // Lanczos3 alpha overshoot (`raw_a > 1.0`): dividing by unclamped raw_a
        // preserves exact colour (linear 0.5) instead of producing a bright halo.
        let (rgb, au) = unpremul_linear_pixel([0.55, 0.55, 0.55, 1.10]);
        assert_eq!(au, 255);
        assert!(
            (rgb[0] - 0.5).abs() < 1e-5,
            "bright halo from clamped alpha: {rgb:?}"
        );

        // End-to-end Lanczos3 step edge (8x1 transparent / opaque mid-grey -> 6x1):
        // opaque pixels where Lanczos3 overshoots `raw_a > 1.0` stay at 188 (no bright halo).
        let mut step = Vec::with_capacity(8 * 4);
        for x in 0..8 {
            if x < 4 {
                step.extend_from_slice(&[0, 0, 0, 0]);
            } else {
                step.extend_from_slice(&[188, 188, 188, 255]);
            }
        }
        let step_out = process_srgb_bytes(&step, [8, 1], 4, [6, 1], egui::vec2(8.0, 1.0));
        let mut saw_opaque = false;
        for px in step_out.pixels() {
            if px.a() == 255 {
                saw_opaque = true;
                assert!(
                    (i16::from(px.r()) - 188).abs() <= 1,
                    "Lanczos3 overshoot created halo on opaque pixel: {px:?}"
                );
            }
        }
        assert!(saw_opaque, "step edge should produce opaque pixels");
    }
}
