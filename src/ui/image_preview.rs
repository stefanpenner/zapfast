//! The media viewer: a full-window photo and video view with the chat's
//! album along the bottom, in the shape WhatsApp's own viewer uses, and the
//! card a sticker is shown on by itself.

use egui::{
    Align, Color32, CornerRadius, Frame, Layout, Margin, Rect, Sense, Stroke, UiBuilder, Vec2,
    pos2, vec2,
};

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use crate::app::App;
use crate::image_preview::PreviewState;
use crate::model::MediaItem;
use crate::model::{Action, Dialog};
use crate::photo_exif::PhotoExif;
use crate::theme::{self, Icon};

use super::conversation::thumbnail_uri;

/// Height of the header across the top.
const HEADER: f32 = 56.0;
/// Height of the album strip along the bottom.
const STRIP: f32 = 78.0;
const THUMB: f32 = 56.0;
const STRIP_GAP: f32 = 6.0;
const STRIP_PAD: f32 = 4.0;

/// Viewer textures use trilinear mipmaps so downscaled high-resolution photos
/// stay sharp without shimmering when fitted to the window or zoomed out.
const VIEWER_TEXTURE_OPTIONS: egui::TextureOptions =
    egui::TextureOptions::LINEAR.with_mipmap_mode(Some(egui::TextureFilter::Linear));

/// Duration of smooth double-click and button/keyboard zoom transitions.
const ZOOM_ANIM_DURATION: f64 = 0.13;
/// How long the bottom-center zoom HUD pill stays at full opacity before fading.
const ZOOM_HUD_HOLD: f64 = 0.60;
/// Fade-out tail of the zoom HUD pill (total lifetime ~900 ms).
const ZOOM_HUD_FADE: f64 = 0.30;
/// Horizontal trackpad swipe distance (logical pts) required to step items.
const SWIPE_THRESHOLD: f32 = 55.0;
/// Post-step swipe cooldown so trackpad inertia does not skip multiple items.
const SWIPE_COOLDOWN: f64 = 0.28;
/// Idle window after which a partial swipe accumulator resets.
const SWIPE_IDLE_RESET: f64 = 0.18;

/// Opaque theater chrome colors for the full-window media viewer.
struct TheaterChrome {
    backdrop: Color32,
    bar_fill: Color32,
    title_fade: Color32,
    hairline: Stroke,
}

fn theater_chrome(palette: &theme::Palette) -> TheaterChrome {
    if palette.dark {
        TheaterChrome {
            backdrop: Color32::from_rgb(11, 16, 20),
            bar_fill: Color32::from_rgb(18, 25, 31),
            title_fade: Color32::from_rgb(18, 25, 31),
            hairline: Stroke::new(1.0, Color32::from_white_alpha(16)),
        }
    } else {
        TheaterChrome {
            backdrop: Color32::from_rgb(245, 247, 249),
            bar_fill: Color32::WHITE,
            title_fade: Color32::WHITE,
            hairline: Stroke::new(1.0, Color32::from_black_alpha(18)),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ZoomAnim {
    start_time: f64,
    duration: f64,
    from_scale: f32,
    to_scale: f32,
    from_offset: Vec2,
    from_point: Vec2,
    to_point: Vec2,
}

#[derive(Clone, Debug)]
struct ViewerZoomState {
    item: (String, String, Option<usize>, String),
    target_scale: f32,
    drawn_scale: f32,
    anim: Option<ZoomAnim>,
}

#[derive(Clone, Debug)]
struct ZoomHud {
    label: String,
    shown_at: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct SwipeState {
    accum: f32,
    last_event: f64,
    cooldown_until: f64,
}

fn zoom_state_id() -> egui::Id {
    egui::Id::unique("image-preview-zoom-state")
}

fn zoom_hud_id() -> egui::Id {
    egui::Id::unique("image-preview-zoom-hud")
}

fn swipe_state_id() -> egui::Id {
    egui::Id::unique("image-preview-swipe")
}

fn strip_target_id() -> egui::Id {
    egui::Id::unique("viewer-strip-target")
}

fn strip_layout_id() -> egui::Id {
    egui::Id::unique("viewer-strip-layout")
}

fn exif_cache_id() -> egui::Id {
    egui::Id::unique("image-preview-exif-cache")
}

fn exif_popover_rect_id() -> egui::Id {
    egui::Id::unique("image-preview-exif-rect")
}

fn exif_copied_until_id() -> egui::Id {
    egui::Id::unique("image-preview-exif-copied-until")
}

const EXIF_CACHE_CAP: usize = 64;
const EXIF_POPOVER_WIDTH: f32 = 326.0;
const EXIF_COPY_FEEDBACK_SECS: f64 = 1.5;

type ExifCacheKey = (PathBuf, u64, Option<SystemTime>);

#[derive(Clone, Debug)]
enum ExifSlot {
    Loading,
    Ready(Box<PhotoExif>),
}

#[derive(Default)]
struct ExifCache {
    entries: VecDeque<(ExifCacheKey, ExifSlot)>,
}

impl ExifCache {
    fn get_or_start(&mut self, key: ExifCacheKey) -> (Option<PhotoExif>, bool) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            let entry = self.entries.remove(pos).expect("index in bounds");
            let result = match &entry.1 {
                ExifSlot::Loading => None,
                ExifSlot::Ready(exif) => Some((**exif).clone()),
            };
            self.entries.push_back(entry);
            return (result, false);
        }
        while self.entries.len() >= EXIF_CACHE_CAP {
            self.entries.pop_front();
        }
        self.entries.push_back((key, ExifSlot::Loading));
        (None, true)
    }

    fn finish(&mut self, key: &ExifCacheKey, exif: PhotoExif) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == key) {
            self.entries.remove(pos);
        } else {
            while self.entries.len() >= EXIF_CACHE_CAP {
                self.entries.pop_front();
            }
        }
        self.entries
            .push_back((key.clone(), ExifSlot::Ready(Box::new(exif))));
    }
}

/// Returns cached photo metadata for `path`, kicking off a background thread
/// read on cache miss and requesting a repaint once ready. Never parses photo
/// files synchronously on the UI thread.
fn exif_for_path(ctx: &egui::Context, path: &Path) -> Option<PhotoExif> {
    let meta = std::fs::metadata(path).ok();
    let file_len = meta.as_ref().map_or(0, std::fs::Metadata::len);
    let mtime = meta.and_then(|m| m.modified().ok());
    let key: ExifCacheKey = (path.to_path_buf(), file_len, mtime);

    let cache: Arc<Mutex<ExifCache>> = ctx.data_mut(|data| {
        data.get_temp_mut_or_insert_with(exif_cache_id(), || {
            Arc::new(Mutex::new(ExifCache::default()))
        })
        .clone()
    });

    let (ready, should_spawn) = match cache.lock() {
        Ok(mut guard) => guard.get_or_start(key.clone()),
        Err(_) => return None,
    };

    if should_spawn {
        let path_owned = path.to_path_buf();
        let ctx_clone = ctx.clone();
        let cache_clone = Arc::clone(&cache);
        let worker_key = key.clone();
        let spawn = std::thread::Builder::new()
            .name("zapfast-exif".into())
            .spawn(move || {
                let parsed = crate::photo_exif::read_photo_exif(&path_owned);
                if let Ok(mut guard) = cache_clone.lock() {
                    guard.finish(&worker_key, parsed);
                }
                ctx_clone.request_repaint();
            });
        if spawn.is_err()
            && let Ok(mut guard) = cache.lock()
        {
            guard.finish(&key, PhotoExif::default());
        }
    }

    ready
}

fn record_zoom_hud(
    ctx: &egui::Context,
    locale: crate::i18n::Locale,
    preview: &PreviewState,
    now: f64,
) {
    let label = if preview.is_fit() {
        crate::i18n::gettext(locale, "Fit").into_owned()
    } else {
        format!("{:.0}%", preview.zoom() * 100.0)
    };
    ctx.data_mut(|data| {
        data.insert_temp(
            zoom_hud_id(),
            ZoomHud {
                label,
                shown_at: now,
            },
        );
    });
}

fn paint_zoom_hud(ui: &egui::Ui, stage: Rect, now: f64) {
    let Some(hud) = ui
        .ctx()
        .data(|data| data.get_temp::<ZoomHud>(zoom_hud_id()))
    else {
        return;
    };
    let elapsed = (now - hud.shown_at).max(0.0);
    let total = ZOOM_HUD_HOLD + ZOOM_HUD_FADE;
    if elapsed >= total {
        ui.ctx()
            .data_mut(|data| data.remove::<ZoomHud>(zoom_hud_id()));
        return;
    }
    let alpha = if elapsed <= ZOOM_HUD_HOLD {
        1.0
    } else {
        ((total - elapsed) / ZOOM_HUD_FADE).clamp(0.0, 1.0) as f32
    };
    let galley = ui.painter().layout_no_wrap(
        hud.label,
        theme::semibold(12.5),
        Color32::from_white_alpha((245.0 * alpha).round() as u8),
    );
    let size = galley.size() + vec2(22.0, 12.0);
    let rect = Rect::from_center_size(pos2(stage.center().x, stage.bottom() - 28.0), size);
    let radius = rect.height() / 2.0;
    ui.painter().rect_filled(
        rect,
        radius,
        Color32::from_rgba_unmultiplied(18, 22, 26, (212.0 * alpha).round() as u8),
    );
    ui.painter().rect_stroke(
        rect,
        radius,
        Stroke::new(1.0, Color32::from_white_alpha((34.0 * alpha).round() as u8)),
        egui::StrokeKind::Inside,
    );
    ui.painter().galley(
        pos2(
            rect.center().x - galley.size().x / 2.0,
            rect.center().y - galley.size().y / 2.0,
        ),
        galley,
        Color32::WHITE,
    );
    ui.ctx().request_repaint();
}

/// Handles two-finger horizontal trackpad swipes over the stage when the
/// picture is fitted and the album has more than one item.
fn swipe_navigation(
    ui: &mut egui::Ui,
    stage: Rect,
    preview: &PreviewState,
    strip: bool,
    actions: &mut Vec<Action>,
) {
    if !strip || !preview.is_fit() || !ui.rect_contains_pointer(stage) {
        return;
    }
    let now = ui.input(|input| input.time);
    let mut state = ui
        .ctx()
        .data(|data| data.get_temp::<SwipeState>(swipe_state_id()))
        .unwrap_or_default();
    let delta = ui.input_mut(|input| {
        let delta = input.smooth_scroll_delta;
        if delta.x != 0.0 && delta.x.abs() >= delta.y.abs() {
            input.smooth_scroll_delta.x = 0.0;
            delta.x
        } else {
            0.0
        }
    });
    if delta == 0.0 {
        return;
    }
    if now >= state.cooldown_until {
        if now - state.last_event > SWIPE_IDLE_RESET {
            state.accum = 0.0;
        }
        state.accum += delta;
        state.last_event = now;
        if state.accum <= -SWIPE_THRESHOLD {
            crate::macos_native::haptic_alignment();
            actions.push(Action::ViewerStep(1));
            state.accum = 0.0;
            state.cooldown_until = now + SWIPE_COOLDOWN;
        } else if state.accum >= SWIPE_THRESHOLD {
            crate::macos_native::haptic_alignment();
            actions.push(Action::ViewerStep(-1));
            state.accum = 0.0;
            state.cooldown_until = now + SWIPE_COOLDOWN;
        }
    }
    ui.ctx()
        .data_mut(|data| data.insert_temp(swipe_state_id(), state));
}

/// The viewer's `Modal`, the layer it is drawn on.
pub(crate) fn modal_id() -> egui::Id {
    egui::Id::unique("image-preview")
}

/// Draws the open viewer for this frame: the header, the stage with the
/// picture or clip, the album strip along the bottom, and the clicks that
/// move between items or close it.
pub fn show(app: &mut App, ctx: &egui::Context) {
    // The album carries every thumbnail of the chat, so it is moved out for
    // the frame and put back at the end instead of being copied: a copy per
    // repaint is megabytes of bytes nobody reads. The preview holds two ids and
    // two strings, and it is moved the same way so the drawing functions can
    // borrow it mutably while `app` is borrowed too.
    let Some(mut preview) = app.image_preview.take() else {
        crate::macos_hdr::clear_cache();
        // Nothing on screen: the strip centres on the current item again the
        // next time the viewer opens, whatever it was left on.
        ctx.data_mut(|data| {
            data.remove::<(String, String, Option<usize>)>(egui::Id::unique(
                "viewer-strip-centred",
            ));
            data.remove::<f32>(strip_target_id());
            data.remove::<(f32, bool)>(strip_layout_id());
            data.remove::<ViewerZoomState>(zoom_state_id());
            data.remove::<ZoomHud>(zoom_hud_id());
            data.remove::<SwipeState>(swipe_state_id());
            data.remove::<Rect>(exif_popover_rect_id());
            data.remove::<f64>(exif_copied_until_id());
        });
        return;
    };
    let album = std::mem::take(&mut app.viewer_media);
    let prepend_delta = std::mem::take(&mut app.viewer_strip_prepend_delta);
    let palette = app.palette;
    let chrome = theater_chrome(&palette);
    // The album the viewer browses, and where this picture sits in it.
    let position = preview.position(&album);
    let item = position.and_then(|index| album.get(index));
    let message = preview.message().to_owned();
    let chat = preview.chat().to_owned();
    let thumbnail = item.and_then(|item| item.thumbnail.as_deref());
    // With no album item yet, the file's own name still says whether this is a
    // clip, so a clip is never handed to the image decoder.
    let clip = preview.shows_video(&album);
    let loading_older = app.viewer_media_loading_older
        || app
            .conversations
            .get(&chat)
            .is_some_and(|conversation| conversation.fetching_phone);
    let strip = album.len() > 1 || (album.len() == 1 && loading_older);
    let mut actions: Vec<Action> = Vec::new();

    // If Escape reaches the viewer while the EXIF popover is open (for
    // example when `show` runs without `keys::handle`), close the popover
    // first instead of letting `egui::Modal` dismiss the whole viewer.
    if !clip
        && preview.show_exif()
        && ctx.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui::Key::Escape))
    {
        actions.push(Action::CloseImageExif);
    }

    let sender = viewer_sender(app, item, &chat, &message);
    let hd = is_hd_photo(app, item, &chat, &message, clip);
    let prev_popover_rect = if !clip && preview.show_exif() {
        ctx.data(|data| data.get_temp::<Rect>(exif_popover_rect_id()))
    } else {
        None
    };

    let mut backdrop_clicked = false;
    // The viewer fills the window instead of floating a dialog over the chat:
    // the header across the top, the picture on the field, and the album along
    // the bottom, which is the shape WhatsApp's own viewer uses. It stays a
    // modal, so it keeps the keyboard: Tab walks its own controls and Enter
    // cannot reach the chat behind it. The field and every control over it come
    // from the palette, so the light theme reads as well as the dark one.
    let screen = ctx.content_rect();
    let area = egui::Area::new(modal_id())
        .order(egui::Order::Foreground)
        .fixed_pos(screen.min);
    let response = egui::Modal::new(modal_id())
        .area(area)
        .frame(egui::Frame::NONE)
        .backdrop_color(Color32::TRANSPARENT)
        .show(ctx, |ui| {
            // Sized to the window with no margin around it, so the field runs
            // edge to edge.
            ui.set_min_size(screen.size());
            let window = Rect::from_min_size(screen.min, screen.size());
            ui.painter().rect_filled(window, 0.0, chrome.backdrop);
            // Claimed first, so every control drawn over it wins the click.
            // What reaches this is a click on the empty field, which closes the
            // viewer, as it does on the phone. It only takes clicks: focusable,
            // it would be a nameless first stop, before Close.
            let (_, backdrop) = ui.allocate_exact_size(window.size(), Sense::CLICK);
            let (header_rect, stage, strip_rect) = panes(window, strip);

            // Frosted translucent header bar with a subtle bottom hairline.
            ui.painter().rect_filled(header_rect, 0.0, chrome.bar_fill);
            ui.painter().hline(
                header_rect.x_range(),
                header_rect.bottom() - 0.5,
                chrome.hairline,
            );

            // Inset from the window's edges, so the title does not touch the
            // left one (or overlap macOS's traffic lights) and the close
            // button keeps clear of the right. The header drags the window.
            if theme::chrome_in_headers(ui.ctx()) {
                super::titlebar_drag(ui, header_rect);
            }
            super::caption_drag(ui, header_rect);
            let room = super::caption_room(ui.ctx(), header_rect, 0.0);
            let left_inset = if theme::macos_chrome(ui.ctx()) {
                theme::traffic_light_inset(ui.ctx()).max(14.0)
            } else {
                14.0 + room.left
            };
            let inset = Rect::from_min_max(
                pos2(header_rect.min.x + left_inset, header_rect.min.y),
                pos2(header_rect.max.x - 14.0 - room.right, header_rect.max.y),
            );
            let mut head = ui.new_child(
                UiBuilder::new()
                    .max_rect(inset)
                    .layout(Layout::left_to_right(Align::Center)),
            );
            head.set_clip_rect(header_rect);
            header(
                app,
                &mut head,
                &preview,
                item,
                chat.as_str(),
                clip,
                &mut actions,
            );

            let pointer_in_prev_popover =
                prev_popover_rect.is_some_and(|rect| ui.rect_contains_pointer(rect));
            if !pointer_in_prev_popover {
                swipe_navigation(ui, stage, &preview, strip, &mut actions);
            }

            let mut body = ui.new_child(UiBuilder::new().max_rect(stage));
            body.set_clip_rect(stage);
            // The file on screen is the preview's, not the album item's: a clip
            // opened from the message menu is shown before the album arrives,
            // and the album may never hold that message at all.
            // A motion photo's clip plays over its photo, which stays the item.
            let shown = if clip {
                preview.clip_path()
            } else {
                preview.path()
            }
            .map(Path::to_path_buf);
            // The picture on screen, and the part of the stage a click beside
            // it closes the viewer from.
            let (drawn, texture_size) = if clip {
                preview.clear_held_photo();
                let rect = video(
                    app,
                    &mut body,
                    shown.as_deref(),
                    thumbnail,
                    stage,
                    &chat,
                    &message,
                    &mut actions,
                )
                .map(|drawn| (drawn, stage));
                (rect, None)
            } else {
                let still_draw = still(
                    app,
                    &mut body,
                    &mut preview,
                    shown.as_deref(),
                    thumbnail,
                    clip,
                    &chat,
                    &message,
                    stage,
                    prev_popover_rect,
                    &mut actions,
                );
                if still_draw.ready {
                    prefetch_neighbors(
                        app,
                        ui.ctx(),
                        &mut preview,
                        &chat,
                        &album,
                        position,
                        &mut actions,
                    );
                }
                (still_draw.drawn, still_draw.texture_size)
            };
            let field_clicked =
                drawn.is_some_and(|(drawn, field)| field_click_hit(ui, field, drawn));
            if !clip {
                paint_zoom_hud(ui, stage, ui.input(|input| input.time));
            }
            if strip {
                navigation_overlay(ui, stage, &palette, app.locale, clip, &mut actions);
                let mut bar = ui.new_child(UiBuilder::new().max_rect(strip_rect));
                bar.set_clip_rect(strip_rect);
                strip_bar(
                    app,
                    &mut bar,
                    &album,
                    &chat,
                    (&message, preview.card()),
                    strip_rect,
                    prepend_delta,
                    &mut actions,
                );
            }
            let popover_rect = if !clip && preview.show_exif() {
                let rect = exif_popover(
                    app,
                    ui,
                    stage,
                    &preview,
                    item,
                    hd,
                    sender.as_deref(),
                    texture_size,
                    &mut actions,
                );
                ui.ctx()
                    .data_mut(|data| data.insert_temp(exif_popover_rect_id(), rect));
                Some(rect)
            } else {
                ui.ctx()
                    .data_mut(|data| data.remove::<Rect>(exif_popover_rect_id()));
                None
            };
            let clicked_in_popover = popover_rect.is_some_and(|rect| {
                ui.input(|input| {
                    input
                        .pointer
                        .interact_pos()
                        .or(input.pointer.hover_pos())
                        .is_some_and(|pos| rect.contains(pos))
                })
            });
            if field_clicked && !clicked_in_popover {
                actions.push(Action::CloseImagePreview);
            }
            backdrop_clicked = backdrop.clicked() && !clicked_in_popover;
        });
    if response.should_close() || backdrop_clicked {
        actions.push(Action::CloseImagePreview);
    }
    app.image_preview = Some(preview);
    app.viewer_media = album;
    app.actions.extend(actions);
}

/// Header, stage and album strip across the window, top to bottom. Without an
/// album the strip is empty and the stage runs to the bottom edge.
fn panes(window: Rect, strip: bool) -> (Rect, Rect, Rect) {
    let header = Rect::from_min_max(window.min, pos2(window.max.x, window.min.y + HEADER));
    let strip_rect = if strip {
        Rect::from_min_max(pos2(window.min.x, window.max.y - STRIP), window.max)
    } else {
        Rect::from_min_max(pos2(window.max.x, window.max.y), window.max)
    };
    let stage = Rect::from_min_max(
        pos2(window.min.x, header.max.y),
        pos2(window.max.x, strip_rect.min.y),
    );
    (header, stage, strip_rect)
}

/// Reports whether the user clicked on the field the picture leaves uncovered:
/// the pan area under it holds the whole stage, so the strip beside a picture
/// would otherwise swallow the click. The controls laid over the picture are
/// added after this, so they keep their own clicks. `field` is the stage less
/// the scroll bars a zoomed picture shows, which keep theirs (#1268); the
/// panels only take clicks, so a drag on them still pans the picture.
fn field_click_hit(ui: &mut egui::Ui, field: Rect, drawn: Rect) -> bool {
    let mut hit = false;
    for (index, panel) in field_panels(field, drawn).into_iter().enumerate() {
        if ui
            .interact(
                panel,
                egui::Id::unique(("image-preview-field", index)),
                // Not a stop in the modal's Tab order.
                Sense::CLICK,
            )
            .clicked()
        {
            hit = true;
        }
    }
    hit
}

fn viewer_sender(app: &App, item: Option<&MediaItem>, chat: &str, message: &str) -> Option<String> {
    item.map(|item| {
        if app.me.as_deref() == Some(item.sender.as_str()) {
            crate::i18n::gettext(app.locale, "You").into_owned()
        } else {
            app.display_name_or(&item.sender, item.sender_name.as_deref())
        }
    })
    .or_else(|| {
        app.conversations
            .get(chat)
            .and_then(|conversation| conversation.message(message))
            .map(|row| {
                if app.me.as_deref() == Some(row.sender.as_str()) {
                    crate::i18n::gettext(app.locale, "You").into_owned()
                } else {
                    app.display_name_or(&row.sender, row.sender_name.as_deref())
                }
            })
    })
}

fn is_hd_photo(app: &App, item: Option<&MediaItem>, chat: &str, message: &str, clip: bool) -> bool {
    !clip
        && item.map_or_else(
            || {
                app.conversations
                    .get(chat)
                    .and_then(|conversation| conversation.message(message))
                    .is_some_and(|row| {
                        matches!(row.content, crate::model::Content::Image { .. })
                            && row
                                .content
                                .media()
                                .is_some_and(|media| media.hd && media.path.is_some())
                    })
            },
            |item| item.hd,
        )
}

/// The stage less the strips along its right and bottom edges where the
/// scroll area draws a bar: one for each axis its content overflows.
fn without_scroll_bars(
    stage: Rect,
    overflows: [bool; 2],
    style: &egui::style::ScrollStyle,
) -> Rect {
    let bar = style.bar_width + style.bar_outer_margin;
    let mut field = stage;
    if overflows[0] {
        field.max.y = (field.max.y - bar).max(field.min.y);
    }
    if overflows[1] {
        field.max.x = (field.max.x - bar).max(field.min.x);
    }
    field
}

/// The four parts of the stage around the picture, empty where it covers them.
fn field_panels(stage: Rect, drawn: Rect) -> [Rect; 4] {
    let drawn = drawn.intersect(stage);
    [
        Rect::from_x_y_ranges(stage.x_range(), stage.min.y..=drawn.min.y),
        Rect::from_x_y_ranges(stage.x_range(), drawn.max.y..=stage.max.y),
        Rect::from_x_y_ranges(stage.min.x..=drawn.min.x, drawn.y_range()),
        Rect::from_x_y_ranges(drawn.max.x..=stage.max.x, drawn.y_range()),
    ]
}

fn viewer_title(chat_title: String, sender: Option<&str>, group: bool) -> String {
    match sender.filter(|name| !name.is_empty()) {
        Some(name) if group => format!("{name} · {chat_title}"),
        _ => chat_title,
    }
}

/// Title, the actions that reach the message, and the zoom controls.
fn header(
    app: &mut App,
    ui: &mut egui::Ui,
    preview: &PreviewState,
    item: Option<&MediaItem>,
    chat: &str,
    clip: bool,
    actions: &mut Vec<Action>,
) {
    let palette = app.palette;
    // The chat's name is the useful title once the viewer browses an album;
    // the file name is all there is for a picture opened on its own.
    let title = app
        .chat(chat)
        .map(|known| app.chat_title(known))
        .unwrap_or_else(|| {
            preview
                .path()
                .and_then(Path::file_name)
                .and_then(|name| name.to_str())
                .map_or_else(
                    || crate::i18n::gettext(app.locale, "Image").into_owned(),
                    str::to_owned,
                )
        });
    let message = preview.message().to_owned();
    let sender = viewer_sender(app, item, chat, &message);
    let title = viewer_title(
        title,
        sender.as_deref(),
        app.chat(chat).is_some_and(|known| known.is_group()),
    );
    // The file already on the computer, when the item has one: the header
    // offers Save as for it, as the message menu does, instead of fetching it
    // again and leaving the viewer.
    let saved = item.and_then(|item| item.path.clone());
    let has_message = item.is_some();
    // A motion photo's clip, when the photo on screen has one.
    let motion = app
        .conversations
        .get(chat)
        .and_then(|conversation| conversation.message(&message))
        .and_then(|row| match &row.content {
            crate::model::Content::Image {
                motion: Some(motion),
                ..
            } => Some(motion.clone()),
            _ => None,
        });
    let hd = is_hd_photo(app, item, chat, &message, clip);
    ui.allocate_ui_with_layout(
        ui.available_size(),
        Layout::right_to_left(Align::Center),
        |ui| {
            // The actions are laid out from the right edge first, and the title
            // takes what is left of the row, truncated: a long chat name used to
            // run under the icons.
            if theme::icon_button(
                ui,
                Icon::X,
                18.0,
                palette.secondary,
                palette.text,
                crate::i18n::gettext(app.locale, "Close preview (Esc)").as_ref(),
            )
            .clicked()
            {
                actions.push(Action::CloseImagePreview);
            }
            if let Some(path) = preview.path() {
                if theme::icon_button(
                    ui,
                    Icon::ExternalLink,
                    18.0,
                    palette.secondary,
                    palette.text,
                    crate::i18n::gettext(app.locale, "Open in another app").as_ref(),
                )
                .clicked()
                {
                    actions.push(Action::OpenFile(path.to_owned()));
                }
                let copy_hint = format!(
                    "{} ({})",
                    crate::i18n::gettext(app.locale, "Copy image"),
                    super::keys::label("Ctrl+C"),
                );
                // A clip is played, never decoded as an image, so copying it
                // could only fail: the action is left out here, and the
                // shortcut is gated on the same rule in `keys`.
                if !clip
                    && theme::icon_button(
                        ui,
                        Icon::Copy,
                        18.0,
                        palette.secondary,
                        palette.text,
                        &copy_hint,
                    )
                    .clicked()
                {
                    actions.push(Action::CopyImage(path.to_owned()));
                }
            }
            if let Some(motion) = &motion {
                motion_button(app, ui, preview, motion, chat, &message, actions);
            }
            // Zoom is for a picture: a clip fills the stage at its own shape,
            // so the controls are left out while one is on screen.
            if !clip {
                ui.add_space(8.0);
                // Right to left: zoom in, the current scale, zoom out.
                if theme::icon_button(
                    ui,
                    Icon::Plus,
                    18.0,
                    palette.secondary,
                    palette.text,
                    crate::i18n::gettext(app.locale, "Zoom in").as_ref(),
                )
                .clicked()
                {
                    actions.push(Action::ZoomImageIn);
                }
                // One control shows the scale and switches between fitting the
                // window and the original size.
                let (label, hint, action) = if preview.is_fit() {
                    (
                        crate::i18n::gettext(app.locale, "Fit").into_owned(),
                        crate::i18n::gettext(app.locale, "Show at original size"),
                        Action::ImageActualSize,
                    )
                } else {
                    (
                        format!("{:.0}%", preview.zoom() * 100.0),
                        crate::i18n::gettext(app.locale, "Fit to the window (0)"),
                        Action::FitImage,
                    )
                };
                if theme::soft_button(ui, &palette, None, &label, false)
                    .on_hover_text(hint)
                    .clicked()
                {
                    actions.push(action);
                }
                if theme::icon_button(
                    ui,
                    Icon::Minus,
                    18.0,
                    palette.secondary,
                    palette.text,
                    crate::i18n::gettext(app.locale, "Zoom out").as_ref(),
                )
                .clicked()
                {
                    actions.push(Action::ZoomImageOut);
                }
            }
            // What the message itself can do, when the viewer knows which one
            // it is. A picture opened on its own has nothing to act on.
            if has_message {
                ui.add_space(8.0);
                if theme::icon_button(
                    ui,
                    Icon::Reply,
                    18.0,
                    palette.secondary,
                    palette.text,
                    crate::i18n::gettext(app.locale, "Reply").as_ref(),
                )
                .clicked()
                {
                    actions.push(Action::CloseImagePreview);
                    actions.push(Action::Reply(message.clone()));
                }
                if theme::icon_button(
                    ui,
                    Icon::Smile,
                    18.0,
                    palette.secondary,
                    palette.text,
                    crate::i18n::gettext(app.locale, "React").as_ref(),
                )
                .clicked()
                {
                    // The viewer draws after the picker, so it has to go first:
                    // otherwise the picker opens behind it and cannot be used.
                    actions.push(Action::CloseImagePreview);
                    actions.push(Action::OpenReactionPicker {
                        chat: chat.to_owned(),
                        message: message.clone(),
                        beside_menu: false,
                        from_list: false,
                    });
                }
                if theme::icon_button(
                    ui,
                    Icon::Forward,
                    18.0,
                    palette.secondary,
                    palette.text,
                    crate::i18n::gettext(app.locale, "Forward").as_ref(),
                )
                .clicked()
                {
                    actions.push(Action::CloseImagePreview);
                    actions.push(Action::ShowDialog(Dialog::Forward {
                        chat: chat.to_owned(),
                        messages: vec![message.clone()],
                    }));
                }
                match saved {
                    // Already on the computer: hand it to the save dialog, the
                    // way the message menu does.
                    Some(path) => {
                        let name = path
                            .file_name()
                            .and_then(|name| name.to_str())
                            .unwrap_or("attachment")
                            .to_owned();
                        if theme::icon_button(
                            ui,
                            Icon::Download,
                            18.0,
                            palette.secondary,
                            palette.text,
                            crate::i18n::gettext(app.locale, "Save as…").as_ref(),
                        )
                        .clicked()
                        {
                            actions.push(Action::CloseImagePreview);
                            actions.push(Action::SaveAttachmentAs { path, name });
                        }
                    }
                    // Not here yet: fetch it right in place, keeping the viewer open.
                    None => {
                        if theme::icon_button(
                            ui,
                            Icon::Download,
                            18.0,
                            palette.secondary,
                            palette.text,
                            crate::i18n::gettext(app.locale, "Download").as_ref(),
                        )
                        .clicked()
                        {
                            actions.push(Action::Download {
                                // Asked for in the viewer.
                                manual: true,
                                card: preview.card(),
                                chat: chat.to_owned(),
                                message: message.clone(),
                            });
                        }
                    }
                }
                if theme::icon_button(
                    ui,
                    Icon::MessageCircle,
                    18.0,
                    palette.secondary,
                    palette.text,
                    crate::i18n::gettext(app.locale, "Show in the chat").as_ref(),
                )
                .clicked()
                {
                    // Closing leaves the chat where it was, so the message the
                    // viewer was showing is brought into view. `ScrollTo` also
                    // pages older archive history toward it when it is not in
                    // the transcript yet, which is the usual case after
                    // stepping back through the album.
                    actions.push(Action::CloseImagePreview);
                    actions.push(Action::ScrollTo(message.clone()));
                }
                ui.add_space(8.0);
            }
            if !clip {
                if !has_message {
                    ui.add_space(8.0);
                }
                if info_toggle_button(ui, &palette, app.locale, preview.show_exif()).clicked() {
                    actions.push(Action::ToggleImageExif);
                }
                ui.add_space(8.0);
            }
            // Last, so it takes what the actions left, scrolling if it needs
            // more rather than drawn under them.
            ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                let pill_w = hd.then(|| hd_pill_width(ui, &palette));
                let spacing = ui.spacing().item_spacing.x;
                let show_hd = pill_w.is_some_and(|w| ui.available_width() >= w + spacing + 24.0);
                let title_limit = if let Some(w) = pill_w.filter(|_| show_hd) {
                    (ui.available_width() - w - spacing).max(1.0)
                } else {
                    ui.available_width().max(1.0)
                };
                ui.scope(|ui| {
                    ui.set_max_width(title_limit);
                    crate::ui::widgets::scrolling_text(
                        ui,
                        &title,
                        theme::semibold(14.0),
                        palette.text,
                        theater_chrome(&palette).title_fade,
                    );
                });
                if show_hd {
                    hd_pill(ui, &palette);
                }
            });
        },
    );
}

fn hd_pill_width(ui: &egui::Ui, palette: &theme::Palette) -> f32 {
    ui.painter()
        .layout_no_wrap("HD".to_owned(), theme::semibold(10.5), palette.text)
        .size()
        .x
        + 12.0
}

/// Small subtle bordered `HD` pill beside the viewer's title when showing an HD photo.
fn hd_pill(ui: &mut egui::Ui, palette: &theme::Palette) {
    let label = ui
        .painter()
        .layout_no_wrap("HD".to_owned(), theme::semibold(10.5), palette.text);
    let size = vec2(label.size().x + 12.0, 19.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::hover());
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Label, ui.is_enabled(), "HD"));
    let radius = rect.height() / 2.0;
    ui.painter()
        .rect_filled(rect, radius, palette.secondary.gamma_multiply(0.14));
    ui.painter().rect_stroke(
        rect,
        radius,
        Stroke::new(1.0, palette.secondary.gamma_multiply(0.45)),
        egui::StrokeKind::Inside,
    );
    ui.painter().galley(
        pos2(
            rect.center().x - label.size().x / 2.0,
            rect.center().y - label.size().y / 2.0,
        ),
        label,
        palette.text,
    );
}

/// Plays a motion photo's clip over the photo, or goes back to the photo
/// while it plays. A clip not downloaded yet is fetched first, and a failed
/// download says why; a click tries again.
fn motion_button(
    app: &App,
    ui: &mut egui::Ui,
    preview: &PreviewState,
    motion: &crate::model::Motion,
    chat: &str,
    message: &str,
    actions: &mut Vec<Action>,
) {
    let palette = app.palette;
    if matches!(motion.state, crate::model::MediaState::Downloading) {
        let (rect, _) = ui.allocate_exact_size(Vec2::splat(26.0), Sense::hover());
        theme::paint_spinner(ui, rect, 18.0, palette.secondary);
        return;
    }
    let playing = preview.motion().is_some();
    let (icon, hint) = match &motion.state {
        crate::model::MediaState::Failed(error) if !playing => (
            Icon::CircleAlert,
            std::borrow::Cow::Borrowed(error.as_str()),
        ),
        _ if playing => (
            Icon::Image,
            crate::i18n::gettext(app.locale, "Show the photo"),
        ),
        _ => (
            Icon::Play,
            crate::i18n::gettext(app.locale, "Play motion photo"),
        ),
    };
    if !theme::icon_button(ui, icon, 18.0, palette.secondary, palette.text, &hint).clicked() {
        return;
    }
    actions.push(match (playing, &motion.path) {
        (true, _) => Action::ViewImage {
            message: message.to_owned(),
            card: None,
        },
        (false, Some(path)) => Action::ExpandVideo {
            message: message.to_owned(),
            path: path.clone(),
        },
        (false, None) => Action::DownloadMotion {
            chat: chat.to_owned(),
            message: message.to_owned(),
        },
    });
}

/// Maximum decoded RGBA bytes allowed for unseen album neighbors prefetched
/// ahead of time: half of [`crate::image_cache::BUDGET`] so prefetching never
/// crowds out active textures.
const PREFETCH_BUDGET: usize = crate::image_cache::BUDGET / 2;

/// Info (`i`) toggle button in the viewer header for still photos.
/// Highlights with a subtle accent pill while the floating EXIF popover is open.
fn info_toggle_button(
    ui: &mut egui::Ui,
    palette: &theme::Palette,
    locale: crate::i18n::Locale,
    active: bool,
) -> egui::Response {
    let tooltip = format!("{} (I)", crate::i18n::gettext(locale, "Photo info"));
    if !active {
        return theme::icon_button(
            ui,
            Icon::Info,
            18.0,
            palette.secondary,
            palette.text,
            &tooltip,
        );
    }
    let size = Vec2::splat(18.0 + theme::ICON_BUTTON_PAD);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let fill = if response.hovered() {
        palette.accent.gamma_multiply(0.24)
    } else {
        palette.accent.gamma_multiply(0.16)
    };
    let stroke = Stroke::new(1.0, palette.accent.gamma_multiply(0.55));
    ui.painter().rect_filled(rect, CornerRadius::same(8), fill);
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(8),
        stroke,
        egui::StrokeKind::Inside,
    );
    theme::paint_icon(ui, Icon::Info, rect, 18.0, palette.accent);
    response.widget_info(|| {
        egui::WidgetInfo::selected(egui::Role::Button, ui.is_enabled(), true, &tooltip)
    });
    theme::reveal_focus(&response);
    theme::focus_outline(ui, response.id, rect, 8.0);
    #[cfg(any(test, feature = "demo"))]
    crate::ui::focus::name_button(ui.ctx(), &tooltip, response.id);
    response
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text(tooltip)
}

/// Option B floating EXIF inspector popover anchored at the top-right of the
/// viewer stage. Returns the painted card rectangle for click-through guards.
#[allow(clippy::too_many_arguments)]
fn exif_popover(
    app: &App,
    ui: &mut egui::Ui,
    stage: Rect,
    preview: &PreviewState,
    item: Option<&MediaItem>,
    hd: bool,
    sender: Option<&str>,
    texture_size: Option<[u32; 2]>,
    actions: &mut Vec<Action>,
) -> Rect {
    let palette = app.palette;
    let max_width = (stage.width() - 24.0).max(200.0);
    let width = EXIF_POPOVER_WIDTH.min(max_width);
    let inset_x = 20.0_f32.min(((stage.width() - width) * 0.5).max(8.0));
    let inset_y = 12.0;
    let origin = pos2(stage.right() - inset_x - width, stage.top() + inset_y);
    let max_height = (stage.height() - inset_y * 2.0).max(120.0);
    let bounds = Rect::from_min_size(origin, vec2(width, max_height));

    let path = preview.path();
    let file_name = path
        .and_then(Path::file_name)
        .and_then(|name| name.to_str())
        .map(str::to_owned);
    let loaded = path.and_then(|path| exif_for_path(ui.ctx(), path));
    let loading = path.is_some() && loaded.is_none();
    let exif = loaded.unwrap_or_default();

    let card_fill = if palette.dark {
        Color32::from_rgb(20, 28, 34)
    } else {
        Color32::WHITE
    };
    let card_stroke = if palette.dark {
        Stroke::new(1.0, Color32::from_white_alpha(26))
    } else {
        Stroke::new(1.0, Color32::from_black_alpha(24))
    };
    let card_shadow = egui::Shadow {
        offset: [0, 8],
        blur: 24,
        spread: 0,
        color: if palette.dark {
            Color32::from_black_alpha(130)
        } else {
            Color32::from_black_alpha(38)
        },
    };
    let strip_fill = if palette.dark {
        Color32::from_rgb(13, 19, 24)
    } else {
        Color32::from_rgb(243, 245, 247)
    };
    let strip_stroke = if palette.dark {
        Stroke::new(1.0, Color32::from_white_alpha(20))
    } else {
        Stroke::new(1.0, Color32::from_black_alpha(16))
    };
    let hairline = if palette.dark {
        Stroke::new(1.0, Color32::from_white_alpha(18))
    } else {
        Stroke::new(1.0, Color32::from_black_alpha(16))
    };

    let mut pop_ui = ui.new_child(
        UiBuilder::new()
            .id_salt("image-preview-exif-popover")
            .max_rect(bounds)
            .layout(Layout::top_down(Align::LEFT)),
    );
    pop_ui.set_clip_rect(stage);

    let frame = Frame::new()
        .fill(card_fill)
        .stroke(card_stroke)
        .corner_radius(CornerRadius::same(14))
        .inner_margin(Margin::symmetric(16, 14))
        .shadow(card_shadow);

    let frame_resp = frame.show(&mut pop_ui, |ui| {
        let content_w = (width - 32.0).max(160.0);
        ui.set_width(content_w);
        ui.spacing_mut().item_spacing = vec2(8.0, 0.0);

        // --- Header: camera/filename + subtitle on left, HD & color badges on right ---
        let title_text = exif
            .camera
            .clone()
            .or_else(|| file_name.clone())
            .unwrap_or_else(|| crate::i18n::gettext(app.locale, "Photo").into_owned());
        let subtitle_text = if loading {
            crate::i18n::gettext(app.locale, "Reading photo info…").into_owned()
        } else if let Some(lens) = &exif.lens {
            lens.clone()
        } else if exif.camera.is_some() || exif.has_exposure() || exif.captured.is_some() {
            if hd {
                crate::i18n::gettext(app.locale, "HD photo").into_owned()
            } else {
                crate::i18n::gettext(app.locale, "WhatsApp photo").into_owned()
            }
        } else if hd {
            crate::i18n::gettext(app.locale, "HD photo · EXIF stripped").into_owned()
        } else {
            crate::i18n::gettext(app.locale, "Standard photo · EXIF stripped").into_owned()
        };

        let badge_gap = 5.0;
        let color_badge = exif.color_badge.as_deref();
        let mut badges_w = 0.0_f32;
        if hd {
            badges_w += exif_badge_width(ui, "HD");
        }
        if let Some(badge) = color_badge {
            if badges_w > 0.0 {
                badges_w += badge_gap;
            }
            badges_w += exif_badge_width(ui, badge);
        }
        let title_w = if badges_w > 0.0 {
            (content_w - badges_w - 8.0).max(80.0)
        } else {
            content_w
        };

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            // Left: title truncated cleanly on one line.
            let title_line = crate::ui::widgets::line(
                ui,
                &title_text,
                theme::semibold(14.5),
                palette.text,
                title_w,
                1,
            );
            let (title_rect, _) = ui
                .allocate_exact_size(vec2(title_w, title_line.size().y.max(20.0)), Sense::hover());
            title_line.paint(
                ui,
                pos2(
                    title_rect.min.x,
                    title_rect.center().y - title_line.size().y * 0.5,
                ),
                palette.text,
            );

            // Right: HD + wide-gamut/HDR badges.
            if badges_w > 0.0 {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = badge_gap;
                    if let Some(badge) = color_badge {
                        let (fill, border, text) = if palette.dark {
                            (
                                Color32::from_rgba_unmultiplied(64, 156, 255, 36),
                                Color32::from_rgba_unmultiplied(96, 178, 255, 95),
                                Color32::from_rgb(122, 192, 255),
                            )
                        } else {
                            (
                                Color32::from_rgba_unmultiplied(0, 112, 224, 24),
                                Color32::from_rgba_unmultiplied(0, 112, 224, 72),
                                Color32::from_rgb(0, 96, 196),
                            )
                        };
                        exif_badge(ui, badge, fill, border, text);
                    }
                    if hd {
                        let (fill, border, text) = if palette.dark {
                            (
                                palette.accent.gamma_multiply(0.18),
                                palette.accent.gamma_multiply(0.55),
                                palette.accent_hover,
                            )
                        } else {
                            (
                                palette.accent.gamma_multiply(0.14),
                                palette.accent.gamma_multiply(0.45),
                                palette.accent,
                            )
                        };
                        exif_badge(ui, "HD", fill, border, text);
                    }
                });
            }
        });

        ui.add_space(2.0);
        let sub_line = crate::ui::widgets::line(
            ui,
            &subtitle_text,
            theme::regular(12.0),
            palette.secondary,
            content_w,
            1,
        );
        let (_, sub_rect) = ui.allocate_space(vec2(content_w, sub_line.size().y));
        sub_line.paint(ui, sub_rect.min, palette.secondary);

        // --- Optical exposure strip (only when exposure tags exist) ---
        let exposure_parts = exif.exposure_parts();
        if !exposure_parts.is_empty() {
            ui.add_space(12.0);
            let (strip_rect, _) = ui.allocate_exact_size(vec2(content_w, 32.0), Sense::hover());
            ui.painter()
                .rect_filled(strip_rect, CornerRadius::same(9), strip_fill);
            ui.painter().rect_stroke(
                strip_rect,
                CornerRadius::same(9),
                strip_stroke,
                egui::StrokeKind::Inside,
            );
            let mut job = egui::text::LayoutJob::default();
            let val_fmt = egui::TextFormat::simple(
                theme::tabular(fastframe_fonts::Weight::Medium, 12.5),
                palette.text,
            );
            let sep_fmt = egui::TextFormat::simple(theme::regular(12.5), palette.dim);
            for (idx, part) in exposure_parts.iter().enumerate() {
                if idx > 0 {
                    job.append("  ·  ", 0.0, sep_fmt.clone());
                }
                job.append(part, 0.0, val_fmt.clone());
            }
            let galley = ui.painter().layout_job(job);
            let text_pos = pos2(
                (strip_rect.center().x - galley.size().x * 0.5).max(strip_rect.min.x + 8.0),
                strip_rect.center().y - galley.size().y * 0.5,
            );
            ui.painter().galley(text_pos, galley, palette.text);
        }

        // --- 2×2 Metadata Grid ---
        ui.add_space(12.0);
        let col_gap = 12.0;
        let left_w = ((content_w - col_gap) * 0.56).floor();
        let right_w = (content_w - col_gap - left_w).max(60.0);

        let res_val = exif
            .resolution_text(texture_size)
            .unwrap_or_else(|| "—".to_owned());
        let size_val = exif.file_size_text().unwrap_or_else(|| "—".to_owned());
        let (date_label, date_val) = if let Some(captured) = &exif.captured {
            ("CAPTURED", captured.clone())
        } else if let Some(ts) = item.map(|i| i.timestamp).filter(|&t| t > 0) {
            ("SENT", crate::util::moment_stamp(app.locale, ts))
        } else {
            ("CAPTURED", "—".to_owned())
        };
        let cs_val = exif
            .color_space
            .clone()
            .unwrap_or_else(|| "sRGB".to_owned());

        exif_grid_row(
            ui,
            &palette,
            left_w,
            right_w,
            col_gap,
            ("RESOLUTION", &res_val, true),
            ("FILE SIZE", &size_val, true),
        );
        ui.add_space(10.0);
        exif_grid_row(
            ui,
            &palette,
            left_w,
            right_w,
            col_gap,
            (date_label, &date_val, false),
            ("COLOR SPACE", &cs_val, false),
        );

        // --- Hairline + Footer row ---
        ui.add_space(12.0);
        let (line_rect, _) = ui.allocate_exact_size(vec2(content_w, 1.0), Sense::hover());
        ui.painter()
            .hline(line_rect.x_range(), line_rect.center().y, hairline);
        ui.add_space(10.0);

        let now = ui.input(|input| input.time);
        let copied_until = ui
            .ctx()
            .data(|data| data.get_temp::<f64>(exif_copied_until_id()))
            .unwrap_or(0.0);
        let copied = now < copied_until;
        if copied {
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(120));
        }

        let copy_label = if copied {
            crate::i18n::gettext(app.locale, "Copied")
        } else {
            crate::i18n::gettext(app.locale, "Copy")
        };
        let copy_galley = ui.painter().layout_no_wrap(
            copy_label.clone().into_owned(),
            theme::medium(12.0),
            if copied { palette.accent } else { palette.text },
        );
        let copy_btn_w = (copy_galley.size().x + 22.0).max(54.0);
        let left_footer_w = (content_w - copy_btn_w - 8.0).max(80.0);

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            // Left: GPS + Open in Maps ↗, or Sent by <sender>, or filename.
            let (left_rect, _) = ui.allocate_exact_size(vec2(left_footer_w, 26.0), Sense::hover());
            if let Some((lat, lon)) = exif.gps {
                let coords = PhotoExif::format_gps(lat, lon);
                let maps_label = format!("{} ↗", crate::i18n::gettext(app.locale, "Open in Maps"));
                let maps_galley = ui.painter().layout_no_wrap(
                    maps_label.clone(),
                    theme::medium(11.5),
                    palette.accent,
                );
                let sep_galley = ui.painter().layout_no_wrap(
                    " · ".to_owned(),
                    theme::regular(11.5),
                    palette.dim,
                );
                let coords_max_w =
                    (left_rect.width() - maps_galley.size().x - sep_galley.size().x).max(0.0);
                let mut cursor_x = left_rect.min.x;
                if coords_max_w >= 48.0 {
                    let coords_line = crate::ui::widgets::line(
                        ui,
                        &coords,
                        theme::tabular(fastframe_fonts::Weight::Regular, 11.5),
                        palette.secondary,
                        coords_max_w,
                        1,
                    );
                    let cy = left_rect.center().y - coords_line.size().y * 0.5;
                    coords_line.paint(ui, pos2(cursor_x, cy), palette.secondary);
                    cursor_x += coords_line.size().x;
                    let sy = left_rect.center().y - sep_galley.size().y * 0.5;
                    ui.painter()
                        .galley(pos2(cursor_x, sy), sep_galley, palette.dim);
                    cursor_x += ui
                        .painter()
                        .layout_no_wrap(" · ".to_owned(), theme::regular(11.5), palette.dim)
                        .size()
                        .x;
                }
                let link_rect = Rect::from_min_size(
                    pos2(cursor_x, left_rect.min.y),
                    vec2(
                        maps_galley
                            .size()
                            .x
                            .min(left_rect.max.x - cursor_x)
                            .max(0.0),
                        left_rect.height(),
                    ),
                );
                let link_resp = ui
                    .interact(
                        link_rect,
                        egui::Id::unique("image-preview-exif-maps"),
                        Sense::click(),
                    )
                    .on_hover_cursor(egui::CursorIcon::PointingHand);
                let link_color = if link_resp.hovered() {
                    palette.accent_hover
                } else {
                    palette.accent
                };
                let painted_galley = ui.painter().layout_no_wrap(
                    maps_label.clone(),
                    theme::medium(11.5),
                    link_color,
                );
                ui.painter().galley(
                    pos2(
                        link_rect.min.x,
                        link_rect.center().y - painted_galley.size().y * 0.5,
                    ),
                    painted_galley,
                    link_color,
                );
                link_resp.widget_info(|| {
                    egui::WidgetInfo::labeled(egui::Role::Link, ui.is_enabled(), &maps_label)
                });
                theme::reveal_focus(&link_resp);
                if link_resp.clicked() {
                    actions.push(Action::OpenUrl(PhotoExif::map_url(lat, lon)));
                }
            } else {
                let fallback_text = sender
                    .filter(|s| !s.is_empty())
                    .map(|who| {
                        crate::i18n::gettext(app.locale, "Sent by {name}").replace("{name}", who)
                    })
                    .or_else(|| file_name.clone())
                    .unwrap_or_default();
                if !fallback_text.is_empty() {
                    let line = crate::ui::widgets::line(
                        ui,
                        &fallback_text,
                        theme::regular(11.5),
                        palette.secondary,
                        left_rect.width(),
                        1,
                    );
                    line.paint(
                        ui,
                        pos2(left_rect.min.x, left_rect.center().y - line.size().y * 0.5),
                        palette.secondary,
                    );
                }
            }

            // Right: Copy button.
            ui.add_space(8.0);
            let (btn_rect, btn_resp) =
                ui.allocate_exact_size(vec2(copy_btn_w, 26.0), Sense::click());
            let btn_fill = if copied {
                palette.accent.gamma_multiply(0.16)
            } else if btn_resp.hovered() {
                if palette.dark {
                    Color32::from_rgb(41, 54, 64)
                } else {
                    Color32::from_rgb(230, 235, 240)
                }
            } else if palette.dark {
                Color32::from_rgb(31, 42, 50)
            } else {
                Color32::from_rgb(240, 243, 246)
            };
            let btn_stroke = if copied {
                Stroke::new(1.0, palette.accent.gamma_multiply(0.5))
            } else if palette.dark {
                Stroke::new(1.0, Color32::from_white_alpha(24))
            } else {
                Stroke::new(1.0, Color32::from_black_alpha(22))
            };
            ui.painter()
                .rect_filled(btn_rect, CornerRadius::same(7), btn_fill);
            ui.painter().rect_stroke(
                btn_rect,
                CornerRadius::same(7),
                btn_stroke,
                egui::StrokeKind::Inside,
            );
            ui.painter().galley(
                pos2(
                    btn_rect.center().x - copy_galley.size().x * 0.5,
                    btn_rect.center().y - copy_galley.size().y * 0.5,
                ),
                copy_galley,
                if copied { palette.accent } else { palette.text },
            );
            btn_resp.widget_info(|| {
                egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), copy_label.as_ref())
            });
            theme::reveal_focus(&btn_resp);
            theme::focus_outline(ui, btn_resp.id, btn_rect, 7.0);
            if btn_resp
                .on_hover_cursor(egui::CursorIcon::PointingHand)
                .clicked()
            {
                let mut for_copy = exif.clone();
                if (for_copy.width.is_none() || for_copy.height.is_none())
                    && let Some([w, h]) = texture_size
                {
                    for_copy.width = Some(w);
                    for_copy.height = Some(h);
                }
                let summary = for_copy.summary_text(file_name.as_deref(), hd, sender);
                ui.ctx().copy_text(summary);
                ui.ctx().data_mut(|data| {
                    data.insert_temp(exif_copied_until_id(), now + EXIF_COPY_FEEDBACK_SECS);
                });
                ui.ctx().request_repaint();
            }
        });
    });

    frame_resp.response.rect
}

fn exif_badge_width(ui: &egui::Ui, label: &str) -> f32 {
    ui.painter()
        .layout_no_wrap(label.to_owned(), theme::semibold(10.5), Color32::WHITE)
        .size()
        .x
        + 12.0
}

fn exif_badge(ui: &mut egui::Ui, label: &str, fill: Color32, border: Color32, text_color: Color32) {
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), theme::semibold(10.5), text_color);
    let size = vec2(galley.size().x + 12.0, 20.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::hover());
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Label, ui.is_enabled(), label));
    ui.painter().rect_filled(rect, CornerRadius::same(5), fill);
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(5),
        Stroke::new(1.0, border),
        egui::StrokeKind::Inside,
    );
    ui.painter().galley(
        pos2(
            rect.center().x - galley.size().x * 0.5,
            rect.center().y - galley.size().y * 0.5,
        ),
        galley,
        text_color,
    );
}

fn exif_grid_row(
    ui: &mut egui::Ui,
    palette: &theme::Palette,
    left_w: f32,
    right_w: f32,
    gap: f32,
    left: (&str, &str, bool),
    right: (&str, &str, bool),
) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        exif_grid_cell(ui, palette, left_w, left.0, left.1, left.2);
        ui.add_space(gap);
        exif_grid_cell(ui, palette, right_w, right.0, right.1, right.2);
    });
}

fn exif_grid_cell(
    ui: &mut egui::Ui,
    palette: &theme::Palette,
    width: f32,
    label: &str,
    value: &str,
    tabular: bool,
) {
    ui.allocate_ui_with_layout(vec2(width, 32.0), Layout::top_down(Align::LEFT), |ui| {
        ui.spacing_mut().item_spacing.y = 2.0;
        let lbl = crate::ui::widgets::line(ui, label, theme::semibold(9.5), palette.dim, width, 1);
        let (_, lbl_rect) = ui.allocate_space(vec2(width, lbl.size().y));
        lbl.paint(ui, lbl_rect.min, palette.dim);

        let font = if tabular {
            theme::tabular(fastframe_fonts::Weight::Medium, 12.5)
        } else {
            theme::medium(12.5)
        };
        let val = crate::ui::widgets::line(ui, value, font, palette.text, width, 1);
        let (_, val_rect) = ui.allocate_space(vec2(width, val.size().y));
        val.paint(ui, val_rect.min, palette.text);
    });
}

/// Result of drawing a still photo on the viewer stage.
struct StillDraw {
    /// The visible photo (or placeholder) rectangle and the surrounding field
    /// where a click closes the viewer.
    drawn: Option<(Rect, Rect)>,
    /// Whether the full-resolution photo itself finished uploading.
    ready: bool,
    /// Fallback pixel dimensions from the loaded texture or declared metadata.
    texture_size: Option<[u32; 2]>,
}

/// Fallback decoded RGBA byte estimate when declared dimensions are absent
/// from the loaded conversation (e.g. older archive album items): 16 MiB
/// (~2048×2048 RGBA), avoiding any disk I/O on the UI thread.
const DEFAULT_ESTIMATED_TEXTURE_BYTES: usize = 16 * 1024 * 1024;

/// Estimated decoded RGBA byte size of a neighbor photo, read from the loaded
/// conversation's declared dimensions when available, or [`DEFAULT_ESTIMATED_TEXTURE_BYTES`]
/// when dimensions are absent so the UI thread never performs disk I/O.
fn estimated_texture_bytes(app: &App, chat: &str, neighbor: &MediaItem) -> Option<usize> {
    let Some(size) = declared_dimensions(app, chat, &neighbor.id, neighbor.card) else {
        return Some(DEFAULT_ESTIMATED_TEXTURE_BYTES);
    };
    let (width, height) = (size.x as u32, size.y as u32);
    if width == 0 || height == 0 {
        return Some(DEFAULT_ESTIMATED_TEXTURE_BYTES);
    }
    usize::try_from(width)
        .ok()?
        .checked_mul(usize::try_from(height).ok()?)?
        .checked_mul(4)
}

/// Pre-uploads the `[next, prev]` downloaded photo neighbors in the album (and
/// triggers automatic network downloads for immediate undownloaded neighbors
/// when `auto_download` is enabled) so stepping with the arrow keys or trackpad
/// swipe renders immediately without waiting on disk, decoding, or network.
///
/// Initiates prefetching and touches neighbors only once per active photo,
/// within [`PREFETCH_BUDGET`], so subsequent frames never re-pin unseen
/// neighbors against [`crate::image_cache::sweep`].
fn prefetch_neighbors(
    app: &App,
    ctx: &egui::Context,
    preview: &mut PreviewState,
    chat: &str,
    album: &[MediaItem],
    position: Option<usize>,
    actions: &mut Vec<Action>,
) {
    if let Some(pending) = preview.prefetch_pending_mut() {
        if pending.is_empty() {
            return;
        }
        pending.retain(|uri| {
            // If `image_cache::sweep` already evicted a still-pending prefetch
            // under memory pressure, drop it instead of restarting the decode.
            if !crate::image_cache::is_resident(ctx, uri) {
                return false;
            }
            match egui::Image::new(uri.clone())
                .texture_options(VIEWER_TEXTURE_OPTIONS)
                .load_for_size(ctx, Vec2::INFINITY)
            {
                Ok(egui::load::TexturePoll::Ready { .. }) => false,
                Ok(egui::load::TexturePoll::Pending { .. }) => true,
                Err(_) => {
                    crate::image_cache::untrack(ctx, uri);
                    false
                }
            }
        });
        return;
    }

    let Some(index) = position else {
        return;
    };
    let mut planned_bytes = 0usize;
    let mut pending = Vec::new();
    for neighbor_index in neighbor_indices(index, album.len()) {
        let Some(neighbor) = album.get(neighbor_index) else {
            continue;
        };
        if neighbor.video {
            continue;
        }
        let Some(path) = neighbor.path.as_deref() else {
            // Pre-download immediate neighbor photos when auto-download is
            // enabled so they are already local before stepping to them.
            if app.settings.auto_download
                && !chat.is_empty()
                && !neighbor.id.is_empty()
                && app
                    .viewer_media_state
                    .get(&neighbor.id)
                    .is_none_or(|state| matches!(state, crate::model::MediaState::Idle))
            {
                let allowed = app
                    .conversations
                    .get(chat)
                    .and_then(|conversation| conversation.message(&neighbor.id))
                    .and_then(|row| media_for(&row.content, neighbor.card))
                    .is_none_or(|media| {
                        matches!(media.state, crate::model::MediaState::Idle)
                            && media.is_within_download_limit()
                    });
                if allowed {
                    actions.push(Action::Download {
                        manual: false,
                        card: neighbor.card,
                        chat: chat.to_owned(),
                        message: neighbor.id.clone(),
                    });
                }
            }
            continue;
        };
        if crate::model::gallery_kind_for_path(path) != Some(crate::model::GalleryKind::Photo) {
            continue;
        }
        let Some(bytes) = estimated_texture_bytes(app, chat, neighbor) else {
            continue;
        };
        let Some(next_total) = planned_bytes.checked_add(bytes) else {
            continue;
        };
        if next_total > PREFETCH_BUDGET {
            continue;
        }
        planned_bytes = next_total;

        let uri = crate::util::image_uri(path);
        // Touch once before loading so `BoundedImageLoader`'s
        // `image_cache::sized` callback records the decoded byte size; load
        // via `egui::Image` so `.webp` URIs use the same `#0` frame key as
        // `still()`. On failure, untrack the URI so broken or missing
        // neighbors are never pinned.
        crate::image_cache::touch(ctx, &uri);
        match egui::Image::new(uri.clone())
            .texture_options(VIEWER_TEXTURE_OPTIONS)
            .load_for_size(ctx, Vec2::INFINITY)
        {
            Ok(egui::load::TexturePoll::Ready { .. }) => {}
            Ok(egui::load::TexturePoll::Pending { .. }) => pending.push(uri),
            Err(_) => crate::image_cache::untrack(ctx, &uri),
        }
    }
    *preview.prefetch_pending_mut() = Some(pending);
}

/// Neighbor album indices in prefetch order (`[next, prev]`).
fn neighbor_indices(index: usize, len: usize) -> Vec<usize> {
    if index >= len {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(2);
    if let Some(next) = index.checked_add(1)
        && next < len
    {
        out.push(next);
    }
    if let Some(prev) = index.checked_sub(1) {
        out.push(prev);
    }
    out
}

/// The media entry for `message` (or one of its carousel cards).
fn media_for(content: &crate::model::Content, card: Option<usize>) -> Option<&crate::model::Media> {
    match card {
        None => content.media(),
        Some(index) => match content {
            crate::model::Content::Interactive {
                card: Some(card), ..
            } => card.carousel.get(index)?.image.as_ref(),
            _ => None,
        },
    }
}

/// Known pixel dimensions of `message` (or one of its carousel cards) from the
/// loaded conversation, when available, so an inline thumbnail placeholder
/// never upscales past a small original photo's 1:1 size.
fn declared_dimensions(app: &App, chat: &str, message: &str, card: Option<usize>) -> Option<Vec2> {
    let content = &app.conversations.get(chat)?.message(message)?.content;
    let media = media_for(content, card)?;
    let (width, height) = (media.width?, media.height?);
    (width > 0 && height > 0).then_some(vec2(width as f32, height as f32))
}

/// Snaps the photo rectangle to physical device pixels when fitted or shown at
/// 1:1 original size so pixels do not blur across subpixel boundaries.
fn snap_preview_rect(rect: Rect, preview: &PreviewState, ppp: f32) -> Rect {
    if !ppp.is_finite() || ppp <= 0.0 {
        return rect;
    }
    let snap = |v: f32| (v * ppp).round() / ppp;
    if preview.is_fit() {
        let min = pos2(snap(rect.min.x), snap(rect.min.y));
        let size = vec2(
            if rect.width() > 0.0 {
                snap(rect.width()).max(1.0 / ppp)
            } else {
                rect.width()
            },
            if rect.height() > 0.0 {
                snap(rect.height()).max(1.0 / ppp)
            } else {
                rect.height()
            },
        );
        Rect::from_min_size(min, size)
    } else if (preview.zoom() - 1.0).abs() < 1e-4
        || (ppp > 1.0 && (preview.zoom() - 1.0 / ppp).abs() < 1e-4)
    {
        let min = pos2(snap(rect.min.x), snap(rect.min.y));
        Rect::from_min_size(min, rect.size())
    } else {
        rect
    }
}

/// Paints the best already-resident preview while a full-resolution photo is
/// still decoding: first any already-resident scaled copy of the file (chat
/// bubble, carousel card, or album tile, drawn at the exact final display
/// size), then an already-resident inline thumbnail (capped to known original
/// dimensions so a small photo never pops), then the previous viewer photo
/// from this session, falling back to a spinner only when none is ready.
/// Returns the painted placeholder rectangle when one was drawn.
#[allow(clippy::too_many_arguments)]
fn paint_loading_placeholder(
    ui: &egui::Ui,
    preview: &PreviewState,
    path: &Path,
    thumbnail: Option<&[u8]>,
    declared_size: Option<Vec2>,
    chat: &str,
    message: &str,
    stage: Rect,
    palette: &theme::Palette,
) -> Option<Rect> {
    let canvas = stage.size();
    let ppp = ui.ctx().pixels_per_point();
    let full_uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
    let current_uri = crate::util::image_uri(path);

    if let Some(scaled_uri) = crate::image_cache::resident_scaled(ui.ctx(), &current_uri)
        && let Ok(egui::load::TexturePoll::Ready { texture }) =
            egui::Image::new(scaled_uri.clone()).load_for_size(ui.ctx(), canvas)
    {
        crate::image_cache::touch(ui.ctx(), &scaled_uri);
        let size = display_size(texture.size, canvas, preview.is_fit(), preview.zoom());
        let rect = snap_preview_rect(Rect::from_center_size(stage.center(), size), preview, ppp);
        ui.painter()
            .image(texture.id, rect, full_uv, egui::Color32::WHITE);
        return Some(rect);
    }

    if thumbnail.is_some() {
        let key = match preview.card() {
            Some(card) => super::conversation::carousel_thumbnail_key(message, card),
            None => message.to_owned(),
        };
        let uri = super::conversation::thumbnail_uri_key(chat, &key);
        if crate::image_cache::is_resident(ui.ctx(), &uri)
            && let Ok(egui::load::TexturePoll::Ready { texture }) =
                egui::Image::new(uri.clone()).load_for_size(ui.ctx(), canvas)
        {
            crate::image_cache::touch(ui.ctx(), &uri);
            let rect = match declared_size {
                Some(original) => {
                    let size = display_size(original, canvas, preview.is_fit(), preview.zoom());
                    Rect::from_center_size(stage.center(), size)
                }
                None => fit_within(texture.size, stage),
            };
            let rect = snap_preview_rect(rect, preview, ppp);
            ui.painter()
                .image(texture.id, rect, full_uv, egui::Color32::WHITE);
            return Some(rect);
        }
    }

    if let Some(prev_uri) = preview.held_photo()
        && prev_uri != current_uri
        && crate::image_cache::is_resident(ui.ctx(), prev_uri)
        && let Ok(egui::load::TexturePoll::Ready { texture }) =
            egui::Image::new(prev_uri.to_owned())
                .texture_options(VIEWER_TEXTURE_OPTIONS)
                .load_for_size(ui.ctx(), canvas)
    {
        crate::image_cache::touch(ui.ctx(), prev_uri);
        let size = display_size(texture.size, canvas, true, 1.0);
        let rect = snap_preview_rect(Rect::from_center_size(stage.center(), size), preview, ppp);
        ui.painter()
            .image(texture.id, rect, full_uv, egui::Color32::WHITE);
        return Some(rect);
    }

    theme::paint_spinner(ui, stage, 28.0, palette.accent);
    None
}

/// The picture itself, zoomed and panned exactly as before.
#[allow(clippy::too_many_arguments)]
fn still(
    app: &mut App,
    ui: &mut egui::Ui,
    preview: &mut PreviewState,
    path: Option<&Path>,
    thumbnail: Option<&[u8]>,
    video: bool,
    chat: &str,
    message: &str,
    stage: Rect,
    blocked_rect: Option<Rect>,
    actions: &mut Vec<Action>,
) -> StillDraw {
    let palette = app.palette;
    let canvas = stage.size();
    // An item whose attachment is not here yet is shown for what it is, with
    // its thumbnail and a way to fetch it, instead of standing in for another
    // picture.
    let Some(path) = path else {
        preview.clear_held_photo();
        let idle = crate::model::MediaState::Idle;
        let state = app.viewer_media_state.get(message).unwrap_or(&idle);
        pending(
            app,
            ui,
            thumbnail,
            video,
            message,
            preview.card(),
            chat,
            stage,
            state,
            actions,
        );
        return StillDraw {
            drawn: None,
            ready: false,
            texture_size: None,
        };
    };
    // Registered with the image cache like every other draw site, so a sweep
    // never releases the picture while it is on screen.
    let image = crate::ui::widgets::file_image(ui, path).texture_options(VIEWER_TEXTURE_OPTIONS);
    match image.load_for_size(ui.ctx(), canvas) {
        Ok(egui::load::TexturePoll::Ready { texture }) => {
            let current_uri = crate::util::image_uri(path);
            preview.set_held_photo(current_uri.clone());
            let ppp = ui.ctx().pixels_per_point();
            let base_size = texture.size;
            let fitted_size = display_size(base_size, canvas, true, 1.0);
            if base_size.x > 0.0 {
                preview.set_fit_scale(fitted_size.x / base_size.x);
            }
            let target_scale = preview.scale();
            let target_size = display_size(base_size, canvas, preview.is_fit(), preview.zoom());
            let item_key = (
                chat.to_owned(),
                message.to_owned(),
                preview.card(),
                current_uri,
            );
            let mut zstate = ui
                .ctx()
                .data(|data| data.get_temp::<ViewerZoomState>(zoom_state_id()))
                .filter(|state| state.item == item_key)
                .unwrap_or_else(|| {
                    ui.ctx()
                        .data_mut(|data| data.remove::<ZoomHud>(zoom_hud_id()));
                    ViewerZoomState {
                        item: item_key,
                        target_scale,
                        drawn_scale: target_scale,
                        anim: None,
                    }
                });
            let scroll_id = ui.make_persistent_id(egui::IdSalt::new("image-preview-scroll"));
            let trackpad = app.scrolling.from_trackpad();
            let pending_offset = crate::ui::widgets::take_scroll_offset(ui.ctx(), scroll_id);
            let prev_drawn_size = base_size * zstate.drawn_scale;
            let current_offset = pending_offset.unwrap_or_else(|| {
                let raw = egui::scroll_area::State::load(ui.ctx(), scroll_id)
                    .map(|state| state.clamped_offset())
                    .unwrap_or(Vec2::ZERO);
                let limit = (canvas.max(prev_drawn_size) - canvas).max(Vec2::ZERO);
                raw.clamp(Vec2::ZERO, limit)
            });
            let now = ui.input(|input| input.time);
            // Read before the scroll area, which would otherwise take the
            // wheel. Resize and anchor the scroll offset on the SAME frame so
            // pinch and wheel zoom stay locked under the pointer with zero lag.
            let pointer_blocked = blocked_rect.is_some_and(|rect| ui.rect_contains_pointer(rect));
            let (size, forced_offset, animating) = if !pointer_blocked
                && let Some((factor, pointer)) = zoom_input(ui, stage, trackpad)
            {
                if zstate.anim.take().is_some() {
                    preview.set_zoom(zstate.drawn_scale);
                }
                let before_size = prev_drawn_size;
                preview.zoom_by(factor);
                let new_scale = preview.scale();
                let new_size = display_size(base_size, canvas, preview.is_fit(), preview.zoom());
                let anchored = crate::image_preview::anchored_offset(
                    canvas,
                    before_size,
                    new_size,
                    current_offset,
                    pointer,
                    pointer,
                );
                zstate.target_scale = new_scale;
                zstate.drawn_scale = new_scale;
                record_zoom_hud(ui.ctx(), app.locale, preview, now);
                (new_size, Some(anchored), false)
            } else {
                // Header buttons and keyboard shortcuts mutate `preview`
                // between frames: detect target changes and smoothly ease
                // around the viewport center on the same frame.
                if (target_scale - zstate.target_scale).abs() > 1e-4 {
                    zstate.anim = Some(ZoomAnim {
                        start_time: now,
                        duration: ZOOM_ANIM_DURATION,
                        from_scale: zstate.drawn_scale,
                        to_scale: target_scale,
                        from_offset: current_offset,
                        from_point: canvas / 2.0,
                        to_point: canvas / 2.0,
                    });
                    zstate.target_scale = target_scale;
                    record_zoom_hud(ui.ctx(), app.locale, preview, now);
                }
                // Cancel any running zoom ease if the user starts panning.
                if zstate.anim.is_some()
                    && ui.input(|input| {
                        (input.pointer.primary_down() && input.pointer.is_decidedly_dragging())
                            || input.smooth_scroll_delta.length_sq() > 0.0
                    })
                {
                    zstate.anim = None;
                }
                if let Some(anim) = zstate.anim {
                    let raw_t = ((now - anim.start_time) / anim.duration).clamp(0.0, 1.0) as f32;
                    let ease = 1.0 - (1.0 - raw_t).powi(3);
                    let cur_scale = anim.from_scale + (anim.to_scale - anim.from_scale) * ease;
                    let from_size = base_size * anim.from_scale;
                    let cur_size = base_size * cur_scale;
                    let cur_target = anim.from_point + (anim.to_point - anim.from_point) * ease;
                    let cur_offset = crate::image_preview::anchored_offset(
                        canvas,
                        from_size,
                        cur_size,
                        anim.from_offset,
                        anim.from_point,
                        cur_target,
                    );
                    zstate.drawn_scale = cur_scale;
                    let still_running = raw_t < 1.0;
                    if still_running {
                        ui.ctx().request_repaint();
                    } else {
                        zstate.anim = None;
                    }
                    (cur_size, Some(cur_offset), still_running)
                } else {
                    zstate.drawn_scale = target_scale;
                    (target_size, pending_offset, false)
                }
            };
            let overflows_stage = size.x > canvas.x + 0.5 || size.y > canvas.y + 0.5;
            let area = egui::ScrollArea::both()
                .id_salt("image-preview-scroll")
                .auto_shrink([false, false])
                // egui drags only on touch screens by default; only grab when
                // the zoomed photo actually overflows the stage.
                .scroll_source(egui::scroll_area::ScrollSource {
                    drag: if overflows_stage {
                        egui::scroll_area::DragScroll::Always
                    } else {
                        egui::scroll_area::DragScroll::Never
                    },
                    ..Default::default()
                });
            let area = if overflows_stage {
                area.on_hover_cursor(egui::CursorIcon::Grab)
                    .on_drag_cursor(egui::CursorIcon::Grabbing)
            } else {
                area.on_hover_cursor(egui::CursorIcon::Default)
                    .on_drag_cursor(egui::CursorIcon::Default)
            };
            let area = match forced_offset {
                Some(anchored) => area.scroll_offset(anchored),
                None => area,
            };
            let output = area.show(ui, |ui| {
                ui.allocate_ui_with_layout(
                    canvas.max(size),
                    Layout::centered_and_justified(egui::Direction::TopDown),
                    |ui| {
                        let image_sense = if cfg!(target_os = "macos") && preview.is_fit() {
                            egui::Sense::click_and_drag()
                        } else {
                            egui::Sense::click()
                        };
                        let (allocated, image_response) = ui.allocate_exact_size(size, image_sense);
                        image_response.widget_info(|| egui::WidgetInfo::new(egui::Role::Image));
                        let photo_rect = if animating {
                            allocated
                        } else {
                            snap_preview_rect(allocated, preview, ppp)
                        };
                        if ui.is_rect_visible(photo_rect)
                            && !crate::macos_hdr::paint_photo(ui, path, photo_rect)
                        {
                            ui.painter().image(
                                texture.id,
                                photo_rect,
                                Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                                egui::Color32::WHITE,
                            );
                        }
                        #[cfg(target_os = "macos")]
                        if preview.is_fit() {
                            let drag_id = image_response.id.with("viewer-drag-started");
                            if !ui.input(|i| i.pointer.primary_down()) {
                                ui.ctx().data_mut(|d| d.remove::<bool>(drag_id));
                            } else if image_response.dragged()
                                && !ui
                                    .ctx()
                                    .data(|d| d.get_temp::<bool>(drag_id).unwrap_or(false))
                                && ui.input(|i| {
                                    i.pointer
                                        .press_origin()
                                        .zip(i.pointer.latest_pos())
                                        .is_some_and(|(a, b)| a.distance(b) >= 10.0)
                                })
                            {
                                ui.ctx().data_mut(|d| d.insert_temp(drag_id, true));
                                crate::macos_native::begin_file_drag(path, photo_rect);
                            }
                        }
                        // The same three actions the header offers, on the
                        // picture itself: copy it, save it, or hand it to
                        // another app.
                        let copy_label = crate::i18n::gettext(app.locale, "Copy image");
                        let save_label = crate::i18n::gettext(app.locale, "Save as…");
                        let open_label = crate::i18n::gettext(app.locale, "Open in another app");
                        let pointer_pos = ui.input(|input| input.pointer.interact_pos());
                        fastframe_ui::Menu::new().min_width(180.0).show_context(
                            &image_response,
                            |ui| {
                                if crate::ui::menu::item(ui, Some(Icon::Copy), &copy_label) {
                                    app.actions.push(Action::CopyImage(path.to_owned()));
                                }
                                #[cfg(target_os = "macos")]
                                if crate::ui::menu::item(
                                    ui,
                                    Some(Icon::FileText),
                                    &crate::i18n::gettext(app.locale, "Copy text from image"),
                                ) {
                                    app.actions
                                        .push(Action::RecognizeImageText(path.to_owned()));
                                }
                                if crate::ui::menu::item(ui, Some(Icon::Download), &save_label) {
                                    let name = path
                                        .file_name()
                                        .and_then(|name| name.to_str())
                                        .unwrap_or("image.png")
                                        .to_owned();
                                    app.actions.push(Action::SaveAttachmentAs {
                                        path: path.to_owned(),
                                        name,
                                    });
                                }
                                #[cfg(target_os = "macos")]
                                if crate::ui::menu::item(
                                    ui,
                                    Some(Icon::Forward),
                                    &crate::i18n::gettext(app.locale, "Share…"),
                                ) {
                                    app.actions.push(Action::ShareFile {
                                        path: path.to_owned(),
                                        pos: pointer_pos,
                                    });
                                }
                                if crate::ui::menu::item(ui, Some(Icon::ExternalLink), &open_label)
                                {
                                    app.actions.push(Action::OpenFile(path.to_owned()));
                                }
                            },
                        );
                        (
                            photo_rect,
                            image_response
                                .interact_pointer_pos()
                                .filter(|_| image_response.double_clicked()),
                        )
                    },
                )
                .inner
            });
            let (picture, double_clicked) = output.inner;
            // A double click smoothly toggles between fitting the window and
            // zooming in: crisp 1:1 physical pixels for high-resolution HD
            // photos, 100% for medium photos, or 2x when the photo already
            // fills the stage near 100%, gliding the clicked point to center.
            if let Some(pos) =
                double_clicked.filter(|pos| blocked_rect.is_none_or(|rect| !rect.contains(*pos)))
            {
                let from_scale = zstate.drawn_scale;
                let from_offset = output.state.clamped_offset();
                if preview.is_fit() {
                    let one_to_one = if ppp.is_finite() && ppp > 1.0 {
                        1.0 / ppp
                    } else {
                        1.0
                    };
                    if preview.scale() < one_to_one * 0.85 {
                        preview.set_zoom(one_to_one);
                    } else if preview.scale() < 0.85 {
                        preview.actual_size();
                    } else {
                        preview.set_zoom((preview.scale() * 2.0).min(4.0));
                    }
                } else {
                    crate::macos_native::haptic_alignment();
                    preview.fit();
                }
                let next_target = preview.scale();
                zstate.target_scale = next_target;
                zstate.anim = Some(ZoomAnim {
                    start_time: now,
                    duration: ZOOM_ANIM_DURATION,
                    from_scale,
                    to_scale: next_target,
                    from_offset,
                    from_point: pos - stage.min,
                    to_point: canvas / 2.0,
                });
                record_zoom_hud(ui.ctx(), app.locale, preview, now);
                ui.ctx().request_repaint();
            }
            ui.ctx()
                .data_mut(|data| data.insert_temp(zoom_state_id(), zstate));
            // The part of the picture the scroll area leaves on screen, and the
            // field around it that is not a scroll bar.
            let overflows = [
                output.content_size.x > output.inner_rect.width(),
                output.content_size.y > output.inner_rect.height(),
            ];
            let field = without_scroll_bars(stage, overflows, &ui.spacing().scroll);
            let texture_size = (base_size.x > 0.0 && base_size.y > 0.0)
                .then_some([base_size.x.round() as u32, base_size.y.round() as u32]);
            StillDraw {
                drawn: Some((picture.intersect(output.inner_rect), field)),
                ready: true,
                texture_size,
            }
        }
        Ok(egui::load::TexturePoll::Pending { .. }) => {
            let declared = declared_dimensions(app, chat, message, preview.card());
            let drawn = paint_loading_placeholder(
                ui, preview, path, thumbnail, declared, chat, message, stage, &palette,
            )
            .map(|rect| {
                let visible = rect.intersect(stage);
                // Claim clicks on the visible loading photo so they do not
                // fall through to the modal backdrop and close the viewer.
                ui.interact(
                    visible,
                    egui::Id::unique("image-preview-placeholder"),
                    Sense::CLICK,
                );
                (visible, stage)
            });
            StillDraw {
                drawn,
                ready: false,
                texture_size: declared.map(|d| [d.x.round() as u32, d.y.round() as u32]),
            }
        }
        Err(_) => {
            preview.clear_held_photo();
            let path = path.to_owned();
            ui.allocate_ui_with_layout(
                canvas,
                Layout::centered_and_justified(egui::Direction::TopDown),
                |ui| {
                    ui.label(crate::i18n::gettext(
                        app.locale,
                        "This image could not be displayed in ZapFast.",
                    ));
                    if ui
                        .button(crate::i18n::gettext(app.locale, "Open externally"))
                        .clicked()
                    {
                        app.actions.push(Action::OpenFile(path.clone()));
                    }
                },
            );
            StillDraw {
                drawn: None,
                ready: false,
                texture_size: None,
            }
        }
    }
}

/// An item whose attachment has not been downloaded: its own thumbnail, the
/// clip or picture it is, and the button that fetches it. Nothing here stands
/// in for another file.
#[allow(clippy::too_many_arguments)]
fn pending(
    app: &App,
    ui: &mut egui::Ui,
    thumbnail: Option<&[u8]>,
    video: bool,
    message: &str,
    card: Option<usize>,
    chat: &str,
    stage: Rect,
    state: &crate::model::MediaState,
    actions: &mut Vec<Action>,
) {
    let palette = app.palette;
    let disc = Rect::from_center_size(stage.center(), Vec2::splat(220.0));
    if let Some(bytes) = thumbnail {
        egui::Image::new(thumbnail_uri(ui.ctx(), chat, message, bytes))
            .fit_to_exact_size(disc.size())
            .corner_radius(8.0)
            .paint_at(ui, disc);
    } else {
        theme::paint_icon(
            ui,
            if video { Icon::Video } else { Icon::Image },
            disc,
            48.0,
            palette.secondary,
        );
    }
    // Automatically fetch undownloaded photos when stepping through the
    // gallery under normal auto-download rules so browsing does not stall on
    // manual Download buttons.
    if !video
        && app.settings.auto_download
        && matches!(state, crate::model::MediaState::Idle)
        && !chat.is_empty()
        && !message.is_empty()
    {
        let allowed = app
            .conversations
            .get(chat)
            .and_then(|conversation| conversation.message(message))
            .and_then(|row| media_for(&row.content, card))
            .is_none_or(|media| {
                matches!(media.state, crate::model::MediaState::Idle)
                    && media.is_within_download_limit()
            });
        if allowed {
            actions.push(Action::Download {
                manual: false,
                card,
                chat: chat.to_owned(),
                message: message.to_owned(),
            });
            theme::paint_spinner(ui, disc, 28.0, palette.text);
            return;
        }
    }
    // A download that is running says so, and one that failed shows the
    // worker's own message, the way the chat bubble does: a button that
    // looks dead is what the review asked to avoid.
    if matches!(state, crate::model::MediaState::Downloading) {
        theme::paint_spinner(ui, disc, 28.0, palette.text);
        return;
    }
    let button = Rect::from_center_size(
        pos2(stage.center().x, disc.bottom() + 34.0),
        vec2(160.0, 32.0),
    );
    if let crate::model::MediaState::Failed(error) = state {
        ui.painter().text(
            pos2(stage.center().x, disc.bottom() + 12.0),
            egui::Align2::CENTER_CENTER,
            error,
            theme::regular(12.5),
            palette.danger,
        );
    }
    let response = ui
        .interact(
            button,
            egui::Id::unique("viewer-pending-download"),
            Sense::click(),
        )
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    ui.painter().rect_filled(button, 6.0, palette.surface_hover);
    ui.painter().text(
        button.center(),
        egui::Align2::CENTER_CENTER,
        crate::i18n::gettext(app.locale, "Download"),
        theme::regular(13.5),
        palette.text,
    );
    response.widget_info(|| {
        egui::WidgetInfo::labeled(
            egui::Role::Button,
            ui.is_enabled(),
            crate::i18n::gettext(app.locale, "Download").as_ref(),
        )
    });
    theme::reveal_focus(&response);
    if response.clicked() {
        actions.push(Action::Download {
            // Asked for in the viewer.
            manual: true,
            card,
            chat: chat.to_owned(),
            message: message.to_owned(),
        });
    }
}

/// A video plays in place, through the same player the chat bubble uses, so it
/// carries sound and its position is the one the player reports.
#[allow(clippy::too_many_arguments)]
fn video(
    app: &mut App,
    ui: &mut egui::Ui,
    path: Option<&Path>,
    thumbnail: Option<&[u8]>,
    stage: Rect,
    chat: &str,
    message: &str,
    actions: &mut Vec<Action>,
) -> Option<Rect> {
    let palette = app.palette;
    // A clip keeps its own shape: the decoded frame knows it, and 16:9 is only
    // what an undecoded poster falls back to.
    let status = app.video.status(message);
    let aspect = status
        .as_ref()
        .and_then(|status| status.frame.as_ref())
        .map(|frame| frame.resolution())
        .filter(|size| size[0] > 0 && size[1] > 0)
        .map_or_else(
            || vec2(16.0, 9.0),
            |size| vec2(size[0] as f32, size[1] as f32),
        );
    let size = fit(aspect, stage.size());
    let media = Rect::from_center_size(stage.center(), size);
    // The player pauses a clip it has not been told about for 1.5 s, so the
    // viewer has to say it is still on screen, as the chat renderer does.
    app.video.saw(message);
    match status.as_ref().and_then(|status| status.frame.clone()) {
        Some(frame) => {
            ui.painter().image(
                frame.id(),
                media,
                Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                egui::Color32::WHITE,
            );
        }
        None => {
            ui.painter().rect_filled(media, 8.0, palette.shadow);
            if let Some(bytes) = thumbnail {
                egui::Image::new(thumbnail_uri(ui.ctx(), chat, message, bytes))
                    .fit_to_exact_size(media.size())
                    .corner_radius(8.0)
                    .paint_at(ui, media);
            }
        }
    }
    // Clicking the frame plays or pauses, as in the bubble. A clip that is not
    // here yet is offered for download instead.
    let response = ui
        .interact(media, egui::Id::unique("viewer-video"), Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    let downloading = path.is_none()
        && matches!(
            app.viewer_media_state.get(message),
            Some(crate::model::MediaState::Downloading)
        );
    let failed = match (path, app.viewer_media_state.get(message)) {
        (None, Some(crate::model::MediaState::Failed(error))) => Some(error.as_str()),
        _ => None,
    };
    let label = if path.is_some() {
        crate::i18n::gettext(app.locale, "Play or pause the video")
    } else {
        crate::i18n::gettext(app.locale, "Download")
    };
    response.widget_info(|| {
        egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), label.as_ref())
    });
    theme::reveal_focus(&response);
    if response.clicked() && !downloading {
        match path {
            Some(path) => actions.push(Action::PlayVideo {
                message: message.to_owned(),
                path: path.to_owned(),
            }),
            None => actions.push(Action::Download {
                // Asked for in the viewer.
                manual: true,
                card: None,
                chat: chat.to_owned(),
                message: message.to_owned(),
            }),
        }
    }
    // A double click puts a video back in its message, as it did when it
    // covered the window on its own.
    if response.double_clicked() && path.is_some() {
        actions.push(Action::CloseImagePreview);
    }
    if let (Some(status), Some(path)) = (status.as_ref(), path) {
        // Loaded in the player: the bubble's own controls, along the bottom of
        // the frame (play, the time, the seek bar, the sound, and back to the
        // message), inside the frame, since the body is clipped to the stage.
        if status.frame.is_none() {
            let disc = Rect::from_center_size(media.center(), Vec2::splat(64.0));
            theme::paint_spinner(ui, disc, 28.0, palette.text);
        }
        super::conversation::video_controls(
            ui,
            &super::conversation::VideoControls {
                player: &app.video,
                locale: app.locale,
                accent: palette.accent,
                expanded: true,
                window: true,
            },
            message,
            path,
            media,
            status,
            actions,
        );
    } else if downloading {
        let disc = Rect::from_center_size(media.center(), Vec2::splat(64.0));
        ui.painter()
            .circle_filled(disc.center(), 32.0, palette.shadow);
        theme::paint_spinner(ui, disc, 28.0, palette.text);
    } else {
        let disc = Rect::from_center_size(media.center(), Vec2::splat(64.0));
        ui.painter()
            .circle_filled(disc.center(), 32.0, palette.shadow);
        // A control painted over a picture, so it stays light on its own scrim
        // in either theme, exactly as the bubble paints the same button.
        theme::paint_icon(ui, Icon::Play, disc, 28.0, palette.text);
        if let Some(error) = failed {
            // Inside the frame. A wide window makes the 16:9 rectangle as
            // tall as the stage, and the body is clipped to the stage, so a
            // line below the frame is never seen.
            ui.painter().text(
                pos2(media.center().x, media.bottom() - 18.0),
                egui::Align2::CENTER_CENTER,
                error,
                theme::regular(12.5),
                palette.danger,
            );
        }
    }
    Some(media)
}

/// The album along the bottom: a thumbnail per item, the current one ringed.
#[allow(clippy::too_many_arguments)]
fn strip_bar(
    app: &App,
    ui: &mut egui::Ui,
    album: &[MediaItem],
    chat: &str,
    current: (&str, Option<usize>),
    rect: Rect,
    prepend_delta: usize,
    actions: &mut Vec<Action>,
) {
    let palette = app.palette;
    let chrome = theater_chrome(&palette);
    let is_current = |item: &MediaItem| (item.id.as_str(), item.card) == current;
    ui.painter().rect_filled(rect, 0.0, chrome.bar_fill);
    ui.painter()
        .hline(rect.x_range(), rect.top() + 0.5, chrome.hairline);
    let inner = rect.shrink2(vec2(STRIP_PAD, STRIP_PAD));
    let show_loading_older = app.viewer_media_loading_older
        || app
            .conversations
            .get(chat)
            .is_some_and(|conversation| conversation.fetching_phone);
    let left_slots = usize::from(show_loading_older);
    let total_slots = album.len() + left_slots;
    // Only the room the row cannot fill becomes padding. Adding half the width
    // on each side whatever the row needs made the content wider than the
    // strip, so the bar showed even for three items.
    let pitch = THUMB + STRIP_GAP;
    let row = total_slots as f32 * THUMB + total_slots.saturating_sub(1) as f32 * STRIP_GAP;
    let pad = ((inner.width() - row) * 0.5).max(0.0);
    let total_width = row + 2.0 * pad;
    let max_scroll = (total_width - inner.width()).max(0.0);
    // The strip is centred on the current item once, when the viewer moves to
    // another one. Asking for it every frame fights the wheel and the bar: egui
    // pulls the strip back to the current thumbnail as soon as the user scrolls
    // it by hand, so the album could never be browsed with the mouse.
    // The key carries the chat as well as the message: ids are scoped to a
    // chat, so the same id in another chat is another item and has to be
    // centred on its own.
    let centred = egui::Id::unique("viewer-strip-centred");
    let last: Option<(String, String, Option<usize>)> =
        ui.ctx().data(|data| data.get_temp(centred));
    let key = (chat.to_owned(), current.0.to_owned(), current.1);
    let moved = last.as_ref() != Some(&key);
    if moved {
        ui.ctx().data_mut(|data| data.insert_temp(centred, key));
    }
    let prev_layout: Option<(f32, bool)> = ui.ctx().data(|data| data.get_temp(strip_layout_id()));
    ui.ctx()
        .data_mut(|data| data.insert_temp(strip_layout_id(), (pad, show_loading_older)));
    let mut child = ui.new_child(UiBuilder::new().max_rect(inner));
    let strip_scroll_id = child.make_persistent_id(egui::IdSalt::new("viewer-strip"));
    let mut current_x = egui::scroll_area::State::load(ui.ctx(), strip_scroll_id)
        .map(|state| state.clamped_offset().x);
    let mut forced_offset: Option<f32> = None;
    if prepend_delta > 0 {
        // Keep the existing thumbnails visually pinned at the exact same
        // horizontal position when older items prepend to the left.
        let (prev_pad, prev_left_slot) = prev_layout.unwrap_or((pad, false));
        let old_origin = prev_pad + usize::from(prev_left_slot) as f32 * pitch;
        let new_origin = pad + (left_slots + prepend_delta) as f32 * pitch;
        let shift = new_origin - old_origin;
        if let Some(x) = current_x {
            let adjusted = (x + shift).clamp(0.0, max_scroll);
            current_x = Some(adjusted);
            forced_offset = Some(adjusted);
        }
        if let Some(target) = ui
            .ctx()
            .data(|data| data.get_temp::<f32>(strip_target_id()))
        {
            ui.ctx().data_mut(|data| {
                data.insert_temp(strip_target_id(), (target + shift).clamp(0.0, max_scroll));
            });
        }
    } else if let Some((prev_pad, prev_left_slot)) = prev_layout
        && prev_left_slot != show_loading_older
        && let Some(x) = current_x
    {
        if prev_left_slot && !show_loading_older && x > 0.0 {
            let shift = pad - (prev_pad + pitch);
            let adjusted = (x + shift).clamp(0.0, max_scroll);
            current_x = Some(adjusted);
            forced_offset = Some(adjusted);
        } else if !prev_left_slot && show_loading_older && x > pitch {
            let shift = (pad + pitch) - prev_pad;
            let adjusted = (x + shift).clamp(0.0, max_scroll);
            current_x = Some(adjusted);
            forced_offset = Some(adjusted);
        }
    }
    if moved && let Some(index) = album.iter().position(is_current) {
        let item_center = pad + (left_slots + index) as f32 * pitch + THUMB * 0.5;
        let target = (item_center - inner.width() * 0.5).clamp(0.0, max_scroll);
        if last.is_none() {
            // Jump immediately when the viewer first opens.
            forced_offset = Some(target);
            ui.ctx()
                .data_mut(|data| data.remove::<f32>(strip_target_id()));
        } else {
            // Smoothly lerp when stepping between photos.
            ui.ctx()
                .data_mut(|data| data.insert_temp(strip_target_id(), target));
        }
    }
    if forced_offset.is_none()
        && let Some(target) = ui
            .ctx()
            .data(|data| data.get_temp::<f32>(strip_target_id()))
    {
        let user_scrolling = ui.rect_contains_pointer(rect)
            && ui.input(|input| {
                input.smooth_scroll_delta.length_sq() > 0.0 || input.pointer.primary_down()
            });
        if user_scrolling {
            ui.ctx()
                .data_mut(|data| data.remove::<f32>(strip_target_id()));
        } else {
            let current_x = current_x.unwrap_or(target);
            if (target - current_x).abs() < 0.75 {
                forced_offset = Some(target);
                ui.ctx()
                    .data_mut(|data| data.remove::<f32>(strip_target_id()));
            } else {
                let dt = ui.input(|input| input.stable_dt.min(0.05));
                let factor = 1.0 - (-18.0 * dt).exp();
                forced_offset = Some(current_x + (target - current_x) * factor);
                ui.ctx().request_repaint();
            }
        }
    }
    // Thin floating overlay scrollbar over the strip with no clunky rail.
    {
        let scroll = &mut child.spacing_mut().scroll;
        scroll.floating = true;
        scroll.bar_width = 5.0;
        scroll.floating_width = 4.0;
        scroll.floating_allocated_width = 0.0;
        scroll.bar_inner_margin = 2.0;
        scroll.bar_outer_margin = 2.0;
        scroll.foreground_color = true;
    }
    let area = egui::ScrollArea::horizontal()
        .id_salt("viewer-strip")
        .auto_shrink([false, false]);
    let area = match forced_offset {
        Some(offset) => area.horizontal_scroll_offset(offset),
        None => area,
    };
    area.show_viewport(&mut child, |ui, viewport| {
        let strip_h = inner.height().max(THUMB);
        let (strip_rect, _) = ui.allocate_exact_size(vec2(total_width, strip_h), Sense::hover());
        if album.is_empty() {
            return;
        }
        let thumb_top = strip_rect.center().y - THUMB * 0.5;
        if show_loading_older {
            let loader_rect =
                Rect::from_min_size(pos2(strip_rect.min.x + pad, thumb_top), Vec2::splat(THUMB));
            if ui.is_rect_visible(loader_rect) {
                ui.painter()
                    .rect_filled(loader_rect, 6.0, palette.surface_hover);
                ui.painter().rect_stroke(
                    loader_rect,
                    CornerRadius::same(6),
                    chrome.hairline,
                    egui::StrokeKind::Inside,
                );
                theme::paint_spinner(ui, loader_rect, 20.0, palette.secondary);
            }
        }
        let items_origin = pad + left_slots as f32 * pitch;
        let first = (((viewport.min.x - items_origin) / pitch).floor() as isize - 4)
            .clamp(0, album.len().saturating_sub(1) as isize) as usize;
        let last = (((viewport.max.x - items_origin) / pitch).ceil() as isize + 4)
            .clamp(0, album.len().saturating_sub(1) as isize) as usize;
        if app.viewer_media_chat.as_deref() == Some(chat) {
            if first <= 5
                && !app.viewer_media_loading_older
                && (!app.viewer_media_older_exhausted || app.viewer_can_fetch_phone(chat))
            {
                actions.push(Action::LoadMoreViewerMedia { older: true });
            }
            if last + 5 >= album.len()
                && !app.viewer_media_loading_newer
                && !app.viewer_media_newer_exhausted
            {
                actions.push(Action::LoadMoreViewerMedia { older: false });
            }
        }
        let mut strip_downloads = 0usize;
        const MAX_STRIP_DOWNLOADS: usize = 8;
        for (index, item) in album.iter().enumerate().take(last + 1).skip(first) {
            let x = strip_rect.min.x + items_origin + index as f32 * pitch;
            let thumb_rect = Rect::from_min_size(pos2(x, thumb_top), Vec2::splat(THUMB));
            let response = ui.interact(
                thumb_rect,
                ui.scope_id().with(("strip-thumb", &item.id, item.card)),
                Sense::click(),
            );
            if ui.is_rect_visible(thumb_rect) {
                thumb(ui, &palette, chat, item, thumb_rect, is_current(item));
            } else {
                warm_thumb(ui, chat, item);
            }
            // Parallel auto-download for visible strip photos missing both a
            // local file and an inline archive thumbnail so `[image]` tiles
            // populate concurrently over HTTP/2 instead of one by one.
            if strip_downloads < MAX_STRIP_DOWNLOADS
                && !item.video
                && item.path.is_none()
                && item.thumbnail.is_none()
                && app.settings.auto_download
                && !chat.is_empty()
                && !item.id.is_empty()
                && app
                    .viewer_media_state
                    .get(&item.id)
                    .is_none_or(|state| matches!(state, crate::model::MediaState::Idle))
            {
                let allowed = app
                    .conversations
                    .get(chat)
                    .and_then(|conversation| conversation.message(&item.id))
                    .and_then(|row| media_for(&row.content, item.card))
                    .is_none_or(|media| {
                        matches!(media.state, crate::model::MediaState::Idle)
                            && media.is_within_download_limit()
                    });
                if allowed {
                    strip_downloads += 1;
                    actions.push(Action::Download {
                        manual: false,
                        card: item.card,
                        chat: chat.to_owned(),
                        message: item.id.clone(),
                    });
                }
            }
            // Custom-painted and clickable, so it needs the same focus
            // reveal and label every other custom control registers.
            // The kind is looked up on its own so both literals stay
            // direct arguments of `gettext` and the extractor emits
            // them; picking between them inside the call hides both.
            let kind = if item.video {
                crate::i18n::gettext(app.locale, "Video")
            } else {
                crate::i18n::gettext(app.locale, "Photo")
            };
            let label = format!("{} {}", kind, index + 1);
            response.widget_info(|| {
                egui::WidgetInfo::selected(
                    egui::Role::Button,
                    ui.is_enabled(),
                    is_current(item),
                    &label,
                )
            });
            theme::reveal_focus(&response);
            if response
                .on_hover_cursor(egui::CursorIcon::PointingHand)
                .clicked()
            {
                actions.push(Action::ViewImage {
                    message: item.id.clone(),
                    card: item.card,
                });
            }
        }
    });
}

/// Where a strip tile's picture comes from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tile {
    /// The thumbnail the archive stored with the message.
    Stored,
    /// A crisp scaled decode generated from the downloaded file off the UI thread.
    Downloaded,
    /// The message's kind icon while neither a stored preview nor a file is available.
    Icon,
}

fn tile_of(item: &MediaItem) -> Tile {
    if !item.video && item.path.is_some() {
        Tile::Downloaded
    } else if item.thumbnail.is_some() {
        Tile::Stored
    } else if item.path.is_some() {
        Tile::Downloaded
    } else {
        Tile::Icon
    }
}

#[cfg(test)]
mod title_tests {
    use super::viewer_title;

    #[test]
    fn a_group_names_the_sender_before_its_own_name() {
        assert_eq!(
            viewer_title("Studio".into(), Some("Ada"), true),
            "Ada · Studio"
        );
    }

    #[test]
    fn a_one_to_one_chat_keeps_its_own_name() {
        assert_eq!(viewer_title("Ada".into(), Some("Ada"), false), "Ada");
    }

    #[test]
    fn an_unknown_sender_keeps_the_chat_name() {
        assert_eq!(viewer_title("Studio".into(), None, true), "Studio");
        assert_eq!(viewer_title("Studio".into(), Some(""), true), "Studio");
    }
}

#[cfg(test)]
mod tile_tests {
    use super::*;
    use crate::model::MediaItem;
    use std::path::PathBuf;

    #[test]
    fn strip_thumbnails_crop_the_longer_side_without_stretching() {
        for (width, height, uv) in [
            (
                120,
                40,
                Rect::from_min_max(pos2(1.0 / 3.0, 0.0), pos2(2.0 / 3.0, 1.0)),
            ),
            (
                40,
                120,
                Rect::from_min_max(pos2(0.0, 1.0 / 3.0), pos2(1.0, 2.0 / 3.0)),
            ),
            (
                400,
                40,
                Rect::from_min_max(pos2(0.45, 0.0), pos2(0.55, 1.0)),
            ),
            (
                40,
                400,
                Rect::from_min_max(pos2(0.0, 0.45), pos2(1.0, 0.55)),
            ),
            (40, 40, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0))),
        ] {
            for video in [false, true] {
                let ctx = egui::Context::default();
                egui_extras::install_image_loaders(&ctx);
                let mut png = std::io::Cursor::new(Vec::new());
                image::RgbImage::from_pixel(width, height, image::Rgb([60, 120, 180]))
                    .write_to(&mut png, image::ImageFormat::Png)
                    .unwrap();
                let item = MediaItem {
                    card: None,
                    id: "crop-fixture".into(),
                    timestamp: 0,
                    video,
                    hd: false,
                    path: None,
                    thumbnail: Some(png.into_inner()),
                    sender: String::new(),
                    sender_name: None,
                };
                let rect = Rect::from_min_size(pos2(16.0, 16.0), Vec2::splat(THUMB));
                let uri =
                    thumbnail_uri(&ctx, "fixture", &item.id, item.thumbnail.as_ref().unwrap());
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
                loop {
                    match egui::Image::new(uri.clone())
                        .load_for_size(&ctx, rect.size())
                        .unwrap()
                    {
                        egui::load::TexturePoll::Ready { texture } => {
                            assert_eq!(texture.size, vec2(width as f32, height as f32));
                            break;
                        }
                        egui::load::TexturePoll::Pending { .. } => {
                            assert!(
                                std::time::Instant::now() < deadline,
                                "thumbnail did not load"
                            );
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                    }
                }
                let mut output = ctx.run_ui(
                    egui::RawInput {
                        screen_rect: Some(Rect::from_min_size(
                            egui::Pos2::ZERO,
                            Vec2::splat(200.0),
                        )),
                        ..Default::default()
                    },
                    |ui| {
                        thumb(
                            ui,
                            &crate::theme::Palette::dark(),
                            "fixture",
                            &item,
                            rect,
                            false,
                        );
                    },
                );
                output.textures_delta.clear();
                let painted = output
                    .shapes
                    .iter()
                    .find_map(|shape| match &shape.shape {
                        egui::Shape::Rect(shape) if shape.brush.is_some() => Some(shape),
                        _ => None,
                    })
                    .expect("the stored thumbnail is painted");
                assert_eq!(painted.rect, rect);
                assert_eq!(painted.corner_radius, CornerRadius::same(6));
                let crop = painted.brush.as_ref().unwrap().uv;
                assert!(
                    (crop.min - uv.min).length() < 0.00001,
                    "{width}x{height}: {crop:?}"
                );
                assert!(
                    (crop.max - uv.max).length() < 0.00001,
                    "{width}x{height}: {crop:?}"
                );
            }
        }
    }

    /// Exercise the generated tile's actual painted mesh, for both source orientations:
    /// downloaded photos center-crop (`aspect-fill`) into the full square tile without
    /// letterboxing or stretching.
    #[test]
    fn downloaded_thumbnail_paint_preserves_aspect_ratio() {
        let dir = tempfile::tempdir().unwrap();
        for (width, height, expected_uv) in [
            (
                160,
                80,
                Rect::from_min_max(pos2(0.25, 0.0), pos2(0.75, 1.0)),
            ),
            (
                80,
                160,
                Rect::from_min_max(pos2(0.0, 0.25), pos2(1.0, 0.75)),
            ),
        ] {
            let path = dir.path().join(format!("{width}x{height}.png"));
            image::RgbImage::from_pixel(width, height, image::Rgb([80, 120, 180]))
                .save(&path)
                .unwrap();
            let item = MediaItem {
                id: "test".into(),
                card: None,
                timestamp: 0,
                video: false,
                hd: false,
                path: Some(path.clone()),
                thumbnail: None,
                sender: String::new(),
                sender_name: None,
            };
            let ctx = egui::Context::default();
            crate::bounded_image::install(&ctx);
            let uri = crate::bounded_image::scaled_uri(&path, Vec2::splat(THUMB), 1.0);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            loop {
                let mut texture = None;
                let rect = Rect::from_min_size(pos2(20.0, 20.0), Vec2::splat(THUMB));
                let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
                    if let Ok(egui::load::TexturePoll::Ready { texture: ready }) =
                        egui::Image::new(uri.clone()).load_for_size(ui.ctx(), rect.size())
                    {
                        texture = Some(ready.id);
                    }
                    thumb(
                        ui,
                        &crate::theme::Palette::dark(),
                        "chat",
                        &item,
                        rect,
                        false,
                    );
                });
                if let Some(texture) = texture {
                    let painted = output
                        .shapes
                        .iter()
                        .find_map(|shape| match &shape.shape {
                            egui::Shape::Rect(shape)
                                if shape
                                    .brush
                                    .as_ref()
                                    .is_some_and(|brush| brush.fill_texture_id == texture) =>
                            {
                                Some(shape)
                            }
                            _ => None,
                        })
                        .expect("the generated thumbnail is painted");
                    assert_eq!(painted.rect, rect);
                    assert_eq!(painted.corner_radius, CornerRadius::same(6));
                    let crop = painted.brush.as_ref().unwrap().uv;
                    assert!(
                        (crop.min - expected_uv.min).length() < 0.01
                            && (crop.max - expected_uv.max).length() < 0.01,
                        "{width}x{height}: {crop:?} != {expected_uv:?}"
                    );
                    output.textures_delta.clear();
                    break;
                }
                output.textures_delta.clear();
                assert!(
                    std::time::Instant::now() < deadline,
                    "thumbnail did not arrive"
                );
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        }
    }

    /// Downloaded photos prefer a crisp scaled decode over the low-res archived
    /// thumbnail; videos still prefer their stored poster before decoding a frame.
    #[test]
    fn a_tile_prefers_the_stored_thumbnail_then_the_downloaded_file() {
        let downloaded_photo = MediaItem {
            card: None,
            id: "m1".into(),
            timestamp: 0,
            video: false,
            hd: false,
            path: Some(PathBuf::from("/photos/a.jpg")),
            thumbnail: Some(vec![1, 2, 3]),
            sender: String::new(),
            sender_name: None,
        };
        assert_eq!(tile_of(&downloaded_photo), Tile::Downloaded);
        let stored_photo = MediaItem {
            path: None,
            ..downloaded_photo.clone()
        };
        assert_eq!(tile_of(&stored_photo), Tile::Stored);
        let stored_video = MediaItem {
            video: true,
            ..downloaded_photo.clone()
        };
        assert_eq!(tile_of(&stored_video), Tile::Stored);
        let file_video = MediaItem {
            thumbnail: None,
            ..stored_video
        };
        assert_eq!(tile_of(&file_video), Tile::Downloaded);
        let missing = MediaItem {
            path: None,
            ..file_video
        };
        assert_eq!(tile_of(&missing), Tile::Icon);
    }
}

/// Center-crops `image` (`aspect-fill`) into the rounded square `rect`.
fn paint_cover_square(ui: &egui::Ui, image: egui::Image<'_>, texture_size: Vec2, rect: Rect) {
    let size = texture_size.max(Vec2::splat(1.0));
    let uv = Vec2::splat(size.min_elem()) / size;
    image
        .uv(Rect::from_center_size(pos2(0.5, 0.5), uv))
        .corner_radius(6.0)
        .paint_at(ui, rect);
}

fn paint_stored_thumb(ui: &egui::Ui, chat: &str, item: &MediaItem, rect: Rect) -> bool {
    let Some(bytes) = item.thumbnail.as_deref() else {
        return false;
    };
    // A carousel's cards share their message's id, and each has its
    // own preview, so the card is part of the key too.
    let key = match item.card {
        Some(card) => super::conversation::carousel_thumbnail_key(&item.id, card),
        None => item.id.clone(),
    };
    let image = egui::Image::new(thumbnail_uri(ui.ctx(), chat, &key, bytes));
    if let Ok(egui::load::TexturePoll::Ready { texture }) =
        image.load_for_size(ui.ctx(), rect.size())
    {
        paint_cover_square(ui, image, texture.size, rect);
        true
    } else {
        false
    }
}

/// Starts decoding an off-screen strip neighbor thumbnail ahead of scroll.
fn warm_thumb(ui: &egui::Ui, chat: &str, item: &MediaItem) {
    if item.video {
        return;
    }
    if let Some(path) = item.path.as_deref() {
        let uri =
            crate::bounded_image::scaled_uri(path, Vec2::splat(THUMB), ui.ctx().pixels_per_point());
        crate::image_cache::touch(ui.ctx(), &uri);
        let _ = egui::Image::new(uri).load_for_size(ui.ctx(), Vec2::splat(THUMB));
    } else if let Some(bytes) = item.thumbnail.as_deref() {
        let key = match item.card {
            Some(card) => super::conversation::carousel_thumbnail_key(&item.id, card),
            None => item.id.clone(),
        };
        let uri = thumbnail_uri(ui.ctx(), chat, &key, bytes);
        let _ = egui::Image::new(uri).load_for_size(ui.ctx(), Vec2::splat(THUMB));
    }
}

fn paint_resident_photo_thumb(ui: &egui::Ui, path: &Path, rect: Rect) -> bool {
    let file_uri = crate::util::image_uri(path);
    let Some(resident) = crate::image_cache::resident_scaled(ui.ctx(), &file_uri) else {
        return false;
    };
    let image = egui::Image::new(resident.clone());
    if let Ok(egui::load::TexturePoll::Ready { texture }) =
        image.load_for_size(ui.ctx(), rect.size())
    {
        crate::image_cache::touch(ui.ctx(), &resident);
        paint_cover_square(ui, image, texture.size, rect);
        true
    } else {
        false
    }
}

fn thumb(
    ui: &egui::Ui,
    palette: &crate::theme::Palette,
    chat: &str,
    item: &MediaItem,
    rect: Rect,
    current: bool,
) {
    let draw_rect = if current { rect.expand(1.5) } else { rect };
    ui.painter()
        .rect_filled(draw_rect, 6.0, palette.surface_hover);
    match tile_of(item) {
        // A message id is only unique inside its chat, and the image cache
        // keeps the first bytes for a URI, so the chat has to be part of it.
        Tile::Stored => {
            paint_stored_thumb(ui, chat, item, draw_rect);
        }
        Tile::Downloaded if !item.video => {
            if let Some(path) = item.path.as_deref() {
                let uri = crate::bounded_image::scaled_uri(
                    path,
                    Vec2::splat(THUMB),
                    ui.ctx().pixels_per_point(),
                );
                crate::image_cache::touch(ui.ctx(), &uri);
                let image = egui::Image::new(uri);
                if let Ok(egui::load::TexturePoll::Ready { texture }) =
                    image.load_for_size(ui.ctx(), draw_rect.size())
                {
                    paint_cover_square(ui, image, texture.size, draw_rect);
                } else if !paint_stored_thumb(ui, chat, item, draw_rect)
                    && !paint_resident_photo_thumb(ui, path, draw_rect)
                {
                    theme::paint_icon(ui, Icon::Image, draw_rect, 22.0, palette.secondary);
                }
            } else if !paint_stored_thumb(ui, chat, item, draw_rect) {
                theme::paint_icon(ui, Icon::Image, draw_rect, 22.0, palette.secondary);
            }
        }
        Tile::Downloaded => {
            let generated = item.path.as_deref().and_then(|path| {
                match crate::animation::frame(ui, path, draw_rect, false) {
                    crate::animation::Frame::Ready(texture) => Some(texture),
                    _ => None,
                }
            });
            if let Some(texture) = generated.as_ref() {
                paint_cover_square(
                    ui,
                    egui::Image::from_texture(texture),
                    texture.resolution_vec2(),
                    draw_rect,
                );
            } else {
                theme::paint_icon(ui, Icon::Video, draw_rect, 22.0, palette.secondary);
            }
        }
        Tile::Icon => {
            theme::paint_icon(
                ui,
                if item.video { Icon::Video } else { Icon::Image },
                draw_rect,
                22.0,
                palette.secondary,
            );
        }
    }
    if item.video {
        let disc = Rect::from_center_size(draw_rect.center(), Vec2::splat(18.0));
        ui.painter()
            .circle_filled(disc.center(), 9.0, palette.shadow);
        // Over the thumbnail, so it stays light in either theme.
        theme::paint_icon(ui, Icon::Play, disc, 12.0, palette.text);
    }
    if current {
        ui.painter().rect_stroke(
            draw_rect,
            CornerRadius::same(6),
            Stroke::new(2.0, palette.accent),
            egui::StrokeKind::Inside,
        );
    } else if !ui.rect_contains_pointer(rect) {
        ui.painter()
            .rect_filled(draw_rect, 6.0, Color32::from_black_alpha(30));
    }
}

/// Previous and next buttons stay at the viewer stage edges while the pointer
/// is over the stage, fading smoothly in and out. Over a clip the arrow keys
/// seek, so its tooltips name no key.
fn navigation_overlay(
    ui: &mut egui::Ui,
    area: Rect,
    palette: &theme::Palette,
    locale: crate::i18n::Locale,
    clip: bool,
    actions: &mut Vec<Action>,
) {
    const DIAMETER: f32 = 40.0;
    const INSET: f32 = 12.0;
    let band = area;
    if band.height() < DIAMETER || band.width() < 2.0 * DIAMETER {
        return;
    }
    let visible =
        ui.input(|input| input.pointer.hover_pos()).is_some() && ui.rect_contains_pointer(band);
    let opacity = ui.ctx().animate_bool_with_time(
        egui::Id::unique("image-preview-nav-opacity"),
        visible,
        0.14,
    );
    if opacity <= 0.01 {
        return;
    }
    let inset = INSET.min((band.width() - 2.0 * DIAMETER) / 2.0);
    let (previous, next) = if clip {
        ("Previous", "Next")
    } else {
        ("Previous (Left arrow)", "Next (Right arrow)")
    };
    let bg = if palette.dark {
        Color32::from_rgba_unmultiplied(24, 32, 39, (215.0 * opacity).round() as u8)
    } else {
        Color32::from_rgba_unmultiplied(255, 255, 255, (225.0 * opacity).round() as u8)
    };
    let hover = if palette.dark {
        Color32::from_rgba_unmultiplied(40, 50, 58, (240.0 * opacity).round() as u8)
    } else {
        palette.surface_hover.gamma_multiply(opacity)
    };
    let fg = palette.text.gamma_multiply(opacity);
    for (right, icon, hint, step) in [
        (false, Icon::ChevronLeft, previous, -1i8),
        (true, Icon::ChevronRight, next, 1i8),
    ] {
        let x = if right {
            band.right() - inset - DIAMETER / 2.0
        } else {
            band.left() + inset + DIAMETER / 2.0
        };
        let rect = Rect::from_center_size(pos2(x, band.center().y), Vec2::splat(DIAMETER));
        ui.scope_builder(
            UiBuilder::new()
                .id_salt(("image-preview-navigation", right))
                .max_rect(rect)
                .layout(Layout::left_to_right(Align::Center)),
            |ui| {
                if theme::circle_button(
                    ui,
                    icon,
                    DIAMETER,
                    bg,
                    hover,
                    fg,
                    crate::i18n::gettext(locale, hint).as_ref(),
                )
                .clicked()
                {
                    actions.push(Action::ViewerStep(step));
                }
            },
        );
    }
}

/// Height kept below a sticker for its favorite button and the card margins.
const STICKER_BUTTON_ROOM: f32 = 110.0;
/// Height kept for each line naming the sticker's pack or publisher, the gap
/// after them included.
const STICKER_LINE_ROOM: f32 = 26.0;
/// The smallest side a sticker is shrunk to on a short window.
const STICKER_MIN_SIDE: f32 = 64.0;
/// Space between the pack's lines and the favorite button.
const STICKER_LABEL_GAP: f32 = 12.0;
/// A sticker's side in the viewer, as in WhatsApp's: a card, not the window.
/// Animated frames are decoded at most 320 pixels wide, so this stays sharp.
const STICKER_VIEW_SIDE: f32 = 300.0;

/// Shows a sticker on a square card over the chat. A click on the sticker,
/// the backdrop, or Escape closes it.
pub fn show_sticker(app: &mut App, ctx: &egui::Context) {
    let Some(preview) = app.sticker_view.clone() else {
        return;
    };
    let palette = app.palette;
    let favorite = preview.favorite(&app.stickers_saved).cloned();
    // The pack's name and publisher, as WhatsApp shows them under a sticker.
    let mut labels: Vec<_> = [
        preview
            .pack_name()
            .map(|text| (text, theme::medium(14.5), palette.text)),
        preview
            .publisher()
            .map(|text| (text, theme::regular(13.0), palette.secondary)),
    ]
    .into_iter()
    .flatten()
    .collect();
    let viewport = ctx.content_rect().size();
    // The publisher goes first, then the name, before the button would leave
    // a very short window.
    labels.truncate(sticker_lines(viewport, labels.len()));
    let side = sticker_side(viewport, labels.len());
    let card = Frame::new()
        .fill(palette.overlay)
        .stroke(Stroke::new(1.0, palette.outline))
        .corner_radius(CornerRadius::same(theme::RADIUS + 4))
        .inner_margin(Margin::same(20))
        .shadow(palette.modal_shadow());
    let response = egui::Modal::new(sticker_modal_id())
        .frame(card)
        .backdrop_color(palette.shadow)
        .show(ctx, |ui| {
            ui.set_width(side);
            ui.vertical_centered(|ui| {
                // A click on the sticker closes the card, as Escape does. It
                // only takes clicks: focusable, it would be a nameless first
                // stop, before the favorite button.
                let (rect, response) =
                    ui.allocate_exact_size(Vec2::splat(side), egui::Sense::CLICK);
                if let Some(message) = &preview.sound {
                    super::conversation::sound_in_step(
                        ui.ctx(),
                        sticker_modal_id().with("sound-step"),
                        preview.path(),
                        app.player.status(message).state,
                    );
                }
                paint_sticker(ui, &preview, rect, &palette);
                if let Some(message) = &preview.sound {
                    sticker_sound_badge(ui, app, message, rect);
                }
                if response
                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                    .clicked()
                {
                    app.actions.push(Action::CloseStickerPreview);
                }
                ui.add_space(16.0);
                for (text, font, color) in &labels {
                    let line = crate::ui::widgets::line(ui, text, font.clone(), *color, side, 1);
                    let (_, rect) = ui.allocate_space(line.size());
                    line.paint(ui, rect.min, *color);
                }
                if !labels.is_empty() {
                    ui.add_space(STICKER_LABEL_GAP);
                }
                // Favorites sync still assumes WebP media. Never advertise
                // it for native .was stickers until that protocol path exists.
                if preview
                    .path()
                    .extension()
                    .is_some_and(|extension| extension == "was")
                {
                    return;
                }
                let (icon, label, action) = match favorite {
                    Some(saved) => (
                        Icon::StarOff,
                        "Remove from favorites",
                        Action::ForgetSticker(saved),
                    ),
                    None => (
                        Icon::Star,
                        "Add to favorites",
                        Action::SaveSticker(preview.path().to_owned()),
                    ),
                };
                let label = crate::i18n::gettext(app.locale, label);
                let button = theme::soft_button(ui, &palette, Some(icon), &label, false);
                ui.ctx()
                    .data_mut(|data| data.insert_temp(sticker_favorite_id(), button.rect));
                if button.clicked() {
                    app.actions.push(action);
                }
            });
        });
    if response.should_close() {
        app.actions.push(Action::CloseStickerPreview);
    }
}

/// The speaker over an audio sticker's large view, as on its bubble.
fn sticker_sound_badge(ui: &mut egui::Ui, app: &mut App, message: &str, rect: egui::Rect) {
    let Some(chat) = app.open_chat.clone() else {
        return;
    };
    let Some(audio) = app
        .conversations
        .get(&chat)
        .and_then(|conversation| conversation.message(message))
        .and_then(|row| row.content.sticker_audio())
    else {
        return;
    };
    let state = app.player.status(message).state;
    let id = sticker_modal_id().with("sound");
    let badge = super::conversation::sound_badge(ui, id, rect, state, audio, app.locale);
    if badge.clicked() {
        let action = super::conversation::sound_action(&chat, message, audio, state);
        app.actions.push(action);
    }
}

/// The sticker view's `Modal`, the layer it is drawn on.
pub(crate) fn sticker_modal_id() -> egui::Id {
    egui::Id::unique("sticker-preview")
}

/// Where the sticker preview's favorite button was drawn, for tests.
pub fn sticker_favorite_id() -> egui::Id {
    egui::Id::unique("sticker-preview-favorite")
}

/// Side of the square a sticker is shown in, shrunk only when the window
/// cannot fit the card.
fn sticker_side(viewport: Vec2, lines: usize) -> f32 {
    let room = STICKER_BUTTON_ROOM + lines as f32 * STICKER_LINE_ROOM;
    ((viewport.y - room).min(viewport.x - 48.0)).clamp(STICKER_MIN_SIDE, STICKER_VIEW_SIDE)
}

/// How many of `wanted` lines naming the pack fit above the favorite button
/// while the sticker keeps its smallest side. A small window at a large
/// interface zoom leaves too little height for all of them, and the card
/// cannot scroll, so lines go rather than the button.
fn sticker_lines(viewport: Vec2, wanted: usize) -> usize {
    (0..=wanted)
        .rev()
        .find(|&lines| {
            viewport.y >= STICKER_MIN_SIDE + STICKER_BUTTON_ROOM + lines as f32 * STICKER_LINE_ROOM
        })
        .unwrap_or(0)
}

fn paint_sticker(
    ui: &mut egui::Ui,
    preview: &crate::image_preview::StickerPreview,
    rect: Rect,
    palette: &crate::theme::Palette,
) {
    let full = Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0));
    let loaded = if preview.animated() {
        match crate::animation::frame(ui, preview.path(), rect, true) {
            crate::animation::Frame::Ready(texture) => {
                ui.painter().image(
                    texture.id(),
                    fit_within(texture.resolution_vec2(), rect),
                    full,
                    egui::Color32::WHITE,
                );
                Some(true)
            }
            crate::animation::Frame::Pending => None,
            crate::animation::Frame::Unavailable => Some(false),
        }
    } else {
        let image = crate::ui::widgets::file_image(ui, preview.path());
        match image.load_for_size(ui.ctx(), rect.size()) {
            Ok(egui::load::TexturePoll::Ready { texture }) => {
                image.paint_at(ui, fit_within(texture.size, rect));
                Some(true)
            }
            Ok(egui::load::TexturePoll::Pending { .. }) => None,
            Err(_) => Some(false),
        }
    };
    match loaded {
        Some(true) => {}
        Some(false) => theme::paint_icon(ui, Icon::Sticker, rect, 64.0, palette.secondary),
        None => theme::paint_spinner(ui, rect, 28.0, palette.accent),
    }
}

/// Fit a poster or sticker into its available rectangle without changing its aspect ratio.
fn fit_within(size: Vec2, rect: Rect) -> Rect {
    if size.x <= 0.0 || size.y <= 0.0 {
        return rect;
    }
    let scale = (rect.width() / size.x).min(rect.height() / size.y);
    Rect::from_center_size(rect.center(), size * scale)
}

/// Zoom factor the wheel or a pinch asks for over the preview area, with the
/// anchor point relative to the picture area. Each wheel notch is one header
/// zoom step. A plain mouse wheel zooms instead of scrolling, so its delta is
/// taken from the scroll area. Windows and X11 report touchpads as wheel
/// lines, so two fingers zoom there; only scrolling reported in points
/// (macOS, Wayland) keeps moving the picture.
fn zoom_input(ui: &mut egui::Ui, area: Rect, trackpad: bool) -> Option<(f32, Vec2)> {
    let (touch, hover) = ui.input(|input| {
        (
            input.multi_touch().map(|touch| touch.center_pos),
            input.pointer.hover_pos(),
        )
    });
    let anchor = touch.or(hover)?;
    if !area.contains(anchor) || touch.is_none() && !ui.rect_contains_pointer(area) {
        return None;
    }
    let (zoom_speed, line_speed) = ui.ctx().options(|options| {
        let input = &options.input_options;
        (input.scroll_zoom_speed, input.line_scroll_speed)
    });
    let step = crate::image_preview::PreviewState::ZOOM_STEP;
    let factor = ui.input_mut(|input| {
        let pinch = input.multi_touch().is_some()
            || input
                .events
                .iter()
                .any(|event| matches!(event, egui::Event::Zoom(_)));
        let mut factor = input.zoom_delta();
        if pinch && factor != 1.0 {
            // Suppress trackpad finger drift during a two-finger pinch so the
            // ScrollArea never pans against the same-frame anchored offset.
            input.smooth_scroll_delta = Vec2::ZERO;
        }
        if !pinch {
            // Without a pinch the zoom came from Ctrl/Cmd+wheel (Windows
            // touchpad pinches included), to which egui applies its own curve,
            // exp(scroll_zoom_speed * points). It keeps the modifiers from the
            // start of the gesture, so this checks the source, not the keys.
            factor = factor.powf(step.ln() / (zoom_speed * line_speed));
        }
        // Shift and Alt turn the wheel sideways; Ctrl pressed during a plain
        // notch must not hand the rest of it to the scroll area.
        if !trackpad
            && !input.modifiers.shift
            && !input.modifiers.alt
            && input.smooth_scroll_delta.y != 0.0
        {
            factor *= step.powf(input.smooth_scroll_delta.y / line_speed);
            input.smooth_scroll_delta.y = 0.0;
        }
        factor
    });
    (factor != 1.0).then_some((factor, anchor - area.min))
}

/// Size the image is drawn at from the texture's intrinsic pixel dimensions:
/// fitted into the canvas, or scaled by the preview's zoom factor. Zoom is
/// applied here only. The size hint passed when loading does not change the
/// texture: egui decodes raster formats (all the preview accepts) once at full
/// resolution and reports the source size, whatever size is asked for.
fn display_size(original: Vec2, canvas: Vec2, fit: bool, zoom: f32) -> Vec2 {
    let (width, height) = if fit {
        crate::image_preview::fit_size(original.x, original.y, canvas.x, canvas.y)
    } else {
        crate::image_preview::zoomed_size(original.x, original.y, zoom)
    };
    vec2(width, height)
}

/// Scales `size` to fit inside `max`, keeping its aspect ratio.
fn fit(size: Vec2, max: Vec2) -> Vec2 {
    if size.x <= 0.0 || size.y <= 0.0 {
        return max;
    }
    let scale = (max.x / size.x).min(max.y / size.y);
    size * scale
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stickers_show_on_a_card_that_fits_small_windows() {
        assert_eq!(sticker_side(vec2(1180.0, 780.0), 0), STICKER_VIEW_SIDE);
        assert_eq!(sticker_side(vec2(1180.0, 780.0), 2), STICKER_VIEW_SIDE);
        assert_eq!(
            sticker_side(vec2(1180.0, 300.0), 0),
            300.0 - STICKER_BUTTON_ROOM
        );
        // The pack's name and publisher take their room from the sticker.
        assert_eq!(
            sticker_side(vec2(1180.0, 300.0), 2),
            300.0 - STICKER_BUTTON_ROOM - 2.0 * STICKER_LINE_ROOM
        );
        assert_eq!(sticker_side(vec2(10.0, 10.0), 2), 64.0);
        // A window too short for every line (the smallest window at a large
        // interface zoom) drops the publisher, then the name, so the card
        // never grows past what fitted without them.
        assert_eq!(sticker_lines(vec2(1180.0, 780.0), 2), 2);
        assert_eq!(sticker_lines(vec2(1180.0, 226.0), 2), 2);
        assert_eq!(sticker_lines(vec2(1180.0, 225.0), 2), 1);
        assert_eq!(sticker_lines(vec2(1180.0, 200.0), 2), 1);
        assert_eq!(sticker_lines(vec2(1180.0, 199.0), 2), 0);
        assert_eq!(sticker_lines(vec2(1180.0, 174.0), 1), 0);
        assert_eq!(sticker_lines(vec2(1180.0, 100.0), 2), 0);
        for height in [150.0, 174.0, 180.0, 200.0, 226.0, 300.0] {
            let viewport = vec2(1180.0, height);
            let lines = sticker_lines(viewport, 2);
            let card = sticker_side(viewport, lines)
                + STICKER_BUTTON_ROOM
                + lines as f32 * STICKER_LINE_ROOM;
            let without = sticker_side(viewport, 0) + STICKER_BUTTON_ROOM;
            assert!(card <= height.max(without), "{height}: {card}");
        }
        let square = Rect::from_min_size(egui::Pos2::ZERO, Vec2::splat(600.0));
        assert_eq!(fit_within(vec2(512.0, 512.0), square), square);
        assert_eq!(
            fit_within(vec2(512.0, 256.0), square),
            Rect::from_min_max(egui::pos2(0.0, 150.0), egui::pos2(600.0, 450.0))
        );
        assert_eq!(fit_within(Vec2::ZERO, square), square);
    }

    #[test]
    fn fitted_images_keep_aspect_ratio_inside_the_canvas() {
        assert_eq!(
            display_size(vec2(1600.0, 1200.0), vec2(800.0, 700.0), true, 1.0),
            vec2(800.0, 600.0)
        );
        assert_eq!(
            display_size(vec2(320.0, 240.0), vec2(800.0, 700.0), true, 1.0),
            vec2(320.0, 240.0)
        );
        assert_eq!(
            display_size(vec2(320.0, 240.0), vec2(800.0, 700.0), false, 2.0),
            vec2(640.0, 480.0)
        );
    }

    #[test]
    fn the_panes_fill_the_window_top_to_bottom() {
        let window = Rect::from_min_size(pos2(0.0, 0.0), vec2(1400.0, 900.0));
        let (header, stage, strip) = panes(window, true);
        assert_eq!(header.min, window.min, "the header starts at the top edge");
        assert_eq!(header.height(), HEADER);
        assert_eq!(strip.max, window.max, "the strip ends at the bottom edge");
        assert_eq!(strip.height(), STRIP);
        assert_eq!(stage.min.y, header.max.y, "no gap under the header");
        assert_eq!(stage.max.y, strip.min.y, "no gap over the strip");
        assert_eq!(stage.width(), window.width(), "the stage is full width");
        // Without an album the stage keeps the room the strip would have taken.
        let (_, stage, strip) = panes(window, false);
        assert!(strip.height() < f32::EPSILON);
        assert_eq!(stage.max.y, window.max.y);
    }

    #[test]
    fn a_video_frame_keeps_its_aspect_ratio_inside_the_stage() {
        assert_eq!(
            fit(vec2(1920.0, 1080.0), vec2(800.0, 600.0)),
            vec2(800.0, 450.0)
        );
        assert_eq!(fit(vec2(0.0, 0.0), vec2(800.0, 600.0)), vec2(800.0, 600.0));
    }

    /// The row of thumbnails never asks for more room than it has, so the strip
    /// keeps its bar for an album that overflows and not for one that fits.
    #[test]
    fn the_strip_pads_only_the_room_the_row_does_not_use() {
        let inner = Rect::from_min_size(pos2(0.0, 0.0), vec2(600.0, 70.0));
        let row = |count: usize| count as f32 * THUMB + count.saturating_sub(1) as f32 * STRIP_GAP;
        let pad = |count: usize| ((inner.width() - row(count)) * 0.5).max(0.0);
        // Three thumbnails fit, so the padding centres them and the content is
        // exactly the width of the strip.
        assert_eq!(row(3) + 2.0 * pad(3), inner.width());
        // More than the strip holds: no padding at all, and the bar appears
        // because the row is wider than the strip.
        assert_eq!(pad(40), 0.0);
        assert!(row(40) > inner.width());
    }

    /// A zoomed picture's scroll bars keep their clicks: the field stops
    /// short of the edge each overflowing axis draws its bar along.
    #[test]
    fn the_field_leaves_the_scroll_bars_their_clicks() {
        let stage = Rect::from_min_size(pos2(0.0, 56.0), vec2(800.0, 400.0));
        let style = egui::style::ScrollStyle::default();
        let bar = style.bar_width + style.bar_outer_margin;
        assert_eq!(without_scroll_bars(stage, [false, false], &style), stage);
        let tall = without_scroll_bars(stage, [false, true], &style);
        assert_eq!(tall.max, pos2(800.0 - bar, 456.0));
        let wide = without_scroll_bars(stage, [true, false], &style);
        assert_eq!(wide.max, pos2(800.0, 456.0 - bar));
        assert_eq!(tall.min, stage.min);
    }

    /// The parts of the stage the picture leaves uncovered are the viewer's:
    /// one click there closes it, and none of them covers the picture.
    #[test]
    fn the_field_beside_the_picture_takes_the_click_that_closes_it() {
        let stage = Rect::from_min_size(pos2(0.0, 56.0), vec2(800.0, 400.0));
        let picture = Rect::from_min_size(pos2(300.0, 156.0), vec2(200.0, 200.0));
        let panels = field_panels(stage, picture);
        for panel in panels {
            assert_eq!(
                panel.intersect(picture).area(),
                0.0,
                "{panel:?} covers the picture"
            );
            assert!(stage.contains_rect(panel), "{panel:?} leaves the stage");
        }
        let in_field = |pos: egui::Pos2| panels.iter().any(|panel| panel.contains(pos));
        assert!(in_field(pos2(100.0, 200.0)), "the margin beside it");
        assert!(!in_field(picture.center()), "the picture keeps its clicks");
        // A picture as big as the stage leaves no field at all.
        assert!(
            field_panels(stage, stage)
                .iter()
                .all(|panel| panel.area() == 0.0)
        );
    }

    #[test]
    fn hd_badge_renders_in_viewer_header_only_for_hd_photos() {
        fn has_hd_label(shapes: &[egui::epaint::ClippedShape]) -> bool {
            fn visit(shape: &egui::Shape) -> bool {
                match shape {
                    egui::Shape::Text(text) => text.galley.text() == "HD",
                    egui::Shape::Vec(items) => items.iter().any(visit),
                    _ => false,
                }
            }
            shapes.iter().any(|clipped| visit(&clipped.shape))
        }

        let dir = tempfile::tempdir().unwrap();
        let (mut app, _events) = App::headless(
            crate::paths::AppDirs::under(dir.path()),
            crate::settings::Settings::default(),
        );
        let chat = "1@s.whatsapp.net";
        app.chats
            .push(crate::model::Chat::new(chat.into(), "Ada".into()));

        let ctx = egui::Context::default();
        crate::theme::install(&ctx);

        let render_header = |app: &mut App, hd: bool, clip: bool| {
            let preview = PreviewState::new(
                Some(std::path::PathBuf::from("/fixture/photo-hd.jpg")),
                chat.into(),
                "m1".into(),
            );
            let item = MediaItem {
                id: "m1".into(),
                card: None,
                timestamp: 100,
                video: clip,
                hd,
                path: Some(std::path::PathBuf::from("/fixture/photo-hd.jpg")),
                thumbnail: None,
                sender: chat.into(),
                sender_name: None,
            };
            let mut actions = Vec::new();
            let mut output = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(egui::Pos2::ZERO, vec2(800.0, HEADER))),
                    ..Default::default()
                },
                |ui| {
                    header(app, ui, &preview, Some(&item), chat, clip, &mut actions);
                },
            );
            output.textures_delta.clear();
            has_hd_label(&output.shapes)
        };

        assert!(
            render_header(&mut app, true, false),
            "HD photo shows the HD pill in the viewer header"
        );
        assert!(
            !render_header(&mut app, false, false),
            "standard photo does not show the HD pill"
        );
        assert!(
            !render_header(&mut app, true, true),
            "video clip does not show the HD pill"
        );

        // Even with a very long chat title, the scrolling title reserves room so
        // the HD pill stays visible beside it.
        app.chats[0].name =
            "A remarkably long group chat title that overflows the viewer header bar".into();
        assert!(
            render_header(&mut app, true, false),
            "HD pill remains visible beside a long scrolling title"
        );
    }

    #[test]
    fn still_uploads_viewer_texture_with_trilinear_mipmaps() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("photo.png");
        image::RgbImage::from_pixel(64, 48, image::Rgb([40, 120, 200]))
            .save(&path)
            .unwrap();

        let (mut app, _) = App::headless(
            crate::paths::AppDirs::under(root.path()),
            crate::settings::Settings::default(),
        );
        let ctx = egui::Context::default();
        crate::bounded_image::install(&ctx);
        ctx.options_mut(|options| options.reduce_texture_memory = true);

        let stage = Rect::from_min_size(pos2(0.0, 56.0), vec2(600.0, 400.0));
        let mut preview = PreviewState::new(Some(path.clone()), "chat".into(), "m1".into());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let mut uploaded_options = Vec::new();
        let mut ready = false;
        loop {
            let mut actions = Vec::new();
            let mut output = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(600.0, 500.0))),
                    ..Default::default()
                },
                |ui| {
                    let result = still(
                        &mut app,
                        ui,
                        &mut preview,
                        Some(&path),
                        None,
                        false,
                        "chat",
                        "m1",
                        stage,
                        None,
                        &mut actions,
                    );
                    ready = result.ready;
                },
            );
            for deltas in output.textures_delta.set.values() {
                for delta in deltas {
                    uploaded_options.push(delta.options);
                }
            }
            output.textures_delta.clear();
            if ready {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "viewer photo did not finish uploading"
            );
            std::thread::sleep(std::time::Duration::from_millis(2));
        }

        assert!(
            uploaded_options.contains(&VIEWER_TEXTURE_OPTIONS),
            "viewer texture must upload with trilinear mipmaps, saw {uploaded_options:?}"
        );
        assert_eq!(
            preview.held_photo(),
            Some(crate::util::image_uri(&path).as_str())
        );
    }

    #[test]
    fn neighbor_prefetch_picks_next_then_previous() {
        assert_eq!(neighbor_indices(0, 0), Vec::<usize>::new());
        assert_eq!(neighbor_indices(0, 1), Vec::<usize>::new());
        assert_eq!(neighbor_indices(5, 3), Vec::<usize>::new());
        assert_eq!(neighbor_indices(0, 3), vec![1]);
        assert_eq!(neighbor_indices(1, 3), vec![2, 0]);
        assert_eq!(neighbor_indices(2, 3), vec![1]);
    }

    fn test_media(
        path: Option<std::path::PathBuf>,
        width: u32,
        height: u32,
    ) -> crate::model::Media {
        crate::model::Media {
            mime: "image/png".into(),
            size: 0,
            width: Some(width),
            height: Some(height),
            album: None,
            path,
            hd: false,
            state: crate::model::MediaState::Idle,
        }
    }

    fn test_message(chat: &str, id: &str, content: crate::model::Content) -> crate::model::Message {
        crate::model::Message {
            id: id.into(),
            chat: chat.into(),
            sender: "sender".into(),
            sender_name: None,
            from_me: false,
            timestamp: 1,
            history_order: None,
            content,
            status: crate::model::Delivery::Read,
            delivered_at: None,
            read_at: None,
            quoted: None,
            reactions: Vec::new(),
            edited: false,
            mentions: Vec::new(),
            forwarded: false,
            thumbnail: None,
        }
    }

    #[test]
    fn neighbor_prefetch_preloads_textures_skips_videos_and_does_not_pin_failures() {
        let dir = tempfile::tempdir().unwrap();
        let (mut app, _) = App::headless(
            crate::paths::AppDirs::under(dir.path()),
            crate::settings::Settings::default(),
        );
        let make_png = |name: &str, rgb: [u8; 3]| {
            let path = dir.path().join(name);
            image::RgbImage::from_pixel(32, 24, image::Rgb(rgb))
                .save(&path)
                .unwrap();
            path
        };
        let p0 = make_png("p0.png", [10, 20, 30]);
        let p1 = dir.path().join("p1.webp");
        image::RgbImage::from_pixel(32, 24, image::Rgb([40, 50, 60]))
            .save_with_format(&p1, image::ImageFormat::WebP)
            .unwrap();
        let p2 = make_png("p2.png", [70, 80, 90]);
        let v3 = dir.path().join("v3.mp4");
        std::fs::write(&v3, b"not-a-photo").unwrap();
        let p4 = make_png("p4.png", [100, 110, 120]);
        let missing = dir.path().join("missing.png");
        let item = |id: &str, video: bool, path: Option<std::path::PathBuf>| MediaItem {
            id: id.into(),
            card: None,
            timestamp: 0,
            video,
            hd: false,
            path,
            thumbnail: None,
            sender: String::new(),
            sender_name: None,
        };
        // Include a video path even with `video: false` to ensure path gating
        // rejects clips, plus a missing file with declared dimensions so its
        // async load fails and verifies failed URIs are untracked.
        let missing_row = test_message(
            "chat",
            "m5",
            crate::model::Content::Image {
                motion: None,
                caption: None,
                media: test_media(Some(missing.clone()), 32, 24),
            },
        );
        app.conversations.insert(
            "chat".into(),
            crate::app::Conversation {
                messages: vec![missing_row].into(),
                ..Default::default()
            },
        );
        let album = vec![
            item("m0", false, Some(p0.clone())),
            item("m1", false, Some(p1.clone())),
            item("m2", false, Some(p2.clone())),
            item("m3", false, Some(v3.clone())),
            item("m4", false, Some(p4.clone())),
            item("m5", false, Some(missing.clone())),
        ];

        let ctx = egui::Context::default();
        crate::bounded_image::install(&ctx);
        ctx.options_mut(|options| options.reduce_texture_memory = true);
        let uri0 = crate::util::image_uri(&p0);
        let uri1 = crate::util::image_uri(&p1);
        let uri2 = crate::util::image_uri(&p2);
        let uri3 = crate::util::image_uri(&v3);
        let uri4 = crate::util::image_uri(&p4);
        let uri_missing = crate::util::image_uri(&missing);

        let drain_prefetch = |app: &App, preview: &mut PreviewState, pos: usize| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            let mut actions = Vec::new();
            loop {
                prefetch_neighbors(app, &ctx, preview, "chat", &album, Some(pos), &mut actions);
                if preview
                    .prefetch_pending_mut()
                    .as_ref()
                    .is_some_and(Vec::is_empty)
                {
                    break;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "timed out draining prefetch at {pos}"
                );
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        };

        // At index 2: next (3) is an mp4 clip so skipped; only prev (1, .webp) prefetches.
        let mut preview = PreviewState::new(Some(p2.clone()), "chat".into(), "m2".into());
        drain_prefetch(&app, &mut preview, 2);
        assert!(crate::image_cache::is_resident(&ctx, &uri1));
        assert!(!crate::image_cache::is_resident(&ctx, &uri0));
        assert!(!crate::image_cache::is_resident(&ctx, &uri2));
        assert!(!crate::image_cache::is_resident(&ctx, &uri3));
        assert!(!crate::image_cache::is_resident(&ctx, &uri4));

        // Under `reduce_texture_memory = true`, delete `p1.webp` from disk after
        // upload: prefetching it again and loading it as `still()` does via
        // `egui::Image::load_for_size` must hit the `#0` GPU texture cache in O(1)
        // without touching disk or re-decoding.
        std::fs::remove_file(&p1).unwrap();
        let mut actions = Vec::new();
        prefetch_neighbors(
            &app,
            &ctx,
            &mut preview,
            "chat",
            &album,
            Some(2),
            &mut actions,
        );
        assert!(matches!(
            egui::Image::new(uri1.clone())
                .texture_options(VIEWER_TEXTURE_OPTIONS)
                .load_for_size(&ctx, Vec2::INFINITY),
            Ok(egui::load::TexturePoll::Ready { .. })
        ));

        // At index 1: immediate neighbors [2, 0] prefetch; index 4 stays untouched.
        preview.show_album_item(Some(p1.clone()), "m1".into(), None);
        drain_prefetch(&app, &mut preview, 1);
        assert!(crate::image_cache::is_resident(&ctx, &uri0));
        assert!(crate::image_cache::is_resident(&ctx, &uri2));
        assert!(!crate::image_cache::is_resident(&ctx, &uri4));

        // At index 4: next (5) is missing on disk; once its read fails, the
        // failed URI must not remain pinned in `image_cache`.
        preview.show_album_item(Some(p4.clone()), "m4".into(), None);
        drain_prefetch(&app, &mut preview, 4);
        assert!(
            !crate::image_cache::is_resident(&ctx, &uri_missing),
            "missing neighbor URI must not remain pinned in image_cache"
        );
    }

    #[test]
    fn neighbor_prefetch_respects_budget_and_allows_sweep_eviction() {
        let dir = tempfile::tempdir().unwrap();
        let (mut app, _) = App::headless(
            crate::paths::AppDirs::under(dir.path()),
            crate::settings::Settings::default(),
        );
        let make_png = |name: &str, rgb: [u8; 3]| {
            let path = dir.path().join(name);
            image::RgbImage::from_pixel(32, 24, image::Rgb(rgb))
                .save(&path)
                .unwrap();
            path
        };
        let huge_declared = make_png("huge-declared.png", [10, 20, 30]);
        let active = make_png("active.png", [40, 50, 60]);
        let mid_next = make_png("mid-next.png", [70, 80, 90]);
        let mid_prev = make_png("mid-prev.png", [100, 110, 120]);
        let small = make_png("small.png", [130, 140, 150]);

        let declared_image = |id: &str, path: &Path, width: u32, height: u32| {
            test_message(
                "chat",
                id,
                crate::model::Content::Image {
                    motion: None,
                    caption: None,
                    media: test_media(Some(path.to_path_buf()), width, height),
                },
            )
        };
        app.conversations.insert(
            "chat".into(),
            crate::app::Conversation {
                messages: vec![
                    // 6144x4608 = 108 MiB RGBA > 96 MiB PREFETCH_BUDGET
                    declared_image("m-huge-declared", &huge_declared, 6144, 4608),
                    // 4096x4096 = 64 MiB RGBA each -> 1 fits (64 <= 96), 2 exceed 96 MiB
                    declared_image("m-mid-prev", &mid_prev, 4096, 4096),
                    declared_image("m-mid-next", &mid_next, 4096, 4096),
                ]
                .into(),
                ..Default::default()
            },
        );
        let item = |id: &str, path: &Path| MediaItem {
            id: id.into(),
            card: None,
            timestamp: 0,
            video: false,
            hd: false,
            path: Some(path.to_path_buf()),
            thumbnail: None,
            sender: String::new(),
            sender_name: None,
        };

        let ctx = egui::Context::default();
        crate::bounded_image::install(&ctx);

        // 1. A 6144x4608 (108 MiB) declared neighbor exceeds the 96 MiB budget
        //    and is skipped without touching disk.
        let huge_album = vec![
            item("m-huge-declared", &huge_declared),
            item("m-active", &active),
        ];
        let mut preview = PreviewState::new(Some(active.clone()), "chat".into(), "m-active".into());
        let mut actions = Vec::new();
        prefetch_neighbors(
            &app,
            &ctx,
            &mut preview,
            "chat",
            &huge_album,
            Some(1),
            &mut actions,
        );
        assert!(!crate::image_cache::is_resident(
            &ctx,
            &crate::util::image_uri(&huge_declared)
        ));

        // 2. Cumulative budget: two 64 MiB neighbors exceed 96 MiB together,
        //    so only `next` prefetches and `prev` is skipped.
        let mid_album = vec![
            item("m-mid-prev", &mid_prev),
            item("m-active", &active),
            item("m-mid-next", &mid_next),
        ];
        preview.show_album_item(Some(active.clone()), "m-active".into(), None);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            prefetch_neighbors(
                &app,
                &ctx,
                &mut preview,
                "chat",
                &mid_album,
                Some(1),
                &mut actions,
            );
            if preview
                .prefetch_pending_mut()
                .as_ref()
                .is_some_and(Vec::is_empty)
            {
                break;
            }
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(crate::image_cache::is_resident(
            &ctx,
            &crate::util::image_uri(&mid_next)
        ));
        assert!(!crate::image_cache::is_resident(
            &ctx,
            &crate::util::image_uri(&mid_prev)
        ));

        // 3. Subsequent frames on the same active photo must NOT re-touch the
        //    already-prefetched neighbor, so `image_cache::sweep` can evict it
        //    when memory pressure rises past `image_cache::BUDGET`.
        let small_album = vec![item("m-active", &active), item("m-small", &small)];
        let small_uri = crate::util::image_uri(&small);
        preview.show_album_item(Some(active.clone()), "m-active".into(), None);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            prefetch_neighbors(
                &app,
                &ctx,
                &mut preview,
                "chat",
                &small_album,
                Some(0),
                &mut actions,
            );
            if preview
                .prefetch_pending_mut()
                .as_ref()
                .is_some_and(Vec::is_empty)
            {
                break;
            }
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(crate::image_cache::is_resident(&ctx, &small_uri));

        // Complete the frame on which prefetch ran so `cumulative_frame_nr`
        // advances, then on the next frame call `prefetch_neighbors` again for
        // the same photo, fill the cache past BUDGET on the current frame, and
        // sweep.
        let mut advance = ctx.run_ui(egui::RawInput::default(), |_| {});
        advance.textures_delta.clear();
        let mut output = ctx.run_ui(egui::RawInput::default(), |_| {
            prefetch_neighbors(
                &app,
                &ctx,
                &mut preview,
                "chat",
                &small_album,
                Some(0),
                &mut actions,
            );
            crate::image_cache::include(&ctx, "bytes://active-heavy", b"heavy");
            crate::image_cache::sized(&ctx, "bytes://active-heavy", crate::image_cache::BUDGET);
            crate::image_cache::sweep(&ctx);
        });
        output.textures_delta.clear();
        assert!(
            !crate::image_cache::is_resident(&ctx, &small_uri),
            "prefetched neighbor must be evictable on later frames instead of pinned"
        );
    }

    #[test]
    fn neighbor_prefetch_downloads_undownloaded_photos_when_auto_download_enabled() {
        let dir = tempfile::tempdir().unwrap();
        let (mut app, _) = App::headless(
            crate::paths::AppDirs::under(dir.path()),
            crate::settings::Settings {
                auto_download: true,
                ..Default::default()
            },
        );
        let active = dir.path().join("active.png");
        image::RgbImage::from_pixel(32, 24, image::Rgb([40, 50, 60]))
            .save(&active)
            .unwrap();
        let item = |id: &str, video: bool, path: Option<std::path::PathBuf>| MediaItem {
            id: id.into(),
            card: None,
            timestamp: 0,
            video,
            hd: false,
            path,
            thumbnail: None,
            sender: String::new(),
            sender_name: None,
        };
        let album = vec![
            item("m-prev", false, None),
            item("m-active", false, Some(active.clone())),
            item("m-next", false, None),
        ];
        let ctx = egui::Context::default();
        crate::bounded_image::install(&ctx);
        let mut preview = PreviewState::new(Some(active), "chat".into(), "m-active".into());
        let mut actions = Vec::new();
        prefetch_neighbors(
            &app,
            &ctx,
            &mut preview,
            "chat",
            &album,
            Some(1),
            &mut actions,
        );
        let downloaded: Vec<&str> = actions
            .iter()
            .filter_map(|action| match action {
                Action::Download {
                    manual: false,
                    message,
                    ..
                } => Some(message.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(downloaded, vec!["m-next", "m-prev"]);

        // Disabled auto_download emits no neighbor network downloads.
        app.settings.auto_download = false;
        preview.clear_prefetch();
        actions.clear();
        prefetch_neighbors(
            &app,
            &ctx,
            &mut preview,
            "chat",
            &album,
            Some(1),
            &mut actions,
        );
        assert!(actions.is_empty());
    }

    #[test]
    fn theater_chrome_is_opaque_so_chat_content_never_bleeds_through() {
        for palette in [
            crate::theme::Palette::dark(),
            crate::theme::Palette::light(),
        ] {
            let chrome = theater_chrome(&palette);
            assert_eq!(chrome.backdrop.a(), 255);
            assert_eq!(chrome.bar_fill.a(), 255);
        }
    }

    #[test]
    fn preview_rect_snaps_to_physical_pixels_when_fitted_or_one_to_one() {
        let mut preview = PreviewState::new(None, "chat".into(), "m1".into());
        let rect = Rect::from_min_size(pos2(10.3, 20.7), vec2(100.3, 80.7));

        // Fitted preview snaps both origin and size to physical pixels.
        assert_eq!(
            snap_preview_rect(rect, &preview, 2.0),
            Rect::from_min_size(pos2(10.5, 20.5), vec2(100.5, 80.5))
        );
        assert_eq!(
            snap_preview_rect(rect, &preview, 1.0),
            Rect::from_min_size(pos2(10.0, 21.0), vec2(100.0, 81.0))
        );

        // 1:1 original size and Retina physical 1:1 (1/ppp) both snap origin.
        preview.actual_size();
        let exact = Rect::from_min_size(pos2(10.3, 20.7), vec2(100.0, 80.0));
        assert_eq!(
            snap_preview_rect(exact, &preview, 2.0),
            Rect::from_min_size(pos2(10.5, 20.5), vec2(100.0, 80.0))
        );
        preview.set_zoom(0.5);
        assert_eq!(
            snap_preview_rect(exact, &preview, 2.0),
            Rect::from_min_size(pos2(10.5, 20.5), vec2(100.0, 80.0))
        );

        // Zoomed away from 1:1 is not snapped.
        preview.set_zoom(1.25);
        assert_eq!(snap_preview_rect(exact, &preview, 2.0), exact);

        // Non-positive or non-finite pixel scales leave the rect untouched.
        preview.fit();
        for bad in [0.0, -2.0, f32::NAN, f32::INFINITY] {
            assert_eq!(snap_preview_rect(rect, &preview, bad), rect);
        }
    }

    #[test]
    fn loading_placeholder_holds_resident_textures_under_reduce_texture_memory() {
        let dir = tempfile::tempdir().unwrap();
        let encode_png = |w: u32, h: u32, rgb: [u8; 3]| {
            let mut bytes = std::io::Cursor::new(Vec::new());
            image::RgbImage::from_pixel(w, h, image::Rgb(rgb))
                .write_to(&mut bytes, image::ImageFormat::Png)
                .unwrap();
            bytes.into_inner()
        };
        let target = dir.path().join("target.png");
        let prev = dir.path().join("prev.png");
        std::fs::write(&target, encode_png(800, 400, [20, 80, 140])).unwrap();
        std::fs::write(&prev, encode_png(400, 300, [140, 80, 20])).unwrap();
        let thumb_bytes = encode_png(40, 20, [50, 150, 90]);

        let ctx = egui::Context::default();
        crate::bounded_image::install(&ctx);
        // Match production (`theme::install`), which drops CPU pixels and bytes
        // immediately after uploading a GPU texture.
        ctx.options_mut(|options| options.reduce_texture_memory = true);
        let stage = Rect::from_min_size(pos2(0.0, 56.0), vec2(600.0, 400.0));
        let mut preview = PreviewState::new(Some(target.clone()), "chat".into(), "m-target".into());
        let palette = crate::theme::Palette::dark();

        let upload_texture = |uri: &str, options: egui::TextureOptions| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            loop {
                match ctx.try_load_texture(uri, options, egui::load::SizeHint::default()) {
                    Ok(egui::load::TexturePoll::Ready { .. }) => break,
                    Ok(egui::load::TexturePoll::Pending { .. })
                        if std::time::Instant::now() < deadline =>
                    {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                    Ok(egui::load::TexturePoll::Pending { .. }) => {
                        panic!("timed out uploading {uri}");
                    }
                    Err(err) => panic!("unexpected texture error for {uri}: {err}"),
                }
            }
        };

        let run_placeholder = |preview: &PreviewState,
                               thumbnail: Option<&[u8]>,
                               declared: Option<Vec2>|
         -> (Option<Rect>, Vec<egui::epaint::ClippedShape>) {
            let mut painted = None;
            let mut output = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(600.0, 500.0))),
                    ..Default::default()
                },
                |ui| {
                    painted = paint_loading_placeholder(
                        ui, preview, &target, thumbnail, declared, "chat", "m-target", stage,
                        &palette,
                    );
                },
            );
            output.textures_delta.clear();
            (painted, output.shapes)
        };

        // 1. Nothing resident yet: falls back to the spinner and must not start
        //    a fresh thumbnail decode when the thumbnail is not already cached.
        let (painted, _) = run_placeholder(&preview, Some(&thumb_bytes), None);
        assert!(
            painted.is_none(),
            "falls back to spinner when nothing is resident"
        );
        let thumb_key = crate::ui::conversation::thumbnail_uri_key("chat", "m-target");
        assert!(
            !crate::image_cache::is_resident(&ctx, &thumb_key),
            "non-resident thumbnail must not be included or decoded"
        );

        // 2. Previous viewer photo held on `PreviewState`: works even after
        //    `reduce_texture_memory` drops CPU copies and the file is removed.
        let prev_uri = crate::util::image_uri(&prev);
        crate::image_cache::touch(&ctx, &prev_uri);
        upload_texture(&prev_uri, VIEWER_TEXTURE_OPTIONS);
        std::fs::remove_file(&prev).unwrap();
        preview.set_held_photo(prev_uri);
        let (painted, shapes) = run_placeholder(&preview, None, None);
        assert!(
            painted.is_some(),
            "holds previous GPU texture while stepping"
        );
        assert!(
            shapes
                .iter()
                .any(|s| s.shape.texture_id() != egui::TextureId::default()),
            "paints a textured rect for the held photo"
        );
        // A fresh viewer session starts with no held photo (no cross-session leak).
        let fresh = PreviewState::new(Some(target.clone()), "other-chat".into(), "m-other".into());
        let (painted, _) = run_placeholder(&fresh, None, None);
        assert!(
            painted.is_none(),
            "fresh PreviewState must not reuse prior photo"
        );
        preview.clear_held_photo();

        // 3. Already-resident inline thumbnail: painted while full photo decodes,
        //    and capped to known original dimensions so small photos never pop.
        let thumb_uri = thumbnail_uri(&ctx, "chat", "m-target", &thumb_bytes);
        upload_texture(&thumb_uri, egui::TextureOptions::default());
        let (painted, shapes) =
            run_placeholder(&preview, Some(&thumb_bytes), Some(vec2(320.0, 240.0)));
        assert_eq!(
            painted.map(|rect| rect.size()),
            Some(vec2(320.0, 240.0)),
            "paints already-resident inline thumbnail"
        );
        let thumb_rect = shapes
            .iter()
            .find(|s| s.shape.texture_id() != egui::TextureId::default())
            .expect("thumbnail textured rect")
            .shape
            .visual_bounding_rect();
        assert_eq!(thumb_rect.size(), vec2(320.0, 240.0));

        // 4. Already-resident chat bubble scaled texture: works under
        //    `reduce_texture_memory = true` even after the file is removed, and
        //    paints at exact fitted size (800x400 inside 600x400 -> 600x300).
        let bubble_uri = crate::bounded_image::scaled_uri(
            &target,
            vec2(
                crate::ui::conversation::PICTURE_WIDTH,
                crate::ui::conversation::PICTURE_HEIGHT,
            ),
            ctx.pixels_per_point(),
        );
        crate::image_cache::touch(&ctx, &bubble_uri);
        upload_texture(&bubble_uri, egui::TextureOptions::default());
        std::fs::remove_file(&target).unwrap();
        let (painted, shapes) = run_placeholder(&preview, None, None);
        assert_eq!(
            painted.map(|rect| rect.size()),
            Some(vec2(600.0, 300.0)),
            "paints resident chat bubble GPU texture"
        );
        let rect = shapes
            .iter()
            .find(|s| s.shape.texture_id() != egui::TextureId::default())
            .expect("textured rect")
            .shape
            .visual_bounding_rect();
        assert_eq!(rect.size(), vec2(600.0, 300.0));
    }

    #[test]
    fn carousel_card_loading_placeholder_finds_scaled_and_thumbnail_textures() {
        let dir = tempfile::tempdir().unwrap();
        let (mut app, _) = App::headless(
            crate::paths::AppDirs::under(dir.path()),
            crate::settings::Settings::default(),
        );
        let encode_png = |w: u32, h: u32, rgb: [u8; 3]| {
            let mut bytes = std::io::Cursor::new(Vec::new());
            image::RgbImage::from_pixel(w, h, image::Rgb(rgb))
                .write_to(&mut bytes, image::ImageFormat::Png)
                .unwrap();
            bytes.into_inner()
        };
        let card_path = dir.path().join("card-1.png");
        std::fs::write(&card_path, encode_png(800, 400, [30, 90, 150])).unwrap();
        let thumb_bytes = encode_png(40, 20, [90, 150, 30]);

        let row = test_message(
            "chat",
            "m-carousel",
            crate::model::Content::Interactive {
                text: String::new(),
                card: Some(Box::new(crate::model::InteractiveCard {
                    carousel: vec![
                        crate::model::InteractiveCard::default(),
                        crate::model::InteractiveCard {
                            image: Some(test_media(Some(card_path.clone()), 320, 240)),
                            thumbnail: Some(thumb_bytes.clone()),
                            ..Default::default()
                        },
                    ],
                    ..Default::default()
                })),
            },
        );
        app.conversations.insert(
            "chat".into(),
            crate::app::Conversation {
                messages: vec![row].into(),
                ..Default::default()
            },
        );
        assert_eq!(
            declared_dimensions(&app, "chat", "m-carousel", Some(1)),
            Some(vec2(320.0, 240.0))
        );

        let ctx = egui::Context::default();
        crate::bounded_image::install(&ctx);
        ctx.options_mut(|options| options.reduce_texture_memory = true);
        let stage = Rect::from_min_size(pos2(0.0, 56.0), vec2(600.0, 400.0));
        let preview =
            PreviewState::new(Some(card_path.clone()), "chat".into(), "m-carousel".into())
                .with_card(Some(1));
        let palette = crate::theme::Palette::dark();

        let upload = |uri: &str| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            loop {
                match ctx.try_load_texture(
                    uri,
                    egui::TextureOptions::default(),
                    egui::load::SizeHint::default(),
                ) {
                    Ok(egui::load::TexturePoll::Ready { .. }) => break,
                    Ok(egui::load::TexturePoll::Pending { .. })
                        if std::time::Instant::now() < deadline =>
                    {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                    Ok(egui::load::TexturePoll::Pending { .. }) => {
                        panic!("timed out uploading {uri}");
                    }
                    Err(err) => panic!("failed uploading {uri}: {err}"),
                }
            }
        };

        // 1. Resident carousel inline thumbnail (`{message}-card-{index}`) is
        //    found and sized to the card's declared dimensions.
        let card_thumb_key = super::super::conversation::carousel_thumbnail_key("m-carousel", 1);
        let thumb_uri = thumbnail_uri(&ctx, "chat", &card_thumb_key, &thumb_bytes);
        upload(&thumb_uri);
        let declared = declared_dimensions(&app, "chat", "m-carousel", preview.card());
        let mut painted = None;
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(600.0, 500.0))),
                ..Default::default()
            },
            |ui| {
                painted = paint_loading_placeholder(
                    ui,
                    &preview,
                    &card_path,
                    Some(&thumb_bytes),
                    declared,
                    "chat",
                    "m-carousel",
                    stage,
                    &palette,
                );
            },
        );
        output.textures_delta.clear();
        assert_eq!(painted.map(|rect| rect.size()), Some(vec2(320.0, 240.0)));

        // 2. Resident carousel scaled texture (`vec2(width, width * 0.56)` even
        //    on a narrow card width) is found before falling back to thumbnail.
        let card_width = 180.0;
        let carousel_uri = crate::bounded_image::scaled_uri(
            &card_path,
            vec2(card_width, card_width * 0.56),
            ctx.pixels_per_point(),
        );
        crate::image_cache::touch(&ctx, &carousel_uri);
        upload(&carousel_uri);
        let mut painted = None;
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(600.0, 500.0))),
                ..Default::default()
            },
            |ui| {
                painted = paint_loading_placeholder(
                    ui,
                    &preview,
                    &card_path,
                    Some(&thumb_bytes),
                    declared,
                    "chat",
                    "m-carousel",
                    stage,
                    &palette,
                );
            },
        );
        output.textures_delta.clear();
        assert_eq!(
            painted.map(|rect| rect.size()),
            Some(vec2(600.0, 300.0)),
            "resident carousel scaled texture paints at fitted full aspect"
        );
    }

    #[test]
    fn clicking_loading_placeholder_does_not_close_viewer() {
        /// Holds one target URI permanently `Pending` so the test can click on
        /// the visible loading placeholder deterministically without racing a
        /// background decode thread.
        struct HoldPendingLoader {
            hold_uri: String,
        }

        impl egui::load::ImageLoader for HoldPendingLoader {
            fn id(&self) -> &str {
                "zapfast::ui::image_preview::tests::HoldPendingLoader"
            }

            fn load(
                &self,
                _ctx: &egui::Context,
                uri: &str,
                _size_hint: egui::load::SizeHint,
            ) -> egui::load::ImageLoadResult {
                if uri == self.hold_uri {
                    Ok(egui::load::ImagePoll::Pending { size: None })
                } else {
                    Err(egui::load::LoadError::NotSupported)
                }
            }

            fn forget(&self, _uri: &str) {}
            fn forget_all(&self) {}
            fn byte_size(&self) -> usize {
                0
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let (mut app, _) = App::headless(
            crate::paths::AppDirs::under(dir.path()),
            crate::settings::Settings::default(),
        );
        let target = dir.path().join("target.png");
        image::RgbImage::from_pixel(300, 200, image::Rgb([30, 80, 140]))
            .save(&target)
            .unwrap();

        let ctx = egui::Context::default();
        crate::bounded_image::install(&ctx);
        let target_uri = crate::util::image_uri(&target);
        // Pre-upload the chat bubble scaled texture before installing the
        // pending-holder for the full-resolution URI.
        let bubble_uri = crate::bounded_image::scaled_uri(
            &target,
            vec2(
                crate::ui::conversation::PICTURE_WIDTH,
                crate::ui::conversation::PICTURE_HEIGHT,
            ),
            ctx.pixels_per_point(),
        );
        crate::image_cache::touch(&ctx, &bubble_uri);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            match ctx.try_load_texture(
                &bubble_uri,
                egui::TextureOptions::default(),
                egui::load::SizeHint::default(),
            ) {
                Ok(egui::load::TexturePoll::Ready { .. }) => break,
                Ok(egui::load::TexturePoll::Pending { .. })
                    if std::time::Instant::now() < deadline =>
                {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                Ok(egui::load::TexturePoll::Pending { .. }) => {
                    panic!("timed out uploading bubble placeholder");
                }
                Err(err) => panic!("failed uploading bubble placeholder: {err}"),
            }
        }
        ctx.add_image_loader(std::sync::Arc::new(HoldPendingLoader {
            hold_uri: target_uri,
        }));

        app.image_preview = Some(PreviewState::new(
            Some(target.clone()),
            "chat".into(),
            "m1".into(),
        ));
        let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(800.0, 600.0));
        let (_, stage, _) = panes(screen, false);

        let click_at = |app: &mut App, pos: egui::Pos2| {
            app.actions.clear();
            for pressed in [true, false] {
                let mut output = ctx.run_ui(
                    egui::RawInput {
                        screen_rect: Some(screen),
                        events: vec![
                            egui::Event::PointerMoved(pos),
                            egui::Event::PointerButton {
                                pos,
                                button: egui::PointerButton::Primary,
                                pressed,
                                modifiers: egui::Modifiers::NONE,
                            },
                        ],
                        ..Default::default()
                    },
                    |ui| show(app, ui.ctx()),
                );
                output.textures_delta.clear();
            }
        };

        // First frame draws the modal and registers widget rects.
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ui| show(&mut app, ui.ctx()),
        );
        output.textures_delta.clear();

        // Clicking on the visible 300x200 loading placeholder in the center of
        // the stage must NOT close the viewer.
        click_at(&mut app, stage.center());
        assert!(
            !app.actions
                .iter()
                .any(|action| matches!(action, Action::CloseImagePreview)),
            "clicking the loading placeholder must not close the viewer, got {:?}",
            app.actions
        );

        // Clicking on the empty stage margin outside the placeholder closes it.
        click_at(&mut app, pos2(stage.left() + 20.0, stage.center().y));
        assert!(
            app.actions
                .iter()
                .any(|action| matches!(action, Action::CloseImagePreview)),
            "clicking the empty stage beside the loading placeholder must close the viewer"
        );
    }

    #[test]
    fn strip_bar_virtualizes_large_albums_and_centers_active_item() {
        let dir = tempfile::tempdir().unwrap();
        let (app, _events) = App::headless(
            crate::paths::AppDirs::under(dir.path()),
            crate::settings::Settings::default(),
        );
        let album: Vec<MediaItem> = (0..2000)
            .map(|i| MediaItem {
                id: format!("m{i}"),
                card: None,
                timestamp: i as i64,
                video: false,
                hd: false,
                path: None,
                thumbnail: None,
                sender: String::new(),
                sender_name: None,
            })
            .collect();
        let ctx = egui::Context::default();
        let strip_rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(600.0, STRIP));
        let mut actions = Vec::new();
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(strip_rect),
                ..Default::default()
            },
            |ui| {
                strip_bar(
                    &app,
                    ui,
                    &album,
                    "chat",
                    ("m1000", None),
                    strip_rect,
                    0,
                    &mut actions,
                );
            },
        );
        output.textures_delta.clear();
        // A 600px strip holds ~10 visible 56px tiles (+4 margin each side);
        // virtualized rendering must stay O(visible), nowhere near 2,000 items.
        assert!(
            output.shapes.len() < 150,
            "strip_bar should virtualize 2,000 items, got {} shapes",
            output.shapes.len()
        );
        // Visible undownloaded strip photos lacking inline thumbnails trigger
        // parallel background auto-downloads (capped at 8 per pass).
        let downloads = actions
            .iter()
            .filter(|action| matches!(action, Action::Download { manual: false, .. }))
            .count();
        assert_eq!(downloads, 8);
    }

    #[test]
    fn strip_bar_triggers_paging_near_ends_and_preserves_scroll_on_prepend() {
        let dir = tempfile::tempdir().unwrap();
        let (mut app, _events) = App::headless(
            crate::paths::AppDirs::under(dir.path()),
            crate::settings::Settings::default(),
        );
        app.viewer_media_chat = Some("chat".into());
        let make_item = |i: usize| MediaItem {
            id: format!("m{i}"),
            card: None,
            timestamp: i as i64,
            video: false,
            hd: false,
            path: None,
            thumbnail: None,
            sender: String::new(),
            sender_name: None,
        };
        let album: Vec<MediaItem> = (100..200).map(make_item).collect();
        let ctx = egui::Context::default();
        let strip_rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(600.0, STRIP));

        // Near the left edge -> requests older items.
        let mut actions = Vec::new();
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(strip_rect),
                ..Default::default()
            },
            |ui| {
                strip_bar(
                    &app,
                    ui,
                    &album,
                    "chat",
                    ("m101", None),
                    strip_rect,
                    0,
                    &mut actions,
                );
            },
        );
        output.textures_delta.clear();
        assert!(
            actions
                .iter()
                .any(|action| matches!(action, Action::LoadMoreViewerMedia { older: true })),
            "left edge of strip triggers older page load"
        );

        // Prepend 50 older items (m50..m99) and run with prepend_delta = 50:
        // horizontal scroll offset must advance by ~50 * pitch so existing
        // thumbnails stay pinned on screen without jumping.
        let inner = strip_rect.shrink2(vec2(STRIP_PAD, STRIP_PAD));
        let scroll_id = egui::IdSalt::new("viewer-strip");
        let pitch = THUMB + STRIP_GAP;
        let prepended: Vec<MediaItem> = (50..200).map(make_item).collect();
        let mut recorded_offset = None;
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(strip_rect),
                ..Default::default()
            },
            |ui| {
                let mut actions = Vec::new();
                strip_bar(
                    &app,
                    ui,
                    &prepended,
                    "chat",
                    ("m101", None),
                    strip_rect,
                    50,
                    &mut actions,
                );
                let child = ui.new_child(UiBuilder::new().max_rect(inner));
                let persistent = child.make_persistent_id(scroll_id);
                recorded_offset = egui::scroll_area::State::load(ui.ctx(), persistent)
                    .map(|state| state.clamped_offset().x);
            },
        );
        output.textures_delta.clear();
        let offset = recorded_offset.expect("strip scroll state present");
        assert!(
            (offset - 50.0 * pitch).abs() < pitch,
            "expected scroll offset shifted by ~50*pitch ({}), got {offset}",
            50.0 * pitch
        );

        // Near the right edge -> requests newer items.
        let ctx_right = egui::Context::default();
        let mut actions = Vec::new();
        let mut output = ctx_right.run_ui(
            egui::RawInput {
                screen_rect: Some(strip_rect),
                ..Default::default()
            },
            |ui| {
                strip_bar(
                    &app,
                    ui,
                    &prepended,
                    "chat",
                    ("m198", None),
                    strip_rect,
                    0,
                    &mut actions,
                );
            },
        );
        output.textures_delta.clear();
        assert!(
            actions
                .iter()
                .any(|action| matches!(action, Action::LoadMoreViewerMedia { older: false })),
            "right edge of strip triggers newer page load"
        );

        // While loading older (or fetching from phone), the left loading tile
        // renders without emitting duplicate LoadMoreViewerMedia requests.
        app.viewer_media_loading_older = true;
        let ctx_loading = egui::Context::default();
        let mut actions = Vec::new();
        let mut output = ctx_loading.run_ui(
            egui::RawInput {
                screen_rect: Some(strip_rect),
                ..Default::default()
            },
            |ui| {
                strip_bar(
                    &app,
                    ui,
                    &prepended,
                    "chat",
                    ("m50", None),
                    strip_rect,
                    0,
                    &mut actions,
                );
            },
        );
        output.textures_delta.clear();
        assert!(
            !actions
                .iter()
                .any(|action| matches!(action, Action::LoadMoreViewerMedia { older: true })),
            "in-flight older load suppresses duplicate older page requests"
        );
    }

    #[test]
    fn pending_photo_auto_downloads_when_enabled_and_idle() {
        let dir = tempfile::tempdir().unwrap();
        let (mut app, _events) = App::headless(
            crate::paths::AppDirs::under(dir.path()),
            crate::settings::Settings::default(),
        );
        let ctx = egui::Context::default();
        let stage = Rect::from_min_size(pos2(0.0, 0.0), vec2(600.0, 400.0));
        let mut actions = Vec::new();
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(stage),
                ..Default::default()
            },
            |ui| {
                pending(
                    &app,
                    ui,
                    None,
                    false,
                    "m1",
                    None,
                    "chat",
                    stage,
                    &crate::model::MediaState::Idle,
                    &mut actions,
                );
            },
        );
        output.textures_delta.clear();
        assert!(
            actions.iter().any(|action| matches!(
                action,
                Action::Download {
                    manual: false,
                    card: None,
                    chat,
                    message,
                } if chat == "chat" && message == "m1"
            )),
            "expected automatic download for idle photo, got {actions:?}"
        );

        // With auto_download disabled, opening an undownloaded photo does not
        // auto-start a download.
        app.settings.auto_download = false;
        actions.clear();
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(stage),
                ..Default::default()
            },
            |ui| {
                pending(
                    &app,
                    ui,
                    None,
                    false,
                    "m1",
                    None,
                    "chat",
                    stage,
                    &crate::model::MediaState::Idle,
                    &mut actions,
                );
            },
        );
        output.textures_delta.clear();
        assert!(
            actions.is_empty(),
            "auto_download=false must not auto-download, got {actions:?}"
        );
    }

    #[test]
    fn pinch_zoom_suppresses_concurrent_scroll_delta() {
        let ctx = egui::Context::default();
        let stage = Rect::from_min_size(pos2(0.0, 0.0), vec2(600.0, 400.0));
        let mut zoom = None;
        let mut leftover_scroll = Vec2::ZERO;
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(stage),
                events: vec![
                    egui::Event::PointerMoved(stage.center()),
                    egui::Event::Zoom(1.25),
                    egui::Event::MouseWheel {
                        unit: egui::MouseWheelUnit::Point,
                        delta: vec2(12.0, -18.0),
                        modifiers: egui::Modifiers::NONE,
                        phase: egui::TouchPhase::Move,
                        source: egui::MouseWheelSource::Trackpad,
                    },
                ],
                ..Default::default()
            },
            |ui| {
                zoom = zoom_input(ui, stage, true);
                leftover_scroll = ui.input(|input| input.smooth_scroll_delta);
            },
        );
        output.textures_delta.clear();
        let (factor, _) = zoom.expect("pinch returns zoom factor");
        assert!((factor - 1.25).abs() < 1e-4);
        assert_eq!(
            leftover_scroll,
            Vec2::ZERO,
            "pinch must suppress trackpad scroll drift"
        );
    }

    fn collect_text_shapes(shapes: &[egui::epaint::ClippedShape]) -> Vec<String> {
        let mut texts = Vec::new();
        fn visit(shape: &egui::Shape, out: &mut Vec<String>) {
            match shape {
                egui::Shape::Text(t) => out.push(t.galley.text().to_owned()),
                egui::Shape::Vec(children) => {
                    for child in children {
                        visit(child, out);
                    }
                }
                _ => {}
            }
        }
        for clipped in shapes {
            visit(&clipped.shape, &mut texts);
        }
        texts
    }

    fn write_rich_exif_jpeg(dir: &Path, name: &str) -> PathBuf {
        let mut base = std::io::Cursor::new(Vec::new());
        image::RgbImage::from_pixel(320, 200, image::Rgb([30, 80, 140]))
            .write_to(&mut base, image::ImageFormat::Jpeg)
            .expect("encodes jpeg");
        let tiff = crate::photo_exif::build_sample_tiff(&crate::photo_exif::SampleExif {
            make: "Apple",
            model: "iPhone 16 Pro",
            lens: "Main Camera · 24 mm f/1.78",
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
        let p3_icc = moxcms::ColorProfile::new_display_p3().encode().ok();
        let bytes = crate::photo_exif::inject_jpeg_metadata(
            &base.into_inner(),
            Some(&tiff),
            p3_icc.as_deref(),
        );
        let path = dir.join(name);
        std::fs::write(&path, bytes).expect("writes exif jpeg");
        path
    }

    #[test]
    fn exif_popover_toggles_with_i_and_cmd_i_and_escape_closes_popover_first() {
        use egui::{Key, Modifiers};
        assert_eq!(
            crate::image_preview::preview_action(Key::I, Modifiers::NONE),
            Some(Action::ToggleImageExif)
        );
        assert_eq!(
            crate::image_preview::preview_action(Key::I, Modifiers::COMMAND),
            Some(Action::ToggleImageExif)
        );
        assert_eq!(
            crate::image_preview::preview_action(Key::I, Modifiers::CTRL),
            Some(Action::ToggleImageExif)
        );
        assert_eq!(
            crate::image_preview::preview_action(Key::I, Modifiers::SHIFT),
            None
        );

        let dir = tempfile::tempdir().unwrap();
        let photo = write_rich_exif_jpeg(dir.path(), "launch.jpg");
        let (mut app, _events) = App::headless(
            crate::paths::AppDirs::under(dir.path()),
            crate::settings::Settings::default(),
        );
        let ctx = egui::Context::default();
        crate::theme::install(&ctx);

        let mut preview = PreviewState::new(Some(photo.clone()), "chat".into(), "m1".into());
        assert!(!preview.show_exif());
        app.image_preview = Some(preview.clone());

        // Plain `I` opens the EXIF popover via `keys::handle` + `app.apply`.
        let key_press = |key: Key, modifiers: Modifiers| egui::RawInput {
            screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(960.0, 640.0))),
            events: vec![egui::Event::Key {
                key,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers,
            }],
            ..Default::default()
        };

        let mut out = ctx.run_ui(key_press(Key::I, Modifiers::NONE), |ui| {
            crate::ui::keys::handle(&mut app, ui.ctx());
            show(&mut app, ui.ctx());
        });
        out.textures_delta.clear();
        app.apply_actions(&ctx);
        assert!(
            app.image_preview
                .as_ref()
                .is_some_and(PreviewState::show_exif),
            "plain I should open the EXIF popover"
        );

        // Stepping to another album photo preserves `show_exif`.
        app.image_preview
            .as_mut()
            .unwrap()
            .show_album_item(Some(photo.clone()), "m2".into(), None);
        assert!(
            app.image_preview
                .as_ref()
                .is_some_and(PreviewState::show_exif),
            "show_exif must survive show_album_item so browsing photos live-updates"
        );

        // First Escape closes ONLY the EXIF popover, keeping the viewer open.
        let mut out = ctx.run_ui(key_press(Key::Escape, Modifiers::NONE), |ui| {
            crate::ui::keys::handle(&mut app, ui.ctx());
            show(&mut app, ui.ctx());
        });
        out.textures_delta.clear();
        app.apply_actions(&ctx);
        assert!(
            app.image_preview.is_some(),
            "first Escape must keep the viewer open"
        );
        assert!(
            !app.image_preview.as_ref().unwrap().show_exif(),
            "first Escape must close the EXIF popover"
        );

        // Second Escape closes the viewer itself.
        let mut out = ctx.run_ui(key_press(Key::Escape, Modifiers::NONE), |ui| {
            crate::ui::keys::handle(&mut app, ui.ctx());
            show(&mut app, ui.ctx());
        });
        out.textures_delta.clear();
        app.apply_actions(&ctx);
        assert!(
            app.image_preview.is_none(),
            "second Escape must close the viewer"
        );

        // Cmd+I also opens the EXIF popover.
        preview.set_show_exif(false);
        app.image_preview = Some(preview);
        let mut out = ctx.run_ui(key_press(Key::I, Modifiers::COMMAND), |ui| {
            crate::ui::keys::handle(&mut app, ui.ctx());
            show(&mut app, ui.ctx());
        });
        out.textures_delta.clear();
        app.apply_actions(&ctx);
        assert!(
            app.image_preview
                .as_ref()
                .is_some_and(PreviewState::show_exif),
            "Cmd+I should open the EXIF popover"
        );
    }

    #[test]
    fn clicking_inside_exif_popover_does_not_close_viewer_and_renders_dark_and_light() {
        let dir = tempfile::tempdir().unwrap();
        let photo = write_rich_exif_jpeg(dir.path(), "launch.jpg");
        let (mut app, _events) = App::headless(
            crate::paths::AppDirs::under(dir.path()),
            crate::settings::Settings::default(),
        );
        let ctx = egui::Context::default();
        crate::theme::install(&ctx);

        let mut preview = PreviewState::new(Some(photo.clone()), "chat".into(), "m1".into());
        preview.set_show_exif(true);
        app.image_preview = Some(preview);
        app.viewer_media = vec![MediaItem {
            id: "m1".into(),
            card: None,
            timestamp: 1_766_265_064,
            video: false,
            hd: true,
            path: Some(photo),
            thumbnail: None,
            sender: "ada@s.whatsapp.net".into(),
            sender_name: Some("Ada Lovelace".into()),
        }];

        let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(1000.0, 660.0));
        // Wait for background EXIF extraction thread to populate cache.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let (texts, popover_rect) = loop {
            app.actions.clear();
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(screen),
                    ..Default::default()
                },
                |ui| show(&mut app, ui.ctx()),
            );
            let texts = collect_text_shapes(&out.shapes);
            out.textures_delta.clear();
            let popover_rect = ctx.data(|data| data.get_temp::<Rect>(exif_popover_rect_id()));
            if texts.iter().any(|t| t.contains("Apple iPhone 16 Pro")) {
                break (texts, popover_rect);
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for async EXIF extraction; saw {texts:?}"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        };

        let card = popover_rect.expect("popover rect recorded");
        assert!(texts.iter().any(|t| t.contains("Apple iPhone 16 Pro")));
        assert!(texts.iter().any(|t| t.contains("24 mm")));
        assert!(texts.iter().any(|t| t.contains("Display P3")));
        assert!(texts.iter().any(|t| t.contains("Open in Maps")));
        assert!(texts.iter().any(|t| t == "Copy"));

        // Clicking inside the popover must NOT close the viewer.
        let inside = card.center();
        for pressed in [true, false] {
            app.actions.clear();
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(screen),
                    events: vec![
                        egui::Event::PointerMoved(inside),
                        egui::Event::PointerButton {
                            pos: inside,
                            button: egui::PointerButton::Primary,
                            pressed,
                            modifiers: egui::Modifiers::NONE,
                        },
                    ],
                    ..Default::default()
                },
                |ui| show(&mut app, ui.ctx()),
            );
            out.textures_delta.clear();
            assert!(
                !app.actions
                    .iter()
                    .any(|a| matches!(a, Action::CloseImagePreview)),
                "click inside EXIF popover must not close viewer (pressed={pressed}): {:?}",
                app.actions
            );
        }

        // Light theme renders cleanly too.
        app.palette = crate::theme::Palette::light();
        crate::theme::apply(&ctx, &app.palette);
        app.actions.clear();
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ui| show(&mut app, ui.ctx()),
        );
        let light_texts = collect_text_shapes(&out.shapes);
        out.textures_delta.clear();
        assert!(
            light_texts
                .iter()
                .any(|t| t.contains("Apple iPhone 16 Pro"))
        );
        assert!(light_texts.iter().any(|t| t.contains("Display P3")));
    }
}
