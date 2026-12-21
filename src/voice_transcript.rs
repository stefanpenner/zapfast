//! In-memory voice-note transcription cache and compact UI helpers.
//!
//! Transcripts live strictly in process memory (never written unencrypted to
//! disk), are keyed by `(AccountId, ChatId, MessageId)` so multi-account state
//! stays isolated, are bounded by an LRU entry cap, and are cleared whenever
//! an account is removed or unlinked.

use std::collections::HashMap;

use egui::{Align, CornerRadius, Frame, Layout, Margin, Rect, RichText, Sense, Stroke, Vec2};

use crate::i18n::Locale;
use crate::model::{AccountId, Action, ChatId};
use crate::theme::{self, Palette};

/// Default maximum number of transcripts retained in memory.
pub const MAX_ENTRIES: usize = 128;

/// Width of the compact `"Aa"` transcription pill beside the voice speed chip.
pub const PILL_WIDTH: f32 = 28.0;
/// Gap between the speed pill and the `"Aa"` transcription pill.
pub const PILL_GAP: f32 = 6.0;

/// Unique key for one voice message's in-memory transcript.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TranscriptKey {
    pub account: AccountId,
    pub chat: ChatId,
    pub message: String,
}

impl TranscriptKey {
    pub fn new(account: AccountId, chat: ChatId, message: String) -> Self {
        Self {
            account,
            chat,
            message,
        }
    }
}

/// Lifecycle state for a single voice-note transcription.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TranscriptState {
    /// Background on-device transcription is currently running.
    Pending,
    /// On-device transcription finished with recognized text.
    Ready { text: String, collapsed: bool },
    /// Local failure (permission denied, on-device model unavailable, bad audio).
    Failed(String),
}

/// Bounded in-memory LRU cache of voice-note transcripts.
#[derive(Debug)]
pub struct TranscriptCache {
    entries: HashMap<TranscriptKey, (u64, TranscriptState)>,
    clock: u64,
    capacity: usize,
}

impl Default for TranscriptCache {
    fn default() -> Self {
        Self::new()
    }
}

impl TranscriptCache {
    /// Creates a cache with the default capacity ([`MAX_ENTRIES`]).
    pub fn new() -> Self {
        Self::with_capacity(MAX_ENTRIES)
    }

    /// Creates a cache bounded to `capacity` entries (clamped to at least 1).
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: HashMap::new(),
            clock: 0,
            capacity: capacity.max(1),
        }
    }

    /// Number of cached entries across all accounts.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no transcripts are cached.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    fn evict_if_needed(&mut self) {
        while self.entries.len() > self.capacity {
            // Prefer evicting the least-recently-used non-pending entry so an
            // in-flight job is not dropped out from under the user.
            let victim = self
                .entries
                .iter()
                .filter(|(_, (_, state))| !matches!(state, TranscriptState::Pending))
                .min_by_key(|(_, (stamp, _))| *stamp)
                .or_else(|| self.entries.iter().min_by_key(|(_, (stamp, _))| *stamp))
                .map(|(key, _)| key.clone());
            let Some(victim) = victim else {
                break;
            };
            self.entries.remove(&victim);
        }
    }

    /// Looks up the current state for `(account, chat, message)`.
    pub fn get(
        &self,
        account: &AccountId,
        chat: &ChatId,
        message: &str,
    ) -> Option<&TranscriptState> {
        let key = TranscriptKey {
            account: account.clone(),
            chat: chat.clone(),
            message: message.to_owned(),
        };
        self.entries.get(&key).map(|(_, state)| state)
    }

    /// Transitions `key` to [`TranscriptState::Pending`]. Returns `false` if
    /// `key` is already pending so callers avoid launching duplicate work.
    pub fn start_pending(&mut self, key: TranscriptKey) -> bool {
        let stamp = self.tick();
        if let Some((existing_stamp, state)) = self.entries.get_mut(&key)
            && matches!(state, TranscriptState::Pending)
        {
            *existing_stamp = stamp;
            return false;
        }
        self.entries.insert(key, (stamp, TranscriptState::Pending));
        self.evict_if_needed();
        true
    }

    /// Records a completed transcript (expanded by default).
    pub fn finish_ready(&mut self, key: TranscriptKey, text: String) {
        let stamp = self.tick();
        self.entries.insert(
            key,
            (
                stamp,
                TranscriptState::Ready {
                    text,
                    collapsed: false,
                },
            ),
        );
        self.evict_if_needed();
    }

    /// Records a local error for `key`.
    pub fn finish_failed(&mut self, key: TranscriptKey, error: String) {
        let stamp = self.tick();
        self.entries
            .insert(key, (stamp, TranscriptState::Failed(error)));
        self.evict_if_needed();
    }

    /// Toggles `collapsed` on a [`TranscriptState::Ready`] entry, returning the
    /// new `collapsed` value (or `None` if no ready transcript exists).
    pub fn toggle_collapsed(
        &mut self,
        account: &AccountId,
        chat: &ChatId,
        message: &str,
    ) -> Option<bool> {
        let key = TranscriptKey {
            account: account.clone(),
            chat: chat.clone(),
            message: message.to_owned(),
        };
        let stamp = self.tick();
        let (entry_stamp, state) = self.entries.get_mut(&key)?;
        *entry_stamp = stamp;
        if let TranscriptState::Ready { collapsed, .. } = state {
            *collapsed = !*collapsed;
            Some(*collapsed)
        } else {
            None
        }
    }

    /// Removes every cached transcript belonging to `account`.
    pub fn clear_account(&mut self, account: &AccountId) {
        self.entries.retain(|key, _| key.account != *account);
    }

    /// Removes every cached transcript across all accounts.
    pub fn clear_all(&mut self) {
        self.entries.clear();
    }
}

/// Draws the compact `"Aa"` pill next to a downloaded voice note's speed chip.
pub fn transcribe_pill(
    ui: &mut egui::Ui,
    palette: &Palette,
    _locale: Locale,
    state: Option<&TranscriptState>,
    size: Vec2,
) -> egui::Response {
    let active = matches!(
        state,
        Some(
            TranscriptState::Pending
                | TranscriptState::Ready {
                    collapsed: false,
                    ..
                }
        )
    );
    let pending = matches!(state, Some(TranscriptState::Pending));

    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let accessible_label = match state {
        Some(TranscriptState::Pending) => "Transcribing voice message",
        Some(TranscriptState::Ready {
            collapsed: false, ..
        }) => "Hide voice transcript",
        Some(TranscriptState::Ready {
            collapsed: true, ..
        }) => "Show voice transcript",
        Some(TranscriptState::Failed(_)) => "Retry voice transcription",
        None => "Transcribe voice message",
    };
    response.widget_info(|| {
        egui::WidgetInfo::selected(
            egui::Role::Button,
            ui.is_enabled() && !pending,
            active,
            accessible_label,
        )
    });
    theme::reveal_focus(&response);
    theme::focus_outline(ui, response.id, rect, rect.height() / 2.0);
    if ui.is_rect_visible(rect) {
        let hovered = response.hovered();
        let fill = if active {
            palette
                .accent
                .gamma_multiply(if hovered { 0.42 } else { 0.30 })
        } else if hovered {
            palette.surface_active
        } else {
            palette.surface_hover
        };
        ui.painter().rect_filled(rect, rect.height() / 2.0, fill);
        let colour = if active {
            palette.accent
        } else {
            palette.secondary
        };
        let colour = if pending {
            colour.gamma_multiply(0.55)
        } else {
            colour
        };
        let galley = ui
            .painter()
            .layout_no_wrap("Aa".to_owned(), theme::medium(11.0), colour);
        ui.painter()
            .galley(rect.center() - galley.size() / 2.0, galley, colour);
    }
    let response = if pending {
        response
    } else {
        response.on_hover_cursor(egui::CursorIcon::PointingHand)
    };
    let tooltip = match state {
        Some(TranscriptState::Pending) => "Transcribing on-device…",
        Some(TranscriptState::Ready {
            collapsed: false, ..
        }) => "Hide transcript",
        Some(TranscriptState::Ready {
            collapsed: true, ..
        }) => "Show transcript",
        Some(TranscriptState::Failed(_)) => "Retry on-device transcription",
        None => "Transcribe voice message (on-device)",
    };
    response.on_hover_text(tooltip)
}

/// Draws the compact tinted transcript sub-block under a voice waveform when
/// the message is transcribing, ready (and expanded), or failed.
///
/// Returns `Some(rect)` when a block was drawn so callers can register it as an
/// interactive control region and place the bubble footer beneath it.
#[allow(clippy::too_many_arguments)]
pub fn transcript_block(
    ui: &mut egui::Ui,
    palette: &Palette,
    _locale: Locale,
    state: &TranscriptState,
    width: f32,
    chat: &ChatId,
    message_id: &str,
    actions: &mut Vec<Action>,
) -> Option<Rect> {
    if matches!(
        state,
        TranscriptState::Ready {
            collapsed: true,
            ..
        }
    ) {
        return None;
    }

    ui.add_space(6.0);
    let fill = palette.surface_hover.gamma_multiply(0.72);
    let border = Stroke::new(1.0, palette.outline.gamma_multiply(0.65));
    let response = Frame::new()
        .fill(fill)
        .stroke(border)
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.set_width((width - 16.0).max(0.0));
            match state {
                TranscriptState::Pending => {
                    ui.add(
                        egui::Label::new(
                            RichText::new("Transcribing…")
                                .font(theme::regular(12.0))
                                .color(palette.secondary),
                        )
                        .wrap(),
                    );
                }
                TranscriptState::Failed(error) => {
                    ui.add(
                        egui::Label::new(
                            RichText::new(error)
                                .font(theme::regular(11.5))
                                .color(palette.secondary),
                        )
                        .wrap(),
                    );
                }
                TranscriptState::Ready { text, .. } => {
                    let label = ui.add(
                        egui::Label::new(
                            RichText::new(text)
                                .font(theme::regular(12.5))
                                .color(palette.text),
                        )
                        .wrap()
                        .selectable(true),
                    );
                    if label.double_clicked() {
                        actions.push(Action::CopyText(text.clone()));
                    }
                    ui.add_space(4.0);
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        let hide = ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Hide")
                                        .font(theme::medium(11.0))
                                        .color(palette.secondary),
                                )
                                .frame(false),
                            )
                            .on_hover_cursor(egui::CursorIcon::PointingHand);
                        if hide.clicked() {
                            actions.push(Action::ToggleVoiceTranscript {
                                chat: chat.clone(),
                                message: message_id.to_owned(),
                            });
                        }
                        let copy = ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Copy")
                                        .font(theme::medium(11.0))
                                        .color(palette.accent),
                                )
                                .frame(false),
                            )
                            .on_hover_cursor(egui::CursorIcon::PointingHand);
                        if copy.clicked() {
                            actions.push(Action::CopyText(text.clone()));
                        }
                    });
                }
            }
        })
        .response;

    Some(response.rect)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(account: &str, chat: &str, message: &str) -> TranscriptKey {
        TranscriptKey::new(
            AccountId::from(account),
            chat.to_owned(),
            message.to_owned(),
        )
    }

    #[test]
    fn state_machine_transitions_and_collapse_toggle() {
        let mut cache = TranscriptCache::new();
        let acc = AccountId::from("1");
        let chat: ChatId = "alice@s.whatsapp.net".to_owned();
        let k = key("1", "alice@s.whatsapp.net", "m1");

        // Idle
        assert_eq!(cache.get(&acc, &chat, "m1"), None);
        assert_eq!(cache.toggle_collapsed(&acc, &chat, "m1"), None);

        // Idle -> Pending (deduplicates concurrent starts)
        assert!(cache.start_pending(k.clone()));
        assert!(!cache.start_pending(k.clone()));
        assert_eq!(
            cache.get(&acc, &chat, "m1"),
            Some(&TranscriptState::Pending)
        );
        assert_eq!(cache.toggle_collapsed(&acc, &chat, "m1"), None);

        // Pending -> Ready (expanded by default)
        cache.finish_ready(k.clone(), "Hello world".to_owned());
        assert_eq!(
            cache.get(&acc, &chat, "m1"),
            Some(&TranscriptState::Ready {
                text: "Hello world".to_owned(),
                collapsed: false,
            })
        );

        // Toggle collapse on and off
        assert_eq!(cache.toggle_collapsed(&acc, &chat, "m1"), Some(true));
        assert_eq!(
            cache.get(&acc, &chat, "m1"),
            Some(&TranscriptState::Ready {
                text: "Hello world".to_owned(),
                collapsed: true,
            })
        );
        assert_eq!(cache.toggle_collapsed(&acc, &chat, "m1"), Some(false));

        // Failure -> Retry -> Ready
        let k2 = key("1", "alice@s.whatsapp.net", "m2");
        assert!(cache.start_pending(k2.clone()));
        cache.finish_failed(k2.clone(), "No speech detected".to_owned());
        assert_eq!(
            cache.get(&acc, &chat, "m2"),
            Some(&TranscriptState::Failed("No speech detected".to_owned()))
        );
        assert!(
            cache.start_pending(k2.clone()),
            "failed entry can be retried"
        );
        cache.finish_ready(k2, "Retried text".to_owned());
        assert_eq!(
            cache.get(&acc, &chat, "m2"),
            Some(&TranscriptState::Ready {
                text: "Retried text".to_owned(),
                collapsed: false,
            })
        );
    }

    #[test]
    fn lru_capacity_evicts_oldest_non_pending_entry() {
        let mut cache = TranscriptCache::with_capacity(2);
        let acc = AccountId::from("1");
        let chat: ChatId = "c@s.whatsapp.net".to_owned();

        let k1 = key("1", "c@s.whatsapp.net", "m1");
        let k2 = key("1", "c@s.whatsapp.net", "m2");
        let k3 = key("1", "c@s.whatsapp.net", "m3");

        cache.finish_ready(k1.clone(), "one".to_owned());
        cache.finish_ready(k2.clone(), "two".to_owned());
        assert_eq!(cache.len(), 2);

        // Touch k1 via collapse toggle so k2 becomes the LRU victim.
        assert_eq!(cache.toggle_collapsed(&acc, &chat, "m1"), Some(true));

        cache.finish_ready(k3.clone(), "three".to_owned());
        assert_eq!(cache.len(), 2);
        assert!(cache.get(&acc, &chat, "m1").is_some(), "recently touched");
        assert!(cache.get(&acc, &chat, "m2").is_none(), "evicted as LRU");
        assert!(cache.get(&acc, &chat, "m3").is_some(), "newly inserted");

        // An in-flight Pending entry is spared in favor of a completed one.
        let k4 = key("1", "c@s.whatsapp.net", "m4");
        let mut cache2 = TranscriptCache::with_capacity(2);
        assert!(cache2.start_pending(k1.clone()));
        cache2.finish_ready(k2.clone(), "completed".to_owned());
        cache2.finish_ready(k4.clone(), "newest".to_owned());
        assert_eq!(cache2.len(), 2);
        assert_eq!(
            cache2.get(&acc, &chat, "m1"),
            Some(&TranscriptState::Pending),
            "pending job should not be evicted before completed entries"
        );
        assert!(cache2.get(&acc, &chat, "m2").is_none());
        assert!(cache2.get(&acc, &chat, "m4").is_some());
    }

    #[test]
    fn multi_account_isolation_and_clear_account() {
        let mut cache = TranscriptCache::new();
        let acc1 = AccountId::from("1");
        let acc2 = AccountId::from("2");
        let chat: ChatId = "same@s.whatsapp.net".to_owned();

        cache.finish_ready(
            key("1", "same@s.whatsapp.net", "msg1"),
            "from acc 1".to_owned(),
        );
        cache.finish_ready(
            key("2", "same@s.whatsapp.net", "msg1"),
            "from acc 2".to_owned(),
        );
        assert_eq!(cache.len(), 2);

        assert_eq!(
            cache.get(&acc1, &chat, "msg1"),
            Some(&TranscriptState::Ready {
                text: "from acc 1".to_owned(),
                collapsed: false,
            })
        );
        assert_eq!(
            cache.get(&acc2, &chat, "msg1"),
            Some(&TranscriptState::Ready {
                text: "from acc 2".to_owned(),
                collapsed: false,
            })
        );

        cache.clear_account(&acc1);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.get(&acc1, &chat, "msg1"), None);
        assert!(cache.get(&acc2, &chat, "msg1").is_some());

        cache.clear_all();
        assert!(cache.is_empty());
    }
}
