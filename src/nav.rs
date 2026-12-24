//! Browser-like history for the mouse's back and forward buttons.

use crate::model::{ChatId, Page};

/// A place in the interface the back and forward buttons return to: the page
/// and the chat open on it. Overlays are not places; Escape closes those, and
/// the buttons stay inert while one is open. Chats belong to the account that
/// owns them, so the history is cleared when the window switches accounts.
#[derive(Clone, Debug, PartialEq)]
pub struct Location {
    /// The page the window shows.
    pub page: Page,
    /// The chat open on that page, if any.
    pub chat: Option<ChatId>,
    /// Where the chat was read, for a place left by jumping to a message.
    pub spot: Option<ReturnTo>,
}

/// Where a chat was being read before a jump to a quoted or found message.
#[derive(Clone, Debug, PartialEq)]
pub enum ReturnTo {
    /// At the newest message.
    Bottom,
    /// At the message in the middle of the view.
    Message(String),
}

/// The places visited in this window and where the back and forward buttons
/// stand among them.
#[derive(Default)]
pub struct History {
    /// Places before the current one, oldest first.
    past: Vec<Location>,
    /// Places after the current one, the most recently left first.
    future: Vec<Location>,
    /// The place now showing, if one has been recorded.
    current: Option<Location>,
}

impl History {
    /// The most places kept; older ones fall off the back.
    const LIMIT: usize = 64;

    /// Whether the page and chat now showing are already the recorded place.
    pub fn is_current(&self, page: &Page, chat: Option<&str>) -> bool {
        self.current
            .as_ref()
            .is_some_and(|current| current.page == *page && current.chat.as_deref() == chat)
    }

    /// Records `location` as the place now showing. Visiting a new place drops
    /// the forward history, as a browser does.
    pub fn visit(&mut self, location: Location) {
        if self.current.as_ref() == Some(&location) {
            return;
        }
        let Some(previous) = self.current.replace(location) else {
            return;
        };
        self.push(previous);
    }

    /// Records a jump within the place now showing, so that one step back
    /// returns to `spot` in it.
    pub fn jumped(&mut self, spot: ReturnTo) {
        let Some(current) = &self.current else {
            return;
        };
        let left = Location {
            spot: Some(spot),
            ..current.clone()
        };
        if self.past.last() != Some(&left) {
            self.push(left);
        }
    }

    /// The spot the last jump left in `chat`, while it is the chat showing.
    pub fn spot(&self, chat: &str) -> Option<&ReturnTo> {
        let open = |location: &Location| location.chat.as_deref() == Some(chat);
        self.current.as_ref().filter(|current| open(current))?;
        self.past.last().filter(|left| open(left))?.spot.as_ref()
    }

    /// Forgets the spots on top, once the reader is back without a step.
    pub fn drop_spots(&mut self) {
        while self.past.last().is_some_and(|left| left.spot.is_some()) {
            self.past.pop();
        }
    }

    fn push(&mut self, left: Location) {
        self.past.push(left);
        if self.past.len() > Self::LIMIT {
            self.past.remove(0);
        }
        self.future.clear();
    }

    /// Forgets every place that had `chat` open, for a chat that is gone.
    pub fn forget(&mut self, chat: &str) {
        self.past
            .retain(|location| location.chat.as_deref() != Some(chat));
        self.future
            .retain(|location| location.chat.as_deref() != Some(chat));
        if self
            .current
            .as_ref()
            .is_some_and(|location| location.chat.as_deref() == Some(chat))
        {
            // The next recorded place takes its place without pushing.
            self.current = None;
        }
    }

    /// Steps back, returning the place to show, or `None` at the oldest.
    pub fn back(&mut self) -> Option<Location> {
        let target = self.past.pop()?;
        // A spot is within the place showing, which stays the current one.
        if target.spot.is_some() {
            return Some(target);
        }
        if let Some(current) = self.current.replace(target.clone()) {
            self.future.push(current);
        }
        Some(target)
    }

    /// Steps forward again, returning the place to show, or `None` at the
    /// newest.
    pub fn forward(&mut self) -> Option<Location> {
        let target = self.future.pop()?;
        if let Some(current) = self.current.replace(target.clone()) {
            self.past.push(current);
        }
        Some(target)
    }

    /// Forgets every place, for another session or account.
    pub fn clear(&mut self) {
        self.past.clear();
        self.future.clear();
        self.current = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn place(chat: &str) -> Location {
        Location {
            page: Page::Chats,
            chat: Some(chat.into()),
            spot: None,
        }
    }

    #[test]
    fn a_jump_is_one_step_back_within_the_chat() {
        let mut history = History::default();
        history.visit(place("a"));
        history.jumped(ReturnTo::Message("here".into()));
        assert_eq!(history.spot("a"), Some(&ReturnTo::Message("here".into())));

        // Elsewhere the spot is not offered, and Back passes the chat first.
        history.visit(place("b"));
        assert_eq!(history.spot("b"), None);
        assert_eq!(history.back(), Some(place("a")));
        assert_eq!(history.spot("a"), Some(&ReturnTo::Message("here".into())));
        let left = history.back().unwrap();
        assert_eq!(left.spot, Some(ReturnTo::Message("here".into())));
        assert_eq!(history.back(), None);
        assert_eq!(history.forward(), Some(place("b")));
    }
}
