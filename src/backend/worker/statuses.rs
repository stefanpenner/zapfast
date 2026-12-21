//! The worker side of the account status ("story") updates.
//!
//! Incoming posts are filed in the archive `statuses` table, with their own
//! protobuf so their media can be downloaded again. Pictures download into
//! the media cache on arrival, like any attachment; a video once the viewer
//! shows its post. Outgoing posts go through the
//! protocol library status API, to the audience the phone's privacy setting
//! names, and never to a wider one.

use super::*;

use crate::model::{STATUS_LIFE_SECS, StatusUpdate};

/// Why a status has nobody to go to.
#[derive(Debug, PartialEq, Eq)]
enum NoAudience {
    /// The audience resolves to nobody, or its mode is unknown.
    Nobody,
    /// The deny list names a privacy id whose number this account does not
    /// know, so the saved contact it is cannot be left out.
    Unmatched,
}

/// What a status post downloads: its picture or its video.
enum StatusMedia {
    Image(wa::message::ImageMessage),
    Video(wa::message::VideoMessage),
}

impl StatusMedia {
    /// The post's picture or video, if it has one. A round video (PTV) is a
    /// video too, as the worker classifies it.
    fn of(base: &wa::Message) -> Option<Self> {
        if let Some(image) = base.image_message.as_option() {
            Some(Self::Image(image.clone()))
        } else {
            base.video_message
                .as_option()
                .or(base.ptv_message.as_option())
                .map(|video| Self::Video(video.clone()))
        }
    }

    fn downloadable(&self) -> &dyn Downloadable {
        match self {
            Self::Image(image) => image,
            Self::Video(video) => video,
        }
    }

    fn mime(&self) -> String {
        match self {
            Self::Image(image) => image.mimetype.clone(),
            Self::Video(video) => video.mimetype.clone(),
        }
        .unwrap_or_default()
    }

    /// A picture downloads on its own, under the automatic limit; a video
    /// only once the person opens the post, like a clip clicked in a chat.
    fn limit(&self) -> u64 {
        match self {
            Self::Image(_) => ATTACHMENT_DOWNLOAD_LIMIT,
            Self::Video(_) => u64::MAX,
        }
    }
}

/// The people a status goes to for one known audience mode: a restricted
/// audience that names no member is never widened to everyone. `canonical`
/// names a person as this account files them, so a privacy id and a phone
/// number compare equal.
fn status_audience(
    mode: wa::sync_action_value::status_privacy_action::StatusDistributionMode,
    saved: &[Jid],
    allowed: &[Jid],
    selected: &[Jid],
    canonical: impl Fn(&Jid) -> String,
) -> Result<Vec<Jid>, NoAudience> {
    use wa::sync_action_value::status_privacy_action::StatusDistributionMode as Mode;
    let mut recipients = match mode {
        Mode::CONTACTS => saved.to_vec(),
        Mode::ALLOW_LIST => allowed.to_vec(),
        Mode::DENY_LIST => {
            if allowed
                .iter()
                .any(|jid| jid.is_lid() && canonical(jid).ends_with("@lid"))
            {
                return Err(NoAudience::Unmatched);
            }
            let excluded: Vec<String> = allowed.iter().map(&canonical).collect();
            saved
                .iter()
                .filter(|jid| !excluded.contains(&canonical(jid)))
                .cloned()
                .collect()
        }
        Mode::CLOSE_FRIENDS | Mode::CUSTOM_LIST => selected.to_vec(),
        _ => return Err(NoAudience::Nobody),
    };
    recipients.sort_by_key(|jid| canonical(jid));
    recipients.dedup_by(|left, right| canonical(left) == canonical(right));
    if recipients.is_empty() {
        Err(NoAudience::Nobody)
    } else {
        Ok(recipients)
    }
}

struct PreparedStatusImage {
    jpeg: Vec<u8>,
    thumbnail: Vec<u8>,
    width: u32,
    height: u32,
    reoriented: bool,
}

/// Decodes a status picture from `path` with its EXIF orientation applied and
/// prepares the upright JPEG and thumbnail WhatsApp expects on the wire.
/// Always re-encodes through `encode_jpeg` so EXIF/GPS metadata is stripped
/// before upload.
fn prepare_status_image(path: &Path) -> Result<PreparedStatusImage, String> {
    let (picture, orientation) = crate::bounded_image::decode_oriented_file(path)?;
    let reoriented = orientation != image::metadata::Orientation::NoTransforms;
    let thumbnail = encode_jpeg(&picture.thumbnail(320, 320), 70)?;
    // The wire declares image/jpeg, so the upload is always re-encoded as JPEG
    // whatever the picked file was, stripping EXIF/GPS metadata as well.
    let jpeg = encode_jpeg(&picture, 90)?;
    Ok(PreparedStatusImage {
        jpeg,
        thumbnail,
        width: picture.width(),
        height: picture.height(),
        reoriented,
    })
}

/// Returns the local file path and byte size to archive for a posted status
/// picture. Unrotated picks keep their original path untouched; pictures whose
/// EXIF orientation was baked in are cached as the upright JPEG so our own
/// status viewer renders the same orientation recipients received.
async fn store_local_status_image(
    dir: &Path,
    me: &str,
    id: &str,
    original: PathBuf,
    reoriented_jpeg: Option<&[u8]>,
) -> (PathBuf, u64) {
    let Some(jpeg) = reoriented_jpeg else {
        let size = tokio::fs::metadata(&original)
            .await
            .map(|meta| meta.len())
            .unwrap_or(0);
        return (original, size);
    };
    let cached = media_path(dir, me, id, "image/jpeg", None);
    let write = async {
        tokio::fs::create_dir_all(dir).await?;
        tokio::fs::write(&cached, jpeg).await
    }
    .await;
    match write {
        Ok(()) => (cached, jpeg.len() as u64),
        Err(error) => {
            log::warn!("could not cache oriented status image: {error}");
            let size = tokio::fs::metadata(&original)
                .await
                .map(|meta| meta.len())
                .unwrap_or(0);
            (original, size)
        }
    }
}

impl Worker {
    /// Reads the live statuses from the archive and hands them to the
    /// Updates page. Statuses older than their 24 hours are forgotten first.
    pub(super) fn emit_statuses(&mut self) {
        let before = crate::util::now() - STATUS_LIFE_SECS;
        if let Err(error) = self.archive.prune_statuses(before) {
            log::warn!("could not prune old statuses: {error}");
        }
        let statuses = self.archive.statuses().unwrap_or_default();
        self.emit(Event::Statuses(statuses));
    }

    /// Files one incoming (or phone-sent) status post.
    pub(super) fn ingest_status(&mut self, message: &Arc<wa::Message>, info: &MessageInfo) {
        let sender = if info.source.is_from_me {
            self.me()
        } else {
            self.canonical(&info.source.sender)
        };
        let from_me = info.source.is_from_me || self.is_me(&sender);
        let base = message.get_base_message();
        // A revoke takes the post back; a reaction is not part of the feed.
        if let Some(protocol) = base.protocol_message.as_option() {
            if protocol.r#type == Some(wa::message::protocol_message::Type::REVOKE)
                && let Some(target) = protocol.key.as_option().and_then(|key| key.id.clone())
            {
                let _ = self.archive.remove_status(&target);
                self.emit_statuses();
            }
            return;
        }
        if base.reaction_message.is_set() || base.enc_reaction_message.is_set() {
            return;
        }
        let background = base
            .extended_text_message
            .as_option()
            .and_then(|text| text.background_argb);
        let Some(content) = classify(message) else {
            return;
        };
        // The feed shows text, pictures and clips; anything else WhatsApp
        // adds later is kept as its user-facing description.
        let content = match content {
            Content::Text { text, .. } => Content::Text {
                text,
                preview: None,
            },
            other => other,
        };
        // The picture already in the archive stays, however this copy came.
        let already_downloaded = self
            .archive
            .status(&info.id)
            .ok()
            .flatten()
            .and_then(|stored| stored.content.media().and_then(|media| media.path.clone()))
            .is_some();
        let sender_name = (!info.push_name.is_empty())
            .then(|| info.push_name.to_string())
            .or_else(|| self.name_for(&sender));
        let status = StatusUpdate {
            id: info.id.to_string(),
            sender: sender.clone(),
            sender_name,
            timestamp: info.timestamp.as_secs(),
            from_me,
            content,
            background,
            viewed: from_me,
            download_failed: false,
        };
        if let Err(error) = self.archive.put_status(&status) {
            log::warn!("could not store a status update: {error}");
            return;
        }
        if let Err(error) = self
            .archive
            .set_status_raw(&status.id, &message.encode_to_vec())
        {
            log::warn!("could not store a status update's raw message: {error}");
        }
        // A status picture downloads like any attachment, into the cache. A
        // video waits until the viewer reaches it: clips are larger, and most
        // are never opened.
        if !already_downloaded && let Some(image) = base.image_message.as_option() {
            self.download_status_media(&status.id, &sender, StatusMedia::Image(image.clone()));
        }
        self.emit_statuses();
    }

    /// Downloads a status picture or video into the media cache, once at a
    /// time per status.
    fn download_status_media(&mut self, id: &str, sender: &str, media: StatusMedia) {
        if !self.status_downloads.insert(id.to_owned()) {
            return;
        }
        let Some(client) = self.client.clone() else {
            // Offline: the viewer offers Try again, as for a failed download.
            self.status_downloads.remove(id);
            let _ = self.archive.set_status_download_failed(id, true);
            self.emit_statuses();
            return;
        };
        let dir = self.dirs.media_cache_dir();
        let commands = self.commands.clone();
        let id = id.to_owned();
        let sender = sender.to_owned();
        let session = self.account_session;
        tokio::spawn(async move {
            let path = media_path(&dir, &sender, &id, &media.mime(), None);
            let result = with_attachment_deadline(
                attachment_deadline(media.downloadable().file_length()),
                download_attachment(&client, media.downloadable(), &dir, &path, media.limit()),
            )
            .await;
            let _ = commands.send(Command::StatusDownloaded {
                session,
                id,
                result,
            });
        });
    }

    /// Downloads a status's picture or video from the post's stored
    /// protobuf: a video once the viewer shows it, and either one again after
    /// a failed download or one the media cache has lost.
    pub(super) fn fetch_status_media(&mut self, id: String) {
        let Some(status) = self.archive.status(&id).ok().flatten() else {
            return;
        };
        let media = self
            .archive
            .status_raw(&id)
            .ok()
            .flatten()
            .and_then(|raw| wa::Message::decode_from_slice(&raw).ok())
            .and_then(|message| StatusMedia::of(message.get_base_message()));
        let Some(media) = media else {
            // A post whose media cannot be read now offers Try again rather
            // than waiting on a download that never started.
            let _ = self.archive.set_status_download_failed(&id, true);
            self.emit_statuses();
            return;
        };
        let sender = status.sender.clone();
        self.download_status_media(&id, &sender, media);
    }

    /// Files a downloaded status picture or video, or records that it failed.
    pub(super) fn status_downloaded(&mut self, id: String, result: Result<PathBuf, String>) {
        self.status_downloads.remove(&id);
        match result {
            Ok(path) => {
                // A file the archive does not name is not downloaded: the viewer
                // would wait on it forever, so it offers Try again instead.
                let filed = self.archive.set_status_media_path(&id, &path).is_ok();
                let _ = self.archive.set_status_download_failed(&id, !filed);
            }
            Err(error) => {
                log::debug!("status media not downloaded: {error}");
                let _ = self.archive.set_status_download_failed(&id, true);
            }
        }
        self.emit_statuses();
    }

    /// The saved contacts a status goes to, from the phone's audience
    /// setting, and the privacy setting that names that audience. A
    /// restricted audience that resolves to nobody is an error, never a
    /// reason to send to everyone.
    fn status_recipients(
        &self,
        client: &Client,
    ) -> Result<(Vec<Jid>, whatsapp_rust::StatusPrivacySetting), String> {
        use wa::sync_action_value::status_privacy_action::StatusDistributionMode as Mode;
        use whatsapp_rust::StatusPrivacySetting;
        let locale = self.locale;
        let unsynced = || {
            crate::i18n::gettext(
                locale,
                "Your status audience has not reached this device yet",
            )
            .into_owned()
        };
        let none =
            || crate::i18n::gettext(locale, "No contacts to share the status with").into_owned();
        let Some(audience) = client.status().audience() else {
            return Err(unsynced());
        };
        // An unknown mode is not permission to use everyone.
        let Some(mode) = audience.mode.and_then(|mode| mode.as_known()) else {
            return Err(unsynced());
        };
        let user = |id: &str| {
            id.parse::<Jid>()
                .ok()
                .filter(|jid| jid.is_pn() || jid.is_lid())
        };
        let listed = |ids: &[String]| ids.iter().filter_map(|id| user(id)).collect::<Vec<_>>();
        let saved: Vec<Jid> = self
            .contacts
            .values()
            .filter(|contact| contact.saved)
            .filter_map(|contact| user(&contact.id))
            .collect();
        let selected = |lists: &[wa::sync_action_value::status_privacy_action::CustomList]| {
            lists
                .iter()
                .filter(|list| list.is_selected == Some(true))
                .flat_map(|list| listed(&list.user_jid))
                .collect::<Vec<_>>()
        };
        let recipients = status_audience(
            mode,
            &saved,
            &listed(&audience.user_jid),
            &selected(&audience.custom_lists),
            |jid| self.canonical(jid),
        )
        .map_err(|reason| match reason {
            NoAudience::Nobody => none(),
            // A person the phone excludes by privacy id could still receive
            // the post, so it waits until their number is known.
            NoAudience::Unmatched => crate::i18n::gettext(
                locale,
                "Your status audience names someone this device does not know yet",
            )
            .into_owned(),
        })?;
        let privacy = match mode {
            Mode::CONTACTS => StatusPrivacySetting::Contacts,
            Mode::DENY_LIST => StatusPrivacySetting::DenyList,
            _ => StatusPrivacySetting::AllowList,
        };
        Ok((recipients, privacy))
    }

    /// The client and audience for a post, or the post's failure told to
    /// the window.
    fn status_send_target(
        &mut self,
        attempt: u64,
    ) -> Option<(Arc<Client>, Vec<Jid>, whatsapp_rust::StatusPrivacySetting)> {
        let target = match self.client.clone() {
            Some(client) => self
                .status_recipients(&client)
                .map(|(recipients, privacy)| (client, recipients, privacy)),
            None => {
                Err(crate::i18n::gettext(self.locale, "Not connected to WhatsApp").into_owned())
            }
        };
        match target {
            Ok(target) => Some(target),
            Err(error) => {
                self.emit(Event::StatusFailed { attempt, error });
                None
            }
        }
    }

    pub(super) fn send_status_text(&mut self, attempt: u64, text: String, background: u32) {
        let Some((client, recipients, privacy)) = self.status_send_target(attempt) else {
            return;
        };
        let options = whatsapp_rust::StatusSendOptions::default().with_privacy(privacy);
        let session = self.account_session;
        let commands = self.commands.clone();
        let text_for_file = text.clone();
        tokio::spawn(async move {
            let result = client
                .status()
                .send_text(
                    &text,
                    background,
                    wa::message::extended_text_message::FontType::SYSTEM,
                    &recipients,
                    options,
                )
                .await;
            let command = match result {
                Ok(sent) => Command::StatusPosted {
                    session,
                    attempt,
                    id: sent.message_id.to_string(),
                    content: Content::Text {
                        text: text_for_file,
                        preview: None,
                    },
                    background: Some(background),
                },
                Err(error) => Command::StatusFailed {
                    session,
                    attempt,
                    error: error.to_string(),
                },
            };
            let _ = commands.send(command);
        });
    }

    pub(super) fn send_status_image(
        &mut self,
        attempt: u64,
        path: PathBuf,
        caption: Option<String>,
    ) {
        let Some((client, recipients, privacy)) = self.status_send_target(attempt) else {
            return;
        };
        let options = whatsapp_rust::StatusSendOptions::default().with_privacy(privacy);
        let session = self.account_session;
        let commands = self.commands.clone();
        let dir = self.dirs.media_cache_dir();
        let me = self.me();
        tokio::spawn(async move {
            let send = async {
                let source = path.clone();
                let PreparedStatusImage {
                    jpeg,
                    thumbnail,
                    width,
                    height,
                    reoriented,
                } = tokio::task::spawn_blocking(move || prepare_status_image(&source))
                    .await
                    .map_err(|error| error.to_string())??;
                let local_jpeg = reoriented.then(|| jpeg.clone());
                let upload = client
                    .upload(jpeg, MediaType::Image, UploadOptions::default())
                    .await
                    .map_err(|error| error.to_string())?;
                let sent = client
                    .status()
                    .send_image(upload, thumbnail, caption.as_deref(), &recipients, options)
                    .await
                    .map_err(|error| error.to_string())?;
                Ok::<_, String>((sent, local_jpeg, width, height))
            }
            .await;
            let command = match send {
                Ok((sent, local_jpeg, width, height)) => {
                    let id = sent.message_id.to_string();
                    let (local_path, size) =
                        store_local_status_image(&dir, &me, &id, path, local_jpeg.as_deref()).await;
                    Command::StatusPosted {
                        session,
                        attempt,
                        id,
                        content: Content::Image {
                            caption,
                            media: Media {
                                mime: "image/jpeg".to_owned(),
                                size,
                                width: Some(width),
                                height: Some(height),
                                album: None,
                                path: Some(local_path),
                                hd: false,
                                state: Default::default(),
                            },
                            motion: None,
                        },
                        background: None,
                    }
                }
                Err(error) => Command::StatusFailed {
                    session,
                    attempt,
                    error,
                },
            };
            let _ = commands.send(command);
        });
    }

    /// Files a status we posted, so it shows among our own updates.
    pub(super) fn status_posted(
        &mut self,
        attempt: u64,
        id: String,
        content: Content,
        background: Option<u32>,
    ) {
        let status = StatusUpdate {
            id,
            sender: self.me(),
            sender_name: self.me_name.clone(),
            timestamp: crate::util::now(),
            from_me: true,
            content,
            background,
            viewed: true,
            download_failed: false,
        };
        if let Err(error) = self.archive.put_status(&status) {
            log::warn!("could not store our status update: {error}");
        }
        self.emit(Event::StatusPosted { attempt });
        self.emit_statuses();
    }

    /// Marks one status viewed here and, when read receipts are on and the
    /// account privacy allows them, tells WhatsApp so its poster sees it.
    pub(super) fn mark_status_viewed(&mut self, id: String, sender: String, receipts: bool) {
        let _ = self.archive.mark_status_viewed(&id);
        if let (Some(client), Ok(jid)) = (self.client.clone(), sender.parse::<Jid>()) {
            let commands = self.commands.clone();
            tokio::spawn(async move {
                let status = Jid::status_broadcast();
                if !receipts || !receipts_allowed(&client, &status, &commands).await {
                    return;
                }
                let ids = [id.as_str()];
                if let Err(error) = client.mark_as_read(&status, Some(&jid), &ids).await {
                    log::debug!("status read receipt not sent: {error}");
                }
            });
        }
        self.emit_statuses();
    }

    /// Picks a picture for a status post with the desktop picker.
    pub(super) fn pick_status_image(&self, token: u64) {
        let events = self.events.clone();
        let waker = self.waker.clone();
        let locale = self.locale;
        tokio::task::spawn_blocking(move || {
            let path = rfd::FileDialog::new()
                .set_title(crate::i18n::gettext(
                    locale,
                    "Choose a picture for your status",
                ))
                .add_filter(
                    crate::i18n::gettext(locale, "Images"),
                    &["jpg", "jpeg", "png", "webp", "gif"],
                )
                .pick_file();
            let _ = events.send(Event::StatusImagePicked { token, path });
            waker.wake();
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A post's picture downloads under the automatic limit and its video
    /// as one the person asked for; a text post has nothing to download.
    #[test]
    fn a_status_downloads_its_picture_or_video() {
        let mut image = wa::message::ImageMessage::default();
        image.mimetype = Some("image/jpeg".into());
        let mut picture = wa::Message::default();
        picture.image_message = MessageField::some(image);
        let media = StatusMedia::of(&picture).expect("a picture");
        assert_eq!(media.mime(), "image/jpeg");
        assert_eq!(media.limit(), ATTACHMENT_DOWNLOAD_LIMIT);

        let mut clip = wa::message::VideoMessage::default();
        clip.mimetype = Some("video/mp4".into());
        let mut video = wa::Message::default();
        video.video_message = MessageField::some(clip);
        let media = StatusMedia::of(&video).expect("a video");
        assert_eq!(media.mime(), "video/mp4");
        assert_eq!(media.limit(), u64::MAX);

        // A round video is classified as a video, so it downloads as one.
        let mut round = wa::message::VideoMessage::default();
        round.mimetype = Some("video/mp4".into());
        let mut note = wa::Message::default();
        note.ptv_message = MessageField::some(round);
        let media = StatusMedia::of(&note).expect("a round video");
        assert!(matches!(media, StatusMedia::Video(_)));

        assert!(StatusMedia::of(&wa::Message::default()).is_none());
    }

    /// A post whose stored protobuf cannot be read offers Try again, instead
    /// of leaving the viewer on a download that never started.
    #[test]
    fn a_status_whose_media_cannot_be_read_offers_try_again() {
        let (mut worker, events, _commands, _wa) = super::super::receipt_tests::worker();
        let status = StatusUpdate {
            id: "status-video".into(),
            sender: "1@s.whatsapp.net".into(),
            sender_name: None,
            timestamp: crate::util::now(),
            from_me: false,
            content: crate::model::Content::Video {
                caption: None,
                media: crate::model::Media {
                    mime: "video/mp4".into(),
                    size: 10,
                    width: None,
                    height: None,
                    album: None,
                    path: None,
                    hd: false,
                    state: Default::default(),
                },
                seconds: Some(4),
                gif: false,
                note: false,
            },
            background: None,
            viewed: false,
            download_failed: false,
        };
        // Filed without its protobuf, so there is nothing to download from.
        worker.archive.put_status(&status).expect("stored");
        worker.fetch_status_media("status-video".into());
        let stored = worker
            .archive
            .status("status-video")
            .expect("read")
            .expect("there");
        assert!(stored.download_failed, "the viewer offers Try again");
        let told = events.try_iter().any(|event| {
            matches!(&event, Event::Statuses(statuses)
                if statuses.iter().any(|status| status.id == "status-video" && status.download_failed))
        });
        assert!(told, "the window hears it");
        assert!(worker.status_downloads.is_empty(), "nothing is in flight");
    }

    fn jid(id: &str) -> Jid {
        id.parse().expect("a jid")
    }

    #[test]
    fn a_restricted_audience_never_widens_to_everyone() {
        use wa::sync_action_value::status_privacy_action::StatusDistributionMode as Mode;
        let saved = [
            jid("15550000001@s.whatsapp.net"),
            jid("15550000002@s.whatsapp.net"),
        ];
        let same = |jid: &Jid| jid.user.to_string();
        // A restricted list that selects nobody is nobody, not everyone.
        for mode in [Mode::CLOSE_FRIENDS, Mode::CUSTOM_LIST] {
            assert_eq!(
                status_audience(mode, &saved, &[], &[], same),
                Err(NoAudience::Nobody)
            );
        }
        // An allow list with no entry is nobody either.
        assert_eq!(
            status_audience(Mode::ALLOW_LIST, &saved, &[], &[], same),
            Err(NoAudience::Nobody)
        );
        // Contacts with nothing saved is nobody.
        assert_eq!(
            status_audience(Mode::CONTACTS, &[], &[], &[], same),
            Err(NoAudience::Nobody)
        );
        // A selected list keeps exactly its members.
        let selected = [jid("15550000003@s.whatsapp.net")];
        assert_eq!(
            status_audience(Mode::CUSTOM_LIST, &saved, &[], &selected, same).unwrap(),
            selected
        );
    }

    #[test]
    fn a_deny_list_excludes_by_canonical_identity() {
        use wa::sync_action_value::status_privacy_action::StatusDistributionMode as Mode;
        let saved = [
            jid("15550000001@s.whatsapp.net"),
            jid("15550000002@s.whatsapp.net"),
        ];
        // The excluded entry is the privacy id of the second saved contact.
        let excluded = [jid("42@lid")];
        let canonical = |jid: &Jid| match jid.user.as_str() {
            "42" => "15550000002".to_owned(),
            user => user.to_owned(),
        };
        let recipients =
            status_audience(Mode::DENY_LIST, &saved, &excluded, &[], canonical).unwrap();
        assert_eq!(recipients, [jid("15550000001@s.whatsapp.net")]);
    }

    /// A deny list naming a privacy id with no known number refuses the
    /// post: the saved contact it is could otherwise receive it.
    #[test]
    fn a_deny_list_with_an_unknown_privacy_id_refuses() {
        use wa::sync_action_value::status_privacy_action::StatusDistributionMode as Mode;
        let saved = [jid("15550000002@s.whatsapp.net")];
        let excluded = [jid("42@lid")];
        let unmapped = |jid: &Jid| jid.to_string();
        assert_eq!(
            status_audience(Mode::DENY_LIST, &saved, &excluded, &[], unmapped),
            Err(NoAudience::Unmatched)
        );
    }

    #[tokio::test]
    async fn status_image_preparation_applies_exif_orientation_and_rejects_bad_inputs() {
        use image::{ImageDecoder as _, ImageEncoder as _};

        // 32x16 wide image: left half red, right half blue.
        let raw_img = image::RgbImage::from_fn(32, 16, |x, _| {
            if x < 16 {
                image::Rgb([240, 20, 20])
            } else {
                image::Rgb([20, 20, 240])
            }
        });
        let exif_bytes = |tag: u8| {
            vec![
                0x49, 0x49, 42, 0, 8, 0, 0, 0, 1, 0, 0x12, 1, 3, 0, 1, 0, 0, 0, tag, 0, 0, 0, 0, 0,
                0, 0,
            ]
        };
        // Little-endian TIFF with Orientation = `tag` plus a GPS Info IFD
        // carrying a recognizable payload so stripping can be verified.
        let exif_with_gps_bytes = |tag: u8| {
            let mut tiff = vec![
                // TIFF header ("II", 42, IFD0 offset = 8)
                0x49, 0x49, 42, 0, 8, 0, 0, 0, // IFD0: 2 entries
                2, 0, // Orientation (0x0112), SHORT (3), count 1, value = tag
                0x12, 0x01, 3, 0, 1, 0, 0, 0, tag, 0, 0, 0,
                // GPSInfoIFDPointer (0x8825), LONG (4), count 1, offset = 38
                0x25, 0x88, 4, 0, 1, 0, 0, 0, 38, 0, 0, 0, // Next IFD = 0
                0, 0, 0, 0, // GPS IFD at offset 38: 2 entries
                2, 0, // GPSLatitudeRef (0x0001), ASCII (2), count 2, value = "N\0"
                0x01, 0x00, 2, 0, 2, 0, 0, 0, b'N', 0, 0, 0,
                // GPSProcessingMethod (0x001B), UNDEFINED (7), count 15, offset = 68
                0x1b, 0x00, 7, 0, 15, 0, 0, 0, 68, 0, 0, 0, // Next IFD = 0
                0, 0, 0, 0,
            ];
            tiff.extend_from_slice(b"GPS-SECRET-LOC\0");
            tiff
        };
        let make_exif_jpeg = |exif: Vec<u8>| {
            let mut jpeg = Vec::new();
            let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 95);
            encoder
                .set_exif_metadata(exif)
                .expect("sets EXIF orientation");
            encoder.encode_image(&raw_img).expect("encodes JPEG");
            jpeg
        };
        let has_exif_metadata = |bytes: &[u8]| {
            image::ImageReader::new(std::io::Cursor::new(bytes))
                .with_guessed_format()
                .expect("guesses format")
                .into_decoder()
                .expect("opens decoder")
                .exif_metadata()
                .expect("reads exif")
                .is_some()
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let cache = dir.path().join("cache");

        // Orientation 1 (identity) with EXIF/GPS APP1 bytes: status upload is
        // always re-encoded to strip EXIF/GPS metadata while the local status
        // entry keeps the original picked path.
        let orient1 = make_exif_jpeg(exif_with_gps_bytes(1));
        assert!(has_exif_metadata(&orient1));
        assert!(orient1.windows(6).any(|window| window == b"Exif\0\0"));
        assert!(
            orient1
                .windows(14)
                .any(|window| window == b"GPS-SECRET-LOC")
        );
        let original1 = dir.path().join("upright.jpg");
        std::fs::write(&original1, &orient1).expect("writes orient 1");
        let prepared1 = prepare_status_image(&original1).expect("prepares orient 1");
        assert!(!prepared1.reoriented);
        assert_eq!((prepared1.width, prepared1.height), (32, 16));
        assert_eq!(&prepared1.jpeg[..2], &[0xff, 0xd8]);
        assert!(!has_exif_metadata(&prepared1.jpeg));
        assert!(
            !prepared1
                .jpeg
                .windows(6)
                .any(|window| window == b"Exif\0\0"),
            "status JPEG upload must strip EXIF APP1 bytes"
        );
        assert!(
            !prepared1
                .jpeg
                .windows(14)
                .any(|window| window == b"GPS-SECRET-LOC"),
            "status JPEG upload must strip GPS metadata"
        );
        assert!(!has_exif_metadata(&prepared1.thumbnail));
        assert!(
            !prepared1
                .thumbnail
                .windows(6)
                .any(|window| window == b"Exif\0\0")
        );
        let decoded1 = image::load_from_memory(&prepared1.jpeg)
            .expect("decodes re-encoded orient 1")
            .to_rgb8();
        assert_eq!(decoded1.dimensions(), (32, 16));
        assert!(decoded1.get_pixel(4, 8)[0] > 180 && decoded1.get_pixel(4, 8)[2] < 80);
        assert!(decoded1.get_pixel(28, 8)[2] > 180 && decoded1.get_pixel(28, 8)[0] < 80);
        let thumb1 = image::load_from_memory(&prepared1.thumbnail).expect("decodes thumb 1");
        assert!(thumb1.width() > thumb1.height());
        let (local1, size1) =
            store_local_status_image(&cache, "me@s.whatsapp.net", "s1", original1.clone(), None)
                .await;
        assert_eq!(local1, original1);
        assert_eq!(size1, orient1.len() as u64);
        assert!(
            !cache.exists(),
            "unrotated status writes no extra cache copy"
        );

        // Orientation 6 (90° CW): 32x16 -> 16x32, red on top, blue on bottom.
        // The local status copy is cached as the upright JPEG.
        let orient6 = make_exif_jpeg(exif_bytes(6));
        let original6 = dir.path().join("rotated.jpg");
        std::fs::write(&original6, &orient6).expect("writes orient 6");
        let prepared6 = prepare_status_image(&original6).expect("prepares orient 6");
        assert!(prepared6.reoriented);
        assert!(!has_exif_metadata(&prepared6.jpeg));
        assert_eq!((prepared6.width, prepared6.height), (16, 32));
        let decoded6 = image::load_from_memory(&prepared6.jpeg)
            .expect("decodes baked orient 6")
            .to_rgb8();
        assert_eq!(decoded6.dimensions(), (16, 32));
        assert!(decoded6.get_pixel(8, 4)[0] > 180 && decoded6.get_pixel(8, 4)[2] < 80);
        assert!(decoded6.get_pixel(8, 28)[2] > 180 && decoded6.get_pixel(8, 28)[0] < 80);
        let thumb6 = image::load_from_memory(&prepared6.thumbnail)
            .expect("decodes thumb 6")
            .to_rgb8();
        assert!(thumb6.height() > thumb6.width());
        let top6 = thumb6.get_pixel(thumb6.width() / 2, thumb6.height() / 4);
        let bottom6 = thumb6.get_pixel(thumb6.width() / 2, thumb6.height() * 3 / 4);
        assert!(top6[0] > 180 && top6[2] < 80);
        assert!(bottom6[2] > 180 && bottom6[0] < 80);

        let (local6, size6) = store_local_status_image(
            &cache,
            "me@s.whatsapp.net",
            "s6",
            original6.clone(),
            Some(&prepared6.jpeg),
        )
        .await;
        assert_ne!(local6, original6);
        assert_eq!(local6.extension().and_then(|ext| ext.to_str()), Some("jpg"));
        assert_eq!(size6, prepared6.jpeg.len() as u64);
        assert_eq!(
            std::fs::read(&local6).expect("reads cached status"),
            prepared6.jpeg
        );

        // Non-JPEG with EXIF Orientation 6 encodes to an upright portrait JPEG.
        let mut png_bytes = Vec::new();
        let mut png_encoder = image::codecs::png::PngEncoder::new(&mut png_bytes);
        png_encoder
            .set_exif_metadata(exif_bytes(6))
            .expect("sets PNG EXIF orientation");
        png_encoder
            .write_image(&raw_img, 32, 16, image::ExtendedColorType::Rgb8)
            .expect("encodes PNG");
        let png_path = dir.path().join("rotated.png");
        std::fs::write(&png_path, &png_bytes).expect("writes orient 6 PNG");
        let prepared_png = prepare_status_image(&png_path).expect("prepares oriented PNG");
        assert!(prepared_png.reoriented);
        assert!(!has_exif_metadata(&prepared_png.jpeg));
        assert_eq!((prepared_png.width, prepared_png.height), (16, 32));
        assert_eq!(&prepared_png.jpeg[..2], &[0xff, 0xd8]);

        // Decode errors: corrupt bytes and oversized pixel bombs both fail cleanly.
        let bad_path = dir.path().join("bad.jpg");
        std::fs::write(&bad_path, b"not an image").expect("writes bad image");
        assert!(prepare_status_image(&bad_path).is_err());

        let mut bomb = Vec::new();
        let tiny = image::RgbaImage::new(8, 8);
        image::codecs::png::PngEncoder::new(&mut bomb)
            .write_image(&tiny, 8, 8, image::ExtendedColorType::Rgba8)
            .expect("encodes seed PNG");
        let side = 30_001u32;
        bomb[16..20].copy_from_slice(&side.to_be_bytes());
        bomb[20..24].copy_from_slice(&side.to_be_bytes());
        let mut crc = u32::MAX;
        for byte in &bomb[12..29] {
            crc ^= u32::from(*byte);
            for _ in 0..8 {
                crc = (crc >> 1) ^ ((crc & 1).wrapping_neg() & 0xedb8_8320);
            }
        }
        bomb[29..33].copy_from_slice(&(!crc).to_be_bytes());
        let bomb_path = dir.path().join("bomb.png");
        std::fs::write(&bomb_path, &bomb).expect("writes pixel bomb");
        assert!(prepare_status_image(&bomb_path).is_err());
    }
}
