//! Self-update from GitHub releases, through fastframe-update.
//!
//! The crate checks for a newer release, refuses package-managed copies,
//! downloads and verifies the update against the release's checksums, and
//! hands it to a helper that installs it and rolls back if it does not start.
//! ZapFast keeps its names, its proxy and its interface.

pub use fastframe_update::{
    DownloadState, Installation, Kind, Prepared, Release, Source, Unsupported, Updater,
};
use fastframe_update::{MacConfig, MacTarget, ReqwestTransport, UpdateConfig};

/// How long to wait between automatic checks. Each one is a single request, and
/// GitHub allows an address 60 an hour, so this leaves room for several
/// computers behind one address.
pub const CHECK_INTERVAL: std::time::Duration = std::time::Duration::from_secs(5 * 60);

/// How the last check for a newer release went. A release it found is
/// `App::update`, which outlives later checks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum CheckState {
    /// No check has finished since ZapFast started.
    #[default]
    Unchecked,
    Checking,
    /// GitHub answered.
    Checked,
    /// GitHub could not be asked, and why.
    Failed(String),
}

/// This fork's releases on `stefanpenner/zapfast`, keeping ZapFast's drop-in
/// macOS bundle identity (`ZapFast.app` / `me.paolino.fastsapp`) so existing
/// ZapFast archives and Keychain entries carry over without re-linking.
pub const CONFIG: UpdateConfig = UpdateConfig {
    // Cask and bundle names from before the rename. This also accepts
    // fastsapp-* marker files and `fastsapp <version>` answers, which no
    // release produces.
    legacy_names: &["fastsapp"],
    macos: MacConfig {
        bundle_ids: &["me.paolino.fastsapp"],
        executable_names: &[],
        legacy_bundle_names: &["FastsApp.app"],
    },
    mac_target: MacTarget::Arm64Only,
    // Verify downloaded releases against `checksums.txt` served from
    // `stefanpenner/zapfast` GitHub Releases (never upstream's signing keys).
    publisher_key: None,
    additional_publisher_keys: &[],
    ..UpdateConfig::new(
        "stefanpenner/zapfast",
        "ZapFast",
        "zapfast",
        env!("CARGO_PKG_VERSION"),
    )
};

/// An updater on the proxy-aware reqwest client.
pub fn updater() -> anyhow::Result<Updater> {
    crate::proxy::https_ready();
    let mut builder = reqwest::blocking::Client::builder();
    if let Some(proxy) = crate::proxy::reqwest_proxy() {
        builder = builder.proxy(proxy);
    }
    Ok(Updater::new(CONFIG, ReqwestTransport::new(builder)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn update_config_is_valid() {
        CONFIG.validate().unwrap();
        assert_eq!(CONFIG.repository, "stefanpenner/zapfast");
        assert_eq!(CONFIG.current_version, env!("CARGO_PKG_VERSION"));
        assert_eq!(CONFIG.slug, "zapfast");
        assert_eq!(CONFIG.mac_target, MacTarget::Arm64Only);
        assert!(CONFIG.publisher_key.is_none());
    }

    #[test]
    fn the_updater_starts_on_github() {
        assert!(updater().unwrap().source().is_github());
    }
}
