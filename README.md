<p align="center">
  <img src="docs/assets/images/logo.svg" alt="ZapFast logo" width="88" height="88">
</p>

<h1 align="center">ZapFast</h1>

<p align="center"><strong>Apple Silicon–tuned fork of <a href="https://github.com/crmne/zapfast">crmne/zapfast</a>.</strong><br>A fast, native WhatsApp client for macOS (Apple Silicon) built with Rust, egui, and macOS native media APIs.</p>

<p align="center">
  <a href="https://github.com/stefanpenner/zapfast/releases/latest"><strong>Download (.dmg)</strong></a> ·
  <a href="#install-on-apple-silicon-macos">Install</a> ·
  <a href="#what-this-fork-adds">What's added</a> ·
  <a href="docs/RELEASING-FORK.md">Releasing</a> ·
  <a href="https://github.com/crmne/zapfast">Upstream ZapFast</a>
</p>

<p align="center">
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/Built_with-Rust-00a884" alt="Built with Rust"></a>
  <a href="https://github.com/stefanpenner/zapfast/releases/latest"><img src="https://img.shields.io/badge/macOS-Apple_Silicon_(arm64)-24292f" alt="macOS Apple Silicon"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-00a884" alt="MIT license"></a>
</p>

**Drop-in replacement for upstream ZapFast:** this fork keeps the `ZapFast.app`
bundle name and `me.paolino.fastsapp` bundle identifier so your existing linked
WhatsApp accounts, encrypted local archive, settings, and macOS Keychain key
carry over automatically with no QR re-linking. In-app updates check
[`stefanpenner/zapfast`](https://github.com/stefanpenner/zapfast/releases)
instead of upstream so you never accidentally overwrite this fork.

<picture>
  <source media="(prefers-color-scheme: light)" srcset="docs/screenshot-light.png">
  <img src="docs/screenshot.png" alt="ZapFast showing a conversation with an attachment, voice messages, reactions, a quoted reply, and a link preview">
</picture>

## What this fork adds

Everything from [upstream ZapFast](https://github.com/crmne/zapfast), plus Apple
Silicon performance and native macOS craft:

| Area | Improvements |
|---|---|
| **Navigation & search** | `Cmd+P` fuzzy Quick-Switcher, `Ctrl+Tab` MRU chat cycling, **Return to spot** jump stack (`Escape` to return), and an instant SQLite **FTS5 trigram** message search index. |
| **Apple Silicon media** | Hardware **VideoToolbox** H.264/HEVC video decoding & outgoing `hvc1` thumbnails, **ImageIO** DCT fast-lane gallery thumbnails, **HTTP/2** async media downloads, and parallel image decode pools. |
| **macOS native craft** | **HDR/EDR** wide-gamut photo rendering (`moxcms`), **Live Text OCR** text selection on photos, native **Share Sheet**, drag-out to Finder/apps, **Quick Look** preview, Trackpad **haptics**, PDF thumbnails, and **on-device Apple Speech** voice message transcription. |
| **Smooth browsing** | Seamless infinite chat transcript & gallery scrolling, zero-flash avatar updates/resizing, single-texture animation reuse, `O(1)` conversation scroll hot path, and immediate **macOS sleep/wake** reconnect. |

## Install on Apple Silicon macOS

### Option 1: Download the signed & notarized `.dmg` (recommended)

1. Download the latest `zapfast-v*-macos-arm64.dmg` from
   **[GitHub Releases](https://github.com/stefanpenner/zapfast/releases/latest)**.
2. Open the `.dmg` and drag **ZapFast.app** into **Applications** (replacing
   any existing copy if you already use upstream ZapFast).
3. Launch **ZapFast**. Future releases update automatically from
   `stefanpenner/zapfast`.

You can also install or upgrade to the latest published `.dmg` from the terminal:

```sh
curl -fsSL https://raw.githubusercontent.com/stefanpenner/zapfast/main/scripts/install-macos.sh | bash -s -- --from-release
```

### Option 2: Build and install from source (one command)

Requires macOS on Apple Silicon (`arm64`), Xcode Command Line Tools
(`xcode-select --install`), and Rust (`rustup`, stable 1.98+):

```sh
git clone https://github.com/stefanpenner/zapfast.git
cd zapfast
./scripts/install-macos.sh --relaunch
```

`scripts/install-macos.sh` compiles the `--release --locked` binary, packages
`ZapFast.app` with `packaging/macos/bundle.sh` (including icons, notification
sounds, and macOS Microphone / Camera / Speech Recognition entitlements), and
installs it into `/Applications/ZapFast.app`.

> **Tip for frequent source rebuilds:** By default, `bundle.sh` ad-hoc signs
> the app (`--sign -`), which changes its code signature hash on each rebuild
> and can cause macOS to re-prompt for Keychain / Mic / Camera / Speech access.
> Pass a stable certificate name (a Developer ID or a local self-signed code
> signing certificate from Keychain Access) to keep permissions sticky across
> rebuilds:
>
> ```sh
> CODESIGN_IDENTITY="Your Signing Cert" ./scripts/install-macos.sh --relaunch
> ```

### Looking for Linux, Windows, or Intel macOS?

Use [upstream ZapFast](https://zapfast.rocks/download/). Improvements from
this fork that apply cross-platform are regularly upstreamed as PRs to
[`crmne/zapfast`](https://github.com/crmne/zapfast).

## Link your phone

If you are installing fresh (not upgrading an existing ZapFast install):

1. Open **ZapFast**. It shows a QR code.
2. On your phone, open WhatsApp, then **Settings**, **Linked devices**,
   **Link a device**, and scan the code (or click **Link with phone number**).
3. Recent chats arrive from your phone; older history fetches automatically as
   you scroll up.

See the upstream [ZapFast user guide](https://zapfast.rocks/using-zapfast/) for
full documentation on linking, privacy, themes, and shortcuts.

## Development & releasing

- Run the demo without linking a WhatsApp account:
  ```sh
  cargo run --features demo -- --demo
  ```
- See [docs/RELEASING-FORK.md](docs/RELEASING-FORK.md) for Apple Developer
  ID signing/notarization setup and cutting signed releases on
  `stefanpenner/zapfast`.
- See [AGENTS.md](AGENTS.md) for architecture notes and [DEMO.md](DEMO.md) for
  the demo harness.

## Acknowledgements

This fork is built directly on **[ZapFast](https://github.com/crmne/zapfast)** by
Carmine Paolino, using [whatsapp-rust](https://github.com/oxidezap/whatsapp-rust),
[egui](https://www.egui.rs), [fastframe](https://fastframe.dev),
[Inter](https://rsms.me/inter/), Noto Color Emoji (OFL),
[Lucide](https://lucide.dev) icons (ISC), and [Pidgin](https://pidgin.im)
notification sounds (GPL-2.0, see `assets/sounds/`).

ZapFast is an unofficial client and is not affiliated with WhatsApp or Meta.
Using an unofficial client may be against WhatsApp's terms of service and
could get an account suspended. Use it at your own risk. WhatsApp is a
trademark of WhatsApp LLC.

Licensed under the [MIT License](LICENSE).
