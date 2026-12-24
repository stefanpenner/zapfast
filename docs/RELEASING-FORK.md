# Releasing this fork (macOS Apple Silicon)

This fork publishes signed, notarized Apple Silicon (`.dmg`) releases on
[`stefanpenner/zapfast`](https://github.com/stefanpenner/zapfast/releases) via
[`.github/workflows/release.yml`](../.github/workflows/release.yml).

Each release publishes two assets expected by `fastframe-update` (`MacTarget::Arm64Only`):

- `zapfast-v<version>-macos-arm64.dmg`
- `checksums.txt` (SHA-256 checksum verified automatically by the in-app updater)

## One-time Apple Developer ID setup

Add these six repository secrets in **Settings → Secrets and variables → Actions** on `stefanpenner/zapfast`:

| Secret | Value |
|---|---|
| `APPLE_CERTIFICATE_P12` | Base64-encoded **Developer ID Application** `.p12` certificate exported from Keychain Access (`base64 -i DeveloperID.p12 \| pbcopy`) |
| `APPLE_CERTIFICATE_PASSWORD` | Password used when exporting the `.p12` file |
| `APPLE_SIGNING_IDENTITY` | Exact signing identity string, e.g. `Developer ID Application: Your Name (TEAMID1234)` (check with `security find-identity -v -p codesigning`) |
| `APPLE_ID` | Apple ID email used for App Store Connect / notarization |
| `APPLE_TEAM_ID` | 10-character Apple Developer Team ID |
| `APPLE_APP_PASSWORD` | App-specific password generated at [appleid.apple.com](https://appleid.apple.com) for `notarytool` |

> **Dry-run before adding secrets:** You can trigger **Actions → Release ZapFast (macOS Apple Silicon) → Run workflow** with `allow_unsigned: true` to verify the build and `.dmg` packaging as a workflow artifact without publishing a release.

## Cutting a release

`fastframe-update` only offers stable releases with plain `X.Y.Z` versions (tags with a `-` suffix are published as draft prereleases). Make sure `Cargo.toml`'s `version` matches the tag you push:

```sh
# 1. Bump version in Cargo.toml (and Cargo.lock via `cargo check --offline`), commit to local/combined
# 2. Push branch and tag to origin / fork (stefanpenner/zapfast)
git push fork local/combined:main
git tag v0.22.2 local/combined
git push fork v0.22.2
```

GitHub Actions will:
1. Build `aarch64-apple-darwin` in `--release --locked` mode on `macos-15`.
2. Bundle `ZapFast.app` with `packaging/macos/bundle.sh` (Hardened Runtime + Mic/Camera entitlements + Speech Recognition `Info.plist`).
3. Create `zapfast-v0.22.2-macos-arm64.dmg`, sign it, submit it to Apple notarization, staple the ticket, and run `packaging/macos/verify-arm64.sh` (`stapler`, `codesign --deep`, `spctl`, `arm64` arch, and plist/entitlement checks).
4. Generate `checksums.txt` and publish the GitHub Release.
