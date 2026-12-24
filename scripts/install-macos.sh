#!/usr/bin/env bash
# Build or download ZapFast (Apple Silicon macOS) and install /Applications/ZapFast.app.
#
# Usage:
#   ./scripts/install-macos.sh                   # build from local checkout & install
#   ./scripts/install-macos.sh --relaunch        # build, install, and relaunch ZapFast
#   ./scripts/install-macos.sh --from-release    # download latest signed DMG from GitHub Releases
#   ./scripts/install-macos.sh --dest ~/Applications/ZapFast.app
#
# Optional environment variables:
#   CODESIGN_IDENTITY   Signing identity passed to packaging/macos/bundle.sh (keeps
#                       macOS Keychain/Mic/Camera/Speech permissions stable across rebuilds).
#   ZAPFAST_REPO         GitHub repo for --from-release (default: stefanpenner/zapfast).
set -euo pipefail

DEST="/Applications/ZapFast.app"
FROM_RELEASE=0
RELAUNCH=0
REPO="${ZAPFAST_REPO:-stefanpenner/zapfast}"

usage() {
    cat <<'EOF'
Usage: install-macos.sh [options]

Options:
  --from-release        Download and install the latest macOS arm64 DMG from GitHub Releases
  --dest <path.app>     Install location (default: /Applications/ZapFast.app)
  --relaunch            Quit a running ZapFast and launch the newly installed app
  -h, --help            Show this help
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --from-release)
            FROM_RELEASE=1
            shift
            ;;
        --dest)
            [ "$#" -ge 2 ] || { echo "error: --dest requires a path" >&2; exit 2; }
            DEST="$2"
            shift 2
            ;;
        --relaunch)
            RELAUNCH=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [ "$(uname -s)" != "Darwin" ]; then
    echo "error: this installer is for macOS only." >&2
    exit 1
fi
if [ "$(uname -m)" != "arm64" ]; then
    echo "error: ZapFast targets Apple Silicon (arm64). For Intel Macs, see https://zapfast.rocks/download/" >&2
    exit 1
fi

TMPDIR_WORK="$(mktemp -d "${TMPDIR:-/tmp}/zapfast-install.XXXXXX")"
MOUNT_POINT=""
cleanup() {
    if [ -n "$MOUNT_POINT" ]; then
        hdiutil detach "$MOUNT_POINT" >/dev/null 2>&1 || true
    fi
    rm -rf "$TMPDIR_WORK"
}
trap cleanup EXIT

install_bundle() {
    local src_app="$1"
    local dest_dir
    dest_dir="$(dirname "$DEST")"
    mkdir -p "$dest_dir"

    if pgrep -x zapfast >/dev/null 2>&1; then
        if [ "$RELAUNCH" -eq 1 ]; then
            echo "Stopping running ZapFast..."
            osascript -e 'tell application "ZapFast" to quit' >/dev/null 2>&1 || true
            for _ in $(seq 1 20); do
                pgrep -x zapfast >/dev/null 2>&1 || break
                sleep 0.25
            done
            pkill -x zapfast >/dev/null 2>&1 || true
        else
            echo "Note: ZapFast is currently running; quit and reopen it after installation."
        fi
    fi

    local staged="$dest_dir/.ZapFast.app.installing.$$"
    rm -rf "$staged"
    ditto "$src_app" "$staged"
    if [ -e "$DEST" ]; then
        local backup="$dest_dir/.ZapFast.app.previous.$$"
        rm -rf "$backup"
        mv "$DEST" "$backup"
        if mv "$staged" "$DEST"; then
            rm -rf "$backup"
        else
            mv "$backup" "$DEST"
            rm -rf "$staged"
            echo "error: failed to replace $DEST" >&2
            exit 1
        fi
    else
        mv "$staged" "$DEST"
    fi
    echo "Installed $DEST"
}

if [ "$FROM_RELEASE" -eq 1 ]; then
    echo "Checking latest release on https://github.com/$REPO ..."
    release_json="$TMPDIR_WORK/release.json"
    curl -fsSL \
        -H "Accept: application/vnd.github+json" \
        "https://api.github.com/repos/$REPO/releases/latest" \
        -o "$release_json"

    read -r dmg_name dmg_url checksums_url < <(
        python3 - "$release_json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
dmg = next((a for a in data.get("assets", []) if a["name"].endswith("-macos-arm64.dmg")), None)
sums = next((a for a in data.get("assets", []) if a["name"] == "checksums.txt"), None)
if not dmg:
    sys.exit("error: no *-macos-arm64.dmg asset found in latest release")
print(dmg["name"], dmg["browser_download_url"], sums["browser_download_url"] if sums else "")
PY
    )

    dmg_path="$TMPDIR_WORK/$dmg_name"
    echo "Downloading $dmg_name..."
    curl -fL --progress-bar "$dmg_url" -o "$dmg_path"

    if [ -n "$checksums_url" ]; then
        checksums_path="$TMPDIR_WORK/checksums.txt"
        curl -fsSL "$checksums_url" -o "$checksums_path"
        expected="$(awk -v name="$dmg_name" '$2 == name || $2 == "*" name { print $1; exit }' "$checksums_path")"
        if [ -n "$expected" ]; then
            actual="$(shasum -a 256 "$dmg_path" | awk '{ print $1 }')"
            if [ "$actual" != "$expected" ]; then
                echo "error: SHA-256 mismatch for $dmg_name (expected $expected, got $actual)" >&2
                exit 1
            fi
            echo "Verified SHA-256 checksum."
        fi
    fi

    MOUNT_POINT="$TMPDIR_WORK/mount"
    mkdir -p "$MOUNT_POINT"
    hdiutil attach "$dmg_path" -readonly -nobrowse -mountpoint "$MOUNT_POINT" >/dev/null
    if [ ! -d "$MOUNT_POINT/ZapFast.app" ]; then
        echo "error: ZapFast.app not found inside $dmg_name" >&2
        exit 1
    fi
    install_bundle "$MOUNT_POINT/ZapFast.app"
else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
    if [ ! -f "$REPO_ROOT/Cargo.toml" ]; then
        echo "error: run this script from a ZapFast git checkout, or pass --from-release." >&2
        exit 1
    fi

    export CC="${CC:-/usr/bin/cc}"
    export CXX="${CXX:-/usr/bin/c++}"
    export CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER="${CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER:-/usr/bin/cc}"
    export SDKROOT="${SDKROOT:-$(xcrun --show-sdk-path)}"

    version="$(awk -F '"' '/^version = / { print $2; exit }' "$REPO_ROOT/Cargo.toml")"
    echo "Building ZapFast $version (release, Apple Silicon)..."
    (cd "$REPO_ROOT" && cargo build --locked --release --target aarch64-apple-darwin)

    target_dir="$(cd "$REPO_ROOT" && cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')"
    binary="$target_dir/aarch64-apple-darwin/release/zapfast"
    if [ ! -x "$binary" ]; then
        echo "error: built binary not found at $binary" >&2
        exit 1
    fi

    built_app="$TMPDIR_WORK/ZapFast.app"
    echo "Bundling ZapFast.app..."
    bash "$REPO_ROOT/packaging/macos/bundle.sh" "$binary" "$built_app" "$version"
    install_bundle "$built_app"
fi

if [ "$RELAUNCH" -eq 1 ]; then
    echo "Launching $DEST..."
    open -a "$DEST"
fi
