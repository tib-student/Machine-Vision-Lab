#!/usr/bin/env bash
# Linux (x86_64/aarch64) & macOS Apple Silicon (arm64) counterpart of setup.ps1.
# Downloads the pinned uv wheel from PyPI, verifies its SHA256 via Python, installs
# Python 3.11.17 into .python/ and creates .venv/ from uv.lock.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UV_VERSION="0.12.23"
TOOLS_DIR="$PROJECT_ROOT/.tools"
UV_DIR="$TOOLS_DIR/uv-$UV_VERSION"
UV_BIN="$UV_DIR/uv"

OS="$(uname -s)"
ARCH="$(uname -m)"

case "$OS:$ARCH" in
    Linux:x86_64)
        WHEEL_MATCH="manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
        ;;
    Linux:aarch64)
        WHEEL_MATCH="manylinux_2_17_aarch64.manylinux2014_aarch64.whl"
        ;;
    Darwin:arm64)
        WHEEL_MATCH="macosx_arm64"
        ;;
    Darwin:x86_64)
        echo "Intel-Mac (Darwin x86_64) wird von torch==2.8.0 nicht mehr per PyPI-Wheel unterstützt." >&2
        echo "Bitte macOS Apple Silicon (arm64), Linux, Windows oder Google Colab verwenden." >&2
        exit 1
        ;;
    *)
        echo "Dieses Skript unterstützt Linux (x86_64/aarch64) und macOS Apple Silicon (arm64). Für Windows siehe setup.ps1." >&2
        exit 1
        ;;
esac

for tool in curl python3; do
    command -v "$tool" >/dev/null || { echo "Benötigt: $tool" >&2; exit 1; }
done

mkdir -p "$TOOLS_DIR"
if [[ ! -x "$UV_BIN" ]]; then
    read -r WHEEL_URL WHEEL_SHA < <(curl -fsSL "https://pypi.org/pypi/uv/$UV_VERSION/json" | python3 - "$WHEEL_MATCH" <<'EOF'
import json, sys

target = sys.argv[1]
data = json.load(sys.stdin)
urls = data["urls"]
if target == "macosx_arm64":
    wheels = [u for u in urls if "macosx" in u["filename"] and "arm64" in u["filename"] and u["filename"].endswith(".whl")]
else:
    wheels = [u for u in urls if u["filename"].endswith(target)]
if len(wheels) != 1:
    sys.exit(f"Das erwartete uv-Wheel ({target}) wurde nicht gefunden (Treffer: {len(wheels)}).")
print(wheels[0]["url"], wheels[0]["digests"]["sha256"])
EOF
    )
    ARCHIVE="$TOOLS_DIR/uv-$UV_VERSION.whl"
    curl -fsSL -o "$ARCHIVE" "$WHEEL_URL"
    mkdir -p "$UV_DIR"
    python3 - "$ARCHIVE" "$WHEEL_SHA" "$UV_BIN" <<'EOF'
import hashlib, sys, zipfile

archive, expected_sha, target = sys.argv[1], sys.argv[2], sys.argv[3]
digest = hashlib.sha256()
with open(archive, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        digest.update(chunk)
if digest.hexdigest().lower() != expected_sha.lower():
    sys.exit("SHA256-Prüfung für uv fehlgeschlagen.")

with zipfile.ZipFile(archive) as zf:
    names = [n for n in zf.namelist() if n.endswith("/scripts/uv")]
    if len(names) != 1:
        sys.exit("uv fehlt im heruntergeladenen Wheel.")
    with zf.open(names[0]) as src, open(target, "wb") as dst:
        dst.write(src.read())
EOF
    chmod +x "$UV_BIN"
    rm -f "$ARCHIVE"
fi

REPORTED="$("$UV_BIN" --version)"
[[ "$REPORTED" == "uv $UV_VERSION"* ]] || { echo "Unerwartete uv-Version: $REPORTED" >&2; exit 1; }

# All downloaded runtimes, packages and the venv stay inside this checkout.
export UV_PYTHON_INSTALL_DIR="$PROJECT_ROOT/.python"
export UV_CACHE_DIR="$PROJECT_ROOT/.cache/uv"
export UV_PROJECT_ENVIRONMENT="$PROJECT_ROOT/.venv"
export UV_PYTHON_PREFERENCE=only-managed

cd "$PROJECT_ROOT"
"$UV_BIN" python install 3.11.17 --no-bin
# --locked refuses to silently resolve different package versions.
"$UV_BIN" sync --locked
"$PROJECT_ROOT/.venv/bin/python" --version
echo "Setup abgeschlossen. Start: .venv/bin/python src/search.py --help"
