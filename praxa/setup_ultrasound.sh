#!/usr/bin/env bash
# Builds NVIDIA's ray-traced ultrasound simulator (third_party/i4h-sensor-simulation) for the
# B-mode view, without sudo. Everything lands in praxa/.ultrasound/:
#
#   cuda/    nvcc, the CUDA runtime and its headers, from NVIDIA's redistributable archives (80 MB)
#   venv/    a Python environment holding the built simulator
#   build/   the CMake build tree; the third_party sources are not touched
#   mesh/    the phantom's organ meshes, from the asset server the scene's phantom comes from (530 MB)
#
# Finished steps are skipped when it is run again. Delete praxa/.ultrasound to start over.
#
#   praxa/setup_ultrasound.sh            everything
#   praxa/setup_ultrasound.sh --check    report what is there, change nothing
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUT=$ROOT/praxa/.ultrasound
SOURCE=$ROOT/third_party/i4h-sensor-simulation/ultrasound-simulator
PYTHON_VERSION=3.12

# CUDA 12.9.1 components and their SHA-256, from
# https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.9.1.json
CUDA_URL=https://developer.download.nvidia.com/compute/cuda/redist
CUDA_ARCHIVES=(
  "cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.9.86-archive.tar.xz 7a1a5b652e5ef85c82b721d10672fc9a2dbaab44e9bd3c65a69517bf53998c35"
  "cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.9.79-archive.tar.xz 1f6ad42d4f530b24bfa35894ccf6b7209d2354f59101fd62ec4a6192a184ce99"
  "cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.9.27-archive.tar.xz 8b1a5095669e94f2f9afd7715533314d418179e9452be61e2fde4c82a3e542aa"
)

# The organ meshes sit beside the phantom the scene loads (arena/i4h_arena/assets/constants.py).
MESH_URL=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/Healthcare/v0.9.0/7cf86a1/Props/ABDPhantom/Organs
MESHES=(Back_muscles Bone Colon Gallbladder Heart Kidney Liver Lungs Pancreas Skin Small_bowel Spleen Stomach Tumor1 Tumor2 Vessels)

say() { printf '==> %s\n' "$*"; }
fail() { printf '!! %s\n' "$*" >&2; exit 1; }

# This container exports uv settings that point every uv command at its preinstalled environment.
clean_uv() { env -u UV_PROJECT_ENVIRONMENT -u UV_PYTHON -u UV_PYTHON_PREFERENCE -u VIRTUAL_ENV uv "$@"; }

check() {
  local ok=0
  [ -x "$OUT/cuda/bin/nvcc" ] && say "compiler: $("$OUT/cuda/bin/nvcc" --version | tail -1)" || { say "compiler: missing"; ok=1; }
  if [ -x "$OUT/venv/bin/python" ] && "$OUT/venv/bin/python" -c "import ultrasound_simulator" 2>/dev/null; then
    say "simulator: importable from $OUT/venv"
  else
    say "simulator: not built"; ok=1
  fi
  local have=0 name
  for name in "${MESHES[@]}"; do [ -s "$OUT/mesh/$name.obj" ] && have=$((have + 1)); done
  say "meshes: $have of ${#MESHES[@]} in $OUT/mesh"
  [ "$have" -eq "${#MESHES[@]}" ] || ok=1
  return $ok
}

if [ "${1:-}" = "--check" ]; then
  check
  exit $?
fi
[ $# -eq 0 ] || fail "unknown option $1 (the only one is --check)"

[ -d "$SOURCE" ] || fail "missing $SOURCE: run ./setup.sh first (see praxa/NOTES.md)"
command -v nvidia-smi >/dev/null || fail "no NVIDIA driver here (nvidia-smi not found)"
command -v uv >/dev/null || fail "uv not found (see praxa/NOTES.md)"
mkdir -p "$OUT/downloads" "$OUT/mesh"

# 1. CUDA compiler, runtime and headers ------------------------------------------------------
if [ ! -x "$OUT/cuda/bin/nvcc" ] || [ ! -f "$OUT/cuda/include/cuda_runtime.h" ] || [ ! -d "$OUT/cuda/include/cub" ]; then
  rm -rf "$OUT/cuda.partial"
  mkdir -p "$OUT/cuda.partial"
  for entry in "${CUDA_ARCHIVES[@]}"; do
    read -r path sha <<<"$entry"
    file=$OUT/downloads/$(basename "$path")
    if [ ! -f "$file" ] || ! echo "$sha  $file" | sha256sum --check --status; then
      say "downloading $(basename "$path")"
      curl --fail --location --silent --show-error --retry 3 -o "$file" "$CUDA_URL/$path"
    fi
    echo "$sha  $file" | sha256sum --check --status || fail "checksum mismatch for $file"
    tar -xJf "$file" --strip-components=1 -C "$OUT/cuda.partial"
  done
  # CMake looks for the libraries in lib64.
  [ -e "$OUT/cuda.partial/lib64" ] || ln -s lib "$OUT/cuda.partial/lib64"
  rm -rf "$OUT/cuda"
  mv "$OUT/cuda.partial" "$OUT/cuda"
fi
say "compiler: $("$OUT/cuda/bin/nvcc" --version | tail -1)"

# 2. The simulator, built into its own environment --------------------------------------------
if [ ! -x "$OUT/venv/bin/python" ]; then
  clean_uv venv --python "$PYTHON_VERSION" --managed-python "$OUT/venv"
fi
if ! "$OUT/venv/bin/python" -c "import ultrasound_simulator" 2>/dev/null; then
  # The GPU's own architecture, e.g. 8.9 -> 89; the default ("native") needs a CUDA runtime to ask.
  arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')
  say "building the simulator for GPU architecture $arch (about 5 minutes)"
  PATH="$OUT/cuda/bin:$PATH" CUDACXX="$OUT/cuda/bin/nvcc" CUDAToolkit_ROOT="$OUT/cuda" \
    CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=$arch" \
    clean_uv pip install --python "$OUT/venv/bin/python" --config-setting "build-dir=$OUT/build" "$SOURCE"
fi
"$OUT/venv/bin/python" -c "import ultrasound_simulator" || fail "the simulator was built but does not import"
say "simulator: importable from $OUT/venv"

# 3. Organ meshes ----------------------------------------------------------------------------
for name in "${MESHES[@]}"; do
  if [ ! -s "$OUT/mesh/$name.obj" ]; then
    say "downloading $name.obj"
    curl --fail --location --silent --show-error --retry 3 -o "$OUT/mesh/$name.obj.partial" "$MESH_URL/$name.obj"
    mv "$OUT/mesh/$name.obj.partial" "$OUT/mesh/$name.obj"
  fi
done
check
