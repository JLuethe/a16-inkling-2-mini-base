#!/usr/bin/env bash
# Rebuild the llama.cpp runtime that run-inkling and the benchmarks expect, then the project backend.
# Layout under ~/local-ai/qwen4-cpu (shared with the Qwen4 project):
#   accel-research/linux-arm64-snapdragon/llama-b12973/  release archive, provides llama-completion
#   llama.cpp/                                           b12973 source clone
#   llama-tuned/                                         worktree with the three patches, built shared
set -euo pipefail
project="$(cd -- "$(dirname -- "$0")" && pwd)"
root=${INKLING_RUNTIME_ROOT:-"$HOME/local-ai/qwen4-cpu"}
tag=b12973
commit=59b716523f1ba73be12a9f0f51eb4c072b7fa523
upstream=https://github.com/ggml-org/llama.cpp
archive=llama-$tag-bin-linux-arm64-snapdragon.tar.gz
archive_sha=dc48b12957ad489a828cfd9e09c642389196920b0e7aee23e3e36a15a0a5a855
patches=(
    "33837 ca75b227d5222de4c222df6f9a41a643e86f54499682123591faef650ab6d0ee"
    "33872 2181e9cdd8fd9787fc93b86378a2249bd7df9115f8392d8075eb5f1280a7898b"
    "33873 e598479b803dc352524a76a33ef82aafd2fdfe1866460e544947b1e95e016359"
)
for tool in git curl tar cmake ninja cc c++ python3 patch; do
    command -v "$tool" >/dev/null || { echo "Missing build tool: $tool (Arch: sudo pacman -S --needed base-devel cmake ninja git curl python)" >&2; exit 1; }
done
mkdir -p "$root/downloads"

# 1. Release binaries (llama-completion).
release="$root/accel-research/linux-arm64-snapdragon"
if [[ ! -x "$release/llama-$tag/bin/llama-completion" ]]; then
    curl -fL --retry 3 -C - "$upstream/releases/download/$tag/$archive" -o "$root/downloads/$archive"
    printf '%s  %s\n' "$archive_sha" "$root/downloads/$archive" | sha256sum -c
    mkdir -p "$release"
    tar -xzf "$root/downloads/$archive" -C "$release"
fi

# 2. Pinned source and patched worktree.
src="$root/llama.cpp"
tuned="$root/llama-tuned"
[[ -d "$src/.git" ]] || git clone --depth 1 --branch "$tag" "$upstream.git" "$src"
[[ $(git -C "$src" rev-parse HEAD) == "$commit" ]] || { echo "Unexpected revision in $src" >&2; exit 1; }
[[ -e "$tuned" ]] || git -C "$src" worktree add --detach "$tuned" "$commit"
[[ $(git -C "$tuned" rev-parse HEAD) == "$commit" ]] || { echo "Unexpected revision in $tuned" >&2; exit 1; }
for entry in "${patches[@]}"; do
    read -r number digest <<< "$entry"
    file="$project/patches/llama.cpp/PR-$number.diff"
    printf '%s  %s\n' "$digest" "$file" | sha256sum -c --quiet
    if ! git -C "$tuned" apply --reverse --check "$file" 2>/dev/null; then
        git -C "$tuned" apply "$file"
    fi
done

# 3. Shared-library CPU build. compile_commands.json is required by benchmarks/build-backend.py.
cmake -S "$tuned" -B "$tuned/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.6-a+i8mm+bf16+dotprod -DGGML_CPU_KLEIDIAI=ON \
    -DGGML_OPENMP=OFF -DGGML_VULKAN=OFF -DGGML_OPENCL=OFF -DGGML_CUDA=OFF \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build "$tuned/build" --target llama-server --parallel "${BUILD_JOBS:-6}"

# 4. Project backend (wide-unary patch) in ./runtime.
if [[ $root == "$HOME/local-ai/qwen4-cpu" ]]; then
    python3 "$project/benchmarks/build-backend.py"
else
    echo "Skipping build-backend.py: it expects the default runtime root." >&2
fi
echo "Runtime ready. Place Inkling-2-Mini-Base-Q4_K_M.gguf in $project and run ./run-inkling --help."
