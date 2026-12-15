#!/usr/bin/env bash
set -euo pipefail

# One binary for both arms. Never patch another experiment's checkout.
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
upstream=https://github.com/MrNeRF/LichtFeld-Studio.git
commit=02822861a74f4c2dc18b56bb8d894305c8e73cce
tree=30314f694eb4b5361b3bcf6414c41e2592b572ba
patch="$root/patches/final_v6_norefine.patch"
work="$(realpath -m -- "${LFS_NOREFINE_WORK:-$root/.work}")"
source="$work/lf"
build="$source/build-linux-release"
jobs="${LFS_BUILD_JOBS:-4}"
: "${VCPKG_ROOT:?Point VCPKG_ROOT at a bootstrapped vcpkg checkout}"
[[ -x "$VCPKG_ROOT/vcpkg" ]] || { echo "Missing $VCPKG_ROOT/vcpkg" >&2; exit 1; }
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid LFS_BUILD_JOBS' >&2; exit 1; }
if [[ -z "${CC:-}" && -z "${CXX:-}" ]] && command -v g++-14 >/dev/null; then
    export CC=gcc-14 CXX=g++-14
fi
mkdir -p -- "$work"
exec 9>"$work/.setup.lock"
flock -n 9 || { echo "Another build is using $work" >&2; exit 1; }

# Allow an existing local upstream clone to seed the checkout and libvterm.
seed=${LFS_UPSTREAM_SOURCE:-}
if [[ -n "$seed" ]]; then
    seed="$(realpath -e -- "$seed")"
fi
if [[ ! -e "$source" && ! -L "$source" ]]; then
    temp="$(mktemp -d "$work/.checkout.XXXXXXXX")"
    git -C "$temp" init -q
    git -C "$temp" config core.autocrlf false
    git -C "$temp" remote add origin "$upstream"
    git -C "$temp" fetch --no-tags --depth=1 "${seed:-$upstream}" "$commit"
    git -C "$temp" checkout -q --detach FETCH_HEAD
    git -C "$temp" apply --index --whitespace=nowarn "$patch"
    mv -Tn -- "$temp" "$source"
fi

if [[ -L "$source" || ! -d "$source/.git" ||
      "$(git -C "$source" rev-parse HEAD)" != "$commit" ||
      "$(git -C "$source" write-tree)" != "$tree" ||
      -n "$(git -C "$source" ls-files --others --exclude-standard)" ]] ||
   ! git -C "$source" diff --quiet --ignore-submodules=none --; then
    echo "Unexpected checkout or local edits in $source. Set LFS_NOREFINE_WORK to a new directory." >&2
    exit 1
fi
if [[ -n "$seed" && -e "$seed/external/libvterm/.git" ]]; then
    git -C "$source" -c protocol.file.allow=always \
        -c "submodule.external/libvterm.url=$seed/external/libvterm" submodule update --init --recursive
else
    git -C "$source" submodule update --init --recursive
fi
cmake --preset linux-release -S "$source" -B "$build" \
    -DBUILD_TESTS=OFF -DBUILD_CUDA_PTX_ONLY=OFF \
    "-DLFS_VCPKG_MAX_CONCURRENCY=$jobs" "$@"
cmake --build "$build" --target LichtFeld-Studio --parallel "$jobs"
echo "Built $build/LichtFeld-Studio"
