#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
upstream_url=https://github.com/MrNeRF/LichtFeld-Studio.git
upstream_commit=02822861a74f4c2dc18b56bb8d894305c8e73cce
vcpkg_url=https://github.com/microsoft/vcpkg.git
vcpkg_commit=9eec002df1cd109f8f104cd966a763daf9751489
patch="$root/patches/finalv8_fast.patch"
work_dir="$root/.work"
variant=both
cuda_arch=native
jobs=4
upstream_source=
dry_run=0

usage() {
    cat <<'EOF'
Usage: bash setup.sh [--work-dir DIR] [--variant original|rlgs|both]
                     [--cuda-arch native|SM] [--jobs N]
                     [--upstream-source DIR] [--dry-run]

Build the pinned LichtFeld Studio baseline and/or the paper's RLGS variant.
Default: both variants, native GPU architecture, four build jobs.
A numeric SM (for example, 89) requests upstream's PTX-only build.
--upstream-source seeds the pinned Git checkout from a local repository.
CC, CXX, CUDACXX, VCPKG_ROOT and LFS_VCPKG_INSTALLED_DIR are optional overrides.
EOF
}

die() {
    printf 'setup: %s\n' "$*" >&2
    exit 1
}

while (( $# )); do
    case "$1" in
        --work-dir|--variant|--cuda-arch|--jobs|--upstream-source)
            (( $# >= 2 )) && [[ -n "$2" && "$2" != --* ]] || die "$1 requires a value"
            case "$1" in
                --work-dir) work_dir=$2 ;;
                --variant) variant=$2 ;;
                --cuda-arch) cuda_arch=$2 ;;
                --jobs) jobs=$2 ;;
                --upstream-source) upstream_source=$2 ;;
            esac
            shift 2
            ;;
        --dry-run) dry_run=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unrecognized argument $1" ;;
    esac
done

case "$variant" in
    original|rlgs) variants=("$variant") ;;
    both) variants=(original rlgs) ;;
    *) die "--variant must be original, rlgs, or both" ;;
esac
[[ "$cuda_arch" == native || "$cuda_arch" =~ ^[1-9][0-9]+$ ]] ||
    die "--cuda-arch must be native or a numeric SM"
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || die "--jobs must be a positive integer"

work_dir="$(realpath -m -- "$work_dir")"
source_remote=$upstream_url
if [[ -n "$upstream_source" ]]; then
    upstream_source="$(realpath -m -- "$upstream_source")"
    source_remote=$upstream_source
fi

managed_vcpkg=0
if [[ -z "${VCPKG_ROOT:-}" ]]; then
    managed_vcpkg=1
    VCPKG_ROOT="$work_dir/vcpkg"
else
    VCPKG_ROOT="$(realpath -m -- "$VCPKG_ROOT")"
fi
export VCPKG_ROOT

configure_options=(-DBUILD_TESTS=OFF "-DLFS_VCPKG_MAX_CONCURRENCY=$jobs")
if [[ "$cuda_arch" == native ]]; then
    configure_options+=(-DBUILD_CUDA_PTX_ONLY=OFF)
else
    configure_options+=(-DBUILD_CUDA_PTX_ONLY=ON "-DBUILD_CUDA_MIN_SM=$cuda_arch")
fi
if [[ -n "${LFS_VCPKG_INSTALLED_DIR:-}" ]]; then
    configure_options+=("-DVCPKG_INSTALLED_DIR=$(realpath -m -- "$LFS_VCPKG_INSTALLED_DIR")")
fi

print_command() {
    printf '  '
    printf '%q ' "$@"
    printf '\n'
}

if (( dry_run )); then
    printf 'LichtFeld Studio commit %s\n' "$upstream_commit"
    if (( managed_vcpkg )); then
        printf 'Bootstrap vcpkg at %s (commit %s)\n' "$VCPKG_ROOT" "$vcpkg_commit"
    else
        printf 'Use vcpkg at %s\n' "$VCPKG_ROOT"
    fi
    for mode in "${variants[@]}"; do
        source="$work_dir/$mode"
        build="$source/build-linux-release"
        printf '\nPrepare %s checkout at %s from %s\n' "$mode" "$source" "$source_remote"
        if [[ "$mode" == rlgs ]]; then
            print_command git -C "$source" apply --index --whitespace=nowarn "$patch"
        fi
        print_command git -C "$source" submodule update --init --recursive
        print_command cmake --preset linux-release -S "$source" -B "$build" "${configure_options[@]}"
        print_command cmake --build "$build" --target LichtFeld-Studio --parallel "$jobs"
    done
    exit 0
fi

[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] ||
    die "building this recipe requires Linux x86_64"
for dependency in git cmake ninja flock; do
    command -v "$dependency" >/dev/null || die "$dependency is required"
done
if [[ "$variant" != original && ! -f "$patch" ]]; then
    die "missing paper patch: $patch"
fi
if [[ -n "$upstream_source" ]]; then
    git -C "$upstream_source" cat-file -e "$upstream_commit^{commit}" ||
        die "--upstream-source does not contain $upstream_commit"
fi
if [[ -z "${CC:-}" && -z "${CXX:-}" ]] &&
   command -v gcc-14 >/dev/null && command -v g++-14 >/dev/null; then
    export CC=gcc-14 CXX=g++-14
fi

mkdir -p -- "$work_dir"
exec 9>"$work_dir/.setup.lock"
flock -n 9 || die "another setup is running in $work_dir"

scratch=
cleanup() {
    if [[ -n "$scratch" && "$scratch" == "$work_dir"/.setup-* ]]; then
        rm -rf -- "$scratch"
    fi
}
trap cleanup EXIT

install_checkout() {
    local destination=$1
    mv -T -n -- "$scratch" "$destination"
    [[ ! -e "$scratch" ]] || die "destination appeared during setup: $destination"
    scratch=
}

if (( managed_vcpkg )); then
    if [[ ! -e "$VCPKG_ROOT" && ! -L "$VCPKG_ROOT" ]]; then
        scratch="$(mktemp -d "$work_dir/.setup-vcpkg.XXXXXX")"
        # Manifest overrides may refer to trees from older commits.
        git clone --no-checkout "$vcpkg_url" "$scratch"
        git -C "$scratch" checkout --detach "$vcpkg_commit"
        install_checkout "$VCPKG_ROOT"
    fi
    [[ ! -L "$VCPKG_ROOT" && -d "$VCPKG_ROOT/.git" ]] ||
        die "managed vcpkg path already exists and is not a checkout: $VCPKG_ROOT"
    [[ "$(git -C "$VCPKG_ROOT" rev-parse HEAD)" == "$vcpkg_commit" ]] ||
        die "managed vcpkg is not at $vcpkg_commit; pass VCPKG_ROOT to use a different checkout"
    git -C "$VCPKG_ROOT" diff --quiet HEAD -- ||
        die "managed vcpkg has tracked changes: $VCPKG_ROOT"
    if [[ ! -x "$VCPKG_ROOT/vcpkg" ]]; then
        "$VCPKG_ROOT/bootstrap-vcpkg.sh" -disableMetrics
    fi
fi
[[ -x "$VCPKG_ROOT/vcpkg" && -f "$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" ]] ||
    die "VCPKG_ROOT must point to a bootstrapped vcpkg checkout"

check_checkout() {
    local source=$1 mode=$2 expected_tree
    [[ ! -L "$source" && -d "$source/.git" ]] ||
        die "$source already exists and is not a setup checkout"
    [[ "$(git -C "$source" rev-parse HEAD)" == "$upstream_commit" ]] ||
        die "$source is not at $upstream_commit; use a different --work-dir"
    git -C "$source" diff --quiet --ignore-submodules=none -- ||
        die "$source has local changes; use a different --work-dir"
    [[ -z "$(git -C "$source" ls-files --others --exclude-standard)" ]] ||
        die "$source has untracked files; use a different --work-dir"
    if [[ "$mode" == rlgs ]]; then
        scratch="$(mktemp -d "$work_dir/.setup-index.XXXXXX")"
        expected_tree="$(
            export GIT_INDEX_FILE="$scratch/index"
            git -C "$source" read-tree HEAD &&
                git -C "$source" apply --cached --whitespace=nowarn "$patch" &&
                git -C "$source" write-tree
        )"
        cleanup
        scratch=
    else
        expected_tree="$(git -C "$source" rev-parse 'HEAD^{tree}')"
    fi
    [[ "$(git -C "$source" write-tree)" == "$expected_tree" ]] ||
        die "$source has staged changes outside the pinned recipe; use a different --work-dir"
}

init_submodules() {
    local source=$1 reference="${upstream_source:+$upstream_source/external/libvterm}"
    if [[ -n "$reference" && ( -d "$reference/.git" || -f "$reference/.git" ) ]]; then
        git -C "$source" -c protocol.file.allow=always \
            -c "submodule.external/libvterm.url=$reference" submodule update --init --recursive
    else
        git -C "$source" submodule update --init --recursive
    fi
}

for mode in "${variants[@]}"; do
    source="$work_dir/$mode"
    if [[ ! -e "$source" && ! -L "$source" ]]; then
        scratch="$(mktemp -d "$work_dir/.setup-$mode.XXXXXX")"
        git -C "$scratch" init
        git -C "$scratch" config core.autocrlf false
        git -C "$scratch" remote add origin "$upstream_url"
        git -C "$scratch" fetch --no-tags --depth=1 "$source_remote" "$upstream_commit"
        git -C "$scratch" checkout --detach FETCH_HEAD
        if [[ "$mode" == rlgs ]]; then
            git -C "$scratch" apply --index --whitespace=nowarn "$patch"
        fi
        install_checkout "$source"
    fi
    check_checkout "$source" "$mode"
    init_submodules "$source"
    build="$source/build-linux-release"
    cmake --preset linux-release -S "$source" -B "$build" "${configure_options[@]}"
    cmake --build "$build" --target LichtFeld-Studio --parallel "$jobs"
    [[ -x "$build/LichtFeld-Studio" ]] || die "build did not produce $build/LichtFeld-Studio"
    printf 'Built %s\n' "$build/LichtFeld-Studio"
done
