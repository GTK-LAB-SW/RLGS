"""Prepare the official Tanks and Temples and Deep Blending scenes."""

import hashlib
import shutil
import stat
import struct
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath


ARCHIVE_NAME = "tandt_db.zip"
ARCHIVE_URL = (
    "https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/"
    + ARCHIVE_NAME
)
ARCHIVE_SIZE = 682628995
ARCHIVE_SHA256 = "816e62f22a161abbfe841d2a6b10cdf036e297c9fa289b3bfeee9c6ec526d7e1"

COLMAP_FILES = ("cameras.bin", "images.bin", "points3D.bin")
PLY_NAME = "points3D.ply"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
DATA_CACHE = ".rlgs-lichtfeld-data"

# Camera names and sparse model files from the four reference datasets.
# File digests follow COLMAP_FILES above, then the initialization PLY.
SCENES = {
    "train": (
        301,
        "bf58e9404c0d68d26a1536710875d5706e212c2b2efe736b8806970648fd5501",
        (
            "25d6f6bc51d126c680a5f5598bae17722d9b29030eb0b9b0b242406f508b9cc0",
            "14e48a5bd9afc87ce7f46fbf093852a4ff2185b4b24d79bdcd3ad58db7a101e0",
            "e54fc1d534ed7cc248442dbb567de1094ecca5c28c61a8c96986cc95766d706f",
            "e470d2486b52265b5f77d90a226c4daa3f87e3ee5312173773597ad72b6b6b37",
        ),
    ),
    "truck": (
        251,
        "8759fd0e730723e320719f4e2668f11dd64c790ba2fd9fb8a76311047c7d8a0e",
        (
            "f183f5e1a0ddbca7bb4e1e12c74ee2939069ea69929710a5af0692d3f53e3ac5",
            "437cdb07de6e45ecb4bdf986f7faa0017148879437b66497145ecdb7ec31403e",
            "6ac9db28d60a3edd5e14c34e972ad2f4486f2925b0964f19c3ddb4d4cbf2069b",
            "3c6194b82d1459541477b5fdd887fe5ccaf5af57426116c77172f72a814093fe",
        ),
    ),
    "playroom": (
        225,
        "8df32c69acdd3379fee7a2b1f6273ee53259cfa85f78aeb9d280d8a5341fb1b7",
        (
            "b843e26f1ca05b613caae77e760678f7d3618a46a43a276822f480a41c0f3712",
            "4027a0b4f3719cd6a2c92033d4bb3a9d1132eb3884bccac89d4f5b89b28b6eeb",
            "8f24efddee1beb3f89796b10990a77389ad919aa14e2484c098a033bef02cbe3",
            "f7dd1cf693968c10d0423d0182b2e0386e76d2eb836b0e3875878ce55c19ec1d",
        ),
    ),
    "drjohnson": (
        263,
        "8045278cefef2b3d0ceb815894d45cb831264bead6796ccef3781103675e76f8",
        (
            "23bbdd44ed6eb004bfdfa3cfa17c01b8ba9abe0edf22fcbbef183b7c03aecf5a",
            "17174cd0bb2ddfa322f3a415c6c6de3c820e9ce796097233c92badfc0b3a2b01",
            "9b8ecf96dc829f6a337dae0680ed9d42cb22ed056a44102b857605ba1cad667b",
            "e2853096509f1e3629d5682bb4bc39b2d892d6fa7de733d1605286b0e8a4f5ba",
        ),
    ),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_scene(path, scene):
    """Check the official scene and return whether its initialization PLY exists."""
    image_dir = path / "images"
    if not image_dir.is_dir():
        raise RuntimeError(f"Missing scene image directory: {image_dir}")
    count, names_sha256, file_hashes = SCENES[scene]
    names = sorted(entry.name for entry in image_dir.iterdir()
                   if entry.is_file() and entry.suffix.lower() in IMAGE_EXTENSIONS)
    digest = hashlib.sha256("".join(f"{name}\n" for name in names).encode()).hexdigest()
    if len(names) != count or digest != names_sha256:
        raise RuntimeError(f"Unexpected image set for {scene}: {image_dir} (expected {count} original images)")

    sparse = path / "sparse" / "0"
    has_ply = (sparse / PLY_NAME).exists() or (sparse / PLY_NAME).is_symlink()
    files = COLMAP_FILES + (PLY_NAME,) if has_ply else COLMAP_FILES
    for name, expected in zip(files, file_hashes):
        model_file = sparse / name
        if not model_file.is_file() or sha256(model_file) != expected:
            raise RuntimeError(f"Missing or unexpected COLMAP file: {model_file}")
    return has_ply


def make_reference_ply(sparse):
    """Write the same binary PLY produced by the original 3DGS COLMAP loader."""
    count_field = struct.Struct("<Q")
    colmap_point = struct.Struct("<QdddBBBdQ")
    ply_vertex = struct.Struct("<ffffffBBB")
    binary = sparse / "points3D.bin"
    with binary.open("rb") as source, (sparse / PLY_NAME).open("xb") as target:
        count, = count_field.unpack(source.read(count_field.size))
        header = f"ply\nformat binary_little_endian 1.0\nelement vertex {count}\n"
        header += "".join(f"property float {name}\n" for name in ("x", "y", "z", "nx", "ny", "nz"))
        header += "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        target.write(header.encode("ascii"))
        for _ in range(count):
            _, x, y, z, red, green, blue, _, track_length = colmap_point.unpack(source.read(colmap_point.size))
            target.write(ply_vertex.pack(x, y, z, 0, 0, 0, red, green, blue))
            source.seek(track_length * 8, 1)  # Each track entry contains two 32-bit indices.
        if source.tell() != binary.stat().st_size:
            raise RuntimeError(f"Invalid COLMAP track data: {binary}")


def verify_archive(path):
    if not path.is_file() or path.stat().st_size != ARCHIVE_SIZE or sha256(path) != ARCHIVE_SHA256:
        raise RuntimeError(f"Expected the official {ARCHIVE_NAME} archive with SHA-256 {ARCHIVE_SHA256}: {path}")


def obtain_archive(cache, archive):
    path = archive if archive is not None else cache / ARCHIVE_NAME
    if archive is not None or path.exists() or path.is_symlink():
        verify_archive(path)
        return path

    print(f"Downloading the official dataset archive to {path}", flush=True)
    with tempfile.TemporaryDirectory(prefix="download-", dir=cache) as temporary:
        downloaded = Path(temporary) / ARCHIVE_NAME
        with urllib.request.urlopen(ARCHIVE_URL, timeout=60) as response, downloaded.open("xb") as file:
            shutil.copyfileobj(response, file, length=1024 * 1024)
        verify_archive(downloaded)
        downloaded.rename(path)
    return path


def archive_members(bundle, scenes):
    prefixes = {}
    members = {scene: {} for scene in scenes}
    for member in bundle.infolist():
        path = PurePosixPath(member.filename)
        if path.is_absolute() or ".." in path.parts or "\\" in member.filename:
            raise RuntimeError(f"Unsafe dataset archive path: {member.filename}")
        if stat.S_ISLNK(member.external_attr >> 16):
            raise RuntimeError(f"Unexpected dataset archive symlink: {member.filename}")
        if member.is_dir():
            continue

        parts = path.parts
        if len(parts) >= 3 and parts[-2] == "images" and path.suffix.lower() in IMAGE_EXTENSIONS:
            scene_index = len(parts) - 3
        elif (len(parts) >= 4 and parts[-3:-1] == ("sparse", "0")
              and path.name in (*COLMAP_FILES, PLY_NAME)):
            scene_index = len(parts) - 4
        else:
            continue

        scene = parts[scene_index].lower()
        if scene not in members:
            continue
        prefix = parts[:scene_index + 1]
        relative = parts[scene_index + 1:]
        if prefixes.setdefault(scene, prefix) != prefix or relative in members[scene]:
            raise RuntimeError(f"Ambiguous dataset entries for {scene}: {member.filename}")
        members[scene][relative] = member

    return members


def prepare_missing(cache, data_root, scenes, archive):
    with (zipfile.ZipFile(obtain_archive(cache, archive)) as bundle,
          tempfile.TemporaryDirectory(prefix="extract-", dir=data_root) as temporary):
        stage = Path(temporary)
        members = archive_members(bundle, scenes)
        needed = sum(member.file_size for files in members.values() for member in files.values())
        if shutil.disk_usage(stage).free <= needed + 64 * 1024**2:
            raise RuntimeError(f"Insufficient free disk space to extract requested scenes into {data_root}")
        for scene, files in members.items():
            if not files:
                raise RuntimeError(f"The official archive is missing scene {scene}")
            root = stage / scene
            for relative, member in files.items():
                path = root.joinpath(*relative)
                path.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(member) as source, path.open("xb") as target:
                    shutil.copyfileobj(source, target)
            if not verify_scene(root, scene):
                make_reference_ply(root / "sparse" / "0")
                verify_scene(root, scene)
        for scene in scenes:
            target = data_root / scene
            if target.exists() or target.is_symlink():
                raise RuntimeError(f"Scene appeared during extraction; existing files were kept: {target}")
            (stage / scene).rename(target)
            print(f"Prepared dataset: {target}", flush=True)


def find_scene(data_root, scene):
    for parent in (data_root, data_root / "tandt", data_root / "db"):
        candidate = parent / scene
        if candidate.exists() or candidate.is_symlink():
            return candidate.resolve()
    return None


def prepared_view(cache, scene, source):
    """Place a generated PLY alongside links so the original dataset stays intact."""
    target = cache / scene
    if target.exists() or target.is_symlink():
        if target.is_symlink() or not verify_scene(target, scene):
            raise RuntimeError(f"Invalid prepared scene cache: {target}")
        if (target / "images").resolve() != (source / "images").resolve():
            raise RuntimeError(f"Prepared cache points to a different dataset: {target}")
        return target

    with tempfile.TemporaryDirectory(prefix=f"prepare-{scene}-", dir=cache) as temporary:
        path = Path(temporary) / scene
        sparse = path / "sparse" / "0"
        sparse.mkdir(parents=True)
        (path / "images").symlink_to(source / "images", target_is_directory=True)
        for name in COLMAP_FILES:
            (sparse / name).symlink_to(source / "sparse" / "0" / name)
        make_reference_ply(sparse)
        verify_scene(path, scene)
        path.rename(target)
    return target


def prepare_scenes(data_root, scenes, archive=None):
    """Return resolved scene paths, downloading official data only for missing scenes."""
    import fcntl

    data_root = Path(data_root).expanduser().resolve()
    archive = Path(archive).expanduser().resolve() if archive is not None else None
    scenes = tuple(dict.fromkeys(scene.lower() for scene in scenes))
    unknown = set(scenes).difference(SCENES)
    if unknown:
        raise ValueError(f"Unknown LichtFeld scenes: {', '.join(sorted(unknown))}")
    locations = {scene: find_scene(data_root, scene) for scene in scenes}
    ready = {scene: path for scene, path in locations.items() if path is not None and verify_scene(path, scene)}
    if len(ready) == len(scenes):
        return ready

    cache = data_root / DATA_CACHE
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        missing = []
        for scene in scenes:
            if scene in ready:
                continue
            path = find_scene(data_root, scene)
            if path is None:
                missing.append(scene)
            else:
                ready[scene] = path if verify_scene(path, scene) else prepared_view(cache, scene, path)
        if missing:
            prepare_missing(cache, data_root, missing, archive)
            ready.update((scene, data_root / scene) for scene in missing)
    return {scene: ready[scene].resolve() for scene in scenes}
