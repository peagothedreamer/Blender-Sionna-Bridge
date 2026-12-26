# SPDX-License-Identifier: GPL-3.0-or-later
"""Content-checked geometry reuse between SSH jobs. Standard library only."""
import hashlib
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile


def files(root):
    meshes = root / 'meshes'
    scene = root / 'scene.xml'
    if root.is_symlink() or meshes.is_symlink() or scene.is_symlink() or not scene.is_file():
        raise ValueError('Expected a regular Bridge scene')
    parts = sorted(meshes.iterdir(), key=lambda f: f.name)
    if not parts or any(p.is_symlink() or not p.is_file() or
                        not re.fullmatch(r'[A-Za-z0-9_.-]+\.ply', p.name) for p in parts):
        raise ValueError('Expected regular PLY files in meshes/')
    return [scene, *parts]


def fingerprint(root):
    digest = hashlib.sha256()
    size = 0
    for p in files(root):
        digest.update(p.name.encode('ascii') + b'\0')
        with p.open('rb') as f:
            item = hashlib.sha256()
            for block in iter(lambda: f.read(1024 * 1024), b''):
                item.update(block)
                size += len(block)
        digest.update(item.digest())
    return digest.hexdigest(), size


def prepare(base, ident, key):
    """Create a new job. Validate independent copies before treating the lookup as a hit."""
    jobs = base / 'jobs'
    dest = jobs / ident
    dest.mkdir(parents=True, mode=0o700)
    index = base / 'geometry_cache' / key
    try:
        if index.parent.is_symlink() or index.is_symlink() or not index.is_file():
            return False
        with index.open('rb') as f:
            source = f.read(33)
        if not re.fullmatch(b'[0-9a-f]{32}', source):
            return False
        src = jobs / source.decode('ascii')
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            stage = Path(tmp)
            (stage/'meshes').mkdir()
            for p in files(src):
                shutil.copyfile(p, stage/p.relative_to(src))
            if fingerprint(stage)[0] != key:
                return False
            (stage/'scene.xml').replace(dest/'scene.xml')
            (stage/'meshes').replace(dest/'meshes')
        return True
    except (OSError, ValueError):
        # A removed or incomplete source is a cache miss, never a valid reference.
        return False


def publish(base, ident, key):
    """Only index a verified upload. The index stores a UUID, not a second mesh."""
    if fingerprint(base/'jobs'/ident)[0] != key:
        raise ValueError('Uploaded Bridge geometry checksum mismatch')
    directory = base/'geometry_cache'
    try:
        if directory.is_symlink():
            raise ValueError('Invalid geometry cache directory')
        directory.mkdir(exist_ok=True, mode=0o700)
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            marker = Path(tmp)/'source'
            marker.write_bytes(ident.encode('ascii'))
            os.replace(marker, directory/key)
    except (OSError, ValueError) as exc:
        print(f'Geometry index unavailable: {exc}', file=sys.stderr)


if __name__ == '__main__':
    mode, job, key = sys.argv[1:]
    if not re.fullmatch('[0-9a-f]{32}', job) or not re.fullmatch('[0-9a-f]{64}', key):
        raise ValueError('Invalid transfer key')
    if mode == 'lookup':
        print('hit' if prepare(Path.cwd(), job, key) else 'miss')
    elif mode == 'publish':
        publish(Path.cwd(), job, key)
    else:
        raise ValueError('Invalid geometry cache operation')
