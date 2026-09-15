"""Check, install, or export selected paper artifacts against a committed manifest."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import os
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'config/pdac_bundle.json'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path=MANIFEST):
    manifest = json.loads(Path(path).read_text())
    if manifest.get('schema_version') != 1 or not manifest.get('files'):
        raise ValueError('Unsupported or empty PDAC bundle manifest')
    for name, item in manifest['files'].items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or '..' in relative.parts or '\\' in name or str(relative) != name:
            raise ValueError(f'Unsafe bundle path: {name}')
        if item['size'] < 0 or len(item['sha256']) != 64 or any(c not in '0123456789abcdef' for c in item['sha256']) or item['profile'] not in {'inputs', 'posteriors', 'reports'}:
            raise ValueError(f'Invalid bundle record: {name}')
    return manifest


def selected_files(manifest, profile):
    if profile == 'all':
        return manifest['files']
    files = {name: item for name, item in manifest['files'].items() if item['profile'] == profile}
    if not files:
        raise ValueError(f'Unknown or empty bundle profile: {profile}')
    return files


def located(root, name):
    root = Path(root).resolve()
    path = root / name
    if not path.resolve().is_relative_to(root):
        raise ValueError(f'Bundle path escapes its root: {name}')
    return path


def verify_file(name, root=ROOT, manifest=None):
    manifest = load_manifest() if manifest is None else manifest
    item = manifest['files'][name]
    path = located(root, name)
    if not path.is_file() or path.stat().st_size != item['size'] or sha256(path) != item['sha256']:
        raise ValueError(f'Missing or changed PDAC bundle file: {name}')
    return path


def verify(root=ROOT, profile='inputs', manifest=None):
    manifest = load_manifest() if manifest is None else manifest
    for name in selected_files(manifest, profile):
        verify_file(name, root, manifest)
    return manifest


def install(bundle, destination=ROOT, profile='all', manifest=None):
    manifest = load_manifest() if manifest is None else manifest
    bundle = Path(bundle)
    if json.loads((bundle / 'manifest.json').read_text()) != manifest:
        raise ValueError('Bundle manifest differs from the checked-in release selection')
    verify(bundle, profile, manifest)
    missing = []
    # Validate every conflict before writing any files.
    for name in selected_files(manifest, profile):
        target = located(destination, name)
        if target.exists():
            verify_file(name, destination, manifest)
        else:
            missing.append((name, target))
    for name, target in missing:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix='.bundle-', dir=target.parent)
        try:
            with os.fdopen(fd, 'wb') as output, (bundle / name).open('rb') as source:
                shutil.copyfileobj(source, output, 1024 * 1024)
            if sha256(temporary) != manifest['files'][name]['sha256']:
                raise ValueError(f'Bundle source changed during copying: {name}')
            # Atomic, and refuses to overwrite a file created since preflight.
            os.link(temporary, target)
        finally:
            Path(temporary).unlink(missing_ok=True)
    return len(missing)


def export(root, output, manifest=None):
    """Copy only selected release files; publish the manifest after verification."""
    manifest = load_manifest() if manifest is None else manifest
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    # Source checkouts may hold symlinks to shared immutable artifacts. Export
    # their verified bytes; the resulting bundle contains ordinary files only.
    for name, item in manifest['files'].items():
        located(output, name)  # Reject escaping destinations before reading sources.
        source = Path(root) / name
        if not source.is_file() or source.stat().st_size != item['size'] or sha256(source) != item['sha256']:
            raise ValueError(f'Missing or changed selected artifact: {name}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.release-', dir=output.parent) as folder:
        staging = Path(folder) / 'payload'
        staging.mkdir()
        for name in manifest['files']:
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(root) / name, target)
        verify(staging, 'all', manifest)
        (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
        staging.rename(output)
    return len(manifest['files'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'install', 'export'])
    parser.add_argument('bundle', type=Path, nargs='?')
    parser.add_argument('--profile', choices=['inputs', 'posteriors', 'reports', 'all'], default='inputs')
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--manifest', type=Path, default=MANIFEST, help='Checked-in release selection')
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    if args.action == 'export':
        if args.bundle is None:
            parser.error('export requires a new output directory')
        count = export(args.root, args.bundle, manifest)
        print(f'Exported {count} verified files to {args.bundle}')
        return
    if args.action == 'install':
        if args.bundle is None:
            parser.error('install requires a bundle directory')
        count = install(args.bundle, args.root, args.profile, manifest)
        print(f'Installed {count} missing artifact files; existing matching files retained')
    else:
        manifest = verify(args.root, args.profile, manifest)
        print(f"Verified {len(selected_files(manifest, args.profile))} {args.profile} artifact files ({manifest['release']})")


if __name__ == '__main__':
    main()
