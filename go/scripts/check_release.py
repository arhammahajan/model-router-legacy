"""Extract one host archive and verify its actual CLI using only dummy config."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import tempfile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="archive for this host OS/architecture")
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="model-router-release-smoke-") as directory:
        home = Path(directory)
        with tarfile.open(args.archive, "r:gz") as packed:
            members = packed.getmembers()
            prefixes = {PurePosixPath(item.name).parts[0] for item in members}
            if len(prefixes) != 1 or len(members) != 3:
                raise ValueError("expected exactly three files under one archive directory")
            prefix = next(iter(prefixes))
            allowed = {"model-router-go", "config.example.toml", "README.md"}
            found = set()
            for item in members:
                path = PurePosixPath(item.name)
                if (not item.isfile() or path.is_absolute() or len(path.parts) != 2
                        or path.parts[0] != prefix or path.parts[1] not in allowed
                        or path.parts[1] in found or item.size > 128 * 1024 * 1024):
                    raise ValueError("unexpected archive entry")
                found.add(path.parts[1])
                stream = packed.extractfile(item)
                if stream is None:
                    raise ValueError("missing archive file")
                dest = home / path.parts[1]
                dest.write_bytes(stream.read())
                dest.chmod(0o700 if dest.name == "model-router-go" else 0o600)
        binary = str(home / "model-router-go")
        config = str(home / "config.example.toml")
        # No inherited API keys, dotenv, provider proxies, credential paths or cache.
        env = {"HOME": str(home), "XDG_CONFIG_HOME": str(home),
               "XDG_CACHE_HOME": str(home), "PATH": os.defpath}

        def invoke(flags: list[str], code: int) -> str:
            result = subprocess.run([binary, *flags], cwd=home, env=env,
                                    text=True, capture_output=True, timeout=10)
            if result.returncode != code:
                raise AssertionError(f"CLI {flags}: exit {result.returncode}, expected {code}")
            return result.stdout.strip()

        if invoke(["--version"], 0) != f"model-router-go {args.version}":
            raise AssertionError("archive executable has the wrong version")
        valid = invoke(["--config", config, "--validate-config", "--offline"], 0)
        if json.loads(valid) != {"status": "valid", "network_checked": False}:
            raise AssertionError("offline validation contract changed")
        offline = invoke(["--config", config, "--check", "--offline"], 4)
        if json.loads(offline) != {"status": "indeterminate", "network_checked": False,
                                  "reason": "offline_readiness_requires_discovery"}:
            raise AssertionError("offline readiness contract changed")
        print(f"archive executable, version, sample config and offline CLI: OK ({args.version})")


if __name__ == "__main__":
    main()
