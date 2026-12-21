"""Delete the Core AI compile-cache entries of packages in a build dir: python drop_cache.py BUILD_DIR GLOB
(e.g. 'chunk_*.aimodel'). Frees disk before compiling another build; the packages recompile on their next load."""
import shutil
import sys
from pathlib import Path

cache = Path.home() / "Library/Caches/coreai-cache"
n = 0
for p in sorted(Path(sys.argv[1]).glob(sys.argv[2])):
    h = (p / "main.hash").read_bytes().hex()
    assert len(h) == 64, p
    for d in cache.glob(f"*/python/{h}"):
        shutil.rmtree(d)
        n += 1
print(f"dropped {n} cache entries for {sys.argv[1]}/{sys.argv[2]}")
