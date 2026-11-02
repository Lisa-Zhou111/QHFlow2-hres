import json,time
from pathlib import Path

def atomic_json(path,data):
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)

def wait_file(path,seconds=1800):
    path=Path(path);start=time.monotonic()
    while not path.exists():
        if time.monotonic()-start>seconds:raise TimeoutError(str(path))
        time.sleep(2)
    return path
