"""Start or reuse the local adapter without displaying the local credential."""

import json
import os
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from dotenv import dotenv_values

from codex_bridge import ROOT, RUNTIME


def ensure_bridge():
    settings = dotenv_values(ROOT / ".env")
    url = settings.get("OPENAI_BASE_URL", "").rstrip("/")
    if url != "http://127.0.0.1:8766/v1":
        raise RuntimeError("This launcher requires OPENAI_BASE_URL=http://127.0.0.1:8766/v1.")
    request = Request(url + "/models", headers={"Authorization": "Bearer " + (settings.get("OPENAI_API_KEY") or "")})

    def ready():
        try:
            with urlopen(request, timeout=2) as response:
                return any(m.get("id") == "workshop-local" for m in json.load(response).get("data", []))
        except URLError:
            return False

    if ready():
        print("Local Codex adapter is running.")
        return
    runtime = RUNTIME
    runtime.mkdir(parents=True, exist_ok=True, mode=0o700)
    log_path = runtime / "server.log"
    fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a") as log:
        proc = subprocess.Popen([sys.executable, "-m", "codex_bridge.server"], cwd=ROOT,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                start_new_session=True)
    for _ in range(40):
        if ready():
            (runtime / "server.pid").write_text(str(proc.pid))
            print("Local Codex adapter started; authentication uses ChatGPT.")
            return
        if proc.poll() is not None:
            break
        time.sleep(0.25)
    if proc.poll() is None:
        proc.terminate()
    raise RuntimeError(f"Adapter did not start. See {log_path}.")


if __name__ == "__main__":
    ensure_bridge()
