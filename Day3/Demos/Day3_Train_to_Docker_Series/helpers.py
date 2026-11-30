"""Two small helpers so the notebooks can drive Docker from Python."""
import subprocess
import time

import requests


def docker(command):
    """Run `docker <command>`, show the command and its output."""
    print("> docker", command)
    result = subprocess.run(["docker", *command.split()], capture_output=True, text=True)
    output = (result.stdout + result.stderr).strip()
    if "No such container" in output:   # `rm --force` on the first run: nothing to remove, that's fine
        output = ""
    if output:
        print(output[-1500:])
    if result.returncode != 0:
        raise RuntimeError("Docker command failed. Is Docker Desktop running?")


def wait_until_ready(url, timeout=60):
    """Ask GET /health every second until the API inside the container answers."""
    start = time.time()
    while time.time() - start < timeout:
        try:
            if requests.get(f"{url}/health", timeout=2).ok:
                print(f"Model API is ready at {url}   (open {url}/docs to try it in a browser)")
                return
        except requests.ConnectionError:
            pass
        time.sleep(1)
    raise RuntimeError("The API did not start. Look at the logs: docker logs <container-name>")
