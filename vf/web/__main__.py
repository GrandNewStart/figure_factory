import argparse
import logging

import uvicorn

ap = argparse.ArgumentParser(description="Vision Factory review UI")
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8765)
a = ap.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
print(f"Vision Factory review UI: http://{a.host}:{a.port}")
uvicorn.run("vf.web.server:app", host=a.host, port=a.port, log_level="warning")
