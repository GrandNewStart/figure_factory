import argparse
import logging
import os

import uvicorn

ap = argparse.ArgumentParser(description="figure_factory review console")
ap.add_argument("--host", default=os.environ.get("FF_WEB_HOST", "127.0.0.1"))
ap.add_argument("--port", type=int, default=int(os.environ.get("FF_WEB_PORT", "8765")))
a = ap.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
print(f"figure_factory review console: http://{a.host}:{a.port}")
uvicorn.run("ff.web.server:app", host=a.host, port=a.port, log_level="warning")
