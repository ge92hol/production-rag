"""Refuse to route unless the model named in litellm_config.yaml is in the live OMP catalog.

Reads OMP_GATEWAY_URL and OMP_GATEWAY_TOKEN from the environment; prints only model IDs.
"""
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

import yaml

PREFIX = "litellm_proxy/"


def configured_models():
    config = yaml.safe_load((Path(__file__).with_name("litellm_config.yaml")).read_text())
    models = [entry["litellm_params"]["model"] for entry in config["model_list"]]
    if not models or not all(m.startswith(PREFIX) for m in models):
        sys.exit(f"Gateway preflight: every model must be {PREFIX}<OMP catalog ID>")
    return [m[len(PREFIX):] for m in models]


def omp_catalog():
    url = os.environ["OMP_GATEWAY_URL"].rstrip("/") + "/models"
    request = urllib.request.Request(
        url, headers={"Authorization": "Bearer " + os.environ["OMP_GATEWAY_TOKEN"]})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=10) as response:
            rows = json.load(response).get("data") or []
    except urllib.error.HTTPError as exc:
        sys.exit(f"Gateway preflight: OMP /models returned HTTP {exc.code}")
    except (OSError, ValueError, AttributeError) as exc:
        sys.exit(f"Gateway preflight: OMP /models unreachable or invalid ({type(exc).__name__})")
    return {row.get("id") for row in rows if isinstance(row, dict)}


def main():
    catalog = omp_catalog()
    missing = [m for m in configured_models() if m not in catalog]
    if missing:
        sys.exit(f"Gateway preflight: not in live OMP catalog: {', '.join(missing)}; routing refused")
    print("OMP catalog confirmed: " + ", ".join(configured_models()))


if __name__ == "__main__":
    main()
