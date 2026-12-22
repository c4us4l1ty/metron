"""Run the Metron API with uvicorn: ``python -m metron_api`` or ``metron-api``."""

from __future__ import annotations

import os


def main() -> None:
    import uvicorn

    host = os.environ.get("METRON_HOST", "0.0.0.0")
    port = int(os.environ.get("METRON_PORT", "8000"))
    uvicorn.run("metron_api.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
