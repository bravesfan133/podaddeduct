from __future__ import annotations

import uvicorn

from .config import settings


def main() -> None:
    uvicorn.run(
        "podaddeduct.app:app",
        host=settings.host,
        port=settings.port,
        reload=False,
        proxy_headers=True,
        forwarded_allow_ips="127.0.0.1,::1,192.168.0.168",
    )


if __name__ == "__main__":
    main()
