# -*- coding:utf-8 -*-
"""
Centralized configuration — all tunables live here.

Values fall back to environment variables so production deployments
can override them without touching the source code.
"""
import os

# ---------------------------------------------------------------------------
# RTMP streaming
# ---------------------------------------------------------------------------
RTMP_SERVER_IP = os.environ.get("RTMP_SERVER_IP", "127.0.0.1")
RTMP_INPUT_URL = os.environ.get(
    "RTMP_INPUT_URL",
    f"rtmp://{RTMP_SERVER_IP}/live/livestream",
)
RTMP_OUTPUT_URL = os.environ.get(
    "RTMP_OUTPUT_URL",
    f"rtmp://{RTMP_SERVER_IP}/live/stream",
)

# ---------------------------------------------------------------------------
# Socket server
# ---------------------------------------------------------------------------
SOCKET_HOST = os.environ.get("SOCKET_HOST", "127.0.0.1")
SOCKET_PORT = int(os.environ.get("SOCKET_PORT", "10001"))

# A shared secret that clients must send as their first message.
# Set via the SOCKET_AUTH_TOKEN env-var; when empty, auth is disabled
# (suitable for local development only).
SOCKET_AUTH_TOKEN = os.environ.get("SOCKET_AUTH_TOKEN", "")
