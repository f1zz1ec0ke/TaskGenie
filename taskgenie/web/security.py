"""Access control for the web UI.

Threat model: TaskGenie's agents run shell commands, and the web UI can
steer them (answer the CEO, message or fire agents, start sessions). So:

  - A per-install random token gates everything. The first visit carries
    it in the URL (printed in the terminal / shown as a QR code); the
    server swaps it for an HttpOnly, SameSite=Strict cookie and redirects
    to a token-free URL, so it never sits in history or Referer headers.
  - Only clients on loopback / private networks may connect at all
    (`TASKGENIE_WEB_ALLOWED_NETWORKS`), so a mistaken port-forward doesn't
    expose the UI to the internet.
  - WebSocket handshakes must come from the page's own origin
    (cross-site WebSocket hijacking), and the cookie isn't sent for other
    hosts, so DNS-rebinding pages can't ride it.
  - Agent-generated workspace files are only ever *downloaded* (attachment,
    octet-stream, nosniff, sandbox CSP), never rendered on this origin --
    an HTML deliverable must not be able to run script with our cookie.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import os
import re
import secrets
from collections.abc import Iterable
from pathlib import Path

from taskgenie.config import CONFIG

COOKIE_NAME = "taskgenie_auth"
COOKIE_MAX_AGE = 365 * 24 * 3600


def cookie_name(token: str) -> str:
    """The auth cookie's name for the server using `token`.

    Cookies aren't kept apart by port, so two TaskGenie servers on one host
    (run from different folders, so with different tokens) would keep
    overwriting one shared cookie and signing each other out. A short hash
    of the token keeps them apart and says nothing about the token itself.
    """
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]
    return f"{COOKIE_NAME}_{digest}"


_PRIVATE_NETWORKS = (
    "127.0.0.0/8",
    "10.0.0.0/8",
    "172.16.0.0/12",
    "192.168.0.0/16",
    "100.64.0.0/10",  # CGNAT; Tailscale and some VPNs
    "169.254.0.0/16",
    "::1/128",
    "fc00::/7",
    "fe80::/10",
)

# Letters and digits (any script: sessions named before ids were ASCII-only
# keep working), '.', '_' and '-'. No separators, so never a path.
_SESSION_ID_RE = re.compile(r"^[^\W_][\w.-]{0,200}$")

Network = ipaddress.IPv4Network | ipaddress.IPv6Network


def load_or_create_token(data_dir: str | Path | None = None) -> str:
    """The access token: TASKGENIE_WEB_TOKEN if set, else the one stored in
    <data_dir>/web_token (created with owner-only permissions on first use)
    so bookmarks keep working across restarts."""
    if CONFIG.web_token:
        return CONFIG.web_token
    path = Path(data_dir or CONFIG.data_dir) / "web_token"
    try:
        token = path.read_text(encoding="utf-8").strip()
        if token:
            return token
    except FileNotFoundError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(24)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(token + "\n")
    return token


def token_matches(candidate: str | None, token: str) -> bool:
    if not candidate:
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), token.encode("utf-8"))


def parse_networks(spec: str) -> list[Network]:
    """'private' and/or comma-separated CIDRs -> networks. Raises ValueError
    on a malformed entry."""
    out: list[Network] = []
    for item in (part.strip() for part in spec.split(",")):
        if not item:
            continue
        if item.lower() == "private":
            out.extend(ipaddress.ip_network(n) for n in _PRIVATE_NETWORKS)
        else:
            out.append(ipaddress.ip_network(item, strict=False))
    return out


def address_allowed(remote: str | None, networks: list[Network]) -> bool:
    if not remote:
        return False
    try:
        addr = ipaddress.ip_address(remote.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return any(addr.version == net.version and addr in net for net in networks)


def valid_session_id(session_id: str) -> bool:
    """Session ids become path components; refuse anything that could
    escape the sessions directory."""
    return (
        bool(_SESSION_ID_RE.match(session_id))
        and ".." not in session_id
        and not session_id.endswith((".", " "))
    )


def public_urls() -> list[str]:
    """The addresses in TASKGENIE_PUBLIC_URL, each ending in "/"."""
    urls = (u.strip() for u in CONFIG.public_url.split(","))
    return [u.rstrip("/") + "/" for u in urls if u]


def origin_matches(
    origin: str | None, host: str | None, tls: bool, public: Iterable[str] = ()
) -> bool:
    """True if a WebSocket handshake's Origin is this server's own page: at
    the address it was asked by, or one of `public`. (Without TLS of its own,
    https:// is right too: a proxy in front does the HTTPS -- the page loaded
    behind one and never connected.)"""
    if not origin or not host:
        return False
    ours = [f"https://{host}", *([] if tls else [f"http://{host}"])]
    ours += [url.rstrip("/") for url in public]
    return origin.rstrip("/").lower() in (o.lower() for o in ours)


CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "connect-src 'self' ws: wss:; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'; "
    "form-action 'self'"
)


def csp_connect_src(host: str) -> str:
    """connect-src for a page served as `host`: its own origin and its own
    WebSocket (CSP's 'self' doesn't cover ws:/wss: in every browser)."""
    safe = "".join(c for c in host if c.isalnum() or c in ".:-[]")
    return f"connect-src 'self' ws://{safe} wss://{safe}"


SECURITY_HEADERS = {
    "Content-Security-Policy": CSP,
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin",
}

# For downloads of agent-produced files.
DOWNLOAD_HEADERS = {
    "Content-Security-Policy": "sandbox; default-src 'none'",
    "X-Content-Type-Options": "nosniff",
    # Streamed downloads get their headers before the middleware runs:
    # what /api/ responses get there, they carry themselves.
    "Cache-Control": "no-store",
}
