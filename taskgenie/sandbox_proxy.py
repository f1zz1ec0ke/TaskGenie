"""The egress proxy for sandboxed snippets (TASKGENIE_EXEC_NETWORK=packages).

Runs in its own container (`taskgenie.sandbox`), attached to the internet
and to an internal Docker network that snippet containers sit on: their only
way out. It tunnels HTTPS (`CONNECT host:443`) to hosts on its allowlist --
package indexes and the like -- and nothing else:

- only CONNECT, only port 443 (pip, npm and git over HTTPS all use it);
- only hosts on the allowlist (exact, or a subdomain of an entry);
- only to public addresses: a name that resolves to a private, loopback,
  link-local or otherwise non-global address (your LAN, the host, a VPN
  peer, the model server) is refused, whatever its name.

Standard library only: it runs from a plain python image.

usage: python sandbox_proxy.py --allow pypi.org,files.pythonhosted.org [--port 3128]
"""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import socket
import sys

_MAX_HEADER_BYTES = 16 * 1024
_IDLE_SECONDS = 300.0


def host_allowed(host: str, allow: list[str]) -> bool:
    """`host` is an allowlist entry or a subdomain of one."""
    host = host.lower().rstrip(".")
    return any(host == a or host.endswith("." + a) for a in allow)


def address_allowed(address: str) -> bool:
    """Only public (global) addresses: never the LAN, the host, a VPN's
    shared range, loopback, link-local, multicast or reserved space."""
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(ip.is_global) and not ip.is_multicast


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await asyncio.wait_for(reader.read(65536), _IDLE_SECONDS):
            writer.write(data)
            await writer.drain()
    except (OSError, TimeoutError, asyncio.IncompleteReadError):
        pass
    finally:
        try:
            writer.close()
        except OSError:
            pass


async def _refuse(writer: asyncio.StreamWriter, status: str, why: str) -> None:
    body = why.encode()
    writer.write(
        f"HTTP/1.1 {status}\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
        + body
    )
    try:
        await writer.drain()
    finally:
        writer.close()


class Proxy:
    def __init__(self, allow: list[str]) -> None:
        self.allow = [a.strip().lower().rstrip(".") for a in allow if a.strip()]

    async def handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 30)
        except (
            asyncio.IncompleteReadError,
            asyncio.LimitOverrunError,
            TimeoutError,
            OSError,
        ):
            writer.close()
            return
        line = head.split(b"\r\n", 1)[0].decode("latin-1")
        parts = line.split()
        if len(parts) != 3 or parts[0].upper() != "CONNECT":
            await _refuse(
                writer, "405 Method Not Allowed", "only HTTPS (CONNECT) is allowed"
            )
            return
        host, _, port_text = parts[1].rpartition(":")
        host = host.strip("[]")
        if port_text != "443":
            await _refuse(writer, "403 Forbidden", "only port 443")
            return
        if not host_allowed(host, self.allow):
            print(f"refused {host}: not on the allowlist", flush=True)
            await _refuse(
                writer, "403 Forbidden", f"{host} isn't on the sandbox's allowlist"
            )
            return
        loop = asyncio.get_running_loop()
        try:
            infos = await loop.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        except OSError as e:
            await _refuse(writer, "502 Bad Gateway", f"can't resolve {host}: {e}")
            return
        addresses = [
            str(info[4][0]) for info in infos if address_allowed(str(info[4][0]))
        ]
        if not addresses:
            print(f"refused {host}: no public address", flush=True)
            await _refuse(
                writer, "403 Forbidden", f"{host} doesn't resolve to a public address"
            )
            return
        try:
            up_reader, up_writer = await asyncio.wait_for(
                asyncio.open_connection(addresses[0], 443), 30
            )
        except (OSError, TimeoutError) as e:
            await _refuse(writer, "502 Bad Gateway", f"can't reach {host}: {e}")
            return
        writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
        await writer.drain()
        print(f"tunnel to {host} ({addresses[0]})", flush=True)
        await asyncio.gather(_pipe(reader, up_writer), _pipe(up_reader, writer))


async def serve(port: int, allow: list[str]) -> None:
    proxy = Proxy(allow)
    server = await asyncio.start_server(
        proxy.handle, "0.0.0.0", port, limit=_MAX_HEADER_BYTES
    )
    print(f"egress proxy on :{port}, allowing {', '.join(proxy.allow)}", flush=True)
    async with server:
        await server.serve_forever()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow", required=True, help="comma-separated hosts")
    parser.add_argument("--port", type=int, default=3128)
    args = parser.parse_args()
    asyncio.run(serve(args.port, args.allow.split(",")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
