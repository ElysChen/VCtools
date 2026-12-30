"""One Astra batch. Direct HTTPS first, optional per-run mTLS bridge to a fixed gateway."""
import argparse
import asyncio
import getpass
import ipaddress
import os
from pathlib import Path
import re
import signal
import socket
import ssl
import subprocess
import sys
import tempfile
import warnings

import httpx

HOST = "aihub-batch.prod.shu.team"
MODELS = f"https://{HOST}/v1/models"
WAIT = 600
RELAY_HOURS = 48
CERT_DAYS = (RELAY_HOURS + 23) // 24 + 1


async def copy(reader, writer):
    while data := await reader.read(65536):
        writer.write(data)
        await writer.drain()


async def bridge(reader, writer, *, client=None):
    """Only the Pod accepts CONNECT. The developer end always dials HOST:443."""
    peer = None
    tasks = []
    try:
        async with asyncio.timeout(25):
            if client:
                request = await reader.readuntil(b"\r\n\r\n")
                if request.split(b"\r\n", 1)[0] not in (
                    f"CONNECT {HOST}:443 HTTP/1.1".encode(),
                    f"CONNECT {HOST}:443 HTTP/1.0".encode(),
                ):
                    writer.write(b"HTTP/1.1 403 Forbidden\r\n\r\n")
                    await writer.drain()
                    return
                ip, port, context = client
                remote, peer = await asyncio.open_connection(
                    ip, port, ssl=context, server_hostname="astra-relay")
                writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
                await writer.drain()
            else:
                remote, peer = await asyncio.open_connection(HOST, 443)
        tasks = [asyncio.create_task(copy(reader, peer)), asyncio.create_task(copy(remote, writer))]
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    except (OSError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
        print("Relay connection failed", file=sys.stderr)
    finally:
        for task in tasks:
            task.cancel()
        if peer:
            peer.close()
        writer.close()
        await asyncio.gather(*tasks, return_exceptions=True)


def tls_context(d, server):
    side, other = ("astra-relay", "pod") if server else ("pod", "astra-relay")
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT)
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.load_verify_locations(cafile=d / f"{other}.crt")
    ctx.load_cert_chain(d / f"{side}.crt", d / f"{side}.key")
    return ctx


async def serve(d, address):
    ip = ipaddress.IPv4Address(address)
    if not any(ip in ipaddress.ip_network(net) for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")):
        sys.exit("Use the developer host's reachable private IPv4 address")
    # Publish only the client credentials, in a private per-run PFS directory.
    with tempfile.TemporaryDirectory(dir=d.parent, prefix=".astra-tls-") as tmp:
        tmp = Path(tmp)
        for name in ("astra-relay", "pod"):
            subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                            "-days", str(CERT_DAYS), "-subj", f"/CN={name}", "-addext", f"subjectAltName=DNS:{name}",
                            "-keyout", f"{name}.key", "-out", f"{name}.crt"],
                           cwd=tmp, check=True, stderr=subprocess.DEVNULL)
        ctx = tls_context(tmp, True)
        (tmp / "astra-relay.key").unlink()
        server = await asyncio.start_server(bridge, address, 0, ssl=ctx, ssl_handshake_timeout=10)
        async with server:
            d.mkdir(mode=0o700)
            try:
                for name in ("astra-relay.crt", "pod.crt", "pod.key"):
                    (tmp / name).rename(d / name)
                (tmp / "ready").write_text(f"{ip} {server.sockets[0].getsockname()[1]}")
                (tmp / "ready").rename(d / "ready")
                print("RELAY_READY", d.name, "->", HOST)
                print("Relay lifetime limit (hours):", RELAY_HOURS)
                async with asyncio.timeout(RELAY_HOURS * 3600):
                    while not (d / "finished").exists():
                        await asyncio.sleep(2)
            finally:
                for name in ("ready", "pod.key", "pod.crt", "astra-relay.crt", "finished"):
                    (d / name).unlink(missing_ok=True)
                d.rmdir()


async def start_proxy(d):
    print("NEED_RELAY", HOST, "waiting up to 600s")
    async with asyncio.timeout(WAIT):
        while not (d / "ready").exists():
            await asyncio.sleep(1)
    if d.is_symlink() or d.stat().st_uid != d.parent.stat().st_uid or d.stat().st_mode & 0o077:
        sys.exit("Expected private developer-owned relay directory")
    ip, port = (d / "ready").read_text().split()
    client = (ip, int(port), tls_context(d, False))
    return await asyncio.start_server(lambda r, w: bridge(r, w, client=client), "127.0.0.1", 0)


def send_key(path):
    # Require a genuine terminal. Never fall back to echoed input.
    if not sys.stdin.isatty() or path.parent.is_symlink() or path.parent.stat().st_uid != os.getuid():
        sys.exit("Use a terminal in the waiting Pod under the job UID")
    warnings.simplefilter("error", getpass.GetPassWarning)
    with socket.socket(socket.AF_UNIX) as sock:
        sock.connect(str(path))
        key = getpass.getpass("Astra gateway API key (hidden): ")
        if not key or not key.isascii() or not key.isprintable() or " " in key:
            sys.exit("Invalid key format")
        sock.sendall(key.encode() + b"\n")


async def receive_key(path, client):
    # The private socket lives in this Pod's /tmp, never on shared storage.
    path.parent.mkdir(mode=0o700)
    try:
        with socket.socket(socket.AF_UNIX) as sock:
            sock.bind(str(path))
            sock.listen(1)
            sock.setblocking(False)
            loop = asyncio.get_running_loop()
            async with asyncio.timeout(WAIT):
                for _ in range(3):
                    print("KEY_READY", "use --send-key in this Pod")
                    conn, _ = await loop.sock_accept(sock)
                    with conn:
                        reader, writer = await asyncio.open_connection(sock=conn)
                        try:
                            key = (await reader.readline()).strip()
                        finally:
                            writer.close()
                    if not key:
                        continue
                    response = await client.get(MODELS, headers={"Authorization": b"Bearer " + key})
                    print("MODEL_LIST_AUTH", response.status_code)
                    if response.status_code == 200:
                        return key
                    if response.status_code not in (401, 403):
                        break
        sys.exit("Gateway authentication failed")
    finally:
        path.unlink(missing_ok=True)
        path.parent.rmdir()


async def job(args, d, path, *, run_batch=None):
    """One authenticated session and relay for the entire serial or parallel batch."""
    proxy = None
    port = None
    try:
        try:
            async with httpx.AsyncClient(trust_env=False, timeout=15) as direct:
                response = await direct.get(MODELS)
        except httpx.TransportError:
            if not args.allow_relay:
                sys.exit("Direct connection failed. Check authorized relay access.")
            proxy = await start_proxy(d)
            port = proxy.sockets[0].getsockname()[1]
        async with httpx.AsyncClient(trust_env=False, timeout=30,
                proxy=f"http://127.0.0.1:{port}" if proxy else None) as client:
            if proxy:
                response = await client.get(MODELS)
            print("GATEWAY", "relay" if proxy else "direct", response.status_code)
            if response.status_code not in (200, 401, 403):
                sys.exit("Unexpected /v1/models status")
            key = await receive_key(path, client)
        if run_batch is not None:
            return await run_batch(key, port)
        options = ["--relay-port", str(port)] if port is not None else []
        proc = await asyncio.create_subprocess_exec(
            "bash", "run_gpu_astra.sh", "--key-stdin", *options, args.run, *args.samples,
            stdin=asyncio.subprocess.PIPE, start_new_session=True)
        try:
            proc.stdin.write(key + b"\n")
            proc.stdin.close()
            del key
            return await proc.wait()
        finally:
            if proc.returncode is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    await asyncio.wait_for(proc.wait(), 20)
                except TimeoutError:
                    os.killpg(proc.pid, signal.SIGKILL)
                    await proc.wait()
    finally:
        if proxy:
            proxy.close()
            await proxy.wait_closed()
            if d.is_dir() and not d.is_symlink():
                (d / "finished").touch()


async def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--send-key", action="store_true")
    mode.add_argument("--relay", action="store_true")
    mode.add_argument("--allow-relay", action="store_true")
    parser.add_argument("run")
    parser.add_argument("samples", nargs="*")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.run):
        parser.error("Invalid run ID")
    path = Path("/tmp") / f"vc-astra-{args.run}" / "key.sock"
    if args.send_key and not args.samples:
        return send_key(path)
    d = relay_directory(args.run)
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)
    if args.relay and len(args.samples) == 1:
        return await serve(d, args.samples[0])
    if args.relay or args.send_key or not args.samples:
        parser.error("See bash scripts/job_astra.sh --help")
    return await job(args, d, path)


def relay_directory(run):
    parent = Path.cwd() / "our_bmk"
    if parent.is_symlink() or parent.stat().st_mode & 0o077:
        sys.exit("Expected private our_bmk (700)")
    d = parent / f".relay-{run}"
    if d.exists() or d.is_symlink():
        sys.exit("Use a fresh ID. Start the relay only after NEED_RELAY.")
    return d


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except (asyncio.CancelledError, KeyboardInterrupt):
        sys.exit(130)
    except TimeoutError:
        sys.exit("Astra wait timed out. Check the most recent NEED_RELAY or KEY_READY message.")
    except (OSError, httpx.HTTPError) as exc:
        sys.exit(f"Astra connection or handoff failed: {type(exc).__name__}")
