import difflib
import json
import os
import re
import socket
import struct
import sys
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

CONFIG_DIR = Path(os.environ.get("JARVIS_CONFIG_DIR") or (Path.home() / ".config" / "jarvis"))
ENV_FILE = CONFIG_DIR / "env"
TOKEN_FILE = CONFIG_DIR / "discord_token.json"
CHANNELS_FILE = CONFIG_DIR / "channels.json"
SCOPES = ["rpc", "rpc.voice.read", "rpc.voice.write"]
REDIRECT_URI = "http://127.0.0.1:8765/callback"


def load_env_file(path: Path = ENV_FILE) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def load_channels() -> dict[str, str]:
    if not CHANNELS_FILE.exists():
        return {}
    raw = json.loads(CHANNELS_FILE.read_text(encoding="utf-8"))
    return {str(k).strip().lower(): str(v).strip() for k, v in raw.items()}


def _phonetic_key(name: str) -> str:
    s = re.sub(r"[^a-z0-9]", "", name.strip().lower())
    if not s:
        return ""
    for src, dst in (
        ("ph", "f"),
        ("ck", "k"),
        ("qu", "kw"),
        ("kn", "n"),
        ("wr", "r"),
        ("x", "ks"),
    ):
        s = s.replace(src, dst)
    # Soft c -> s, hard c -> k (leaves "ch" intact)
    s = re.sub(r"c(?=[eiy])", "s", s)
    s = re.sub(r"c(?!h)", "k", s)
    s = s[0] + s[1:].replace("y", "i")
    # Collapse doubled letters (e.g. "gg" -> "g")
    s = re.sub(r"(.)\1+", r"\1", s)
    return s


def resolve_channel(
    target: str,
    channels: dict[str, str],
    min_score: float = 0.72,
) -> tuple[str | None, str | None, str | None]:
    raw_key = re.sub(r"['’]s\b", "", target.strip().lower()).strip()
    if not channels:
        return None, None, "No Discord channels are configured in channels.json."

    if raw_key in channels:
        return raw_key, channels[raw_key], None

    # Don't fuzzy-guess tiny 1-2 character fragments
    if len(raw_key) <= 2:
        avail = ", ".join(sorted(channels))
        return None, None, f"Unknown contact '{target}'. Configured names: {avail}."

    raw_phon = _phonetic_key(raw_key)
    scored: list[tuple[float, str]] = []
    for name in channels:
        name_phon = _phonetic_key(name)
        if raw_phon and raw_phon == name_phon:
            score = 0.99  # Exact phonetic match ("cloggier" == "kloggier" -> "klogier")
        else:
            raw_sim = difflib.SequenceMatcher(None, raw_key, name).ratio()
            phon_sim = (
                difflib.SequenceMatcher(None, raw_phon, name_phon).ratio()
                if raw_phon and name_phon
                else 0.0
            )
            score = max(raw_sim, phon_sim)
        scored.append((score, name))

    scored.sort(reverse=True)
    best_score, best_name = scored[0]

    if best_score < min_score:
        avail = ", ".join(sorted(channels))
        return None, None, f"Couldn't match '{target}' to a contact. Configured names: {avail}."

    # Guard against close ties so Jarvis asks instead of dialing the wrong person
    if len(scored) > 1 and (best_score - scored[1][0]) < 0.06 and scored[1][0] >= min_score:
        return (
            None,
            None,
            f"'{target}' is too close to both {best_name} and {scored[1][1]}. Which one did you mean?",
        )

    return best_name, channels[best_name], None


def find_ipc_socket() -> str:
    getuid = getattr(os, "getuid", None)
    uid = getuid() if getuid else 0
    runtime = os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{uid}")
    prefixes = [
        runtime,
        f"{runtime}/app/com.discordapp.Discord",
        os.environ.get("TMPDIR", "/tmp"),
        "/tmp",
    ]
    seen: set[str] = set()
    for prefix in prefixes:
        if not prefix or prefix in seen:
            continue
        seen.add(prefix)
        for idx in range(10):
            candidate = f"{prefix}/discord-ipc-{idx}"
            if os.path.exists(candidate):
                return candidate
    raise FileNotFoundError(
        "Discord IPC socket not found. Make sure the Discord desktop app is running."
    )


class DiscordIPC:
    def __init__(self, client_id: str, client_secret: str):
        self.client_id = client_id
        self.client_secret = client_secret
        self.sock: socket.socket | None = None
        self.authenticated = False

    def close(self) -> None:
        if self.sock:
            try:
                self.sock.close()
            except OSError:
                pass
        self.sock = None
        self.authenticated = False

    def connect(self) -> None:
        if self.sock:
            return
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(20.0)
        sock.connect(find_ipc_socket())
        self.sock = sock
        self._send(0, {"v": 1, "client_id": self.client_id})
        self._recv()  # READY event

    def _send(self, op: int, payload: dict) -> None:
        assert self.sock is not None
        body = json.dumps(payload).encode("utf-8")
        self.sock.sendall(struct.pack("<II", op, len(body)) + body)

    def _recv_exact(self, n: int) -> bytes:
        assert self.sock is not None
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("Discord IPC socket closed.")
            buf.extend(chunk)
        return bytes(buf)

    def _recv(self) -> tuple[int, dict]:
        op, length = struct.unpack("<II", self._recv_exact(8))
        return op, json.loads(self._recv_exact(length).decode("utf-8"))

    def command(
        self,
        cmd: str,
        args: dict | None = None,
        timeout: float = 20.0,
        _retry: bool = True,
    ) -> dict:
        try:
            self.connect()
            assert self.sock is not None
            self.sock.settimeout(timeout)
            nonce = str(uuid.uuid4())
            self._send(1, {"cmd": cmd, "args": args or {}, "nonce": nonce})
            while True:
                _, msg = self._recv()
                if msg.get("nonce") == nonce:
                    if msg.get("evt") == "ERROR":
                        raise RuntimeError(f"Discord RPC error: {msg.get('data')}")
                    return msg.get("data", {})
        except (ConnectionError, BrokenPipeError, TimeoutError, OSError):
            self.close()
            if _retry:
                return self.command(cmd, args, timeout=timeout, _retry=False)
            raise

    def _save_tokens(self, tokens: dict) -> None:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        TOKEN_FILE.write_text(json.dumps(tokens), encoding="utf-8")
        os.chmod(TOKEN_FILE, 0o600)

    def _exchange_token(self, params: dict) -> dict:
        data = urllib.parse.urlencode({
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            **params,
        }).encode("utf-8")
        req = urllib.request.Request(
            "https://discord.com/api/oauth2/token",
            data=data,
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "User-Agent": "JarvisRPC/1.0",
            },
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            tokens = json.loads(resp.read().decode("utf-8"))
        self._save_tokens(tokens)
        return tokens

    def authenticate(self, allow_modal: bool = True) -> None:
        if self.authenticated and self.sock:
            return
        self.connect()

        if TOKEN_FILE.exists():
            tokens = json.loads(TOKEN_FILE.read_text(encoding="utf-8"))
            try:
                self.command("AUTHENTICATE", {"access_token": tokens["access_token"]})
                self.authenticated = True
                return
            except RuntimeError:
                if tokens.get("refresh_token"):
                    try:
                        refreshed = self._exchange_token({
                            "grant_type": "refresh_token",
                            "refresh_token": tokens["refresh_token"],
                        })
                        self.command("AUTHENTICATE", {"access_token": refreshed["access_token"]})
                        self.authenticated = True
                        return
                    except Exception:
                        pass

        if not allow_modal:
            raise RuntimeError("Discord token missing/expired. Re-run: discord_bridge.py auth")

        auth = self.command(
            "AUTHORIZE",
            {"client_id": self.client_id, "scopes": SCOPES},
            timeout=120.0,
        )
        tokens = self._exchange_token({
            "grant_type": "authorization_code",
            "code": auth["code"],
            "redirect_uri": REDIRECT_URI,
        })
        self.command("AUTHENTICATE", {"access_token": tokens["access_token"]})
        self.authenticated = True

    def set_voice(self, mute: bool | None = None, deaf: bool | None = None) -> str:
        self.authenticate()
        payload = {}
        if mute is not None:
            payload["mute"] = bool(mute)
        if deaf is not None:
            payload["deaf"] = bool(deaf)
        res = (
            self.command("SET_VOICE_SETTINGS", payload)
            if payload
            else self.command("GET_VOICE_SETTINGS")
        )
        return (
            f"Discord mute is {'on' if res.get('mute') else 'off'}, "
            f"deafen is {'on' if res.get('deaf') else 'off'}."
        )

    def call_channel(self, target: str | None) -> str:
        self.authenticate()
        if not target or target.strip().lower() in ("none", "null", "leave", "hang up"):
            self.command("SELECT_VOICE_CHANNEL", {"channel_id": None})
            return "Left the Discord voice channel."

        channels = load_channels()
        key, channel_id, err = resolve_channel(target, channels)
        if err or not key or not channel_id:
            return err or f"Unknown contact or channel '{target}'."

        if key != target.strip().lower():
            print(f"[discord] Auto-corrected {target!r} -> {key!r}")

        self.command("SELECT_VOICE_CHANNEL", {"channel_id": channel_id, "force": True})
        return f"Connected to {key} on Discord."


if __name__ == "__main__":
    load_env_file()
    action = sys.argv[1] if len(sys.argv) > 1 else "auth"
    client = DiscordIPC(
        client_id=os.environ["DISCORD_CLIENT_ID"],
        client_secret=os.environ["DISCORD_CLIENT_SECRET"],
    )
    try:
        if action == "auth":
            client.authenticate()
            print("Authorized:", client.set_voice())
        elif action == "status":
            print(client.set_voice())
        elif action == "mute":
            print(client.set_voice(mute=True))
        elif action == "unmute":
            print(client.set_voice(mute=False))
        elif action == "deaf":
            print(client.set_voice(deaf=True))
        elif action == "undeaf":
            print(client.set_voice(deaf=False))
        elif action == "call" and len(sys.argv) > 2:
            print(client.call_channel(" ".join(sys.argv[2:])))
        elif action == "hangup":
            print(client.call_channel(None))
        else:
            print("Usage: discord_bridge.py [auth|status|mute|unmute|deaf|undeaf|call NAME|hangup]")
    finally:
        client.close()
