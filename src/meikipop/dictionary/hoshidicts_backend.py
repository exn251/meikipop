"""Thread-safe Python client for the standalone hd_worker C++ subprocess."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Optional, Sequence


class HoshiDictsError(RuntimeError):
    """Raised when the hd_worker process fails or returns an error response."""


def _find_default_worker_exe() -> Path:
    candidates: list[Path] = []
    exe_names = ("hd_worker.exe",) if sys.platform == "win32" else ("hd_worker", "hd_worker.exe")

    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        meipass = Path(sys._MEIPASS)
        for name in exe_names:
            candidates.append(meipass / "native" / "bin" / name)
            candidates.append(meipass / name)

    repo_root = Path(__file__).resolve().parents[3]
    for name in exe_names:
        candidates.append(repo_root / "native" / "bin" / name)
        candidates.append(repo_root / "build" / "hd_worker" / "Release" / name)
        candidates.append(repo_root / "build" / "hd_worker" / name)

    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


class HoshiDictsBackend:
    """Manages one lazy hd_worker JSON-lines subprocess."""

    def __init__(self, exe_path: Optional[str | os.PathLike[str]] = None) -> None:
        self._exe_path = Path(exe_path) if exe_path is not None else _find_default_worker_exe()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._lock = threading.Lock()
        self._next_id = 1
        self._last_config: Optional[dict[str, Any]] = None

    def _start_locked(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        if not self._exe_path.is_file():
            raise FileNotFoundError(f"hd_worker executable not found: {self._exe_path}")

        creationflags = 0
        if sys.platform == "win32":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

        self._proc = subprocess.Popen(
            [str(self._exe_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            text=True,
            bufsize=1,
            creationflags=creationflags,
        )
        return self._proc

    def _terminate_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                if proc.stdin is not None:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass

    def _send_once_locked(self, payload: dict[str, Any]) -> dict[str, Any]:
        proc = self._start_locked()
        assert proc.stdin is not None and proc.stdout is not None

        req_id = self._next_id
        self._next_id += 1
        msg = {"id": req_id, **payload}
        line = json.dumps(msg, ensure_ascii=False)

        proc.stdin.write(line + "\n")
        proc.stdin.flush()

        resp_line = proc.stdout.readline()
        if not resp_line:
            rc = proc.poll()
            raise BrokenPipeError(f"hd_worker exited unexpectedly (returncode={rc})")

        data = json.loads(resp_line)
        if not isinstance(data, dict):
            raise HoshiDictsError(f"Invalid response from hd_worker: {resp_line!r}")
        if data.get("id") != req_id:
            raise HoshiDictsError(
                f"Mismatched response id from hd_worker: expected {req_id}, got {data.get('id')!r}"
            )
        return data

    def _request(self, payload: dict[str, Any], *, allow_restart: bool = True) -> dict[str, Any]:
        with self._lock:
            try:
                return self._send_once_locked(payload)
            except (BrokenPipeError, OSError, json.JSONDecodeError) as exc:
                self._terminate_locked()
                if not allow_restart:
                    raise HoshiDictsError(f"hd_worker communication failed: {exc}") from exc
                if self._last_config is not None and payload.get("cmd") != "configure":
                    cfg_resp = self._send_once_locked(self._last_config)
                    if not cfg_resp.get("ok"):
                        raise HoshiDictsError(
                            f"Failed to restore hd_worker configuration after restart: {cfg_resp.get('error')}"
                        )
                return self._send_once_locked(payload)

    def ping(self) -> bool:
        resp = self._request({"cmd": "ping"})
        return bool(resp.get("ok"))

    def import_zip(
        self,
        zip_path: str | os.PathLike[str],
        output_dir: str | os.PathLike[str],
        low_ram: bool = True,
    ) -> dict[str, Any]:
        return self._request(
            {
                "cmd": "import",
                "zip_path": str(zip_path),
                "output_dir": str(output_dir),
                "low_ram": bool(low_ram),
            }
        )

    def configure(
        self,
        term_dicts: Sequence[str | os.PathLike[str]],
        freq_dicts: Sequence[str | os.PathLike[str]] = (),
        pitch_dicts: Sequence[str | os.PathLike[str]] = (),
        kanji_dicts: Optional[Sequence[str | os.PathLike[str]]] = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "cmd": "configure",
            "term_dicts": [str(p) for p in term_dicts],
            "freq_dicts": [str(p) for p in freq_dicts],
            "pitch_dicts": [str(p) for p in pitch_dicts],
            "kanji_dicts": [str(p) for p in (kanji_dicts or ())],
        }
        resp = self._request(payload)
        if resp.get("ok"):
            self._last_config = payload
        return resp

    def lookup(
        self,
        text: str,
        max_results: int = 16,
        scan_length: int = 20,
        frequency_dictionary: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        resp = self._request(
            {
                "cmd": "lookup",
                "text": text,
                "max_results": int(max_results),
                "scan_length": int(scan_length),
                "frequency_dictionary": frequency_dictionary,
            }
        )
        if not resp.get("ok"):
            raise HoshiDictsError(resp.get("error") or "lookup failed")
        return list(resp.get("results") or [])

    def close(self) -> None:
        with self._lock:
            proc = self._proc
            if proc is not None and proc.poll() is None:
                try:
                    self._send_once_locked({"cmd": "quit"})
                except (BrokenPipeError, OSError, json.JSONDecodeError, HoshiDictsError):
                    pass
            self._terminate_locked()

    def __enter__(self) -> "HoshiDictsBackend":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
