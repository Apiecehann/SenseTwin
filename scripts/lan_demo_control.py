#!/usr/bin/env python3
"""Zero-dependency LAN Multi-Machine Demo & Experiment Broadcast Controller (Dec 13 ToDo #9).

Coordinates ~10 local robot/simulation demo stations connected to a standalone WiFi/LAN router
with zero internet requirement:
- `serve`: Hosts an embedded web dashboard + JSON REST coordinator (`GET /api/status`, `POST /api/heartbeat`, `POST /api/broadcast`).
- `agent`: Runs on each demo machine, sends heartbeats + `ack_epoch` to the coordinator, and dispatches whitelisted demo lifecycle presets (`start`, `stop`, `reset`).
- `broadcast`: Sends a synchronized one-click software command (`start`, `stop`, `reset`, `switch_task`) to all registered stations.

Safety Notice: Network broadcast `stop` is a best-effort software pause request (~1s polling) and MUST NEVER
be relied upon as a safety-rated emergency stop; physical robot safety always uses the wired hardware E-Stop.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import threading
import time
from typing import Any
import urllib.request

_DASHBOARD_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>SenseTwin Twin26 LAN Multi-Station Control</title>
<style>
  body { font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 24px; }
  h1 { font-size: 1.35rem; margin-bottom: 6px; }
  .notice { font-size: 0.85rem; color: #fbbf24; margin-bottom: 12px; }
  .bar { display: flex; gap: 10px; margin: 16px 0; }
  button { background: #2563eb; color: #fff; border: 0; border-radius: 6px; padding: 10px 16px; cursor: pointer; font-weight: 600; }
  button.stop { background: #d97706; }
  button.reset { background: #475569; }
  table { width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 8px; overflow: hidden; }
  th, td { padding: 10px 12px; text-align: left; border-bottom: 1px solid #334155; }
  .online { color: #4ade80; font-weight: 600; }
  .stale { color: #f87171; }
</style>
</head>
<body>
<h1>SenseTwin / Twin26 局域网多机演示同步控制台</h1>
<div class="notice">提示：网络暂停仅为软件级演示状态请求（非硬件安全急停）；真机紧急制动请始终拍物理硬件 E-Stop！</div>
<div class="bar">
  <button onclick="sendCmd('start')">一键同步启动 (START ALL)</button>
  <button class="reset" onclick="sendCmd('reset')">一键复位 (RESET ALL)</button>
  <button class="stop" onclick="sendCmd('stop')">请求软件暂停 (Software Pause — 非硬件急停)</button>
</div>
<table>
  <thead><tr><th>Station ID</th><th>Host / IP</th><th>Role / Task</th><th>State</th><th>Ack Epoch</th><th>Last Seen</th></tr></thead>
  <tbody id="rows"></tbody>
</table>
<script>
async function refresh() {
  const r = await fetch('/api/status');
  const d = await r.json();
  const tbody = document.getElementById('rows');
  tbody.innerHTML = '';
  for (const st of d.stations) {
    const cls = st.age_s < 10 ? 'online' : 'stale';
    tbody.innerHTML += `<tr><td>${st.station_id}</td><td>${st.ip}</td><td>${st.task_id}</td><td class="${cls}">${st.state}</td><td>${st.ack_epoch}/${d.command.epoch}</td><td>${st.age_s.toFixed(1)}s ago</td></tr>`;
  }
}
async function sendCmd(action) {
  await fetch('/api/broadcast', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({action})});
  refresh();
}
setInterval(refresh, 1500);
refresh();
</script>
</body>
</html>
"""


class LANCoordinatorState:
    """Thread-safe station registry and software command broadcast state."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stations: dict[str, dict[str, Any]] = {}
        self._epoch: int = 0
        self._last_command: dict[str, Any] = {"epoch": 0, "action": "idle", "timestamp": time.time()}

    def register_heartbeat(self, payload: dict[str, Any], client_ip: str) -> dict[str, Any]:
        sid = str(payload.get("station_id") or client_ip)
        with self._lock:
            self._stations[sid] = {
                "station_id": sid,
                "ip": client_ip,
                "task_id": str(payload.get("task_id", "unassigned")),
                "state": str(payload.get("state", "ready")),
                "ack_epoch": int(payload.get("ack_epoch", 0)),
                "last_seen": time.time(),
            }
            return dict(self._last_command)

    def broadcast(self, action: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        allowed = ("idle", "start", "stop", "reset", "switch_task")
        if action not in allowed:
            raise ValueError(f"Unsupported broadcast action {action!r}; allowed: {allowed}")
        with self._lock:
            self._epoch += 1
            self._last_command = {
                "epoch": self._epoch,
                "action": action,
                "params": dict(extra or {}),
                "timestamp": time.time(),
            }
            return dict(self._last_command)

    def snapshot(self) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            rows = []
            for sid in sorted(self._stations):
                st = dict(self._stations[sid])
                st["age_s"] = round(max(0.0, now - float(st["last_seen"])), 2)
                rows.append(st)
            return {"command": dict(self._last_command), "stations": rows}


def make_http_server(host: str, port: int, state: LANCoordinatorState | None = None) -> ThreadingHTTPServer:
    coord = state or LANCoordinatorState()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def _send_json(self, code: int, doc: dict[str, Any]) -> None:
            raw = json.dumps(doc, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/api/status":
                self._send_json(200, coord.snapshot())
                return
            body = _DASHBOARD_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            if self.path == "/api/heartbeat":
                cmd = coord.register_heartbeat(payload, self.client_address[0])
                self._send_json(200, {"status": "ok", "command": cmd})
                return
            if self.path == "/api/broadcast":
                try:
                    cmd = coord.broadcast(str(payload.get("action", "idle")), payload.get("params"))
                    self._send_json(200, {"status": "ok", "command": cmd})
                except ValueError as exc:
                    self._send_json(400, {"status": "error", "error": str(exc)})
                return
            self._send_json(404, {"status": "not_found"})

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.coordinator_state = coord  # type: ignore[attr-defined]
    return srv


def post_json(url: str, payload: dict[str, Any], timeout: float = 3.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="scripts/lan_demo_control.py",
        description="Zero-dependency LAN router multi-station demo & experiment broadcast controller.",
    )
    sub = ap.add_subparsers(dest="mode", required=True)

    p_srv = sub.add_parser("serve", help="Run LAN coordinator web dashboard & REST server")
    p_srv.add_argument("--host", default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=8260)

    p_ag = sub.add_parser("agent", help="Run heartbeat agent on a robot/simulation demo node")
    p_ag.add_argument("--coordinator", default="http://127.0.0.1:8260")
    p_ag.add_argument("--station-id", default=socket.gethostname())
    p_ag.add_argument("--task-id", default="omni_03_snap_lock_lunchbox")
    p_ag.add_argument("--once", action="store_true")

    p_bc = sub.add_parser("broadcast", help="Broadcast a synchronized software command to all LAN stations")
    p_bc.add_argument("--coordinator", default="http://127.0.0.1:8260")
    p_bc.add_argument("--action", required=True, choices=("start", "stop", "reset", "idle", "switch_task"))

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "serve":
        srv = make_http_server(args.host, args.port)
        print(f"[lan_demo_control] Serving dashboard at http://{args.host}:{args.port}", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
        return 0

    if args.mode == "broadcast":
        res = post_json(f"{args.coordinator.rstrip('/')}/api/broadcast", {"action": args.action})
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.mode == "agent":
        state = "ready"
        last_epoch = 0
        while True:
            res = post_json(
                f"{args.coordinator.rstrip('/')}/api/heartbeat",
                {
                    "station_id": args.station_id,
                    "task_id": args.task_id,
                    "state": state,
                    "ack_epoch": last_epoch,
                },
            )
            cmd = res.get("command", {})
            if int(cmd.get("epoch", 0)) > last_epoch:
                last_epoch = int(cmd["epoch"])
                act = cmd.get("action")
                state = "running" if act == "start" else ("paused" if act == "stop" else "ready")
                print(
                    f"[agent:{args.station_id}] applied software broadcast epoch={last_epoch} action={act} -> state={state}",
                    flush=True,
                )
            if args.once:
                return 0
            time.sleep(1.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
