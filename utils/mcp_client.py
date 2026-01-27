import subprocess
import json
import os
import threading
import time
from typing import Optional, Dict, Any, List

class MCPClient:
    """
    Minimal MCP (Model Context Protocol) Client for Python.
    Communicates with an MCP server via Stdio (JSON-RPC 2.0).
    """
    def __init__(self, command: str, args: List[str], cwd: Optional[str] = None):
        self.command = command
        self.args = args
        self.cwd = cwd
        self.process: Optional[subprocess.Popen] = None
        self.request_id = 0
        self.lock = threading.Lock()
        self.pending_requests: Dict[int, Any] = {}
        self.server_info = None
        self.tools = []

    def connect(self):
        """Starts the server process and initializes the connection."""
        cmd = [self.command] + self.args
        print(f"[MCP] Starting server: {cmd}")
        
        # Use shell=True on Windows if command is a script like 'npm' or 'bun'
        use_shell = os.name == 'nt' and (self.command.endswith('.cmd') or self.command.endswith('.bat'))
        
        self.process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,  # Line buffered
            cwd=self.cwd,
            shell=use_shell
        )

        # Start reading thread
        self.read_thread = threading.Thread(target=self._read_loop, daemon=True)
        self.read_thread.start()
        
        # Start stderr reading thread
        self.stderr_thread = threading.Thread(target=self._stderr_loop, daemon=True)
        self.stderr_thread.start()

        # 1. Initialize
        print("[MCP] Sending initialize...")
        init_result = self.send_request("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "ManhwaHelperUI", "version": "1.0"}
        })
        self.server_info = init_result
        print(f"[MCP] Initialized: {init_result}")

        # 2. Initialized Notification
        self.send_notification("notifications/initialized", {})

        # 3. List Tools
        print("[MCP] Listing tools...")
        tools_result = self.send_request("tools/list", {})
        self.tools = tools_result.get("tools", [])
        print(f"[MCP] Tools found: {[t['name'] for t in self.tools]}")

    def _read_loop(self):
        """Reads JSON-RPC messages from stdout."""
        while self.process and self.process.poll() is None:
            try:
                line = self.process.stdout.readline()
                if not line:
                    break
                self._handle_message(line.strip())
            except Exception as e:
                print(f"[MCP] Read Error: {e}")
                break

    def _stderr_loop(self):
        """Reads logs from stderr."""
        while self.process and self.process.poll() is None:
            try:
                line = self.process.stderr.readline()
                if line:
                    print(f"[MCP Server Log] {line.strip()}")
            except:
                break

    def _handle_message(self, line):
        if not line: return
        try:
            msg = json.loads(line)
            # print(f"[MCP] RX: {line[:200]}...") # Debug log
            
            if "id" in msg and msg["id"] in self.pending_requests:
                # Response to request
                self.pending_requests[msg["id"]] = msg
            elif "method" in msg:
                # Notification or Request from server (ignored for now)
                pass
        except json.JSONDecodeError:
            print(f"[MCP] JSON Error: {line}")

    def send_request(self, method: str, params: Dict[str, Any] = None, timeout=30.0) -> Any:
        with self.lock:
            rid = self.request_id
            self.request_id += 1
            self.pending_requests[rid] = None # Placeholder

        msg = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params or {},
            "id": rid
        }

        # print(f"[MCP] TX: {json.dumps(msg)[:200]}...")
        if self.process and self.process.stdin:
            self.process.stdin.write(json.dumps(msg) + "\n")
            self.process.stdin.flush()
        else:
            raise Exception("Server not connected")

        # Wait for response
        start_time = time.time()
        while time.time() - start_time < timeout:
            if self.pending_requests[rid] is not None:
                response = self.pending_requests.pop(rid)
                if "error" in response:
                    raise Exception(f"MCP Error: {response['error']}")
                return response.get("result")
            time.sleep(0.05)
        
        del self.pending_requests[rid]
        raise TimeoutError(f"Request {method} timed out")

    def send_notification(self, method: str, params: Dict[str, Any] = None):
        msg = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params or {}
        }
        if self.process and self.process.stdin:
            self.process.stdin.write(json.dumps(msg) + "\n")
            self.process.stdin.flush()

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Any:
        return self.send_request("tools/call", {
            "name": name,
            "arguments": arguments
        }, timeout=120.0) # Longer timeout for LLM/Search

    def close(self):
        if self.process:
            self.process.terminate()
            self.process = None

