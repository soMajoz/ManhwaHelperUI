# -*- coding: utf-8 -*-
# ARCHIVE: PerplexityWorker — использовался в старом MainWindow (закомментировано)
from PyQt6.QtCore import QThread, pyqtSignal
from utils.mcp_client import MCPClient
import os

class PerplexityWorker(QThread):
    finished = pyqtSignal(str)
    error = pyqtSignal(str)
    
    def __init__(self, server_path: str, query: str):
        super().__init__()
        self.server_path = server_path
        self.query = query
        self.client = None

    def run(self):
        try:
            # Determine command (bun or node)
            # Assuming 'bun' is in path, or we use full path
            # The user said "perplexity-mcp-zerver", usually runs with bun
            
            # Check if server path is a directory or file
            cmd = "bun"
            args = ["run", "start"]
            cwd = self.server_path
            
            # If the user pointed to the js file directly
            if self.server_path.endswith(".js"):
                cmd = "node" # or bun
                args = [self.server_path]
                cwd = os.path.dirname(self.server_path)
            
            print(f"[Perplexity] Connecting to {cwd}...")
            
            self.client = MCPClient(cmd, args, cwd=cwd)
            self.client.connect()
            
            # Find the search tool
            # Assuming the tool is named 'perplexity_search' or similar based on description
            # But since we don't know EXACTLY, we'll look for 'search' or use the first one if unsure?
            # Perplexity Zerver usually exposes: "perplexity_search" ?
            
            tool_name = None
            for t in self.client.tools:
                if "search" in t["name"].lower() or "query" in t["name"].lower():
                    tool_name = t["name"]
                    break
            
            if not tool_name and self.client.tools:
                # Fallback to first tool
                tool_name = self.client.tools[0]["name"]
                
            if not tool_name:
                raise Exception("No tools found in Perplexity Server")
                
            print(f"[Perplexity] Using tool: {tool_name}")
            
            # Prepare arguments
            # Most tools accept 'query' or 'prompt'
            # We need to inspect the tool definition ideally, but let's try 'query'
            
            # Try to guess argument name from tool schema
            # schema = t.get("inputSchema", {})
            # ... simple heuristic
            
            args = {"query": self.query}
            
            # Execute
            result = self.client.call_tool(tool_name, args)
            
            # Extract text content
            content = result.get("content", [])
            text_resp = ""
            for block in content:
                if block.get("type") == "text":
                    text_resp += block.get("text", "") + "\n"
                    
            self.finished.emit(text_resp)
            
        except Exception as e:
            self.error.emit(str(e))
        finally:
            if self.client:
                self.client.close()
