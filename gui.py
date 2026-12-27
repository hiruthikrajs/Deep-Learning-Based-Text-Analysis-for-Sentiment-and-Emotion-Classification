"""Local presentation interface for MoodDetection."""
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).with_name("gui.html")

class Handler(BaseHTTPRequestHandler):
    def reply(self, status, content, kind):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path != "/":
            self.reply(404, b"Not found", "text/plain")
            return
        self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        if self.path != "/api/analyze" or self.headers.get_content_type() != "application/json":
            self.reply(404, b"Not found", "text/plain")
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size < 1 or size > 20000:
                raise ValueError("Message is too long or empty.")
            data = json.loads(self.rfile.read(size))
            message = data.get("message", "").strip()
            if not message:
                raise ValueError("Please enter a message.")
            from mood_detection import predict_mood
            mood, confidence, probabilities = predict_mood(message)
            result = {"mood": str(mood), "confidence": float(confidence), "probabilities": {str(k): float(v) for k, v in probabilities.items()}}
            if data.get("gemini") is True:
                from chatbot import generate_chatbot_response
                gmood, answer = generate_chatbot_response(message)
                result["gemini_mood"] = str(gmood) if gmood else None
                result["gemini_text"] = str(answer)
            self.reply(200, json.dumps(result).encode("utf-8"), "application/json; charset=utf-8")
        except Exception as error:
            self.reply(500, json.dumps({"error": str(error)}).encode("utf-8"), "application/json; charset=utf-8")

if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"MoodDetection GUI: {url} (Ctrl+C to stop)")
    threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    server.serve_forever()
