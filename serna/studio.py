"""Loopback chat with Serena or an explicitly selected MatMul-Free checkpoint."""

from contextlib import closing
from hashlib import sha256
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sqlite3
from threading import Lock

from .mmfree import LocalCheckpoint, MatMulFreeCore
from .runtime import connect


ASSETS = Path(__file__).with_name("studio_ui")
SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    turn_count INTEGER NOT NULL DEFAULT 0,
    model_id TEXT,
    state BLOB
);
CREATE TABLE IF NOT EXISTS turns (
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    number INTEGER NOT NULL,
    message TEXT NOT NULL,
    reply TEXT NOT NULL,
    PRIMARY KEY (session_id, number)
);
CREATE TABLE IF NOT EXISTS learning (
    model_id TEXT PRIMARY KEY,
    revision INTEGER NOT NULL,
    introduction BLOB NOT NULL,
    slow BLOB NOT NULL
);
"""


class StudioError(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def bounded_text(value, name, limit):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise StudioError(HTTPStatus.BAD_REQUEST, f"Enter {name} with 1 to {limit:,} characters.")
    return value.strip()


def _regional_chat(path, recall=None):
    from .base import default_path, load_base
    from .studio_regional import RegionalChat

    return RegionalChat(load_base(path if path is not None else default_path()), recall=recall)


class Studio:
    def __init__(self, checkpoint, db, max_tokens, *, base_path=None, recall=None):
        if checkpoint is not None and (base_path is not None or recall is not None):
            raise ValueError("Select either a Serena base or a MatMul-Free checkpoint.")
        self.base_path = base_path
        self.recall_path = recall
        self.variant = "" if recall is None else ":recall:" + sha256(recall.read_bytes()).hexdigest()
        self.checkpoint = checkpoint
        self.db = db
        self.max_tokens = max_tokens
        self.core = None
        self.model_id = None
        if base_path is not None:
            identity = json.loads((base_path / "base.json").read_text(encoding="utf-8"))["identity"]
            self.model_id = "serena-studio-v1:" + identity + self.variant
        self.lock = Lock()
        db.parent.mkdir(parents=True, exist_ok=True)
        with closing(connect(db)) as connection, connection:
            connection.executescript(SCHEMA)

    def list_sessions(self):
        with closing(connect(self.db)) as connection:
            sessions = connection.execute("SELECT id, title, turn_count FROM sessions ORDER BY id DESC")
            needs_intro = self.checkpoint is None and connection.execute(
                "SELECT 1 FROM learning WHERE ? IS NULL OR model_id = ? LIMIT 1",
                (self.model_id, self.model_id),
            ).fetchone() is None
            return {"sessions": [dict(session) for session in sessions], "needs_introduction": needs_intro}

    def get_session(self, session_id):
        with closing(connect(self.db)) as connection, connection:
            connection.execute("BEGIN")
            session = connection.execute(
                "SELECT id, title, turn_count FROM sessions WHERE id = ?", (session_id,),
            ).fetchone()
            if session is None:
                raise StudioError(HTTPStatus.NOT_FOUND, "Session not found.")
            turns = connection.execute(
                "SELECT message, reply FROM turns WHERE session_id = ? ORDER BY number", (session_id,),
            )
            return dict(session, turns=[dict(turn) for turn in turns])

    def create_session(self, title):
        title = bounded_text(title, "a session name", 80)
        with closing(connect(self.db)) as connection, connection:
            session_id = connection.execute(
                "INSERT INTO sessions (title) VALUES (?)", (title,),
            ).lastrowid
        return self.get_session(session_id)

    def send(self, session_id, message, expected_turn):
        message = bounded_text(message, "a message", 2500)
        if type(expected_turn) is not int or expected_turn < 0:
            raise StudioError(HTTPStatus.BAD_REQUEST, "The session turn must be a nonnegative integer.")

        with self.lock:
            with closing(connect(self.db)) as connection:
                session = connection.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if session is None:
                raise StudioError(HTTPStatus.NOT_FOUND, "Session not found.")
            if session["turn_count"] != expected_turn:
                raise StudioError(HTTPStatus.CONFLICT, "This session has advanced. Reload its latest turns.")
            if self.core is None:
                if self.checkpoint is None:
                    if self.recall_path is None:
                        self.core = _regional_chat(self.base_path)
                    else:
                        core = _regional_chat(self.base_path, self.recall_path)
                        if self.variant != ":recall:" + sha256(self.recall_path.read_bytes()).hexdigest():
                            raise ValueError("The recall weights changed. Restart Studio.")
                        self.core = core
                    self.model_id = "serena-studio-v1:" + self.core.identity + self.variant
                else:
                    self.model_id = "mmfree-studio-v2:" + self.checkpoint.fingerprint()
                    self.core = MatMulFreeCore(self.checkpoint)
            cache = None
            if session["state"] is not None:
                if session["model_id"] != self.model_id:
                    raise StudioError(HTTPStatus.CONFLICT, "This session uses different model weights. Start a new session.")
                cache = self.core.restore(session["state"])

            if self.checkpoint is None:
                # Share slow matrices and any compressed learning profile.
                # Never replay transcripts or the biography as a prompt.
                with closing(connect(self.db)) as connection:
                    prior = connection.execute(
                        "SELECT revision, slow FROM learning WHERE model_id = ?", (self.model_id,),
                    ).fetchone()
                if prior is not None:
                    cache = self.core.resume(cache, prior["slow"])
                reply, cache = self.core.complete(message, cache, max_tokens=self.max_tokens)
                slow = self.core.consolidated(cache)
            else:
                reply, cache = self.core.complete(
                    f"\nUser: {message}\nAssistant:", cache, max_tokens=self.max_tokens,
                )
            snapshot = self.core.snapshot(cache)
            with closing(connect(self.db)) as connection, connection:
                connection.execute("PRAGMA foreign_keys = ON")
                updated = connection.execute(
                    "UPDATE sessions SET model_id = ?, state = ?, turn_count = turn_count + 1 "
                    "WHERE id = ? AND turn_count = ?",
                    (self.model_id, snapshot, session_id, expected_turn),
                )
                if updated.rowcount != 1:
                    raise StudioError(HTTPStatus.CONFLICT, "This session has advanced. Reload its latest turns.")
                if self.checkpoint is None:
                    if prior is None:
                        saved = connection.execute(
                            "INSERT OR IGNORE INTO learning VALUES (?, 1, ?, ?)", (self.model_id, slow, slow),
                        )
                    else:
                        saved = connection.execute(
                            "UPDATE learning SET slow = ?, revision = revision + 1 "
                            "WHERE model_id = ? AND revision = ?", (slow, self.model_id, prior["revision"]),
                        )
                    if saved.rowcount != 1:
                        raise StudioError(HTTPStatus.CONFLICT, "Another chat updated Serena. Retry this turn.")
                connection.execute(
                    "INSERT INTO turns VALUES (?, ?, ?, ?)", (session_id, expected_turn + 1, message, reply),
                )
        return {"message": message, "reply": reply, "turn_count": expected_turn + 1}


def serve(checkpoint_path=None, db=None, port=8765, max_tokens=96, *, base_path=None, recall=None):
    checkpoint = LocalCheckpoint(checkpoint_path) if checkpoint_path is not None else None
    if checkpoint is None:
        from .base import default_path, _local
        base_path = default_path() if base_path is None else _local(base_path)
        recall = _local(recall) if recall is not None else None
    if db is None:
        db = Path(".serna/serena.sqlite3" if checkpoint is not None else
                  ".serna/serena-recall.sqlite3" if recall is not None else ".serna/serena-base.sqlite3")
    studio = Studio(checkpoint, db, max_tokens, base_path=base_path, recall=recall)
    files = {
        "/": ("index.html", "text/html"),
        "/studio.css": ("studio.css", "text/css"),
        "/studio.js": ("studio.js", "text/javascript"),
    }
    class Handler(BaseHTTPRequestHandler):
        def send_data(self, status, media_type, body):
            self.send_response(status)
            self.send_header("Content-Type", media_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, status, value):
            self.send_data(status, "application/json", json.dumps(value, ensure_ascii=False).encode("utf-8"))

        def local_request(self):
            port = self.server.server_port
            allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
            host = self.headers.get("Host")
            origin = self.headers.get("Origin")
            if host not in allowed or (origin is not None and origin != f"http://{host}"):
                raise StudioError(HTTPStatus.FORBIDDEN, "Open the interface from its local address.")

        def read_json(self):
            if self.headers.get_content_type() != "application/json":
                raise StudioError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Expected a JSON request.")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 24576:
                raise StudioError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "The request is empty or too large.")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise StudioError(HTTPStatus.BAD_REQUEST, "Expected a JSON object.")
            return data

        def handle_error(self, error):
            if isinstance(error, StudioError):
                self.send_json(error.status, {"error": str(error)})
            elif isinstance(error, (ValueError, UnicodeError)):
                self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            else:
                self.log_error("%s", error)
                self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Model request failed. See the Serna terminal for details."})

        def do_GET(self):
            try:
                self.local_request()
                if self.path in files:
                    name, media_type = files[self.path]
                    self.send_data(HTTPStatus.OK, media_type, (ASSETS / name).read_bytes())
                elif self.path == "/api/sessions":
                    self.send_json(HTTPStatus.OK, studio.list_sessions())
                else:
                    match = re.fullmatch(r"/api/sessions/([1-9][0-9]{0,17})", self.path)
                    if not match:
                        raise StudioError(HTTPStatus.NOT_FOUND, "Page not found.")
                    self.send_json(HTTPStatus.OK, studio.get_session(int(match[1])))
            except (StudioError, ValueError, OSError, sqlite3.Error) as error:
                self.handle_error(error)

        def do_POST(self):
            try:
                self.local_request()
                if self.path == "/api/sessions":
                    body = self.read_json()
                    self.send_json(HTTPStatus.CREATED, studio.create_session(body.get("title")))
                else:
                    match = re.fullmatch(r"/api/sessions/([1-9][0-9]{0,17})/turns", self.path)
                    if not match:
                        raise StudioError(HTTPStatus.NOT_FOUND, "Page not found.")
                    body = self.read_json()
                    session_id = int(match[1])
                    result = studio.send(session_id, body.get("message"), body.get("turn"))
                    self.send_json(HTTPStatus.CREATED, result)
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as error:
                self.handle_error(error)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Skynet Studio is at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
