import csv
import io
import logging
import sqlite3
from pathlib import Path
from flask import (
    Flask, Response, render_template, request,
    has_request_context
)

app = Flask(__name__)
DB_PATH = Path(__file__).resolve().parent / "app_logs.db"

# 1. Datenbank und Tabelle initialisieren
def init_db():
    with sqlite3.connect(str(DB_PATH)) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                run_id TEXT,
                level TEXT,
                path TEXT,
                ip TEXT,
                message TEXT
                )
                """)
        columns = {
            row[1] for row in
            conn.execute("PRAGMA table_info(logs)")
        }

        if "run_id" not in columns:
            conn.execute(
                "ALTER TABLE logs ADD COLUMN run_id TEXT"
            )
            print("Datenbankmigration: run_id hinzugefügt.")
        #Datenbank soll Spalten anlegen: ID, Timestamp, Level, Message, Path, IP, Run_ID
print("Datenbank und Tabelle werden initialisiert...")
init_db()
print("Datenbank und Tabelle wurden erfolgreich initialisiert")
# 2. Custom SQLite Logging Handler

class SQLiteHandler(logging.Handler):

    def emit(self, record):

        # Standardwerte, falls kein Request-Kontext existiert
        path = None
        ip = None
        run_id = None

        # Request-Daten nur innerhalb eines gültigen Kontextes abrufen
        if has_request_context():
            path = request.path
            ip = request.remote_addr
            run_id = request.headers.get("X-Run-ID")

        msg = self.format(record)

        try:
            # Eigene Datenbankverbindung pro Log-Eintrag
            with sqlite3.connect(str(DB_PATH), timeout=10) as conn:

                conn.execute(
                    """
                    INSERT INTO logs
                    (level, run_id, path, ip, message)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        record.levelname,
                        run_id,
                        path,
                        ip,
                        msg
                    )
                )

        except Exception as e:
            print(f"Fehler beim Schreiben in SQLite-Log: {e}")


sqlite_handler = SQLiteHandler()
sqlite_handler.setLevel(logging.INFO)
app.logger.addHandler(sqlite_handler)
app.logger.setLevel(logging.INFO)

# Optional: Auch Werkzeug-Logs (HTTP-Requests wie GET / 200) in SQLite speichern
logging.getLogger('werkzeug').addHandler(sqlite_handler)

# 3. Beispiel-Routen
@app.route("/")
def index():
    app.logger.info("Startseite wurde aufgerufen")
    limit = request.args.get("limit", 100, type=int)
    limit = min(max(limit, 1), 1000)

    with sqlite3.connect(str(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, timestamp, level, message, path, ip, run_id
            FROM logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    return render_template("index.html", logs=rows, limit=limit)

@app.route("/export.csv")
def export_logs():
    def generate_csv():
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(("id", "timestamp", "level","run_id", "path", "ip","message"))
        yield "\ufeff" + buffer.getvalue()
        buffer.seek(0)
        buffer.truncate(0)

        with sqlite3.connect(str(DB_PATH)) as conn:
            for row in conn.execute(
                """
                SELECT id, timestamp, level, message, path, ip, run_id
                FROM logs
                ORDER BY id
                """
            ):
                writer.writerow(row)
                yield buffer.getvalue()
                buffer.seek(0)
                buffer.truncate(0)

    return Response(
        generate_csv(),
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename=app_logs.csv"},
    )

@app.route("/fehler")
def fehler():
    app.logger.warning("Achtung, Fehler")
    try:
        1 / 0
    except ZeroDivisionError:
        app.logger.error("Division durch Null aufgetreten", exc_info=True)
    return "Fehler geloggt.", 500

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5002, debug=True)
