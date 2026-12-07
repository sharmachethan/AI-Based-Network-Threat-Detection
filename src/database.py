
import sqlite3
from pathlib import Path
from datetime import datetime, timedelta, timezone

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "threat_detection.db"


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database():
    with get_connection() as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                flow_id TEXT NOT NULL,
                prediction TEXT NOT NULL,
                predicted_class INTEGER NOT NULL,
                attack_probability REAL NOT NULL,
                risk_level TEXT NOT NULL,
                model_name TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        # Add the new field without deleting existing prediction records.
        columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(predictions)"
            ).fetchall()
        }

        if "explanation" not in columns:
            connection.execute(
                "ALTER TABLE predictions "
                "ADD COLUMN explanation TEXT NOT NULL DEFAULT ''"
            )

        connection.execute("""
            CREATE TABLE IF NOT EXISTS incidents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                correlation_key TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'open'
                    CHECK(status IN ('open', 'investigating', 'resolved', 'false_positive')),
                severity TEXT NOT NULL CHECK(severity IN ('medium', 'high')),
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                alert_count INTEGER NOT NULL DEFAULT 1,
                analyst_note TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS incident_alerts (
                prediction_id INTEGER PRIMARY KEY REFERENCES predictions(id),
                incident_id INTEGER NOT NULL REFERENCES incidents(id)
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS incident_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                incident_id INTEGER NOT NULL REFERENCES incidents(id),
                action TEXT NOT NULL,
                previous_status TEXT,
                new_status TEXT,
                note TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS security_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_key TEXT NOT NULL UNIQUE,
                event_at TEXT NOT NULL,
                src_ip TEXT NOT NULL,
                dest_ip TEXT NOT NULL DEFAULT '',
                protocol TEXT NOT NULL DEFAULT '',
                signature TEXT NOT NULL,
                signature_id INTEGER NOT NULL,
                severity INTEGER NOT NULL,
                incident_id INTEGER NOT NULL REFERENCES incidents(id),
                created_at TEXT NOT NULL
            )
        """)
        connection.execute("CREATE INDEX IF NOT EXISTS idx_security_events_incident "
                           "ON security_events(incident_id)")
        connection.execute("CREATE INDEX IF NOT EXISTS idx_incident_group "
                           "ON incidents(correlation_key, last_seen)")


def save_prediction(
    flow_id,
    prediction,
    predicted_class,
    attack_probability,
    risk_level,
    model_name,
    created_at,
    explanation="",
):
    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO predictions (
                flow_id,
                prediction,
                predicted_class,
                attack_probability,
                risk_level,
                model_name,
                created_at,
                explanation
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                flow_id,
                prediction,
                predicted_class,
                attack_probability,
                risk_level,
                model_name,
                created_at,
                explanation,
            ),
        )

        return cursor.lastrowid


def get_recent_predictions(limit=50):
    limit = max(1, min(int(limit), 200))

    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT *
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

        return [dict(row) for row in rows]


def correlate_prediction(prediction_id, correlation_key, created_at,
                         risk_level, window_minutes=30):
    """Link one attack prediction to an open incident within a time window.

    A caller must supply a real grouping key (for example, source IP). A flow ID
    alone is not evidence that separate connections came from the same host.
    """
    if not correlation_key or not correlation_key.strip() or len(correlation_key) > 200:
        raise ValueError("A correlation key of 1 to 200 characters is required")
    if not 1 <= window_minutes <= 1440:
        raise ValueError("Correlation window must be 1 to 1440 minutes")
    observed = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    if observed.tzinfo is None:
        raise ValueError("Timestamp must include a timezone")
    observed = observed.astimezone(timezone.utc)
    now = observed.isoformat()
    cutoff = (observed - timedelta(minutes=window_minutes)).isoformat()
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        existing = connection.execute(
            "SELECT incident_id FROM incident_alerts WHERE prediction_id=?",
            (prediction_id,),
        ).fetchone()
        if existing:
            return existing["incident_id"]
        prediction = connection.execute(
            "SELECT predicted_class FROM predictions WHERE id=?", (prediction_id,)
        ).fetchone()
        if prediction is None or prediction["predicted_class"] != 1:
            raise ValueError("Only stored attack predictions can form incidents")
        incident = connection.execute("""
            SELECT id, severity FROM incidents
            WHERE correlation_key=? AND status IN ('open', 'investigating')
              AND last_seen >= ? AND last_seen <= ?
            ORDER BY last_seen DESC, id DESC LIMIT 1
        """, (correlation_key.strip(), cutoff, now)).fetchone()
        if incident:
            incident_id = incident["id"]
            severity = "high" if risk_level == "high" or incident["severity"] == "high" else "medium"
            connection.execute("""
                UPDATE incidents SET last_seen=?, alert_count=alert_count+1,
                    severity=?, updated_at=? WHERE id=?
            """, (now, severity, now, incident_id))
        else:
            cursor = connection.execute("""
                INSERT INTO incidents
                    (correlation_key, severity, first_seen, last_seen, updated_at)
                VALUES (?, ?, ?, ?, ?)
            """, (correlation_key.strip(), "high" if risk_level == "high" else "medium",
                  now, now, now))
            incident_id = cursor.lastrowid
            connection.execute("""
                INSERT INTO incident_audit(incident_id, action, new_status, created_at)
                VALUES (?, 'created', 'open', ?)
            """, (incident_id, now))
        connection.execute("INSERT INTO incident_alerts VALUES (?, ?)",
                           (prediction_id, incident_id))
        return incident_id


def list_incidents(limit=100, status=None):
    if status is not None and status not in INCIDENT_STATUSES:
        raise ValueError("Invalid incident status")
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT * FROM incidents WHERE (? IS NULL OR status=?)
            ORDER BY last_seen DESC, id DESC LIMIT ?
        """, (status, status, max(1, min(int(limit), 200)))).fetchall()
        return [dict(row) for row in rows]


INCIDENT_STATUSES = {"open", "investigating", "resolved", "false_positive"}


def get_incident(incident_id):
    with get_connection() as connection:
        row = connection.execute("SELECT * FROM incidents WHERE id=?", (incident_id,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["alerts"] = [dict(item) for item in connection.execute("""
            SELECT p.* FROM predictions p JOIN incident_alerts ia
              ON ia.prediction_id=p.id WHERE ia.incident_id=? ORDER BY p.id DESC
        """, (incident_id,)).fetchall()]
        result["security_events"] = [dict(item) for item in connection.execute("""
            SELECT * FROM security_events WHERE incident_id=? ORDER BY id DESC
        """, (incident_id,)).fetchall()]
        result["audit"] = [dict(item) for item in connection.execute("""
            SELECT * FROM incident_audit WHERE incident_id=? ORDER BY id DESC
        """, (incident_id,)).fetchall()]
        return result


def update_incident(incident_id, status, note):
    if status not in INCIDENT_STATUSES:
        raise ValueError("Invalid incident status")
    if len(note) > 2000:
        raise ValueError("Note is too long")
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute("SELECT status FROM incidents WHERE id=?", (incident_id,)).fetchone()
        if row is None:
            return None
        connection.execute("""
            UPDATE incidents SET status=?, analyst_note=?, updated_at=? WHERE id=?
        """, (status, note, now, incident_id))
        connection.execute("""
            INSERT INTO incident_audit
                (incident_id, action, previous_status, new_status, note, created_at)
            VALUES (?, 'updated', ?, ?, ?, ?)
        """, (incident_id, row["status"], status, note, now))
    return get_incident(incident_id)


def save_security_event(event, window_minutes=30):
    """Store a validated Suricata alert and correlate by source IP.

    A duplicate event key never increments the incident's alert count.
    """
    observed = datetime.fromisoformat(event["event_at"]).astimezone(timezone.utc)
    when = observed.isoformat()
    cutoff = (observed - timedelta(minutes=window_minutes)).isoformat()
    now = datetime.now(timezone.utc).isoformat()
    key = f"source:{event['src_ip']}"
    severity = "high" if event["severity"] <= 2 else "medium"
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        existing = connection.execute("""
            SELECT id, incident_id FROM security_events WHERE event_key=?
        """, (event["event_key"],)).fetchone()
        if existing:
            return {"event_id": existing["id"], "incident_id": existing["incident_id"],
                    "duplicate": True}
        incident = connection.execute("""
            SELECT id, severity FROM incidents
            WHERE correlation_key=? AND status IN ('open', 'investigating')
              AND last_seen >= ? AND last_seen <= ?
            ORDER BY last_seen DESC, id DESC LIMIT 1
        """, (key, cutoff, when)).fetchone()
        if incident:
            incident_id = incident["id"]
            next_severity = "high" if severity == "high" or incident["severity"] == "high" else "medium"
            connection.execute("""
                UPDATE incidents SET last_seen=?, alert_count=alert_count+1,
                    severity=?, updated_at=? WHERE id=?
            """, (when, next_severity, now, incident_id))
        else:
            cursor = connection.execute("""
                INSERT INTO incidents
                    (correlation_key, severity, first_seen, last_seen, updated_at)
                VALUES (?, ?, ?, ?, ?)
            """, (key, severity, when, when, now))
            incident_id = cursor.lastrowid
            connection.execute("""
                INSERT INTO incident_audit(incident_id, action, new_status, created_at)
                VALUES (?, 'created_from_security_event', 'open', ?)
            """, (incident_id, now))
        cursor = connection.execute("""
            INSERT INTO security_events
                (event_key, event_at, src_ip, dest_ip, protocol, signature,
                 signature_id, severity, incident_id, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (event["event_key"], when, event["src_ip"], event["dest_ip"],
              event["protocol"], event["signature"], event["signature_id"],
              event["severity"], incident_id, now))
        return {"event_id": cursor.lastrowid, "incident_id": incident_id,
                "duplicate": False}


def get_recent_security_events(limit=100):
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT * FROM security_events ORDER BY id DESC LIMIT ?
        """, (max(1, min(int(limit), 200)),)).fetchall()
        return [dict(row) for row in rows]


initialize_database()
