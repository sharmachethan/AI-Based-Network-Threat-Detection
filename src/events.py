"""Validate the supported Suricata EVE alert subset.

EVE flow, DNS, HTTP and other event types are not model feature records.
Only normalized alert metadata is stored; payloads are not retained.
"""

import hashlib
import ipaddress
import json
from datetime import datetime, timezone


def normalize_eve_alert(raw):
    if not isinstance(raw, dict) or raw.get("event_type") != "alert":
        raise ValueError("Expected a Suricata EVE alert event")
    alert = raw.get("alert")
    if not isinstance(alert, dict):
        raise ValueError("Alert details are required")
    try:
        observed = datetime.fromisoformat(str(raw["timestamp"]).replace("Z", "+00:00"))
        if observed.tzinfo is None:
            raise ValueError("Timestamp must include a timezone")
        event_at = observed.astimezone(timezone.utc).isoformat()
        src_ip = str(ipaddress.ip_address(raw["src_ip"]))
        dest_ip = (str(ipaddress.ip_address(raw["dest_ip"]))
                   if raw.get("dest_ip") else "")
        signature = alert["signature"]
        if not isinstance(signature, str) or not 1 <= len(signature) <= 500:
            raise ValueError("Alert signature must contain 1 to 500 characters")
        severity = alert["severity"]
        if isinstance(severity, bool) or not isinstance(severity, int) or not 1 <= severity <= 4:
            raise ValueError("Alert severity must be an integer from 1 to 4")
        signature_id = alert.get("signature_id", 0)
        if isinstance(signature_id, bool) or not isinstance(signature_id, int) or signature_id < 0:
            raise ValueError("signature_id must be a nonnegative integer")
        flow_id = raw.get("flow_id", "")
        if len(str(flow_id)) > 100:
            raise ValueError("flow_id is too long")
        protocol = raw.get("proto", "")
        if not isinstance(protocol, str) or len(protocol) > 30:
            raise ValueError("proto must be a short string")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid EVE alert: {exc}") from exc
    # Stable key for replay deduplication. Distinct timestamps/signatures within
    # the same flow remain separate alerts.
    identity = [event_at, src_ip, dest_ip, protocol, str(flow_id),
                signature_id, signature, severity]
    event_key = hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()
    return {"event_key": event_key, "event_at": event_at, "src_ip": src_ip,
            "dest_ip": dest_ip, "protocol": protocol, "signature": signature,
            "signature_id": signature_id, "severity": severity}
