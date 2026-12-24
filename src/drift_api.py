"""Local batch drift scoring. Only aggregate summaries enter SQLite."""
import csv
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from fastapi import APIRouter, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool
from src.drift_view import compare, read_batch

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / 'reports/psi_reference_training_v1.json'
DB = ROOT / 'data/drift_history.sqlite3'
router = APIRouter(prefix='/drift', tags=['Drift monitoring'])
LIMIT = 10 * 1024 * 1024


def history(record=None, limit=20):
    if record is None and not DB.exists():
        return []
    DB.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(DB, timeout=5)) as conn, conn:
        conn.execute('CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY AUTOINCREMENT, summary TEXT NOT NULL)')
        if record is not None:
            key = conn.execute('INSERT INTO runs(summary) VALUES (?)',
                               (json.dumps(record, allow_nan=False),)).lastrowid
            conn.execute('DELETE FROM runs WHERE id <= ?', (key-500,))
            return key
        return [dict(id=i, **json.loads(s)) for i,s in conn.execute(
            'SELECT id,summary FROM runs ORDER BY id DESC LIMIT ?', (limit,))]


def score(payload, save):
    try:
        raw = SPEC.read_bytes()
        spec = json.loads(raw)
        if not spec.get('features') or spec['smoothing']['pseudocount_per_category'] <= 0:
            raise ValueError
    except (OSError, KeyError, AttributeError, TypeError, ValueError) as exc:
        raise HTTPException(503, 'Missing or invalid PSI reference') from exc
    try:
        frame = read_batch(payload, spec)
    except (ValueError, csv.Error) as exc:
        raise HTTPException(422, 'Expected a UTF-8 feature-only CSV matching the reference, with 1 to 10,000 rows.') from exc
    table, report = compare(frame, spec)
    scores = table.dropna(subset=['PSI'])
    summary = dict(created_at_utc=report['created_at_utc'], source='CSV upload',
                   reference_sha256=hashlib.sha256(raw).hexdigest(),
                   smoothing=spec['smoothing']['pseudocount_per_category'],
                   flows=len(frame), psi_features=len(scores),
                   invalid_cells=int(table.invalid.sum()),
                   constants_with_novelty=int((table.novelty.astype(float)>0).sum()),
                   max_psi=float(scores.PSI.max()) if len(scores) else None,
                   top_feature=scores.feature.iloc[0] if len(scores) else None)
    report.update(source='Upload CSV', reference_sha256=summary['reference_sha256'],
                  smoothing=spec['smoothing'])
    return dict(id=history(summary) if save else None, summary=summary, report=report)


@router.post('/score')
async def score_csv(request: Request, save: bool=False):
    """Send raw UTF-8 text/csv. Use save=true to retain only a summary."""
    if request.headers.get('content-type','').split(';')[0].strip().lower() != 'text/csv':
        raise HTTPException(415,'Send raw text/csv')
    data = bytearray()
    async for chunk in request.stream():
        if len(data)+len(chunk)>LIMIT:
            raise HTTPException(413,'CSV exceeds 10 MiB')
        data.extend(chunk)
    return await run_in_threadpool(score,bytes(data),save)


@router.get('/history')
def recent(limit: int=Query(20,ge=1,le=100)):
    """Newest saved summaries first. Demo files are also recorded as CSV uploads."""
    return history(limit=limit)
