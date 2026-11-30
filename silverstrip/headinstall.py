"""Persistence for photoelectric stop-frame head install sheets.

An install sheet binds chosen main/secondary mounting holes, their green
lamp thresholds, the per-frame two-head reading table and the trial-run
verdict rules to one whole-strip negative capture.  Sheets are stored as
JSON text blobs in the workspace's content-addressed evidence depot and
indexed in a dedicated table, so the next shift can list and reload the
exact sheet ("Save finding" / 选回原单) without altering any image data.
"""

from dataclasses import dataclass
import json
from uuid import uuid4

from .store import json_text
from .values import InputError, boolean, integer, mapping, now_iso, record_id, sequence, text_value


SCHEMA = """
CREATE TABLE IF NOT EXISTS head_install(
  id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL REFERENCES workspace(id),
  capture_id TEXT NOT NULL REFERENCES capture(id),
  title TEXT NOT NULL, blob_hash TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS head_install_by_workspace ON head_install(workspace_id);
"""

HEAD_INSTALL_BLOB_LIMIT = 2 * 1024**2
MAX_HOLES = 24
MAX_FRAMES = 12
MAX_GATE_SHIFTS = 12


def ensure_schema(store):
    with store.transaction() as conn:
        conn.executescript(SCHEMA)


@dataclass(frozen=True)
class InstallSheetHandle:
    id: str
    workspace_id: str
    capture_id: str
    title: str
    blob_hash: str
    created_at: str

    def public(self):
        return {
            "id": self.id, "workspace_id": self.workspace_id,
            "capture_id": self.capture_id, "title": self.title,
            "blob_hash": self.blob_hash, "created_at": self.created_at,
        }


def _validate_hole(item):
    data = mapping(item, "Mounting hole")
    line = text_value(data.get("line"), "Head line", 12)
    if line not in ("main", "sub"):
        raise InputError("Head line must be 'main' or 'sub'.")
    return {
        "line": line,
        "hole_id": text_value(data.get("hole_id"), "Hole id", 40),
        "dx": integer(data.get("dx"), "Horizontal offset", -2000, 2000),
        "dy": integer(data.get("dy"), "Vertical offset", -2000, 2000),
        "drill": boolean(data.get("drill", False), "New-drill flag"),
    }


def _validate_frame_anchor(item):
    data = sequence(item, "Frame anchor", 2, 2)
    return [integer(data[0], "Anchor x", 0, 4095), integer(data[1], "Anchor y", 0, 4095)]


def validate_sheet(payload):
    data = mapping(payload, "Install sheet")
    title = text_value(data.get("title", "Photoelectric head install sheet"), "Sheet title", 120)
    anchors = [_validate_frame_anchor(item) for item in
               sequence(data.get("frame_anchors"), "Frame anchors", 1, MAX_FRAMES)]
    boxes = data.get("frame_boxes")
    if boxes is not None and len(sequence(boxes, "Frame boxes", 1, MAX_FRAMES)) != len(anchors):
        raise InputError("Frame boxes must match the frame anchors.")
    shifts = [integer(v, "Gate shift", -500, 500) for v in
              sequence(data.get("gate_shifts"), "Gate shifts", 1, MAX_GATE_SHIFTS)]
    holes = [_validate_hole(item) for item in
             sequence(data.get("holes"), "Mounting holes", 2, MAX_HOLES)]
    lines = {h["line"] for h in holes}
    if lines != {"main", "sub"}:
        raise InputError("Provide at least one hole on each of the main and secondary lines.")
    key_frame = integer(data.get("key_frame"), "Key frame index", 0, len(anchors) - 1)
    plan = mapping(data.get("plan"), "Adopted plan")
    for side in ("main", "sub"):
        if side not in plan or not isinstance(plan[side], dict):
            raise InputError(f"The plan must describe the adopted {side} head.")
    return {
        "title": title, "frame_anchors": anchors,
        "frame_boxes": boxes, "gate_shifts": shifts, "holes": holes,
        "key_frame": key_frame, "plan": plan,
        "extras": data.get("extras", {}),
    }


def save_sheet(store, workspace_id, capture_id, payload):
    workspace = store.find_workspace(workspace_id)
    capture = store.find_capture(capture_id, workspace["id"])
    clean = validate_sheet(payload)
    record = {
        "schema": "silverstrip-head-install-v1",
        "workspace_id": workspace["id"], "capture_id": capture.id,
        "sheet": clean,
    }
    encoded = json_text(record).encode("utf-8")
    digest = store.blobs.put(encoded, HEAD_INSTALL_BLOB_LIMIT)
    ensure_schema(store)
    sheet_id = uuid4().hex
    stamp = now_iso()
    with store.transaction() as conn:
        conn.execute(
            "INSERT INTO head_install VALUES (?,?,?,?,?,?)",
            (sheet_id, workspace["id"], capture.id, clean["title"], digest, stamp),
        )
    return InstallSheetHandle(sheet_id, workspace["id"], capture.id,
                              clean["title"], digest, stamp)


def list_sheets(store, workspace_id):
    store.find_workspace(workspace_id)
    ensure_schema(store)
    with store.connect() as conn:
        rows = conn.execute(
            "SELECT * FROM head_install WHERE workspace_id=? ORDER BY created_at DESC,id",
            (record_id(workspace_id, "survey"),),
        ).fetchall()
    return [InstallSheetHandle(**dict(row)) for row in rows]


def load_sheet(store, sheet_id):
    ensure_schema(store)
    key = record_id(sheet_id, "head install sheet")
    with store.connect() as conn:
        row = conn.execute("SELECT * FROM head_install WHERE id=?", (key,)).fetchone()
    if row is None:
        from .store import MissingRecord
        raise MissingRecord("The saved head install sheet no longer exists.")
    handle = InstallSheetHandle(**dict(row))
    data = store.blobs.read(handle.blob_hash, HEAD_INSTALL_BLOB_LIMIT)
    return handle, json.loads(data)
