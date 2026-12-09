"""SQLite repository. Each operation closes its connection; writes are atomic."""
from contextlib import contextmanager
from dataclasses import asdict
from datetime import date, datetime, timezone
import json
from pathlib import Path
import sqlite3
import re
from uuid import uuid4

from wardrobe.clock import today
from wardrobe.models import Item, Recommendation, Request, Wear, valid_structure


def encode(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


class Repository:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS items (
                    id TEXT PRIMARY KEY, payload TEXT NOT NULL,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS logs (
                    id TEXT PRIMARY KEY, token TEXT UNIQUE NOT NULL,
                    signature TEXT NOT NULL, items_json TEXT NOT NULL,
                    request_json TEXT NOT NULL, score REAL NOT NULL,
                    components_json TEXT NOT NULL, reasons_json TEXT NOT NULL,
                    engine TEXT NOT NULL, created_at TEXT NOT NULL,
                    worn_on TEXT, feedback INTEGER CHECK (feedback IN (-1, 0, 1)),
                    note TEXT NOT NULL DEFAULT ''
                );
                CREATE UNIQUE INDEX IF NOT EXISTS one_wear_per_day
                    ON logs(signature, worn_on) WHERE worn_on IS NOT NULL;
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                PRAGMA user_version=1;
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def list_items(self) -> list[Item]:
        with self.connect() as db:
            return [Item.from_dict(json.loads(row["payload"])) for row in db.execute("SELECT payload FROM items ORDER BY id")]

    def add_item(self, item: Item):
        now = datetime.now(timezone.utc).isoformat()
        try:
            with self.connect() as db:
                db.execute("INSERT INTO items VALUES (?, ?, ?, ?)", (item.id, encode(item.to_dict()), now, now))
        except sqlite3.IntegrityError as error:
            raise ValueError(f"ID {item.id} đã tồn tại. Hãy dùng ID khác.") from error

    def add_item_auto(self, attributes: dict) -> Item:
        """Allocate an immutable, non-reused readable ID and insert atomically."""
        prefixes = {"top": "A", "pants": "Q", "skirt": "V", "dress": "D", "shoes": "G", "jacket": "K"}
        prefix = prefixes.get(attributes.get("category"))
        if not prefix:
            raise ValueError("Cần chọn loại quần áo trước khi lưu.")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            setting = "id_sequence:" + prefix
            row = db.execute("SELECT value FROM settings WHERE key=?", (setting,)).fetchone()
            last = int(row["value"]) if row else 0
            # Include legacy IDs and historical deleted items on first allocation.
            identifiers = [row["id"] for row in db.execute("SELECT id FROM items")]
            if row is None:
                identifiers += [item_id for log in db.execute("SELECT signature FROM logs") for item_id in json.loads(log["signature"])]
            for identifier in identifiers:
                match = re.fullmatch(prefix + r"(\d+)", identifier)
                if match:
                    last = max(last, int(match.group(1)))
            next_value = last + 1
            item = Item.from_dict({**attributes, "id": f"{prefix}{next_value:04d}"})
            now = datetime.now(timezone.utc).isoformat()
            db.execute("INSERT INTO items VALUES (?, ?, ?, ?)", (item.id, encode(item.to_dict()), now, now))
            db.execute("INSERT INTO settings VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (setting, str(next_value)))
        return item

    def update_item(self, item: Item):
        with self.connect() as db:
            cursor = db.execute("UPDATE items SET payload=?, updated_at=? WHERE id=?",
                                (encode(item.to_dict()), datetime.now(timezone.utc).isoformat(), item.id))
            if cursor.rowcount != 1:
                raise ValueError("Món đồ không còn trong tủ. Hãy tải lại trang.")

    def delete_item(self, item_id: str):
        with self.connect() as db:
            db.execute("DELETE FROM items WHERE id=?", (item_id,))

    def seed_demo(self, items: list[Item]):
        with self.connect() as db:
            if db.execute("SELECT value FROM settings WHERE key='demo_seeded'").fetchone():
                return
            now = datetime.now(timezone.utc).isoformat()
            for item in items:
                db.execute("INSERT OR IGNORE INTO items VALUES (?, ?, ?, ?)", (item.id, encode(item.to_dict()), now, now))
            db.execute("INSERT INTO settings VALUES ('demo_seeded', 'true')")

    @staticmethod
    def validate_log(feedback: int | None, worn_on: date | None, note: str):
        if feedback not in (None, -1, 0, 1):
            raise ValueError("Phản hồi không hợp lệ.")
        if worn_on and worn_on > today():
            raise ValueError("Ngày đã mặc không được ở tương lai.")
        if len(note) > 2000:
            raise ValueError("Ghi chú tối đa 2.000 ký tự.")

    def save_log(self, outfit: Recommendation, request: Request, feedback: int | None = None,
                 note: str = "", worn_on: date | None = None, token: str | None = None) -> str:
        self.validate_log(feedback, worn_on, note)
        if feedback is None and not note.strip() and worn_on is None:
            raise ValueError("Hãy chọn phản hồi, ghi chú hoặc đánh dấu đã mặc trước khi lưu.")
        if not valid_structure(outfit.items):
            raise ValueError("Cấu trúc outfit không hợp lệ.")
        log_id = uuid4().hex
        try:
            with self.connect() as db:
                # Lock before rechecking snapshots to prevent a concurrent wardrobe edit.
                db.execute("BEGIN IMMEDIATE")
                for item in outfit.items:
                    row = db.execute("SELECT payload FROM items WHERE id=?", (item.id,)).fetchone()
                    if not row or Item.from_dict(json.loads(row["payload"])) != item or item.status != "clean":
                        raise ValueError("Tủ đồ đã thay đổi hoặc có món không còn khả dụng. Hãy tạo gợi ý mới.")
                db.execute("""INSERT INTO logs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", (
                    log_id, token or uuid4().hex, encode(outfit.signature),
                    encode([item.to_dict() for item in outfit.items]), encode(asdict(request)), outfit.score,
                    encode(outfit.components), encode(outfit.reasons), outfit.engine,
                    datetime.now(timezone.utc).isoformat(), worn_on.isoformat() if worn_on else None, feedback, note.strip()))
        except sqlite3.IntegrityError as error:
            raise ValueError("Outfit này đã được lưu, hoặc đã được đánh dấu mặc trong cùng ngày. Hãy sửa tại Lịch sử.") from error
        return log_id

    def list_logs(self) -> list[dict]:
        with self.connect() as db:
            rows = db.execute("SELECT * FROM logs ORDER BY COALESCE(worn_on, substr(created_at, 1, 10)) DESC, created_at DESC").fetchall()
        logs = []
        for row in rows:
            entry = dict(row)
            entry["items"] = [Item.from_dict(value) for value in json.loads(entry.pop("items_json"))]
            for name in ("request", "components", "reasons"):
                entry[name] = json.loads(entry.pop(f"{name}_json"))
            entry["worn_on"] = date.fromisoformat(entry["worn_on"]) if entry["worn_on"] else None
            logs.append(entry)
        return logs

    def wear_history(self) -> list[Wear]:
        with self.connect() as db:
            return [Wear(tuple(json.loads(row["signature"])), date.fromisoformat(row["worn_on"]))
                    for row in db.execute("SELECT signature, worn_on FROM logs WHERE worn_on IS NOT NULL")]

    def update_log(self, log_id: str, feedback: int | None, note: str, worn_on: date | None):
        self.validate_log(feedback, worn_on, note)
        try:
            with self.connect() as db:
                cursor = db.execute("UPDATE logs SET feedback=?, note=?, worn_on=? WHERE id=?",
                                    (feedback, note.strip(), worn_on.isoformat() if worn_on else None, log_id))
                if cursor.rowcount != 1:
                    raise ValueError("Bản ghi lịch sử không còn tồn tại.")
        except sqlite3.IntegrityError as error:
            raise ValueError("Outfit đã có bản ghi mặc trong ngày này.") from error

    def delete_log(self, log_id: str):
        with self.connect() as db:
            db.execute("DELETE FROM logs WHERE id=?", (log_id,))
