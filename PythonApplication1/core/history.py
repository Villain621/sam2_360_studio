"""SQLite task journal. Image bytes stay in the existing backup folders."""
import json
import os
import sqlite3
from pathlib import Path

from config import ProcessConfig, SUPPORTED_EXTENSIONS
from core.restore import Replacement
from core.task_scheduler import TaskRecord


class History:
    def __init__(self, path):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), timeout=1)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created TEXT DEFAULT (datetime('now','localtime')),
                updated TEXT DEFAULT (datetime('now','localtime')),
                directory TEXT NOT NULL, folder_key TEXT NOT NULL, model TEXT NOT NULL,
                total INTEGER NOT NULL, status TEXT NOT NULL,
                stage TEXT DEFAULT '', error TEXT DEFAULT '', progress INTEGER DEFAULT 0,
                backup TEXT DEFAULT '', written INTEGER DEFAULT 0,
                valid INTEGER DEFAULT 1, manifest TEXT DEFAULT '[]', log TEXT DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS folders ON tasks(folder_key);
        """)

    def register(self, task):
        with self.db:
            return self.db.execute("""
                INSERT INTO tasks(directory,folder_key,model,total,status)
                VALUES(?,?,?,?,?)
            """, (task.directory, task.directory_key, task.config.local_checkpoint or
                  task.config.model_id, len(task.files), task.status)).lastrowid

    def started(self, task):
        with self.db:
            self.db.execute("UPDATE tasks SET valid=0 WHERE folder_key=? AND id<?",
                            (task.directory_key, task.id))
            self.db.execute("UPDATE tasks SET status='running' WHERE id=?", (task.id,))

    def save(self, task):
        manifest = [(r.name, r.original.hex(), r.output.hex()) for r in task.replacements]
        with self.db:
            self.db.execute("""
                UPDATE tasks SET updated=datetime('now','localtime'), status=?, stage=?,
                error=?, progress=?, backup=?, written=?, valid=valid AND ?, manifest=?, log=?
                WHERE id=?
            """, (task.status, task.stage, task.error, task.progress, task.backup_dir,
                  len(manifest), task.results_valid, json.dumps(manifest, ensure_ascii=False),
                  "\n".join(task.logs), task.id))

    def rows(self):
        return self.db.execute("""
            SELECT id, created, updated, directory, folder_key, status, backup, total,
                   written, valid, model, stage, error
            FROM tasks WHERE status IN ('completed','failed','cancelled','restored')
            ORDER BY id DESC
        """).fetchall()

    def log(self, number):
        return self.db.execute("SELECT log FROM tasks WHERE id=?", (number,)).fetchone()[0]

    def load(self, number):
        row = self.db.execute("SELECT * FROM tasks WHERE id=?", (number,)).fetchone()
        if not row or not row["valid"] or row["status"] not in ("completed","failed","cancelled"):
            raise ValueError("该记录已失效或已撤销")
        task = TaskRecord(number, ProcessConfig(row["directory"]), (), 0,
                          status=row["status"], stage=row["stage"], error=row["error"],
                          progress=row["progress"], backup_dir=row["backup"])
        task.logs.extend(row["log"].splitlines())
        task.replacements = tuple(Replacement(name, bytes.fromhex(old), bytes.fromhex(new))
                                  for name, old, new in json.loads(row["manifest"]))
        names = {os.path.normcase(r.name) for r in task.replacements}
        if (not task.replacements or len(names) != len(task.replacements)
                or len(names) != row["written"] or task.directory_key != row["folder_key"]
                or any(Path(n).suffix.lower() not in SUPPORTED_EXTENSIONS for n in names)):
            raise ValueError("还原清单或目录无效")
        return task
