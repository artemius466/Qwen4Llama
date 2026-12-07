import json
import sqlite3
import time

from .common import canonical, fingerprint


class Store:
    def __init__(self, path, identity):
        self.experiment = fingerprint(identity)
        self.connection = sqlite3.connect(path, timeout=30)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS experiments (
                id TEXT PRIMARY KEY, identity TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS attempts (
                id TEXT PRIMARY KEY, experiment TEXT NOT NULL, recipe TEXT NOT NULL,
                outcome TEXT NOT NULL, result TEXT NOT NULL, updated REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS outcomes_by_experiment ON attempts(experiment, outcome);
            CREATE TABLE IF NOT EXISTS trials (
                id TEXT PRIMARY KEY, experiment TEXT NOT NULL, recipe TEXT NOT NULL,
                effective TEXT NOT NULL, result TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS quality (
                trial TEXT NOT NULL, fixture TEXT NOT NULL, answer TEXT NOT NULL,
                passed INTEGER NOT NULL, PRIMARY KEY (trial, fixture)
            );
            CREATE TABLE IF NOT EXISTS audits (
                id TEXT PRIMARY KEY, evidence TEXT NOT NULL
            );
        """)
        with self.connection:
            self.connection.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)",
                                    (self.experiment, canonical(identity)))
            self.connection.execute("UPDATE attempts SET outcome='interrupted' WHERE experiment=? AND outcome='running'",
                                    (self.experiment,))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.connection.close()

    def key(self, recipe):
        return fingerprint([self.experiment, recipe])

    def lookup(self, recipe):
        row = self.connection.execute("SELECT outcome,result FROM attempts WHERE id=?", (self.key(recipe),)).fetchone()
        if row:
            return {"outcome": row[0], **json.loads(row[1])}
        return None

    def effective(self, recipe, effective):
        identity = {key: value for key, value in recipe.items() if key != "profile"}
        trial = self.key([identity, effective])
        row = self.connection.execute("SELECT result FROM trials WHERE id=?", (trial,)).fetchone()
        return trial, json.loads(row[0]) if row else None

    def record(self, recipe, outcome, result, trial=None, effective=None):
        with self.connection:
            self.connection.execute("INSERT OR REPLACE INTO attempts VALUES (?,?,?,?,?,?)",
                                    (self.key(recipe), self.experiment, canonical(recipe), outcome, canonical(result), time.time()))
            if outcome in {"ok", "quality-failure"} and trial:
                # The attempt and stable trial stay consistent across interruption.
                self.connection.execute("INSERT OR IGNORE INTO trials VALUES (?,?,?,?,?)",
                                        (trial, self.experiment, canonical(recipe), canonical(effective), canonical(result)))
                self.connection.executemany("INSERT OR IGNORE INTO quality VALUES (?,?,?,?)", [
                    (trial, name, item["answer"], item["pass"]) for name, item in result.get("quality", {}).items()
                ])

    def audit(self, identity, evidence=None):
        key = self.key(identity)
        if evidence is not None:
            with self.connection:
                self.connection.execute("INSERT OR REPLACE INTO audits VALUES (?,?)", (key, canonical(evidence)))
            return evidence
        row = self.connection.execute("SELECT evidence FROM audits WHERE id=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def attempts(self):
        rows = self.connection.execute("SELECT recipe,outcome,result FROM attempts WHERE experiment=? ORDER BY updated",
                                       (self.experiment,))
        return [{"recipe": json.loads(recipe), "outcome": outcome, **json.loads(result)}
                for recipe, outcome, result in rows]
