"""
SQL Server connector for AI Co-Scientist persistent storage.

NOT yet integrated into the main pipeline — this module is ready to be wired in.

Requires in .env:
  SQLSERVER_SERVER=localhost
  SQLSERVER_DATABASE=co_scientist
  SQLSERVER_USERNAME=sa
  SQLSERVER_PASSWORD=your_password
  SQLSERVER_DRIVER=ODBC Driver 17 for SQL Server   # or ODBC Driver 18

Alternatively, set a full connection string:
  SQLSERVER_CONNECTION_STRING=DRIVER={ODBC Driver 17 for SQL Server};SERVER=...;DATABASE=...;UID=...;PWD=...

Install requirements:
  pip install pyodbc
"""

import os
import json
import logging
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Optional

logger = logging.getLogger("aicoscientist")

try:
    import pyodbc
    _PYODBC_AVAILABLE = True
except ImportError:
    _PYODBC_AVAILABLE = False
    logger.warning("pyodbc not installed. SQL Server features disabled. Run: pip install pyodbc")


# ---------------------------------------------------------------------------
# Connection helper
# ---------------------------------------------------------------------------

class SQLServerDB:
    """Manages connection and CRUD operations against the SQL Server database."""

    def __init__(self, connection_string: Optional[str] = None):
        self._conn_str = connection_string or self._build_conn_str()
        self._connection: Optional["pyodbc.Connection"] = None

    @staticmethod
    def _build_conn_str() -> str:
        full = os.getenv("SQLSERVER_CONNECTION_STRING")
        if full:
            return full
        server   = os.getenv("SQLSERVER_SERVER",   "localhost")
        database = os.getenv("SQLSERVER_DATABASE",  "co_scientist")
        username = os.getenv("SQLSERVER_USERNAME",  "sa")
        password = os.getenv("SQLSERVER_PASSWORD",  "")
        driver   = os.getenv("SQLSERVER_DRIVER",    "ODBC Driver 17 for SQL Server")
        return (
            f"DRIVER={{{driver}}};"
            f"SERVER={server};"
            f"DATABASE={database};"
            f"UID={username};"
            f"PWD={password};"
            "TrustServerCertificate=yes;"
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def connect(self) -> bool:
        if not _PYODBC_AVAILABLE:
            logger.error("Cannot connect: pyodbc package missing.")
            return False
        try:
            self._connection = pyodbc.connect(self._conn_str, autocommit=False)
            logger.info("Connected to SQL Server.")
            return True
        except Exception as e:
            logger.error(f"SQL Server connection failed: {e}")
            return False

    def close(self):
        if self._connection:
            self._connection.close()
            self._connection = None

    def is_connected(self) -> bool:
        if not self._connection:
            return False
        try:
            self._connection.cursor().execute("SELECT 1")
            return True
        except Exception:
            return False

    @contextmanager
    def _cursor(self):
        """Yield a cursor; commit on success, rollback on error."""
        if not self.is_connected():
            raise RuntimeError("Not connected to SQL Server. Call connect() first.")
        cur = self._connection.cursor()
        try:
            yield cur
            self._connection.commit()
        except Exception:
            self._connection.rollback()
            raise
        finally:
            cur.close()

    def health_check(self) -> dict:
        if not self.is_connected():
            return {"connected": False}
        try:
            with self._cursor() as cur:
                cur.execute(
                    "SELECT TABLE_NAME FROM INFORMATION_SCHEMA.TABLES "
                    "WHERE TABLE_TYPE = 'BASE TABLE'"
                )
                tables = [r[0] for r in cur.fetchall()]
            return {"connected": True, "tables": tables}
        except Exception as e:
            return {"connected": True, "error": str(e)}

    # ------------------------------------------------------------------
    # ResearchSession
    # ------------------------------------------------------------------

    def create_session(self) -> str:
        """Insert a new session and return its session_id."""
        sid = str(uuid.uuid4())
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO ResearchSessions (session_id) VALUES (?)", sid
            )
        logger.info(f"Session created: {sid}")
        return sid

    def update_session_status(self, session_id: str, status: str):
        with self._cursor() as cur:
            cur.execute(
                "UPDATE ResearchSessions SET status = ? WHERE session_id = ?",
                status, session_id,
            )

    # ------------------------------------------------------------------
    # ResearchGoal
    # ------------------------------------------------------------------

    def save_research_goal(self, session_id: str, goal) -> str:
        """
        Persist a ResearchGoal object. Returns goal_id (new UNIQUEIDENTIFIER).
        `goal` is the app.models.ResearchGoal instance.
        """
        gid = str(uuid.uuid4())
        with self._cursor() as cur:
            cur.execute(
                """
                INSERT INTO ResearchGoals
                  (goal_id, session_id, description, llm_model, provider,
                   num_hypotheses, generation_temperature, reflection_temperature,
                   elo_k_factor, top_k_hypotheses)
                VALUES (?,?,?,?,?,?,?,?,?,?)
                """,
                gid,
                session_id,
                goal.description,
                goal.llm_model,
                goal.provider,
                goal.num_hypotheses,
                goal.generation_temperature,
                goal.reflection_temperature,
                goal.elo_k_factor,
                goal.top_k_hypotheses,
            )
        logger.info(f"ResearchGoal saved: {gid}")
        return gid

    # ------------------------------------------------------------------
    # CycleRun
    # ------------------------------------------------------------------

    def start_cycle(self, goal_id: str, iteration_number: int) -> str:
        """Record the start of a cycle. Returns cycle_id."""
        cid = str(uuid.uuid4())
        with self._cursor() as cur:
            cur.execute(
                """
                INSERT INTO CycleRuns (cycle_id, goal_id, iteration_number, status)
                VALUES (?, ?, ?, 'running')
                """,
                cid, goal_id, iteration_number,
            )
        return cid

    def complete_cycle(self, cycle_id: str, status: str = "completed"):
        with self._cursor() as cur:
            cur.execute(
                """
                UPDATE CycleRuns
                SET completed_at = GETDATE(), status = ?
                WHERE cycle_id = ?
                """,
                status, cycle_id,
            )

    # ------------------------------------------------------------------
    # Hypothesis
    # ------------------------------------------------------------------

    def save_hypothesis(self, hypothesis, goal_id: str, cycle_id: Optional[str] = None):
        """
        Upsert a Hypothesis object into SQL Server.
        `hypothesis` is the app.models.Hypothesis instance.
        """
        with self._cursor() as cur:
            cur.execute(
                """
                MERGE INTO Hypotheses AS target
                USING (SELECT ? AS hypothesis_id) AS source
                  ON target.hypothesis_id = source.hypothesis_id
                WHEN MATCHED THEN
                  UPDATE SET
                    title              = ?,
                    text               = ?,
                    elo_score          = ?,
                    novelty_review     = ?,
                    feasibility_review = ?,
                    review_comments    = ?,
                    references_list    = ?,
                    is_active          = ?,
                    updated_at         = GETDATE()
                WHEN NOT MATCHED THEN
                  INSERT (hypothesis_id, goal_id, cycle_id, title, text,
                          elo_score, novelty_review, feasibility_review,
                          review_comments, references_list, is_active, iteration_number)
                  VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                # USING
                hypothesis.hypothesis_id,
                # UPDATE
                hypothesis.title,
                hypothesis.text,
                hypothesis.elo_score,
                hypothesis.novelty_review,
                hypothesis.feasibility_review,
                json.dumps(hypothesis.review_comments),
                json.dumps(hypothesis.references),
                1 if hypothesis.is_active else 0,
                # INSERT
                hypothesis.hypothesis_id,
                goal_id,
                cycle_id,
                hypothesis.title,
                hypothesis.text,
                hypothesis.elo_score,
                hypothesis.novelty_review,
                hypothesis.feasibility_review,
                json.dumps(hypothesis.review_comments),
                json.dumps(hypothesis.references),
                1 if hypothesis.is_active else 0,
                1,  # iteration_number default
            )
            # Save parent relationships
            for pid in (hypothesis.parent_ids or []):
                cur.execute(
                    """
                    IF NOT EXISTS (
                        SELECT 1 FROM HypothesisParents
                        WHERE child_id = ? AND parent_id = ?
                    )
                    INSERT INTO HypothesisParents (child_id, parent_id) VALUES (?, ?)
                    """,
                    hypothesis.hypothesis_id, pid,
                    hypothesis.hypothesis_id, pid,
                )

    def save_all_hypotheses(self, context_memory, goal_id: str, cycle_id: Optional[str] = None):
        """Batch-save all hypotheses from a ContextMemory instance."""
        for h in context_memory.hypotheses.values():
            self.save_hypothesis(h, goal_id, cycle_id)
        logger.info(f"Saved {len(context_memory.hypotheses)} hypotheses for goal {goal_id}")

    # ------------------------------------------------------------------
    # TournamentResult
    # ------------------------------------------------------------------

    def save_tournament_result(
        self,
        cycle_id: str,
        winner_id: str,
        loser_id: str,
        winner_elo_before: float,
        loser_elo_before: float,
        winner_elo_after: float,
        loser_elo_after: float,
    ):
        with self._cursor() as cur:
            cur.execute(
                """
                INSERT INTO TournamentResults
                  (cycle_id, winner_id, loser_id,
                   winner_elo_before, loser_elo_before,
                   winner_elo_after, loser_elo_after)
                VALUES (?,?,?,?,?,?,?)
                """,
                cycle_id, winner_id, loser_id,
                winner_elo_before, loser_elo_before,
                winner_elo_after, loser_elo_after,
            )

    # ------------------------------------------------------------------
    # MetaReview
    # ------------------------------------------------------------------

    def save_meta_review(self, cycle_id: str, meta_review: dict):
        """
        `meta_review` keys expected: summary, critique, next_steps, top_hypotheses
        """
        top_ids = [h.get("id", "") for h in meta_review.get("top_hypotheses", [])]
        with self._cursor() as cur:
            cur.execute(
                """
                INSERT INTO MetaReviews
                  (cycle_id, summary, critique, next_steps, top_hypothesis_ids)
                VALUES (?,?,?,?,?)
                """,
                cycle_id,
                meta_review.get("summary", ""),
                meta_review.get("critique", ""),
                json.dumps(meta_review.get("next_steps", [])),
                json.dumps(top_ids),
            )

    # ------------------------------------------------------------------
    # ArxivPaper
    # ------------------------------------------------------------------

    def save_arxiv_paper(self, paper: dict) -> str:
        """
        Upsert an arXiv paper. `paper` matches ArxivPaper Pydantic schema dict.
        Returns paper_id.
        """
        with self._cursor() as cur:
            cur.execute(
                "SELECT paper_id FROM ArxivPapers WHERE arxiv_id = ?",
                paper["arxiv_id"],
            )
            row = cur.fetchone()
            if row:
                return str(row[0])

            pid = str(uuid.uuid4())
            cur.execute(
                """
                INSERT INTO ArxivPapers
                  (paper_id, arxiv_id, title, abstract, authors,
                   primary_category, published_date, pdf_url, arxiv_url)
                VALUES (?,?,?,?,?,?,?,?,?)
                """,
                pid,
                paper.get("arxiv_id"),
                paper.get("title"),
                paper.get("abstract"),
                json.dumps(paper.get("authors", [])),
                paper.get("primary_category"),
                paper.get("published"),
                paper.get("pdf_url"),
                paper.get("arxiv_url"),
            )
        return pid

    def link_hypothesis_paper(self, hypothesis_id: str, paper_id: str):
        with self._cursor() as cur:
            cur.execute(
                """
                IF NOT EXISTS (
                    SELECT 1 FROM HypothesisPapers
                    WHERE hypothesis_id = ? AND paper_id = ?
                )
                INSERT INTO HypothesisPapers (hypothesis_id, paper_id) VALUES (?, ?)
                """,
                hypothesis_id, paper_id,
                hypothesis_id, paper_id,
            )

    # ------------------------------------------------------------------
    # Concepts
    # ------------------------------------------------------------------

    def save_concept(self, name: str) -> str:
        """Upsert a concept and return its concept_id."""
        with self._cursor() as cur:
            cur.execute("SELECT concept_id FROM Concepts WHERE name = ?", name)
            row = cur.fetchone()
            if row:
                return str(row[0])
            cid = str(uuid.uuid4())
            cur.execute(
                "INSERT INTO Concepts (concept_id, name) VALUES (?, ?)", cid, name
            )
        return cid

    def link_goal_concept(self, goal_id: str, concept_name: str):
        cid = self.save_concept(concept_name)
        with self._cursor() as cur:
            cur.execute(
                """
                IF NOT EXISTS (
                    SELECT 1 FROM GoalConcepts WHERE goal_id = ? AND concept_id = ?
                )
                INSERT INTO GoalConcepts (goal_id, concept_id) VALUES (?, ?)
                """,
                goal_id, cid, goal_id, cid,
            )

    # ------------------------------------------------------------------
    # Fetch unsynced hypotheses (for GraphRAG sync)
    # ------------------------------------------------------------------

    def get_unsynced_hypotheses(self, limit: int = 100) -> list[dict]:
        """
        Return hypotheses not yet pushed to Neo4j.
        Used by db_sync.py to identify what needs syncing.
        """
        with self._cursor() as cur:
            cur.execute(
                """
                SELECT h.hypothesis_id, h.title, h.text, h.elo_score,
                       h.novelty_review, h.feasibility_review,
                       h.is_active, h.goal_id
                FROM Hypotheses h
                WHERE h.synced_to_neo4j = 0
                ORDER BY h.created_at
                OFFSET 0 ROWS FETCH NEXT ? ROWS ONLY
                """,
                limit,
            )
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def mark_synced_to_neo4j(self, hypothesis_ids: list[str]):
        """Mark hypotheses as synced after Neo4j write succeeds."""
        if not hypothesis_ids:
            return
        placeholders = ",".join("?" * len(hypothesis_ids))
        with self._cursor() as cur:
            cur.execute(
                f"UPDATE Hypotheses SET synced_to_neo4j = 1 WHERE hypothesis_id IN ({placeholders})",
                *hypothesis_ids,
            )


# ---------------------------------------------------------------------------
# Module-level singleton (lazy init)
# ---------------------------------------------------------------------------

_db_instance: Optional[SQLServerDB] = None


def get_db() -> SQLServerDB:
    """Return the module-level DB singleton, creating it on first call."""
    global _db_instance
    if _db_instance is None:
        _db_instance = SQLServerDB()
    return _db_instance
