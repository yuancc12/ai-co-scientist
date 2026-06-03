"""
Sync layer: SQL Server → Neo4j GraphRAG

Architecture:
  SQL Server = 唯一的資料來源（Source of Truth）
  Neo4j      = 圖形搜索層，用於 GraphRAG 語義查詢

同步策略：
  - SQL Server 的 Hypotheses.synced_to_neo4j = 0 代表尚未同步
  - 呼叫 sync_pending_hypotheses() 即可將新資料推送到 Neo4j
  - 冪等（可重複執行，不會產生重複節點，因為 Neo4j 使用 MERGE）

典型呼叫時機（尚未串入主流程）：
  - 每次 CycleRun 完成後
  - 或由排程批次執行
"""

import logging
from typing import Optional

logger = logging.getLogger("aicoscientist")


def sync_pending_hypotheses(
    db=None,
    graphrag=None,
    batch_size: int = 50,
) -> dict:
    """
    Pull unsynced hypotheses from SQL Server and push them to Neo4j.

    Args:
        db:         SQLServerDB instance (uses singleton if None)
        graphrag:   Neo4jGraphRAG instance (uses singleton if None)
        batch_size: max hypotheses to sync per call

    Returns:
        {"synced": N, "failed": N, "skipped": N}
    """
    from .sqlserver_db import get_db
    from .neo4j_graphrag import get_graphrag

    db = db or get_db()
    graphrag = graphrag or get_graphrag()

    result = {"synced": 0, "failed": 0, "skipped": 0}

    if not db.is_connected():
        logger.warning("db_sync: SQL Server not connected, skipping.")
        result["skipped"] = -1
        return result

    if not graphrag.is_connected():
        logger.warning("db_sync: Neo4j not connected, skipping.")
        result["skipped"] = -1
        return result

    rows = db.get_unsynced_hypotheses(limit=batch_size)
    if not rows:
        logger.info("db_sync: No pending hypotheses to sync.")
        return result

    synced_ids = []
    for row in rows:
        try:
            # 1. 同步 ResearchGoal 節點（MERGE — 已存在就跳過）
            graphrag.store_research_goal(
                goal_id=str(row["goal_id"]),
                description=_fetch_goal_description(db, row["goal_id"]),
            )

            # 2. 同步 Hypothesis 節點 + embedding
            ok = graphrag.store_hypothesis(
                hypothesis_id=row["hypothesis_id"],
                title=row["title"],
                text=row["text"],
                elo_score=float(row["elo_score"] or 1200),
                novelty=row["novelty_review"] or "",
                feasibility=row["feasibility_review"] or "",
                goal_id=str(row["goal_id"]),
                parent_ids=_fetch_parent_ids(db, row["hypothesis_id"]),
                embed=True,
            )

            if ok:
                synced_ids.append(row["hypothesis_id"])
                result["synced"] += 1
            else:
                result["failed"] += 1

        except Exception as e:
            logger.error(f"db_sync: Failed to sync hypothesis {row['hypothesis_id']}: {e}")
            result["failed"] += 1

    # 批次標記為已同步
    if synced_ids:
        db.mark_synced_to_neo4j(synced_ids)
        logger.info(f"db_sync: Synced {len(synced_ids)} hypotheses to Neo4j.")

    return result


def sync_goal_concepts(goal_id: str, concepts: list[str], db=None, graphrag=None):
    """
    After concept extraction, save concepts to both SQL Server and Neo4j.

    Args:
        goal_id:  SQL Server goal UUID (str)
        concepts: list of concept name strings
    """
    from .sqlserver_db import get_db
    from .neo4j_graphrag import get_graphrag

    db = db or get_db()
    graphrag = graphrag or get_graphrag()

    for concept in concepts:
        # SQL Server
        if db.is_connected():
            try:
                db.link_goal_concept(goal_id, concept)
            except Exception as e:
                logger.error(f"db_sync: Failed to save concept '{concept}' to SQL Server: {e}")

    # Neo4j
    if graphrag.is_connected():
        graphrag.store_concepts_for_goal(goal_id, concepts)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _fetch_goal_description(db, goal_id) -> str:
    """Fetch description for a goal_id from SQL Server."""
    try:
        with db._cursor() as cur:
            cur.execute(
                "SELECT description FROM ResearchGoals WHERE goal_id = ?",
                str(goal_id),
            )
            row = cur.fetchone()
            return row[0] if row else ""
    except Exception:
        return ""


def _fetch_parent_ids(db, hypothesis_id: str) -> list[str]:
    """Fetch parent hypothesis IDs from SQL Server."""
    try:
        with db._cursor() as cur:
            cur.execute(
                "SELECT parent_id FROM HypothesisParents WHERE child_id = ?",
                hypothesis_id,
            )
            return [str(r[0]) for r in cur.fetchall()]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Convenience: full sync status report
# ---------------------------------------------------------------------------

def sync_status(db=None, graphrag=None) -> dict:
    """
    Return a summary of sync health for both databases.
    Useful for the Gradio UI or a health-check endpoint.
    """
    from .sqlserver_db import get_db
    from .neo4j_graphrag import get_graphrag

    db = db or get_db()
    graphrag = graphrag or get_graphrag()

    sql_health = db.health_check()
    neo4j_health = graphrag.health_check()

    pending_count = 0
    if sql_health.get("connected"):
        try:
            rows = db.get_unsynced_hypotheses(limit=1000)
            pending_count = len(rows)
        except Exception:
            pass

    return {
        "sqlserver": sql_health,
        "neo4j": neo4j_health,
        "pending_sync_count": pending_count,
    }
