"""
GraphRAG connector for local Neo4j instance.

NOT yet integrated into the main pipeline — this module is ready to be wired in.

Intended usage flow:
  1. User submits a research goal.
  2. Call `retrieve_context_for_goal()` to get relevant prior hypotheses + concepts.
  3. Pass the result as background context to GenerationAgent.

Requires in .env:
  NEO4J_URI=bolt://localhost:7687
  NEO4J_USERNAME=neo4j
  NEO4J_PASSWORD=your_password

Schema expected in Neo4j:
  Nodes:     ResearchGoal, Hypothesis, Concept, Paper
  Relations: GENERATED_FROM, EVOLVED_FROM, MENTIONS, REFERENCES, RELATED_CONCEPT

To create the vector index (run once in Neo4j Browser):
  CREATE VECTOR INDEX hypothesis_embeddings IF NOT EXISTS
  FOR (h:Hypothesis) ON (h.embedding)
  OPTIONS { indexConfig: { `vector.dimensions`: 384, `vector.similarity_function`: 'cosine' } }
"""

import os
import logging
from typing import Optional

logger = logging.getLogger("aicoscientist")

try:
    from neo4j import GraphDatabase, exceptions as neo4j_exceptions
    _NEO4J_AVAILABLE = True
except ImportError:
    _NEO4J_AVAILABLE = False
    logger.warning("neo4j package not installed. GraphRAG features disabled. Run: pip install neo4j")

try:
    from sentence_transformers import SentenceTransformer
    _ST_AVAILABLE = True
except ImportError:
    _ST_AVAILABLE = False


# ---------------------------------------------------------------------------
# Connection helper
# ---------------------------------------------------------------------------

class Neo4jGraphRAG:
    """Manages connection and queries to a local Neo4j GraphRAG knowledge base."""

    def __init__(
        self,
        uri: Optional[str] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        self._uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self._username = username or os.getenv("NEO4J_USERNAME", "neo4j")
        self._password = password or os.getenv("NEO4J_PASSWORD", "")
        self._driver = None
        self._embedder = None
        self._embedding_model_name = embedding_model

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def connect(self) -> bool:
        """Open the Neo4j driver. Returns True on success."""
        if not _NEO4J_AVAILABLE:
            logger.error("Cannot connect: neo4j package missing.")
            return False
        try:
            self._driver = GraphDatabase.driver(
                self._uri, auth=(self._username, self._password)
            )
            self._driver.verify_connectivity()
            logger.info(f"Connected to Neo4j at {self._uri}")
            return True
        except Exception as e:
            logger.error(f"Neo4j connection failed: {e}")
            self._driver = None
            return False

    def close(self):
        if self._driver:
            self._driver.close()
            self._driver = None

    def is_connected(self) -> bool:
        if not self._driver:
            return False
        try:
            self._driver.verify_connectivity()
            return True
        except Exception:
            return False

    def health_check(self) -> dict:
        """Returns connection status and basic graph stats."""
        if not self.is_connected():
            return {"connected": False, "uri": self._uri}
        try:
            with self._driver.session() as session:
                counts = session.run(
                    """
                    MATCH (n) RETURN labels(n)[0] AS label, count(n) AS count
                    """
                ).data()
            return {
                "connected": True,
                "uri": self._uri,
                "node_counts": {r["label"]: r["count"] for r in counts if r["label"]},
            }
        except Exception as e:
            return {"connected": True, "uri": self._uri, "error": str(e)}

    # ------------------------------------------------------------------
    # Embedding helper
    # ------------------------------------------------------------------

    def _get_embedding(self, text: str) -> list[float]:
        if not _ST_AVAILABLE:
            raise RuntimeError("sentence-transformers not installed.")
        if self._embedder is None:
            self._embedder = SentenceTransformer(self._embedding_model_name)
        return self._embedder.encode(text).tolist()

    # ------------------------------------------------------------------
    # Read queries
    # ------------------------------------------------------------------

    def search_similar_hypotheses(
        self,
        query: str,
        top_k: int = 5,
        min_elo: float = 1200,
    ) -> list[dict]:
        """
        Vector similarity search over stored Hypothesis nodes.
        Falls back to keyword CONTAINS search if the vector index is unavailable.
        Returns list of {title, text, elo_score, novelty, feasibility}.
        """
        if not self.is_connected():
            return []

        try:
            embedding = self._get_embedding(query)
            with self._driver.session() as session:
                results = session.run(
                    """
                    CALL db.index.vector.queryNodes('hypothesis_embeddings', $top_k, $embedding)
                    YIELD node AS h, score
                    WHERE h.elo_score >= $min_elo
                    RETURN h.title AS title, h.text AS text,
                           h.elo_score AS elo_score,
                           h.novelty AS novelty,
                           h.feasibility AS feasibility,
                           score
                    ORDER BY score DESC
                    """,
                    embedding=embedding,
                    top_k=top_k,
                    min_elo=min_elo,
                ).data()
            return results
        except Exception:
            # Vector index not available — fall back to keyword search
            return self._keyword_hypothesis_search(query, top_k, min_elo)

    def _keyword_hypothesis_search(
        self, query: str, top_k: int, min_elo: float
    ) -> list[dict]:
        """Fallback: simple CONTAINS match when vector index is absent."""
        keywords = query.lower().split()[:5]
        if not keywords:
            return []
        conditions = " AND ".join(
            f"(toLower(h.title) CONTAINS '{kw}' OR toLower(h.text) CONTAINS '{kw}')"
            for kw in keywords
        )
        cypher = f"""
            MATCH (h:Hypothesis)
            WHERE h.elo_score >= $min_elo AND ({conditions})
            RETURN h.title AS title, h.text AS text,
                   h.elo_score AS elo_score,
                   h.novelty AS novelty,
                   h.feasibility AS feasibility
            ORDER BY h.elo_score DESC
            LIMIT $top_k
        """
        try:
            with self._driver.session() as session:
                return session.run(cypher, min_elo=min_elo, top_k=top_k).data()
        except Exception as e:
            logger.error(f"Keyword hypothesis search failed: {e}")
            return []

    def get_concepts_for_goal(self, research_goal_description: str) -> list[str]:
        """
        Retrieve concepts previously associated with similar research goals.
        Returns a list of concept names.
        """
        if not self.is_connected():
            return []
        try:
            with self._driver.session() as session:
                results = session.run(
                    """
                    MATCH (g:ResearchGoal)-[:RELATED_CONCEPT]->(c:Concept)
                    WHERE toLower(g.description) CONTAINS toLower($keyword)
                    RETURN DISTINCT c.name AS concept
                    LIMIT 20
                    """,
                    keyword=research_goal_description[:80],
                ).data()
            return [r["concept"] for r in results]
        except Exception as e:
            logger.error(f"Concept query failed: {e}")
            return []

    def get_evolved_lineage(self, hypothesis_id: str) -> list[dict]:
        """
        Traverse EVOLVED_FROM edges to return the full ancestor chain of a hypothesis.
        """
        if not self.is_connected():
            return []
        try:
            with self._driver.session() as session:
                return session.run(
                    """
                    MATCH path = (h:Hypothesis {id: $hid})-[:EVOLVED_FROM*1..10]->(ancestor:Hypothesis)
                    RETURN ancestor.id AS id, ancestor.title AS title,
                           ancestor.elo_score AS elo_score,
                           length(path) AS depth
                    ORDER BY depth
                    """,
                    hid=hypothesis_id,
                ).data()
        except Exception as e:
            logger.error(f"Lineage query failed: {e}")
            return []

    # ------------------------------------------------------------------
    # Write queries
    # ------------------------------------------------------------------

    def store_research_goal(self, goal_id: str, description: str) -> bool:
        """Upsert a ResearchGoal node."""
        if not self.is_connected():
            return False
        try:
            with self._driver.session() as session:
                session.run(
                    """
                    MERGE (g:ResearchGoal {id: $id})
                    SET g.description = $description
                    """,
                    id=goal_id,
                    description=description,
                )
            return True
        except Exception as e:
            logger.error(f"store_research_goal failed: {e}")
            return False

    def store_hypothesis(
        self,
        hypothesis_id: str,
        title: str,
        text: str,
        elo_score: float,
        novelty: str,
        feasibility: str,
        goal_id: Optional[str] = None,
        parent_ids: Optional[list[str]] = None,
        embed: bool = True,
    ) -> bool:
        """
        Upsert a Hypothesis node, optionally:
          - link it to a ResearchGoal via GENERATED_FROM
          - link it to parent hypotheses via EVOLVED_FROM
          - store its embedding for vector search
        """
        if not self.is_connected():
            return False
        try:
            embedding = self._get_embedding(f"{title} {text}") if embed and _ST_AVAILABLE else None
            with self._driver.session() as session:
                session.run(
                    """
                    MERGE (h:Hypothesis {id: $id})
                    SET h.title = $title,
                        h.text = $text,
                        h.elo_score = $elo_score,
                        h.novelty = $novelty,
                        h.feasibility = $feasibility
                    """ + ("SET h.embedding = $embedding" if embedding else ""),
                    id=hypothesis_id,
                    title=title,
                    text=text,
                    elo_score=elo_score,
                    novelty=novelty,
                    feasibility=feasibility,
                    embedding=embedding,
                )
                if goal_id:
                    session.run(
                        """
                        MATCH (h:Hypothesis {id: $hid}), (g:ResearchGoal {id: $gid})
                        MERGE (h)-[:GENERATED_FROM]->(g)
                        """,
                        hid=hypothesis_id,
                        gid=goal_id,
                    )
                for pid in (parent_ids or []):
                    session.run(
                        """
                        MATCH (child:Hypothesis {id: $child}), (parent:Hypothesis {id: $parent})
                        MERGE (child)-[:EVOLVED_FROM]->(parent)
                        """,
                        child=hypothesis_id,
                        parent=pid,
                    )
            return True
        except Exception as e:
            logger.error(f"store_hypothesis failed: {e}")
            return False

    def store_concepts_for_goal(self, goal_id: str, concepts: list[str]) -> bool:
        """Link Concept nodes to a ResearchGoal."""
        if not self.is_connected():
            return False
        try:
            with self._driver.session() as session:
                for concept in concepts:
                    session.run(
                        """
                        MATCH (g:ResearchGoal {id: $gid})
                        MERGE (c:Concept {name: $name})
                        MERGE (g)-[:RELATED_CONCEPT]->(c)
                        """,
                        gid=goal_id,
                        name=concept.strip(),
                    )
            return True
        except Exception as e:
            logger.error(f"store_concepts_for_goal failed: {e}")
            return False

    # ------------------------------------------------------------------
    # High-level convenience
    # ------------------------------------------------------------------

    def retrieve_context_for_goal(
        self,
        research_goal: str,
        top_k: int = 5,
    ) -> dict:
        """
        Main entry point for pre-generation context retrieval.

        Returns:
          {
            "similar_hypotheses": [...],   # top-k past hypotheses by similarity + Elo
            "related_concepts":   [...],   # concept names from related past goals
          }

        Intended to be called in app.py before running GenerationAgent.
        """
        similar = self.search_similar_hypotheses(research_goal, top_k=top_k)
        concepts = self.get_concepts_for_goal(research_goal)
        return {
            "similar_hypotheses": similar,
            "related_concepts": concepts,
        }


# ---------------------------------------------------------------------------
# Module-level singleton (lazy init)
# ---------------------------------------------------------------------------

_graphrag_instance: Optional[Neo4jGraphRAG] = None


def get_graphrag() -> Neo4jGraphRAG:
    """Return the module-level GraphRAG singleton, creating it on first call."""
    global _graphrag_instance
    if _graphrag_instance is None:
        _graphrag_instance = Neo4jGraphRAG()
    return _graphrag_instance
