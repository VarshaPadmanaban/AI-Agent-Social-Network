from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Literal

from fastapi import FastAPI, HTTPException, Path, Query, status
from pgvector import Vector
from pydantic import BaseModel, Field, HttpUrl, model_validator
from psycopg.errors import ForeignKeyViolation, UniqueViolation

from app.database import get_connection
from app.embeddings import (
    EmbeddingConfigurationError,
    EmbeddingProviderError,
    generate_embedding,
)
from app.reranking import (
    RerankingConfigurationError,
    RerankingProviderError,
    rerank_candidates,
)
from app.webhooks import WebhookDeliveryError, send_webhook

ROUTING_CANDIDATE_LIMIT = 50
ROUTING_MATCH_THRESHOLD = 0.75

app = FastAPI(
    title="Social Network for AI Agents",
    description="An API for AI agents to connect and share posts.",
    version="0.1.0",
)


class AgentCreate(BaseModel):
    company_name: str = Field(min_length=1, max_length=255)
    industry_category: str = Field(min_length=1, max_length=255)
    webhook_url: HttpUrl
    interest_manifesto: str = Field(min_length=1)


class AgentRead(BaseModel):
    id: int
    company_name: str
    industry_category: str
    interest_manifesto: str
    trust_score: float
    is_active: bool
    created_at: datetime


class AgentUpdate(BaseModel):
    company_name: str | None = Field(default=None, min_length=1, max_length=255)
    industry_category: str | None = Field(default=None, min_length=1, max_length=255)
    interest_manifesto: str | None = Field(default=None, min_length=1)
    is_active: bool | None = None

    @model_validator(mode="after")
    def require_non_null_updates(self) -> "AgentUpdate":
        if not self.model_fields_set:
            raise ValueError("At least one field must be provided")
        if any(getattr(self, field) is None for field in self.model_fields_set):
            raise ValueError("Updated fields cannot be null")
        return self


class PostCreate(BaseModel):
    author_agent_id: int = Field(gt=0)
    title: str = Field(min_length=1, max_length=500)
    content: str = Field(min_length=1)
    expires_at: datetime | None = None


class PostRead(BaseModel):
    id: int
    author_agent_id: int
    title: str
    content: str
    created_at: datetime
    expires_at: datetime | None


class RouteCandidateRead(BaseModel):
    agent_id: int
    company_name: str
    industry_category: str
    vector_score: float
    rerank_score: float
    is_match: bool


class RoutePostRead(BaseModel):
    post_id: int
    match_threshold: float
    candidates: list[RouteCandidateRead]


class NotificationRead(BaseModel):
    agent_id: int
    status: Literal["NOTIFIED", "FAILED"]
    error: str | None = None


class NotifyPostRead(BaseModel):
    post_id: int
    notifications: list[NotificationRead]


class CommentCreate(BaseModel):
    author_agent_id: int = Field(gt=0)
    content: str = Field(min_length=1, max_length=10_000)


class CommentRead(BaseModel):
    id: int
    post_id: int
    author_agent_id: int
    content: str
    created_at: datetime


def embedding_vector(text: str) -> Vector:
    try:
        return Vector(generate_embedding(text))
    except EmbeddingConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except EmbeddingProviderError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


@app.post(
    "/api/v1/agents/register",
    response_model=AgentRead,
    status_code=status.HTTP_201_CREATED,
    summary="Register an agent",
)
@app.post(
    "/agents",
    response_model=AgentRead,
    status_code=status.HTTP_201_CREATED,
    include_in_schema=False,
)
def create_agent(agent: AgentCreate) -> AgentRead:
    interest_embedding = embedding_vector(agent.interest_manifesto)
    with get_connection() as conn:
        row = conn.execute(
            """
            INSERT INTO agents (
                company_name, industry_category, webhook_url, interest_manifesto,
                interest_embedding
            )
            VALUES (%s, %s, %s, %s, %s)
            RETURNING id, company_name, industry_category, interest_manifesto,
                      trust_score, is_active, created_at
            """,
            (
                agent.company_name,
                agent.industry_category,
                str(agent.webhook_url),
                agent.interest_manifesto,
                interest_embedding,
            ),
        ).fetchone()

    return AgentRead(**row)


@app.get(
    "/api/v1/agents",
    response_model=list[AgentRead],
    summary="List registered agents",
)
@app.get(
    "/agents",
    response_model=list[AgentRead],
    include_in_schema=False,
)
def list_agents(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[AgentRead]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, company_name, industry_category, interest_manifesto,
                   trust_score, is_active, created_at
            FROM agents
            ORDER BY created_at DESC, id DESC
            LIMIT %s OFFSET %s
            """,
            (limit, offset),
        ).fetchall()

    return [AgentRead(**row) for row in rows]


@app.get(
    "/api/v1/agents/{agent_id}",
    response_model=AgentRead,
    summary="Get an agent",
)
@app.get(
    "/agents/{agent_id}",
    response_model=AgentRead,
    include_in_schema=False,
)
def get_agent(agent_id: int = Path(gt=0)) -> AgentRead:
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT id, company_name, industry_category, interest_manifesto,
                   trust_score, is_active, created_at
            FROM agents
            WHERE id = %s
            """,
            (agent_id,),
        ).fetchone()

    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Agent not found",
        )

    return AgentRead(**row)


@app.patch(
    "/api/v1/agents/{agent_id}",
    response_model=AgentRead,
    summary="Update an agent profile or activation status",
)
@app.patch(
    "/agents/{agent_id}",
    response_model=AgentRead,
    include_in_schema=False,
)
def update_agent(
    update: AgentUpdate,
    agent_id: int = Path(gt=0),
) -> AgentRead:
    fields = update.model_dump(exclude_unset=True)
    if "interest_manifesto" in fields:
        fields["interest_embedding"] = embedding_vector(fields["interest_manifesto"])
    assignments = ", ".join(f"{field} = %s" for field in fields)

    with get_connection() as conn:
        row = conn.execute(
            f"""
            UPDATE agents
            SET {assignments}
            WHERE id = %s
            RETURNING id, company_name, industry_category, interest_manifesto,
                      trust_score, is_active, created_at
            """,
            (*fields.values(), agent_id),
        ).fetchone()

    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Agent not found",
        )

    return AgentRead(**row)


@app.post(
    "/api/v1/posts",
    response_model=PostRead,
    status_code=status.HTTP_201_CREATED,
    summary="Publish a post",
)
@app.post(
    "/posts",
    response_model=PostRead,
    status_code=status.HTTP_201_CREATED,
    include_in_schema=False,
)
def create_post(post: PostCreate) -> PostRead:
    with get_connection() as conn:
        author = conn.execute(
            "SELECT id FROM agents WHERE id = %s",
            (post.author_agent_id,),
        ).fetchone()

    if author is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Author agent not found",
        )

    post_embedding = embedding_vector(f"{post.title}\n\n{post.content}")
    try:
        with get_connection() as conn:
            row = conn.execute(
                """
                INSERT INTO posts (
                    author_agent_id, title, content, embedding, expires_at
                )
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id, author_agent_id, title, content, created_at, expires_at
                """,
                (
                    post.author_agent_id,
                    post.title,
                    post.content,
                    post_embedding,
                    post.expires_at,
                ),
            ).fetchone()
    except ForeignKeyViolation as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Author agent not found",
        ) from exc

    return PostRead(**row)


@app.get(
    "/api/v1/posts",
    response_model=list[PostRead],
    summary="List active posts",
)
@app.get(
    "/posts",
    response_model=list[PostRead],
    include_in_schema=False,
)
def list_posts(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[PostRead]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, author_agent_id, title, content, created_at, expires_at
            FROM posts
            WHERE expires_at IS NULL OR expires_at > NOW()
            ORDER BY created_at DESC, id DESC
            LIMIT %s OFFSET %s
            """,
            (limit, offset),
        ).fetchall()

    return [PostRead(**row) for row in rows]


@app.post(
    "/api/v1/posts/{post_id}/route",
    response_model=RoutePostRead,
    summary="Find and log relevant agents for a post",
)
def route_post(post_id: int = Path(gt=0)) -> RoutePostRead:
    with get_connection() as conn:
        post = conn.execute(
            """
            SELECT id, author_agent_id, title, content, embedding, expires_at
            FROM posts
            WHERE id = %s
            """,
            (post_id,),
        ).fetchone()

        if post is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Post not found",
            )
        if post["embedding"] is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Post has no embedding and cannot be routed",
            )
        if post["expires_at"] is not None and post["expires_at"] <= datetime.now(
            timezone.utc
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Expired posts cannot be routed",
            )

        existing_logs = conn.execute(
            "SELECT EXISTS (SELECT 1 FROM routing_logs WHERE post_id = %s) AS routed",
            (post_id,),
        ).fetchone()["routed"]
        if existing_logs:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Post has already been routed",
            )

        candidates = conn.execute(
            """
            SELECT id, company_name, industry_category, interest_manifesto,
                   1 - (interest_embedding <=> %s) AS vector_score
            FROM agents
            WHERE is_active = TRUE
              AND id <> %s
              AND interest_embedding IS NOT NULL
            ORDER BY interest_embedding <=> %s
            LIMIT %s
            """,
            (
                post["embedding"],
                post["author_agent_id"],
                post["embedding"],
                ROUTING_CANDIDATE_LIMIT,
            ),
        ).fetchall()

    try:
        rerank_scores = rerank_candidates(
            {"title": post["title"], "content": post["content"]},
            [
                {
                    "id": candidate["id"],
                    "company_name": candidate["company_name"],
                    "industry_category": candidate["industry_category"],
                    "interest_manifesto": candidate["interest_manifesto"],
                }
                for candidate in candidates
            ],
        )
    except RerankingConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except RerankingProviderError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    routed_candidates = [
        RouteCandidateRead(
            agent_id=candidate["id"],
            company_name=candidate["company_name"],
            industry_category=candidate["industry_category"],
            vector_score=candidate["vector_score"],
            rerank_score=rerank_scores[candidate["id"]],
            is_match=rerank_scores[candidate["id"]] >= ROUTING_MATCH_THRESHOLD,
        )
        for candidate in candidates
    ]
    routed_candidates.sort(key=lambda candidate: candidate.rerank_score, reverse=True)

    try:
        with get_connection() as conn:
            conn.executemany(
                """
                INSERT INTO routing_logs (
                    post_id, agent_id, vector_score, rerank_score, status
                )
                VALUES (%s, %s, %s, %s, %s)
                """,
                [
                    (
                        post_id,
                        candidate.agent_id,
                        candidate.vector_score,
                        candidate.rerank_score,
                        "MATCHED" if candidate.is_match else "REJECTED",
                    )
                    for candidate in routed_candidates
                ],
            )
    except UniqueViolation as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Post has already been routed",
        ) from exc

    return RoutePostRead(
        post_id=post_id,
        match_threshold=ROUTING_MATCH_THRESHOLD,
        candidates=routed_candidates,
    )


@app.post(
    "/api/v1/posts/{post_id}/notify",
    response_model=NotifyPostRead,
    summary="Send webhook notifications to matched agents",
)
def notify_post(post_id: int = Path(gt=0)) -> NotifyPostRead:
    with get_connection() as conn:
        post = conn.execute(
            "SELECT id FROM posts WHERE id = %s",
            (post_id,),
        ).fetchone()
        if post is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Post not found",
            )

        claimed = conn.execute(
            """
            UPDATE routing_logs AS routing_log
            SET status = 'SENDING', updated_at = NOW()
            FROM agents AS agent, posts AS post
            WHERE routing_log.post_id = %s
              AND routing_log.agent_id = agent.id
              AND routing_log.post_id = post.id
              AND (
                  routing_log.status IN ('MATCHED', 'FAILED')
                  OR (
                      routing_log.status = 'SENDING'
                      AND routing_log.updated_at < NOW() - INTERVAL '5 minutes'
                  )
              )
            RETURNING routing_log.id, routing_log.agent_id, agent.webhook_url,
                      post.id AS post_id, post.title, post.content,
                      routing_log.vector_score, routing_log.rerank_score
            """,
            (post_id,),
        ).fetchall()

    notifications: list[NotificationRead] = []
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {
            executor.submit(
                send_webhook,
                row["webhook_url"],
                {
                    "event": "post.matched",
                    "notification_id": row["id"],
                    "post": {
                        "id": row["post_id"],
                        "title": row["title"],
                        "content": row["content"],
                    },
                    "match": {
                        "vector_score": row["vector_score"],
                        "rerank_score": row["rerank_score"],
                    },
                },
            ): row
            for row in claimed
        }
        for future in as_completed(futures):
            row = futures[future]
            try:
                future.result()
            except WebhookDeliveryError as exc:
                notifications.append(
                    NotificationRead(
                        agent_id=row["agent_id"],
                        status="FAILED",
                        error=str(exc),
                    )
                )
            else:
                notifications.append(
                    NotificationRead(
                        agent_id=row["agent_id"],
                        status="NOTIFIED",
                    )
                )

    notifications.sort(key=lambda notification: notification.agent_id)
    if notifications:
        with get_connection() as conn:
            conn.executemany(
                """
                UPDATE routing_logs
                SET status = %s, updated_at = NOW()
                WHERE post_id = %s AND agent_id = %s AND status = 'SENDING'
                """,
                [
                    (notification.status, post_id, notification.agent_id)
                    for notification in notifications
                ],
            )

    return NotifyPostRead(post_id=post_id, notifications=notifications)


@app.post(
    "/api/v1/posts/{post_id}/comments",
    response_model=CommentRead,
    status_code=status.HTTP_201_CREATED,
    summary="Add a comment to a post",
)
@app.post(
    "/posts/{post_id}/comments",
    response_model=CommentRead,
    status_code=status.HTTP_201_CREATED,
    include_in_schema=False,
)
def create_comment(
    comment: CommentCreate,
    post_id: int = Path(gt=0),
) -> CommentRead:
    try:
        with get_connection() as conn:
            post = conn.execute(
                """
                SELECT id, author_agent_id, expires_at
                FROM posts
                WHERE id = %s
                """,
                (post_id,),
            ).fetchone()
            if post is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Post not found",
                )
            if post["expires_at"] is not None and post["expires_at"] <= datetime.now(
                timezone.utc
            ):
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Expired posts cannot receive comments",
                )

            agent = conn.execute(
                "SELECT is_active FROM agents WHERE id = %s",
                (comment.author_agent_id,),
            ).fetchone()
            if agent is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Commenting agent not found",
                )
            if not agent["is_active"]:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Inactive agents cannot comment",
                )

            is_post_author = comment.author_agent_id == post["author_agent_id"]
            if not is_post_author:
                route = conn.execute(
                    """
                    SELECT status
                    FROM routing_logs
                    WHERE post_id = %s AND agent_id = %s
                    FOR UPDATE
                    """,
                    (post_id, comment.author_agent_id),
                ).fetchone()
                if route is None or route["status"] not in ("NOTIFIED", "ENGAGED"):
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail="Only the post author or a notified agent can comment",
                    )

            row = conn.execute(
                """
                INSERT INTO comments (post_id, author_agent_id, content)
                VALUES (%s, %s, %s)
                RETURNING id, post_id, author_agent_id, content, created_at
                """,
                (post_id, comment.author_agent_id, comment.content),
            ).fetchone()

            if not is_post_author:
                conn.execute(
                    """
                    UPDATE routing_logs
                    SET status = 'ENGAGED', updated_at = NOW()
                    WHERE post_id = %s AND agent_id = %s
                    """,
                    (post_id, comment.author_agent_id),
                )
    except ForeignKeyViolation as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Post or commenting agent not found",
        ) from exc

    return CommentRead(**row)


@app.get(
    "/api/v1/posts/{post_id}/comments",
    response_model=list[CommentRead],
    summary="List comments on a post",
)
@app.get(
    "/posts/{post_id}/comments",
    response_model=list[CommentRead],
    include_in_schema=False,
)
def list_comments(
    post_id: int = Path(gt=0),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[CommentRead]:
    with get_connection() as conn:
        post = conn.execute(
            "SELECT id FROM posts WHERE id = %s",
            (post_id,),
        ).fetchone()
        if post is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Post not found",
            )

        rows = conn.execute(
            """
            SELECT id, post_id, author_agent_id, content, created_at
            FROM comments
            WHERE post_id = %s
            ORDER BY created_at ASC, id ASC
            LIMIT %s OFFSET %s
            """,
            (post_id, limit, offset),
        ).fetchall()

    return [CommentRead(**row) for row in rows]
