"""
db/database.py — SQLite via SQLAlchemy (zero-config, runs anywhere)
Schema mirrors a real Instagram-style data model:
  users, posts, interactions, sleep_profiles, feed_impressions
"""
import os
from sqlalchemy import (create_engine, Column, Integer, Float, String,
                        Boolean, Text, DateTime, ForeignKey, Index, CheckConstraint,
                        inspect, text)
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH  = os.path.join(BASE_DIR, "data", "feedrank.db")
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

engine       = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base         = declarative_base()


class User(Base):
    __tablename__ = "users"
    id           = Column(Integer, primary_key=True)
    username     = Column(String, unique=True)
    chronotype   = Column(String)          # night_owl / normal / early_bird
    age          = Column(Integer)
    created_at   = Column(DateTime, default=datetime.utcnow)


class Post(Base):
    __tablename__ = "posts"
    id           = Column(Integer, primary_key=True)
    category     = Column(String)          # romantic / memes / fitness / …
    caption      = Column(Text)
    creator      = Column(String)
    quality      = Column(Float)           # 0–1 content quality score
    virality     = Column(Float)           # 0–1 virality score
    image_emoji  = Column(String)          # display emoji for UI
    created_at   = Column(DateTime, default=datetime.utcnow)


class Interaction(Base):
    __tablename__ = "interactions"
    id           = Column(Integer, primary_key=True)
    user_id      = Column(Integer, ForeignKey("users.id"))
    post_id      = Column(Integer, ForeignKey("posts.id"))
    hour         = Column(Integer)
    dow          = Column(Integer)
    watch_time   = Column(Float)
    liked        = Column(Boolean, default=False)
    shared       = Column(Boolean, default=False)
    commented    = Column(Boolean, default=False)
    engaged      = Column(Boolean, default=False)
    hidden       = Column(Boolean, default=False)
    event_type   = Column(String(32), nullable=True)
    event_id     = Column(String(36), nullable=True)
    source       = Column(String(32), nullable=False, default="observed", server_default="observed")
    impression_id = Column(Integer, ForeignKey("feed_impressions.id"), nullable=True)
    created_at   = Column(DateTime, default=datetime.utcnow)


Index("uq_interactions_event_id", Interaction.event_id, unique=True)


class SleepProfile(Base):
    __tablename__ = "sleep_profiles"
    id                 = Column(Integer, primary_key=True)
    user_id            = Column(Integer, ForeignKey("users.id"), unique=True)
    inferred_wake_hour = Column(Integer)
    inferred_sleep_hour= Column(Integer)
    chronotype_inferred= Column(String)
    peak_categories    = Column(Text)      # JSON: {hour_bucket: top_category}
    updated_at         = Column(DateTime, default=datetime.utcnow)


class FeedImpression(Base):
    __tablename__ = "feed_impressions"
    id           = Column(Integer, primary_key=True)
    user_id      = Column(Integer, ForeignKey("users.id"))
    post_id      = Column(Integer, ForeignKey("posts.id"))
    rank         = Column(Integer)
    score        = Column(Float)
    score_engage = Column(Float)
    score_circ   = Column(Float)
    explanation  = Column(Text)            # JSON explanation
    hour         = Column(Integer)
    slate_id     = Column(String(36), ForeignKey("feed_slates.id"), nullable=True)
    served_at    = Column(DateTime, default=datetime.utcnow)


class FeedSlate(Base):
    """One exact serving decision, including candidates and point-in-time inputs."""
    __tablename__ = "feed_slates"
    id                    = Column(String(36), primary_key=True)
    user_id               = Column(Integer, ForeignKey("users.id"), nullable=False)
    served_at             = Column(DateTime, nullable=False, default=datetime.utcnow)
    hour                  = Column(Integer, nullable=False)
    policy_version        = Column(String(160), nullable=False)
    feature_schema_version= Column(String(64), nullable=False)
    candidate_ids         = Column(Text, nullable=False)  # exact retrieved candidate order
    displayed_ids         = Column(Text, nullable=False)  # exact final displayed order
    feature_snapshot      = Column(Text, nullable=False)  # per-candidate ranker inputs/signals
    context_snapshot      = Column(Text, nullable=False)  # user/time/variant/retrieval context
    selection_propensity  = Column(Float, nullable=True)  # NULL unless measured randomization exists


class PreferenceJudgment(Base):
    """A user-stated preference about one specifically displayed feed item."""
    __tablename__ = "preference_judgments"
    __table_args__ = (
        CheckConstraint("label IN ('positive', 'negative')", name="ck_preference_label"),
        Index("uq_preference_judgment_impression", "impression_id", unique=True),
        Index("uq_preference_judgment_event_id", "event_id", unique=True),
    )
    id            = Column(Integer, primary_key=True)
    user_id       = Column(Integer, ForeignKey("users.id"), nullable=False)
    post_id       = Column(Integer, ForeignKey("posts.id"), nullable=False)
    impression_id = Column(Integer, ForeignKey("feed_impressions.id"), nullable=False)
    slate_id      = Column(String(36), ForeignKey("feed_slates.id"), nullable=False)
    label         = Column(String(8), nullable=False)
    source        = Column(String(32), nullable=False, default="explicit_user_preference",
                           server_default="explicit_user_preference")
    event_id      = Column(String(36), nullable=False)
    created_at    = Column(DateTime, nullable=False, default=datetime.utcnow)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def migrate_interaction_source(target_engine=engine):
    """Add provenance to old SQLite databases without guessing their history."""
    if "interactions" not in inspect(target_engine).get_table_names():
        return
    columns = {column["name"] for column in inspect(target_engine).get_columns("interactions")}
    if "source" not in columns:
        with target_engine.begin() as connection:
            connection.execute(text(
                "ALTER TABLE interactions ADD COLUMN source VARCHAR(32) "
                "NOT NULL DEFAULT 'legacy_unknown'"
            ))


def migrate_exposure_logging(target_engine=engine):
    """Add nullable links to legacy tables; never invent old slate history."""
    tables = set(inspect(target_engine).get_table_names())
    additions = {
        "interactions": {
            "impression_id": "INTEGER",
            "event_type": "VARCHAR(32)",
            "event_id": "VARCHAR(36)",
            "hidden": "BOOLEAN",
        },
        "feed_impressions": {"slate_id": "VARCHAR(36)"},
    }
    for table, columns_to_add in additions.items():
        if table not in tables:
            continue
        columns = {item["name"] for item in inspect(target_engine).get_columns(table)}
        for column, sql_type in columns_to_add.items():
            if column not in columns:
                with target_engine.begin() as connection:
                    connection.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type} NULL"))
    if "interactions" in tables:
        indexes = {item["name"] for item in inspect(target_engine).get_indexes("interactions")}
        if "uq_interactions_event_id" not in indexes:
            with target_engine.begin() as connection:
                connection.execute(text(
                    "CREATE UNIQUE INDEX uq_interactions_event_id "
                    "ON interactions (event_id)"
                ))


def init_db():
    Base.metadata.create_all(bind=engine)
    migrate_interaction_source(engine)
    migrate_exposure_logging(engine)
