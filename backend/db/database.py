"""
db/database.py — SQLite via SQLAlchemy (zero-config, runs anywhere)
Schema mirrors a real Instagram-style data model:
  users, posts, interactions, sleep_profiles, feed_impressions
"""
import os
from sqlalchemy import (create_engine, Column, Integer, Float, String,
                        Boolean, Text, DateTime, ForeignKey)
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
    created_at   = Column(DateTime, default=datetime.utcnow)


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
    served_at    = Column(DateTime, default=datetime.utcnow)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    Base.metadata.create_all(bind=engine)
