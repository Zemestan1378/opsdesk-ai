
from pathlib import Path
from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings


settings = get_settings()


# Prepare the SQLite database directory
database_url = make_url(settings.database_url)

if (
    database_url.get_backend_name() == "sqlite"
    and database_url.database not in (None, "", ":memory:")
):
    Path(database_url.database).parent.mkdir(
        parents=True,
        exist_ok=True,
    )


# SQLite connection configuration
connect_args = {}

if database_url.get_backend_name() == "sqlite":
    connect_args = {
        "check_same_thread": False,
    }


# Create database engine
engine = create_engine(
    settings.database_url,
    connect_args=connect_args,
    pool_pre_ping=True,
    echo=False,
)


# Session factory
SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
)


# Base class for database models
class Base(DeclarativeBase):
    pass


# FastAPI database dependency
def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()


# Create database tables
def create_db_tables():
    # Import models so SQLAlchemy registers them with Base
    from app.db import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
