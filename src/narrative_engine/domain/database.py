"""SQLite database engine, session management, and Alembic migration runner."""

from contextlib import contextmanager
from pathlib import Path
import threading

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, event
from sqlalchemy.pool import StaticPool
from sqlalchemy.orm import sessionmaker

from narrative_engine.config import DEBUG_MODE


class Database:
    """Manage SQLite connections, foreign-key enforcement, sessions, and Alembic migrations."""

    def __init__(self, db_path: str | Path):
        """Initialize the SQLAlchemy SQLite engine and session factory.

        Args:
            db_path: Path to the SQLite database file, or ``":memory:"`` for a
                shared in-memory database.
        """
        engine_options = {}
        self._session_lock: threading.RLock | None = None
        if str(db_path) == ":memory:":
            # Keep one in-memory SQLite database shared by worker threads.
            # StaticPool hands out a single sqlite3.Connection across threads, so
            # serialize session transactions with an RLock to prevent concurrent
            # cursor/transaction interleaving (sqlite3.InterfaceError).
            self._session_lock = threading.RLock()
            db_target = ":memory:"
            engine_options = {
                "connect_args": {"check_same_thread": False},
                "poolclass": StaticPool,
            }
        else:
            resolved_path = Path(db_path).expanduser()
            if resolved_path.parent and str(resolved_path.parent) not in {"", "."}:
                resolved_path.parent.mkdir(parents=True, exist_ok=True)
            db_target = str(resolved_path)

        self.engine = create_engine(
            f"sqlite:///{db_target}",
            echo=DEBUG_MODE,
            **engine_options,
        )

        @event.listens_for(self.engine, "connect")
        def enable_foreign_keys(dbapi_connection, connection_record):
            """Enable SQLite ``PRAGMA foreign_keys=ON`` on every new DBAPI connection.

            Args:
                dbapi_connection: Raw DBAPI connection opened by SQLAlchemy.
                connection_record: SQLAlchemy pool connection record.
            """
            autocommit = getattr(dbapi_connection, "autocommit", None)

            if autocommit is not None:
                dbapi_connection.autocommit = True

            try:
                cursor = dbapi_connection.cursor()
                try:
                    cursor.execute("PRAGMA foreign_keys=ON")
                finally:
                    cursor.close()
            finally:
                if autocommit is not None:
                    dbapi_connection.autocommit = autocommit

        self.session_factory = sessionmaker(
            bind=self.engine
        )

    def create_session(self):
        """Create and return a new unmanaged SQLAlchemy session.

        Returns:
            New :class:`sqlalchemy.orm.Session` bound to :attr:`engine`.
        """
        return self.session_factory()

    @contextmanager
    def session(self):
        """Provide a transactional SQLAlchemy session context manager.

        Serializes transactions with an :class:`threading.RLock` when using a
        shared in-memory SQLite connection.

        Yields:
            Active transactional :class:`sqlalchemy.orm.Session`.
        """
        if self._session_lock is None:
            with self.session_factory.begin() as db_session:
                yield db_session
            return

        with self._session_lock:
            with self.session_factory.begin() as db_session:
                yield db_session

    def migrate(self):
        """Run all pending Alembic migrations up to ``head``."""
        package_dir = Path(__file__).resolve().parents[1]

        config = Config(
            str(package_dir / "alembic.ini")
        )

        config.set_main_option(
            "script_location",
            str(package_dir / "migrations")
        )
        # Preserve host application logging configuration during programmatic migrations.
        config.attributes["configure_logger"] = False

        # SQLite batch table recreations require foreign key enforcement to be
        # toggled outside a transaction so existing rows are not cascaded away.
        with self.engine.connect().execution_options(
            isolation_level="AUTOCOMMIT"
        ) as connection:
            connection.exec_driver_sql("PRAGMA foreign_keys=OFF")
            try:
                config.attributes["connection"] = connection
                command.upgrade(config, "head")
            finally:
                connection.exec_driver_sql("PRAGMA foreign_keys=ON")

    def close(self):
        """Dispose of the underlying SQLAlchemy engine and connection pool."""
        self.engine.dispose()
