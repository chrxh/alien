import hashlib
import hmac
import ipaddress
import json
import logging
import os
import secrets
import smtplib
import struct
import threading
import time
import urllib.request
import urllib.error

from collections import Counter, OrderedDict, deque
from collections.abc import Iterable
from datetime import datetime, timezone
from email.message import EmailMessage
from itertools import takewhile
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import (
    create_engine,
    String,
    Integer,
    BigInteger,
    DateTime,
    ForeignKey,
    LargeBinary,
    Text,
    and_,
    delete,
    func,
    or_,
    select,
    update,
    CheckConstraint,
    UniqueConstraint,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

# --- DB connection ---
# DATABASE_URL is required in production. We deliberately do not ship a default
# password here so that mis-configured deployments fail fast with a clear error
# instead of silently trying a placeholder credential. The test suite injects
# its own DATABASE_URL via the ``app_client`` fixture in tests/conftest.py.
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError(
        "DATABASE_URL is not set. Configure it before starting the server, e.g.\n"
        "  export DATABASE_URL='postgresql+psycopg://alien:<password>@127.0.0.1:5432/alien_db'\n"
        "or set EnvironmentFile=/etc/alien-server.env in the systemd unit."
    )

engine = create_engine(DATABASE_URL, pool_pre_ping=True)

# --- ORM base + model ---
class Base(DeclarativeBase):
    pass

class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    name: Mapped[str] = mapped_column(String(255), nullable=False)

    pw_hash: Mapped[str] = mapped_column(
        String(64), nullable=False, comment="SHA-256 hash of password with salt"
    )
    email_hash: Mapped[str] = mapped_column(
        String(64), nullable=False, comment="SHA-256 hash of email with salt"
    )
    salt: Mapped[str] = mapped_column(String(64), nullable=False, comment="Salt")

    activation_code: Mapped[str | None] = mapped_column(String(6), nullable=True)

    flags: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")

    timestamp: Mapped[object] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
        comment="Last activity",
    )

    # Cumulative time the user has been logged in, measured in **seconds**.
    # ``/refreshlogin`` adds the elapsed time since ``last_time_spent_update``,
    # capped at ``TIME_SPENT_MAX_GAP_SECONDS`` so that idle periods, browser
    # tabs left open, app crashes (where ``/logout`` is never called), or any
    # other reason the client stops sending refreshes do not inflate the
    # counter with offline time.
    time_spent: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Timestamp of the last ``time_spent`` accumulation. Reset on ``/login``
    # so that the time gap between a previous (possibly crashed) session and
    # this fresh login is never counted toward online time.
    last_time_spent_update: Mapped[object] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    # GPU model reported by the client on login
    gpu: Mapped[str | None] = mapped_column(String(255), nullable=True)

    # Program version reported by the client on login
    version: Mapped[str | None] = mapped_column(String(64), nullable=True)

    __table_args__ = (
        CheckConstraint("char_length(name) > 0", name="ck_users_name_nonempty"),
    )


class Resource(Base):
    __tablename__ = "resources"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id"), nullable=False
    )

    name: Mapped[str] = mapped_column(Text, nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    particles: Mapped[int] = mapped_column(Integer, nullable=False)
    version: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    content: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    picture: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    num_downloads: Mapped[int] = mapped_column(Integer, nullable=False)

    timestamp: Mapped[object] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    # Workspace type for the simulation:
    #   0 -> Public, 1 -> AlienProject, 2 -> Private (see source/Network/Definitions.h).
    workspace: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default="0"
    )
    size: Mapped[int] = mapped_column(
        BigInteger, nullable=False, server_default="0"
    )

    type: Mapped[int | None] = mapped_column(Integer, nullable=True)


class UserLike(Base):
    __tablename__ = "userlikes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id"), nullable=False
    )
    simulation_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("resources.id"), nullable=False
    )

    type: Mapped[int | None] = mapped_column(Integer, nullable=True)


class AnonymousLike(Base):
    __tablename__ = "anonymouslikes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    install_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    simulation_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("resources.id"), nullable=False
    )
    type: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")

    timestamp: Mapped[object] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        UniqueConstraint("install_hash", "simulation_id", name="uq_anonymouslikes_install_simulation"),
    )


class ActiveSimulatorCount(Base):
    __tablename__ = "active_simulator_counts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    timestamp: Mapped[object] = mapped_column(DateTime(timezone=True), nullable=False)

    count: Mapped[int] = mapped_column(Integer, nullable=False)

    last_day_count: Mapped[int | None] = mapped_column(Integer, nullable=True)


# --- FastAPI app ---
app = FastAPI()

# The web application of ALIEN may be served from any host. The login data are ordinary form fields rather than cookies, so a foreign page
# gains no access to an account by this.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Maximum number of seconds a single ``/refreshlogin`` call may add to
# ``time_spent``. The C++ client only refreshes its login when the in-game
# browser opens (see ``PersisterWorker::processRequest`` for
# ``GetNetworkResourcesRequest``), so the gap between two refreshes does not
# always reflect time actually spent online: the user might leave the app
# idle, leave a tab open overnight, or the program might crash without
# calling ``/logout``. Capping each accumulation prevents such offline /
# idle gaps from inflating the counter. 30 minutes is generous enough to
# cover normal usage between two browser opens while still bounding the
# damage of a long absence.
TIME_SPENT_MAX_GAP_SECONDS = 30 * 60


# Columns that were introduced after their table, mapped to the SQL type used
# by the ``ALTER TABLE`` fallback in ``_add_missing_columns``. All of them are
# nullable so that existing rows stay valid without a backfill.
USERS_ADDED_COLUMNS = {
    "last_time_spent_update": "TIMESTAMP WITH TIME ZONE",
    "version": "VARCHAR(64)",
}
ACTIVE_SIMULATOR_COUNTS_ADDED_COLUMNS = {
    "last_day_count": "INTEGER",
}


def _add_missing_columns(table: str, added_columns: dict[str, str]):
    """Add columns introduced after the initial release.

    ``Base.metadata.create_all`` only creates *missing tables*; it does not
    migrate existing tables. For deployments upgrading from an earlier
    revision we add the columns listed in ``added_columns`` on startup if they
    are not present yet. Production runs on PostgreSQL (see ``README.md``);
    the test suite uses SQLite but always starts from a fresh database, so the
    freshly-created schema already contains the columns and these ALTERs are
    never executed there.
    """
    from sqlalchemy import inspect, text

    inspector = inspect(engine)
    if not inspector.has_table(table):
        return
    existing_cols = {col["name"] for col in inspector.get_columns(table)}
    missing = {
        name: sql_type
        for name, sql_type in added_columns.items()
        if name not in existing_cols
    }
    if not missing:
        return
    with engine.begin() as conn:
        for name, sql_type in missing.items():
            conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}"))


def _ensure_users_schema():
    _add_missing_columns("users", USERS_ADDED_COLUMNS)


def _ensure_active_simulator_counts_schema():
    _add_missing_columns("active_simulator_counts", ACTIVE_SIMULATOR_COUNTS_ADDED_COLUMNS)


@app.on_event("startup")
def startup():
    # creates tables only if they don't exist
    Base.metadata.create_all(bind=engine)
    _ensure_users_schema()
    _ensure_active_simulator_counts_schema()

@app.get("/health")
def health():
    return {"status": "ok"}


# --- Active simulator count ---
# Every running instance of the graphical program fetches
# ``/getversionedsimulationlist`` on startup and then every 20 minutes. The
# command-line interface does not need that list and calls
# ``/reportactivesimulator`` instead, every 5 minutes after its start. The
# server remembers the callers of the last ``LAST_DAY_SECONDS``. The callers of
# the last ``ACTIVE_SIMULATOR_TIMEOUT_SECONDS`` are the running simulators, all
# of them are the simulators of the last day. Callers are told apart by a keyed
# hash of their IP address, IPv6 addresses reduced to their /64 prefix because
# hosts change their interface identifier, and by a keyed hash of their account
# if they are logged in. Each account at an address counts, callers without
# login only count if their address has no account, so a login during the run
# does not count twice. The key is random and, like the hashes, kept in memory
# only, never in the database.
# Clients that opt out send ``countAsActive=false`` or do not report and are
# not recorded. This requires a single server process, which is how the server
# is deployed. The last day count only covers the callers since the recording
# start, so it is withheld during the first ``LAST_DAY_SECONDS``. Beyond
# ``MAX_ACTIVE_SIMULATORS`` callers the one with the oldest call is dropped, so
# a flood of addresses cannot block new callers for a whole day.
#
# A restart of the service keeps the recording: on shutdown the server writes
# key, hashes and recording start to ``ACTIVE_SIMULATOR_HANDOVER_FILE_NAME`` in
# the runtime directory that systemd keeps in RAM and passes as
# ``RUNTIME_DIRECTORY``, and the next process takes them over and deletes the
# file. A handover older than ``ACTIVE_SIMULATOR_HANDOVER_MAX_DOWNTIME_SECONDS``
# is discarded, because the callers of a longer downtime are missing, and so is
# one of another ``ACTIVE_SIMULATOR_HANDOVER_VERSION``, which changes with the
# hashing or the file format.
ACTIVE_SIMULATOR_TIMEOUT_SECONDS = 25 * 60
LAST_DAY_SECONDS = 24 * 60 * 60
MAX_ACTIVE_SIMULATORS = 100_000
ACTIVE_SIMULATOR_ACCOUNT_SEPARATOR = ":"
ACTIVE_SIMULATOR_HANDOVER_FILE_NAME = "active-simulators.json"
ACTIVE_SIMULATOR_HANDOVER_VERSION = 1
ACTIVE_SIMULATOR_HANDOVER_MAX_DOWNTIME_SECONDS = 60

_recording_start_time = time.monotonic()
_active_simulator_key = secrets.token_bytes(32)
_active_simulators: OrderedDict[str, float] = OrderedDict()
_active_simulators_lock = threading.Lock()
_active_simulator_logger = logging.getLogger("alien-server.activesimulators")


def _remove_expired_simulators(now: float):
    while _active_simulators and now - next(iter(_active_simulators.values())) > LAST_DAY_SECONDS:
        _active_simulators.popitem(last=False)


def _caller_address(host: str, ipv6_prefix: int = 64) -> str:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped is not None:
            return str(address.ipv4_mapped)
        return str(ipaddress.IPv6Network((address, ipv6_prefix), strict=False))
    return str(address)


def _active_simulator_hash(value: str) -> str:
    return hmac.new(_active_simulator_key, value.encode("utf-8"), hashlib.sha256).hexdigest()


def _record_active_simulator(request: Request, user: "User | None"):
    if request.client is None:
        return
    caller = _active_simulator_hash(_caller_address(request.client.host))
    if user is not None:
        caller += ACTIVE_SIMULATOR_ACCOUNT_SEPARATOR + _active_simulator_hash(str(user.id))
    now = time.monotonic()
    with _active_simulators_lock:
        _remove_expired_simulators(now)
        _active_simulators[caller] = now
        _active_simulators.move_to_end(caller)
        if len(_active_simulators) > MAX_ACTIVE_SIMULATORS:
            _active_simulators.popitem(last=False)


def _count_simulators(callers: Iterable[str]) -> int:
    num_accounts_by_address = Counter()
    for caller in callers:
        address, _, account = caller.partition(ACTIVE_SIMULATOR_ACCOUNT_SEPARATOR)
        num_accounts_by_address[address] += 1 if account else 0
    return sum(max(1, num_accounts) for num_accounts in num_accounts_by_address.values())


def _count_active_simulators() -> int:
    now = time.monotonic()
    with _active_simulators_lock:
        _remove_expired_simulators(now)
        return _count_simulators(
            takewhile(lambda caller: now - _active_simulators[caller] <= ACTIVE_SIMULATOR_TIMEOUT_SECONDS, reversed(_active_simulators))
        )


def _count_last_day_simulators() -> int | None:
    now = time.monotonic()
    if now - _recording_start_time < LAST_DAY_SECONDS:
        return None
    with _active_simulators_lock:
        _remove_expired_simulators(now)
        return _count_simulators(_active_simulators)


@app.get("/getactivesimulatorcount")
def get_active_simulator_count():
    result = {"activeSimulators": _count_active_simulators()}
    last_day_count = _count_last_day_simulators()
    if last_day_count is not None:
        result["lastDaySimulators"] = last_day_count
    return result


@app.post("/reportactivesimulator")
def report_active_simulator(
    request: Request,
    userName: str | None = Form(None),
    password: str | None = Form(None),
):
    with Session(engine) as session:
        _record_active_simulator(request, _checked_optional_user(session, userName, password))
    return {"result": True}


def _active_simulator_handover_path() -> Path | None:
    runtime_directory = os.environ.get("RUNTIME_DIRECTORY")
    return Path(runtime_directory) / ACTIVE_SIMULATOR_HANDOVER_FILE_NAME if runtime_directory else None


@app.on_event("shutdown")
def hand_over_active_simulators():
    path = _active_simulator_handover_path()
    if path is None:
        return
    now = time.monotonic()
    with _active_simulators_lock:
        _remove_expired_simulators(now)
        handover = {
            "version": ACTIVE_SIMULATOR_HANDOVER_VERSION,
            "savedAt": time.time(),
            "recordingSeconds": now - _recording_start_time,
            "key": _active_simulator_key.hex(),
            "simulators": [[caller_hash, now - last_seen] for caller_hash, last_seen in _active_simulators.items()],
        }
    try:
        with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as file:
            json.dump(handover, file)
    except OSError:
        _active_simulator_logger.exception("Failed to hand over the active simulators")


def _read_active_simulator_handover(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    finally:
        path.unlink(missing_ok=True)


@app.on_event("startup")
def take_over_active_simulators():
    global _recording_start_time, _active_simulator_key
    path = _active_simulator_handover_path()
    if path is None:
        return
    try:
        handover = _read_active_simulator_handover(path)
        if handover is None:
            return
        if handover.get("version") != ACTIVE_SIMULATOR_HANDOVER_VERSION:
            _active_simulator_logger.warning("Discarded the active simulators handed over in another format")
            return
        downtime = max(0.0, time.time() - handover["savedAt"])
        if downtime > ACTIVE_SIMULATOR_HANDOVER_MAX_DOWNTIME_SECONDS:
            _active_simulator_logger.warning("Discarded the active simulators handed over %.0f seconds ago", downtime)
            return
        handover_time = time.monotonic() - downtime
        key = bytes.fromhex(handover["key"])
        recording_start_time = handover_time - handover["recordingSeconds"]
        simulators = OrderedDict((caller_hash, handover_time - age) for caller_hash, age in handover["simulators"])
    except Exception:
        _active_simulator_logger.exception("Failed to take over the active simulators")
        return
    with _active_simulators_lock:
        _active_simulator_key = key
        _recording_start_time = recording_start_time
        _active_simulators.clear()
        _active_simulators.update(simulators)


# --- Active simulator history ---
# The active simulator count is stored in ``active_simulator_counts`` at every
# full hour (UTC), together with the last day count once it is available. It
# only covers the callers since the recording start, so the snapshots of the
# first ``ACTIVE_SIMULATOR_TIMEOUT_SECONDS`` are skipped instead of storing a
# count that is too low.
ACTIVE_SIMULATOR_HISTORY_INTERVAL_SECONDS = 60 * 60

_active_simulator_history_stop = threading.Event()


def _store_active_simulator_count(timestamp: datetime):
    if time.monotonic() - _recording_start_time < ACTIVE_SIMULATOR_TIMEOUT_SECONDS:
        return
    count = _count_active_simulators()
    last_day_count = _count_last_day_simulators()
    with Session(engine) as session:
        with session.begin():
            session.add(ActiveSimulatorCount(timestamp=timestamp, count=count, last_day_count=last_day_count))


def _store_active_simulator_counts_hourly():
    interval = ACTIVE_SIMULATOR_HISTORY_INTERVAL_SECONDS
    while True:
        snapshot_time = (time.time() // interval + 1) * interval
        while (remaining := snapshot_time - time.time()) > 0:
            if _active_simulator_history_stop.wait(remaining):
                return
        try:
            _store_active_simulator_count(datetime.fromtimestamp(snapshot_time, timezone.utc))
        except Exception:
            _active_simulator_logger.exception("Failed to store the active simulator count")


@app.on_event("startup")
def start_active_simulator_history():
    threading.Thread(target=_store_active_simulator_counts_hourly, daemon=True).start()


@app.on_event("shutdown")
def stop_active_simulator_history():
    _active_simulator_history_stop.set()


def _as_utc(timestamp: datetime) -> datetime:
    # SQLite returns naive datetimes even for ``DateTime(timezone=True)`` columns.
    if timestamp.tzinfo is None:
        return timestamp.replace(tzinfo=timezone.utc)
    return timestamp.astimezone(timezone.utc)


def _history_entry(timestamp: datetime, count: int, last_day_count: int | None) -> dict:
    entry = {"timestamp": _as_utc(timestamp).isoformat(), "activeSimulators": count}
    if last_day_count is not None:
        entry["lastDaySimulators"] = last_day_count
    return entry


@app.get("/getactivesimulatorhistory")
def get_active_simulator_history():
    with Session(engine) as session:
        rows = session.execute(
            select(ActiveSimulatorCount.timestamp, ActiveSimulatorCount.count, ActiveSimulatorCount.last_day_count).order_by(
                ActiveSimulatorCount.timestamp
            )
        ).all()
    return [_history_entry(timestamp, count, last_day_count) for timestamp, count, last_day_count in rows]


# --- Helpers ---
def _hash_password(password: str, salt: str) -> str:
    return hashlib.sha256(password.encode("utf-8") + salt.encode("utf-8")).hexdigest()


def _hash_email(email: str) -> str:
    # Spaces are stripped and the address is lowercased so that accounts cannot
    # be multiplied by varying the spelling of one and the same address.
    normalized = email.replace(" ", "").lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _legacy_hash_email(email: str) -> str:
    # Hash format used before addresses were lowercased. Accounts created back
    # then still carry it, so it is accepted alongside the current format.
    return hashlib.sha256(email.replace(" ", "").encode("utf-8")).hexdigest()


def _email_hashes(email: str) -> list[str]:
    hashes = [_hash_email(email)]
    legacy = _legacy_hash_email(email)
    if legacy not in hashes:
        hashes.append(legacy)
    return hashes


def _email_matches(user: "User", email: str) -> bool:
    return any(hmac.compare_digest(user.email_hash, h) for h in _email_hashes(email))


def _new_salt() -> str:
    # 32 hex chars (16 random bytes), fits in VARCHAR(64).
    return secrets.token_hex(16)


def _new_activation_code() -> str:
    # 6 hex characters
    return secrets.token_hex(3)


# --- Email delivery ----------------------------------------------------------
# SMTP configuration, sourced from environment variables. Email delivery is
# optional: if SMTP_HOST is not set, the server logs a warning and skips
# sending. This keeps the endpoint usable in dev/CI without an SMTP server,
# while still sending real activation emails in production.
#
# In production set (e.g. via /etc/alien-server.env):
#   SMTP_HOST=alfa3211.alfahosting-server.de
#   SMTP_PORT=465
#   SMTP_USE_SSL=true
#   SMTP_USERNAME=<smtp user>
#   SMTP_PASSWORD=<smtp pass>
#   SMTP_FROM="User registration <info@alien-project.org>"
_SMTP_FROM_DEFAULT = "User registration <info@alien-project.org>"

_logger = logging.getLogger("alien-server.email")


def _send_activation_email(recipient: str, user_name: str, activation_code: str) -> bool:
    """Send the activation code to ``recipient``.

    Returns True if the message was handed off to the SMTP server, False if
    SMTP is not configured or delivery failed. Failures are logged but never
    raised: the caller should still succeed even when email delivery is
    unavailable.
    """
    host = os.getenv("SMTP_HOST")
    if not host:
        _logger.warning(
            "SMTP_HOST not set; skipping activation email for user %r", user_name
        )
        return False

    port = int(os.getenv("SMTP_PORT", "465"))
    username = os.getenv("SMTP_USERNAME")
    password = os.getenv("SMTP_PASSWORD")
    use_ssl = os.getenv("SMTP_USE_SSL", "true").lower() in ("1", "true", "yes")
    sender = os.getenv("SMTP_FROM", _SMTP_FROM_DEFAULT)

    msg = EmailMessage()
    msg["Subject"] = (
        f"Artificial Life Environment: confirmation code for user '{user_name}'"
    )
    msg["From"] = sender
    msg["To"] = recipient
    msg.set_content(
        f"Your confirmation code for user '{user_name}' is:\n\n{activation_code}"
    )

    try:
        if use_ssl:
            with smtplib.SMTP_SSL(host, port, timeout=30) as smtp:
                if username and password:
                    smtp.login(username, password)
                smtp.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=30) as smtp:
                smtp.starttls()
                if username and password:
                    smtp.login(username, password)
                smtp.send_message(msg)
        return True
    except (OSError, smtplib.SMTPException) as exc:
        _logger.error("Failed to send activation email to %r: %s", recipient, exc)
        return False


# --- Discord notifications ---------------------------------------------------
# Discord webhook notifications are sent for key events (new user, new/updated
# resource). Sending is conditional on the ``DISCORD_WEBHOOK_URL`` environment
# variable being set. When the variable is absent (e.g. during CI / pytest
# runs) all notification functions are no-ops. Failures are logged but never
# raised so that the API endpoint still succeeds even when Discord is
# unreachable.

_DISCORD_AVATAR_URL = "https://raw.githubusercontent.com/chrxh/alien/develop/resources/images/logo.png"
_DISCORD_GALAXY_ICON = "https://raw.githubusercontent.com/chrxh/alien/develop/resources/images/galaxy.png"
_DISCORD_GENOME_ICON = "https://raw.githubusercontent.com/chrxh/alien/develop/resources/images/genome.png"
_DISCORD_USERPIC_ICON = "https://raw.githubusercontent.com/chrxh/alien/develop/resources/images/userpic.png"
# _DISCORD_AVATAR_URL = "https://alien-project.org/alien-server/logo.png"
# _DISCORD_GALAXY_ICON = "https://alien-project.org/alien-server/galaxy.png"
# _DISCORD_GENOME_ICON = "https://alien-project.org/alien-server/genome.png"
# _DISCORD_USERPIC_ICON = "https://alien-project.org/alien-server/userpic.png"

_DISCORD_PICTURE_FILENAME = "preview.jpg"

_discord_logger = logging.getLogger("alien-server.discord")


def _build_discord_multipart_body(boundary: str, payload: dict, picture: bytes) -> bytes:
    """Encode the message and the preview picture as a multipart form.

    Discord hosts the attached file itself, so the picture survives in the
    channel regardless of what happens to the resource later on.
    """
    separator = f"--{boundary}\r\n".encode("utf-8")

    body = bytearray(separator)
    body += b'Content-Disposition: form-data; name="payload_json"\r\n'
    body += b"Content-Type: application/json\r\n\r\n"
    body += json.dumps(payload, ensure_ascii=False).encode("utf-8")
    body += b"\r\n"

    body += separator
    body += f'Content-Disposition: form-data; name="files[0]"; filename="{_DISCORD_PICTURE_FILENAME}"\r\n'.encode("utf-8")
    body += b"Content-Type: image/jpeg\r\n\r\n"
    body += picture
    body += b"\r\n"

    body += f"--{boundary}--\r\n".encode("utf-8")
    return bytes(body)


def _send_discord_message(payload: dict, picture: bytes | None = None) -> bool:
    webhook_url = os.getenv("DISCORD_WEBHOOK_URL")
    if not webhook_url:
        _discord_logger.warning("DISCORD_WEBHOOK_URL not set; skipping Discord notification")
        return False

    headers = {
        "Accept": "*/*",
        # Pick one of these; “curl” UA often works well:
        "User-Agent": "curl/8.0.0",
        # or:
        # "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) alien-server/1.0",
    }

    if picture:
        boundary = "alien-" + secrets.token_hex(16)
        body = _build_discord_multipart_body(boundary, payload, picture)
        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
    else:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(webhook_url, data=body, headers=headers, method="POST")

    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            # Discord webhooks return 204 on success
            return 200 <= resp.status < 300 or resp.status == 204
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        _discord_logger.error("Discord HTTPError %s: %s", exc.code, detail)
        return False
    except Exception as exc:
        _discord_logger.error("Failed to send Discord notification: %s", exc)
        return False

def _discord_notify_new_user(user_name: str, gpu: str | None) -> None:
    fields = [{"name": "Name", "value": user_name, "inline": True}]
    if gpu:
        fields.append({"name": "Powered by", "value": gpu, "inline": True})
    _send_discord_message(
        {
            "username": "alien-project",
            "avatar_url": _DISCORD_AVATAR_URL,
            "content": "",
            "embeds": [
                {
                    "author": {
                        "name": "New simulator added to the database",
                        "icon_url": _DISCORD_USERPIC_ICON,
                    },
                    "fields": fields,
                }
            ],
        }
    )


def _discord_notify_resource(
    title: str,
    sim_name: str,
    user_name: str,
    description: str,
    width: int,
    height: int,
    particles: int,
    sim_type: int,
    picture: bytes | None = None,
) -> None:
    """Send a Discord notification for a new or updated simulation/genome."""
    if sim_type == 0:
        particles_str = (
            f"{particles}" if particles < 1000 else f"{particles // 1000} K"
        )
        embed = {
            "author": {
                "name": title,
                "icon_url": _DISCORD_GALAXY_ICON,
            },
            "title": sim_name,
            "description": description,
            "fields": [
                {"name": "User", "value": user_name, "inline": True},
                {"name": "Size", "value": f"{width} x {height}", "inline": True},
                {"name": "Objects", "value": particles_str, "inline": True},
            ],
        }
    else:
        embed = {
            "author": {
                "name": title,
                "icon_url": _DISCORD_GENOME_ICON,
            },
            "title": sim_name,
            "description": description,
            "fields": [
                {"name": "User", "value": user_name, "inline": True},
                {"name": "Cells", "value": str(particles), "inline": True},
            ],
        }
    if picture:
        embed["image"] = {"url": f"attachment://{_DISCORD_PICTURE_FILENAME}"}
    _send_discord_message(
        {
            "username": "alien-project",
            "avatar_url": _DISCORD_AVATAR_URL,
            "content": "",
            "embeds": [embed],
        },
        picture,
    )


def _is_activated(user: "User") -> bool:
    # NULL to mark an activated user.
    return not user.activation_code


def _check_password(user: "User", password: str) -> bool:
    expected = _hash_password(password, user.salt)
    return hmac.compare_digest(expected, user.pw_hash) and _is_activated(user)


def _check_password_and_activation_code(user: "User", password: str, activation_code: str) -> bool:
    expected = _hash_password(password, user.salt)
    return (
        hmac.compare_digest(expected, user.pw_hash)
        and (user.activation_code or "") == activation_code
    )


def _is_valid_user_name(user_name: str) -> bool:
    return bool(user_name) and " " not in user_name


def _get_user_by_name(session: Session, user_name: str) -> "User | None":
    return session.execute(select(User).where(User.name == user_name)).scalar_one_or_none()


# --- Workspace types (matching source/Network/Definitions.h) ---
_WORKSPACE_PUBLIC = 0
_WORKSPACE_ALIEN_PROJECT = 1
_WORKSPACE_PRIVATE = 2

# Special user name allowed to publish into the curated alien-project workspace.
_ALIEN_PROJECT_USER_NAME = "alien-project"


def _parse_int(value: object, default: int = 0) -> int:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return default


# Maximum allowed simulation upload size. Generous on purpose: real-world
# simulations easily exceed Starlette's 1 MB default ``max_part_size`` for
# regular form fields, and the alien client may send the binary payload as
# either an ``UploadFile`` (when its multipart part has a ``filename``) or as
# a plain form field (older client builds). We must accept both shapes.
_MAX_UPLOAD_SIZE = 256 * 1024 * 1024  # 256 MB

# Maximum allowed size of the preview picture. The client sends a JPG encoded
# thumbnail of a few hundred pixels, so this is far above what is needed.
_MAX_PICTURE_SIZE = 1024 * 1024  # 1 MB

# Storage quota per user: the summed content size of all simulations and
# genomes one user may keep on the server, private ones included. Uploads and
# replacements that would push a user beyond it are rejected; the client
# already names an exceeded storage limit as a possible cause when an upload
# fails (see ``PersisterWorker::processRequest``).
_MAX_TOTAL_SIZE_PER_USER = 1024 * 1024 * 1024  # 1 GB

# Maximum number of simulations the gallery may request pictures for at once.
_MAX_PICTURES_PER_REQUEST = 64


async def _read_binary_part(value: object) -> bytes:
    """Return the raw bytes of a multipart part, whatever shape it has."""
    if hasattr(value, "read") and hasattr(value, "filename"):
        return await value.read()
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    return str(value).encode("utf-8", "surrogateescape")


async def _read_resource_form(request: Request) -> tuple[dict[str, str], bytes, bytes]:
    """Parse a multipart form for the resource upload endpoints.

    Returns a ``(fields, content, picture)`` tuple where ``fields`` contains
    all non-binary form values as strings, ``content`` is the simulation
    payload and ``picture`` is the optional JPG preview picture (empty when
    the client does not send one). Raises :class:`HTTPException` on malformed
    input.

    This intentionally does the parsing itself (rather than relying on
    ``Form``/``File`` parameter declarations) so that:

    * Starlette's per-form-part size limit is raised to ``_MAX_UPLOAD_SIZE``,
      allowing realistically sized simulation payloads.
    * The ``content`` part is accepted whether or not the C++ client
      attaches a ``filename`` to its multipart part (older builds did not,
      newer builds do).
    """
    try:
        form = await request.form(
            max_files=64,
            max_fields=64,
            max_part_size=_MAX_UPLOAD_SIZE,
        )
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=400, detail=f"Invalid multipart body: {exc}")

    fields: dict[str, str] = {}
    content: bytes | None = None
    picture: bytes = b""
    for key, value in form.multi_items():
        # ``request.form()`` returns Starlette ``UploadFile`` instances when a
        # multipart part has a ``filename`` parameter, otherwise plain strings.
        # Rely on duck typing for ``UploadFile`` because Starlette's and
        # FastAPI's classes are not the same type.
        is_upload = hasattr(value, "read") and hasattr(value, "filename")
        if key == "content":
            content = await _read_binary_part(value)
        elif key == "picture":
            picture = await _read_binary_part(value)
        else:
            if is_upload:
                fields[key] = (await value.read()).decode("utf-8", "replace")
            else:
                fields[key] = str(value)
    if content is None:
        raise HTTPException(
            status_code=400, detail='Missing required form field "content".'
        )
    if len(picture) > _MAX_PICTURE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f'Form field "picture" exceeds {_MAX_PICTURE_SIZE} bytes.',
        )
    return fields, content, picture


def _require_field(fields: dict[str, str], name: str) -> str:
    value = fields.get(name)
    if value is None:
        raise HTTPException(
            status_code=400, detail=f'Missing required form field "{name}".'
        )
    return value


def _checked_user(session: Session, user_name: str, password: str) -> "User | None":
    """Return the user iff name+password are valid (and account is activated)."""
    user = _get_user_by_name(session, user_name)
    if user is None or not _check_password(user, password):
        return None
    return user


def _checked_optional_user(session: Session, user_name: str | None, password: str | None) -> "User | None":
    return _checked_user(session, user_name, password) if user_name and password else None


# --- API endpoints (form-encoded, matching the C++ NetworkService client) ---
@app.post("/createuser")
def create_user(
    userName: str = Form(...),
    password: str = Form(...),
    email: str = Form(...),
):
    if not _is_valid_user_name(userName):
        return {"result": False}

    # Stripped spaces from the email before hashing AND before
    # using it as the SMTP recipient.
    normalized_email = email.replace(" ", "")

    salt = _new_salt()
    pw_hash = _hash_password(password, salt)
    email_hash = _hash_email(email)
    activation_code = _new_activation_code()

    with Session(engine) as session:
        with session.begin():
            existing = _get_user_by_name(session, userName)
            if existing is not None:
                # If the previous record is still pending activation, replace it.
                # Otherwise the user name is already taken.
                if _is_activated(existing):
                    return {"result": False}
                session.execute(delete(User).where(User.name == userName))

            # One account per email address. Records that are still pending
            # activation do not claim the address and are dropped, so a failed
            # registration attempt cannot lock the address out permanently.
            email_hashes = _email_hashes(email)
            others = (
                session.execute(select(User).where(User.email_hash.in_(email_hashes)))
                .scalars()
                .all()
            )
            if any(_is_activated(other) for other in others):
                return {"result": False}
            session.execute(delete(User).where(User.email_hash.in_(email_hashes)))

            session.add(
                User(
                    name=userName,
                    pw_hash=pw_hash,
                    email_hash=email_hash,
                    salt=salt,
                    activation_code=activation_code,
                    flags=0,
                )
            )

    # Send the activation code to the user's email address.
    if not _send_activation_email(normalized_email, userName, activation_code):
        return {"result": False}
    return {"result": True}


@app.post("/activateuser")
def activate_user(
    userName: str = Form(...),
    password: str = Form(...),
    activationCode: str = Form(...),
    gpu: str | None = Form(None),
):
    with Session(engine) as session:
        with session.begin():
            user = _get_user_by_name(session, userName)
            if user is None or not _check_password_and_activation_code(user, password, activationCode):
                return {"result": False}

            session.execute(
                update(User).where(User.name == userName).values(activation_code=None)
            )

    _discord_notify_new_user(userName, gpu)
    return {"result": True}


@app.post("/login")
def login(
    userName: str = Form(...),
    password: str = Form(...),
    gpu: str | None = Form(None),
    version: str | None = Form(None),
):
    # errorCode:
    #   0 -> user exists but is not activated yet
    #   1 -> default (e.g. unknown user / wrong password)
    error_code = 1
    success = False

    with Session(engine) as session:
        with session.begin():
            user = _get_user_by_name(session, userName)
            if user is not None and not _is_activated(user):
                error_code = 0

            if user is not None and _check_password(user, password):
                session.execute(
                    update(User)
                    .where(User.name == userName)
                    .values(
                        flags=1,
                        timestamp=func.now(),
                        gpu=(gpu or ""),
                        version=(version or ""),
                        # Reset the 20-minute tick clock so that time spent
                        # offline (between this login and the previous logout)
                        # is never counted by /refreshlogin.
                        last_time_spent_update=func.now(),
                    )
                )
                success = True

    # Discord notifications are intentionally not sent.
    response = {"result": success, "errorCode": error_code}
    if success:
        # A string like ``contentSize`` of /getversionedsimulationlist. The
        # client shows with it how much storage the account has left.
        response["storageLimit"] = str(_MAX_TOTAL_SIZE_PER_USER)
    return response


@app.post("/logout")
def logout(
    userName: str = Form(...),
    password: str = Form(...),
):
    with Session(engine) as session:
        with session.begin():
            user = _get_user_by_name(session, userName)
            if user is None or not _check_password(user, password):
                return {"result": False}

            session.execute(
                update(User)
                .where(User.name == userName)
                .values(flags=0, timestamp=func.now())
            )
    return {"result": True}


@app.post("/refreshlogin")
def refresh_login(
    userName: str = Form(...),
    password: str = Form(...),
    # Optional so that clients predating this parameter keep working: when it
    # is absent the stored GPU is left untouched.
    gpu: str | None = Form(None),
):
    from datetime import datetime, timedelta, timezone

    with Session(engine) as session:
        with session.begin():
            user = _get_user_by_name(session, userName)
            if user is None or not _check_password(user, password):
                return {"result": False}

            # Accumulate the elapsed time since the previous refresh into
            # ``time_spent`` (counted in seconds). The increment is capped at
            # ``TIME_SPENT_MAX_GAP_SECONDS`` so idle browsers, sporadic
            # refreshes, or sessions interrupted by a client crash (where
            # ``/logout`` is never called and the next reconnect happens hours
            # later) do not inflate the counter with offline time.
            try:
                db_now = session.execute(select(func.now())).scalar_one()
            except Exception:
                db_now = datetime.now(timezone.utc)
            if db_now is not None and db_now.tzinfo is None:
                db_now = db_now.replace(tzinfo=timezone.utc)

            last_tick = user.last_time_spent_update
            if last_tick is not None and last_tick.tzinfo is None:
                last_tick = last_tick.replace(tzinfo=timezone.utc)

            elapsed_seconds = 0
            if last_tick is not None and db_now is not None:
                gap = (db_now - last_tick).total_seconds()
                # Negative gaps (clock skew) and gaps larger than the cap are
                # both clamped. ``last_time_spent_update is None`` only happens
                # if the column was never initialised by /login (legacy rows);
                # in that case we count nothing for this refresh and just set
                # the timestamp so the next refresh has a baseline.
                elapsed_seconds = max(0, min(int(gap), TIME_SPENT_MAX_GAP_SECONDS))

            values = {
                "flags": 1,
                "timestamp": func.now(),
                "last_time_spent_update": func.now(),
            }
            if gpu is not None:
                values["gpu"] = gpu
            if elapsed_seconds > 0:
                values["time_spent"] = func.coalesce(
                    User.time_spent + elapsed_seconds, elapsed_seconds
                )

            session.execute(
                update(User).where(User.name == userName).values(**values)
            )
    return {"result": True}


@app.post("/deleteuser")
def delete_user(
    userName: str = Form(...),
    password: str = Form(...),
):
    with Session(engine) as session:
        with session.begin():
            user = _get_user_by_name(session, userName)
            if user is None or not _check_password(user, password):
                return {"result": False}

            # Delete dependent rows first (foreign keys to "users"):
            #   - userlikes:    references the user directly via user_id
            #   - userlikes:    references the user's resources via simulation_id
            #   - resources:    references the user via user_id
            user_id = user.id
            user_sim_ids = list(
                session.execute(
                    select(Resource.id).where(Resource.user_id == user_id)
                ).scalars()
            )
            session.execute(delete(UserLike).where(UserLike.user_id == user_id))
            if user_sim_ids:
                session.execute(
                    delete(UserLike).where(UserLike.simulation_id.in_(user_sim_ids))
                )
                session.execute(
                    delete(AnonymousLike).where(AnonymousLike.simulation_id.in_(user_sim_ids))
                )
            session.execute(delete(Resource).where(Resource.user_id == user_id))
            session.execute(delete(User).where(User.id == user_id))
    return {"result": True}


@app.post("/resetpw")
def reset_password(
    userName: str = Form(...),
    email: str = Form(...),
):
    normalized_email = email.replace(" ", "")
    activation_code = _new_activation_code()

    with Session(engine) as session:
        with session.begin():
            user = _get_user_by_name(session, userName)
            if user is None or not _email_matches(user, email):
                return {"result": False}

            session.execute(
                update(User)
                .where(User.name == userName)
                .values(activation_code=activation_code)
            )

    # Email the new activation code. Best-effort:
    # we still report success on SMTP failure so the caller's flow isn't broken
    # by transient mail-server issues.
    _send_activation_email(normalized_email, userName, activation_code)
    return {"result": True}


@app.post("/setnewpw")
def set_new_password(
    userName: str = Form(...),
    newPassword: str = Form(...),
    activationCode: str = Form(...),
):
    with Session(engine) as session:
        with session.begin():
            user = _get_user_by_name(session, userName)
            if user is None or (user.activation_code or "") != activationCode:
                return {"result": False}

            salt = _new_salt()
            pw_hash = _hash_password(newPassword, salt)
            session.execute(
                update(User)
                .where(User.name == userName)
                .values(pw_hash=pw_hash, salt=salt, activation_code=None)
            )
    return {"result": True}


# --- Resource endpoints ------------------------------------------------------
# All public resource queries are anonymous; private resources are filtered to
# the calling user via userName/password (when supplied).


@app.post("/getversionedsimulationlist")
def get_versioned_simulation_list(
    request: Request,
    userName: str | None = Form(None),
    password: str | None = Form(None),
    version: str | None = Form(None),
    countAsActive: str = Form("true"),
):
    """Return all visible simulations (the C++ getNetworkResources endpoint).

    Private (workspace=2) entries are only returned to their owner. The
    ``version`` parameter is accepted for client compatibility and currently
    not used to filter results. ``countAsActive`` is a string because FastAPI
    reads a missing bool form field as false, but clients that do not send it
    still count as active.
    """
    _ = version
    _forget_expired_anonymous_callers()

    with Session(engine) as session:
        caller = _checked_optional_user(session, userName, password)
        if countAsActive.lower() != "false":
            _record_active_simulator(request, caller)

        # Aggregate likes by (simulation_id, type).
        likes_by_sim: dict[int, dict[int, int]] = {}
        for like_table in (UserLike, AnonymousLike):
            likes_rows = session.execute(
                select(like_table.simulation_id, like_table.type, func.count())
                .group_by(like_table.simulation_id, like_table.type)
            ).all()
            for sim_id, like_type, num in likes_rows:
                normalized_type = 0 if like_type is None else int(like_type)
                bucket = likes_by_sim.setdefault(sim_id, {})
                bucket[normalized_type] = bucket.get(normalized_type, 0) + int(num)

        sims = session.execute(
            select(
                Resource.id,
                Resource.name,
                Resource.description,
                User.name,
                Resource.width,
                Resource.height,
                Resource.particles,
                Resource.version,
                Resource.timestamp,
                Resource.num_downloads,
                Resource.size,
                Resource.workspace,
                Resource.type,
            ).join(User, User.id == Resource.user_id, isouter=True)
        ).all()

        result = []
        for (
            sim_id,
            sim_name,
            description,
            owner_name,
            width,
            height,
            particles,
            sim_version,
            timestamp,
            num_downloads,
            size,
            workspace,
            sim_type,
        ) in sims:
            if int(workspace) == _WORKSPACE_PRIVATE and (
                caller is None or owner_name != caller.name
            ):
                continue

            likes_by_type = likes_by_sim.get(sim_id, {})
            total_likes = sum(likes_by_type.values())
            result.append(
                {
                    "id": int(sim_id),
                    "simulationName": sim_name or "",
                    "userName": owner_name or "",
                    "description": description or "",
                    "width": int(width),
                    "height": int(height),
                    "particles": int(particles),
                    "version": sim_version or "",
                    # The C++ client parses ``timestamp`` and ``contentSize``
                    # as strings (see NetworkResourceParserService.cpp).
                    "timestamp": "" if timestamp is None else str(timestamp),
                    "contentSize": str(int(size)),
                    "likes": int(total_likes),
                    # boost::property_tree expects a JSON object here; emit
                    # string-keyed entries so the parser maps them by like type.
                    "likesByType": {str(k): v for k, v in likes_by_type.items()},
                    "numDownloads": int(num_downloads),
                    "workspace": int(workspace),
                    "type": 0 if sim_type is None else int(sim_type),
                }
            )
        return result


@app.post("/getuserlist")
def get_user_list():
    with Session(engine) as session:
        # Stars received: total likes on resources owned by each user.
        stars_received_by_user: dict[int, int] = {}
        for like_table in (UserLike, AnonymousLike):
            stars_received_rows = session.execute(
                select(User.id, func.count())
                .select_from(User)
                .join(Resource, Resource.user_id == User.id)
                .join(like_table, like_table.simulation_id == Resource.id)
                .group_by(User.id)
            ).all()
            for uid, n in stars_received_rows:
                stars_received_by_user[uid] = stars_received_by_user.get(uid, 0) + int(n)

        # Stars given: userlikes authored by each user.
        likes_given_rows = session.execute(
            select(UserLike.user_id, func.count()).group_by(UserLike.user_id)
        ).all()
        likes_given_by_user = {uid: int(n) for uid, n in likes_given_rows}

        users = session.execute(
            select(User.id, User.name, User.timestamp, User.time_spent, User.gpu, User.flags)
            .where(User.activation_code.is_(None))
        ).all()

        # "Online" = active in the last 60 minutes AND flags=1.
        # "Last day online" = active in the last 24h.
        # Time arithmetic is done in Python so it works identically on
        # Postgres and SQLite, regardless of dialect-specific INTERVAL syntax.
        from datetime import datetime, timedelta, timezone

        # Compute "now" from the DB when possible so the cut-off uses the same
        # clock as the stored timestamps; fall back to wall-clock time.
        try:
            db_now = session.execute(select(func.now())).scalar_one()
        except Exception:
            db_now = datetime.now(timezone.utc)
        if db_now is not None and db_now.tzinfo is None:
            db_now = db_now.replace(tzinfo=timezone.utc)

        result = []
        for uid, name, ts, time_spent, gpu, flags in users:
            # Make the timestamp timezone-aware for comparison; SQLite returns
            # naive datetimes even for ``DateTime(timezone=True)`` columns.
            if ts is not None and ts.tzinfo is None:
                ts_aware = ts.replace(tzinfo=timezone.utc)
            else:
                ts_aware = ts

            online = bool(
                flags == 1
                and ts_aware is not None
                and (db_now - ts_aware) <= timedelta(minutes=60)
            )
            last_day_online = bool(
                ts_aware is not None and (db_now - ts_aware) <= timedelta(hours=24)
            )
            result.append(
                {
                    "userName": name or "",
                    "starsReceived": int(stars_received_by_user.get(uid, 0)),
                    "starsGiven": int(likes_given_by_user.get(uid, 0)),
                    "timestamp": "" if ts is None else str(ts),
                    "online": online,
                    "lastDayOnline": last_day_online,
                    "timeSpent": int(time_spent) if time_spent is not None else 0,
                    "gpu": gpu or "",
                }
            )
        return result


NUM_REACTION_TYPES = 49
ANONYMOUS_TOGGLES_PER_HOUR = 120
ANONYMOUS_INSTALLS_PER_DAY = 20
ANONYMOUS_LIKES_PER_SIMULATION_AND_DAY = 3
ANONYMOUS_CALLER_IPV6_PREFIX = 48
MAX_ANONYMOUS_CALLERS = 100_000


class _AnonymousCaller:
    def __init__(self):
        self.last_request_time = 0.0
        self.toggle_times: deque[float] = deque()
        self.install_times: dict[str, float] = {}
        self.like_times_by_simulation: dict[int, deque[float]] = {}


_anonymous_caller_key = secrets.token_bytes(32)
_anonymous_callers: OrderedDict[str, _AnonymousCaller] = OrderedDict()
_anonymous_callers_lock = threading.Lock()


def _is_valid_like_type(like_type: int) -> bool:
    return 0 <= like_type < NUM_REACTION_TYPES


def _is_valid_install_id(install_id: str | None) -> bool:
    return install_id is not None and 16 <= len(install_id) <= 64 and all(c in "0123456789abcdef" for c in install_id)


def _hash_install_id(install_id: str) -> str:
    return hashlib.sha256(install_id.encode("utf-8")).hexdigest()


def _get_anonymous_caller_hash(request: Request) -> str | None:
    if request.client is None:
        return None
    address = _caller_address(request.client.host, ANONYMOUS_CALLER_IPV6_PREFIX)
    return hmac.new(_anonymous_caller_key, address.encode("utf-8"), hashlib.sha256).hexdigest()


def _remove_expired_anonymous_callers(now: float):
    while _anonymous_callers and now - next(iter(_anonymous_callers.values())).last_request_time > LAST_DAY_SECONDS:
        _anonymous_callers.popitem(last=False)


def _forget_expired_anonymous_callers():
    with _anonymous_callers_lock:
        _remove_expired_anonymous_callers(time.monotonic())


def _touch_anonymous_caller(caller_hash: str, now: float) -> _AnonymousCaller:
    _remove_expired_anonymous_callers(now)
    caller = _anonymous_callers.pop(caller_hash, None) or _AnonymousCaller()
    caller.last_request_time = now
    _anonymous_callers[caller_hash] = caller
    if len(_anonymous_callers) > MAX_ANONYMOUS_CALLERS:
        _anonymous_callers.popitem(last=False)

    while caller.toggle_times and now - caller.toggle_times[0] > 60 * 60:
        caller.toggle_times.popleft()
    for install_hash, last_time in list(caller.install_times.items()):
        if now - last_time > LAST_DAY_SECONDS:
            del caller.install_times[install_hash]
    for sim_id, like_times in list(caller.like_times_by_simulation.items()):
        while like_times and now - like_times[0] > LAST_DAY_SECONDS:
            like_times.popleft()
        if not like_times:
            del caller.like_times_by_simulation[sim_id]
    return caller


def _allow_anonymous_toggle(caller_hash: str, install_hash: str) -> bool:
    now = time.monotonic()
    with _anonymous_callers_lock:
        caller = _touch_anonymous_caller(caller_hash, now)
        if len(caller.toggle_times) >= ANONYMOUS_TOGGLES_PER_HOUR:
            return False
        if install_hash not in caller.install_times and len(caller.install_times) >= ANONYMOUS_INSTALLS_PER_DAY:
            return False
        caller.toggle_times.append(now)
        caller.install_times[install_hash] = now
        return True


def _allow_new_anonymous_like(caller_hash: str, sim_id: int) -> bool:
    now = time.monotonic()
    with _anonymous_callers_lock:
        caller = _touch_anonymous_caller(caller_hash, now)
        like_times = caller.like_times_by_simulation.setdefault(sim_id, deque())
        if len(like_times) >= ANONYMOUS_LIKES_PER_SIMULATION_AND_DAY:
            return False
        like_times.append(now)
        return True


@app.post("/getlikedsimulations")
def get_liked_simulations(
    userName: str = Form(...),
    password: str = Form(...),
    installId: str | None = Form(None),
):
    with Session(engine) as session:
        user = _checked_user(session, userName, password)
        if user is None:
            return {"result": False}
        like_type_by_sim: dict[int, int] = {}
        if _is_valid_install_id(installId):
            anonymous_rows = session.execute(
                select(AnonymousLike.simulation_id, AnonymousLike.type).where(
                    AnonymousLike.install_hash == _hash_install_id(installId)
                )
            ).all()
            for sim_id, t in anonymous_rows:
                like_type_by_sim[int(sim_id)] = int(t)
        rows = session.execute(
            select(UserLike.simulation_id, UserLike.type).where(UserLike.user_id == user.id)
        ).all()
        for sim_id, t in rows:
            like_type_by_sim[int(sim_id)] = 0 if t is None else int(t)
        return [{"id": sim_id, "likeType": like_type} for sim_id, like_type in like_type_by_sim.items()]


@app.post("/getuserlikes")
def get_user_likes(
    simId: str = Form(...),
    likeType: str | None = Form(None),
):
    sim_id = _parse_int(simId)
    with Session(engine) as session:
        stmt = (
            select(User.name)
            .select_from(UserLike)
            .join(User, User.id == UserLike.user_id)
            .where(UserLike.simulation_id == sim_id)
        )
        if likeType is not None:
            lt = _parse_int(likeType)
            if lt == 0:
                # Match both explicit 0 and historical NULL entries.
                stmt = stmt.where(or_(UserLike.type == 0, UserLike.type.is_(None)))
            else:
                stmt = stmt.where(UserLike.type == lt)
        rows = session.execute(stmt).all()
        return [{"userName": name or ""} for (name,) in rows]


@app.post("/togglelikesimulation")
def toggle_like_simulation(
    userName: str = Form(...),
    password: str = Form(...),
    simId: str = Form(...),
    likeType: str | None = Form(None),
    installId: str | None = Form(None),
):
    sim_id = _parse_int(simId)
    new_like_type = _parse_int(likeType) if likeType is not None else 0
    if not _is_valid_like_type(new_like_type):
        return {"result": False}

    with Session(engine) as session:
        with session.begin():
            user = _checked_user(session, userName, password)
            if user is None:
                return {"result": False}

            account_like_condition = and_(UserLike.user_id == user.id, UserLike.simulation_id == sim_id)
            orig_types = [
                0 if t is None else int(t)
                for (t,) in session.execute(select(UserLike.type).where(account_like_condition)).all()
            ]
            session.execute(delete(UserLike).where(account_like_condition))

            if _is_valid_install_id(installId):
                anonymous_like_condition = and_(
                    AnonymousLike.install_hash == _hash_install_id(installId),
                    AnonymousLike.simulation_id == sim_id,
                )
                if not orig_types:
                    orig_types = [
                        int(t) for (t,) in session.execute(select(AnonymousLike.type).where(anonymous_like_condition)).all()
                    ]
                session.execute(delete(AnonymousLike).where(anonymous_like_condition))

            only_remove = bool(orig_types) and orig_types[0] == new_like_type
            if not only_remove:
                session.add(
                    UserLike(
                        user_id=user.id,
                        simulation_id=sim_id,
                        type=new_like_type,
                    )
                )
        return {"result": True}


@app.post("/togglelikesimulationanonymously")
def toggle_like_simulation_anonymously(
    request: Request,
    installId: str = Form(...),
    simId: str = Form(...),
    likeType: str | None = Form(None),
):
    sim_id = _parse_int(simId)
    new_like_type = _parse_int(likeType) if likeType is not None else 0
    caller_hash = _get_anonymous_caller_hash(request)
    if caller_hash is None or not _is_valid_install_id(installId) or not _is_valid_like_type(new_like_type):
        return {"result": False}
    install_hash = _hash_install_id(installId)
    if not _allow_anonymous_toggle(caller_hash, install_hash):
        return {"result": False}

    try:
        with Session(engine) as session:
            with session.begin():
                workspace = session.execute(select(Resource.workspace).where(Resource.id == sim_id)).scalar_one_or_none()
                if workspace is None or int(workspace) == _WORKSPACE_PRIVATE:
                    return {"result": False}

                existing = session.execute(
                    select(AnonymousLike).where(
                        and_(
                            AnonymousLike.install_hash == install_hash,
                            AnonymousLike.simulation_id == sim_id,
                        )
                    )
                ).scalar_one_or_none()
                if existing is None and not _allow_new_anonymous_like(caller_hash, sim_id):
                    return {"result": False}

                only_remove = existing is not None and int(existing.type) == new_like_type
                if existing is not None:
                    session.execute(delete(AnonymousLike).where(AnonymousLike.id == existing.id))
                if not only_remove:
                    session.add(AnonymousLike(install_hash=install_hash, simulation_id=sim_id, type=new_like_type))
    except IntegrityError:
        return {"result": False}
    return {"result": True}


@app.post("/getlikedsimulationsanonymously")
def get_liked_simulations_anonymously(installId: str = Form(...)):
    if not _is_valid_install_id(installId):
        return {"result": False}
    with Session(engine) as session:
        rows = session.execute(
            select(AnonymousLike.simulation_id, AnonymousLike.type).where(
                AnonymousLike.install_hash == _hash_install_id(installId)
            )
        ).all()
        return [{"id": int(sim_id), "likeType": int(like_type)} for sim_id, like_type in rows]


def _is_owner_of_simulation(session: Session, sim_id: int, user_name: str) -> bool:
    row = session.execute(
        select(User.name)
        .select_from(Resource)
        .join(User, User.id == Resource.user_id)
        .where(Resource.id == sim_id)
    ).first()
    return row is not None and row[0] == user_name


def _exceeds_storage_quota(
    session: Session, user_id: int, new_size: int, replaced_id: int | None = None
) -> bool:
    """Whether storing ``new_size`` bytes would exceed the user's quota.

    ``replaced_id`` names a resource whose current size is about to be
    overwritten and is therefore left out of the already-used total.
    """
    stmt = select(func.coalesce(func.sum(Resource.size), 0)).where(
        Resource.user_id == user_id
    )
    if replaced_id is not None:
        stmt = stmt.where(Resource.id != replaced_id)
    used = int(session.execute(stmt).scalar_one())
    return used + new_size > _MAX_TOTAL_SIZE_PER_USER


@app.post("/uploadsimulation")
async def upload_simulation(request: Request):
    fields, content_bytes, picture_bytes = await _read_resource_form(request)
    userName = _require_field(fields, "userName")
    password = _require_field(fields, "password")
    simName = _require_field(fields, "simName")
    simDesc = _require_field(fields, "simDesc")
    width = _parse_int(_require_field(fields, "width"))
    height = _parse_int(_require_field(fields, "height"))
    particles = _parse_int(_require_field(fields, "particles"))
    version = _require_field(fields, "version")
    sim_type = _parse_int(fields.get("type", "0"))
    workspace = _parse_int(fields.get("workspace", "0"))

    with Session(engine) as session:
        with session.begin():
            user = _checked_user(session, userName, password)
            if user is None:
                return {"result": False}

            # Only the dedicated ``alien-project`` user may publish into the
            # curated AlienProject workspace.
            if (
                workspace == _WORKSPACE_ALIEN_PROJECT
                and userName != _ALIEN_PROJECT_USER_NAME
            ):
                return {"result": False}

            if _exceeds_storage_quota(session, user.id, len(content_bytes)):
                return {"result": False}

            sim = Resource(
                user_id=user.id,
                name=simName,
                width=width,
                height=height,
                particles=particles,
                version=version,
                description=simDesc,
                content=content_bytes,
                picture=picture_bytes,
                num_downloads=0,
                workspace=workspace,
                size=len(content_bytes),
                type=sim_type,
            )
            session.add(sim)
            session.flush()
            sim_id = sim.id

    if workspace != _WORKSPACE_PRIVATE:
        _discord_notify_resource(
            "New simulation added to the database" if sim_type == 0 else "New genome added to the database",
            simName, userName, simDesc, width, height, particles, sim_type, picture_bytes,
        )
    return {"result": True, "simId": str(sim_id)}


@app.post("/replacesimulation")
async def replace_simulation(request: Request):
    fields, content_bytes, picture_bytes = await _read_resource_form(request)
    userName = _require_field(fields, "userName")
    password = _require_field(fields, "password")
    simId = _require_field(fields, "simId")
    width = _parse_int(_require_field(fields, "width"))
    height = _parse_int(_require_field(fields, "height"))
    particles = _parse_int(_require_field(fields, "particles"))
    version = _require_field(fields, "version")
    announce_on_discord = fields.get("announceOnDiscord", "true").lower() != "false"

    sim_id = _parse_int(simId)
    notify_name: str | None = None
    notify_workspace: int = _WORKSPACE_PRIVATE
    notify_type: int = 0
    notify_desc: str = ""
    notify_picture: bytes = b""
    with Session(engine) as session:
        with session.begin():
            user = _checked_user(session, userName, password)
            if user is None:
                return {"result": False}

            # Ownership is the only requirement: an owner may also replace an
            # entry that lives in the curated workspace.
            sim = session.get(Resource, sim_id)
            if sim is None or sim.user_id != user.id:
                return {"result": False}

            if _exceeds_storage_quota(
                session, user.id, len(content_bytes), replaced_id=sim.id
            ):
                return {"result": False}

            notify_name = sim.name
            notify_workspace = int(sim.workspace)
            notify_type = 0 if sim.type is None else int(sim.type)
            notify_desc = sim.description or ""

            sim.particles = particles
            sim.version = version
            sim.content = content_bytes
            sim.width = width
            sim.height = height
            sim.size = len(content_bytes)

            # Older clients send no picture: keep the stored one.
            if picture_bytes:
                sim.picture = picture_bytes
            notify_picture = bytes(sim.picture or b"")

    if announce_on_discord and notify_workspace != _WORKSPACE_PRIVATE and notify_name is not None:
        _discord_notify_resource(
            "Simulation updated in the database" if notify_type == 0 else "Genome updated in the database",
            notify_name, userName, notify_desc, width, height, particles, notify_type, notify_picture,
        )
    return {"result": True}


@app.get("/downloadcontent")
def download_content(id: str, chunkIndex: int = 0):
    """Return the simulation's CONTENT.

    Content is stored in a single column (no chunking). The ``chunkIndex``
    query parameter is accepted for client compatibility:
      * ``chunkIndex == 0`` (or absent): return the full content.
      * ``chunkIndex >= 1``: return an empty body.
    """
    sim_id = _parse_int(id)
    if chunkIndex >= 1:
        return Response(content=b"", media_type="application/octet-stream")

    with Session(engine) as session:
        with session.begin():
            sim = session.get(Resource, sim_id)
            if sim is None:
                return Response(content=b"", media_type="application/octet-stream")
            # Increment the download counter without touching the timestamp.
            session.execute(
                update(Resource)
                .where(Resource.id == sim_id)
                .values(num_downloads=Resource.num_downloads + 1, timestamp=Resource.timestamp)
            )
            content = sim.content or b""
    return Response(content=bytes(content), media_type="application/octet-stream")


@app.post("/getsimulationpictures")
def get_simulation_pictures(simIds: str = Form(...)):
    """Return the preview pictures for a set of simulations as one binary blob.

    Layout, little endian: the number of records, then for each record the id
    and the JPG, both prefixed by their length in bytes. Base64 inside a JSON
    envelope would inflate the payload by a third without any benefit.

    The gallery view of the client requests the pictures of one page at a
    time. They are deliberately not part of ``/getversionedsimulationlist``,
    which must stay small enough to be polled regularly.
    """
    sim_ids = [_parse_int(part) for part in simIds.split(",") if part]
    if len(sim_ids) > _MAX_PICTURES_PER_REQUEST:
        raise HTTPException(
            status_code=400,
            detail=f"At most {_MAX_PICTURES_PER_REQUEST} pictures can be requested at once.",
        )

    with Session(engine) as session:
        rows = session.execute(
            select(Resource.id, Resource.picture).where(Resource.id.in_(sim_ids))
        ).all()

    payload = bytearray(struct.pack("<I", len(rows)))
    for sim_id, picture in rows:
        id_bytes = str(sim_id).encode("ascii")
        jpg_bytes = bytes(picture or b"")
        payload += struct.pack("<I", len(id_bytes)) + id_bytes
        payload += struct.pack("<I", len(jpg_bytes)) + jpg_bytes

    return Response(content=bytes(payload), media_type="application/octet-stream")


@app.get("/incdownloadcount")
def inc_download_count(id: str):
    sim_id = _parse_int(id)
    with Session(engine) as session:
        with session.begin():
            session.execute(
                update(Resource)
                .where(Resource.id == sim_id)
                .values(num_downloads=Resource.num_downloads + 1, timestamp=Resource.timestamp)
            )
    return {"result": True}


@app.post("/editsimulation")
def edit_simulation(
    userName: str = Form(...),
    password: str = Form(...),
    simId: str = Form(...),
    newName: str = Form(...),
    newDescription: str = Form(""),
):
    sim_id = _parse_int(simId)
    with Session(engine) as session:
        with session.begin():
            user = _checked_user(session, userName, password)
            if user is None:
                return {"result": False}
            if not _is_owner_of_simulation(session, sim_id, userName):
                return {"result": False}
            session.execute(
                update(Resource)
                .where(Resource.id == sim_id)
                .values(name=newName, description=newDescription, timestamp=Resource.timestamp)
            )
    return {"result": True}


@app.post("/movesimulation")
def move_simulation(
    userName: str = Form(...),
    password: str = Form(...),
    simId: str = Form(...),
    targetWorkspace: str = Form(...),
):
    sim_id = _parse_int(simId)
    target = _parse_int(targetWorkspace)
    # A user can move only between Public (0) and Private (2); the curated
    # AlienProject (1) workspace is off-limits for normal moves.
    if target not in (_WORKSPACE_PUBLIC, _WORKSPACE_PRIVATE):
        return {"result": False}
    notify_name: str | None = None
    notify_type: int = 0
    notify_desc: str = ""
    notify_width: int = 0
    notify_height: int = 0
    notify_particles: int = 0
    notify_picture: bytes = b""
    with Session(engine) as session:
        with session.begin():
            user = _checked_user(session, userName, password)
            if user is None:
                return {"result": False}
            if not _is_owner_of_simulation(session, sim_id, userName):
                return {"result": False}

            sim = session.get(Resource, sim_id)
            if sim is not None and target == _WORKSPACE_PUBLIC:
                notify_name = sim.name
                notify_type = 0 if sim.type is None else int(sim.type)
                notify_desc = sim.description or ""
                notify_width = int(sim.width)
                notify_height = int(sim.height)
                notify_particles = int(sim.particles)
                notify_picture = bytes(sim.picture or b"")

            session.execute(
                update(Resource)
                .where(Resource.id == sim_id)
                .values(workspace=target, timestamp=Resource.timestamp)
            )

    if target != _WORKSPACE_PRIVATE and notify_name is not None:
        _discord_notify_resource(
            "New simulation added to the database" if notify_type == 0 else "New genome added to the database",
            notify_name, userName, notify_desc, notify_width, notify_height, notify_particles, notify_type, notify_picture,
        )
    return {"result": True}


@app.post("/deletesimulation")
def delete_simulation(
    userName: str = Form(...),
    password: str = Form(...),
    simId: str = Form(...),
):
    sim_id = _parse_int(simId)
    with Session(engine) as session:
        with session.begin():
            user = _checked_user(session, userName, password)
            if user is None:
                return {"result": False}
            # Only the owner may delete; an unknown ``simId`` is treated as
            # success (idempotent delete).
            row = session.execute(
                select(User.name)
                .select_from(Resource)
                .join(User, User.id == Resource.user_id)
                .where(Resource.id == sim_id)
            ).first()
            if row is not None and row[0] != userName:
                return {"result": False}

            session.execute(delete(UserLike).where(UserLike.simulation_id == sim_id))
            session.execute(delete(AnonymousLike).where(AnonymousLike.simulation_id == sim_id))
            session.execute(delete(Resource).where(Resource.id == sim_id))
    return {"result": True}
