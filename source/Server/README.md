# alien-server (FastAPI)

Provides the HTTP endpoints
(`/createuser`, `/activateuser`, `/login`, ...) that the C++ client in
`source/Network/NetworkService.cpp` talks to.

## Runtime configuration

The application is configured exclusively via environment variables.

| Variable       | Required | Description                                                     |
| -------------- | -------- | --------------------------------------------------------------- |
| `DATABASE_URL` | yes      | SQLAlchemy URL, e.g. `postgresql+psycopg://alien:<pw>@127.0.0.1:5432/alien_db` |
| `SMTP_HOST`    | no       | SMTP server hostname for sending activation codes. If unset, email delivery is skipped (a warning is logged) and `/createuser` / `/resetpw` still succeed. |
| `SMTP_PORT`    | no       | SMTP server port (default `465`).                               |
| `SMTP_USE_SSL` | no       | `true` (default) for implicit TLS (port 465); `false` for STARTTLS. |
| `SMTP_USERNAME`| no       | SMTP auth username. Omit for unauthenticated relays.            |
| `SMTP_PASSWORD`| no       | SMTP auth password.                                             |
| `SMTP_FROM`    | no       | `From:` header (default `User registration <info@alien-project.org>`). |

If `DATABASE_URL` is not set, the application refuses to start with a clear
error. This is intentional: shipping a placeholder password would silently
cause `FATAL: password authentication failed for user "alien"` against the
real Postgres instance.

## Local / VPS deployment

The FastAPI app listens on port **8000** by default. Production deployments
put a reverse proxy (nginx / Apache) in front of it on port 80 (or 443 with
TLS) so that the C++ client can reach it at `http://<host>/createuser` etc.

```bash
# 1. Set the database credentials for the alien-server unit (root-only file):
sudo install -m 600 /dev/stdin /etc/alien-server.env <<'EOF'
DATABASE_URL=postgresql+psycopg://alien:<real-password>@127.0.0.1:5432/alien_db
SMTP_HOST=alfa3211.alfahosting-server.de
SMTP_PORT=465
SMTP_USE_SSL=true
SMTP_USERNAME=<smtp user>
SMTP_PASSWORD=<smtp pass>
SMTP_FROM=User registration <info@alien-project.org>
EOF

# 2. Start uvicorn (typically managed by systemd; EnvironmentFile=/etc/alien-server.env):
cd /opt/alien-server
.venv/bin/uvicorn main:app --host 127.0.0.1 --port 8000
```

The systemd unit also needs a runtime directory that survives restarts, so that
`systemctl restart` keeps the active simulator counts (see below):

```ini
[Service]
EnvironmentFile=/etc/alien-server.env
RuntimeDirectory=alien-server
RuntimeDirectoryPreserve=restart
```

If you see `FATAL: password authentication failed for user "alien"` on
startup, the password in `DATABASE_URL` does not match the one configured
in PostgreSQL for the `alien` role. Verify with:

```bash
psql "postgresql://alien:<real-password>@127.0.0.1:5432/alien_db" -c 'select 1;'
```

If that fails, reset the role password:

```bash
sudo -u postgres psql -c "ALTER ROLE alien WITH PASSWORD '<real-password>';"
```

and update `/etc/alien-server.env` accordingly.

## Reverse-proxy example (nginx)

```
server {
    listen 80;
    server_name 85.214.181.38;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $remote_addr;
    }
}
```

The C++ client (`source/Base/Resources.h`, `AlienServerURL`) defaults to
`http://85.214.181.38`; `httplib::Client` selects HTTP:80 from the scheme.

## Storage quota

`_MAX_TOTAL_SIZE_PER_USER` in `main.py` caps the summed content size of a user's
simulations and genomes at 1 GB. `/uploadsimulation` and `/replacesimulation`
answer `{"result": false}` beyond it. A successful `/login` reports the quota as
`storageLimit`, the number of bytes as a string like `contentSize`, and the
browser of the client shows with it how much storage is used and free.

## Active simulator count

Every running instance of the graphical program fetches
`/getversionedsimulationlist` on startup and then every 20 minutes. The
command-line interface does not need that list and calls
`/reportactivesimulator` instead, every 5 minutes after its start. The server
remembers a keyed hash of each caller's IP address for 24 hours after its last
call. IPv6 addresses are reduced to their /64 prefix before hashing, so a host
that changes its interface identifier counts once. Clients that are logged in
send `userName` and `password` with both calls, and the server also remembers a
keyed hash of their account. The key is random, and key and hashes live only in
memory, never in the database. Clients whose user disabled the option send
`countAsActive=false` or do not report and are not recorded.

`/getactivesimulatorcount` answers with the number of simulators seen in the
last 25 minutes (`activeSimulators`) and in the last 24 hours
(`lastDaySimulators`). An IP address counts once for each account seen there, or
once in total if nobody is logged in there. Clients without login do not count
in addition to the accounts, so a login during the run does not count twice. The
second count needs 24 hours of recording to cover all callers, so the key
is missing during that time:

```json
{"activeSimulators": 3, "lastDaySimulators": 41}
```

A restart of the service keeps the recording. On shutdown the server writes
key, hashes and recording start to `active-simulators.json` in its runtime
directory, which systemd keeps in RAM and passes as `RUNTIME_DIRECTORY`. The
next process takes them over and deletes the file. Without a runtime
directory, after a downtime of more than 60 seconds, a crash, a reboot or a
`systemctl stop`, the recording starts anew.

This requires a single uvicorn process (no `--workers`). Behind a reverse proxy,
uvicorn has to take the client address from `X-Forwarded-For` (its default for
a proxy on 127.0.0.1), otherwise all clients share one address.

At every full hour (UTC) the server stores both counts with their timestamp in
the `active_simulator_counts` table. The active count needs 25 minutes of
recording to cover all running clients, so no value is stored during that
time. Until the last day count is available, it is stored as `NULL`.
`/getactivesimulatorhistory` returns all stored values in chronological order
and leaves out `lastDaySimulators` where it is missing. Like all endpoints, it
allows requests from any origin (`Access-Control-Allow-Origin: *`), so web pages
elsewhere and local HTML files can read it:

```json
[{"timestamp": "2026-10-18T14:00:00+00:00", "activeSimulators": 12, "lastDaySimulators": 87}, ...]
```

## Tests

```bash
pip install -r tests/requirements.txt
pytest source/Server/tests
```

The test suite injects its own SQLite-backed `DATABASE_URL` via the
`app_client` fixture, so `DATABASE_URL` does not need to be set in the
shell when running the tests.
