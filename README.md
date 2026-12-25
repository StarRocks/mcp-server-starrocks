[![MseeP.ai Security Assessment Badge](https://mseep.net/mseep-audited.png)](https://mseep.ai/app/starrocks-mcp-server-starrocks)

# StarRocks Official MCP Server

The StarRocks MCP Server acts as a bridge between AI assistants and StarRocks databases. It allows for direct SQL execution, database exploration, data visualization via charts, and retrieving detailed schema/data overviews without requiring complex client-side setup.

<a href="https://glama.ai/mcp/servers/@StarRocks/mcp-server-starrocks">
  <img width="380" height="200" src="https://glama.ai/mcp/servers/@StarRocks/mcp-server-starrocks/badge" alt="StarRocks Server MCP server" />
</a>

## Features

- **Direct SQL Execution:** Run `SELECT` queries (`read_query`) and DDL/DML commands (`write_query`).
- **Database Exploration:** List databases and tables, retrieve table schemas (`starrocks://` resources).
- **System Information:** Access internal StarRocks metrics and states via the `proc://` resource path.
- **Detailed Overviews:** Get comprehensive summaries of tables (`table_overview`) or entire databases (`db_overview`), including column definitions, row counts, and sample data.
- **Data Visualization:** Execute a query and generate a Plotly chart directly from the results (`query_and_plotly_chart`).
- **Intelligent Caching:** Table and database overviews are cached in memory to speed up repeated requests. Cache can be bypassed when needed.
- **Flexible Configuration:** Set connection details and behavior via environment variables.

## Prerequisites

- **Python 3.11 or newer.**
- A reachable **StarRocks** cluster (FE service). By default the server connects to `localhost:9030` over the MySQL protocol.
- **[`uv`](https://docs.astral.sh/uv/)** — a fast Python package and project manager (a modern replacement for `pip` + `virtualenv`) from Astral. This project uses `uv` to resolve dependencies, create the virtual environment, and launch the server. The `uv run` commands throughout this README automatically create an isolated environment and install the required dependencies on first use, so no manual `pip install` step is needed.

### Installing `uv`

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# Or via Homebrew / pipx / pip
brew install uv
# pipx install uv
# pip install uv
```

See the [official `uv` installation guide](https://docs.astral.sh/uv/getting-started/installation/) for other options. After installing, verify it is on your `PATH`:

```bash
uv --version
```

## Installation

You generally do **not** need to install the package manually — the MCP host launches it for you via `uv` (see [Configuration](#configuration) below). `uv` fetches the package and its dependencies on demand.

To run it directly for testing or development:

```bash
# Run the published package in a throwaway environment
uv run --with mcp-server-starrocks mcp-server-starrocks --help

# Or, from a local checkout of this repository
git clone https://github.com/starrocks/mcp-server-starrocks.git
cd mcp-server-starrocks
uv sync                      # create the virtual environment and install dependencies
uv run mcp-server-starrocks --help
```

## Configuration

The MCP server is typically run via an MCP host. Configuration is passed to the host, specifying how to launch the StarRocks MCP server process.

**Using Streamable HTTP (recommended):**

To start the server in Streamable HTTP mode:

First test that the connection to StarRocks is OK (`9030` is the StarRocks MySQL protocol port, not the HTTP server port):
```
$ STARROCKS_URL=root:@localhost:9030 uv run mcp-server-starrocks --test
```

Start the server:

```
uv run mcp-server-starrocks --mode streamable-http --port 8000
```

Then config the MCP like this:

```json
{
  "mcpServers": {
    "mcp-server-starrocks": {
      "url": "http://localhost:8000/mcp"
    }
  }
}
```

**Using Docker:**

Build the image:

```bash
docker build -t mcp-server-starrocks:local .
```

Build and push a versioned image:

```bash
docker build -t <registry>/<namespace>/mcp-starrocks:0.4.0 .
docker push <registry>/<namespace>/mcp-starrocks:0.4.0
```

Start the server in Streamable HTTP mode:

```bash
docker run --rm -p 8000:8000 \
  -e STARROCKS_HOST=host.docker.internal \
  -e STARROCKS_PORT=9030 \
  -e STARROCKS_USER=root \
  -e STARROCKS_PASSWORD='' \
  mcp-server-starrocks:local
```

Then configure the MCP client with:

```json
{
  "mcpServers": {
    "mcp-server-starrocks": {
      "url": "http://localhost:8000/mcp"
    }
  }
}
```


**Using `uv` with installed package (individual environment variables):**

```json
{
  "mcpServers": {
    "mcp-server-starrocks": {
      "command": "uv",
      "args": ["run", "--with", "mcp-server-starrocks", "mcp-server-starrocks"],
      "env": {
        "STARROCKS_HOST": "default localhost",
        "STARROCKS_PORT": "default 9030",
        "STARROCKS_USER": "default root",
        "STARROCKS_PASSWORD": "default empty",
        "STARROCKS_DB": "default empty"
      }
    }
  }
}
```

**Using `uv` with installed package (connection URL):**

```json
{
  "mcpServers": {
    "mcp-server-starrocks": {
      "command": "uv",
      "args": ["run", "--with", "mcp-server-starrocks", "mcp-server-starrocks"],
      "env": {
        "STARROCKS_URL": "root:password@localhost:9030/my_database"
      }
    }
  }
}
```

**Using `uv` with local directory (for development):**

```json
{
  "mcpServers": {
    "mcp-server-starrocks": {
      "command": "uv",
      "args": [
        "--directory",
        "path/to/mcp-server-starrocks", // <-- Update this path
        "run",
        "mcp-server-starrocks"
      ],
      "env": {
        "STARROCKS_HOST": "default localhost",
        "STARROCKS_PORT": "default 9030",
        "STARROCKS_USER": "default root",
        "STARROCKS_PASSWORD": "default empty",
        "STARROCKS_DB": "default empty"
      }
    }
  }
}
```

**Using `uv` with local directory and connection URL:**

```json
{
  "mcpServers": {
    "mcp-server-starrocks": {
      "command": "uv",
      "args": [
        "--directory",
        "path/to/mcp-server-starrocks", // <-- Update this path
        "run",
        "mcp-server-starrocks"
      ],
      "env": {
        "STARROCKS_URL": "root:password@localhost:9030/my_database"
      }
    }
  }
}
```

**Command-line Arguments:**

The server supports the following command-line arguments:

```bash
uv run mcp-server-starrocks --help
```

- `--mode {stdio,sse,http,streamable-http}`: Transport mode (default: stdio or MCP_TRANSPORT_MODE env var)
- `--host HOST`: Server host for HTTP modes (default: localhost)
- `--port PORT`: Server port for HTTP modes
- `--test`: Run in test mode to verify functionality

Examples:

```bash
# Start in streamable HTTP mode on custom host/port
uv run mcp-server-starrocks --mode streamable-http --host 0.0.0.0 --port 8080

# Start in stdio mode (default)
uv run mcp-server-starrocks --mode stdio

# Run test mode
uv run mcp-server-starrocks --test
```

- The `url` field should point to the Streamable HTTP endpoint of your MCP server (adjust host/port as needed).
- With this configuration, clients can interact with the server using standard JSON over HTTP POST requests. No special SDK is required.
- All tool APIs accept and return standard JSON as described above.

> **Note:**
> The `sse` (Server-Sent Events) mode is deprecated and no longer maintained. Please use Streamable HTTP mode for all new integrations.

### HTTP client authentication

HTTP authentication is opt-in. Set `FASTMCP_SERVER_AUTH` to a FastMCP provider's full class path and set the matching provider variables in the server's environment. This controls access to the MCP endpoint. `STARROCKS_AUTH_MODE` controls how the server signs in to the database.

For example, to advertise an AuthKit authorization server to MCP clients:

```bash
export FASTMCP_SERVER_AUTH=fastmcp.server.auth.providers.workos.AuthKitProvider
export FASTMCP_SERVER_AUTH_AUTHKITPROVIDER_AUTHKIT_DOMAIN=https://auth.example.com
export FASTMCP_SERVER_AUTH_AUTHKITPROVIDER_BASE_URL=https://mcp.example.com
export FASTMCP_SERVER_AUTH_AUTHKITPROVIDER_REQUIRED_SCOPES=mcp.read
uv run mcp-server-starrocks --mode streamable-http --port 8000
```

Set `BASE_URL` to the server's public base URL, before the `/mcp` path. The AuthKit provider advertises the protected resource metadata that MCP clients use to discover the authorization server.

For other supported providers, prepend `fastmcp.server.auth.providers.` to the class path below. Use `FASTMCP_SERVER_AUTH_<PREFIX>_<SETTING>` for legacy FastMCP connection and scope settings, such as `CLIENT_ID`, `TENANT_ID`, `BASE_URL`, and `REQUIRED_SCOPES`. See the [FastMCP auth provider documentation](https://gofastmcp.com/servers/auth) for each provider's requirements. Scope lists accept space-separated values or a JSON array of strings.

| Provider class path suffix | Prefix |
|---|---|
| `auth0.Auth0Provider` | `AUTH0` |
| `aws.AWSCognitoProvider` | `AWS_COGNITO` |
| `azure.AzureJWTVerifier` | `AZUREJWT` |
| `azure.AzureProvider` | `AZURE` |
| `descope.DescopeProvider` | `DESCOPEPROVIDER` |
| `discord.DiscordProvider` | `DISCORD` |
| `github.GitHubProvider` | `GITHUB` |
| `google.GoogleProvider` | `GOOGLE` |
| `introspection.IntrospectionTokenVerifier` | `INTROSPECTION` |
| `jwt.JWTVerifier` | `JWT` |
| `oci.OCIProvider` | `OCI` |
| `scalekit.ScalekitProvider` | `SCALEKITPROVIDER` |
| `supabase.SupabaseProvider` | `SUPABASE` |
| `workos.AuthKitProvider` | `AUTHKITPROVIDER` |
| `workos.WorkOSProvider` | `WORKOS` |

**Environment Variables:**

### Connection Configuration

You can configure StarRocks connection using either individual environment variables or a single connection URL:

**Option 1: Individual Environment Variables**

- `STARROCKS_HOST`: (Optional) Hostname or IP address of the StarRocks FE service. Defaults to `localhost`.
- `STARROCKS_PORT`: (Optional) MySQL protocol port of the StarRocks FE service. Defaults to `9030`.
- `STARROCKS_USER`: (Optional) StarRocks username. Defaults to `root`.
- `STARROCKS_PASSWORD`: (Optional) StarRocks password. Defaults to empty string.
- `STARROCKS_PASSWORD_FILE`: (Optional) Path to a UTF-8 text file containing the password. This is useful with file-based secret injection such as systemd credentials. One trailing newline is ignored. This is only used when no explicit password is provided via `STARROCKS_PASSWORD` or `STARROCKS_URL`.
- `STARROCKS_PASSWORD_KEYCHAIN_SERVICE`: (Optional, macOS only) Generic password service name to use when reading the password from Keychain. This is only used when no explicit password or `STARROCKS_PASSWORD_FILE` is configured.
- `STARROCKS_PASSWORD_KEYCHAIN_ACCOUNT`: (Optional, macOS only) Generic password account name to use when reading the password from Keychain. Defaults to the resolved StarRocks user.
- `STARROCKS_DB`: (Optional) Default database to use if not specified in tool arguments or resource URIs. If set, the connection will attempt to `USE` this database. Tools like `table_overview` and `db_overview` will use this if the database part is omitted in their arguments. Defaults to empty (no default database).
- `STARROCKS_QUERY_TIMEOUT`: (Optional) Number of seconds to wait for a query's results before giving up, as an integer. Unset by default, which waits indefinitely, matching prior behavior. Set this if a stuck or long-running query should fail instead of blocking a tool call forever.

**Option 2: Connection URL (takes precedence over individual variables)**

- `STARROCKS_URL`: (Optional) A connection URL string that contains all connection parameters in a single variable. Format: `[<schema>://]user:password@host:port/database`. The schema part is optional. When this variable is set, it takes precedence over the individual `STARROCKS_HOST`, `STARROCKS_PORT`, `STARROCKS_USER`, `STARROCKS_PASSWORD`, and `STARROCKS_DB` variables.

  Examples:
  - `root:mypass@localhost:9030/test_db`
  - `mysql://admin:secret@db.example.com:9030/production`  
  - `starrocks://user:pass@192.168.1.100:9030/analytics`

Password precedence:
- A password embedded in `STARROCKS_URL` wins, including an explicit empty password like `user:@host:9030/db`.
- If `STARROCKS_URL` omits the password, `STARROCKS_PASSWORD` is used when set.
- If neither explicit password source is set and `STARROCKS_PASSWORD_FILE` is configured, the password is read from that file.
- If no explicit password or password file is configured and `STARROCKS_PASSWORD_KEYCHAIN_SERVICE` is set, the password is read from macOS Keychain.

**macOS Keychain example**

Store the password:

```bash
security add-generic-password -U -a root -s mcp-server-starrocks -w 'secret'
```

Verify the stored password:

```bash
security find-generic-password -a root -s mcp-server-starrocks -w
```

Use it with this server:

```bash
export STARROCKS_URL=root@localhost:9030/test_db
export STARROCKS_PASSWORD_KEYCHAIN_SERVICE=mcp-server-starrocks
export STARROCKS_PASSWORD_KEYCHAIN_ACCOUNT=root
```

**[systemd encrypted credentials](https://systemd.io/CREDENTIALS/) example (systemd 250 or later)**

The server does not invoke `systemd-creds` itself. At deployment time, an administrator encrypts the password; at service startup, systemd decrypts it into the service's credential directory and exposes only the file path to this server.

Create a host-bound encrypted credential without putting the password in shell history:

```bash
sudo -v
sudo install -d -m 0700 /etc/credstore.encrypted
sudo systemd-ask-password -n "StarRocks password:" \
  | sudo systemd-creds encrypt \
      --name=starrocks-password \
      - /etc/credstore.encrypted/starrocks-password.cred
```

Add the credential to the service unit. The `%d` specifier expands to the service-specific credential directory:

```ini
[Service]
LoadCredentialEncrypted=starrocks-password:/etc/credstore.encrypted/starrocks-password.cred
Environment=STARROCKS_PASSWORD_FILE=%d/starrocks-password
PrivateMounts=yes
```

Keep `STARROCKS_PASSWORD` unset and omit the password from `STARROCKS_URL`, then reload the unit and restart the service. The encrypted credential is normally bound to the local host (and to its TPM2 device when available); it is decrypted only while the service is being activated. The service process and administrators with root privileges can still access the plaintext password at runtime. Do not use `systemd-creds encrypt --with-key=null`, which does not provide confidentiality.

### Additional Configuration

- `STARROCKS_FE_ARROW_FLIGHT_SQL_PORT`: (Optional) Arrow Flight SQL port of the StarRocks FE service. When set, the server connects using the high-performance Arrow Flight SQL protocol (via ADBC drivers) instead of the standard MySQL protocol. Leave unset to use the default MySQL connection. The host, user, and password are taken from the same connection settings described above.

- `STARROCKS_OVERVIEW_LIMIT`: (Optional) An _approximate_ character limit for the _total_ text generated by overview tools (`table_overview`, `db_overview`) when fetching data to populate the cache. This helps prevent excessive memory usage for very large schemas or numerous tables. Defaults to `20000`.

- `STARROCKS_MCP_OUTPUT_DIR`: (Optional) Directory used by `read_query` when its `output_file` argument is a relative path. Defaults to `~/.mcp-server-starrocks/output/`. The directory is created on demand. A relative path that leads outside this directory (through `..` or a symlink) is rejected before the query runs. Absolute paths passed to `output_file` (including `~`-prefixed paths) bypass this setting unless `STARROCKS_MCP_OUTPUT_DIR_ONLY` is set. **Note:** files are written on the machine where the MCP server runs. For Claude Code / Claude Desktop the server runs locally, so files land on your laptop. For remote/http deployments the file lands on the server, not the client.

- `STARROCKS_MCP_OUTPUT_DIR_ONLY`: (Optional) Set to `true` to also reject absolute and `~`-prefixed `output_file` paths that are outside the output directory, so that `output_file` can only write there. Defaults to `false`.

- `STARROCKS_CHART_OUTPUT_DIR`: (Optional) Directory where `query_and_plotly_chart` writes interactive HTML charts (when `format="html"`). Defaults to the system temp directory. The directory is created on demand. **Note:** like other output files, charts are written on the machine where the MCP server runs.

- `STARROCKS_CHART_INCLUDE_PLOTLYJS`: (Optional) Controls how `plotly.js` is bundled into HTML charts. `cdn` (default) keeps files small but needs network access when viewing; `inline`/`true` embeds the full library for offline use; `directory` and `false` are also accepted (passed through to Plotly's `write_html`).

- `STARROCKS_CHART_DEFAULT_FORMAT`: (Optional) Default output format for `query_and_plotly_chart` when the `format` argument is omitted. One of `json`, `png`, `jpeg` (default), or `html`. Set to `html` to always write an interactive chart file to `STARROCKS_CHART_OUTPUT_DIR` (with an inline PNG preview) without passing `format` on every call. Invalid values fall back to `jpeg` with a warning.

- `STARROCKS_MYSQL_AUTH_PLUGIN`: (Optional) Specifies the authentication plugin to use when connecting to the StarRocks FE service. For example, set to `mysql_clear_password` if your StarRocks deployment requires clear text password authentication (such as when using certain LDAP or external authentication setups). Only set this if your environment specifically requires it; otherwise, the default auth_plugin is used.

### TLS / SSL Configuration

These variables control TLS for the connection. When none of them are set, the underlying `mysql.connector` keeps its default behavior (`ssl-mode=PREFERRED`): the connection is encrypted if the server supports TLS, but the server certificate is **not** verified. For real security, provide a CA certificate and enable verification.

- `STARROCKS_SSL_DISABLED`: (Optional) Set to `true` to force-disable TLS. Overrides all other SSL settings. Defaults to `false`.
- `STARROCKS_SSL_CA`: (Optional) Path to the CA certificate (PEM) used to verify the StarRocks server certificate.
- `STARROCKS_SSL_CERT`: (Optional) Path to the client certificate (PEM) for mutual TLS (mTLS).
- `STARROCKS_SSL_KEY`: (Optional) Path to the client private key (PEM) for mutual TLS (mTLS).
- `STARROCKS_SSL_VERIFY_CERT`: (Optional) Set to `true` to verify the server certificate against the CA. Defaults to `false`.
- `STARROCKS_SSL_VERIFY_IDENTITY`: (Optional) Set to `true` to also verify that the server hostname matches the certificate. Defaults to `false`.
- `STARROCKS_TLS_VERSIONS`: (Optional) Comma-separated list of allowed TLS versions, e.g. `TLSv1.2,TLSv1.3`.

Example (verify the server against a CA certificate):

```json
"env": {
  "STARROCKS_HOST": "your-fe-host",
  "STARROCKS_PORT": "9030",
  "STARROCKS_USER": "root",
  "STARROCKS_PASSWORD": "your-password",
  "STARROCKS_SSL_CA": "/path/to/ca.pem",
  "STARROCKS_SSL_VERIFY_CERT": "true",
  "STARROCKS_SSL_VERIFY_IDENTITY": "true"
}
```

For the high-performance **Arrow Flight SQL** connection (enabled via `STARROCKS_FE_ARROW_FLIGHT_SQL_PORT`), TLS is controlled separately:

- `STARROCKS_FE_ARROW_FLIGHT_SQL_USE_TLS`: (Optional) Set to `true` to use `grpc+tls://` instead of plaintext `grpc://`. When enabled, `STARROCKS_SSL_CA` is used as the TLS root certificate and `STARROCKS_SSL_VERIFY_CERT=false` (default) skips server certificate verification.

> Security note: avoid storing plaintext passwords directly in `mcp.json`. Prefer injecting `STARROCKS_PASSWORD` (and certificate paths) from a secrets manager or environment, and never commit credentials to version control.

### Authentication Modes

The server has three authentication modes, chosen with `STARROCKS_AUTH_MODE`. The default needs no change to existing setups.

| | `password` (default) | `oauth2` | `impersonate` |
|---|---|---|---|
| Who queries run as | One account from `STARROCKS_USER` / `STARROCKS_PASSWORD` / `STARROCKS_URL`, shared by every client | Each MCP session's own StarRocks user, with that user's roles and privileges | The StarRocks user named in each caller's MCP access token, with that user's roles and privileges |
| StarRocks user | Any password user | Created with `IDENTIFIED WITH authentication_oauth2` | Any existing user (native or LDAP) that the service account may impersonate |
| Sign-in | None, the server holds the credentials | Each user signs in through the identity provider in a browser | The MCP sign-in only (HTTP authentication on the MCP server) |
| Connections | Shared pool | One dedicated connection per session | One dedicated connection per (MCP client, user) |
| Best for | Local development, single-user setups, service accounts | Shared servers where access must follow each person's StarRocks roles | Shared servers that already authenticate MCP users, with existing StarRocks users |

To switch, set `STARROCKS_AUTH_MODE` and restart the server; unset it (or set `password`) to go back.

### OAuth2 Login (per-user identity)

StarRocks (v3.5+) supports users created with `IDENTIFIED WITH authentication_oauth2`, who sign in through an OAuth 2.0 identity provider (Keycloak, Okta, Amazon Cognito, ...) instead of a password. Set `STARROCKS_AUTH_MODE=oauth2` and each MCP session signs in as its own StarRocks user, so queries run with that person's roles and privileges rather than one shared account. Grant privileges to those users, or to roles they hold, as for any StarRocks user.

How it works: the `oauth2_login` tool opens a connection as the given user, and StarRocks answers with an authorization URL. The user opens it in a browser and signs in with the identity provider, which redirects to the FE (`redirect_url`, usually `http://<fe_host>:<fe_http_port>/api/oauth2`). From then on, the other tools run on that signed-in connection. No password or token passes through the MCP server, and no MySQL client plugin or TLS is needed: this is the StarRocks flow for MySQL clients that cannot open a browser.

- `STARROCKS_AUTH_MODE`: (Optional) `password` (default, the single shared account described above) or `oauth2`. `oauth2` is not supported together with Arrow Flight SQL.
- `STARROCKS_USER`: (Optional in this mode) Default user for `oauth2_login`. When set, the first tool call of a session also starts the login and returns the URL.
- `STARROCKS_OAUTH2_SESSION_SCOPE`: (Optional) `session` (default) keeps one login per MCP session. `server` keeps a single login for the whole server, for a personal server on stdio or behind your own access control; every client of the server then acts as that user.
- `STARROCKS_OAUTH2_IDLE_TIMEOUT`: (Optional) Seconds after which an unused login is closed, counted from the end of its last statement. A login with a statement running is never closed, and a logout waits for it. Defaults to `3600`. All logins are closed on server shutdown.

Notes:

- A login belongs to one connection, so in this mode each session uses a dedicated connection instead of the pool, and its calls run one at a time. `STARROCKS_POOL_SIZE` does not apply.
- The table overview and database summary caches are shared by all sessions, so in this mode they are neither read nor written: every call reads with the caller's own login and keeps nothing afterwards.
- MCP clients on the stateless `2026-07-28` protocol have no session to keep a login in when connecting over HTTP without authentication; such calls are refused with an explanation. Use stdio, a client on a handshake-era protocol version, or `STARROCKS_OAUTH2_SESSION_SCOPE=server`.
- Only open sign-in links you requested yourself. A StarRocks authorization URL is bound to the connection that asked for it, not to the browser that opens it: whoever started the login gets the session once the named user signs in. Keep an `oauth2` server on localhost or behind your own access control, since anyone who can reach it can start a login under any user name.
- Each authorization URL is single-use and expires after the FE's `oauth2_connect_wait_timeout` (300 seconds by default). Refreshing the browser's success page re-sends the used code and shows `invalid_grant`; the login has already succeeded.

```json
"env": {
  "STARROCKS_HOST": "your-fe-host",
  "STARROCKS_PORT": "9030",
  "STARROCKS_AUTH_MODE": "oauth2",
  "STARROCKS_USER": "alice"
}
```

### Impersonation (per-user identity from the MCP access token)

Set `STARROCKS_AUTH_MODE=impersonate` to run each tool call as the person who made it, when the MCP server already authenticates its HTTP clients (FastMCP authentication with an OAuth 2.0 / OIDC provider). The server signs in as the account from `STARROCKS_USER` / `STARROCKS_PASSWORD` / `STARROCKS_URL`, reads the caller's user name from the access token of each request, and runs the call after `EXECUTE AS '<user>' WITH NO REVERT`. StarRocks then applies that user's privileges and roles, and its audit log records that user. Users sign in once, to the MCP server; nothing changes for them in StarRocks.

Grant the service account `IMPERSONATE` on each user who may use MCP, and nothing more than it needs itself:

```sql
GRANT IMPERSONATE ON USER 'alice' TO USER 'mcp_service';
```

- `STARROCKS_AUTH_MODE`: `impersonate`. Not supported together with Arrow Flight SQL. Needs an HTTP transport with MCP authentication configured; the server refuses to start on stdio or without authentication.
- `STARROCKS_IMPERSONATE_CLAIM`: (Optional) Access token claim holding the StarRocks user name. Defaults to `preferred_username`; when that claim is absent, the token subject (`sub`) is used. When you set this variable, a token without the named claim is refused instead.
- `STARROCKS_IMPERSONATE_ALLOWED_DOMAINS`: (Optional) Comma-separated email domains, for example `example.com,corp.example`. When set, the claim must be an address in one of them (exact match, case ignored, subdomains not included), checked before `STARROCKS_IMPERSONATE_STRIP_DOMAIN` removes the domain; anything else, including a bare `sub`, is refused. Recommended whenever `STARROCKS_IMPERSONATE_STRIP_DOMAIN=true`.
- `STARROCKS_IMPERSONATE_STRIP_DOMAIN`: (Optional) `true` turns `alice@example.com` into `alice`, for identity providers whose user name claim is an email address. Defaults to `false`. On its own it maps `alice@` of *any* domain to `alice`, so pair it with `STARROCKS_IMPERSONATE_ALLOWED_DOMAINS`.
- `STARROCKS_IMPERSONATE_USER_PATTERN`: (Optional) Regular expression a user name must match in full before it is used. Defaults to `[A-Za-z0-9_.\-]+`. Quotes, backticks, backslashes, semicolons and control characters are always refused, since `EXECUTE AS` cannot take a bound parameter.
- `STARROCKS_IMPERSONATE_EXTERNAL`: (Optional) `true` issues `EXECUTE AS EXTERNAL USER '<user>'`, for StarRocks distributions that accept it, where the user only has to exist in a security integration such as LDAP. Defaults to `false`: open-source StarRocks requires the user to exist (`CREATE USER`).
- `STARROCKS_IMPERSONATE_IDLE_TIMEOUT`: (Optional) Seconds after which an unused connection is closed. Defaults to `3600`. All are closed on server shutdown.

Notes:

- A call without an access token, or whose token names no valid user, is refused. It is never run as the service account instead.
- `EXECUTE AS ... WITH NO REVERT` cannot be undone, so impersonated connections never return to the shared pool. Each (MCP client, user) pair keeps its own connection, and its calls run one at a time. `STARROCKS_POOL_SIZE` does not apply.
- `STARROCKS_DB` is not applied to impersonated calls, since the caller may not be allowed to use it. Pass `db`, set a session default with `set_session_db`, or qualify table names. Database names are validated as identifiers before use. A call without a database runs with none selected, never in one an earlier call chose: since no statement deselects a database, the connection is replaced in that case.
- The table overview and database summary caches are shared by all sessions, so in this mode they are neither read nor written, as in `oauth2` mode.
- The service account can act as anyone it holds `IMPERSONATE` on, so the security of this mode rests on the MCP server's token validation (issuer, audience, signature). Keep the grants to the users who are meant to use MCP.

> **Warning: whoever can sign in to the MCP server can run as the StarRocks user their token names.** The `IMPERSONATE` grants are the only other guard. Configure the MCP auth provider to admit only your own organization's users: a single-tenant app registration, a required scope or group, or a provider that does not accept arbitrary accounts. Social logins such as Google or GitHub accept any account by default. Use a claim the identity provider controls and keeps unique: in some providers `preferred_username` can be changed by the user (Keycloak with "edit username" enabled), and in Microsoft Entra ID it is not guaranteed unique or stable, so prefer `upn` there. With an email-shaped claim, set `STARROCKS_IMPERSONATE_ALLOWED_DOMAINS`.

- `MCP_TRANSPORT_MODE`: (Optional) Communication mode that specifies how the MCP Server exposes its services. Available options:
  - `stdio` (default): Communicates through standard input/output, suitable for MCP Host hosting.
  - `streamable-http` (Streamable HTTP): Starts as a Streamable HTTP Server, supporting RESTful API calls.
  - `sse`: **(Deprecated, not recommended)** Starts in Server-Sent Events (SSE) streaming mode, suitable for scenarios requiring streaming responses. **Note: SSE mode is no longer maintained, it is recommended to use Streamable HTTP mode uniformly.**

## Components

### Tools

- `oauth2_login` (only with `STARROCKS_AUTH_MODE=oauth2`)

  - **Description:** Sign in to StarRocks as a user created with `IDENTIFIED WITH authentication_oauth2`. Calling it again switches user or gives a fresh URL.
  - **Input:**
    ```json
    {
      "user": "StarRocks user name (optional when STARROCKS_USER is set)"
    }
    ```
  - **Output:** The authorization URL to open in a browser, or a confirmation when the user is already signed in.

- `oauth2_logout` (only with `STARROCKS_AUTH_MODE=oauth2`)

  - **Description:** Sign out of StarRocks for this MCP session and close its connection.
  - **Input:** None
  - **Output:** A confirmation message.

- `read_query`

  - **Description:** Execute a SELECT query or other commands that return a ResultSet (e.g., `SHOW`, `DESCRIBE`). Optionally write the full result to a local file instead of returning it inline — useful for results too large to fit in the model context.
  - **Input:**
    ```json
    {
      "query": "SQL query string",
      "db": "database name (optional, uses default database if not specified)",
      "output_file": "optional path; if set, writes the full result to disk and returns only a summary + small preview. Relative paths resolve against STARROCKS_MCP_OUTPUT_DIR (default: ~/.mcp-server-starrocks/output/) and must stay inside it; absolute paths and ~ are used as-is unless STARROCKS_MCP_OUTPUT_DIR_ONLY is set",
      "output_format": "optional: csv | tsv | json | jsonl. If omitted, inferred from output_file extension (.csv/.tsv/.json/.jsonl/.ndjson); defaults to csv"
    }
    ```
  - **Output:** Without `output_file`, text content containing the query results in CSV-like format with a header row and row count summary. With `output_file`, a short summary including the resolved absolute path, byte count, and row count, plus a small preview. Returns an error message on failure.

- `write_query`

  - **Description:** Execute a DDL (`CREATE`, `ALTER`, `DROP`), DML (`INSERT`, `UPDATE`, `DELETE`), or other StarRocks command that does not return a ResultSet.
  - **Input:** 
    ```json
    {
      "query": "SQL command string",
      "db": "database name (optional, uses default database if not specified)"
    }
    ```
  - **Output:** Text content confirming success (e.g., "Query OK, X rows affected") or reporting an error. Changes are committed automatically on success.

- `analyze_query`

  - **Description:** Analyze a query and get analyze result using query profile or explain analyze.
  - **Input:**
    ```json
    {
      "uuid": "Query ID, a string composed of 32 hexadecimal digits formatted as 8-4-4-4-12",
      "sql": "Query SQL to analyze",
      "db": "database name (optional, uses default database if not specified)"
    }
    ```
  - **Output:** Text content containing the query analysis results. Uses `ANALYZE PROFILE FROM` if uuid is provided, otherwise uses `EXPLAIN ANALYZE` if sql is provided.

- `top_hot_tables`

  - **Description:** Get top hot tables by audit-log visit count. It joins `information_schema.tables` with `starrocks_audit_db__.starrocks_audit_tbl__`, excludes `root` and `SHOW` statements, matches audit SQL text against table names, and orders by `visit_count` descending.
  - **Input:**
    ```json
    {
      "db": "optional database/schema filter",
      "table": "optional table name substring filter",
      "min_start_time_ms": 1704067200000,
      "max_start_time_ms": 1704153600000,
      "top_n": 20
    }
    ```
  - **Output:** Text summary plus structured content containing ranked rows with `db`, `table`, and `visit_count`.

- `top_bad_tables`

  - **Description:** Get top bad tables by table health score, following Star Management Studio's `top-bad-tables` logic. It reuses the table-health calculation based on `information_schema.be_tablets` and `information_schema.partitions_meta`, filters out system schemas, orders by `table_health_score` ascending, and returns the lowest-scoring tables.
  - **Input:**
    ```json
    {
      "db": "optional database/schema filter",
      "table": "optional table name substring filter",
      "top_n": 20
    }
    ```
  - **Output:** Text summary plus structured content containing ranked rows with table health fields such as `db`, `table`, `tablet_num`, `replica_score`, `tablet_score`, and `table_health_score`.

- `query_and_plotly_chart`

  - **Description:** Executes a SQL query, loads the results into a Pandas DataFrame, and generates a Plotly chart using a provided Python expression. Designed for visualization in supporting UIs.
  - **Input:**
    ```json
    {
      "query": "SQL query to fetch data",
      "plotly_expr": "Python expression string using 'px' (Plotly Express) and 'df' (DataFrame). Example: 'px.scatter(df, x=\"col1\", y=\"col2\")'",
      "db": "database name (optional, uses default database if not specified)"
    }
    ```
  - **Output:** A list containing:
    1.  `TextContent`: A text representation of the DataFrame and a note that the chart is for UI display.
    2.  `ImageContent`: The generated Plotly chart encoded as a base64 PNG image (`image/png`). Returns text error message on failure or if the query yields no data.

- `table_overview`

  - **Description:** Get an overview of a specific table: columns (from `DESCRIBE`), total row count, and sample rows (`LIMIT 3`). Uses an in-memory cache unless `refresh` is true.
  - **Input:**
    ```json
    {
      "table": "Table name, optionally prefixed with database name (e.g., 'db_name.table_name' or 'table_name'). If database is omitted, uses STARROCKS_DB environment variable if set.",
      "refresh": false // Optional, boolean. Set to true to bypass the cache. Defaults to false.
    }
    ```
  - **Output:** Text content containing the formatted overview (columns, row count, sample data) or an error message. Cached results include previous errors if applicable.

- `db_overview`
  - **Description:** Get an overview (columns, row count, sample rows) for _all_ tables within a specified database. Uses the table-level cache for each table unless `refresh` is true.
  - **Input:**
    ```json
    {
      "db": "database_name", // Optional if default database is set.
      "refresh": false // Optional, boolean. Set to true to bypass the cache for all tables in the DB. Defaults to false.
    }
    ```
  - **Output:** Text content containing concatenated overviews for all tables found in the database, separated by headers. Returns an error message if the database cannot be accessed or contains no tables.

### Resources

#### Direct Resources

- `starrocks:///databases`
  - **Description:** Lists all databases accessible to the configured user.
  - **Equivalent Query:** `SHOW DATABASES`
  - **MIME Type:** `text/plain`

#### Resource Templates

- `starrocks:///{db}/{table}/schema`

  - **Description:** Gets the schema definition of a specific table.
  - **Equivalent Query:** `SHOW CREATE TABLE {db}.{table}`
  - **MIME Type:** `text/plain`

- `starrocks:///{db}/tables`

  - **Description:** Lists all tables within a specific database.
  - **Equivalent Query:** `SHOW TABLES FROM {db}`
  - **MIME Type:** `text/plain`

- `proc:///{+path}`
  - **Description:** Accesses StarRocks internal system information, similar to Linux `/proc`. The `path` parameter specifies the desired information node.
  - **Equivalent Query:** `SHOW PROC '/{path}'`
  - **MIME Type:** `text/plain`
  - **Common Paths:**
    - `/frontends` - Information about FE nodes.
    - `/backends` - Information about BE nodes (for non-cloud native deployments).
    - `/compute_nodes` - Information about CN nodes (for cloud native deployments).
    - `/dbs` - Information about databases.
    - `/dbs/<DB_ID>` - Information about a specific database by ID.
    - `/dbs/<DB_ID>/<TABLE_ID>` - Information about a specific table by ID.
    - `/dbs/<DB_ID>/<TABLE_ID>/partitions` - Partition information for a table.
    - `/transactions` - Transaction information grouped by database.
    - `/transactions/<DB_ID>` - Transaction information for a specific database ID.
    - `/transactions/<DB_ID>/running` - Running transactions for a database ID.
    - `/transactions/<DB_ID>/finished` - Finished transactions for a database ID.
    - `/jobs` - Information about asynchronous jobs (Schema Change, Rollup, etc.).
    - `/statistic` - Statistics for each database.
    - `/tasks` - Information about agent tasks.
    - `/cluster_balance` - Load balance status information.
    - `/routine_loads` - Information about Routine Load jobs.
    - `/colocation_group` - Information about Colocation Join groups.
    - `/catalog` - Information about configured catalogs (e.g., Hive, Iceberg).

### Prompts

None defined by this server.

## Caching Behavior

- The `table_overview` and `db_overview` tools utilize an in-memory cache to store the generated overview text.
- The cache key is a tuple of `(database_name, table_name)`.
- When `table_overview` is called, it checks the cache first. If a result exists and the `refresh` parameter is `false` (default), the cached result is returned immediately. Otherwise, it fetches the data from StarRocks, stores it in the cache, and then returns it.
- When `db_overview` is called, it lists all tables in the database and then attempts to retrieve the overview for _each table_ using the same caching logic as `table_overview` (checking cache first, fetching if needed and `refresh` is `false` or cache miss). If `refresh` is `true` for `db_overview`, it forces a refresh for _all_ tables in that database.
- The `STARROCKS_OVERVIEW_LIMIT` environment variable provides a _soft target_ for the maximum length of the overview string generated _per table_ when populating the cache, helping to manage memory usage.
- Cached results, including any error messages encountered during the original fetch, are stored and returned on subsequent cache hits.

## Debug

After starting mcp server, you can use inspector to debug:
```
npx @modelcontextprotocol/inspector
```

## Demo

![MCP Demo Image](mcpserverdemo.jpg)
