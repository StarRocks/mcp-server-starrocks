# Copyright 2021-present StarRocks, Inc. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https:#www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import argparse
import asyncio
import csv
import json
import math
import re
import sys
import os
import traceback
import threading
from fastmcp import FastMCP, Context
try:
    # fastmcp >= 3 re-exports ToolResult from the package (tool.py was renamed to base.py)
    from fastmcp.tools import ToolResult
except ImportError:  # fastmcp 2.x
    from fastmcp.tools.tool import ToolResult
from mcp.types import TextContent
from typing import Annotated, Optional
from pydantic import Field
from loguru import logger
from starlette.middleware.cors import CORSMiddleware
from starlette.middleware import Middleware
from .db_client import (
    get_db_client,
    reset_db_connections,
    close_db_connections,
    ResultSet,
    PerfAnalysisInput,
    validate_sql_identifier,
    validate_proc_path,
    validate_query_uuid,
)
from .db_summary_manager import DatabaseSummaryManager, get_db_summary_manager
from .query_profile_analytics import (
    QueryProfileAnalyticsTools,
    format_slow_query_analysis,
)
from .http_auth import load_http_auth
from .table_management_tools import (
    TableManagementTools,
    format_top_bad_tables_analysis,
    format_top_hot_tables_analysis,
)
from .connection_health_checker import (
    initialize_health_checker,
    start_connection_health_checker,
    stop_connection_health_checker,
    check_connection_health
)

# Configure logging
logger.remove()  # Remove default handler
logger.add(sys.stderr, level=os.getenv("LOG_LEVEL", "INFO"), 
          format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} | {message}")

mcp = FastMCP('mcp-server-starrocks')

# a hint for soft limit, not enforced
overview_length_limit = int(os.getenv('STARROCKS_OVERVIEW_LIMIT', str(20000)))
# Global cache for table overviews: {(db_name, table_name): overview_string}
global_table_overview_cache = {}

# The only directory read_query writes result files to.
DEFAULT_OUTPUT_DIR = "~/.mcp-server-starrocks/output"
output_dir = os.path.abspath(os.path.expanduser(os.getenv('STARROCKS_MCP_OUTPUT_DIR') or DEFAULT_OUTPUT_DIR))

# Set by main(). output_file needs 'stdio', so a server started any other way
# (e.g. by importing `mcp` and serving it over HTTP) refuses it.
_transport_mode: str | None = None

_EXT_TO_FORMAT = {'.csv': 'csv', '.tsv': 'tsv', '.json': 'json',
                  '.jsonl': 'jsonl', '.ndjson': 'jsonl'}
_SUPPORTED_OUTPUT_FORMATS = ('csv', 'tsv', 'json', 'jsonl')
# A bare file name: no separators, drive letters, '~' or leading dot.
_OUTPUT_FILE_RE = re.compile(r"\w[\w .-]*\.(?:csv|tsv|json|jsonl|ndjson)", re.IGNORECASE)


def _resolve_output_path(output_file: str) -> str:
    """Return the path in output_dir for output_file, or raise ValueError if it is not allowed.

    output_file is chosen by the model, which text in query results can steer, so
    it only names a new data file in output_dir. Creates nothing on disk.
    """
    if _transport_mode != 'stdio':
        raise ValueError("output_file is only available when the server runs locally over stdio")
    if not _OUTPUT_FILE_RE.fullmatch(output_file):
        raise ValueError(
            "output_file must be a plain file name without a directory, ending in "
            f"{', '.join(_EXT_TO_FORMAT)}; it is created in {output_dir}")
    path = os.path.join(output_dir, output_file)
    if os.path.lexists(path):
        raise ValueError(f"output_file '{output_file}' already exists in {output_dir}; choose another name")
    return path


def _infer_output_format(path: str, fmt: str | None) -> str:
    if fmt:
        f = fmt.lower()
        if f not in _SUPPORTED_OUTPUT_FORMATS:
            raise ValueError(
                f"Unsupported output_format '{fmt}'. Use one of: {', '.join(_SUPPORTED_OUTPUT_FORMATS)}.")
        return f
    ext = os.path.splitext(path)[1].lower()
    return _EXT_TO_FORMAT.get(ext, 'csv')


def _write_result_to_file(result: ResultSet, path: str, fmt: str) -> None:
    """Write a successful ResultSet to a new file in the given format."""
    if not result.success or result.column_names is None or result.rows is None:
        raise ValueError("Cannot write empty or failed result to file.")
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    # 'x' (O_EXCL) never overwrites a file and never follows a symlink at path.
    with open(path, 'x', newline='' if fmt in ('csv', 'tsv') else None, encoding='utf-8',
              opener=lambda name, flags: os.open(name, flags, 0o600)) as f:
        try:
            if fmt in ('csv', 'tsv'):
                writer = csv.writer(f, delimiter='\t' if fmt == 'tsv' else ',')
                writer.writerow(result.column_names)
                writer.writerows(result.rows)
            elif fmt == 'json':
                json.dump(
                    [dict(zip(result.column_names, row)) for row in result.rows],
                    f, default=str)
            elif fmt == 'jsonl':
                for row in result.rows:
                    f.write(json.dumps(dict(zip(result.column_names, row)), default=str))
                    f.write('\n')
            else:
                raise ValueError(
                    f"Unsupported format '{fmt}'. Use one of: {', '.join(_SUPPORTED_OUTPUT_FORMATS)}.")
        except Exception:
            # Do not leave a partial file, which would also block a retry with the same name.
            f.close()
            os.unlink(path)
            raise

# Get database client instance
db_client = get_db_client()
# Get database summary manager instance
db_summary_manager = get_db_summary_manager(db_client)
table_management_tools = TableManagementTools(db_client)
query_profile_analytics_tools = QueryProfileAnalyticsTools(db_client)
# Description suffix for tools, if default db is set
description_suffix = f". Global default db is `{db_client.default_database}`; use set_session_db to override per session" \
    if db_client.default_database else ". Use set_session_db to set a per-session default database"

def _safe_session_id(ctx: Optional[Context]) -> Optional[str]:
    """Return ctx.session_id, or None when unavailable (e.g. no active request context)."""
    if ctx is None:
        return None
    try:
        return ctx.session_id
    except (RuntimeError, AttributeError):
        return None

# Initialize connection health checker
_health_checker = initialize_health_checker(db_client)


SR_PROC_DESC = '''
Internal information exposed by StarRocks similar to linux /proc, following are some common paths:

'/frontends'	Shows the information of FE nodes.
'/backends'	Shows the information of BE nodes if this SR is non cloud native deployment.
'/compute_nodes'	Shows the information of CN nodes if this SR is cloud native deployment.
'/dbs'	Shows the information of databases.
'/dbs/<DB_ID>'	Shows the information of a database by database ID.
'/dbs/<DB_ID>/<TABLE_ID>'	Shows the information of tables by database ID.
'/dbs/<DB_ID>/<TABLE_ID>/partitions'	Shows the information of partitions by database ID and table ID.
'/transactions'	Shows the information of transactions by database.
'/transactions/<DB_ID>' Show the information of transactions by database ID.
'/transactions/<DB_ID>/running' Show the information of running transactions by database ID.
'/transactions/<DB_ID>/finished' Show the information of finished transactions by database ID.
'/jobs'	Shows the information of jobs.
'/statistic'	Shows the statistics of each database.
'/tasks'	Shows the total number of all generic tasks and the failed tasks.
'/cluster_balance'	Shows the load balance information.
'/routine_loads'	Shows the information of Routine Load.
'/colocation_group'	Shows the information of Colocate Join groups.
'/catalog'	Shows the information of catalogs.
'''


@mcp.resource(uri="starrocks:///databases", name="All Databases", description="List all databases in StarRocks",
              mime_type="text/plain")
def get_all_databases() -> str:
    logger.debug("Fetching all databases")
    result = db_client.execute("SHOW DATABASES")
    logger.debug(f"Found {len(result.rows) if result.success and result.rows else 0} databases")
    return result.to_string()


@mcp.resource(uri="starrocks:///{db}/{table}/schema", name="Table Schema",
              description="Get the schema of a table using SHOW CREATE TABLE", mime_type="text/plain")
def get_table_schema(db: str, table: str) -> str:
    validate_sql_identifier(db, "database")
    validate_sql_identifier(table, "table")
    logger.debug(f"Fetching schema for table {db}.{table}")
    return db_client.execute(f"SHOW CREATE TABLE {db}.{table}").to_string()


@mcp.resource(uri="starrocks:///{db}/tables", name="Database Tables",
              description="List all tables in a specific database", mime_type="text/plain")
def get_database_tables(db: str) -> str:
    validate_sql_identifier(db, "database")
    logger.debug(f"Fetching tables from database {db}")
    result = db_client.execute(f"SHOW TABLES FROM {db}")
    logger.debug(f"Found {len(result.rows) if result.success and result.rows else 0} tables in {db}")
    return result.to_string()


@mcp.resource(uri="proc:///{path*}", name="System internal information", description=SR_PROC_DESC,
              mime_type="text/plain")
def get_system_internal_information(path: str) -> str:
    validate_proc_path(path)
    logger.debug(f"Fetching system information for proc path: {path}")
    return db_client.execute(f"show proc '{path}'").to_string(limit=overview_length_limit)


def _get_table_details(db_name, table_name, limit=None):
    """
    Helper function to get description, sample rows, and count for a table.
    Returns a formatted string. Handles DB errors internally and returns error messages.
    """
    global global_table_overview_cache
    logger.debug(f"Fetching table details for {db_name}.{table_name}")
    output_lines = []

    full_table_name = f"`{table_name}`"
    if db_name:
        full_table_name = f"`{db_name}`.`{table_name}`"
    else:
        output_lines.append(
            f"Warning: Database name missing for table '{table_name}'. Using potentially incorrect context.")
        logger.warning(f"Database name missing for table '{table_name}'")

    count = 0
    output_lines.append(f"--- Overview for {full_table_name} ---")

    # 1. Get Row Count
    query = f"SELECT COUNT(*) FROM {full_table_name}"
    count_result = db_client.execute(query, db=db_name)
    if count_result.success and count_result.rows:
        count = count_result.rows[0][0]
        output_lines.append(f"\nTotal rows: {count}")
        logger.debug(f"Table {full_table_name} has {count} rows")
    else:
        output_lines.append(f"\nCould not determine total row count.")
        if not count_result.success:
            output_lines.append(f"Error: {count_result.error_message}")
            logger.error(f"Failed to get row count for {full_table_name}: {count_result.error_message}")

    # 2. Get Columns (DESCRIBE)
    if count > 0:
        query = f"DESCRIBE {full_table_name}"
        desc_result = db_client.execute(query, db=db_name)
        if desc_result.success and desc_result.column_names and desc_result.rows:
            output_lines.append(f"\nColumns:")
            output_lines.append(desc_result.to_string(limit=limit))
        else:
            output_lines.append("(Could not retrieve column information or table has no columns).")
            if not desc_result.success:
                output_lines.append(f"Error getting columns for {full_table_name}: {desc_result.error_message}")
                return "\n".join(output_lines)

        # 3. Get Sample Rows (LIMIT 3)
        query = f"SELECT * FROM {full_table_name} LIMIT 3"
        sample_result = db_client.execute(query, db=db_name)
        if sample_result.success and sample_result.column_names and sample_result.rows:
            output_lines.append(f"\nSample rows (limit 3):")
            output_lines.append(sample_result.to_string(limit=limit))
        else:
            output_lines.append(f"(No rows found in {full_table_name}).")
            if not sample_result.success:
                output_lines.append(f"Error getting sample rows for {full_table_name}: {sample_result.error_message}")

    overview_string = "\n".join(output_lines)
    # Update cache even if there were partial errors, so we cache the error message too.
    # Not when calls run as different users (oauth2, impersonate): the cache is shared by every session.
    if not db_client.per_user_enabled:
        cache_key = (db_name, table_name)
        global_table_overview_cache[cache_key] = overview_string
    return overview_string


# tools

@mcp.tool(description="Execute a SELECT query or commands that return a ResultSet. Set output_file to write the full result to a local file instead of returning it inline (useful for large results; stdio transport only)." + description_suffix)
def read_query(query: Annotated[str, Field(description="SQL query to execute")],
               db: Annotated[str|None, Field(description="database")] = None,
               output_file: Annotated[str|None, Field(
                   description="If set, write the full result to a new file with this name and return only a summary + small preview inline. Must be a plain file name without a directory, ending in .csv, .tsv, .json, .jsonl or .ndjson; it is created in the server's output directory and the response gives its full path. Existing files are never overwritten. Only available when the server runs over stdio."
               )] = None,
               output_format: Annotated[str|None, Field(
                   description="Override file format: csv|tsv|json|jsonl. If omitted, inferred from the output_file extension."
               )] = None,
               ctx: Context = None) -> ToolResult:
    if output_file:
        # Before the query, so that a rejected file name does not cost a query run.
        try:
            resolved = _resolve_output_path(output_file)
            fmt = _infer_output_format(resolved, output_format)
        except ValueError as e:
            logger.warning(f"Rejected output_file: {e}")
            errmsg = f"{e}. The query was not run."
            return ToolResult(content=[TextContent(type='text', text=f"Error: {errmsg}")],
                              structured_content={'success': False, 'error_message': errmsg})

    logger.info(f"Executing read query: {query[:100]}{'...' if len(query) > 100 else ''}")
    result = db_client.execute(query, db=db, session_id=_safe_session_id(ctx))
    if not result.success:
        logger.error(f"Query failed: {result.error_message}")
        return ToolResult(content=[TextContent(type='text', text=result.to_string(limit=10000))],
                          structured_content=result.to_dict())

    rows_n = len(result.rows) if result.rows else 0
    logger.info(f"Query executed successfully, returned {rows_n} rows")

    if output_file:
        try:
            _write_result_to_file(result, resolved, fmt)
        except Exception as e:
            logger.exception(f"Failed to write result to {output_file}")
            return ToolResult(
                content=[TextContent(type='text',
                                     text=f"Error writing result to file: {e}\n\nResult preview:\n{result.to_string(limit=2000)}")],
                structured_content=result.to_dict(),
            )

        size = os.path.getsize(resolved)
        preview = result.to_string(limit=2000)
        text = (f"Wrote {rows_n} rows to {resolved} ({size} bytes, format={fmt}).\n"
                f"Preview:\n{preview}")
        structured = result.to_dict()
        # full data is on disk now; drop bulky rows from the structured payload
        structured.pop('rows', None)
        structured['output_file'] = resolved
        structured['output_format'] = fmt
        structured['output_bytes'] = size
        structured['rows_written'] = rows_n
        return ToolResult(content=[TextContent(type='text', text=text)],
                          structured_content=structured)

    return ToolResult(content=[TextContent(type='text', text=result.to_string(limit=10000))],
                      structured_content=result.to_dict())


@mcp.tool(description="Execute a DDL/DML or other StarRocks command that do not have a ResultSet" + description_suffix)
def write_query(query: Annotated[str, Field(description="SQL to execute")],
                db: Annotated[str|None, Field(description="database")] = None,
                ctx: Context = None) -> ToolResult:
    logger.info(f"Executing write query: {query[:100]}{'...' if len(query) > 100 else ''}")
    result = db_client.execute(query, db=db, session_id=_safe_session_id(ctx))
    if not result.success:
        logger.error(f"Write query failed: {result.error_message}")
    elif result.rows_affected is not None and result.rows_affected >= 0:
        logger.info(f"Write query executed successfully, {result.rows_affected} rows affected in {result.execution_time:.2f}s")
    else:
        logger.info(f"Write query executed successfully in {result.execution_time:.2f}s")
    return ToolResult(content=[TextContent(type='text', text=result.to_string(limit=2000))],
                      structured_content=result.to_dict())

@mcp.tool(description="Analyze top N slowest queries and identify performance bottlenecks")
def analyze_slow_queries_topn(
        days: Annotated[int, Field(description="Number of days of audit history to analyze")] = 7,
        top_n: Annotated[int, Field(description="Number of slow queries to return")] = 20,
        min_execution_time_ms: Annotated[int, Field(description="Minimum query execution time in milliseconds")] = 1000,
        ctx: Context = None,
) -> ToolResult:
    """Analyze top N slow queries and performance patterns."""
    result = query_profile_analytics_tools.analyze_slow_queries_topn(
        days=days,
        top_n=top_n,
        min_execution_time_ms=min_execution_time_ms,
    )
    return ToolResult(
        content=[TextContent(type='text', text=format_slow_query_analysis(result))],
        structured_content=result,
    )


@mcp.tool(description="Analyze a query and get analyze result using query profile" + description_suffix)
def analyze_query(
        uuid: Annotated[
            str|None, Field(description="Query ID, a string composed of 32 hexadecimal digits formatted as 8-4-4-4-12")]=None,
        sql: Annotated[str|None, Field(description="Query SQL")]=None,
        db: Annotated[str|None, Field(description="database")] = None,
        ctx: Context = None,
) -> str:
    sid = _safe_session_id(ctx)
    if db:
        validate_sql_identifier(db, "database")
    if uuid:
        validate_query_uuid(uuid)
        logger.info(f"Analyzing query profile for UUID: {uuid}")
        return db_client.execute(f"ANALYZE PROFILE FROM '{uuid}'", db=db, session_id=sid).to_string()
    elif sql:
        logger.info(f"Analyzing query: {sql[:100]}{'...' if len(sql) > 100 else ''}")
        return db_client.execute(f"EXPLAIN ANALYZE {sql}", db=db, session_id=sid).to_string()
    else:
        logger.warning("Analyze query called without valid UUID or SQL")
        return f"Failed to analyze query, the reasons maybe: 1.query id is not standard uuid format; 2.the SQL statement have spelling error."


@mcp.tool(description="Run a query to get it's query dump and profile, output very large, need special tools to do further processing")
def collect_query_dump_and_profile(
        query: Annotated[str, Field(description="query to execute")],
        db: Annotated[str|None, Field(description="database")] = None,
        ctx: Context = None,
) -> ToolResult:
    logger.info(f"Collecting query dump and profile for query: {query[:100]}{'...' if len(query) > 100 else ''}")
    result : PerfAnalysisInput = db_client.collect_perf_analysis_input(query, db=db, session_id=_safe_session_id(ctx))
    if result.get('error_message'):
        status = f"collecting query dump and profile failed, query_id={result.get('query_id')} error_message={result.get('error_message')}"
        logger.warning(status)
    else:
        status = f"collecting query dump and profile succeeded, but it's only for user/tool, not for AI, query_id={result.get('query_id')}"
        logger.info(status)
    return ToolResult(
        content=[TextContent(type='text', text=status)],
        structured_content=result,
    )
@mcp.tool(description="Get top hot tables by audit-log visit count")
def top_hot_tables(
        db: Annotated[str|None, Field(
            description="Optional database/schema filter. Matches information_schema.tables.table_schema exactly.")] = None,
        table: Annotated[str|None, Field(
            description="Optional table name substring filter. Matches information_schema.tables.table_name with LIKE.")] = None,
        min_start_time_ms: Annotated[int|None, Field(
            description="Optional minimum audit-log timestamp as Unix epoch milliseconds. Applied only when max_start_time_ms is also set.")] = None,
        max_start_time_ms: Annotated[int|None, Field(
            description="Optional maximum audit-log timestamp as Unix epoch milliseconds. Applied only when min_start_time_ms is also set.")] = None,
        top_n: Annotated[int, Field(
            description="Number of hot tables to return. Defaults to 20 and is capped at 100.")] = 20,
        ctx: Context = None,
) -> ToolResult:
    result = table_management_tools.get_top_hot_tables(
        db=db,
        table=table,
        min_start_time_ms=min_start_time_ms,
        max_start_time_ms=max_start_time_ms,
        top_n=top_n,
    )
    return ToolResult(
        content=[TextContent(type='text', text=format_top_hot_tables_analysis(result))],
        structured_content=result,
    )

@mcp.tool(description="Get top bad tables by table health score")
def top_bad_tables(
        db: Annotated[str|None, Field(
            description="Optional database/schema filter. Matches table health db_name exactly.")] = None,
        table: Annotated[str|None, Field(
            description="Optional table name substring filter. Matches table_name with LIKE.")] = None,
        top_n: Annotated[int, Field(
            description="Number of bad tables to return. Defaults to 20 and is capped at 100.")] = 20,
        ctx: Context = None,
) -> ToolResult:
    result = table_management_tools.get_top_bad_tables(
        db=db,
        table=table,
        top_n=top_n,
    )
    return ToolResult(
        content=[TextContent(type='text', text=format_top_bad_tables_analysis(result))],
        structured_content=result,
    )

@mcp.tool(description="Get an overview of a specific table: columns, sample rows (up to 3), and total row count. Uses cache unless refresh=true" + description_suffix)
def table_overview(
        table: Annotated[str, Field(
            description="Table name, optionally prefixed with database name (e.g., 'db_name.table_name'). If database is omitted, uses the default database.")],
        refresh: Annotated[
            bool, Field(description="Set to true to force refresh, ignoring cache. Defaults to false.")] = False,
        ctx: Context = None,
) -> str:
    try:
        logger.info(f"Getting table overview for: {table}, refresh={refresh}")
        if not table:
            logger.error("Table overview called without table name")
            return "Error: Missing 'table' argument."

        # Parse table argument: [db.]<table>
        parts = table.split('.', 1)
        db_name = None
        table_name = None
        if len(parts) == 2:
            db_name, table_name = parts[0], parts[1]
        elif len(parts) == 1:
            table_name = parts[0]
            # Use per-session default first, falling back to global default.
            db_name = db_client.get_session_default_db(_safe_session_id(ctx))

        if not table_name:  # Should not happen if table_arg exists, but check
            logger.error(f"Invalid table name format: {table}")
            return f"Error: Invalid table name format '{table}'."
        if not db_name:
            logger.error(f"No database specified for table {table_name}")
            return f"Error: Database name not specified for table '{table_name}' and no default database is set."

        validate_sql_identifier(db_name, "database")
        validate_sql_identifier(table_name, "table")

        cache_key = (db_name, table_name)

        # Check cache. It is shared by every session, so with per-user OAuth2 logins it could
        # hand one user's sample rows to another: always fetch with the caller's own login.
        if not refresh and not db_client.per_user_enabled and cache_key in global_table_overview_cache:
            logger.debug(f"Using cached overview for {db_name}.{table_name}")
            return global_table_overview_cache[cache_key]

        logger.debug(f"Fetching fresh overview for {db_name}.{table_name}")
        # Fetch details (will also update cache)
        overview_text = _get_table_details(db_name, table_name, limit=overview_length_limit)
        return overview_text
    except Exception as e:
        # Reset connections on unexpected errors
        logger.exception(f"Unexpected error in table_overview for {table}")
        reset_db_connections()
        stack_trace = traceback.format_exc()
        return f"Unexpected Error executing tool 'table_overview': {type(e).__name__}: {e}\nStack Trace:\n{stack_trace}"

# comment out to prefer db_summary tool
#@mcp.tool(description="Get an overview (columns, sample rows, row count) for ALL tables in a database. Uses cache unless refresh=True" + description_suffix)
def db_overview(
        db: Annotated[str, Field(
            description="Database name. Optional: uses the default database if not provided.")] = None,
        refresh: Annotated[
            bool, Field(description="Set to true to force refresh, ignoring cache. Defaults to false.")] = False
) -> str:
    try:
        db_name = db if db else db_client.default_database
        logger.info(f"Getting database overview for: {db_name}, refresh={refresh}")
        if not db_name:
            logger.error("Database overview called without database name")
            return "Error: Database name not provided and no default database is set."

        # List tables in the database
        query = f"SHOW TABLES FROM `{db_name}`"
        result = db_client.execute(query, db=db_name)

        if not result.success:
            logger.error(f"Failed to list tables in database {db_name}: {result.error_message}")
            return f"Database Error listing tables in '{db_name}': {result.error_message}"

        if not result.rows:
            logger.info(f"No tables found in database {db_name}")
            return f"No tables found in database '{db_name}'."

        tables = [row[0] for row in result.rows]
        logger.info(f"Found {len(tables)} tables in database {db_name}")
        all_overviews = [f"--- Overview for Database: `{db_name}` ({len(tables)} tables) ---"]

        total_length = 0
        limit_per_table = overview_length_limit * (math.log10(len(tables)) + 1) // len(tables)  # Limit per table
        for table_name in tables:
            cache_key = (db_name, table_name)
            overview_text = None

            # Check cache first
            if not refresh and cache_key in global_table_overview_cache:
                logger.debug(f"Using cached overview for {db_name}.{table_name}")
                overview_text = global_table_overview_cache[cache_key]
            else:
                logger.debug(f"Fetching fresh overview for {db_name}.{table_name}")
                # Fetch details for this table (will update cache via _get_table_details)
                overview_text = _get_table_details(db_name, table_name, limit=limit_per_table)

            all_overviews.append(overview_text)
            all_overviews.append("\n")  # Add separator
            total_length += len(overview_text) + 1

        logger.info(f"Database overview completed for {db_name}, total length: {total_length}")
        return "\n".join(all_overviews)

    except Exception as e:
        # Catch any other unexpected errors during tool execution
        logger.exception(f"Unexpected error in db_overview for database {db}")
        reset_db_connections()
        stack_trace = traceback.format_exc()
        return f"Unexpected Error executing tool 'db_overview': {type(e).__name__}: {e}\nStack Trace:\n{stack_trace}"


@mcp.tool(description="Quickly get summary of a database with tables' schema and size information" + description_suffix)
def db_summary(
        db: Annotated[str|None, Field(
            description="Database name. Optional: uses current database by default.")] = None,
        limit: Annotated[int, Field(
            description="Output length limit in characters. Defaults to 10000. Higher values show more tables and details.")] = 10000,
        refresh: Annotated[bool, Field(
            description="Set to true to force refresh, ignoring cache. Defaults to false.")] = False,
        ctx: Context = None,
) -> str:
    try:
        db_name = db if db else db_client.get_session_default_db(_safe_session_id(ctx))
        logger.info(f"Getting database summary for: {db_name}, limit={limit}, refresh={refresh}")
        
        if not db_name:
            logger.error("Database summary called without database name")
            return "Error: Database name not provided and no default database is set."
        
        # Use the database summary manager. Its cache is shared by every session, so with
        # per-user modes (oauth2, impersonate) each call gets a private one that only holds what
        # the caller can see, and is dropped afterwards.
        if db_client.per_user_enabled:
            summary = DatabaseSummaryManager(db_client).get_database_summary(db_name, limit=limit, refresh=True)
        else:
            summary = db_summary_manager.get_database_summary(db_name, limit=limit, refresh=refresh)
        logger.info(f"Database summary completed for {db_name}")
        return summary
        
    except Exception as e:
        # Reset connections on unexpected errors
        logger.exception(f"Unexpected error in db_summary for database {db}")
        reset_db_connections()
        stack_trace = traceback.format_exc()
        return f"Unexpected Error executing tool 'db_summary': {type(e).__name__}: {e}\nStack Trace:\n{stack_trace}"


@mcp.tool(description="Set or clear the default database for THIS MCP session. Subsequent tool calls without an explicit `db` argument will use this database. Pass an empty string or null to clear and fall back to the server's global default. Returns the new effective default for this session.")
def set_session_db(
        db: Annotated[str | None, Field(
            description="Database name to set as the per-session default. Empty/null clears the override.")] = None,
        ctx: Context = None,
) -> str:
    session_id = _safe_session_id(ctx)
    if not session_id:
        return "Error: no MCP session id available; cannot set a per-session default database."
    if not db:
        db_client.set_session_default_db(session_id, None)
        effective = db_client.get_session_default_db(session_id)
        if effective:
            return f"Cleared per-session default. Falling back to global default `{effective}`."
        return "Cleared per-session default. No global default is set."
    if db_client.impersonation_enabled:
        try:
            validate_sql_identifier(db, "database")
        except ValueError as e:
            return f"Failed to switch session to `{db}`: {e}"
    # Validate by issuing USE on a real connection.
    probe = db_client.execute(f"USE `{db}`")
    if not probe.success:
        return f"Failed to switch session to `{db}`: {probe.error_message}"
    db_client.set_session_default_db(session_id, db)
    return f"Per-session default database set to `{db}`."


if db_client.oauth2_enabled:
    @mcp.tool(description="Sign in to StarRocks as a user created with IDENTIFIED WITH authentication_oauth2. "
                          "Returns a URL the user must open in a browser to sign in with the identity provider; "
                          "other tools work once that is done. Call again to switch user or to get a fresh URL.")
    def oauth2_login(
            user: Annotated[str | None, Field(
                description="StarRocks user name to sign in as. Optional when the server sets STARROCKS_USER.")] = None,
            ctx: Context = None,
    ) -> str:
        return db_client.oauth2_login(user, _safe_session_id(ctx))

    @mcp.tool(description="Sign out of StarRocks for this MCP session and close its connection.")
    def oauth2_logout(ctx: Context = None) -> str:
        return db_client.oauth2_logout(_safe_session_id(ctx))


def _build_cors_config() -> tuple[list[str], bool]:
    """Resolve CORS origins and whether to allow credentials for HTTP transports.

    Origins default to wide open (unauthenticated local/dev use). Credentials
    (cookies, HTTP basic auth from a fronting proxy) are enabled only when the
    operator sets an explicit, non-wildcard origin list via
    STARROCKS_CORS_ALLOWED_ORIGINS: allow_credentials=True combined with a
    wildcard origin makes Starlette's CORSMiddleware reflect the request's own
    Origin header verbatim, so any page could ride a victim's ambient browser
    credentials against this server.
    """
    raw = os.getenv('STARROCKS_CORS_ALLOWED_ORIGINS', '').strip()
    if not raw:
        return ["*"], False
    origins = [origin.strip() for origin in raw.split(',') if origin.strip()]
    return origins, True


async def main():
    parser = argparse.ArgumentParser(description='StarRocks MCP Server')
    parser.add_argument('--mode', choices=['stdio', 'sse', 'http', 'streamable-http'], 
                        default=os.getenv('MCP_TRANSPORT_MODE', 'stdio'),
                        help='Transport mode (default: stdio)')
    parser.add_argument('--host', default='localhost',
                        help='Server host (default: localhost)')
    parser.add_argument('--port', type=int, default=3000,
                        help='Server port (default: 3000)')
    parser.add_argument('--test', action='store_true',
                        help='Run in test mode')
    
    args = parser.parse_args()

    global _transport_mode
    _transport_mode = args.mode

    logger.info(f"Starting StarRocks MCP Server with mode={args.mode}, host={args.host}, port={args.port} default_db={db_client.default_database or 'None'}")
    
    if args.test:
        try:
            logger.info("Starting tool test")
            # Use the test version without tool wrapper
            result = db_client.execute("show databases").to_string()
            logger.info("Result:")
            logger.info(result)
            logger.info("Tool test completed")
        finally:
            stop_connection_health_checker()
            reset_db_connections()
        return

    http_transport = args.mode in ('http', 'streamable-http', 'sse')
    original_auth = mcp.auth
    auth = original_auth
    if http_transport and auth is None:
        auth = load_http_auth()

    if db_client.impersonation_enabled:
        # Without authenticated requests there is no caller to run as, and every call would fail.
        # Checks the loaded provider: on FastMCP 3 and later, auth from FASTMCP_SERVER_AUTH is
        # only assigned to mcp.auth below.
        if not http_transport:
            raise SystemExit("STARROCKS_AUTH_MODE=impersonate needs an HTTP transport with MCP "
                             "authentication; it cannot be used with stdio.")
        if auth is None:
            raise SystemExit("STARROCKS_AUTH_MODE=impersonate needs MCP HTTP authentication "
                             "configured on the server, so each request carries the caller's token.")

    # Start connection health checker. In per-user modes there is no server-wide connection
    # to check, and each session's connection reports its own state.
    if not db_client.per_user_enabled:
        start_connection_health_checker()
    try:
        # Add CORS middleware for HTTP transports to allow web frontend access
        if http_transport:
            mcp.auth = auth
            cors_origins, cors_allow_credentials = _build_cors_config()
            cors_middleware = [
                Middleware(
                    CORSMiddleware,
                    allow_origins=cors_origins,
                    allow_credentials=cors_allow_credentials,
                    allow_methods=["*"],  # Allow all HTTP methods
                    allow_headers=["*"],  # Allow all headers
                )
            ]
            logger.info(
                f"CORS enabled for {args.mode} transport - origins={cors_origins}, "
                f"credentials={cors_allow_credentials}"
            )
            await mcp.run_async(
                transport=args.mode, 
                host=args.host, 
                port=args.port,
                middleware=cors_middleware
            )
        else:
            await mcp.run_async(transport=args.mode)
    except Exception as e:
        logger.exception("Failed to start MCP server")
        raise
    finally:
        mcp.auth = original_auth
        # Stop connection health checker when server shuts down
        stop_connection_health_checker()
        close_db_connections()


if __name__ == "__main__":
    asyncio.run(main())
