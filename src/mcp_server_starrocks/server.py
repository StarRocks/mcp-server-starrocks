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
import ast
import asyncio
import csv
import json
import math
import sys
import os
import traceback
import threading
import time
import tempfile
from pathlib import Path
from fastmcp import FastMCP, Context
from fastmcp.utilities.types import Image
try:
    # fastmcp >= 3 re-exports ToolResult from the package (tool.py was renamed to base.py)
    from fastmcp.tools import ToolResult
except ImportError:  # fastmcp 2.x
    from fastmcp.tools.tool import ToolResult
from mcp.types import TextContent, ImageContent
from fastmcp.exceptions import ToolError
from typing import Annotated, Optional
from pydantic import Field
import plotly.express as px
import plotly.graph_objs
from loguru import logger
from starlette.middleware.cors import CORSMiddleware
from starlette.middleware import Middleware
from .db_client import (
    get_db_client,
    reset_db_connections,
    close_db_connections,
    ResultSet,
    PerfAnalysisInput,
    _env_flag,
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

# Directory where read_query writes result files when output_file is a relative path.
DEFAULT_OUTPUT_DIR = os.path.expanduser("~/.mcp-server-starrocks/output")
output_dir = os.path.expanduser(os.getenv('STARROCKS_MCP_OUTPUT_DIR', DEFAULT_OUTPUT_DIR))
# When true, absolute and ~ paths must be inside output_dir as well.
output_dir_only = _env_flag('STARROCKS_MCP_OUTPUT_DIR_ONLY')

# Transport mode, captured at server startup so tools can warn when files
# are written on a remote server filesystem rather than the user's machine.
_transport_mode = os.getenv('MCP_TRANSPORT_MODE', 'stdio')

_EXT_TO_FORMAT = {'.csv': 'csv', '.tsv': 'tsv', '.json': 'json',
                  '.jsonl': 'jsonl', '.ndjson': 'jsonl'}
_SUPPORTED_OUTPUT_FORMATS = ('csv', 'tsv', 'json', 'jsonl')

def _resolve_output_path(output_file: str) -> str:
    """Resolve output_file to an absolute path.

    Absolute paths (after ~ expansion) are used as-is, unless output_dir_only is
    set. Relative paths are resolved against output_dir and must stay inside it.
    Raises ValueError for a path that is not allowed. Creates nothing on disk.
    """
    path = os.path.expanduser(output_file)
    must_be_inside = output_dir_only
    if not os.path.isabs(path):
        path = os.path.join(output_dir, path)
        must_be_inside = True
    path = os.path.abspath(path)
    if must_be_inside:
        # Compare real paths: a symlink must not lead outside, and output_dir may itself be one.
        root = os.path.realpath(os.path.abspath(output_dir))
        if Path(root) not in Path(os.path.realpath(path)).parents:
            raise ValueError(
                f"output_file '{output_file}' is not a file path inside the output directory {output_dir}")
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
    """Write a successful ResultSet to disk in the given format."""
    if not result.success or result.column_names is None or result.rows is None:
        raise ValueError("Cannot write empty or failed result to file.")
    if fmt in ('csv', 'tsv'):
        delim = '\t' if fmt == 'tsv' else ','
        with open(path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f, delimiter=delim)
            writer.writerow(result.column_names)
            for row in result.rows:
                writer.writerow(row)
    elif fmt == 'json':
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(
                [dict(zip(result.column_names, row)) for row in result.rows],
                f, default=str)
    elif fmt == 'jsonl':
        with open(path, 'w', encoding='utf-8') as f:
            for row in result.rows:
                f.write(json.dumps(dict(zip(result.column_names, row)), default=str))
                f.write('\n')
    else:
        raise ValueError(
            f"Unsupported format '{fmt}'. Use one of: {', '.join(_SUPPORTED_OUTPUT_FORMATS)}.")

# Get database client instance
db_client = get_db_client()
# Get database summary manager instance
db_summary_manager = get_db_summary_manager(db_client)
table_management_tools = TableManagementTools(db_client)
query_profile_analytics_tools = QueryProfileAnalyticsTools(db_client)
# Description suffix for tools, if default db is set
description_suffix = f". Global default db is `{db_client.default_database}`; use set_session_db to override per session" \
    if db_client.default_database else ". Use set_session_db to set a per-session default database"

# Directory where interactive HTML charts are written by query_and_plotly_chart
# (format="html"). Defaults to the system temp dir.
CHART_OUTPUT_DIR = os.environ.get("STARROCKS_CHART_OUTPUT_DIR", tempfile.gettempdir())

# How plotly.js is included in HTML charts written by query_and_plotly_chart.
# 'cdn' (default) keeps files small but needs network at view time; 'inline'/'true'
# embeds plotly.js for fully offline use; 'directory' / 'false' also accepted (see
# plotly write_html docs).
def _resolve_include_plotlyjs(value):
    v = str(value).strip().lower()
    if v in ('inline', 'true', '1', 'yes'):
        return True
    if v in ('false', '0', 'no', 'none'):
        return False
    return v  # 'cdn', 'directory', or a path/URL passed straight to plotly

CHART_INCLUDE_PLOTLYJS = _resolve_include_plotlyjs(
    os.environ.get("STARROCKS_CHART_INCLUDE_PLOTLYJS", "cdn")
)

# Default output format for query_and_plotly_chart when the caller does not
# pass `format`. One of: json | png | jpeg | html. Defaults to 'jpeg' (an
# inline image; no file is written). Set to 'html' to always write an
# interactive chart to STARROCKS_CHART_OUTPUT_DIR (plus an inline PNG preview).
_SUPPORTED_CHART_FORMATS = ('json', 'png', 'jpeg', 'jpg', 'html')

def _resolve_chart_default_format(value):
    v = str(value).strip().lower()
    if v not in _SUPPORTED_CHART_FORMATS:
        logger.warning(
            f"Ignoring invalid STARROCKS_CHART_DEFAULT_FORMAT={value!r}; "
            f"falling back to 'jpeg'. Valid values: {', '.join(_SUPPORTED_CHART_FORMATS)}."
        )
        return 'jpeg'
    return 'jpeg' if v == 'jpg' else v

CHART_DEFAULT_FORMAT = _resolve_chart_default_format(
    os.environ.get("STARROCKS_CHART_DEFAULT_FORMAT", "jpeg")
)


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

@mcp.tool(description="Execute a SELECT query or commands that return a ResultSet. Set output_file to write the full result to disk instead of returning it inline (useful for large results)." + description_suffix)
def read_query(query: Annotated[str, Field(description="SQL query to execute")],
               db: Annotated[str|None, Field(description="database")] = None,
               output_file: Annotated[str|None, Field(
                   description="If set, write the full result to this file and return only a summary + small preview inline. Relative paths resolve against STARROCKS_MCP_OUTPUT_DIR (default: ~/.mcp-server-starrocks/output/) and must stay inside it. Absolute paths (and ~) are used as-is, unless the server sets STARROCKS_MCP_OUTPUT_DIR_ONLY. Format is inferred from the file extension (.csv, .tsv, .json, .jsonl, .ndjson) unless output_format is given. NOTE: the file is written on the server's filesystem, which may not be the client machine in remote/http deployments."
               )] = None,
               output_format: Annotated[str|None, Field(
                   description="Override file format: csv|tsv|json|jsonl. If omitted, inferred from output_file extension; defaults to csv."
               )] = None,
               ctx: Context = None) -> ToolResult:
    if output_file:
        # Before the query, so that a rejected path does not cost a query run.
        try:
            _resolve_output_path(output_file)
        except ValueError as e:
            logger.warning(f"Rejected output_file: {e}")
            return ToolResult(
                content=[TextContent(type='text', text=f'Error: {e}. The query was not run.')],
                structured_content={'success': False, 'error_message': str(e)},
            )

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
            # Check again: a symlink may have appeared while the query ran.
            resolved = _resolve_output_path(output_file)
            os.makedirs(os.path.dirname(resolved), exist_ok=True)
            fmt = _infer_output_format(resolved, output_format)
            _write_result_to_file(result, resolved, fmt)
        except Exception as e:
            logger.exception(f"Failed to write result to {output_file}")
            return ToolResult(
                content=[TextContent(type='text',
                                     text=f"Error writing result to file: {e}\n\nResult preview:\n{result.to_string(limit=2000)}")],
                structured_content=result.to_dict(),
            )

        size = os.path.getsize(resolved)
        warn = ""
        if _transport_mode != 'stdio':
            warn = (f"\nNOTE: MCP server transport is '{_transport_mode}'. "
                    f"This file is written on the server's filesystem. "
                    f"If the server is running on a remote machine, retrieve it from there.")
        preview = result.to_string(limit=2000)
        text = (f"Wrote {rows_n} rows to {resolved} ({size} bytes, format={fmt}).{warn}\n"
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

def validate_plotly_expr(expr: str):
    """
    Validates a string to ensure it represents a single call to a method
    of the 'px' object, without containing other statements or imports,
    and ensures its arguments do not contain nested function calls.

    Args:
        expr: The string expression to validate.

    Raises:
        ValueError: If the expression does not meet the security criteria.
        SyntaxError: If the expression is not valid Python syntax.
    """
    # 1. Check for valid Python syntax
    try:
        tree = ast.parse(expr)
    except SyntaxError as e:
        raise SyntaxError(f"Invalid Python syntax in expression: {e}") from e

    # 2. Check that the tree contains exactly one top-level node (statement/expression)
    if len(tree.body) != 1:
        raise ValueError("Expression must be a single statement or expression.")

    node = tree.body[0]

    # 3. Check that the single node is an expression
    if not isinstance(node, ast.Expr):
        raise ValueError(
            "Expression must be a single expression, not a statement (like assignment, function definition, import, etc.).")

    # 4. Get the actual value of the expression and check it's a function call
    expr_value = node.value
    if not isinstance(expr_value, ast.Call):
        raise ValueError("Expression must be a function call.")

    # 5. Check that the function being called is an attribute lookup (like px.scatter)
    if not isinstance(expr_value.func, ast.Attribute):
        raise ValueError("Function call must be on an object attribute (e.g., px.scatter).")

    # 6. Check that the attribute is being accessed on a simple variable name
    if not isinstance(expr_value.func.value, ast.Name):
        raise ValueError("Function call must be on a simple variable name (e.g., px.scatter, not obj.px.scatter).")

    # 7. Check that the simple variable name is 'px'
    if expr_value.func.value.id != 'px':
        raise ValueError("Function call must be on the 'px' object.")

    # Check positional arguments
    for i, arg_node in enumerate(expr_value.args):
        for sub_node in ast.walk(arg_node):
            if isinstance(sub_node, ast.Call):
                raise ValueError(f"Positional argument at index {i} contains a disallowed nested function call.")
    # Check keyword arguments
    for kw in expr_value.keywords:
        for sub_node in ast.walk(kw.value):
            if isinstance(sub_node, ast.Call):
                keyword_name = kw.arg if kw.arg else '<unknown>'
                raise ValueError(f"Keyword argument '{keyword_name}' contains a disallowed nested function call.")


def one_line_summary(text: str, limit:int=100) -> str:
    """Generate a one-line summary of the given text, truncated to the specified limit."""
    single_line = ' '.join(text.split())
    if len(single_line) > limit:
        return single_line[:limit-3] + '...'
    return single_line


@mcp.tool(description="using sql `query` to extract data from database, then using python `plotly_expr` to generate a chart for UI to display" + description_suffix)
def query_and_plotly_chart(
        query: Annotated[str, Field(description="SQL query to execute")],
        plotly_expr: Annotated[
            str, Field(description="a one function call expression, with 2 vars binded: `px` as `import plotly.express as px`, and `df` as dataframe generated by query `plotly_expr` example: `px.scatter(df, x=\"sepal_width\", y=\"sepal_length\", color=\"species\", marginal_y=\"violin\", marginal_x=\"box\", trendline=\"ols\", template=\"simple_white\")`")],
        format: Annotated[str, Field(description="chart output format: json | png | jpeg | html. 'html' writes an interactive Plotly file to disk and returns its path plus a PNG preview. Defaults to the STARROCKS_CHART_DEFAULT_FORMAT env var, or 'jpeg' if unset.")] = CHART_DEFAULT_FORMAT,
        db: Annotated[str|None, Field(description="database")] = None,
        ctx: Context = None,
) -> ToolResult:
    """
    Executes an SQL query, creates a Pandas DataFrame, generates a Plotly chart
    using the provided expression, and returns the chart as image content
    along with optional text.

    Args:
        query: The SQL query string to execute.
        plotly_expr: A Python string expression using 'px' (plotly.express)
                     and 'df' (the DataFrame from the query) to generate a figure.
                     Example: "px.scatter(df, x='col1', y='col2')"
        format: chat output format, json|png|jpeg, default is jpeg
        db: Optional database name to execute the query in.

    Returns:
        A list containing types.TextContent and types.ImageContent,
        or just types.TextContent in case of an error or no data.
    """
    try:
        logger.info(f'query_and_plotly_chart query:{one_line_summary(query)}, plotly:{one_line_summary(plotly_expr)} format:{format}, db:{db}')
        result = db_client.execute(query, db=db, return_format="pandas", session_id=_safe_session_id(ctx))
        errmsg = None
        if not result.success:
            errmsg = result.error_message
        elif result.pandas is None:
            errmsg = 'Query did not return data suitable for plotting.'
        else:
            df = result.pandas
            if df.empty:
                errmsg = 'Query returned no data to plot.'
        if errmsg:
            logger.warning(f"Query or data issue: {errmsg}")
            return ToolResult(
                content=[TextContent(type='text', text=f'Error: {errmsg}')],
                structured_content={'success': False, 'error_message': errmsg},
            )
        # Validate and evaluate the plotly expression using px and df
        local_vars = {'df': df}
        validate_plotly_expr(plotly_expr)
        fig : plotly.graph_objs.Figure = eval(plotly_expr, {"px": px}, local_vars)
        if format == 'json':
            # return json representation of the figure for front-end rendering
            plot_json = json.loads(fig.to_json())
            structured_content = result.to_dict()
            structured_content['data'] = plot_json['data']
            structured_content['layout'] = plot_json['layout']
            summary = result.to_string()
            return ToolResult(
                content=[
                    TextContent(type='text', text=f'{summary}\nChart Generated for UI rendering'),
                ],
                structured_content=structured_content,
            )
        elif format == 'html':
            # Write a self-contained interactive chart to disk and return its path.
            # How plotly.js is bundled is controlled by STARROCKS_CHART_INCLUDE_PLOTLYJS.
            os.makedirs(CHART_OUTPUT_DIR, exist_ok=True)
            fname = f"starrocks_chart_{int(time.time() * 1000)}.html"
            fpath = os.path.join(CHART_OUTPUT_DIR, fname)
            fig.write_html(fpath, include_plotlyjs=CHART_INCLUDE_PLOTLYJS, full_html=True)

            content = [
                TextContent(
                    type='text',
                    text=(
                        f'dataframe data:\n{df}\n\n'
                        f'Interactive chart written to: {fpath}\n'
                        f'Open it in a browser for hover/zoom/pan: file://{fpath}'
                    ),
                ),
            ]
            structured_content = result.to_dict()
            structured_content['html_path'] = fpath

            # Also attach a static PNG preview so a chart shows inline in chat
            # immediately. Requires kaleido; skipped gracefully if unavailable.
            try:
                img_bytes = fig.to_image(format='png', width=960, height=720)
                content.append(Image(data=img_bytes, format='png').to_image_content())
            except Exception as preview_err:
                logger.warning(f'PNG preview skipped: {preview_err}')

            return ToolResult(content=content, structured_content=structured_content)
        else:
            if not hasattr(fig, 'to_image'):
                raise ToolError(f"The evaluated expression did not return a Plotly figure object. Result type: {type(fig)}")
            if format == 'jpg':
                format = 'jpeg'
            img_bytes = fig.to_image(format=format, width=960, height=720)
            structured_content = result.to_dict()
            return ToolResult(
                content=[
                   TextContent(type='text', text=f'dataframe data:\n{df}\nChart generated but for UI only'),
                   Image(data=img_bytes, format=format).to_image_content()
                ],
                structured_content=structured_content
            )
    except Exception as err:
        return ToolResult(
            content=[TextContent(type='text', text=f'Error: {err}')],
            structured_content={'success': False, 'error_message': str(err)},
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
