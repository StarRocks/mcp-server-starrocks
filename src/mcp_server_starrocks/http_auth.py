import json
import os
from importlib import import_module

from fastmcp.server.auth import AuthProvider
from fastmcp.utilities.auth import parse_scopes

_AUTH_ENV = "FASTMCP_SERVER_AUTH"
_PROVIDER_PACKAGE = "fastmcp.server.auth.providers."
_PROVIDER_PREFIXES = {
    "auth0.Auth0Provider": "AUTH0",
    "aws.AWSCognitoProvider": "AWS_COGNITO",
    "azure.AzureJWTVerifier": "AZUREJWT",
    "azure.AzureProvider": "AZURE",
    "descope.DescopeProvider": "DESCOPEPROVIDER",
    "discord.DiscordProvider": "DISCORD",
    "github.GitHubProvider": "GITHUB",
    "google.GoogleProvider": "GOOGLE",
    "introspection.IntrospectionTokenVerifier": "INTROSPECTION",
    "jwt.JWTVerifier": "JWT",
    "oci.OCIProvider": "OCI",
    "scalekit.ScalekitProvider": "SCALEKITPROVIDER",
    "supabase.SupabaseProvider": "SUPABASE",
    "workos.AuthKitProvider": "AUTHKITPROVIDER",
    "workos.WorkOSProvider": "WORKOS",
}
_SCOPE_FIELDS = {"required_scopes", "additional_authorize_scopes", "scopes_supported"}
_TEXT_FIELDS = {
    "algorithm",
    "audience",
    "auth_route",
    "authkit_domain",
    "aws_region",
    "base_authority",
    "base_url",
    "client_id",
    "client_secret",
    "config_url",
    "descope_base_url",
    "environment_url",
    "identifier_uri",
    "introspection_url",
    "issuer",
    "issuer_url",
    "jwks_uri",
    "jwt_signing_key",
    "mcp_url",
    "project_id",
    "project_url",
    "public_key",
    "redirect_path",
    "resource_base_url",
    "resource_id",
    "tenant_id",
    "user_pool_id",
}


def _string_list(value: str) -> list[str]:
    items = json.loads(value)
    if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
        raise ValueError("Expected a JSON array of strings")
    return items


def _provider_setting(
    field: str, value: str, *, is_jwt: bool
) -> str | int | list[str] | None:
    if field in _SCOPE_FIELDS:
        scopes = _string_list(value) if value.lstrip().startswith("[") else value
        return parse_scopes(scopes)
    if field == "timeout_seconds":
        return int(value)
    if field == "allowed_client_redirect_uris":
        return _string_list(value)
    if is_jwt and field in {"issuer", "audience"} and value.lstrip().startswith("["):
        return _string_list(value)
    if field in _TEXT_FIELDS:
        return value
    raise ValueError("Unsupported provider setting")


def load_http_auth() -> AuthProvider | None:
    auth_env = {
        name.upper(): value
        for name, value in os.environ.items()
        if name.upper().startswith(f"{_AUTH_ENV}_") or name.upper() == _AUTH_ENV
    }
    provider_path = auth_env.get(_AUTH_ENV)
    if provider_path is None:
        return None

    provider_path = provider_path.strip()
    provider_name = provider_path.removeprefix(_PROVIDER_PACKAGE)
    prefix = _PROVIDER_PREFIXES.get(provider_name)
    if prefix is None or not provider_path.startswith(_PROVIDER_PACKAGE):
        raise ValueError(f"{_AUTH_ENV} must name a supported FastMCP auth provider")

    module_name, _, class_name = provider_path.rpartition(".")
    provider = getattr(import_module(module_name), class_name)
    setting_prefix = f"{_AUTH_ENV}_{prefix}_"
    kwargs = {}
    for name, value in auth_env.items():
        if not name.startswith(setting_prefix):
            continue
        field = name.removeprefix(setting_prefix).lower()
        try:
            kwargs[field] = _provider_setting(
                field, value, is_jwt=provider_name == "jwt.JWTVerifier"
            )
        except ValueError:
            raise ValueError(
                f"Invalid or unsupported FastMCP auth setting {name}"
            ) from None

    return provider(**kwargs)
