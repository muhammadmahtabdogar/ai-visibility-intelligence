"""Application-level errors and consistent API error responses."""

from __future__ import annotations

from flask import Flask, jsonify


class AppError(Exception):
    """Base application error with HTTP status."""

    status_code = 400
    error_code = "app_error"

    def __init__(self, message: str, *, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class NotFoundError(AppError):
    status_code = 404
    error_code = "not_found"


class ValidationError(AppError):
    status_code = 422
    error_code = "validation_error"


class AgentOutputError(AppError):
    status_code = 502
    error_code = "agent_output_error"


class ExternalAPIError(AppError):
    status_code = 502
    error_code = "external_api_error"


def error_response(message: str, *, status: int = 400, code: str = "error", details: dict | None = None):
    body = {"error": {"code": code, "message": message}}
    if details:
        body["error"]["details"] = details
    return jsonify(body), status


def register_error_handlers(app: Flask) -> None:
    @app.errorhandler(AppError)
    def handle_app_error(exc: AppError):
        return error_response(
            exc.message,
            status=exc.status_code,
            code=exc.error_code,
            details=exc.details or None,
        )

    @app.errorhandler(404)
    def handle_404(_exc):
        return error_response("Resource not found", status=404, code="not_found")

    @app.errorhandler(405)
    def handle_405(_exc):
        return error_response("Method not allowed", status=405, code="method_not_allowed")

    @app.errorhandler(429)
    def handle_429(_exc):
        return error_response("Rate limit exceeded", status=429, code="rate_limit_exceeded")

    @app.errorhandler(500)
    def handle_500(_exc):
        return error_response("Internal server error", status=500, code="internal_error")
