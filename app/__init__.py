"""Flask application factory."""

from __future__ import annotations

from flask import Flask, jsonify

from app.api import api_bp
from app.config import get_config
from app.extensions import db, limiter, migrate
from app.utils.errors import register_error_handlers
from app.utils.logging import configure_logging


def create_app(config_name: str | None = None) -> Flask:
    app = Flask(__name__)
    config = get_config(config_name)
    app.config.from_object(config)

    configure_logging(debug=app.config.get("DEBUG", False))

    db.init_app(app)
    migrate.init_app(app, db)
    limiter.init_app(app)
    limiter._default_limits = [app.config["RATELIMIT_DEFAULT"]]  # noqa: SLF001

    # Import models so Flask-Migrate / metadata sees them
    from app import models  # noqa: F401

    app.register_blueprint(api_bp, url_prefix="/api/v1")
    register_error_handlers(app)

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "service": "ai-visibility-api"}), 200

    return app
