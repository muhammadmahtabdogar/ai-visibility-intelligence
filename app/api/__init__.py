"""API blueprint registration."""

from flask import Blueprint

from app.api.profiles import profiles_bp
from app.api.queries import queries_bp

api_bp = Blueprint("api", __name__)
api_bp.register_blueprint(profiles_bp)
api_bp.register_blueprint(queries_bp)
