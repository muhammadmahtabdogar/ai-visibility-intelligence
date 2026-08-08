"""Query-level API endpoints."""

from __future__ import annotations

from flask import Blueprint, jsonify

from app.services.pipeline import PipelineOrchestrator

queries_bp = Blueprint("queries", __name__)


@queries_bp.post("/queries/<query_uuid>/recheck")
def recheck_query(query_uuid: str):
    result = PipelineOrchestrator().recheck_query(query_uuid)
    return jsonify({"query": result, "status": "updated"}), 200
