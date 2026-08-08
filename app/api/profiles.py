"""Business profile and pipeline API endpoints."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request
from pydantic import ValidationError as PydanticValidationError

from app.extensions import db, limiter
from app.models import BusinessProfile, ContentRecommendation, DiscoveredQuery, PipelineRun
from app.schemas import ProfileCreateSchema
from app.services.pipeline import PipelineOrchestrator
from app.utils.errors import NotFoundError, ValidationError

profiles_bp = Blueprint("profiles", __name__)


@profiles_bp.post("/profiles")
def create_profile():
    payload = request.get_json(silent=True)
    if not payload:
        raise ValidationError("Request body must be JSON")

    try:
        data = ProfileCreateSchema.model_validate(payload)
    except PydanticValidationError as exc:
        raise ValidationError("Invalid profile payload", details=exc.errors()) from exc

    profile = BusinessProfile(
        name=data.name,
        domain=data.domain,
        industry=data.industry,
        description=data.description,
        competitors=data.competitors,
        status="created",
    )
    db.session.add(profile)
    db.session.commit()

    return jsonify(profile.to_dict()), 201


@profiles_bp.get("/profiles/<profile_uuid>")
def get_profile(profile_uuid: str):
    profile = BusinessProfile.query.filter_by(uuid=profile_uuid).first()
    if not profile:
        raise NotFoundError(f"Profile {profile_uuid} not found")
    return jsonify(profile.to_dict(include_stats=True)), 200


@profiles_bp.post("/profiles/<profile_uuid>/run")
@limiter.limit(lambda: current_app.config["PIPELINE_RATELIMIT"])
def run_pipeline(profile_uuid: str):
    result = PipelineOrchestrator().run(profile_uuid)
    return jsonify(result), 200


@profiles_bp.get("/profiles/<profile_uuid>/runs/<run_uuid>")
def get_pipeline_run(profile_uuid: str, run_uuid: str):
    """Bonus: poll a pipeline run by UUID (useful if you later go async)."""
    run = PipelineRun.query.filter_by(uuid=run_uuid, profile_uuid=profile_uuid).first()
    if not run:
        raise NotFoundError(f"Pipeline run {run_uuid} not found")
    return jsonify(run.to_dict()), 200


@profiles_bp.get("/profiles/<profile_uuid>/queries")
def list_queries(profile_uuid: str):
    profile = BusinessProfile.query.filter_by(uuid=profile_uuid).first()
    if not profile:
        raise NotFoundError(f"Profile {profile_uuid} not found")

    min_score = request.args.get("min_score", type=float)
    status = request.args.get("status")
    page = request.args.get("page", default=1, type=int) or 1
    per_page = request.args.get("per_page", default=20, type=int) or 20
    page = max(page, 1)
    per_page = min(max(per_page, 1), 100)

    query = DiscoveredQuery.query.filter_by(profile_uuid=profile_uuid)
    if min_score is not None:
        query = query.filter(DiscoveredQuery.opportunity_score >= min_score)
    if status:
        if status not in {"visible", "not_visible", "unknown"}:
            raise ValidationError("status must be visible|not_visible|unknown")
        query = query.filter(DiscoveredQuery.visibility_status == status)

    query = query.order_by(
        DiscoveredQuery.opportunity_score.is_(None),
        DiscoveredQuery.opportunity_score.desc(),
    )
    pagination = query.paginate(page=page, per_page=per_page, error_out=False)

    return jsonify(
        {
            "profile_uuid": profile_uuid,
            "page": page,
            "per_page": per_page,
            "total": pagination.total,
            "pages": pagination.pages,
            "queries": [q.to_dict() for q in pagination.items],
        }
    ), 200


@profiles_bp.get("/profiles/<profile_uuid>/recommendations")
def list_recommendations(profile_uuid: str):
    profile = BusinessProfile.query.filter_by(uuid=profile_uuid).first()
    if not profile:
        raise NotFoundError(f"Profile {profile_uuid} not found")

    rows = (
        ContentRecommendation.query.filter_by(profile_uuid=profile_uuid)
        .order_by(ContentRecommendation.created_at.desc())
        .all()
    )
    return jsonify(
        {
            "profile_uuid": profile_uuid,
            "total": len(rows),
            "recommendations": [r.to_dict() for r in rows],
        }
    ), 200
