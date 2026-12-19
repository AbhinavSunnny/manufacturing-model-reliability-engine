"""Champion/challenger promotion with explicit safeguards.

The champion is the version currently under the "production" alias. A
challenger is promoted only if it passes the absolute validation gates AND is
no worse than the champion on every gate metric (within tolerance) AND is
strictly better on at least one. Rollback re-points "production" to a
known-good version.

Reuses validate_models.validate_metrics (absolute gates) and
register_models.set_model_alias (aliasing). No new dependencies.
"""

from ml.common import VALIDATION_THRESHOLDS
from ml.registry.register_models import set_model_alias
from ml.registry.validate_models import validate_metrics


def should_promote(challenger_metrics, champion_metrics, tolerance=0.0):
    """True if the challenger is safe to promote over the champion.

    With no champion (None/empty), the challenger is eligible. Otherwise it
    must not regress on any gate metric (within `tolerance`) and must
    strictly improve on at least one gate metric.
    """
    if not champion_metrics:
        return True

    improved = False
    for metric in VALIDATION_THRESHOLDS:
        challenger_value = challenger_metrics.get(metric)
        champion_value = champion_metrics.get(metric)
        if challenger_value is None or champion_value is None:
            continue
        if challenger_value < champion_value - tolerance:
            return False
        if challenger_value > champion_value + tolerance:
            improved = True

    return improved


def get_version_metrics(client, model_name, version):
    """Return the gate metrics recorded in a version's source run."""
    model_version = client.get_model_version(
        name=model_name, version=str(version)
    )
    run = client.get_run(model_version.run_id)
    return run.data.metrics


def get_champion_version(client, model_name):
    """Return the production-alias ModelVersion, or None if there is none."""
    try:
        return client.get_model_version_by_alias(model_name, "production")
    except Exception:
        return None


def evaluate_challenger(client, model_name, challenger_version):
    """Validate a challenger against the champion and promote or reject it.

    Returns a decision dict. Promotion requires BOTH the absolute validation
    gates and the champion/challenger comparison to pass.
    """
    challenger_metrics = get_version_metrics(
        client, model_name, challenger_version
    )

    champion = get_champion_version(client, model_name)
    champion_metrics = (
        get_version_metrics(client, model_name, champion.version)
        if champion is not None
        else None
    )

    checks = validate_metrics(challenger_metrics)
    passes_absolute = all(check["passed"] for check in checks.values())

    promote = passes_absolute and should_promote(
        challenger_metrics, champion_metrics
    )

    if promote:
        set_model_alias(client, model_name, challenger_version, "production")

    if promote:
        reason = "promoted"
    elif not passes_absolute:
        reason = "rejected: failed absolute gates"
    else:
        reason = "rejected: not better than champion"

    return {
        "model_name": model_name,
        "challenger_version": str(challenger_version),
        "champion_version": (
            str(champion.version) if champion is not None else None
        ),
        "promoted": promote,
        "reason": reason,
    }


def rollback_production(client, model_name, version):
    """Re-point the production alias to a known-good version (rollback)."""
    set_model_alias(client, model_name, str(version), "production")
