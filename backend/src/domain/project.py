"""Assemble reference, calibration, and pending steps for a worker run."""

from .allocation import allocate_lots, apply_allocation
from .calibration import calibrate
from .novelty import fit_models
from .fixtures import demo_rows
from .records import normalize_rows
from .reports import build_report, queue
from .settings import SPEC, parse_options

__all__ = ['SPEC', 'analyze', 'demo_rows', 'normalize_rows']


def analyze(rows, settings, allocation=None, locks=None, lease=None):
    nu, quantile = parse_options(settings)
    validated = normalize_rows(rows)

    active_allocation = lease if lease is not None else allocation
    if active_allocation is None:
        active_allocation = allocate_lots(rows=validated, locked=locks)
    allocated_rows = apply_allocation(validated, active_allocation)

    reference_rows = [row for row in allocated_rows if row['partition'] == 'reference']
    calibration_rows = [row for row in allocated_rows if row['partition'] == 'calibration']
    pending_rows = [row for row in allocated_rows if row['partition'] == 'pending']
    has_pending = bool(pending_rows)

    try:
        models = fit_models(reference_rows, nu)
    except ValueError:
        if not has_pending:
            raise
        # Missing reference coverage is routed to manual by queue() below.
        models = {}

    try:
        thresholds, diagnostic = calibrate(calibration_rows, models, quantile)
    except ValueError:
        if not has_pending:
            raise
        thresholds, diagnostic = {}, []

    items = queue(pending_rows, models, thresholds)
    return build_report(items, diagnostic, models, thresholds, quantile,
                        allocation=active_allocation)


def __getattr__(name):
    if name.startswith('__'):
        raise AttributeError(name)
    from . import allocation

    return getattr(allocation, name)
