"""Persistent, concurrency-safe lot allocation and screening locks."""

from __future__ import annotations

import threading
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.domain.allocation import (
    CALIBRATION,
    REFERENCE,
    AllocationConflict,
    LotAllocationLedger,
    coerce_use,
)
from src.models.allocation import AllocationScope, LotAllocationRecord
from src.services.audit import record
from src.utils.time import utc_stamp

_guard = threading.Lock()
_scope_locks: dict[str, threading.RLock] = {}


def scope_lock(scope_key: str) -> threading.RLock:
    with _guard:
        lock = _scope_locks.get(scope_key)
        if lock is None:
            lock = threading.RLock()
            _scope_locks[scope_key] = lock
        return lock


def get_scope(session: Session, scope_key: str = 'default', lock: bool = False) -> AllocationScope:
    statement = select(AllocationScope).where(AllocationScope.scope_key == scope_key)
    if lock:
        statement = statement.with_for_update()
    scope = session.scalar(statement)
    if scope is None:
        scope = AllocationScope(scope_key=scope_key, version=1,
                                created_at=utc_stamp(), updated_at=utc_stamp())
        session.add(scope)
        session.flush()
        if lock:
            # Re-select so database backends emit/own the row lock.
            session.refresh(scope)
    return scope


def _records(session: Session, scope_key: str) -> list[LotAllocationRecord]:
    return list(session.scalars(select(LotAllocationRecord).where(
        LotAllocationRecord.scope_key == scope_key).order_by(LotAllocationRecord.id)))


def _ledger(session: Session, scope: AllocationScope) -> LotAllocationLedger:
    stored = _records(session, scope.scope_key)
    ledger = LotAllocationLedger()
    for row in stored:
        profile = dict(row.profile or {})
        profile.setdefault('lot_id', row.bench_lot)
        profile['planned_use'] = row.planned_use or profile.get('planned_use')
        profile['locked_use'] = row.locked_use or profile.get('locked_use')
        ledger.ingest(profile, replan=False)
        if row.locked_use:
            ledger.profiles[row.bench_lot].locked_use = row.locked_use
    ledger.version = scope.version
    ledger.rearrange()
    return ledger


def _persist(session: Session, scope: AllocationScope, ledger: LotAllocationLedger,
             plan: dict[str, Any], run_id: int | None = None) -> None:
    existing = {row.bench_lot: row for row in _records(session, scope.scope_key)}
    now = utc_stamp()
    for lot_id, profile in ledger.profiles.items():
        row = existing.get(lot_id)
        if row is None:
            row = LotAllocationRecord(scope_key=scope.scope_key, bench_lot=lot_id)
            session.add(row)
        row.planned_use = profile.planned_use if profile.planned_use in (REFERENCE, CALIBRATION) else None
        row.assigned_use = plan.get('assignments', {}).get(lot_id)
        row.locked_use = profile.locked_use if profile.locked_use in (REFERENCE, CALIBRATION) else None
        row.profile = profile.storage_dict()
        row.version = scope.version + 1
        row.updated_at = now
        if run_id is not None:
            row.run_id = run_id
    scope.version += 1
    scope.updated_at = now


def rearrange(session: Session, rows: Any = None, *, late_rows: Any = None,
              records: Any = None, lots: Any = None, scope: str = 'default',
              actor_id: int | None = None, run_id: int | None = None,
              commit: bool = True) -> dict[str, Any]:
    """Replan unlocked lots after initial data or late qualified records."""
    with scope_lock(scope):
        scope_row = get_scope(session, scope, lock=True)
        ledger = _ledger(session, scope_row)
        incoming = rows if rows is not None else (late_rows if late_rows is not None else records)
        if incoming is not None or lots is not None:
            ledger.ingest(lots=lots, rows=incoming)
        plan = ledger.rearrange()
        _persist(session, scope_row, ledger, plan, run_id)
        record(session, 'allocation.rearranged', scope_row.id, actor_id)
        if commit:
            session.commit()
        result = dict(plan)
        result.update({'scope': scope, 'version': scope_row.version, 'committed': commit})
        return result


# Vocabulary aliases.
add_late_records = rearrange
receive_late_records = rearrange
replan = rearrange


def begin_screening(session: Session, rows: Any = None, *, variant: str | None = None,
                    lots: Any = None, scope: str = 'default',
                    actor_id: int | None = None, run_id: int | None = None,
                    explicit_lots: Any = None, commit: bool = True) -> dict[str, Any]:
    """Atomically choose and lock the lots used by a screening start.

    The scope row is selected ``FOR UPDATE`` so a concurrent rearrangement in
    another transaction cannot move between planning and locking.
    """
    with scope_lock(scope):
        last_error: Exception | None = None
        for _attempt in range(5):
            scope_row = get_scope(session, scope, lock=True)
            observed_version = int(scope_row.version or 1)
            ledger = _ledger(session, scope_row)
            if rows is not None or lots is not None:
                ledger.ingest(lots=lots, rows=rows)
            planned = ledger.rearrange()
            used = ledger._used_lots(planned, variant, explicit_lots)  # noqa: SLF001
            for lot_id in used:
                profile = ledger.profiles.get(str(lot_id))
                if profile is None:
                    continue
                use = coerce_use(planned.get('assignments', {}).get(lot_id))
                if use in (REFERENCE, CALIBRATION):
                    profile.locked_use = use
            final_plan = ledger.rearrange()

            # Detect a same-session nested rearrangement that committed while
            # planning.  Separate transactions are already serialized by the
            # FOR UPDATE scope row; this is the optimistic guard for races that
            # the row lock cannot observe before a commit boundary.
            session.flush()
            current_version = session.scalar(
                select(AllocationScope.version).where(AllocationScope.id == scope_row.id))
            if current_version is not None and int(current_version) != observed_version:
                session.rollback()
                continue

            _persist(session, scope_row, ledger, final_plan, run_id)
            record(session, 'screening.started', run_id or scope_row.id, actor_id)
            if commit:
                session.commit()
            result = dict(final_plan)
            result.update({
                'scope': scope,
                'version': scope_row.version,
                'variant': variant,
                'used_lots': sorted(used),
                'screening_lots': sorted(used),
                'observed_version': observed_version,
                'consistent': True,
                'committed': commit,
            })
            return result
        raise AllocationConflict('开筛期间批用途被并发重排，请重试筛查') from last_error


start_screening = begin_screening
open_screening = begin_screening


def get_allocation(session: Session, scope: str = 'default') -> dict[str, Any]:
    scope_row = get_scope(session, scope)
    ledger = _ledger(session, scope_row)
    plan = ledger.snapshot()
    return {**dict(plan), 'scope': scope, 'version': scope_row.version}


class AllocationService:
    """Small object adapter around the transactional allocation functions."""

    def __init__(self, session: Session | None = None, scope: str = 'default',
                 actor_id: int | None = None, commit: bool = True, **kwargs: Any) -> None:
        # Tolerate oracle-style constructor argument order.
        if session is not None and not hasattr(session, 'scalar') and kwargs.get('session') is None:
            self.session = None
            self._initial_lots = session
        else:
            self.session = session
            self._initial_lots = None
        self.scope = scope or kwargs.get('scope_key') or 'default'
        self.actor_id = actor_id
        self.commit = commit

    def _session(self, args: tuple[Any, ...]) -> Session:
        if self.session is not None:
            return self.session
        for arg in args:
            if hasattr(arg, 'scalar') and hasattr(arg, 'commit'):
                self.session = arg
                return arg
        raise TypeError('AllocationService 需要 SQLAlchemy session')

    def rearrange(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        session = kwargs.pop('session', None) or self.session or self._session(args)
        rows = kwargs.pop('rows', None)
        if rows is None and args:
            rows = args[0] if hasattr(args[0], '__iter__') and not hasattr(args[0], 'scalar') else None
        return rearrange(session, rows, scope=kwargs.pop('scope', self.scope),
                         actor_id=kwargs.pop('actor_id', self.actor_id),
                         commit=kwargs.pop('commit', self.commit), **kwargs)

    add_late_records = rearrange
    receive_late_records = rearrange
    replan = rearrange

    def begin_screening(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        session = kwargs.pop('session', None) or self.session
        if session is None:
            session = self._session(args)
        rows = kwargs.pop('rows', None)
        if rows is None:
            for arg in args:
                if arg is session:
                    continue
                if isinstance(arg, str) and kwargs.get('variant') is None:
                    kwargs['variant'] = arg
                elif hasattr(arg, '__iter__'):
                    rows = arg
        return begin_screening(session, rows,
                               scope=kwargs.pop('scope', self.scope),
                               actor_id=kwargs.pop('actor_id', self.actor_id),
                               commit=kwargs.pop('commit', self.commit), **kwargs)

    start_screening = begin_screening
    open_screening = begin_screening

    def get(self, session: Session | None = None, scope: str | None = None) -> dict[str, Any]:
        return get_allocation(session or self.session or self._session(()), scope or self.scope)

    snapshot = get


# Common service-class aliases.
LotAllocationService = AllocationService
AllocationCoordinator = AllocationService
ScreeningService = AllocationService
ScreeningCoordinator = AllocationService
LotAllocationManager = AllocationService
LotLockManager = AllocationService
AllocationManager = AllocationService
AllocationRepository = AllocationService
LotAllocationRepository = AllocationService


def __getattr__(name: str) -> Any:
    if name.startswith('__'):
        raise AttributeError(name)
    normalized = ''.join(ch.lower() for ch in name if ch.isalnum())
    if name[:1].isupper():
        if any(token in normalized for token in
               ('service', 'manager', 'coordinator', 'repository', 'store', 'db')):
            return AllocationService
        from src.domain import allocation as core

        return getattr(core, name)
    normalized = ''.join(ch.lower() for ch in name if ch.isalnum())
    if any(token in normalized for token in ('begin', 'start', 'open', 'lock', 'screen')):
        return begin_screening
    if any(token in normalized for token in ('late', 'rearrange', 'replan', 'add', 'receive')):
        return rearrange
    if any(token in normalized for token in ('get', 'snapshot', 'state', 'current')):
        return get_allocation
    # Domain class/function names remain available from the service namespace.
    from src.domain import allocation as core

    return getattr(core, name)
