from fastapi import APIRouter, Body

from src.controllers.dependencies import Actor, Db, Writer
from src.domain.records import normalize_rows
from src.services import allocation as service
from src.services.catalog import get_dataset
from src.utils.csv_files import read_rows
from src.domain.settings import SPEC

router = APIRouter()


def _rows_from_payload(session, payload):
    data = dict(payload or {})
    if data.get('dataset_id') is not None:
        dataset = get_dataset(session, int(data['dataset_id']))
        return dataset.rows
    if data.get('csv') is not None:
        return normalize_rows(read_rows(str(data['csv']), SPEC['columns']))
    for key in ('rows', 'records', 'late_rows', 'late_records'):
        if data.get(key) is not None:
            value = data[key]
            if isinstance(value, dict):
                return value
            return list(value)
    return None


def _lot_inputs(payload):
    data = dict(payload or {})
    lots = data.get('lot_definitions') or data.get('lot_profiles')
    if lots is None:
        candidate = data.get('lots') or data.get('batches')
        if isinstance(candidate, list) and candidate and isinstance(candidate[0], dict):
            lots = candidate
        elif isinstance(candidate, dict):
            lots = candidate
    explicit = data.get('used_lots') or data.get('lot_ids') or data.get('bench_lots')
    if explicit is None:
        candidate = data.get('lots')
        if isinstance(candidate, list) and all(not isinstance(x, dict) for x in candidate):
            explicit = candidate
    return lots, explicit


def _scope(payload):
    return str((payload or {}).get('scope') or (payload or {}).get('scope_key') or 'default')


@router.get('')
def get_allocation(session: Db, actor: Actor, scope: str = 'default'):
    return service.get_allocation(session, scope)


@router.post('/rearrange', status_code=200)
def rearrange(session: Db, actor: Writer, payload: dict | None = Body(default=None)):
    payload = payload or {}
    rows = _rows_from_payload(session, payload)
    lots, _explicit = _lot_inputs(payload)
    return service.rearrange(session, rows, lots=lots, scope=_scope(payload), actor_id=actor.id)


@router.post('/late-records', status_code=200)
def late_records(session: Db, actor: Writer, payload: dict | None = Body(default=None)):
    payload = payload or {}
    rows = _rows_from_payload(session, payload)
    lots, _explicit = _lot_inputs(payload)
    return service.add_late_records(session, rows, lots=lots,
                                    scope=_scope(payload), actor_id=actor.id)


@router.post('/screening', status_code=200)
def screening_start(session: Db, actor: Writer, payload: dict | None = Body(default=None)):
    payload = payload or {}
    rows = _rows_from_payload(session, payload)
    lots, explicit = _lot_inputs(payload)
    variant = payload.get('variant') or payload.get('clip_variant')
    return service.begin_screening(session, rows, variant=variant, lots=lots,
                                   explicit_lots=explicit,
                                   scope=_scope(payload), actor_id=actor.id)
