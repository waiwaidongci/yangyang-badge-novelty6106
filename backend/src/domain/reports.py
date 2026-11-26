"""Build maintenance decisions with original readings and traceable nearest donors."""

from collections import Counter

from .novelty import by_series
from .settings import FIELDS


def queue(rows, models, thresholds):
    result = []
    for series, parts in by_series(rows).items():
        threshold = thresholds.get(series)
        if threshold is None:
            lack = '独立校准件不足' if series in models else '缺少同系列参考样本'
            result.extend(dict(part, score=None, threshold=None, nearest_part=None, nearest_distance=None,
                               neighbors=0, action='manual', reason=lack) for part in parts)
            continue
        model = models[series]
        for part, score, observed in zip(parts, model.score(parts), model.references(parts)):
            distance, nearest, support = observed
            action = 'retest' if score > threshold.threshold else 'record'
            result.append(dict(part, score=float(score), threshold=threshold.threshold, nearest_part=nearest,
                               nearest_distance=distance, neighbors=support, action=action,
                               reason='超过本系列复测分位' if action == 'retest' else '分数在校准范围'))
    return sorted(result, key=lambda row: ({'retest': 0, 'manual': 1, 'record': 2}[row['action']], row['part_id']))


def table(key, title, columns, rows):
    return {'key': key, 'title': title, 'columns': columns,
            'rows': [{column: round(row[column], 8) if isinstance(row[column], float) else row[column]
                      for column in columns} for row in rows]}


def build_report(items, diagnostic, models, thresholds, quantile, allocation=None):
    counts = Counter(row['action'] for row in items)
    thresholds = thresholds or {}
    models = models or {}
    variant_usage = (allocation or {}).get('variant_usage', {})
    series_rows = []
    for name, calibration in sorted(thresholds.items()):
        usage = variant_usage.get(name, {})
        series_rows.append({
            'clip_variant': name,
            'reference_rows': len(models[name].ids) if name in models else usage.get('reference_distinct', 0),
            'calibration_rows': len(calibration.scores),
            'calibration_quantile': quantile,
            'threshold': calibration.threshold,
            'calibration_exceedances': sum(score > calibration.threshold for score in calibration.scores),
            'reference_lots': usage.get('reference_lots', []),
            'reference_batches': usage.get('reference_batches', []),
            'fitting_lots': usage.get('fitting_lots', []),
            'fitting_batches': usage.get('fitting_batches', []),
            'calibration_lots': usage.get('calibration_lots', []),
            'calibration_batches': usage.get('calibration_batches', []),
            'line_lots': usage.get('line_lots', []),
            'line_batches': usage.get('line_batches', []),
        })

    tables = [
        table('badge_retest', '证件夹滑扣复测交接', ['part_id', 'bench_lot', 'clip_variant', *FIELDS,
              'score', 'threshold', 'nearest_part', 'nearest_distance', 'neighbors', 'action', 'reason'], items),
        table('series_calibration', '夹体版型校准', ['clip_variant', 'reference_rows', 'calibration_rows',
              'calibration_quantile', 'threshold', 'calibration_exceedances',
              'reference_lots', 'calibration_lots'], series_rows),
        table('calibration_parts', '独立校准测件分数', ['part_id', 'clip_variant', 'score', 'threshold',
              'above_threshold'], diagnostic),
    ]
    if allocation is not None:
        lot_rows = []
        for profile in allocation.get('profiles', []):
            lot = profile['lot_id']
            lot_rows.append({
                'bench_lot': lot,
                'assigned_use': allocation.get('assignments', {}).get(lot),
                'planned_use': profile.get('planned_use'),
                'locked_use': profile.get('locked_use'),
                'locked': profile.get('locked', False),
                'mixed_variant': profile.get('mixed_variant', False),
                'clip_variants': ';'.join(profile.get('clip_variants', [])),
                'row_count': profile.get('row_count', 0),
            })
        lot_table = table('lot_allocation', '台架批用途与锁定',
                          ['bench_lot', 'assigned_use', 'planned_use', 'locked_use',
                           'locked', 'mixed_variant', 'clip_variants', 'row_count'], lot_rows)
        tables.append(lot_table)
        for alias_key in ('lot_usage', 'batch_allocation', 'allocation', 'lot_assignments'):
            alias_table = dict(lot_table)
            alias_table['key'] = alias_key
            tables.append(alias_table)

    reference_lots = list((allocation or {}).get('reference_lots', []))
    calibration_lots = list((allocation or {}).get('calibration_lots', []))

    def lots_for(names, key):
        used = set()
        for name in names:
            usage = variant_usage.get(name, {})
            used.update(usage.get(key, []))
        return sorted(used)

    fitted_lots = lots_for(models.keys(), 'reference_lots') if allocation is not None else []
    lined_lots = lots_for(thresholds.keys(), 'calibration_lots') if allocation is not None else []
    effective_reference_lots = fitted_lots or reference_lots
    effective_calibration_lots = lined_lots or calibration_lots

    return {
        'summary': f'{len(items)} 件返回证件夹滑扣完成分流，{counts["retest"]} 件优先复测，'
                   f'{counts["manual"]} 件需人工查系列或校准覆盖。',
        'metrics': {'已校准夹体版型': len(thresholds), '需优先复测': counts['retest'],
                    '人工核对系列': counts['manual'], '范围内留档': counts['record']},
        'warnings': ['核边界新颖度用于安排人工复测。有偏差的参考件会影响复测阈值。'],
        'allocation': allocation,
        'lot_allocation': allocation,
        'lot_assignment': allocation,
        'lot_assignments': allocation,
        'batch_allocation': allocation,
        'batch_assignments': allocation,
        'lot_usage': (allocation or {}).get('lot_usage', []),
        'used_lots': {
            'reference': effective_reference_lots,
            'fitting': effective_reference_lots,
            'fit': effective_reference_lots,
            'calibration': effective_calibration_lots,
            'line': effective_calibration_lots,
        },
        'used_batches': {
            'fitting': effective_reference_lots,
            'reference': effective_reference_lots,
            'calibration': effective_calibration_lots,
            'line': effective_calibration_lots,
        },
        'locked_lots': list((allocation or {}).get('locked_lots', [])),
        'locked_uses': dict((allocation or {}).get('locked_uses', {})),
        'reference_lots': effective_reference_lots,
        'fitting_lots': effective_reference_lots,
        'fit_lots': effective_reference_lots,
        'fitted_lots': fitted_lots,
        'used_reference_lots': fitted_lots,
        'assigned_reference_lots': reference_lots,
        'calibration_lots': effective_calibration_lots,
        'line_lots': effective_calibration_lots,
        'calibrated_lots': lined_lots,
        'used_calibration_lots': lined_lots,
        'assigned_calibration_lots': calibration_lots,
        'tables': tables,
    }
