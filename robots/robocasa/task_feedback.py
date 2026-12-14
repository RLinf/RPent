"""Hand-authored native condition probes; public output excludes hidden geometry.

This evaluator intentionally does not infer conditions from Python AST. Registry
entries are manually reviewed against fixed native source. Native success remains
owned by the environment. Reading this endpoint never invokes _check_success.
"""
import json
import math
from pathlib import Path

try:
    import numpy as _np
    BOOL_TYPES=(bool,_np.bool_)
    INTEGER_TYPES=(int,_np.int32,_np.int64)
    NUMBER_TYPES=INTEGER_TYPES+(float,_np.float32,_np.float64)
except ImportError:
    BOOL_TYPES=(bool,);INTEGER_TYPES=(int,);NUMBER_TYPES=(int,float)

REGISTRY_PATH=Path(__file__).with_name('registry.json')
_REGISTRY=None

def registry():
    global _REGISTRY
    if _REGISTRY is None:_REGISTRY=json.loads(REGISTRY_PATH.read_text())['tasks']
    return _REGISTRY

def _namespace(env):
    import numpy as np
    import robocasa.utils.object_utils as OU
    return {'env':env,'np':np,'OU':OU}

def inspect_task(task, env, namespace=None):
    spec=registry().get(task)
    if spec is None:
        raise ValueError(f'No reviewed task conditions registered for {task!r}')
    ns=dict(namespace) if namespace is not None else _namespace(env)
    ns['env']=env
    setup_ok=True
    try:exec(compile(spec.get('setup_source',''),'<manual feedback setup>','exec'),ns,ns)
    except Exception:setup_ok=False
    def conditions(items):
        out=[]
        for item in items:
            ok=None
            if setup_ok:
                try:
                    v=eval(compile(item['expr'],'<manual feedback condition>','eval'),ns,ns)
                    # No truthiness conversion of arrays, tuples, locations or dicts.
                    if type(v) in BOOL_TYPES:ok=bool(v)
                except Exception:pass
            out.append(dict(id=item['id'],text=item['text'],satisfied=ok))
        return out
    checks=conditions(spec['conditions']);diagnostics=conditions(spec.get('diagnostic_conditions',[]))
    counters=[]
    for item in spec.get('counters',[]):
        value=None
        if setup_ok:
            try:
                v=eval(compile(item['expr'],'<manual feedback counter>','eval'),ns,ns)
                if type(v) in NUMBER_TYPES and math.isfinite(float(v)):
                    value=int(v) if type(v) in INTEGER_TYPES else float(v)
            except Exception:pass
        entry=dict(id=item['id'],text=item['text'],value=value)
        if 'threshold' in item:entry['threshold']=item['threshold']
        counters.append(entry)
    return dict(schema='rpent.robocasa.manual_feedback.v1',task=task,conditions=checks,
                diagnostic_conditions=diagnostics,counters=counters,guidance=spec.get('guidance',[]),
                rule_notes=spec.get('condition_notes',''),
                all_required_conditions_met=(None if any(x['satisfied'] is None for x in checks) else all(x['satisfied'] for x in checks)))

def render_feedback(snapshot,native_success=False,previous=None):
    """Called actor-side; no simulation data is available or needed here."""
    task=snapshot['task'];spec=registry()[task]
    def reviewed_items(key):
        reported={c['id']:c for c in snapshot.get(key,[])}
        clean=[]
        for item in spec.get(key,[]):
            v=reported.get(item['id'],{}).get('satisfied')
            if type(v) is not bool:v=None
            clean.append(dict(id=item['id'],text=item['text'],satisfied=v))
        return clean
    checks=reviewed_items('conditions');diagnostics=reviewed_items('diagnostic_conditions')
    reported_counters={c['id']:c for c in snapshot.get('counters',[])}
    counters=[]
    for item in spec.get('counters',[]):
        v=reported_counters.get(item['id'],{}).get('value')
        if type(v) not in (int,float) or not math.isfinite(v):v=None
        c=dict(id=item['id'],text=item['text'],value=v)
        if 'threshold' in item:c['threshold']=item['threshold']
        counters.append(c)
    snapshot=dict(schema='rpent.robocasa.manual_feedback.v1',task=task,conditions=checks,
                  diagnostic_conditions=diagnostics,counters=counters,
                  guidance=spec.get('guidance',[]),rule_notes=spec.get('condition_notes',''))
    result=dict(snapshot);result['native_task_success']=bool(native_success)
    conditions=snapshot['conditions']
    for key,desired in [('satisfied',True),('not_satisfied',False),('unknown',None)]:
        result[key]=[c['text'] for c in conditions if c['satisfied'] is desired]
    prev={c['id']:c['satisfied'] for c in (previous or {}).get('conditions',[])}
    result['regressed']=[c['text'] for c in conditions if prev.get(c['id']) is True and c['satisfied'] is False]
    result['newly_satisfied']=[c['text'] for c in conditions if prev.get(c['id']) is False and c['satisfied'] is True]
    lines=['AUTOMATIC TASK FEEDBACK — manually reviewed native task conditions.',
           'Native task_success: '+str(bool(native_success)),
           'Satisfied now: '+('; '.join(result['satisfied']) or 'none confirmed'),
           'Not satisfied now: '+('; '.join(result['not_satisfied']) or 'none confirmed'),
           'Unknown: '+('; '.join(result['unknown']) or 'none')]
    if result['regressed']:lines.append('Lost conditions — restore these: '+'; '.join(result['regressed']))
    if result['newly_satisfied']:lines.append('Newly satisfied: '+'; '.join(result['newly_satisfied']))
    for c in snapshot.get('counters',[]):lines.append(c['text']+': '+str(c['value'])+(' / threshold '+str(c['threshold']) if 'threshold' in c else ''))
    if snapshot.get('diagnostic_conditions'):
        lines.append('Supporting observations (not extra success requirements): '+'; '.join(c['text']+' = '+str(c['satisfied']) for c in snapshot['diagnostic_conditions']))
    lines.extend(snapshot.get('guidance',[]))
    lines.extend(['Plan the next cell to address unmet requirements while preserving satisfied ones. Do not repeatedly move already correctly placed objects.',
                  'These are current native condition results, not a completion percentage. A true condition may already hold at reset. Unknown is not false.',
                  'Only native task_success=True proves success. Do not reset or abandon the task to bypass an unmet historical condition.'])
    result['instruction']='\n'.join(lines)
    return result

def render_rules(snapshot):
    snapshot=registry()[snapshot['task']]
    return '\n'.join(['# Manually reviewed native success requirements',
                      'All listed required conditions must hold together; OR alternatives are already grouped.']+
                     ['- '+c['text'] for c in snapshot['conditions']]+[snapshot.get('rule_notes','')]+
                     ['Guidance: '+x for x in snapshot.get('guidance',[])])


def progress_values(snapshot):
    """RPent progress keys backed only by reviewed predicates and counters."""
    return {
        **{item['id']: item['satisfied'] for item in snapshot['conditions']},
        **{item['id']: item['value'] for item in snapshot['counters']},
    }
