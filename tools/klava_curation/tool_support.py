"""Reviewed host tool adapters: the host runs every tool call and keeps its receipt; a model only proposes calls."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
from urllib.request import Request,urlopen

from .data import digest


ADAPTER_TO_FUNCTION = {'web_search_trace':'web_search'}  # host tools that call an external service


def implementation_hashes(repo):
    return {name:digest(Path(repo)/name) for name in
        ('src/kava/tooling.py','src/kava/data/vlm.py','tools/klava_curation/tool_support.py','tools/klava_curation/search_budget.py')}


def profile_values(profile):
    return profile.model_dump() if hasattr(profile,'model_dump') else dict(profile)


def endpoint_for(profile):
    return profile.get('endpoint') or 'https://api.tavily.com/search'


def service_identity(adapter,profile):
    endpoint=endpoint_for(profile)
    if adapter=='web_search_trace' and endpoint=='https://api.tavily.com/search' and not profile.get('credential_env'):
        raise ValueError('Tavily requires a credential_env name')
    return {'adapter':adapter,'endpoint':endpoint,'credential_env':profile.get('credential_env')}


def verify_service_proof(repo,adapter,profile):
    path=profile.get('verification_file')
    if not path: raise ValueError('live service verification file is missing')
    proof=json.loads(Path(path).read_text())
    if proof.get('evidence_kind')!='live_service' or proof.get('status')!='passed':
        raise ValueError('test doubles do not establish live service readiness')
    if proof.get('service')!=service_identity(adapter,profile) or proof.get('implementation_sha256')!=implementation_hashes(repo):
        raise ValueError('service identity or implementation changed')
    receipt=load_tooling(repo).verify_receipt(proof['receipt'],proof['receipt_root'])
    if receipt['request']['name']!=ADAPTER_TO_FUNCTION[adapter] or receipt['request']['backend']!=proof['service']:
        raise ValueError('service proof receipt does not match configured adapter')
    env=profile.get('credential_env')
    if env and not os.environ.get(env): raise ValueError('service credential is missing')
    return proof


def http_json(profile,body):
    headers={'Content-Type':'application/json'}
    env=profile.get('credential_env')
    if env:
        key=os.environ.get(env)
        if not key: raise RuntimeError('service credential is missing')
        headers['Authorization']='Bearer '+key
    req=Request(profile['endpoint'],data=json.dumps(body).encode(),headers=headers,method='POST')
    with urlopen(req,timeout=30) as response:
        raw=response.read(1_000_001)
    if len(raw)>1_000_000: raise ValueError('service response exceeds contract budget')
    result=json.loads(raw)
    if not isinstance(result,dict): raise ValueError('service response must be an object')
    return result


def make_context(config,work,images=None,image_hashes=None,allow_unverified=False,adapters=None):
    """Endpoints come exclusively from host config, never generated tool args."""
    tools=load_tooling(config.repo_root)
    context=tools.ToolContext(Path(work),images=images or {},image_hashes=image_hashes or {})
    for adapter,raw in config.tool_services.items():
        if adapters is not None and adapter not in adapters:
            continue
        profile=profile_values(raw)
        profile['endpoint']=endpoint_for(profile)
        if not allow_unverified: verify_service_proof(config.repo_root,adapter,profile)
        identity=service_identity(adapter,profile)
        context.backend_identities[ADAPTER_TO_FUNCTION[adapter]]=identity
        def search(query,p=profile):
            result=http_json(p,{'query':query,'max_results':3,'include_answer':False,
                'search_depth':'basic','auto_parameters':False,'include_usage':True})
            if result.get('usage',{}).get('credits',1) != 1:
                from .journal import Paused
                raise Paused('usage_limit','unexpected_tavily_credit_usage')
            hits=result.get('results')
            if not isinstance(hits,list) or any(not isinstance(h,dict) or not isinstance(h.get('url'),str) or
                not h['url'].startswith(('https://','http://')) or not isinstance(h.get('content'),str) for h in hits):
                raise ValueError('search service returned no verified result schema')
            return {'query':query,'results':[{k:h.get(k) for k in ('title','url','content')} for h in hits[:3]]}
        from .search_budget import budgeted_search
        budget_path = config.tavily_budget_path or str(Path.home() / '.local/state/klava-curation' / 'tavily-credits.sqlite')
        def reader(query,execute=search,identity=identity,p=profile):
            # A missing credential is known before any reservation or request: fail without a ledger entry.
            if p.get('credential_env') and not os.environ.get(p['credential_env']):
                raise tools.ToolUnavailable('search credential is missing')
            return budgeted_search(budget_path,config.tavily_credit_limit,identity,query,execute)
        context.search_reader=reader
    return context


def verify_service(config,work,adapter,image=None,query=None,evidence_kind='live_service'):
    """Explicit service check; never called by inspect or maintenance commands."""
    from .data import save
    if adapter not in config.tool_services:
        raise ValueError('configure the host tool_services profile first')
    tools=load_tooling(config.repo_root)
    images={'image':str(Path(image).resolve(strict=True))} if image else {}
    hashes={k:digest(p) for k,p in images.items()}
    context=make_context(config,Path(work)/'service-execution',images,hashes,allow_unverified=True,adapters=[adapter])
    if not query: raise ValueError('search verification requires an explicit query')
    arguments={'query':query}
    import time
    # A fresh call id per attempt: an earlier failed attempt never blocks a later verification.
    receipt=tools.execute_tool(context,ADAPTER_TO_FUNCTION[adapter],arguments,'service-verification-'+adapter+'-'+str(time.time_ns()))
    if isinstance(receipt.get('output'),dict) and receipt['output'].get('search_cache_reused'):
        raise ValueError('service verification must make a live call; use a new query (cached result reused)')
    proof={'status':'passed','evidence_kind':evidence_kind,'service':context.backend_identities[ADAPTER_TO_FUNCTION[adapter]],
           'implementation_sha256':implementation_hashes(config.repo_root),'receipt_root':str(context.work),'receipt':receipt}
    save(Path(work)/'service-verification.json',proof)
    return proof


_TOOLING_LOCK = threading.Lock()
_TOOLING = {}  # key -> module, entered only after the module executed


def load_tooling(repo):
    """The host tooling module of `repo`, loaded once per file version. Loading runs under a lock and callers get
    only a module that finished executing (a parallel draft worker could get a half-initialised module from
    sys.modules, AttributeError for TOOL_SCHEMAS). The module still sits in sys.modules while it executes, as
    its dataclasses need."""
    path = Path(repo) / 'src/kava/tooling.py'
    key = '_klava_host_tooling_' + str(path.stat().st_mtime_ns)
    module = _TOOLING.get(key)
    if module is None:
        with _TOOLING_LOCK:
            module = _TOOLING.get(key)
            if module is None:
                spec = importlib.util.spec_from_file_location(key, path)
                module = importlib.util.module_from_spec(spec)
                sys.modules[key] = module
                try:
                    spec.loader.exec_module(module)
                except BaseException:
                    sys.modules.pop(key, None)
                    raise
                _TOOLING[key] = module
    return module


def capabilities(repo,services=None):
    tools = load_tooling(repo)
    schemas = {t['function']['name']: t for t in tools.TOOL_SCHEMAS}
    result = {
        'calculator_trace': {'supported': True, 'schema': schemas['calculate'],
            'evidence': 'host arithmetic execution receipts and native student chat-template call/result serialization'},
        'zoom_in_trace': {'supported': True, 'schema': schemas['zoom_in'],
            'evidence': 'host crop of the registered source image; the crop is returned to the student as an image observation'},
        'web_search_trace': {'supported': False, 'schema': schemas['web_search'],
            'missing': ['host tool_services.web_search_trace profile', 'authenticated live-service verification', 'source criteria'],
            'implementation': 'Tavily-compatible HTTP binding implemented'},
        # Pure host functions (src/kava/tooling.PURE_TOOLS): deterministic results computed before the receipt is written.
        'date_trace': {'supported': True, 'schema': schemas['date_calc'],
            'evidence': 'host Gregorian date arithmetic receipts'},
        'statistics_trace': {'supported': True, 'schema': schemas['statistics'],
            'evidence': 'host exact-decimal statistics receipts'},
        'text_count_trace': {'supported': True, 'schema': schemas['count_text'],
            'evidence': 'host NFC character, word and line count receipts'},
        'unit_trace': {'supported': True, 'schema': schemas['convert_unit'],
            'evidence': 'host fixed-factor unit conversion receipts'},
    }
    for adapter,raw in (services or {}).items():
        profile=profile_values(raw)
        try:
            proof=verify_service_proof(repo,adapter,profile)
        except (ValueError,OSError,KeyError,TypeError) as exc:
            result[adapter]['missing']=[str(exc)]
        else:
            result[adapter].update(supported=True,missing=[],verification_file=profile['verification_file'],
                service=proof['service'],credential_value_in_model_context=False)
    return result


def validate_row_receipts(repo, row, roots, image_sha=None):
    """Bind row calls/results to immutable host records, never a teacher claim."""
    tools = load_tooling(repo)
    calls, results = [], []
    turns = row.get('conversations', [])
    if not isinstance(turns, list):
        return
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        for call in turn.get('tool_calls', []):
            function = call.get('function', call)
            arguments = function.get('arguments', function.get('parameters'))
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            calls.append({'id': call.get('id'), 'name': function['name'], 'arguments': arguments})
        if str(turn.get('from', '')).lower() in ('tool', 'function', 'observation'):
            results.append(turn)
    if not calls:
        if results:
            raise ValueError('tool result without a structured call')
        return
    receipts = row.get('tool_receipts', [])
    if len(receipts) != len(calls) or len(results) != len(calls) or len({c['id'] for c in calls}) != len(calls):
        raise ValueError('actual tool execution receipts missing')
    for call, result, receipt in zip(calls, results, receipts, strict=True):
        path = Path(receipt['receipt_path']).resolve(strict=True)
        root = next((p for p in roots if path.is_relative_to(Path(p).resolve())), None)
        if root is None:
            raise ValueError('unregistered receipt root')
        saved = tools.verify_receipt(receipt, root)
        request = saved['request']
        if request['call_id'] != call['id'] or request['name'] != call['name'] or request['arguments'] != call['arguments']:
            raise ValueError('tool request mismatch')
        if result.get('name') != call['name'] or result.get('tool_call_id') != call['id']:
            raise ValueError('tool result linkage missing or mismatched')
        if image_sha and image_sha not in request['source_image_hashes'].values():
            raise ValueError('tool receipt source image mismatch')
        observation = json.loads(result['value'])
        if observation != json.loads(tools.observation_text(call['name'], call['id'], saved['output'])):
            raise ValueError('teacher supplied observation does not match actual result')
        if result.get('image') != tools.observation_image(call['name'], saved['output']):
            raise ValueError('observation image does not match the executed tool')
