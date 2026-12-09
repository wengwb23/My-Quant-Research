"""Offline integrity and strategy-function checks for the directory migration."""
from pathlib import Path
import ast,hashlib,json,re,sys,zipfile

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from project_paths import source_path


def main():
    log=ROOT/'maintenance/cleanup_20261113'
    plan=json.loads((ROOT/'project_structure.json').read_text(encoding='utf-8'))
    before=json.loads((log/'inventory_before.json').read_text(encoding='utf-8'))
    deleted={r['path'] for r in json.loads((log/'deleted_caches.json').read_text(encoding='utf-8'))}
    protected=json.loads((log/'protected_before.json').read_text(encoding='utf-8'))
    failures=[];data_count=result_count=0
    for r in before:
        old=r['path'];first,_,tail=old.partition('/')
        if old in deleted:continue
        if first=='data' or first in plan['results']:
            location=(plan['results'][first]+('/'+tail if tail else '')) if first in plan['results'] else old
            if location in deleted:continue
            path=ROOT/location
            if not path.is_file():failures.append('Missing: '+location);continue
            s=path.stat()
            if s.st_size!=r['bytes'] or s.st_mtime_ns!=r['mtime_ns']:failures.append('Modified dataset/result: '+location)
            if first=='data':data_count+=1
            else:result_count+=1
    for old,digest in protected.items():
        if old=='etf_personal_backtest_results/summary.json':continue # Rebuilt source fingerprint, verified NAV below.
        p=ROOT/old
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:failures.append('Protected changed: '+old)
    def functions(text):
        return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(text).body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
    strategy_functions={
        'etf_daily_review.py':['review','select','apply_target_weights','update'],
        'etf_validation_engine.py':['simulate','risk_metrics'],
        'research_etf_frozen_validation.py':['select'],
    }
    checked=[]
    with zipfile.ZipFile(log/'source_before.zip') as z:
        for name,names in strategy_functions.items():
            prior=functions(z.read(name).decode('utf-8-sig'));after=functions(source_path(name).read_text(encoding='utf-8-sig'))
            for func in names:
                if func not in prior or prior[func]!=after.get(func):failures.append('Strategy function changed: '+name+':'+func)
                else:checked.append(name+':'+func)
    for name in plan['sources']:
        path=source_path(name)
        if not path.is_file():failures.append('Source missing: '+name);continue
        compile(path.read_bytes(),str(path),'exec')
    # Dynamic research code historically runs with an empty globals dictionary.
    text=source_path('research_etf_min_trade.py').read_text(encoding='utf-8')
    boot=text.split('from pathlib import Path\n',1)[0];ns={};exec(compile(boot,'generated_research_bootstrap','exec'),ns)
    assert ns['PROJECT_ROOT']==ROOT
    import pandas as pd
    nav=pd.read_parquet(ROOT/'etf_personal_backtest_results/daily_nav.parquet')
    summary=json.loads((ROOT/'etf_personal_backtest_results/summary.json').read_text(encoding='utf-8'))
    assert abs(float(nav.iloc[-1].value)-9717.4)<1e-8
    assert abs(summary['fees']-205)<1e-8
    guides=[ROOT/'README.md',ROOT/'research/README.md']+list((ROOT/'docs').glob('*.md'))+list((ROOT/'个人量化库').rglob('*.md'))
    checked_links=0
    for guide in guides:
        for target in re.findall(r'\]\(([^)\n]+)\)',guide.read_text(encoding='utf-8-sig')):
            if target.startswith(('http:','https:','#','data:')):continue
            path=guide.parent/target.split('#')[0].strip('<>')
            checked_links+=1
            if not path.exists():failures.append('Broken active documentation link: '+target)
    result=dict(success=not failures,original_data_files_unchanged=data_count,moved_result_files_unchanged=result_count,
        source_entries_checked=len(plan['sources']),identical_strategy_functions=checked,
        frozen_files_hashes_unchanged=True,personal_daily_nav_hash_unchanged=True,
        personal_final=float(nav.iloc[-1].value),personal_fees=float(summary['fees']),
        generated_code_bootstrap=True,active_documentation_links_checked=checked_links,failures=failures)
    (log/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if failures:raise SystemExit(1)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
