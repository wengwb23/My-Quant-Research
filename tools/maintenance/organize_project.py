"""One-time, manifest-backed project reorganization. No raw data deletion."""
from pathlib import Path
from datetime import datetime
import ast,hashlib,json,os,re,shutil,sys,zipfile

ROOT=Path(__file__).resolve().parents[2]
LOG=ROOT/'maintenance'/'cleanup_20261113'
KEEP={'etf_frozen_tracking.py','etf_strategy_weights.py','project_paths.py','run.py'}
BOOT='''# Shared project locations; direct execution works from any directory.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_root = getattr(_layout_sys.modules.get('project_paths'), 'ROOT', None)
if _layout_root is None:
    _layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '_generated.py')).resolve()
    _layout_root = next(p for p in _layout_file.parents if (p / 'project_paths.py').is_file())
if str(_layout_root) not in _layout_sys.path:
    _layout_sys.path.insert(0, str(_layout_root))
from project_paths import ROOT as PROJECT_ROOT, source_path

'''

def safe(path):
    path=path.resolve()
    if not path.is_relative_to(ROOT) or path==ROOT:raise ValueError(f'Outside workspace: {path}')
    return path

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def destination(name):
    if name in KEEP:return name
    if name in {'conveniet.py','test.py','plt.py'}:return 'research/legacy/'+name
    if name.startswith(('verify_','check_')):return 'tests/'+name
    if name.startswith(('download_','build_','expand_','audit_','refresh_','freeze_')):return 'tools/'+name
    if name.startswith('etf_') and name!='etf_volatility_strategy.py':return 'src/'+name
    return 'research/scripts/'+name

def plan():
    LOG.mkdir(parents=True,exist_ok=True)
    if (ROOT/'project_structure.json').exists():raise RuntimeError('Already reorganized; do not repeat')
    scripts={p.name:destination(p.name) for p in ROOT.glob('*.py')}
    results={p.name:'research/results/'+p.name for p in ROOT.iterdir() if p.is_dir() and (p.name.startswith('research_') or p.name=='etf_volatility_results')}
    docs={p.name:'docs/'+p.name for p in ROOT.iterdir() if p.is_file() and p.suffix in {'.md','.html'}}
    content=dict(created_at=datetime.now().astimezone().isoformat(),sources=scripts,results=results,documents=docs,
        preserve=['data','token.txt','etf_frozen_forward','etf_daily_output','个人量化库','etf_dashboard_backtest_results','etf_personal_backtest_results'],
        root_items_before=len(list(ROOT.iterdir())))
    (LOG/'plan.json').write_text(json.dumps(content,ensure_ascii=False,indent=2),encoding='utf-8')
    # A complete inventory documents retained data as well as all relocations. Never log token contents.
    inventory=[]
    for directory,dirs,files in os.walk(ROOT):
        dirs[:]=[d for d in dirs if d not in {'.git','maintenance'}]
        for name in files:
            p=Path(directory)/name;s=p.stat();inventory.append(dict(path=p.relative_to(ROOT).as_posix(),bytes=s.st_size,mtime_ns=s.st_mtime_ns))
    (LOG/'inventory_before.json').write_text(json.dumps(inventory,ensure_ascii=False),encoding='utf-8')
    backup_files=[ROOT/name for name in scripts if name not in {'project_paths.py','run.py'}]+[ROOT/name for name in docs]
    backup_files.extend(p for p in ROOT.glob('*.json'))
    with zipfile.ZipFile(LOG/'source_before.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in backup_files:z.write(p,p.relative_to(ROOT).as_posix())
    protected=[ROOT/'etf_frozen_tracking.py',ROOT/'etf_strategy_weights.py',ROOT/'etf_personal_backtest_results/daily_nav.parquet',ROOT/'etf_personal_backtest_results/summary.json']
    protected.extend(p for p in (ROOT/'etf_frozen_forward').rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    (LOG/'protected_before.json').write_text(json.dumps({p.relative_to(ROOT).as_posix():sha(p) for p in protected},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(scripts=len(scripts),result_directories=len(results),documents=len(docs),inventory_files=len(inventory)),ensure_ascii=False))

def apply():
    plan=json.loads((LOG/'plan.json').read_text(encoding='utf-8'))
    if (LOG/'applied.json').exists():raise RuntimeError('Already applied')
    # Validate every source and destination before the first move.
    for name,target in {**plan['sources'],**plan['results'],**plan['documents']}.items():
        origin=safe(ROOT/name);dest=safe(ROOT/target)
        if not origin.exists():raise FileNotFoundError(origin)
        if dest!=origin and dest.exists():raise FileExistsError(dest)
    # Fixed directory names plus dynamically generated result roots used by old experiments.
    result_names=set(plan['results'])|{'research_etf_gold_defense_annual_results','research_etf_gold_defense_results','research_etf_min_trade_'}
    path_pattern=re.compile(r'(?P<quote>[\'\"])(?P<name>'+ '|'.join(re.escape(n) for n in sorted(result_names,key=len,reverse=True))+r')(?=[/\'\"])')
    def rewrite(text):
        text=re.sub(r'Path\(__file__\)\.resolve\(\)\.parent', 'PROJECT_ROOT', text)
        text=re.sub(r'Path\(__file__\)\.with_name\(([\'\"])([^\'\"]+\.json)\1\)',lambda m:"(PROJECT_ROOT / "+repr(m[2])+")",text)
        # Resolve code paths explicitly; snapshot filenames and manifest keys stay unchanged.
        code_names='|'.join(re.escape(n) for n in plan['sources'])
        text=re.sub(r'\b(?:ROOT|root)\s*/\s*([\'\"])('+code_names+r')\1',lambda m:'source_path('+repr(m[2])+')',text)
        text=re.sub(r'\bPath\(([\'\"])('+code_names+r')\1\)',lambda m:'source_path('+repr(m[2])+')',text)
        text=path_pattern.sub(lambda m:m['quote']+'research/results/'+m['name'],text)
        # A few old scripts rely on OUT.parent being the project root. That is no longer true.
        text=re.sub(r'\bOUT\.parent\s*/\s*([\'\"])(etf_(?:frozen_tracking|strategy_weights)\.py|etf_frozen_forward[^\'\"]*)\1',lambda m:'PROJECT_ROOT / '+repr(m[2]),text)
        text=re.sub(r'BACKTEST_NAV\.parent\.parent\s*/', 'PROJECT_ROOT /',text)
        return text
    rewritten={}
    for name,target in plan['sources'].items():
        if name in KEEP:continue
        text=(ROOT/name).read_text(encoding='utf-8-sig');text=rewrite(text)
        # Insert after the module docstring to preserve __doc__ and future import ordering.
        tree=ast.parse(text);offset=0
        if tree.body and isinstance(tree.body[0],ast.Expr) and isinstance(tree.body[0].value,ast.Constant) and isinstance(tree.body[0].value.value,str):
            offset=tree.body[0].end_lineno
        lines=text.splitlines(keepends=True);text=''.join(lines[:offset])+'\n'+BOOT+''.join(lines[offset:])
        # Dynamic source-name loops are kept as basenames for audit snapshot compatibility.
        if name in {'freeze_etf_validation.py','summarize_etf_frozen_validation.py'}:text=text.replace('ROOT/name','source_path(name)')
        compile(text,target,'exec');rewritten[name]=(target,text)
    # Prepare full backups above; use native Python moves with checked absolute paths only.
    for name,target in plan['results'].items():
        dest=safe(ROOT/target);dest.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(safe(ROOT/name)),str(dest))
    for name,(target,text) in rewritten.items():
        dest=safe(ROOT/target);dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(text,encoding='utf-8');safe(ROOT/name).unlink()
    for name,target in plan['documents'].items():
        dest=safe(ROOT/target);dest.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(safe(ROOT/name)),str(dest))
    (ROOT/'project_structure.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    # Root entry remains the same for the user's existing absolute daily command.
    (ROOT/'etf_daily_review.py').write_text('"""Stable entry point for the daily ETF review."""\nfrom project_paths import run_source\nrun_source("etf_daily_review.py", globals())\n',encoding='utf-8')
    # Update active library links and moved user guides; immutable result records stay byte-for-byte.
    paths=list((ROOT/'个人量化库').rglob('*.md'))+list((ROOT/'docs').glob('*.md'))+list((ROOT/'docs').glob('*.html'))
    for path in paths:
        text=path.read_text(encoding='utf-8-sig');old=text
        for before,after in sorted(plan['results'].items(),key=lambda r:-len(r[0])):
            # Full paths and root-relative research folder references, without double replacement.
            text=re.sub(r'(?<!research/results/)\b'+re.escape(before)+r'(?=[/\\\'\"`\s),。；]|$)',after,text)
        if path.name=='RESEARCH_README.md':text='> 目录整理提示：历史研究命令请改用 `python run.py 脚本名.py 参数`，研究结果统一位于 `research/results/`；旧阶段记录保留供追溯。\n\n'+text
        if text!=old:path.write_text(text,encoding='utf-8')
    # Delete only interpreter/Numba compilation caches. They are reproducible and not research evidence.
    deleted=[]
    caches=[p for p in ROOT.rglob('__pycache__') if p.is_dir() and 'etf_frozen_forward' not in p.parts]
    for cache in caches:
        cache=safe(cache)
        if cache.is_symlink():continue
        files=list(cache.rglob('*'))
        if any(p.is_file() and p.suffix not in {'.pyc','.pyo','.nbc','.nbi'} for p in files):continue
        for p in files:
            if p.is_file():deleted.append(dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size))
        shutil.rmtree(cache)
    (LOG/'deleted_caches.json').write_text(json.dumps(deleted,ensure_ascii=False,indent=2),encoding='utf-8')
    (LOG/'applied.json').write_text(json.dumps(dict(applied_at=datetime.now().astimezone().isoformat(),moved_scripts=len(rewritten),moved_result_dirs=len(plan['results']),deleted_cache_files=len(deleted),deleted_bytes=sum(r['bytes'] for r in deleted)),ensure_ascii=False,indent=2),encoding='utf-8')
    print((LOG/'applied.json').read_text(encoding='utf-8'))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    {'plan':plan,'apply':apply}[sys.argv[1]]()
