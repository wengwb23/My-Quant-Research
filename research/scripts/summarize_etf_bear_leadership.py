"""Market map and transparent negative evidence on continuation diagnostics."""

# Shared project locations and imports, independent of the script folder.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_root = getattr(_layout_sys.modules.get('project_paths'), 'ROOT', None)
if _layout_root is None:
    _layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '_generated.py')).resolve()
    _layout_root = next(p for p in _layout_file.parents if (p / 'project_paths.py').is_file())
if str(_layout_root) not in _layout_sys.path:
    _layout_sys.path.insert(0, str(_layout_root))
from project_paths import ROOT as PROJECT_ROOT, source_path

import sys,json,hashlib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from research_etf_bear_leadership import OUT,PRIOR,DATA,FEATURES

LABEL={'oil_gas':'中证能源','coal':'煤炭','retail_tourism':'旅游主题','media':'传媒','telecom':'5G通信主题','auto':'新能源汽车','electronics':'电子','securities':'证券','utilities':'公用事业','bank':'银行','insurance_finance':'保险金融','transport':'运输','realestate':'房地产','consumer':'消费','clean_energy':'新能源','metals':'有色','construction':'建筑','software':'软件','semiconductor':'半导体','defense':'军工','healthcare':'医药','agriculture':'农业','steel':'钢铁','materials':'材料','chemicals':'化工','environment':'环保','industry_machinery':'工业机械','appliances':'家电'}
FL={'return60':'60日涨幅','excess60':'60日相对300涨幅','efficiency20':'20日趋势效率','up_down_amount':'上涨日/下跌日成交额','near_high60':'接近60日前高','activity':'异常换手'}
def table(df):
 return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(map(str,x))+' |' for x in df.itertuples(index=False,name=None))
def main():
 sys.stdout.reconfigure(encoding='utf-8')
 annual=pd.read_csv(OUT/'sector_calendar_returns.csv');paths=pd.read_parquet(OUT/'sector_paths.parquet');f=pd.read_csv(OUT/'feature_summary.csv')
 meta=pd.read_parquet(DATA/'selected_metadata.parquet').set_index('ts_code')
 annual['name']=annual.code.map(meta.name);annual['benchmark']=annual.code.map(meta.benchmark)
 annual.to_csv(OUT/'sector_calendar_returns.csv',index=False,encoding='utf-8-sig')
 rows=[]
 for (year,category),g in paths.groupby(['year','category']):
  s=g.set_index('date').nav.resample('ME').last().pct_change().dropna()
  rows.extend(dict(year=year,month=str(t.to_period('M')),category=category,return_=v) for t,v in s.items())
 months=pd.DataFrame(rows);months.to_csv(OUT/'sector_monthly_calendar.csv',index=False,encoding='utf-8-sig')
 tops=months.sort_values(['month','return_'],ascending=[True,False]).groupby('month').head(3)
 tops.to_csv(OUT/'monthly_top3.csv',index=False,encoding='utf-8-sig')
 panels=[]
 for year in [2022,2023]:
  z=annual[annual.year.eq(year)].sort_values('return_',ascending=False).head(8)[['category','code','return_','positive_months','longest_positive_months','max_drawdown']].copy()
  z.category=z.category.map(LABEL)
  for c in ['return_','max_drawdown']:z[c]=z[c].map(lambda v:f'{v:.2%}')
  z.columns=['行业/主题代理','ETF','全年复权收益','上涨月数','最长连涨月数','年内最大回撤'];panels.append(f'## {year}年\n\n'+table(z))
 sf=f.copy();sf.feature=sf.feature.map(FL)
 for c in ['mean_difference','ci_low','ci_high','early','late']:sf[c]=sf[c].map(lambda v:f'{v*100:+.3f}')
 sf.columns=['特征','有效月份','高组减低组百分点','区间下限','区间上限','2020—22','2023—26']
 text='''# 下跌市场里谁在涨，能否提前识别持续行情

2026-11-12。先登记protocol.json，保持实盘冻结规则不变。研究分为事后市场地图与事前特征检验，两者不混为投资信号。

## 重要的数据口径修正

旧研究采用粗行业标签，不能直接当成严格行业指数：159930.SZ实际是中证能源ETF，不能叫纯油气；515250.SH是新能源汽车ETF，不能概括全部汽车；515050.SH是5G通信主题；159766.SZ是旅游主题，不是全部零售旅游。中证能源与煤炭存在成分重叠，不能据此认为找到了两个独立收益来源。新报告明确写出代码及基准，不改冻结策略分类，以免历史定义漂移。

这里在历史研究代码集合中，按每年开始前20个交易日的成交额，为每个粗行业固定一个代表；要求年初前有价格、前20日成交额完整、当年价格完整。使用上年最后收盘至该年最后收盘的复权价格比值，描述全年及自然月，不是月初成交账户净收益。代表全年不随事后涨幅更换。代码集合来自既有研究，仍有静态目录、存续与覆盖偏差，不能称覆盖所有A股行业。缺少某个子行业不意味着该子行业没有机会。

'''+ '\n\n'.join(panels)+'''

2022只有能源、煤炭、旅游主题这三个代理全年为正；2023的正收益行业/主题更多，见sector_calendar_returns.csv完整表。ETF收益已反映基金费用与跟踪差异，但未扣投资者买卖费用；不是本策略回测收益，不能拿这些事后赢家收益当成可实现业绩。

## 时间规律：不同阶段的领导者不同

按固定ETF代表的自然月表现：

- 2022年2—3月能源、煤炭较强；5—6月新能源、汽车等反弹；8—9月能源、煤炭再次较强；11—12月转向房地产、消费、旅游等阶段性机会。不是同一套强势名单贯穿全年。
- 2023年2—4月软件、传媒较突出，5—6月5G通信主题、新能源汽车有阶段机会，7月证券、地产反弹，9月与11月能源、煤炭较强。

这些是市场地图，不是提前可知的轮动顺序。自然月和原策略月初首交易日收盘至下次月初的区间不同，所以涨幅与前一份持仓诊断不完全相同。

能源相关2022年的盈利背景可参考[商务部所载三大石油公司年报汇总](https://oilsyggs.mofcom.gov.cn/oil/hyxw/2023/4/1e7d7543d13748caa534653104d5fc51561.html)，其中国际油价、盈利兑现为能源景气提供背景；不能直接推广到所有能源ETF成分。2023年通信、传媒、计算机及低估值央国企相关板块的分化，可参考[中信证券2023年年报](https://www.cs.ecitic.com/newsite/tzzgx/ggyth/gg/aggg/202403/P020240326714023515056.pdf)。本次没有识别宏观背景到ETF收益的因果效应。

## 持续上涨不意味着不回撤

2023传媒代理全年+20.53%，最长连续4个自然月上涨，但年内最大回撤约33.27%；能源代理+18.56%，9个自然月上涨，最大回撤约12.37%。它们的全年收益接近，持有体验与趋势路径差异很大。

2022能源、煤炭全年上涨，但最长连涨都只有2个月。单看全年赢家容易把波动很大的交易过程误认为平滑、可提前识别的趋势。连续上涨月数依赖自然月边界，并非真实行情持续时间的唯一量度。

## 在信号日如何尝试区分：本轮实际检验

候选池与前轮失败规则完全一致：2020—2026的低广度月份，最近20日上涨且A为正的行业。共390个行业—月观察，跨不同月份和行业，不能视为390个独立试验。标签为下一个实际月度持仓期复权收益，以及未来两个持仓期累计收益；正收益只是短期延续标签，不等于证明永久趋势或商业基本面改善。

观察六项信号日已知特征：

1. 60日涨幅：P_t/P_(t-60)-1，检验更长趋势。
2. 60日相对300涨幅：行业60日收益减300同期收益。横截面减去共同常数不改变排名，所以它与60日涨幅的中位分组结果相同；是否大于零的绝对分组则不同。
3. 20日趋势效率：20个日对数收益之和/日对数收益绝对值之和，越大表示上涨路径更直接。
4. 价量比：log(上涨日平均成交额/下跌日平均成交额)，两类至少各3日，否则记缺失；它是ETF二级市场成交活跃度，不是资金净流入或主力买入。
5. 接近60日前高：P_t/max(P_(t-59),...,P_t)-1，越接近零越靠近前高。
6. 异常换手：最近5日平均换手代理/此前不重叠20日平均换手代理；ETF换手代理有份额时点与数据完整性局限。

每月在至少4个特征完整候选中，按当日该特征中位数分高低组，比较下一持仓期的等权平均毛收益。按82个月历6个月循环区块抽样5000次形成95%描述区间；未校正全部历史研究的多重选择。高低组使用未来收益前已经定义的信息，未来标签只用于检验。

'''+table(sf)+'''

六个特征区间全部跨零，前后阶段不少方向反转。价量比全期高组比低组平均多约0.324个百分点，但前段+1.515、后段-0.501个百分点，不能当成稳定规律。“靠近前高更容易延续”也没有得到本样本支持。

另按60日趋势是否大于零分组：候选中，60日上涨组的下一期月均收益仍为负。2023年60日相对市场收益为正的组，下一期月均约+0.31%，未来两期累计均值却约-2.78%。这些不同组的月份覆盖和行业构成不同，仅属描述关联，不能当作严格配对因果比较。也不能据此反向交易或事后优化门槛。

## 目前可以回答什么

可以确认下跌市场中存在行业机会，且资源景气、旅游主题、科技主题等不同机会的路径明显不同。当前还没有通过验证的简单事前分类器，能把真实持续趋势与短暂反弹可靠分开。长趋势、接近前高、成交活跃等常见说法，在这组候选和月度持有尺度上都不足以单独回答问题。

更值得增加的信息是：信号日可得的盈利/价格景气证据、指数成分内部上涨扩散程度、以及ETF交易量与申赎份额分开后的资金行为。这些是后续待检验假设，本轮没有取得相关结果，不把它们写成已验证的买入条件。特别不能用当前指数成分或后来披露的年报回填历史信号。

保持原实盘规则，不将本轮六特征组成新策略。这里没有新增可执行账户，因此不虚报夏普、α、β或手续费后收益；前轮实际账户指标仍保留。本轮报告的是因子诊断与事后行业指数代理路径。

## 文件

sector_calendar_returns.csv含完整ETF名称、基准、全年收益与回撤；sector_monthly_calendar.csv和monthly_top3.csv列自然月地图。candidate_features.parquet、monthly_feature_effects.csv、feature_summary.csv、trend_groups.csv可复核全部条件检验。

![下跌市场行业地图](bear_leadership.png)
'''
 (OUT/'下跌市场行业地图与趋势识别.md').write_text(text,encoding='utf-8')
 manifest=json.loads((PROJECT_ROOT / 'etf_frozen_forward/manifest.json').read_text())
 assert hashlib.sha256((PROJECT_ROOT / 'etf_frozen_tracking.py').read_bytes()).hexdigest()==manifest['accounting_sha256']
 assert (pd.to_datetime(pd.read_parquet(OUT/'candidate_features.parquet').signal)<pd.to_datetime(pd.read_parquet(OUT/'candidate_features.parquet').entry)).all()
 (OUT/'checks.json').write_text(json.dumps(dict(frozen_live_intact=True,signal_precedes_entry=True,annual_representatives_fixed=True),indent=2))
 if 'Microsoft YaHei' in {f.name for f in font_manager.fontManager.ttflist}:plt.rcParams['font.family']='Microsoft YaHei'
 plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(2,2,figsize=(17,12));fig.patch.set_facecolor('#f5f7fb')
 for col,year in enumerate([2022,2023]):
  z=months[months.year.eq(year)].pivot(index='category',columns='month',values='return_')
  order=annual[annual.year.eq(year)].sort_values('return_',ascending=False).category;z=z.reindex(order)
  im=axes[0,col].imshow(z*100,aspect='auto',cmap='RdYlGn',vmin=-20,vmax=20)
  axes[0,col].set_yticks(np.arange(len(z)),[LABEL.get(c,c) for c in z.index],fontsize=8)
  axes[0,col].set_xticks(np.arange(12),[str(i) for i in range(1,13)]);axes[0,col].set(title=f'{year}自然月行业代理涨跌｜按全年收益排序',xlabel='月份')
  fig.colorbar(im,ax=axes[0,col],fraction=.03,label='月收益（%）')
 for cat in ['media','oil_gas','coal','telecom','auto']:
  z=paths[(paths.year==2023)&(paths.category==cat)];axes[1,0].plot(z.date,z.nav,label=LABEL[cat])
 axes[1,0].legend(fontsize=9);axes[1,0].set(title='2023：相似全年收益，路径与回撤不同',ylabel='复权价格 / 上年末价格');axes[1,0].grid(alpha=.2)
 y=np.arange(len(f));axes[1,1].errorbar(f.mean_difference*100,y,xerr=np.vstack([(f.mean_difference-f.ci_low)*100,(f.ci_high-f.mean_difference)*100]),fmt='o',capsize=5,color='#227c9d')
 axes[1,1].set_yticks(y,[FL[x] for x in f.feature]);axes[1,1].axvline(0,color='gray');axes[1,1].set(title='事前特征：暂无稳定延续证据',xlabel='高组减低组下一期毛收益差（百分点）');axes[1,1].grid(alpha=.2)
 fig.suptitle('下跌市场里谁在涨？事后地图与事前检验分开\n固定代表ETF、历史探索，不修改实盘',fontsize=16)
 fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(OUT/'bear_leadership.png',dpi=150);plt.close(fig)
 print('COVERAGE',annual.groupby('year').size().to_dict(),'POSITIVE',annual[annual.return_>0].groupby('year').size().to_dict())
 print('REPORT',OUT/'下跌市场行业地图与趋势识别.md')

if __name__=='__main__':main()
