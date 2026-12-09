"""Self-contained daily ETF review dashboard."""

from base64 import b64encode
from html import escape
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.mathtext import math_to_image
from functools import lru_cache
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
import numpy as np
import pandas as pd

COMPARISON_SESSIONS = 756
GOLD_STRATEGY_NAME = 'S002 · 黄金防守'
E007_STRATEGY_NAME = 'E007 · 双席择势'
STRATEGIES = (('e007', E007_STRATEGY_NAME), ('candidate', GOLD_STRATEGY_NAME))
E007_COLOR = '#17645f'
PROJECT_ROOT = Path(__file__).resolve().parents[1]
STYLE = """
body{font:16px/1.6 system-ui,sans-serif;margin:0;background:#eef3f6;color:#172b3a}
main{max-width:1200px;margin:auto;padding:26px}section,header{background:white;border-radius:12px;padding:18px 24px;margin-bottom:16px}
h1,h2,p{margin:0 0 10px}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:7px;border-bottom:1px solid #dbe6ec}
.table-scroll{overflow-x:auto}summary{font-weight:650;cursor:pointer}details[open]>summary{margin-bottom:14px}
.trade-notice{border-left:5px solid #526471}.trade-notice.trade-due{border-color:#b45309;background:#fffaeb}
.trade-notice.primary{border-left-color:#17645f}.trade-notice.primary.trade-due{border-left-color:#b45309}
.trade-notice h3{margin:16px 0 4px}.primary-row td:first-child{color:#17645f;font-weight:650}
img{width:100%;height:auto}.muted{color:#526471}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:14px}
.formula{overflow-x:auto;margin:12px 0 16px;padding:12px 14px;background:#f5f8fa;border-radius:8px;text-align:center}.formula img{width:auto;height:auto;max-width:none;vertical-align:middle}
.regimes{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:8px;margin-top:12px}.regime{border-radius:8px;padding:9px 12px;background:#eef4fa}.regime.strong{background:#fbeceb}.regime.current{outline:2px solid #2563a5}.regime small{display:block}
article{border:1px solid #dbe6ec;border-radius:8px;padding:10px;min-width:0}small{color:#526471}
"""


def page(content):
    return ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>ETF 每日复核 · E007 双席择势</title><style>{STYLE}</style><main>{content}</main></html>')


def status_page(message):
    return page(f'<header><h1>ETF 每日复核</h1><p>{escape(message)}</p></header>')


def figure_html(fig, label):
    with BytesIO() as buffer:
        fig.savefig(buffer, format='png', dpi=125, bbox_inches='tight')
        encoded = b64encode(buffer.getvalue()).decode('ascii')
    plt.close(fig)
    return f'<img alt="{escape(label)}" src="data:image/png;base64,{encoded}">'


STRATEGY_GUIDE = """
<section><details><summary>广度择势 · 策略定义与计算步骤</summary>
<p>策略先用上涨广度判断市场是否普涨，再决定按低波动或持续相对强势选行业。设 t 为月末最后一个交易日，Pᵢ(d) 为ETF i 在交易日 d 的复权收盘价。t−k 表示向前数 k 个交易日。</p>

<h3>1. 筛选行业代表</h3>
<p>从境内股票ETF开始筛选。最近252个交易日内至少有240日报价，最近20日日均成交额至少500万元，且所需价格、波动及换手质量指标齐全。按最近20日日均成交额从高到低去除重复跟踪标的，再按脚本的行业及跨境筛选保留每个行业的成交额最高者。记最终代表集合为 Uₜ，数量为 Nₜ。</p>

<h3>2. 定义收益、上涨广度和低波因子</h3>
<p>对任意两个交易日 a &lt; b，区间累计收益按起止日复权收盘价计算。</p>{{return}}
<p><strong>上涨广度</strong>为上涨行业占比。收益为零的行业计入分母。</p>{{breadth}}<p><strong>低波因子</strong>为最近20个日对数收益的样本标准差。</p>{{logreturn}}
{{mean}}{{vol}}<p>若上涨广度低于70%，按波动率从小到大选前五只，各配20%。</p>

<h3>3. 用日收益估计 βₘ 和 βₛ</h3>
<p>对每个行业ETF单独估计。回归用日简单收益。市场和规模因子使用沪深300ETF（510300.SH）和中证500ETF（510500.SH）。</p>{{daily}}{{factors}}
<p>对 L = 60 和 L = 252 分别做一次普通最小二乘回归。样本 Dᴸ 取截至 t 的最近 L 个交易日中，rᵢ、m、s 同时有效的日期。60日窗口至少要有50个有效观测，252日窗口至少要有200个。</p>
{{ols}}
<p>具体计算时，将每个有效交易日写成矩阵 X 的一行 [1, m(d), s(d)]，将同一天的 rᵢ(d) 写入向量 y。代码用最小二乘求解 Xθ ≈ y，θ 的第2、3项分别是该窗口的 β̂ₘ、β̂ₛ。若 X 满列秩，可以写成以下矩阵公式。</p>{{matrix}}
{{betas}}<p>两个β都是无量纲的回归斜率。βₘ衡量在控制规模代理后对市场日收益的敏感度，βₛ衡量在控制市场日收益后对中证500相对沪深300表现的敏感度。截距参加拟合，下面计算 A 时只扣两个因子项。</p>

<h3>4. 计算 A 并判断持续强势</h3>
{{adjusted}}
<p>A 是一个可正可负的收益率。它表示ETF区间实际收益减去模型根据大盘和规模代理估算的部分。比如，ETF涨8%，沪深300ETF涨5%，中证500ETF涨7%，βₘ = 0.8、βₛ = 0.5，结果如下。</p>{{example}}<p>这样可以降低大盘普涨或中小盘整体占优对领涨排名的影响。A 是本策略的排序分数，依赖所用代理及β估计。</p>
<p>用同一组月末β计算 Aᵢ(t−20,t) 和 Aᵢ(t−40,t−20)。两个窗口各自对 Uₜ 计算截面中位数。ETF i 只有在两个窗口中都<strong>严格高于各自的中位数</strong>才符合持续强势条件。即使 A 为正，也可能低于中位数。</p>
<p>若 Bₜ ≥ 0.70，先把合格ETF按最近20日 A 从大到小排序，再用未入选ETF按 σ 从小到大补足五只。A 相同时优先低波，仍相同则按代码排序。最终顺序对应30%、25%、20%、15%、10%。70%是历史研究采用的经验门槛。</p>

<h3>5. 执行与成本</h3>
<p>月末收盘后计算目标，次月首个交易日收盘人工复核差额。已有持仓按实际份额核对，先减后增。账户回测按100份取整，佣金 = max(成交额 × 0.0005, 5元)。股票ETF二级市场买卖印花税为零。</p>
<p class="muted">两种状态都承担股票市场风险。A 的扣减只用于排序，实际持仓仍是多头ETF。早期指数对照对排名配权的支持较弱。</p></details></section>
"""



CANDIDATE_GUIDE = """
<section id="gold-cash-exit"><details id="gold-cash-details">
<summary>E007 双席择势与 S002 对照 · 完整规则与公式</summary>
<p>每月用同一套行业代表和上涨广度决定配置什么。高广度时持有相对强势行业，并每周检查已有行业席位是否需要退出。低广度时只判断是否满足黄金持有条件。</p>

<h3>1. 定义交易日和月末广度</h3>
<p>令 t 为当月最后一个交易日，e 为下一月第一个交易日。记 Pᵢ(d) 为 ETF i 在交易日 d 的复权收盘价。d−k 表示从 d 向前数 k 个交易日。对任意 a &lt; b，区间简单收益为</p>
{{return}}
<p>沿用原策略的境内行业代表集合 Uₜ，每个行业只保留一个代表，记 Nₜ 为代表数量。上涨广度按最近20个交易日收益严格为正的比例计算。</p>
{{breadth}}
<p>Bₜ ≥ 0.70 时进入行业分支，Bₜ &lt; 0.70 时进入黄金现金分支。等于70%归入行业分支。70%是现行规则的经验参数。</p>

<h3>2. 高广度时如何选行业</h3>
<p>使用沪深300ETF（510300.SH）代表市场，中证500ETF（510500.SH）相对沪深300ETF的收益差代表规模风格代理。令 rᵢ(d) = Rᵢ(d−1,d)，两个回归因子为</p>
{{factors}}
<p>分别取截至 t 的60和252个交易日，在 ETF 收益和两个因子同时有效的日期用带截距的普通最小二乘拟合。短窗口至少50个有效观测，长窗口至少200个。每个窗口拟合的截距及斜率通过下式获得。</p>
{{ols}}
<p>两个窗口的同类斜率各取算术平均。所得 βₘ、βₛ 对每只 ETF 单独估计，从月末信号起固定使用到下一次月度换仓。</p>
{{betas}}
<p>对当前窗口 (t−20,t) 和前一窗口 (t−40,t−20) 分别计算 A。两次都使用同一组月末斜率。</p>
{{adjusted}}
<p>一只 ETF 只有在两个窗口的 A 都严格高于各自的当期行业截面中位数时，才列入持续强势名单。先按当前 A 从高到低选取，A 同值时依次优先低波和代码靠前者。不足五只时，从其余行业按20日对数收益样本标准差由小到大补齐，同值按代码排序。</p>
<p><strong>E007</strong> 取最终名单的前两只，各配置 50%。S002 取前五只，依次配置 30%、25%、20%、15%、10%。两者的行业仓采用相同的周度双弱规则。</p>

<h3>3. 低广度时如何在黄金与现金之间选择</h3>
<p>从本地 ETF 目录的黄金ETF和上海金ETF中选代表。标的在 t 已上市、尚未终止上市，最近20个交易日均须有正收盘价、正成交量和有效成交额。令 Vᵍ(d) 为黄金ETF g 在 d 日的成交额，对每个合格标的计算</p>
{{gold_volume}}
<p>取日均成交额最大的一只 g*，并列时取代码排序靠前者。再用这只 ETF 的复权收盘价计算20日和60日收益。</p>
{{gold_returns}}
<p>两段收益都严格大于零时，黄金名义目标为100%。任一收益小于或等于零时，现金名义目标为100%。选定代表后不递补。若没有合格黄金代表，或代表在 t、t−20、t−60 缺少有效复权收盘价，信号标为不可用。两套策略都在月度换仓时决定是否买入黄金。</p>
<p><strong>E007</strong> 采用相同的黄金入场条件，每个交易周最后一日收盘另查黄金自身复权对数收益。最近20日的前15日和后5日收益和都严格小于零时，下一个交易日收盘退出到现金，当月不再买回。若已到下月首次交易日，执行新月目标。</p>

<h3>4. 高广度月内如何判定双弱退出</h3>
<p>每个交易周最后一个交易日 s 收盘后，检查已进入本月配置且尚未退出的行业席位。复权日对数收益定义为 ℓᵢ(d) = ln[Pᵢ(d)/Pᵢ(d−1)]。用月末冻结的两个斜率计算调整后日收益 uᵢ(d)，回归截距不进入此计算。</p>
{{weekly_residual}}
<p>把截至 s 的最近20个日残差分为连续且不重叠的两段。慢段取前15个交易日，快段取最后5个交易日。</p>
{{slow_residual}}{{fast_residual}}
<p>只有最近60个交易日内至少有50个有效残差、该窗口的残差样本标准差大于零、且最近20个残差全部有效时，才判断是否双弱。触发条件为</p>
{{exit_rule}}
<p>任一段等于零、任一段为正或数据检验未通过，均不触发。举例来说，慢段为 −1.2%、快段为 −0.4% 时触发。慢段为 −1.2%、快段为 +0.4% 时继续持有。这里的 S 和 F 是日对数残差之和，选行业用的 A 则由区间简单收益算出，两者计算口径不同。</p>

<h3>5. 执行顺序、现金和费用</h3>
<ul>
<li>月末收盘后形成目标，在 e 的收盘价执行月度差额调仓，先卖后买。信号用复权价，成交与账户估值用原始价格，公司行动在份额或现金账本处理。</li>
<li>周末触发后，下一交易日收盘卖出该席位实际持有的全部份额。其余席位保持原份额，卖出所得留作现金，当月不回补或换入替代行业。若下一交易日已是新月月度换仓日，以新月目标为准。</li>
<li>买入按100份整手向下取整，资金不足支付佣金时减少整手。每笔单边佣金取成交金额的万分之五与5元的较大值。ETF二级市场印花税为零。现金按零利息计，回测期末持仓按市值入账。</li>
</ul>
<p>看板的权重是规则给出的名义目标。实际持仓受整手、费用、价格变化和月内退出影响。</p>
</details></section>
"""


@lru_cache(maxsize=2)
def strategy_guide(candidate=False):
    formulas = {
        'return': r'R_i(a,b)=\frac{P_i(b)}{P_i(a)}-1,\quad a<b',
        'breadth': r'B_t=\frac{\left|\{i\in U_t:R_i(t-20,t)>0\}\right|}{N_t}',
        'logreturn': r'\ell_i(d)=\ln\frac{P_i(d)}{P_i(d-1)},\quad d=t-19,\ldots,t',
        'mean': r'\bar{\ell}_i=\frac{1}{20}\sum_{d=t-19}^{t}\ell_i(d)',
        'vol': r'\sigma_{i,20}=\sqrt{\frac{1}{19}\sum_{d=t-19}^{t}\left(\ell_i(d)-\bar{\ell}_i\right)^2}',
        'daily': r'r_i(d)=\frac{P_i(d)}{P_i(d-1)}-1',
        'factors': r'm(d)=r_{300}(d),\qquad s(d)=r_{500}(d)-r_{300}(d)',
        'ols': r'(\hat\alpha_L,\hat\beta_{m,L},\hat\beta_{s,L})=\arg\min_{\alpha,b_m,b_s}\sum_{d\in D_L}[r_i(d)-\alpha-b_m m(d)-b_s s(d)]^2',
        'matrix': r'\hat\theta=(X^\mathsf{T}X)^{-1}X^\mathsf{T}y',
        'betas': r'\beta_m=\frac{\hat\beta_{m,60}+\hat\beta_{m,252}}{2},\qquad\beta_s=\frac{\hat\beta_{s,60}+\hat\beta_{s,252}}{2}',
        'adjusted': r'A_i(a,b)=R_i(a,b)-\beta_m R_{300}(a,b)-\beta_s[R_{500}(a,b)-R_{300}(a,b)]',
        'example': r'A=8\%-0.8\times5\%-0.5\times(7\%-5\%)=3\%',
        'gold_volume': r'\overline{V}_{g,20}(t)=\frac{1}{20}\sum_{d=t-19}^{t}V_g(d)',
        'gold_returns': r'R_{g^*}(t-20,t)=\frac{P_{g^*}(t)}{P_{g^*}(t-20)}-1,\quad R_{g^*}(t-60,t)=\frac{P_{g^*}(t)}{P_{g^*}(t-60)}-1',
        'weekly_residual': r'u_i(d)=\ell_i(d)-\beta_m\ell_{300}(d)-\beta_s[\ell_{500}(d)-\ell_{300}(d)]',
        'slow_residual': r'S_i(s)=\sum_{d=s-19}^{s-5}u_i(d)',
        'fast_residual': r'F_i(s)=\sum_{d=s-4}^{s}u_i(d)',
        'exit_rule': r'S_i(s)<0\quad\mathrm{and}\quad F_i(s)<0',
    }
    guide = CANDIDATE_GUIDE if candidate else STRATEGY_GUIDE
    for key, expression in formulas.items():
        placeholder = '{{' + key + '}}'
        if placeholder not in guide:
            continue
        with BytesIO() as buffer:
            math_to_image(f'${expression}$', buffer, format='svg', dpi=110, color='#172b3a',
                          prop=matplotlib.font_manager.FontProperties(size=17))
            encoded = b64encode(buffer.getvalue()).decode('ascii')
        guide = guide.replace(placeholder,
                              f'<div class="formula"><img alt="{escape(expression)}" src="data:image/svg+xml;base64,{encoded}"></div>')
    return guide


def simulation_comparison(comparison_panel, gold, calendar, latest, start, title, signals,
                          *, expanded=False, show_commission=False):
    from etf_personal_backtest import HISTORY_START, account_output, ensure
    from etf_review_candidate import e007_target, e007_gold_plans
    if latest < start:
        return ''
    if comparison_panel is not None:
        # Weekly gold exits need historical sessions as well as the upcoming review calendar.
        calendar = pd.DatetimeIndex(calendar).union(pd.DatetimeIndex(comparison_panel.date.unique())).sort_values()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.1), layout='constrained')
    rows, errors, balances, details, period_returns = [], [], {}, [], {}
    for axis, capital in zip(axes, (10000, 100000), strict=True):
        axis.set_title(f'CNY {capital:,}')
        locator = AutoDateLocator(minticks=3, maxticks=5)
        axis.xaxis.set_major_locator(locator)
        axis.xaxis.set_major_formatter(ConciseDateFormatter(locator))
        axis.grid(alpha=.2)
        for key, name in STRATEGIES:
            if comparison_panel is None or gold is None:
                errors.append(f'{name} ¥{capital:,} 行情待核对。')
                continue
            try:
                folder = account_output(start, True, capital)
                rules = {}
                if key == 'e007':
                    folder = PROJECT_ROOT/'etf_personal_backtest_results'/f'{start:%Y%m%d}_e007_{capital}'
                    rules = dict(target_transform=e007_target, additional_plans=e007_gold_plans)
                stats = ensure(comparison_panel, latest, gold=gold, calendar=calendar, capital=capital,
                               start=start, signals=signals, research_output=folder, **rules)
                nav = pd.read_parquet(folder/'daily_nav.parquet').set_index('date').value
            except (ValueError, OSError, KeyError) as exc:
                errors.append(f'{name} ¥{capital:,}：{exc}')
                continue
            primary = key == 'e007'
            axis.plot(nav.index, nav, label='E007' if primary else 'S002',
                      color=E007_COLOR if primary else '#75838c',
                      linewidth=2.3 if primary else 1.4, linestyle='-' if primary else '--',
                      zorder=3 if primary else 2)
            commission_cell = f"<td>¥{stats['fees']:,.2f}</td>" if show_commission else ''
            row_class = ' class="primary-row"' if primary else ''
            rows.append(f"<tr{row_class}><td>{name}</td><td>{escape(stats['end'])}</td><td>¥{capital:,}</td><td>¥{stats['final']:,.2f}</td>"
                        f"<td>¥{stats['final']-capital:+,.2f}</td><td>{stats['net_return']:+.2%}</td>"
                        f"{commission_cell}<td>{stats['max_drawdown']:.2%}</td></tr>")
            period = 'Y' if start == HISTORY_START else 'M'
            account_label = f'{name} ¥{capital:,}'
            period_balance = nav.groupby(nav.index.to_period(period)).last()
            balances[account_label] = period_balance
            period_returns[account_label] = period_balance / period_balance.shift(fill_value=capital) - 1
            fields = [('cagr','年化收益','.2%'),('volatility','年化波动','.2%'),('sharpe','夏普','.2f'),
                      ('alpha','年化 Alpha','.2%'),('beta','Beta','.2f'),('turnover','区间换手','.2%'),
                      ('rebalance_days','实际调仓日','d'),('orders','成交笔数','d'),('fees','累计佣金',',.2f'),('recovery_trading_days','谷底至修复（交易日）','d')]
            values = [format(int(stats[k]) if spec=='d' else stats[k], spec)
                      if stats[k] is not None else '—' for k, _, spec in fields]
            if stats['max_drawdown'] == 0:
                values[-1] = '无回撤'
            elif stats['recovery_trading_days'] is None:
                values[-1] = f"未修复（已观察 {stats['unrecovered_observation_days']} 日）"
            if not stats['rf_complete']:
                errors.append(f'{name} ¥{capital:,} 的无风险利率覆盖不足，相关指标留空。')
            details.append([f'{name} ¥{capital:,}', *values])
        if axis.lines:
            axis.legend()
    notes = ''.join(f'<p class="muted">{escape(error)}</p>' for error in dict.fromkeys(errors))
    if not rows:
        plt.close(fig)
        return f'<section><h2>{title}</h2>{notes}</section>'
    month_end = pd.DataFrame(balances).T.map(lambda value: f'¥{value:,.2f}' if pd.notna(value) else '—')
    metrics = pd.DataFrame(details, columns=['账户', *(label for _,label,_ in fields)]).to_html(index=False)
    balance_label = '逐年余额与完整指标' if start == HISTORY_START else '逐月余额与完整指标'
    return_detail = ''
    if expanded:
        returns = pd.DataFrame(period_returns).T.map(lambda value: f'{value:+.2%}' if pd.notna(value) else '—')
        return_detail = f'<h3>逐月净收益</h3><div class="table-scroll">{returns.to_html()}</div>'
    open_detail = ' open' if expanded else ''
    commission_heading = '<th>累计佣金</th>' if show_commission else ''
    return (f'<section><h2>{title}</h2><p>请求起点 {start.date()}，从现金起步，至 {latest.date()} 按市值计价。'
            '佣金万五、每笔最低 5 元、ETF 印花税为零、100 份整手。</p>'
            '<table><thead><tr><th>策略</th><th>估值截止</th><th>本金</th><th>期末净值</th><th>净盈亏</th>'
            f'<th>净收益</th>{commission_heading}<th>最大回撤</th></tr></thead><tbody>{"".join(rows)}</tbody></table>'
            f'{figure_html(fig, "策略人民币资金曲线")}{notes}'
            f'<details{open_detail}><summary>{balance_label}</summary><p>未结束区间显示截至估值日的结果。</p>'
            f'{return_detail}<h3>期末余额</h3><div class="table-scroll">{month_end.to_html()}</div>'
            f'<h3>完整指标</h3><div class="table-scroll">{metrics}</div></details></section>')


def trade_instructions(target, key):
    """Describe one strategy independently for both HTML and text reports."""
    timing = target.get('trade_review')
    if not timing:
        return []
    if timing['historical']:
        return ['历史行情复核，交易计划供查阅。']
    day = timing['date']
    model = target.get(key)
    if not model:
        return [target.get(f'{key}_error', '本期信号暂不可用。')]
    exits = model.get('exits', [])
    sells = [code for event in exits if event['date'] == day for code in event['codes']]
    monthly = day == target.get('entry_date')
    before_close = timing['before_close']
    assumed = target.get('assume_empty', True)
    if day == target.get('next_rebalance_date') and not monthly and before_close:
        messages = ['月末信号尚未确认，请更新行情后再复核。']
    elif (monthly or sells) and not before_close:
        messages = ['今日计划成交时点已过，请核对成交记录。']
    elif monthly:
        if model['targets']:
            picks = '、'.join(f"{row['code']} {row['target_weight']:.0%}" for row in model['targets'])
            messages = [f'今日收盘月度目标：{picks}。' + ('空仓账户据此复核拟买入份额。' if assumed else '按实际持仓核对差额，先卖后买。')]
        else:
            messages = ['月度目标为现金。空仓账户保持现金。' if assumed else '月度目标为现金。若有持仓，今日收盘复核清出。']
    elif sells:
        messages = [f"今日收盘规则退出：{'、'.join(sells)}。" + ('空仓账户无需卖出。' if assumed else '若仍持有，复核卖出全部相应份额，所得留作现金。')]
    else:
        messages = ['今日无计划交易。']
    if monthly and before_close:
        detail = target.get(f'{key}_account_review')
        if detail and detail.get('status') == 'reference_only' and detail.get('same_day'):
            messages.extend(f"{item['action']} {item['code']} {item['name']}，参考差额 ¥{item['reference_value_difference']:+,.2f}"
                            for item in detail['items'] if item['action'] != '持有')
        elif detail and detail.get('status') == 'missing_reference_prices':
            messages.append('缺少参考价：'+'、'.join(detail['codes'])+'。')
        elif not assumed:
            messages.append('请核对当日实际持仓和可成交报价。')
    upcoming = next((event for event in exits if event['date'] > day), None)
    if upcoming:
        messages.append(f"{upcoming['date']} 收盘计划退出 {'、'.join(upcoming['codes'])}。")
    return messages


def trade_notice(target, allocation):
    timing = target.get('trade_review')
    if not timing:
        return ''
    day = timing['date']
    scheduled = day in (target.get('entry_date'), target.get('next_rebalance_date')) or any(
        event['date'] == day for event in (target.get('e007') or {}).get('exits', [])
    )
    style = ' trade-due' if scheduled and timing['before_close'] and not timing['historical'] else ''
    lines = ''.join(f'<p>{escape(message)}</p>' for message in trade_instructions(target, 'e007'))
    return (f'<section class="trade-notice primary{style}"><h2>E007 交易复核</h2>'
            f'<p class="muted">复核日期 {escape(day)}</p>{lines}{allocation}</section>')


def state_distance(target):
    view = target.get('threshold_observation')
    if view is None:
        return []
    messages = [f"临界距离（{view['date']} 收盘观察，仅供月内跟踪）"]
    if 'breadth' in view:
        n = view['representatives']
        rising = round(view['breadth'] * n)
        required = (7 * n + 9) // 10
        distance = (f'若代表池不变，还差 {required-rising} 个行业转正（至少 {required} 个）'
                    if rising < required else f'已达到行业分支门槛（至少 {required} 个）')
        messages.append(f'行业 · {rising}/{n} 上涨（{view["breadth"]:.2%}），{distance}。')
    else:
        messages.append('行业 · 当日广度暂不可核验。')
    if 'gold_code' in view:
        gaps = []
        for days in (20, 60):
            ret = view[f'gold{days}']
            if ret < 0:
                gaps.append(f'{days} 日距零 {-ret*100:.2f} 个百分点')
            elif ret == 0:
                gaps.append(f'{days} 日在零线')
        distance = '、'.join(gaps) + '，两窗都须严格为正' if gaps else '两窗均已转正'
        messages.append(f'黄金 {view["gold_code"]} · 20 日 {view["gold20"]:+.2%} / '
                        f'60 日 {view["gold60"]:+.2%}，{distance}。')
    else:
        messages.append('黄金 · 双窗收益暂不可核验。')
    return messages


def weekly_check_notice(target, calendar, latest):
    timing = target['trade_review']
    review = latest if timing['historical'] else pd.Timestamp(timing['date'])
    entry = pd.Timestamp(target['entry_date'])
    model = target['e007']
    if not model['targets'] or review < entry:
        return None
    after_close = timing['historical'] or not timing['before_close']
    exited = {code for event in model['exits']
              if pd.Timestamp(event['date']) < review or
              (after_close and pd.Timestamp(event['date']) == review)
              for code in event['codes']}
    if all(row['code'] in exited for row in model['targets']):
        return None
    for check, due in zip(calendar[:-1], calendar[1:], strict=True):
        if check < review or (check == review and after_close and latest >= check):
            continue
        if check.to_period('M') != entry.to_period('M') or due.to_period('M') != entry.to_period('M'):
            break
        if due.to_period('W') != check.to_period('W'):
            exited_by_check = {code for event in model['exits'] if pd.Timestamp(event['date']) <= check
                               for code in event['codes']}
            if all(row['code'] in exited_by_check for row in model['targets']):
                return None
            days = (check - review).days
            countdown = f'距今 {days} 个自然日' if days else '今天'
            if timing['historical']:
                countdown = f'距行情日 {days} 个自然日'
            return f'E007 下次周度双弱检查 · {check.date()} 收盘后（{countdown}，按策略持仓计划）。'
    return 'E007 下次周度双弱检查 · 本月暂无可确认的检查日，留意月度复核。'


def render_dashboard(target, panel, latest, *, comparison_panel=None, gold=None, calendar=None):
    assumed = target.get('assume_empty', True)
    state = '按空仓假设复核。' if assumed else '按提供的账户快照复核 E007。'
    replay = target.get('mode') == 'historical_replay'
    chart_panel = comparison_panel if comparison_panel is not None else panel
    reference = chart_panel.loc[chart_panel.date.eq(latest)].set_index('ts_code').close
    branch = '普涨追强' if target['branch']=='persistent_strength' else '低波五行业'
    notice = f"<p role='status'><strong>{escape(target['data_notice'])}</strong></p>" if target.get('data_notice') else ''
    distance = ''.join(f'<p>{escape(line)}</p>' for line in state_distance(target))
    weekly = target.get('e007_weekly_check')
    weekly_line = f'<p><strong>{escape(weekly)}</strong></p>' if weekly else ''

    def composition(model):
        exits = model.get('exits', [])
        exited = {code for event in exits if event['date'] <= str(latest.date()) for code in event['codes']}
        cash = 1 - sum(row['target_weight'] for row in model['targets'] if row['code'] not in exited)
        def quote(code):
            price = reference.get(code)
            return f'{price:.3f}' if pd.notna(price) else '—'
        rows = ''.join(
            f"<tr><td>{escape(row['code'])}</td><td>{escape(row['name'])}</td>"
            f"<td>{'退出' if row['code'] in exited else format(row['target_weight'], '.0%')}</td>"
            f"<td>{quote(row['code'])}</td></tr>"
            for row in model['targets']
        )
        if cash > 1e-6:
            rows += f'<tr><td>—</td><td>现金</td><td>{cash:.0%}</td><td>—</td></tr>'
        signals = ''.join(
            f"<li>{escape(event['date'])} 收盘退出：{escape('、'.join(event['codes']))}</li>" for event in exits
        )
        return ('<table><thead><tr><th>代码</th><th>标的</th><th>计划权重</th><th>参考收盘</th></tr></thead>'
                f'<tbody>{rows}</tbody></table>' + (f'<ul>{signals}</ul>' if signals else ''))
    def allocation(key):
        model = target.get(key)
        if not model:
            return ''
        branch_label = {'industry': '行业持仓 · 每周双弱复核', 'cash': '现金防守',
                        'gold': '黄金防守 · 每周双弱复核' if key == 'e007' else '黄金防守'}[model['branch']]
        return f'<h3>本月计划配置</h3><p>{branch_label}</p>{composition(model)}'

    performance = ''
    if calendar is not None:
        from etf_personal_backtest import HISTORY_START
        signals = {}
        year_start = pd.Timestamp(latest.year, 1, 1)
        sections = (
            simulation_comparison(comparison_panel,gold,calendar,latest,latest-pd.DateOffset(months=3),
                                  '近期表现 · 最近三个月',signals,show_commission=True),
            simulation_comparison(comparison_panel,gold,calendar,latest,year_start,
                                  f'{latest.year} 年回测 · 1 月 1 日起',signals,expanded=True),
            simulation_comparison(comparison_panel,gold,calendar,latest,HISTORY_START,
                                  '2020 年起连续回测',signals),
        )
        performance = f'<div id="performance" role="region" aria-label="策略业绩">{"".join(sections)}</div>'
    title = 'ETF 每日复核' if replay else E007_STRATEGY_NAME
    execution = (f'<section><h2>S001 · 历史归档回看</h2><p>{branch}</p>{composition(target)}</section>' if replay else
                 trade_notice(target, allocation('e007')))
    comparison = ''
    if not replay:
        s002 = allocation('candidate')
        if not s002:
            s002 = f"<p>{escape(target.get('candidate_error', '本期信号暂不可用。'))}</p>"
        comparison = f'<section><details><summary>{GOLD_STRATEGY_NAME} · 本月对照</summary>{s002}</details></section>'
    return page(f"""<header><h1>{title}</h1>
<p>{state} 看板用于人工复核。</p>
<p>行情截至 <b>{latest.date()}</b> · 信号 {target['signal_date']} · 本期月度执行日 {target.get('entry_date','—')} · 下次月度复核 {target.get('next_rebalance_date') or '待交易日历确认'}</p>
{notice}
<p>月末锁定广度 {target['breadth']:.2%} · {target['representatives']} 个行业代表 · 切换门槛 70%</p>
{distance}
{weekly_line}</header>
{execution}
{performance}
{comparison}
{strategy_guide(not replay)}""")
