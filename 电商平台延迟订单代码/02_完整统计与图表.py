"""核心分析：Olist 延迟订单全量统计 + 显著性检验 + 4 张图表。

产出：
  analysis_output/stats.json      全部统计结果
  analysis_output/fig1_low_rate.png  送达情况与低评分率
  analysis_output/fig2_dose.png      延迟时长剂量效应
  analysis_output/fig3_dist.png      两组评分分布
  analysis_output/fig4_monthly.png   月度趋势（已修正数据边界）

"""
import os
import json
import math
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, 'data')
OUT_DIR = os.path.join(HERE, 'analysis_output')
os.makedirs(OUT_DIR, exist_ok=True)

# ---- 中文字体：优先使用 Matplotlib 找到的系统字体 ----
FONT_FAMILIES = [
    'Noto Sans CJK SC', 'Microsoft YaHei', 'Noto Sans SC', 'PingFang SC',
    'Source Han Sans SC', 'Noto Sans CJK JP', 'WenQuanYi Micro Hei', 'SimHei', 'SimSun',
]
LINUX_FONT_FILES = [
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
    '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc',
]
installed_fonts = {font.name for font in font_manager.fontManager.ttflist}
chart_fonts = [name for name in FONT_FAMILIES if name in installed_fonts]
if not chart_fonts:
    font_path = next((path for path in LINUX_FONT_FILES if os.path.isfile(path)), None)
    if font_path is None:
        raise SystemExit('未找到可用的中文绘图字体。请安装 Noto Sans CJK SC 后重新运行。')
    font_manager.fontManager.addfont(font_path)
    chart_fonts.append(font_manager.FontProperties(fname=font_path).get_name())
plt.rcParams['font.family'] = chart_fonts + ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 11
plt.rcParams.update({
    'axes.edgecolor': '#dbe2ea', 'axes.linewidth': .8,
    'grid.color': '#eef2f7', 'grid.linewidth': .8,
    'figure.facecolor': 'white', 'axes.axisbelow': True,
})

# ================= 1. 读取数据与口径 =================
orders = pd.read_csv(
    os.path.join(DATA_DIR, 'orders.csv'),
    parse_dates=['order_purchase_timestamp', 'order_estimated_delivery_date',
                 'order_delivered_customer_date'])
reviews = pd.read_csv(os.path.join(DATA_DIR, 'reviews.csv'))
customers = pd.read_csv(os.path.join(DATA_DIR, 'customers.csv'))
items = pd.read_csv(os.path.join(DATA_DIR, 'order_items.csv'))

delivered_all = orders[
    (orders.order_status == 'delivered') &
    orders.order_delivered_customer_date.notna()]
rv = reviews[['order_id', 'review_score']].drop_duplicates('order_id')
df = delivered_all.merge(rv, on='order_id', how='inner').copy()
df['delay'] = (
    df.order_delivered_customer_date - df.order_estimated_delivery_date
).dt.total_seconds() / 86400
df = df.merge(customers[['customer_id', 'customer_state']], on='customer_id', how='left')
first = (items.sort_values(['order_id', 'order_item_id'])
         .groupby('order_id').first().reset_index()[['order_id', 'price']])
df = df.merge(first, on='order_id', how='left')


def desc(mask):
    s = df.loc[mask, 'review_score']
    return {
        'n': int(len(s)),
        'avg': round(float(s.mean()), 2),
        'low': round(float((s <= 2).mean() * 100), 1),
        'dist': [round(float((s == k).mean() * 100), 1) for k in range(1, 6)],
    }


# ================= 2. 核心统计 =================
ontime, late = df.delay <= 0, df.delay > 0
o, l = desc(ontime), desc(late)

S = {}
S['source'] = {
    'dataset': 'Olist Brazilian E-Commerce Public Dataset (olist/work-at-olist-data)',
    'time_min': str(df.order_purchase_timestamp.min().date()),
    'time_max': str(df.order_purchase_timestamp.max().date()),
    'delivered_all': int(len(delivered_all)),
    'with_review': int(len(df)),
    'coverage': round(100 * len(df) / len(delivered_all), 1),
}
S['overall'] = {
    'total': int(len(df)), 'ontime': o, 'late': l,
    'late_rate': round(100 * late.mean(), 1),
    'ratio': round(l['low'] / o['low'], 1),
    'avg_gap': round(o['avg'] - l['avg'], 2),
}

# 两比例 z 检验 + 95% 置信区间
p1, p0 = l['low'] / 100, o['low'] / 100
n1, n2 = l['n'], o['n']
se = math.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n2)
d = p1 - p0
S['significance'] = {
    'diff_pp': round(100 * d, 1),
    'ci95': [round(100 * (d - 1.96 * se), 1), round(100 * (d + 1.96 * se), 1)],
    'z': round(d / se, 1),
    'p': '<0.001（正态近似）',
}

# 延迟时长分档（剂量效应）
labels = ['准时/提前', '延迟1-3天', '延迟4-7天', '延迟>7天']
df['band'] = pd.cut(df.delay, [-1e9, 0, 3, 7, 1e9], labels=labels, right=True)
S['bands'] = [{'label': str(b), **desc(df.band == b)} for b in labels]
fine = [(-1e9, 0, '准时/提前'), (0, 1, '延迟≤1天'), (1, 3, '延迟1-3天'),
        (3, 7, '延迟3-7天'), (7, 14, '延迟7-14天'), (14, 1e9, '延迟>14天')]
S['fine'] = [{'label': nm, **desc((df.delay > lo) & (df.delay <= hi))}
             for lo, hi, nm in fine]

# 月度趋势
df['month'] = df.order_delivered_customer_date.dt.to_period('M').astype(str)
mo = []
for m, g in df.groupby('month'):
    lg = g[g.delay > 0]
    mo.append({
        'month': m, 'n': int(len(g)),
        'late_rate': round(100 * (g.delay > 0).mean(), 1),
        'late_low': round(100 * (lg.review_score <= 2).mean(), 1) if len(lg) > 30 else None,
    })
S['monthly'] = mo

# 地域分层（样本量 ≥ 800）
st = (df.groupby('customer_state')
      .agg(n=('order_id', 'count'), late=('delay', lambda s: (s > 0).mean() * 100))
      .query('n>=800'))
st['late_rate'] = st.late.round(1)
S['states'] = {
    'top': [{'state': i, 'n': int(r.n), 'late_rate': float(r.late_rate)}
            for i, r in st.sort_values('late_rate', ascending=False).head(5).iterrows()],
    'bottom': [{'state': i, 'n': int(r.n), 'late_rate': float(r.late_rate)}
               for i, r in st.sort_values('late_rate').head(5).iterrows()],
}

# 客单价分层
df['pband'] = pd.cut(df.price, [0, 50, 100, 200, 500, 1e9],
                     labels=['<50', '50-100', '100-200', '200-500', '>500'])
S['price'] = [{'band': str(b), **desc(df.pband == b)}
              for b in ['<50', '50-100', '100-200', '200-500', '>500']]

# 商业量级估算
lr = late.mean()
S['business'] = {
    'per1000_late': round(1000 * lr, 0),
    'low_if_late': round(1000 * lr * p1, 1),
    'low_if_ontime': round(1000 * lr * p0, 1),
    'excess': round(1000 * lr * (p1 - p0), 1),
    'recover_if_40pct': round(1000 * lr * (p1 - 0.40), 1),
}

json.dump(S, open(os.path.join(OUT_DIR, 'stats.json'), 'w'),
          ensure_ascii=False, indent=1)

print('=== 核心统计 ===')
print(json.dumps({k: S[k] for k in ['source', 'overall', 'significance', 'business']},
                 ensure_ascii=False, indent=1))
print('\nBANDS:', [(b['label'], b['n'], b['low']) for b in S['bands']])
print('FINE:', [(f['label'], f['n'], f['low']) for f in S['fine']])
print('STATES top:', [(s['state'], s['late_rate']) for s in S['states']['top'][:3]])

# ================= 3. 图表 =================
NAVY, RED, TEAL = '#1d4ed8', '#dc2626', '#0d9488'


def style(ax):
    ax.grid(True, axis='y')
    ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, name), bbox_inches='tight')
    plt.close(fig)


# 图1 低评分率对比
fig, ax = plt.subplots(figsize=(7.4, 4.2), dpi=160); style(ax)
bars = ax.bar(['准时/提前送达', '延迟送达'], [o['low'], l['low']],
              width=.44, color=[TEAL, RED], zorder=3)
for b, x in zip(bars, [o['low'], l['low']]):
    ax.text(b.get_x() + b.get_width() / 2, x + 1.4, f'{x}%',
            ha='center', fontsize=14, fontweight='bold')
ax.set_ylim(0, 66)
ax.set_ylabel('低评分率（评分 ≤ 2 星，%）')
ax.set_title('图 1　送达情况与低评分率', fontsize=13, fontweight='bold', pad=12)
sg = S['significance']
ax.text(.5, -.20,
        f"准时/提前 n={o['n']:,}　延迟 n={l['n']:,}　"
        f"差异 {sg['diff_pp']} 个百分点（95%CI {sg['ci95'][0]}~{sg['ci95'][1]}）",
        transform=ax.transAxes, ha='center', fontsize=9, color='#64748b')
save(fig, 'fig1_low_rate.png')

# 图2 剂量效应
fig, ax = plt.subplots(figsize=(8.4, 4.5), dpi=160); style(ax)
B = S['bands']
bl = [f"{b['label']}\n(n={b['n']:,})" for b in B]
bv = [b['low'] for b in B]
bars = ax.bar(bl, bv, width=.52, color=[TEAL, '#f59e0b', '#ea580c', RED], zorder=3)
for b, x in zip(bars, bv):
    ax.text(b.get_x() + b.get_width() / 2, x + 1.6, f'{x}%',
            ha='center', fontsize=12.5, fontweight='bold')
ax.set_ylim(0, 92)
ax.set_ylabel('低评分率（%）')
ax.tick_params(axis='x', labelsize=9.5)
ax.set_title('图 2　延迟时长与低评分率：明显的剂量效应',
             fontsize=13, fontweight='bold', pad=12)
save(fig, 'fig2_dose.png')

# 图3 评分分布
fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=160); style(ax)
x = np.arange(5); w = .36
ax.bar(x - w/2, o['dist'], w, label=f"准时/提前 (n={o['n']:,})", color=TEAL, zorder=3)
ax.bar(x + w/2, l['dist'], w, label=f"延迟 (n={l['n']:,})", color=RED, zorder=3)
for i, (a, b) in enumerate(zip(o['dist'], l['dist'])):
    ax.text(i - w/2, a + .8, f'{a}', ha='center', fontsize=8.5)
    ax.text(i + w/2, b + .8, f'{b}', ha='center', fontsize=8.5)
ax.set_xticks(x)
ax.set_xticklabels(['1 星', '2 星', '3 星', '4 星', '5 星'])
ax.set_ylabel('占该组订单比例（%）')
ax.set_ylim(0, 72)
ax.legend(frameon=False, fontsize=10)
ax.set_title('图 3　两组订单的评分分布', fontsize=13, fontweight='bold', pad=12)
save(fig, 'fig3_dist.png')

# 图4 月度趋势（剔除数据集末期边界异常月份）
mm = [m for m in S['monthly']
      if '2017-03' <= m['month'] <= '2018-08' and m['late_low'] is not None]
fig, ax = plt.subplots(figsize=(9, 4.4), dpi=160); style(ax)
xs = [m['month'] for m in mm]
ax.plot(xs, [m['late_rate'] for m in mm], marker='o', ms=4, lw=2,
        color=NAVY, label='延迟订单占比', zorder=3)
ax2 = ax.twinx()
ax2.plot(xs, [m['late_low'] for m in mm], marker='s', ms=4, lw=2,
         color=RED, label='延迟订单低评分率', zorder=3)
ax2.grid(False)
ax.set_ylabel('延迟订单占比（%）', color=NAVY)
ax2.set_ylabel('延迟订单低评分率（%）', color=RED)
ax.set_ylim(0, 22); ax2.set_ylim(0, 85)
ax.set_xticks(range(0, len(xs), 2))
ax.set_xticklabels([xs[i] for i in range(0, len(xs), 2)],
                   rotation=35, ha='right', fontsize=8.5)
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc='upper left', frameon=False, fontsize=9, ncol=2)
ax.set_title('图 4　月度延迟率与延迟订单低评分率（2017-03 至 2018-08）',
             fontsize=13, fontweight='bold', pad=12)
save(fig, 'fig4_monthly.png')

print('\n图表已生成:', [f for f in os.listdir(OUT_DIR) if f.endswith('.png')])
