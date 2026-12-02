"""工单时间回放仿真：用真实 Olist 订单生成可交互原型所需的工单数据。

这不是效果验证，而是「种子数据 + 流程压测仿真」：
  - 延迟事实、订单字段、评分来自真实数据；
  - 分派 / 跟进 / 关闭 / 重开动作按规则仿真（固定 random_state=42，可复现）；
  - 回放当前时刻固定为 2018-06-01 06:00。

产出：analysis_output/tickets.json（500 笔工单，含状态机与跟进流水）。
"""
import os
import json
import pandas as pd
import numpy as np
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, 'data')
OUT_DIR = os.path.join(HERE, 'analysis_output')
os.makedirs(OUT_DIR, exist_ok=True)

rng = np.random.default_rng(42)
NOW = pd.Timestamp('2018-06-01 06:00:00')

orders = pd.read_csv(
    os.path.join(DATA_DIR, 'orders.csv'),
    parse_dates=['order_purchase_timestamp', 'order_estimated_delivery_date',
                 'order_delivered_customer_date'])
reviews = pd.read_csv(os.path.join(DATA_DIR, 'reviews.csv'))
customers = pd.read_csv(os.path.join(DATA_DIR, 'customers.csv'))
items = pd.read_csv(os.path.join(DATA_DIR, 'order_items.csv'))
sellers = pd.read_csv(os.path.join(DATA_DIR, 'sellers.csv'))

df = orders.merge(customers, on='customer_id', how='left')
df = df.merge(reviews[['order_id', 'review_score']].drop_duplicates('order_id'),
              on='order_id', how='left')
first_item = (items.sort_values(['order_id', 'order_item_id'])
              .groupby('order_id').first().reset_index()[['order_id', 'seller_id', 'price']])
df = df.merge(first_item, on='order_id', how='left')
df = df.merge(sellers[['seller_id', 'seller_state']], on='seller_id', how='left')

# 回放窗口：ETA 在 2018-04-10 ~ 2018-05-30 的延迟订单，抽 500 笔
d = df[(df.order_status == 'delivered') & df.order_delivered_customer_date.notna() &
       (df.order_delivered_customer_date > df.order_estimated_delivery_date) &
       (df.order_estimated_delivery_date >= '2018-04-10') &
       (df.order_estimated_delivery_date < '2018-05-31')].copy()
d['delay_days'] = (
    (d.order_delivered_customer_date - d.order_estimated_delivery_date)
    .dt.total_seconds() / 86400)
d = d.sample(500, random_state=7).copy().sort_values('order_estimated_delivery_date')

REPS = ['李客服', '赵客服', '陈客服', '刘客服']
CH = ['电话', '短信', 'IM']
RES_KEYS = ['已安抚', '承诺等待', '催办物流', '联系不上', '升级投诉', '协商补偿']
RES_P = [0.42, 0.20, 0.15, 0.10, 0.06, 0.07]
NOTES = {
    '已安抚': ['已向消费者致歉，告知包裹在途，消费者表示理解',
             '说明延迟原因并安抚，消费者情绪平稳', '电话沟通顺利，消费者同意继续等待'],
    '承诺等待': ['告知最新物流轨迹，承诺送达前再次提醒',
              '已承诺48小时内反馈物流进展', '消费者接受预计送达时间，约好回访'],
    '催办物流': ['已向物流承运方发起催办工单',
              '联系商家催促核查，等待回复', '承运方反馈包裹滞留转运中心，已催办'],
    '联系不上': ['电话未接通，已留言并发送短信',
              '两次拨打无人接听，明日再试', '消费者电话停机，已短信通知'],
    '升级投诉': ['消费者情绪激动，要求赔付，已升级主管',
              '差评风险高，升级处理', '消费者威胁向平台投诉，升级跟进'],
    '协商补偿': ['已按小额补偿流程发放优惠券',
              '协商赠送运费券，消费者同意撤诉', '补偿方案消费者已接受'],
}


def batch_scan_time(eta):
    """建单规则：超 ETA 24h 未签收，次日 06:00 批量扫描建单。"""
    t = eta + pd.Timedelta(hours=24)
    return t.normalize() + pd.Timedelta(hours=6)


tickets = []
for i, row in enumerate(d.itertuples()):
    created = batch_scan_time(row.order_estimated_delivery_date)
    if created >= NOW:
        continue
    delivered = row.order_delivered_customer_date
    closed = delivered <= NOW
    close_at = delivered if closed else None

    # 分派：90% 概率分派，签收过快则来不及分派
    assigned_at, assignee = None, None
    if rng.random() < 0.90:
        t = created + pd.Timedelta(hours=float(rng.uniform(0.5, 8)))
        if not (close_at is not None and t >= close_at - pd.Timedelta(minutes=30)):
            assigned_at, assignee = t, REPS[int(rng.integers(0, 4))]

    # 跟进：按 62% 在 10h 内 / 20% 在 10-22h / 10% 在 22-45h / 8% 无跟进
    followups = []
    if assigned_at is not None:
        r = rng.random()
        if r < 0.62:
            off = rng.uniform(0.3, 10)
        elif r < 0.82:
            off = rng.uniform(10, 22)
        elif r < 0.92:
            off = rng.uniform(22, 45)
        else:
            off = None
        if off is not None:
            t = assigned_at + pd.Timedelta(hours=float(off))
            limit = close_at if close_at is not None else NOW
            if t <= limit:
                ch = CH[int(rng.integers(0, 3))]
                res = str(rng.choice(RES_KEYS, p=RES_P))
                followups.append({
                    't': t.strftime('%Y-%m-%d %H:%M'), 'channel': ch, 'result': res,
                    'note': NOTES[res][int(rng.integers(0, 3))], 'by': assignee})
                # 30% 概率产生后续跟进
                if rng.random() < 0.30:
                    for _ in range(int(rng.choice([1, 1, 2]))):
                        t2 = t + pd.Timedelta(hours=float(rng.uniform(20, 70)))
                        if t2 > limit:
                            break
                        res2 = str(rng.choice(RES_KEYS, p=RES_P))
                        followups.append({
                            't': t2.strftime('%Y-%m-%d %H:%M'),
                            'channel': CH[int(rng.integers(0, 3))], 'result': res2,
                            'note': NOTES[res2][int(rng.integers(0, 3))], 'by': assignee})
                        t = t2

    # 复核重开：已关闭工单中约 5%
    reopen = closed and rng.random() < 0.05
    close_type = '签收自动关闭'
    if reopen:
        ro = close_at + pd.Timedelta(hours=float(rng.uniform(6, 24)))
        if ro < NOW - pd.Timedelta(hours=6):
            res = str(rng.choice(['升级投诉', '承诺等待'], p=[0.4, 0.6]))
            fu = ro + pd.Timedelta(hours=float(rng.uniform(2, 10)))
            followups.append({
                't': fu.strftime('%Y-%m-%d %H:%M'), 'channel': '电话', 'result': res,
                'note': '签收后消费者反馈问题，复核重开跟进', 'by': assignee or REPS[0]})
            nca = fu + pd.Timedelta(hours=float(rng.uniform(2, 12)))
            if nca <= NOW:
                close_at, close_type = nca, '复核解决后手动关闭'
            else:
                closed, close_at, close_type, reopen = False, None, '签收自动关闭', False

    status = '已关闭' if closed else ('待分派' if assigned_at is None else '处理中')
    tickets.append({
        'id': 'WO' + str(180410 + i),
        'orderId': row.order_id[:10] + '…',
        'city': str(row.customer_city).title(),
        'state': row.customer_state,
        'seller': 'S-' + str(row.seller_id)[:6] if isinstance(row.seller_id, str) else 'S-未知',
        'sellerState': row.seller_state if isinstance(row.seller_state, str) else '—',
        'purchase': row.order_purchase_timestamp.strftime('%Y-%m-%d %H:%M'),
        'eta': row.order_estimated_delivery_date.strftime('%Y-%m-%d'),
        'etaFull': row.order_estimated_delivery_date.strftime('%Y-%m-%d') + ' 00:00',
        'created': created.strftime('%Y-%m-%d %H:%M'),
        'delivered': delivered.strftime('%Y-%m-%d') if closed else None,
        'delayDays': round(float(row.delay_days), 1),
        'price': round(float(row.price), 2) if row.price == row.price else 0,
        'assignee': assignee,
        'assignedAt': assigned_at.strftime('%Y-%m-%d %H:%M') if assigned_at is not None else None,
        'status': status,
        'followups': followups,
        'closedAt': close_at.strftime('%Y-%m-%d %H:%M') if closed else None,
        'closeType': close_type if closed else None,
        'score': int(row.review_score) if (closed and row.review_score == row.review_score) else None,
        'reopened': bool(reopen),
    })

print('工单数:', len(tickets), '| 状态分布:', dict(Counter(t['status'] for t in tickets)))
overdue = sum(1 for t in tickets if t['status'] == '待分派' and
              (NOW - pd.Timestamp(t['created'])).total_seconds() / 3600 > 24)
print('超24h未分派:', overdue)
n = len(tickets)
in24 = sum(1 for t in tickets if t['followups'] and
           (pd.Timestamp(t['followups'][0]['t']) - pd.Timestamp(t['created']))
           <= pd.Timedelta(hours=24))
in48 = sum(1 for t in tickets if t['followups'] and
           (pd.Timestamp(t['followups'][0]['t']) - pd.Timestamp(t['created']))
           <= pd.Timedelta(hours=48))
print('24h首次跟进率: %.1f%% | 48h: %.1f%%' % (100 * in24 / n, 100 * in48 / n))
print('零跟进单量:', sum(1 for t in tickets if not t['followups']))

json.dump(tickets, open(os.path.join(OUT_DIR, 'tickets.json'), 'w'),
          ensure_ascii=False)
print('已写出:', os.path.join(OUT_DIR, 'tickets.json'))
