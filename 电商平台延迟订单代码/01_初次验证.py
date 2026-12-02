"""初次验证：延迟送达订单 vs 准时订单的低评分率差异（快速版）。

这是整个分析的第一步，用于确认「问题是否真实存在」。
完整、可复现的统计见 02_完整统计与图表.py。
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, 'data')

orders = pd.read_csv(
    os.path.join(DATA_DIR, 'orders.csv'),
    parse_dates=['order_purchase_timestamp', 'order_approved_at',
                 'order_estimated_delivery_date', 'order_delivered_customer_date'])
reviews = pd.read_csv(os.path.join(DATA_DIR, 'reviews.csv'))

df = orders.merge(
    reviews[['order_id', 'review_score']].drop_duplicates('order_id'),
    on='order_id', how='inner')
df = df[df.order_status == 'delivered'].dropna(subset=['order_delivered_customer_date'])
df['delay_days'] = (
    df.order_delivered_customer_date - df.order_estimated_delivery_date
).dt.total_seconds() / 86400


def bucket(d):
    if d < 0:
        return '提前送达'
    if d == 0:
        return '准时送达'
    return '延迟送达'


df['bucket'] = df.delay_days.apply(bucket)
g = df.groupby('bucket').agg(
    订单数=('order_id', 'count'),
    平均评分=('review_score', 'mean'),
    低评分率=('review_score', lambda s: (s <= 2).mean())).round(4)
g['低评分率%'] = (g['低评分率'] * 100).round(1)
print('=== 三组送达情况对比 ===')
print(g)

late = df[df.delay_days > 0]
print('\n延迟订单数: %d | 占比: %.1f%%' % (len(late), 100 * len(late) / len(df)))
print('延迟订单中评分<=2:', (late.review_score <= 2).sum())
print('准时/提前订单中评分<=2:', (df[df.delay_days <= 0].review_score <= 2).sum())

# 按时长分档的初步观察
bins = [-10**9, 0, 3, 7, 10**9]
labels = ['准时/提前', '延迟1-3天', '延迟4-7天', '延迟>7天']
df['band'] = pd.cut(df.delay_days, bins=bins, labels=labels)
g2 = df.groupby('band', observed=True).agg(
    订单数=('order_id', 'count'),
    平均评分=('review_score', 'mean'),
    低评分率=('review_score', lambda s: (s <= 2).mean())).round(3)
g2['低评分率%'] = (g2['低评分率'] * 100).round(1)
print('\n=== 按延迟时长分档 ===')
print(g2)
