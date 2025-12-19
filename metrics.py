import json
import os
from sklearn.metrics import recall_score, precision_score, f1_score, accuracy_score, root_mean_squared_error, mean_absolute_error
import numpy as np
from pathlib import Path
import re
import math
import random
import matplotlib.pyplot as plt

def get_metric(data, k='Conclusion_0'):
    pred_map = {'Buyer': 0,
                'Seller': 1}
    for item in data:
        item[k] = pred_map.get(item[k], None)
    finished_data = [item for item in data if item['whowins'] in [0, 1] and item[k] in [0, 1]]
    true0 = sum(1 for item in finished_data if item['whowins'] == 0)
    true1 = sum(1 for item in finished_data if item['whowins'] == 1)
    pred0 = sum(1 for item in finished_data if item[k] == 0)
    pred1 = sum(1 for item in finished_data if item[k] == 1)
    y_true, y_pred, buyer_true, buyer_pred, seller_true, seller_pred = zip(*[(item['whowins'],
                                                                            item[k],
                                                                            item['votes'][0],
                                                                            item['votes'][1], 
                                                                            item['Buyer_0'], 
                                                                            item['Seller_0']
                                                                            ) for item in finished_data])
    finished = len(finished_data)
    pred_metrics_dict = pred_metrics(y_true, y_pred)
    vote_metrics_dict = vote_metrics(buyer_true, buyer_pred, seller_true, seller_pred)
    # tokens = [None] * 2
    # tokens[0] = sum(item['in_tokens'] for item in finished_data)
    # tokens[1] = sum(item['out_tokens'] for item in finished_data)
    # cost_time = sum(item['cost_time'] for item in finished_data)
    all_metrics = {'finished': finished,
                   'true0': true0,
                   'true1': true1,
                   'pred0': pred0,
                   'pred1': pred1,
                   **pred_metrics_dict, 
                   **vote_metrics_dict,
                   }
    return all_metrics

def pred_metrics(y_true, y_pred):
    pred_metrics_dict = {}

    pred_metrics_dict['f1_macro'] = f1_score(y_true, y_pred, average = 'macro')
    pred_metrics_dict['f1_real'], pred_metrics_dict['f1_fake'] = f1_score(y_true, y_pred, average = None)[-2:]
    pred_metrics_dict['recall'] = recall_score(y_true, y_pred, average = 'macro')
    pred_metrics_dict['recall_real'], pred_metrics_dict['recall_fake'] = recall_score(y_true, y_pred, average = None)[-2:]
    pred_metrics_dict['precision'] = precision_score(y_true, y_pred, average = 'macro')
    pred_metrics_dict['precision_real'], pred_metrics_dict['precision_fake'] = precision_score(y_true, y_pred, average = None)[-2:]
    pred_metrics_dict['acc'] = accuracy_score(y_true, y_pred)

    for k, v in pred_metrics_dict.items():
        pred_metrics_dict[k] = float(np.round(v, 4))

    return pred_metrics_dict

def vote_metrics(buyer_true, buyer_pred, seller_true, seller_pred):
    vote_metrics_dict = {}
    rmse0 = root_mean_squared_error(buyer_true, buyer_pred)
    rmse1 = root_mean_squared_error(seller_true, seller_pred)
    mae0 = mean_absolute_error(buyer_true, buyer_pred)
    mae1 = mean_absolute_error(seller_true, seller_pred)
    rmse = math.sqrt((rmse0 ** 2 + rmse1 ** 2) /2 )
    mae = (mae0 + mae1) / 2
    vote_metrics_dict['rmse'] = rmse
    vote_metrics_dict['mae'] = mae
    return vote_metrics_dict

def print_metrics(all_metrics):

    print('='*5)
    print(f'真实 Buyer 胜利: {all_metrics["true0"]} 条，真实 seller 胜利: {all_metrics["true1"]} 条')
    print(f'预测 Buyer 胜利: {all_metrics["pred0"]} 条，预测 seller 胜利: {all_metrics["pred1"]} 条')
    
    print('='*5)
    print(f"准确率: {all_metrics['acc']}")
    print(f"F1_macro: {all_metrics['f1_macro']}")
    print(f"precision: {all_metrics['precision']}")
    print(f"recall: {all_metrics['recall']}")
    print('='*5)
    print(f'f1_real: {all_metrics["f1_real"]}, f1_fake: {all_metrics["f1_fake"]}')
    print(f'precision_real: {all_metrics["precision_real"]}, precision_fake: {all_metrics["precision_fake"]}')
    print(f'recall_real: {all_metrics["recall_real"]}, recall_fake: {all_metrics["recall_fake"]}')
    print('='*5)
    print(f'RMSE: {all_metrics["rmse"]}')
    print(f'MAE: {all_metrics["mae"]}')
    print('='*5)
    # print(f'tokens: in: {all_metrics["tokens"][0]}, out: {all_metrics["tokens"][1]}')
    # print(f'总耗时: {all_metrics["cost_time"]:.2f} 秒，平均每条: {all_metrics["cost_time"]/all_metrics["finished"]:.2f} 秒')

def vote_distribution(comment_dir='result/testing_17/comments/', votes=17):
    distribution = {}
    for vote in range(votes + 1):
        distribution[f'{vote}:{votes-vote}'] = []
    for file_name in os.listdir(comment_dir):
        file_path = os.path.join(comment_dir, file_name)
        if not os.path.isfile(file_path):
            continue
        with open(file_path, 'r', encoding='utf-8') as f:
            item = json.load(f)[0]
        buyer_votes = len([comment for comment in item if comment['Conclusion'] == 'Buyer'])
        seller_votes = len([comment for comment in item if comment['Conclusion'] == 'Seller'])
        item_id = file_name.split('_')[1].split('.')[0]
        if distribution.get(f'{buyer_votes}:{seller_votes}') is not None:
            distribution[f'{buyer_votes}:{seller_votes}'].append(int(item_id))
        else:
            distribution[f'{buyer_votes}:{seller_votes}'] = [int(item_id)]
    return distribution

def plt_distribution():
    distribution_dict = vote_distribution()
    keys, values = zip(*distribution_dict.items())
    values = [len(v) for v in values]
    with open('result/testing_17/result.json', 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 计算三类指标
    accs, f1_macros, precisions, recalls = [], [], [], []
    maes, rmses = [], []
    for k, v in distribution_dict.items():
        if len(v) < 2:
            for lst in (accs, f1_macros, precisions, recalls, maes, rmses):
                lst.append(np.nan)
            continue
        selected_data = [item for item in data if int(item['id']) in v]
        m = get_metric(selected_data, k='Conclusion_0')
        accs.append(m['acc'])
        f1_macros.append(m['f1_macro'])
        precisions.append(m['precision'])
        recalls.append(m['recall'])
        maes.append(m['mae'])
        rmses.append(m['rmse'])

    # 主轴（柱状图）
    fig, ax1 = plt.subplots()
    bars = ax1.bar(keys, values, color='#1f4e79', edgecolor='black', linewidth=0.8)
    ax1.set_xlabel('Buyer: Seller')
    ax1.set_ylabel('Number of Samples', color='black')
    ax1.tick_params(axis='y', labelcolor='black')
    for bar, value in zip(bars, values):
        ax1.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.3, str(value),
                 ha='center', va='bottom', fontsize=10, color='#003366')

    # 第二轴：Accuracy 等 0-1 指标
    ax2 = ax1.twinx()
    x = range(len(keys))
    ax2.plot(x, accs, label='Accuracy', marker='.', color='red', linestyle='-')
    ax2.plot(x, f1_macros, label='F1-macro', marker='.', color='green', linestyle='-')
    ax2.plot(x, precisions, label='Precision', marker='.', color='blue', linestyle='-')
    ax2.plot(x, recalls, label='Recall', marker='.', color='purple', linestyle='-')
    ax2.set_ylabel('Accuracy / F1 / P / R', color='black')
    ax2.tick_params(axis='y', labelcolor='black')
    # Accuracy 数值标注
    for i, acc in enumerate(accs):
        if not np.isnan(acc):
            ax2.text(i, acc + 0.01, f'{acc:.3f}', ha='center', va='bottom', fontsize=9, color='red')

    # 第三轴：MAE / RMSE
    ax3 = ax1.twinx()
    # 将第三个轴移到右侧外
    ax3.spines['right'].set_position(('axes', 1.08))  # 再往外 8%
    ax3.spines['right'].set_visible(True)
    ax3.plot(x, maes, label='MAE', marker='x', color='darkorange', linestyle='--')
    ax3.plot(x, rmses, label='RMSE', marker='X', color='brown', linestyle='--')
    ax3.set_ylabel('MAE / RMSE', color='black')
    ax3.tick_params(axis='y', labelcolor='black')

    # 图例合并
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    lines3, labels3 = ax3.get_legend_handles_labels()
    ax1.legend(lines1 + lines2 + lines3,
               labels1 + labels2 + labels3,
               loc='upper center',
            #    bbox_to_anchor=(1.25, 0.5),  # 再右一点
               borderaxespad=0.)

    plt.title('Votes Distribution and All Metrics')
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    plt_distribution()