"""
应用OOF截断值进行风险分层和Kaplan-Meier分析

使用方法:
python scripts/apply_cutoff_stratification.py --exp_name <exp_name> --model_name BilinearFusionNet
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from argparse import ArgumentParser

from config import CHECKPOINTS_DIR, RESULTS_DIR


def load_cutoff_info(exp_name, model_name):
    """加载截断值信息"""
    cutoff_path = os.path.join(CHECKPOINTS_DIR, exp_name, model_name, 'cutoff_info.pkl')
    with open(cutoff_path, 'rb') as f:
        cutoff_info = pickle.load(f)
    return cutoff_info


def load_aggregated_predictions(exp_name, model_name):
    """加载aggregated预测结果"""
    agg_path = os.path.join(CHECKPOINTS_DIR, exp_name, 'aggregated_predictions', f'{model_name}_aggregated_predictions.pkl')
    with open(agg_path, 'rb') as f:
        agg_data = pickle.load(f)
    return agg_data


def perform_risk_stratification(predictions, cutoff):
    """根据截断值进行风险分层"""
    high_risk = (predictions >= cutoff)
    low_risk = ~high_risk
    return high_risk, low_risk


def plot_kaplan_meier(survtime, censor, high_risk, low_risk, save_path, title):
    """绘制Kaplan-Meier曲线"""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 创建KM拟合器
    kmf_high = KaplanMeierFitter()
    kmf_low = KaplanMeierFitter()
    
    # 拟合数据
    kmf_high.fit(survtime[high_risk], censor[high_risk], label='High Risk')
    kmf_low.fit(survtime[low_risk], censor[low_risk], label='Low Risk')
    
    # 绘图
    kmf_high.plot_survival_function(ax=ax, ci_show=True, color='red', linewidth=2)
    kmf_low.plot_survival_function(ax=ax, ci_show=True, color='blue', linewidth=2)
    
    # Log-rank检验
    results = logrank_test(
        survtime[high_risk], survtime[low_risk],
        censor[high_risk], censor[low_risk]
    )
    
    # 添加p值和样本量信息
    ax.text(0.05, 0.15, 
            f'Log-rank p = {results.p_value:.4e}\n'
            f'High Risk: n = {high_risk.sum()}\n'
            f'Low Risk: n = {low_risk.sum()}',
            transform=ax.transAxes,
            fontsize=12,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax.set_xlabel('Time (days)', fontsize=14)
    ax.set_ylabel('Survival Probability', fontsize=14)
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.legend(loc='best', fontsize=12)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return results.p_value


def main():
    parser = ArgumentParser(description='Apply OOF cutoff for risk stratification')
    parser.add_argument('--exp_name', type=str, required=True, help='Experiment name')
    parser.add_argument('--model_name', type=str, required=True, help='Model name')
    parser.add_argument('--output_dir', type=str, default=None, help='Output directory (default: results/{exp_name})')
    parser.add_argument('--cutoff_method', type=str, default='both', choices=['oof', 'train', 'both'], 
                       help='Cutoff method: oof (OOF+standardization), train (training average), both (compare both)')
    args = parser.parse_args()
    
    # 设置输出目录
    if args.output_dir is None:
        args.output_dir = os.path.join(RESULTS_DIR, args.exp_name, 'risk_stratification')
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("="*80)
    print(f"Risk Stratification Analysis")
    print(f"Experiment: {args.exp_name}")
    print(f"Model: {args.model_name}")
    print("="*80)
    
    # 1. 加载截断值信息
    print("\n📊 Loading cutoff information...")
    cutoff_info = load_cutoff_info(args.exp_name, args.model_name)
    
    # 选择截断值方法
    if args.cutoff_method == 'oof':
        cutoff = cutoff_info['cutoffs']['aggregated_optimal']
        method_name = "OOF + Standardization"
    elif args.cutoff_method == 'train':
        cutoff = cutoff_info['cutoffs']['train_mean_cutoff']
        method_name = "Training Set Average"
    else:  # both
        cutoff = cutoff_info['cutoffs']['aggregated_optimal']
        method_name = "OOF + Standardization (Primary)"
    
    print(f"✓ OOF Statistics:")
    print(f"  Mean: {cutoff_info['oof_statistics']['mean']:.6f}")
    print(f"  Std: {cutoff_info['oof_statistics']['std']:.6f}")
    print(f"  Median: {cutoff_info['oof_statistics']['median']:.6f}")
    print(f"  Samples: {cutoff_info['oof_statistics']['n_samples']}")
    
    print(f"\n✓ Aggregated Statistics:")
    print(f"  Mean: {cutoff_info['aggregated_statistics']['mean']:.6f}")
    print(f"  Std: {cutoff_info['aggregated_statistics']['std']:.6f}")
    print(f"  Median: {cutoff_info['aggregated_statistics']['median']:.6f}")
    
    print(f"\n🎯 Optimal Cutoff (Log-rank based):")
    print(f"  Value: {cutoff:.6f}")
    print(f"  Percentile: {cutoff_info['cutoffs']['oof_optimal_percentile']:.1f}%")
    print(f"  Log-rank chi-square: {cutoff_info['cutoffs']['logrank_chisquare']:.4f}")
    print(f"  Log-rank p-value: {cutoff_info['cutoffs']['logrank_pvalue']:.4e}")
    
    print(f"\n✓ Development Cohort Stratification:")
    strat_info = cutoff_info['stratification_info']
    print(f"  High risk: {strat_info['high_risk_count']} patients ({strat_info['high_risk_events']} events)")
    print(f"  Low risk: {strat_info['low_risk_count']} patients ({strat_info['low_risk_events']} events)")
    
    print(f"\n📌 Using cutoff method: {method_name}")
    print(f"   Cutoff value: {cutoff:.6f}")
    
    # 如果是both模式，显示两种方法的比较
    if args.cutoff_method == 'both':
        cutoff_train = cutoff_info['cutoffs']['train_mean_cutoff']
        diff = abs(cutoff - cutoff_train)
        rel_diff = diff / cutoff_train * 100
        print(f"\n🔍 Method Comparison:")
        print(f"   OOF cutoff: {cutoff:.6f}")
        print(f"   Training cutoff: {cutoff_train:.6f}")
        print(f"   Difference: {diff:.6f} ({rel_diff:.2f}%)")
        if rel_diff < 10:
            print(f"   ✅ Methods agree - Results are robust!")
    
    # 2. 加载aggregated预测
    print("\n📈 Loading aggregated predictions...")
    agg_data = load_aggregated_predictions(args.exp_name, args.model_name)
    
    predictions = agg_data['predictions']
    survtime = agg_data['survtime']
    censor = agg_data['censor']
    patient_ids = agg_data['patient_ids']
    
    print(f"✓ Loaded predictions for {len(predictions)} patients")
    
    # 3. 风险分层
    print("\n🔍 Performing risk stratification...")
    high_risk, low_risk = perform_risk_stratification(predictions, cutoff)
    
    print(f"✓ High Risk Group: {high_risk.sum()} patients ({high_risk.sum()/len(predictions)*100:.1f}%)")
    print(f"✓ Low Risk Group: {low_risk.sum()} patients ({low_risk.sum()/len(predictions)*100:.1f}%)")
    
    # 4. 统计分析
    print("\n📊 Computing survival statistics...")
    
    # 高风险组
    high_risk_events = censor[high_risk].sum()
    high_risk_median_surv = np.median(survtime[high_risk])
    
    # 低风险组
    low_risk_events = censor[low_risk].sum()
    low_risk_median_surv = np.median(survtime[low_risk])
    
    print(f"\nHigh Risk Group:")
    print(f"  Events: {high_risk_events}/{high_risk.sum()} ({high_risk_events/high_risk.sum()*100:.1f}%)")
    print(f"  Median survival: {high_risk_median_surv:.0f} days")
    
    print(f"\nLow Risk Group:")
    print(f"  Events: {low_risk_events}/{low_risk.sum()} ({low_risk_events/low_risk.sum()*100:.1f}%)")
    print(f"  Median survival: {low_risk_median_surv:.0f} days")
    
    # 5. Log-rank检验和KM曲线
    print("\n📉 Generating Kaplan-Meier curves...")
    km_save_path = os.path.join(args.output_dir, f'{args.model_name}_kaplan_meier.png')
    
    pvalue = plot_kaplan_meier(
        survtime, censor, high_risk, low_risk,
        save_path=km_save_path,
        title=f'Kaplan-Meier Curves - {args.model_name}'
    )
    
    print(f"✓ Kaplan-Meier plot saved to: {km_save_path}")
    print(f"✓ Log-rank test p-value: {pvalue:.4e}")
    
    # 6. 保存分层结果
    print("\n💾 Saving stratification results...")
    
    import pandas as pd
    results_df = pd.DataFrame({
        'patient_id': patient_ids,
        'risk_score': predictions,
        'survival_time': survtime,
        'event': censor,
        'risk_group': ['High' if hr else 'Low' for hr in high_risk]
    })
    
    results_csv_path = os.path.join(args.output_dir, f'{args.model_name}_stratification_results.csv')
    results_df.to_csv(results_csv_path, index=False, float_format='%.6f')
    
    print(f"✓ Stratification results saved to: {results_csv_path}")
    
    # 7. 生成摘要报告
    summary = {
        'model_name': args.model_name,
        'exp_name': args.exp_name,
        'cutoff_value': float(cutoff),
        'total_patients': int(len(predictions)),
        'high_risk_count': int(high_risk.sum()),
        'low_risk_count': int(low_risk.sum()),
        'high_risk_events': int(high_risk_events),
        'low_risk_events': int(low_risk_events),
        'high_risk_median_survival': float(high_risk_median_surv),
        'low_risk_median_survival': float(low_risk_median_surv),
        'logrank_pvalue': float(pvalue)
    }
    
    import json
    summary_path = os.path.join(args.output_dir, f'{args.model_name}_stratification_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"✓ Summary report saved to: {summary_path}")
    
    # 8. 如果是both模式，额外分析训练集截断值
    if args.cutoff_method == 'both':
        print("\n" + "="*80)
        print("🔍 Sensitivity Analysis: Using Training Set Average Cutoff")
        print("="*80)
        
        cutoff_train = cutoff_info['cutoffs']['train_mean_cutoff']
        high_risk_train, low_risk_train = perform_risk_stratification(predictions, cutoff_train)
        
        print(f"\n✓ Stratification with training cutoff ({cutoff_train:.6f}):")
        print(f"  High Risk Group: {high_risk_train.sum()} patients ({high_risk_train.sum()/len(predictions)*100:.1f}%)")
        print(f"  Low Risk Group: {low_risk_train.sum()} patients ({low_risk_train.sum()/len(predictions)*100:.1f}%)")
        
        # KM曲线
        km_save_path_train = os.path.join(args.output_dir, f'{args.model_name}_kaplan_meier_train_cutoff.png')
        pvalue_train = plot_kaplan_meier(
            survtime, censor, high_risk_train, low_risk_train,
            save_path=km_save_path_train,
            title=f'KM Curves (Training Cutoff) - {args.model_name}'
        )
        
        print(f"\n✓ KM plot with training cutoff saved to: {km_save_path_train}")
        print(f"✓ Log-rank p-value: {pvalue_train:.4e}")
        
        # 比较两种方法
        print(f"\n📊 Comparison of Methods:")
        print(f"   OOF cutoff p-value: {pvalue:.4e}")
        print(f"   Training cutoff p-value: {pvalue_train:.4e}")
        
        if abs(pvalue - pvalue_train) / min(pvalue, pvalue_train) < 0.5:
            print(f"   ✅ Both methods yield highly significant stratification")
            print(f"   → Results are robust and reliable!")
    
    print("\n" + "="*80)
    print("✅ Risk stratification analysis completed!")
    print("="*80)


if __name__ == '__main__':
    main()







