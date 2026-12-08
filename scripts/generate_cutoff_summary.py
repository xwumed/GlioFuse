"""
生成所有模型的截断值汇总表

从已有的cutoff_info文件中读取信息，生成汇总表格。

使用方法:
python scripts/generate_cutoff_summary.py --exp_name <exp_name>
"""

import os
import pickle
import json
import pandas as pd
from argparse import ArgumentParser
from config import CHECKPOINTS_DIR, RESULTS_DIR


def load_cutoff_info(exp_name, model_name):
    """加载截断值信息"""
    cutoff_path = os.path.join(CHECKPOINTS_DIR, exp_name, model_name, 'cutoff_info.pkl')
    if not os.path.exists(cutoff_path):
        print(f"⚠️  Cutoff info not found for {model_name}")
        return None
    
    with open(cutoff_path, 'rb') as f:
        return pickle.load(f)


def generate_full_cutoff_summary(exp_name, output_dir=None, checkpoints_dir=None, logger=None):
    """
    生成完整的截断值汇总表（可被其他脚本调用）
    
    Args:
        exp_name: 实验名称
        output_dir: 输出目录（默认：RESULTS_DIR）
        checkpoints_dir: checkpoint目录（默认：CHECKPOINTS_DIR）
        logger: 日志对象（如果提供，使用logger.info；否则使用print）
    
    Returns:
        DataFrame: 生成的汇总表
    """
    if output_dir is None:
        output_dir = RESULTS_DIR
    if checkpoints_dir is None:
        checkpoints_dir = CHECKPOINTS_DIR
    
    # 定义日志函数
    def log(msg):
        if logger:
            logger.info(msg)
        else:
            print(msg)
    
    log("="*80)
    log(f"Generating Cutoff Summary for Experiment: {exp_name}")
    log("="*80)
    
    # 查找所有模型
    exp_dir = os.path.join(checkpoints_dir, exp_name)
    if not os.path.exists(exp_dir):
        log(f"❌ Experiment directory not found: {exp_dir}")
        return None
    
    models = [d for d in os.listdir(exp_dir) 
              if os.path.isdir(os.path.join(exp_dir, d)) 
              and d != 'aggregated_predictions'
              and os.path.exists(os.path.join(exp_dir, d, 'cutoff_info.pkl'))]
    
    if not models:
        log(f"❌ No models with cutoff info found in {exp_dir}")
        return None
    
    log(f"\n✓ Found {len(models)} models: {', '.join(models)}\n")
    
    # 收集所有模型的截断值信息（完整版）
    summary_data = []
    
    # 定义加载函数（使用本地变量）
    def load_cutoff_info_local(model_name):
        cutoff_path = os.path.join(checkpoints_dir, exp_name, model_name, 'cutoff_info.pkl')
        if not os.path.exists(cutoff_path):
            log(f"⚠️  Cutoff info not found for {model_name}")
            return None
        with open(cutoff_path, 'rb') as f:
            return pickle.load(f)
    
    for model_name in sorted(models):
        log(f"📊 Processing {model_name}...")
        cutoff_info = load_cutoff_info_local(model_name)
        
        if cutoff_info is None:
            continue
        
        oof_stats = cutoff_info['oof_statistics']
        agg_stats = cutoff_info['aggregated_statistics']
        cutoffs = cutoff_info['cutoffs']
        strat = cutoff_info['stratification_info']
        
        # 计算额外指标
        total_patients = strat['high_risk_count'] + strat['low_risk_count']
        high_risk_pct = strat['high_risk_count'] / total_patients * 100
        event_rate_high = strat['high_risk_events'] / strat['high_risk_count'] * 100
        event_rate_low = strat['low_risk_events'] / strat['low_risk_count'] * 100
        cutoff_diff = abs(cutoffs['aggregated_optimal'] - cutoffs['train_mean_cutoff'])
        cutoff_diff_pct = cutoff_diff / abs(cutoffs['train_mean_cutoff']) * 100 if cutoffs['train_mean_cutoff'] != 0 else 0
        
        # 完整的行数据（包含cutoff_info的所有字段）
        row = {
            # 基本信息
            'Model': model_name,
            
            # OOF统计量
            'OOF Mean': oof_stats['mean'],
            'OOF Std': oof_stats['std'],
            'OOF Median': oof_stats['median'],
            'OOF Q25': oof_stats['q25'],
            'OOF Q75': oof_stats['q75'],
            'OOF N Samples': oof_stats['n_samples'],
            
            # Aggregated统计量
            'Agg Mean': agg_stats['mean'],
            'Agg Std': agg_stats['std'],
            'Agg Median': agg_stats['median'],
            'Agg N Samples': agg_stats['n_samples'],
            
            # OOF最优截断值（推荐）
            'OOF Optimal': cutoffs['oof_optimal'],
            'OOF Optimal Percentile': cutoffs['oof_optimal_percentile'],
            'OOF Optimal Normalized': cutoffs['oof_optimal_normalized'],
            'Aggregated Optimal': cutoffs['aggregated_optimal'],
            
            # Log-rank统计（类似R survminer）
            'Logrank Chi²': cutoffs['logrank_chisquare'],
            'Logrank P-value': cutoffs['logrank_pvalue'],
            'Logrank P-value (Bonferroni)': cutoffs.get('logrank_pvalue_bonferroni', cutoffs['logrank_pvalue']),
            'N Valid Cutoffs Tested': cutoffs.get('n_valid_cutoffs_tested', 0),
            
            # 训练集截断值
            'Train Mean Cutoff': cutoffs['train_mean_cutoff'],
            'Train Std Cutoff': cutoffs['train_std_cutoff'],
            
            # 方法对比
            'Cutoff Difference (Abs)': cutoff_diff,
            'Cutoff Difference (%)': cutoff_diff_pct,
            
            # OOF中位数截断值（对比）
            'OOF Median Cutoff': cutoffs['oof_median'],
            'OOF Median Normalized': cutoffs['oof_median_normalized'],
            'Agg Median Cutoff': cutoffs['aggregated_median'],
            'Agg Cohort Median': cutoffs['aggregated_cohort_median'],
            
            # 风险分层信息
            'High Risk Count': strat['high_risk_count'],
            'High Risk %': high_risk_pct,
            'Low Risk Count': strat['low_risk_count'],
            'Low Risk %': 100 - high_risk_pct,
            'High Risk Events': strat['high_risk_events'],
            'Low Risk Events': strat['low_risk_events'],
            'Total Events': strat['high_risk_events'] + strat['low_risk_events'],
            'Event Rate High (%)': event_rate_high,
            'Event Rate Low (%)': event_rate_low,
            'Event Rate Ratio': event_rate_high / event_rate_low if event_rate_low > 0 else float('inf'),
        }
        
        # 添加每个fold的训练截断值
        if 'train_cutoffs_per_fold' in cutoffs:
            for i, fold_cutoff in enumerate(cutoffs['train_cutoffs_per_fold'], 1):
                row[f'Train Cutoff Fold{i}'] = fold_cutoff
        
        summary_data.append(row)
    
    # 创建DataFrame
    df = pd.DataFrame(summary_data)
    
    # 保存完整表格（所有信息）
    # 注意：不使用float_format以保留p值的科学计数法
    output_path = os.path.join(output_dir, f'{exp_name}_cutoff_summary.csv')
    
    # 为了更好地显示，对不同类型的列使用不同的格式
    # 但保留p值的原始精度（科学计数法）
    df_formatted = df.copy()
    
    # 对于p值列，确保使用科学计数法
    p_value_cols = ['Logrank P-value', 'Logrank P-value (Bonferroni)']
    for col in p_value_cols:
        if col in df_formatted.columns:
            # 转换为字符串，保留科学计数法
            df_formatted[col] = df_formatted[col].apply(lambda x: f'{x:.6e}' if pd.notnull(x) else '')
    
    # 对于其他数值列，保留8位小数（除了整数列）
    integer_cols = ['OOF N Samples', 'Agg N Samples', 'N Valid Cutoffs Tested',
                   'High Risk Count', 'Low Risk Count', 'High Risk Events', 
                   'Low Risk Events', 'Total Events']
    
    df_formatted.to_csv(output_path, index=False)
    log(f"\n✓ Full cutoff summary saved to: {output_path}")
    log(f"  Columns: {len(df.columns)}")
    
    # 打印分组信息
    log("\n" + "="*120)
    log("COMPLETE CUTOFF INFORMATION SUMMARY")
    log("="*120 + "\n")
    
    # 1. OOF统计量
    log("=" * 100)
    log("1. OOF PREDICTION STATISTICS")
    log("=" * 100)
    oof_cols = ['Model', 'OOF Mean', 'OOF Std', 'OOF Median', 'OOF Q25', 'OOF Q75', 'OOF N Samples']
    log(df[oof_cols].to_string(index=False, float_format="%.6f"))
    
    # 2. Aggregated统计量
    log("\n" + "=" * 100)
    log("2. AGGREGATED PREDICTION STATISTICS")
    log("=" * 100)
    agg_stat_cols = ['Model', 'Agg Mean', 'Agg Std', 'Agg Median', 'Agg N Samples']
    log(df[agg_stat_cols].to_string(index=False, float_format="%.6f"))
    
    # 3. 推荐截断值（OOF Optimal - 类似R survminer::surv_cutpoint）
    log("\n" + "=" * 100)
    log("3. RECOMMENDED CUTOFF VALUES (Maximally Selected Rank Statistics)")
    log("   Method: Similar to R survminer::surv_cutpoint")
    log("=" * 100)
    optimal_cols = ['Model', 'OOF Optimal', 'OOF Optimal Percentile', 
                    'OOF Optimal Normalized', 'Aggregated Optimal',
                    'Logrank Chi²', 'Logrank P-value', 'Logrank P-value (Bonferroni)',
                    'N Valid Cutoffs Tested']
    log(df[optimal_cols].to_string(index=False, float_format="%.6f"))
    
    # 4. 训练集截断值
    log("\n" + "=" * 100)
    log("4. TRAINING SET CUTOFF VALUES (Sensitivity Analysis)")
    log("=" * 100)
    train_cols = ['Model', 'Train Mean Cutoff', 'Train Std Cutoff', 
                  'Cutoff Difference (Abs)', 'Cutoff Difference (%)']
    log(df[train_cols].to_string(index=False, float_format="%.6f"))
    
    # 5. 每个fold的训练截断值
    fold_cols = [col for col in df.columns if col.startswith('Train Cutoff Fold')]
    if fold_cols:
        log("\n" + "=" * 100)
        log("5. PER-FOLD TRAINING CUTOFF VALUES")
        log("=" * 100)
        log(df[['Model'] + fold_cols].to_string(index=False, float_format="%.6f"))
    
    # 6. 其他截断值（中位数方法）
    log("\n" + "=" * 100)
    log("6. ALTERNATIVE CUTOFF VALUES (Median Method)")
    log("=" * 100)
    median_cols = ['Model', 'OOF Median Cutoff', 'OOF Median Normalized', 
                   'Agg Median Cutoff', 'Agg Cohort Median']
    log(df[median_cols].to_string(index=False, float_format="%.6f"))
    
    # 7. 风险分层信息
    log("\n" + "=" * 100)
    log("7. RISK STRATIFICATION RESULTS (Development Cohort)")
    log("=" * 100)
    strat_cols = ['Model', 'High Risk Count', 'High Risk %', 'Low Risk Count', 'Low Risk %',
                  'High Risk Events', 'Low Risk Events', 'Total Events']
    log(df[strat_cols].to_string(index=False, float_format="%.1f"))
    
    # 8. 事件率
    log("\n" + "=" * 100)
    log("8. EVENT RATES AND HAZARD RATIO")
    log("=" * 100)
    event_cols = ['Model', 'Event Rate High (%)', 'Event Rate Low (%)', 'Event Rate Ratio']
    log(df[event_cols].to_string(index=False, float_format="%.2f"))
    
    # 分析一致性
    log("\n" + "="*120)
    log("CONSISTENCY ANALYSIS")
    log("="*120)
    
    avg_diff_pct = df['Cutoff Difference (%)'].mean()
    max_diff_pct = df['Cutoff Difference (%)'].max()
    min_diff_pct = df['Cutoff Difference (%)'].min()
    
    log(f"\nCutoff Method Comparison (OOF vs Training):")
    log(f"  Average difference: {avg_diff_pct:.2f}%")
    log(f"  Range: {min_diff_pct:.2f}% - {max_diff_pct:.2f}%")
    
    if avg_diff_pct < 10:
        log(f"  ✅ Excellent consistency across methods (< 10%)")
    elif avg_diff_pct < 20:
        log(f"  ✓ Good consistency across methods (< 20%)")
    else:
        log(f"  ⚠️  Notable variation between methods (> 20%)")
    
    # 检查哪些模型差异大
    high_diff_models = df[df['Cutoff Difference (%)'] > 15]
    if not high_diff_models.empty:
        log(f"\n⚠️  Models with > 15% difference:")
        for _, row in high_diff_models.iterrows():
            log(f"    - {row['Model']}: {row['Cutoff Difference (%)']:.2f}%")
    
    # Log-rank显著性
    log(f"\nLog-rank Test Results:")
    all_sig = (df['Logrank P-value'] < 0.001).all()
    if all_sig:
        log(f"  ✅ All models show highly significant stratification (p < 0.001)")
    else:
        weak_models = df[df['Logrank P-value'] >= 0.001]
        log(f"  ⚠️  Some models show weaker stratification:")
        for _, row in weak_models.iterrows():
            log(f"    - {row['Model']}: p = {row['Logrank P-value']:.4e}")
    
    # 风险组平衡
    log(f"\nRisk Group Balance:")
    avg_high_risk_pct = df['High Risk %'].mean()
    log(f"  Average high-risk percentage: {avg_high_risk_pct:.1f}%")
    
    if 35 <= avg_high_risk_pct <= 65:
        log(f"  ✅ Well-balanced risk groups")
    else:
        log(f"  ⚠️  Risk groups may be unbalanced")
    
    # 事件率分析
    log(f"\nEvent Rate Analysis:")
    avg_hr_event_rate = df['Event Rate High (%)'].mean()
    avg_lr_event_rate = df['Event Rate Low (%)'].mean()
    avg_ratio = df['Event Rate Ratio'].mean()
    log(f"  Average event rate (High risk): {avg_hr_event_rate:.1f}%")
    log(f"  Average event rate (Low risk): {avg_lr_event_rate:.1f}%")
    log(f"  Average hazard ratio: {avg_ratio:.2f}")
    
    if avg_ratio >= 2.0:
        log(f"  ✅ Strong discrimination (HR ≥ 2.0)")
    elif avg_ratio >= 1.5:
        log(f"  ✓ Good discrimination (HR ≥ 1.5)")
    else:
        log(f"  ⚠️  Weak discrimination (HR < 1.5)")
    
    log("\n" + "="*120)
    log("✅ Cutoff summary generation completed!")
    log("="*120)
    
    return df


def main():
    """命令行入口函数"""
    parser = ArgumentParser(description='Generate cutoff summary table from existing results')
    parser.add_argument('--exp_name', type=str, required=True, help='Experiment name')
    parser.add_argument('--output_dir', type=str, default=None, help='Output directory (default: results/)')
    args = parser.parse_args()
    
    if args.output_dir is None:
        args.output_dir = RESULTS_DIR
    
    # 调用核心函数
    df = generate_full_cutoff_summary(
        exp_name=args.exp_name,
        output_dir=args.output_dir,
        checkpoints_dir=CHECKPOINTS_DIR,
        logger=None  # 使用print
    )
    
    if df is None:
        print("❌ Failed to generate cutoff summary")
        return 1
    
    return 0


if __name__ == '__main__':
    main()







