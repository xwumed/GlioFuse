import os
import pickle
import pandas as pd
import time
import numpy as np
import torch
import random
import torch.backends.cudnn as cudnn
from argparse import ArgumentParser
from typing import Optional

# 导入核心模块和配置
from options import get_base_parser, parse_gpuids, print_options, normalize_mode, to_simplified_mode
from config import BASELINE_EXPERIMENTS, OPTIMIZED_HYPERPARAMS, EXTERNAL_DATA_DIR, CV_SPLITS_DIR, N_SPLITS, RESULTS_DIR, CHECKPOINTS_DIR
from logger_manager import LoggerManager
from data_loaders import MriWsiDataset
from networks import define_net
from train_test import test
from cv_manager import CrossValidationManager

# =======================================================================================
# 核心交叉验证函数 (从 core_runner.py 整合而来)
# =======================================================================================
def run_cv_experiment(opt, parser=None, trial=None):
    """
    运行一次完整的交叉验证实验。
    parser 只是可选的，用于打印配置。
    """
    if not trial:
        print("\n" + "="*80)
        print(f"🚀 开始运行实验: {opt.exp_name} | 模型: {opt.model_name}")
        print("="*80)
        if parser: # 只有当 parser 被传入时才打印
            print_options(opt, parser)
    
    # --- 环境设置 ---
    torch.manual_seed(2019); random.seed(2019); np.random.seed(2019)
    if opt.gpu_ids and torch.cuda.is_available(): torch.cuda.manual_seed_all(2019)
    cudnn.deterministic = True
    device = torch.device(f'cuda:{opt.gpu_ids[0]}') if opt.gpu_ids and torch.cuda.is_available() else torch.device('cpu')
    
    # --- 针对融合模型的默认正则范围：优先只约束融合层/分类头 ---
    try:
        fusion_modes = ['EarlyFusionNet', 'BilinearFusionNet', 'LateFusionNet']
        if getattr(opt, 'mode', None) in fusion_modes:
            current_reg = getattr(opt, 'reg_type', 'rad')
            if current_reg in ['rad', 'path']:
                opt.reg_type = 'fusion'
    except Exception:
        pass

    # --- 运行交叉验证 ---
    cv_manager = CrossValidationManager(opt, device)
    # 【核心修正】确保 trial 参数被正确传递
    results = cv_manager.run_training_cv(trial=trial)
    
    # --- 打印和保存结果 (仅在非调优模式下) ---
    if not trial:
        cv_manager.print_summary(results)
        cv_manager.save_results(results)
    
    return results

# =======================================================================================
# 辅助函数 (保持不变)
# =======================================================================================
def evaluate_folds_on_external(opt_exp, external_test_data_raw, logger):
    """在外部测试集上评估K折交叉验证训练出的所有模型。
    
    提供两种评估模式：
    1. 传统模式：每个折分别评估，然后计算均值和标准差
    2. 聚合模式：聚合所有折的预测结果，基于平均预测计算单一指标值
    """
    logger.info(f"--- Starting evaluation on external test set for model: {opt_exp.model_name} ---")
    
    # 存储每个折的预测结果用于聚合
    all_fold_predictions = []
    all_fold_survtimes = []
    all_fold_censors = []
    all_fold_ids = []
    
    # 存储每个折的单独评估结果（用于传统模式）
    cindex_results = []
    iauc_results = []
    ibrier_results = []
    timepoint_auc_results = {}
    
    per_fold_rows = []
    for k in range(N_SPLITS):
        # 找到对应折的数据以获取scaler
        split_data_path = os.path.join(CV_SPLITS_DIR, f'split_{k}_data.pkl')
        try:
            with open(split_data_path, 'rb') as f:
                fold_data = pickle.load(f)
        except FileNotFoundError:
            logger.warning(f"Could not find {split_data_path}, skipping fold {k}.")
            continue
            
        # 创建用于获取scaler的训练集
        train_dataset_for_scaler = MriWsiDataset(opt_exp, fold_data, split='train')
        scalers = train_dataset_for_scaler.get_scalers()
        
        # 应用scaler到外部测试集
        external_dataset = MriWsiDataset(opt_exp, {'test': external_test_data_raw}, 'test', scalers)
        
        # 加载模型权重
        model_weights_path = os.path.join(opt_exp.checkpoints_dir, opt_exp.exp_name, opt_exp.model_name, f'split_{k}_best_weights.pt')
        if not os.path.exists(model_weights_path):
            logger.warning(f"Could not find model weights {model_weights_path}, skipping fold {k}.")
            continue

        device = torch.device(f'cuda:{opt_exp.gpu_ids[0]}') if opt_exp.gpu_ids and torch.cuda.is_available() else torch.device('cpu')
        model = define_net(opt_exp, k)
        model.load_state_dict(torch.load(model_weights_path, map_location='cpu'))
        model.to(device)
        
        # 在外部测试集上进行测试
        _, cindex_test, _, _, iauc_test, ibrier_test, timepoint_aucs_test, raw_results = test(opt_exp, model, external_dataset, device)
        
        # 存储原始预测结果用于聚合
        risk_pred, survtime, censor = raw_results
        all_fold_predictions.append(risk_pred)
        all_fold_survtimes.append(survtime)
        all_fold_censors.append(censor)
        # IDs（如果 external_test_data_raw 提供了 'ids' 字段，则使用，否则占位）
        if 'ids' in external_test_data_raw:
            all_fold_ids.append(external_test_data_raw['ids'])
        
        # 存储单独评估结果
        cindex_results.append(cindex_test)
        iauc_results.append(iauc_test)
        ibrier_results.append(ibrier_test)
        
        # 收集四个临床时间点的AUC结果
        if k == 0:  # 初始化时间点AUC结果字典
            timepoint_auc_results = {timepoint: [] for timepoint in timepoint_aucs_test.keys()}
        for timepoint, auc_value in timepoint_aucs_test.items():
            timepoint_auc_results[timepoint].append(auc_value)
        
        logger.info(f"  - Fold {k+1} external test C-Index: {cindex_test:.4f}, I-AUC: {iauc_test:.4f}, I-Brier: {ibrier_test:.4f}")
        logger.info(f"    Time-dependent AUCs: 1-year: {timepoint_aucs_test['1-year']:.4f}, 2-year: {timepoint_aucs_test['2-year']:.4f}, 3-year: {timepoint_aucs_test['3-year']:.4f}, 5-year: {timepoint_aucs_test['5-year']:.4f}")

        per_fold_rows.append({
            'fold': k + 1,
            'test_cindex': float(cindex_test),
            'test_iauc': float(iauc_test),
            'test_ibrier': float(ibrier_test),
            'auc_1-year': float(timepoint_aucs_test.get('1-year', float('nan'))),
            'auc_2-year': float(timepoint_aucs_test.get('2-year', float('nan'))),
            'auc_3-year': float(timepoint_aucs_test.get('3-year', float('nan'))),
            'auc_5-year': float(timepoint_aucs_test.get('5-year', float('nan'))),
        })

    if not cindex_results:
        logger.warning("Failed to evaluate any folds on the external test set.")
        return float('nan'), float('nan'), float('nan'), float('nan'), float('nan'), float('nan'), {}, {}
    
    # === 传统模式：计算每个折结果的均值和标准差 ===
    mean_cindex = np.mean(cindex_results)
    std_cindex = np.std(cindex_results)
    mean_iauc = np.mean(iauc_results)
    std_iauc = np.std(iauc_results)
    mean_ibrier = np.mean(ibrier_results)
    std_ibrier = np.std(ibrier_results)
    
    # 计算四个临床时间点AUC的均值和标准差
    timepoint_auc_stats = {}
    for timepoint in timepoint_auc_results.keys():
        timepoint_auc_stats[timepoint] = {
            'mean': np.mean(timepoint_auc_results[timepoint]),
            'std': np.std(timepoint_auc_results[timepoint])
        }
    
    # === 聚合模式：基于平均预测计算单一指标值 ===
    from utils import CIndex_lifeline, integrated_brier_score, integrated_auc, clinical_timepoints_auc
    
    # 计算平均预测分数（五折的平均）
    avg_predictions = np.mean(all_fold_predictions, axis=0)
    
    # 使用第一个折的生存时间和删失状态（所有折应该相同）
    final_survtime = all_fold_survtimes[0]
    final_censor = all_fold_censors[0]
    
    # 基于平均预测计算聚合指标
    aggregated_cindex = CIndex_lifeline(avg_predictions, final_censor, final_survtime)
    aggregated_iauc = integrated_auc(avg_predictions, final_censor, final_survtime)
    aggregated_ibrier = integrated_brier_score(avg_predictions, final_censor, final_survtime)
    aggregated_timepoint_aucs = clinical_timepoints_auc(avg_predictions, final_censor, final_survtime)
    
    # 获取患者ID信息：优先使用外部测试数据中的 ids 字段
    if 'ids' in external_test_data_raw:
        patient_ids = external_test_data_raw['ids']
    else:
        patient_ids = [f'Patient_{i}' for i in range(len(avg_predictions))]
    
    # 保存聚合预测分数用于后续分析
    aggregated_predictions_data = {
        'patient_ids': patient_ids,
        'predictions': avg_predictions,
        'survtime': final_survtime,
        'censor': final_censor,
        'model_name': opt_exp.model_name,
        'exp_name': opt_exp.exp_name
    }
    
    # 创建保存目录
    predictions_save_dir = os.path.join(opt_exp.checkpoints_dir, opt_exp.exp_name, 'aggregated_predictions')
    os.makedirs(predictions_save_dir, exist_ok=True)
    
    # 保存为pickle格式（用于程序加载）
    predictions_save_path_pkl = os.path.join(predictions_save_dir, f'{opt_exp.model_name}_aggregated_predictions.pkl')
    with open(predictions_save_path_pkl, 'wb') as f:
        pickle.dump(aggregated_predictions_data, f)
    
    # 保存为CSV格式（用户友好格式）
    predictions_save_path_csv = os.path.join(predictions_save_dir, f'{opt_exp.model_name}_aggregated_predictions.csv')
    predictions_df = pd.DataFrame({
        'case_id': patient_ids,
        'aggregated_prediction': avg_predictions,
        'survival_time': final_survtime,
        'censor_status': final_censor,
        'model_name': opt_exp.model_name,
        'experiment_name': opt_exp.exp_name
    })
    predictions_df.to_csv(predictions_save_path_csv, index=False, float_format='%.6f')
    
    logger.info(f"Aggregated predictions saved to:")
    logger.info(f"  - Pickle format: {predictions_save_path_pkl}")
    logger.info(f"  - CSV format: {predictions_save_path_csv}")
    
    # 另存每折外部测试结果到模型目录
    try:
        import pandas as _pd
        model_dir = os.path.join(opt_exp.checkpoints_dir, opt_exp.exp_name, opt_exp.model_name)
        os.makedirs(model_dir, exist_ok=True)
        _pd.DataFrame(per_fold_rows).to_csv(os.path.join(model_dir, 'external_results.csv'), index=False, float_format='%.6f')
    except Exception as e:
        logger.warning(f"Failed to save per-fold external results CSV: {e}")

    # 创建聚合结果字典
    aggregated_results = {
        'cindex': aggregated_cindex,
        'iauc': aggregated_iauc,
        'ibrier': aggregated_ibrier,
        'timepoint_aucs': aggregated_timepoint_aucs,
        'predictions_path_pkl': predictions_save_path_pkl,  # pickle文件路径
        'predictions_path_csv': predictions_save_path_csv   # CSV文件路径
    }
    
    logger.info(f"--- Traditional mode (fold-wise average): C-Index {mean_cindex:.4f} ± {std_cindex:.4f}, I-AUC {mean_iauc:.4f} ± {std_iauc:.4f}, I-Brier {mean_ibrier:.4f} ± {std_ibrier:.4f} ---")
    logger.info(f"--- Aggregated mode (ensemble prediction): C-Index {aggregated_cindex:.4f}, I-AUC {aggregated_iauc:.4f}, I-Brier {aggregated_ibrier:.4f} ---")
    logger.info(f"--- Traditional time-dependent AUCs:")
    for timepoint, stats in timepoint_auc_stats.items():
        logger.info(f"    {timepoint}: {stats['mean']:.4f} ± {stats['std']:.4f}")
    logger.info(f"--- Aggregated time-dependent AUCs:")
    for timepoint, auc_value in aggregated_timepoint_aucs.items():
        logger.info(f"    {timepoint}: {auc_value:.4f}")
    logger.info("---")
    
    return mean_cindex, std_cindex, mean_iauc, std_iauc, mean_ibrier, std_ibrier, timepoint_auc_stats, aggregated_results


def compute_oof_cutoff_with_standardization(opt_exp, logger):
    """
    基于OOF预测计算标准化的截断值，可应用于aggregated预测。
    
    策略：
    1. 收集所有fold的OOF预测（验证集预测，无偏）
    2. 计算OOF预测的均值、标准差和中位数截断值
    3. 生成开发队列的aggregated预测
    4. 将OOF截断值标准化并转换到aggregated空间
    5. 保存截断值信息
    
    返回：包含截断值信息的字典
    """
    logger.info(f"\n{'='*80}")
    logger.info(f"📊 Computing OOF-based cutoff with standardization for {opt_exp.model_name}")
    logger.info(f"{'='*80}")
    
    model_dir = os.path.join(opt_exp.checkpoints_dir, opt_exp.exp_name, opt_exp.model_name)
    
    # 第1步：收集所有OOF预测
    all_oof_predictions = []
    all_oof_survtimes = []
    all_oof_censors = []
    oof_sample_count = 0
    
    for k in range(N_SPLITS):
        oof_path = os.path.join(model_dir, f'split_{k}_oof_predictions.pkl')
        if not os.path.exists(oof_path):
            logger.warning(f"OOF predictions not found for fold {k}, skipping")
            continue
        
        with open(oof_path, 'rb') as f:
            oof_data = pickle.load(f)
        
        all_oof_predictions.extend(oof_data['risk_predictions'])
        all_oof_survtimes.extend(oof_data['survival_times'])
        all_oof_censors.extend(oof_data['censor_status'])
        oof_sample_count += len(oof_data['risk_predictions'])
    
    if oof_sample_count == 0:
        logger.error("No OOF predictions found! Cannot compute cutoff.")
        return None
    
    all_oof_predictions = np.array(all_oof_predictions)
    all_oof_survtimes = np.array(all_oof_survtimes)
    all_oof_censors = np.array(all_oof_censors)
    
    logger.info(f"✅ Collected OOF predictions for {oof_sample_count} samples")
    
    # === 额外方法：从训练集计算平均截断值（敏感性分析） ===
    logger.info(f"\n🔬 Sensitivity Analysis: Computing cutoffs from training sets...")
    train_cutoffs = []
    
    for k in range(N_SPLITS):
        # 加载这个fold的数据
        split_data_path = os.path.join(CV_SPLITS_DIR, f'split_{k}_data.pkl')
        with open(split_data_path, 'rb') as f:
            fold_data = pickle.load(f)
        
        # 创建训练集数据集
        from data_loaders import MriWsiDataset
        train_dataset_for_scaler = MriWsiDataset(opt_exp, fold_data, split='train')
        scalers = train_dataset_for_scaler.get_scalers()
        train_dataset = MriWsiDataset(opt_exp, fold_data, 'train', scalers)
        
        # 加载模型
        model_weights_path = os.path.join(model_dir, f'split_{k}_best_weights.pt')
        device = torch.device(f'cuda:{opt_exp.gpu_ids[0]}') if opt_exp.gpu_ids and torch.cuda.is_available() else torch.device('cpu')
        model = define_net(opt_exp, k)
        model.load_state_dict(torch.load(model_weights_path, map_location='cpu'))
        model.to(device)
        
        # 在训练集上预测
        _, _, _, _, _, _, _, raw_results = test(opt_exp, model, train_dataset, device)
        train_predictions, train_survtimes, train_censors = raw_results
        
        # 在训练集上找最优截断值
        from lifelines.statistics import logrank_test
        candidate_percentiles = np.arange(25, 76, 2.5)
        candidate_cutoffs = np.percentile(train_predictions, candidate_percentiles)
        
        best_chisq_train = 0
        best_cutoff_train = np.median(train_predictions)
        
        for cutoff in candidate_cutoffs:
            high_risk = (train_predictions >= cutoff)
            low_risk = ~high_risk
            
            if high_risk.sum() < 20 or low_risk.sum() < 20:
                continue
            if train_censors[high_risk].sum() < 5 or train_censors[low_risk].sum() < 5:
                continue
            
            try:
                results = logrank_test(
                    train_survtimes[high_risk], train_survtimes[low_risk],
                    train_censors[high_risk], train_censors[low_risk]
                )
                if results.test_statistic > best_chisq_train:
                    best_chisq_train = results.test_statistic
                    best_cutoff_train = cutoff
            except:
                continue
        
        train_cutoffs.append(best_cutoff_train)
        logger.info(f"  Fold {k+1} training cutoff: {best_cutoff_train:.6f} (chi² = {best_chisq_train:.2f})")
    
    # 计算平均截断值
    mean_train_cutoff = np.mean(train_cutoffs)
    std_train_cutoff = np.std(train_cutoffs)
    
    logger.info(f"\n✓ Average training cutoff: {mean_train_cutoff:.6f} ± {std_train_cutoff:.6f}")
    logger.info(f"  Individual fold cutoffs: {[f'{c:.6f}' for c in train_cutoffs]}")
    
    # 第2步：计算OOF统计量
    oof_mean = np.mean(all_oof_predictions)
    oof_std = np.std(all_oof_predictions)
    oof_median = np.median(all_oof_predictions)
    oof_q25 = np.percentile(all_oof_predictions, 25)
    oof_q75 = np.percentile(all_oof_predictions, 75)
    
    logger.info(f"📈 OOF prediction statistics:")
    logger.info(f"   Mean: {oof_mean:.4f}, Std: {oof_std:.4f}")
    logger.info(f"   Median: {oof_median:.4f}, Q25: {oof_q25:.4f}, Q75: {oof_q75:.4f}")
    
    # 第2.5步：使用log-rank检验寻找最佳截断值（类似R survminer::surv_cutpoint）
    logger.info(f"\n🔍 Finding optimal cutoff using maximally selected rank statistics...")
    logger.info(f"   (Method: identical to R's survminer::surv_cutpoint)")
    from lifelines.statistics import logrank_test
    
    # 参数设置（可调整，类似surv_cutpoint的minprop参数）
    minprop = 0.25  # 最小分组比例（每组至少25%的样本）
    min_events_per_group = 5  # 每组至少5个事件
    
    n_total = len(all_oof_predictions)
    min_group_size = int(n_total * minprop)
    
    # 🔑 关键改进：使用所有唯一的预测值作为候选截断点（完全数据驱动）
    # 而不是固定步长（如2.5%），这与R survminer::surv_cutpoint的实现完全一致
    
    # 1. 获取所有唯一的预测值并排序
    unique_predictions = np.unique(all_oof_predictions)
    
    # 2. 确定搜索范围：在minprop到(1-minprop)分位数之间
    lower_bound = np.percentile(all_oof_predictions, minprop * 100)
    upper_bound = np.percentile(all_oof_predictions, (1 - minprop) * 100)
    
    # 3. 筛选在范围内的唯一值作为候选截断点
    candidate_cutoffs = unique_predictions[(unique_predictions >= lower_bound) & 
                                           (unique_predictions <= upper_bound)]
    
    logger.info(f"   Search range: {minprop*100:.0f}% - {(1-minprop)*100:.0f}% percentiles")
    logger.info(f"   Lower bound: {lower_bound:.6f}, Upper bound: {upper_bound:.6f}")
    logger.info(f"   Minimum group size: {min_group_size} samples ({minprop*100:.0f}%)")
    logger.info(f"   Minimum events per group: {min_events_per_group}")
    logger.info(f"   Total unique risk scores: {len(unique_predictions)}")
    logger.info(f"   Candidate cutoffs in range: {len(candidate_cutoffs)}")
    logger.info(f"   💡 Data-driven: testing ALL unique values (not fixed steps)")
    
    best_pvalue = 1.0
    best_cutoff_oof = oof_median
    best_percentile = 50
    best_chisq = 0
    valid_cutoffs_count = 0
    
    for cutoff in candidate_cutoffs:
        # 根据候选截断值分组
        high_risk = (all_oof_predictions >= cutoff)
        low_risk = ~high_risk
        
        # 确保两组都满足最小要求
        n_high = high_risk.sum()
        n_low = low_risk.sum()
        events_high = all_oof_censors[high_risk].sum()
        events_low = all_oof_censors[low_risk].sum()
        
        if n_high < min_group_size or n_low < min_group_size:
            continue
        if events_high < min_events_per_group or events_low < min_events_per_group:
            continue
        
        valid_cutoffs_count += 1
        
        # 进行log-rank检验（最大化统计量）
        try:
            results = logrank_test(
                all_oof_survtimes[high_risk], 
                all_oof_survtimes[low_risk],
                all_oof_censors[high_risk], 
                all_oof_censors[low_risk]
            )
            
            # 寻找卡方值最大的截断值（等价于p值最小）
            if results.test_statistic > best_chisq:
                best_chisq = results.test_statistic
                best_pvalue = results.p_value
                best_cutoff_oof = cutoff
        except:
            continue
    
    # 计算最佳截断值对应的百分位数
    if best_cutoff_oof != oof_median:
        best_percentile = (all_oof_predictions < best_cutoff_oof).sum() / len(all_oof_predictions) * 100
    else:
        best_percentile = 50.0
    
    logger.info(f"\n✓ Optimal cutoff identified (from {valid_cutoffs_count} valid candidates):")
    logger.info(f"   Percentile: {best_percentile:.1f}%")
    logger.info(f"   Cutoff value: {best_cutoff_oof:.6f}")
    logger.info(f"   Log-rank chi-square: {best_chisq:.4f}")
    logger.info(f"   Log-rank p-value: {best_pvalue:.4e}")
    
    # 注：未进行多重比较校正（如需要可使用Bonferroni: p_adjusted = p * n_tests）
    p_bonferroni = min(best_pvalue * valid_cutoffs_count, 1.0) if valid_cutoffs_count > 0 else 1.0
    logger.info(f"   Bonferroni-adjusted p-value: {p_bonferroni:.4e} (optional, conservative)")
    
    # 验证最优截断值的分层效果
    high_risk_optimal = (all_oof_predictions >= best_cutoff_oof)
    low_risk_optimal = ~high_risk_optimal
    logger.info(f"\n   Stratification results:")
    logger.info(f"   High risk: {high_risk_optimal.sum()} patients ({high_risk_optimal.sum()/len(all_oof_predictions)*100:.1f}%)")
    logger.info(f"   Low risk: {low_risk_optimal.sum()} patients ({low_risk_optimal.sum()/len(all_oof_predictions)*100:.1f}%)")
    logger.info(f"   Events (high risk): {all_oof_censors[high_risk_optimal].sum()}/{high_risk_optimal.sum()} ({all_oof_censors[high_risk_optimal].sum()/high_risk_optimal.sum()*100:.1f}%)")
    logger.info(f"   Events (low risk): {all_oof_censors[low_risk_optimal].sum()}/{low_risk_optimal.sum()} ({all_oof_censors[low_risk_optimal].sum()/low_risk_optimal.sum()*100:.1f}%)")
    
    # 第3步：生成开发队列的aggregated预测（估计aggregated分布）
    logger.info(f"📊 Generating aggregated predictions for development cohort...")
    
    # 加载所有fold的数据和模型
    dev_aggregated_predictions = []
    dev_patient_ids = []
    
    # 从第一个fold获取所有样本的ID
    split_data_path = os.path.join(CV_SPLITS_DIR, 'split_0_data.pkl')
    with open(split_data_path, 'rb') as f:
        fold_0_data = pickle.load(f)
    
    # 合并训练集和验证集得到完整的开发队列（注意：在split数据中，'test'就是验证集）
    dev_cohort_data = {
        'x_path': np.concatenate([fold_0_data['train']['x_path'], fold_0_data['test']['x_path']], axis=0),
        'x_rad': np.concatenate([fold_0_data['train']['x_rad'], fold_0_data['test']['x_rad']], axis=0),
        'e': np.concatenate([fold_0_data['train']['e'], fold_0_data['test']['e']], axis=0),
        't': np.concatenate([fold_0_data['train']['t'], fold_0_data['test']['t']], axis=0),
        'g': np.concatenate([fold_0_data['train']['g'], fold_0_data['test']['g']], axis=0),
    }
    if 'case_id' in fold_0_data['train']:
        dev_cohort_data['case_id'] = np.concatenate([
            fold_0_data['train']['case_id'], 
            fold_0_data['test']['case_id']
        ], axis=0)
    
    n_dev_samples = len(dev_cohort_data['t'])
    logger.info(f"   Development cohort size: {n_dev_samples}")
    
    # 对每个样本用所有5个模型预测
    all_fold_predictions_dev = []
    device = torch.device(f'cuda:{opt_exp.gpu_ids[0]}') if opt_exp.gpu_ids and torch.cuda.is_available() else torch.device('cpu')
    
    for k in range(N_SPLITS):
        # 加载这个fold的数据（用于获取scaler）
        split_data_path = os.path.join(CV_SPLITS_DIR, f'split_{k}_data.pkl')
        with open(split_data_path, 'rb') as f:
            fold_data = pickle.load(f)
        
        # 创建数据集以应用正确的scaler
        from data_loaders import MriWsiDataset
        train_dataset_for_scaler = MriWsiDataset(opt_exp, fold_data, split='train')
        scalers = train_dataset_for_scaler.get_scalers()
        
        # 将开发队列数据应用scaler
        dev_dataset = MriWsiDataset(opt_exp, {'test': dev_cohort_data}, 'test', scalers)
        
        # 加载模型
        model_weights_path = os.path.join(model_dir, f'split_{k}_best_weights.pt')
        model = define_net(opt_exp, k)
        model.load_state_dict(torch.load(model_weights_path, map_location='cpu'))
        model.to(device)
        
        # 预测
        _, _, _, _, _, _, _, raw_results = test(opt_exp, model, dev_dataset, device)
        fold_predictions, _, _ = raw_results
        all_fold_predictions_dev.append(fold_predictions)
        
        logger.info(f"   ✓ Fold {k+1} predictions generated")
    
    # 计算aggregated预测（5个fold的平均）
    dev_aggregated_predictions = np.mean(all_fold_predictions_dev, axis=0)
    
    # 第4步：计算aggregated统计量
    agg_mean = np.mean(dev_aggregated_predictions)
    agg_std = np.std(dev_aggregated_predictions)
    agg_median = np.median(dev_aggregated_predictions)
    
    logger.info(f"📈 Aggregated prediction statistics (development cohort):")
    logger.info(f"   Mean: {agg_mean:.4f}, Std: {agg_std:.4f}")
    logger.info(f"   Median: {agg_median:.4f}")
    
    # 第5步：标准化转换（使用最佳截断值和中位数）
    # 最佳截断值标准化到标准空间
    oof_optimal_normalized = (best_cutoff_oof - oof_mean) / oof_std
    cutoff_aggregated_optimal = oof_optimal_normalized * agg_std + agg_mean
    
    # 中位数也计算（作为对比）
    oof_median_normalized = (oof_median - oof_mean) / oof_std
    cutoff_aggregated_median = oof_median_normalized * agg_std + agg_mean
    
    logger.info(f"\n🎯 Summary of Cutoff Values:")
    logger.info(f"\n   === Method 1: OOF + Standardization (Recommended) ===")
    logger.info(f"   OOF optimal cutoff: {best_cutoff_oof:.6f} (percentile: {best_percentile:.1f}%)")
    logger.info(f"   Standardized to aggregated space: {cutoff_aggregated_optimal:.6f}")
    logger.info(f"   Log-rank chi²: {best_chisq:.4f}, p-value: {best_pvalue:.4e}")
    logger.info(f"\n   === Method 2: Training Set Average (Sensitivity Analysis) ===")
    logger.info(f"   Mean training cutoff: {mean_train_cutoff:.6f} ± {std_train_cutoff:.6f}")
    logger.info(f"   → Can be directly applied to aggregated predictions")
    logger.info(f"\n   === Comparison ===")
    logger.info(f"   Difference between methods: {abs(cutoff_aggregated_optimal - mean_train_cutoff):.6f}")
    logger.info(f"   Relative difference: {abs(cutoff_aggregated_optimal - mean_train_cutoff) / mean_train_cutoff * 100:.2f}%")
    logger.info(f"\n   === Other References ===")
    logger.info(f"   OOF median: {oof_median:.6f} → Aggregated: {cutoff_aggregated_median:.6f}")
    logger.info(f"   Aggregated cohort median: {agg_median:.6f}")
    
    # 第6步：保存截断值信息
    cutoff_info = {
        'model_name': opt_exp.model_name,
        'exp_name': opt_exp.exp_name,
        'oof_statistics': {
            'mean': float(oof_mean),
            'std': float(oof_std),
            'median': float(oof_median),
            'q25': float(oof_q25),
            'q75': float(oof_q75),
            'n_samples': int(oof_sample_count)
        },
        'aggregated_statistics': {
            'mean': float(agg_mean),
            'std': float(agg_std),
            'median': float(agg_median),
            'n_samples': int(n_dev_samples)
        },
        'cutoffs': {
            # 推荐使用：基于OOF log-rank的最佳截断值（类似R surv_cutpoint）
            'oof_optimal': float(best_cutoff_oof),
            'oof_optimal_percentile': float(best_percentile),
            'oof_optimal_normalized': float(oof_optimal_normalized),
            'aggregated_optimal': float(cutoff_aggregated_optimal),
            'logrank_chisquare': float(best_chisq),
            'logrank_pvalue': float(best_pvalue),
            'logrank_pvalue_bonferroni': float(p_bonferroni),
            'n_valid_cutoffs_tested': int(valid_cutoffs_count),
            # 敏感性分析：训练集平均截断值（可直接用于aggregated）
            'train_mean_cutoff': float(mean_train_cutoff),
            'train_std_cutoff': float(std_train_cutoff),
            'train_cutoffs_per_fold': [float(c) for c in train_cutoffs],
            # 对比：基于中位数的截断值
            'oof_median': float(oof_median),
            'oof_median_normalized': float(oof_median_normalized),
            'aggregated_median': float(cutoff_aggregated_median),
            'aggregated_cohort_median': float(agg_median)
        },
        'stratification_info': {
            'high_risk_count': int(high_risk_optimal.sum()),
            'low_risk_count': int(low_risk_optimal.sum()),
            'high_risk_events': int(all_oof_censors[high_risk_optimal].sum()),
            'low_risk_events': int(all_oof_censors[low_risk_optimal].sum())
        }
    }
    
    # 保存为pickle和JSON
    cutoff_path_pkl = os.path.join(model_dir, 'cutoff_info.pkl')
    cutoff_path_json = os.path.join(model_dir, 'cutoff_info.json')
    
    with open(cutoff_path_pkl, 'wb') as f:
        pickle.dump(cutoff_info, f)
    
    import json
    with open(cutoff_path_json, 'w') as f:
        json.dump(cutoff_info, f, indent=2)
    
    logger.info(f"\n💾 Cutoff information saved:")
    logger.info(f"   {cutoff_path_pkl}")
    logger.info(f"   {cutoff_path_json}")
    
    # 提供使用建议
    logger.info(f"\n📋 Usage Recommendations:")
    if abs(cutoff_aggregated_optimal - mean_train_cutoff) / mean_train_cutoff < 0.1:
        logger.info(f"   ✅ Both methods yield similar cutoffs (< 10% difference)")
        logger.info(f"   → Suggests robust and reliable cutoff values")
        logger.info(f"   → Recommend: Use Method 1 (aggregated_optimal) for main analysis")
    else:
        logger.info(f"   ⚠️  Methods show notable difference (> 10%)")
        logger.info(f"   → Consider both in sensitivity analysis")
        logger.info(f"   → Primary: aggregated_optimal (more rigorous)")
        logger.info(f"   → Secondary: train_mean_cutoff (simpler)")
    
    logger.info(f"{'='*80}\n")
    
    return cutoff_info


def load_external_test_data(logger):
    """加载外部测试集数据。"""
    external_test_path = os.path.join(EXTERNAL_DATA_DIR, 'external_test_data.pkl')
    try:
        with open(external_test_path, 'rb') as f:
            data = pickle.load(f)['test']
        logger.info(f"Successfully loaded external test set: {external_test_path}")
        return data
    except Exception as e:
        logger.error(f"Failed to load external test data: {e}. Please run 1_prepare_all_datasets.py first.", exc_info=True)
        return None

# =======================================================================================
# 主函数
# =======================================================================================
def main():
    # 1. 参数解析和日志设置
    base_parser = get_base_parser()
    base_parser.add_argument('--use_optimized', action='store_true', default=True, help="Use optimized hyperparameters (default: True)")
    base_parser.add_argument('--use_baseline', action='store_true', help="Use baseline hyperparameters instead of optimized")
    # 使用实验名称（exp['name']）作为默认运行列表，这样可以区分同一模型的不同变体
    all_model_names = [exp['name'] for exp in BASELINE_EXPERIMENTS]
    base_parser.add_argument('--models_to_run', nargs='+', type=str, default=all_model_names, help="Specify models to run")
    base_parser.add_argument('--pretrain_exp_name', type=str, default='', help='Experiment name containing pretrained weights')
    args = base_parser.parse_args()
    
    # 如果指定了use_baseline，则不使用优化参数
    if args.use_baseline:
        args.use_optimized = False
    
    EVALUATION_NAME = args.exp_name if args.exp_name != 'fusion_experiment' else ('optimized_evaluation' if args.use_optimized else 'baseline_evaluation')
    logger_manager = LoggerManager(experiment_name=EVALUATION_NAME)
    logger = logger_manager.get_logger(__name__)
    
    logger.info("="*80 + f"\n🚀 Starting Model Evaluation Workflow ({'Optimized Params' if args.use_optimized else 'Default Baseline Params'})")
    logger.info(f"Experiment Set Name: {EVALUATION_NAME}")
    logger.info(f"Models to run: {', '.join(args.models_to_run)}" + "\n" + "="*80)
    
    external_data_raw = load_external_test_data(logger)
    if external_data_raw is None: return

    # 2. 选择参数来源 (默认使用优化参数)
    if args.use_optimized:
        # 使用 OPTIMIZED_HYPERPARAMS，键为模型名（含变体后缀）
        experiments_source = {model: {'name': model, 'params': params} for model, params in OPTIMIZED_HYPERPARAMS.items()}
    else:
        # 使用 BASELINE_EXPERIMENTS，键为实验名
        experiments_source = {exp['name']: exp for exp in BASELINE_EXPERIMENTS}

    all_final_results = []
    # 3. 循环执行实验
    for model_name_in in args.models_to_run:
        # 直接使用模型名查找配置
        if model_name_in not in experiments_source:
            logger.warning(f"Configuration for model '{model_name_in}' not found in source, skipping.")
            continue
        exp_config = experiments_source[model_name_in]
        logger.info(f"\n{'='*80}\n➡️  Running Experiment: {model_name_in}\n{'='*80}")

        opt = base_parser.parse_args([]) # Create a fresh opt object
        opt.exp_name = EVALUATION_NAME
        # 继承命令行参数
        for key, value in vars(args).items(): setattr(opt, key, value)
        # 应用配置中的参数
        for key, value in exp_config['params'].items(): setattr(opt, key, value)
        # 如果 mode 未设置，根据模型名推断（去掉 _avg, _weighted 等后缀）
        if not hasattr(opt, 'mode') or not opt.mode:
            base_mode = model_name_in.split('_')[0] if '_' in model_name_in else model_name_in
            # 处理特殊情况：LateFusionNet_avg -> LateFusionNet
            if model_name_in.startswith('LateFusionNet'):
                opt.mode = 'LateFusionNet'
            else:
                opt.mode = base_mode
        # 使用完整的模型名（含变体后缀）作为保存目录名
        opt.model_name = model_name_in
        opt = parse_gpuids(opt)

        cv_results = run_cv_experiment(opt=opt, parser=base_parser, trial=None)
        
        # 计算基于OOF的标准化截断值
        cutoff_info = compute_oof_cutoff_with_standardization(opt, logger)
        
        mean_ext_ci, std_ext_ci, mean_ext_iauc, std_ext_iauc, mean_ext_ibrier, std_ext_ibrier, timepoint_auc_stats, aggregated_results = evaluate_folds_on_external(opt, external_data_raw, logger)
        
        # 保存cutoff_info供后续使用
        opt._cutoff_info = cutoff_info

        result_dict = {
            'Model Architecture': exp_config['name'], 
            'CV Train C-Index': cv_results.get('mean_train_cindex', float('nan')),
            'CV Val C-Index': cv_results.get('mean_val_cindex', float('nan')), 
            'CV Val Std': cv_results.get('std_val_cindex', float('nan')),
            'CV Train I-AUC': cv_results.get('mean_train_iauc', float('nan')),
            'CV Val I-AUC': cv_results.get('mean_val_iauc', float('nan')),
            'CV Train I-Brier': cv_results.get('mean_train_ibrier', float('nan')),
            'CV Val I-Brier': cv_results.get('mean_val_ibrier', float('nan')),
            'External Test C-Index': mean_ext_ci, 
            'External Test Std': std_ext_ci,
            'External Test I-AUC': mean_ext_iauc,
            'External Test I-AUC Std': std_ext_iauc,
            'External Test I-Brier': mean_ext_ibrier,
            'External Test I-Brier Std': std_ext_ibrier
        }
        for timepoint, stats in timepoint_auc_stats.items():
            result_dict[f'External Test {timepoint} AUC'] = stats['mean']
            result_dict[f'External Test {timepoint} AUC Std'] = stats['std']
        result_dict['External Test C-Index (Aggregated)'] = aggregated_results['cindex']
        result_dict['External Test I-AUC (Aggregated)'] = aggregated_results['iauc']
        result_dict['External Test I-Brier (Aggregated)'] = aggregated_results['ibrier']
        for timepoint, auc_value in aggregated_results['timepoint_aucs'].items():
            result_dict[f'External Test {timepoint} AUC (Aggregated)'] = auc_value
        
        # 添加截断值信息
        if hasattr(opt, '_cutoff_info') and opt._cutoff_info:
            cutoff_info = opt._cutoff_info
            result_dict['Cutoff (OOF Optimal)'] = cutoff_info['cutoffs']['aggregated_optimal']
            result_dict['Cutoff (Training Mean)'] = cutoff_info['cutoffs']['train_mean_cutoff']
            result_dict['Cutoff Percentile'] = cutoff_info['cutoffs']['oof_optimal_percentile']
            result_dict['Logrank Chi-square'] = cutoff_info['cutoffs']['logrank_chisquare']
            result_dict['Logrank P-value'] = cutoff_info['cutoffs']['logrank_pvalue']
            result_dict['High Risk Count'] = cutoff_info['stratification_info']['high_risk_count']
            result_dict['Low Risk Count'] = cutoff_info['stratification_info']['low_risk_count']
            result_dict['High Risk Events'] = cutoff_info['stratification_info']['high_risk_events']
            result_dict['Low Risk Events'] = cutoff_info['stratification_info']['low_risk_events']
        
        all_final_results.append(result_dict)

    # 4. 【核心修改】生成最终报告
    if all_final_results:
        df = pd.DataFrame(all_final_results).sort_values(by='External Test C-Index', ascending=False).reset_index(drop=True)
        
        logger.info("\n\n" + "="*120)
        logger.info("--- Final Performance Summary: Cross-Validation vs. External Test Set ---")
        logger.info("="*120 + "\n")
        
        # 定义要显示的列顺序
        display_cols = [
            'Model Architecture', 
            'CV Train C-Index', 
            'CV Val C-Index', 
            'CV Val Std',
            'CV Train I-AUC',
            'CV Val I-AUC',
            'CV Train I-Brier',
            'CV Val I-Brier',
            'External Test C-Index', 
            'External Test Std',
            'External Test C-Index (Aggregated)',
            'External Test I-AUC',
            'External Test I-AUC Std',
            'External Test I-AUC (Aggregated)',
            'External Test I-Brier',
            'External Test I-Brier Std',
            'External Test I-Brier (Aggregated)',
            'External Test 1-year AUC',
            'External Test 1-year AUC Std',
            'External Test 1-year AUC (Aggregated)',
            'External Test 2-year AUC',
            'External Test 2-year AUC Std',
            'External Test 2-year AUC (Aggregated)',
            'External Test 3-year AUC',
            'External Test 3-year AUC Std',
            'External Test 3-year AUC (Aggregated)',
            'External Test 5-year AUC',
            'External Test 5-year AUC Std',
            'External Test 5-year AUC (Aggregated)',
            # 【新增截断值列】
            'Cutoff (OOF Optimal)',
            'Cutoff (Training Mean)',
            'Cutoff Percentile',
            'Logrank Chi-square',
            'Logrank P-value',
            'High Risk Count',
            'Low Risk Count',
            'High Risk Events',
            'Low Risk Events'
        ]
        
        # 确保所有需要的列都存在，以防万一
        for col in display_cols:
            if col not in df.columns:
                df[col] = float('nan')
        
        # 打印到控制台
        logger.info("\n" + df[display_cols].to_string(index=False, float_format="%.4f"))
        logger.info("\n" + "="*120)
        
        # 保存到CSV文件
        report_path = os.path.join(RESULTS_DIR, f'{EVALUATION_NAME}_complete_report.csv')
        df.to_csv(report_path, index=False, float_format="%.4f")
        logger.info(f"\nComplete report saved to: {report_path}")
        
        # === 生成单独的截断值汇总表 ===
        if 'Cutoff (OOF Optimal)' in df.columns:
            logger.info("\n" + "="*120)
            logger.info("--- Cutoff Values Summary ---")
            logger.info("="*120 + "\n")
            
            cutoff_cols = [
                'Model Architecture',
                'Cutoff (OOF Optimal)',
                'Cutoff (Training Mean)', 
                'Cutoff Percentile',
                'Logrank Chi-square',
                'Logrank P-value',
                'High Risk Count',
                'Low Risk Count',
                'High Risk Events',
                'Low Risk Events'
            ]
            
            df_cutoff = df[cutoff_cols].copy()
            
            # 计算额外信息
            df_cutoff['High Risk %'] = (df_cutoff['High Risk Count'] / 
                                        (df_cutoff['High Risk Count'] + df_cutoff['Low Risk Count']) * 100)
            df_cutoff['Event Rate (High)'] = (df_cutoff['High Risk Events'] / 
                                               df_cutoff['High Risk Count'] * 100)
            df_cutoff['Event Rate (Low)'] = (df_cutoff['Low Risk Events'] / 
                                              df_cutoff['Low Risk Count'] * 100)
            df_cutoff['Cutoff Difference (%)'] = abs(
                (df_cutoff['Cutoff (OOF Optimal)'] - df_cutoff['Cutoff (Training Mean)']) / 
                df_cutoff['Cutoff (Training Mean)'] * 100
            )
            
            # 打印截断值汇总（简化版，仅显示）
            logger.info("\n" + df_cutoff.to_string(index=False, float_format="%.4f"))
            logger.info("\n" + "="*120)
            
            # 生成完整版截断值汇总表（包含所有42列信息）
            logger.info(f"\n📊 Generating complete cutoff summary (42 columns)...")
            try:
                from generate_cutoff_summary import generate_full_cutoff_summary
                cutoff_report_path = os.path.join(RESULTS_DIR, f'{EVALUATION_NAME}_cutoff_summary.csv')
                df_full = generate_full_cutoff_summary(EVALUATION_NAME, RESULTS_DIR, CHECKPOINTS_DIR, logger)
                logger.info(f"✅ Complete cutoff summary saved to: {cutoff_report_path}")
                
                # 从完整表中提取一致性分析需要的数据
                if df_full is not None and 'Cutoff Difference (%)' in df_full.columns:
                    avg_diff = df_full['Cutoff Difference (%)'].mean()
                else:
                    avg_diff = df_cutoff['Cutoff Difference (%)'].mean()
            except Exception as e:
                logger.warning(f"⚠️  Could not generate complete cutoff summary: {e}")
                logger.info(f"   You can manually generate it later using:")
                logger.info(f"   python scripts/generate_cutoff_summary.py --exp_name {EVALUATION_NAME}")
                avg_diff = df_cutoff['Cutoff Difference (%)'].mean()
            
            # 分析截断值一致性
            logger.info("\n📊 Cutoff Consistency Analysis:")
            logger.info(f"  Average difference between OOF and Training methods: {avg_diff:.2f}%")
            
            if avg_diff < 10:
                logger.info(f"  ✅ Excellent consistency across methods (< 10%)")
            elif avg_diff < 20:
                logger.info(f"  ✓ Good consistency across methods (< 20%)")
            else:
                logger.info(f"  ⚠️  Notable variation between methods (> 20%)")
                logger.info(f"     Consider examining individual models")

if __name__ == '__main__':
    main()