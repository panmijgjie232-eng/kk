"""
APN 时间序列预测主程序入口

本文件的作用：
1. 初始化全局参数和配置
2. 控制训练流程（普通训练、超参数搜索、仅测试）
3. 管理随机种子、GPU、日志记录等
"""

import random        # Python随机数生成库
import datetime      # 时间日期处理库

import torch         # PyTorch深度学习框架
import numpy as np   # NumPy数值计算库

# 导入实验框架
from exp.exp_test import Exp_Main      # 主实验类，包含train()和test()方法

# 导入全局工具
from utils.globals import logger, accelerator  # logger:日志记录, accelerator:多GPU管理工具
from utils.configs import configs              # 全局配置对象，存储所有命令行参数

def main():
    """
    主函数：协调整个训练或测试流程
    支持三种模式：
    1. 超参数搜索模式（configs.sweep=1）
    2. 普通训练模式（configs.is_training=1）
    3. 仅测试模式（configs.is_training=0）
    """
    """
    主函数：协调整个训练或测试流程
    支持三种模式：
    1. 超参数搜索模式（configs.sweep=1）
    2. 普通训练模式（configs.is_training=1）
    3. 仅测试模式（configs.is_training=0）
    """
    # ==================== 第一步：准备随机种子列表 ====================
    # 生成多个不同的随机种子，用于重复实验（itr次）
    # 例如：configs.itr=5 时，生成 [2024, 2025, 2026, 2027, 2028]
    fix_seed_list = range(2024, 2024 + configs.itr)

    # ==================== 第二步：检查GPU可用性 ====================
    # 自动检测GPU是否可用，并更新configs.use_gpu
    # 如果用户配置了use_gpu=1且GPU实际可用，则使用GPU；否则使用CPU
    configs.use_gpu = True if torch.cuda.is_available() and configs.use_gpu else False

    # ==================== 第三步：选择实验类 ====================
    # 将Exp_Main类赋值给Exp，方便后续使用


    # ==================== 模式一：超参数搜索（Hyperparameter Sweep） ====================
    Exp = Exp_Main
    if configs.sweep:
        '''
        Currently, wandb sweep with huggingface accelerate multi GPU is tricky, use at your own risk.
        It is running N cases of hyperparameter settings at the same time, each case in a GPU. It's NOT running 1 case using all GPUs.
        - `wandb.sweep` is only created in the main process
        - `wandb.agent` is created in every process, where the sweep_id is obtained via tmp file on disk
        - `accelerate.backward` and `accelerate.log` are not used
        '''
        # hyperparameter search using wandb sweep
        logger.info('>>>>>>> sweeping start <<<<<<<')

        subfolder = datetime.datetime.now().strftime("%Y_%m%d_%H%M")
        configs.subfolder_train = subfolder
        # Automatically enable wandb logging when sweeping
        configs.wandb = 1
        logger.debug('wandb=1: Weight & Bias logging is automatically enabled')

        # ignore itr, only train once for each combination
        configs.itr = 1
        configs.itr_i = 0
        logger.debug('itr=1: training iteration is automatically overwritten to 1')

        random.seed(fix_seed_list[configs.itr_i])
        torch.manual_seed(fix_seed_list[configs.itr_i])
        np.random.seed(fix_seed_list[configs.itr_i])

        exp = Exp(configs)

        exp.train()
        exp.test()

    elif configs.is_training:
        subfolder = datetime.datetime.now().strftime("%Y_%m%d_%H%M")
        configs.subfolder_train = subfolder
        for i in range(configs.itr):
            configs.itr_i = i

            random.seed(fix_seed_list[i])
            torch.manual_seed(fix_seed_list[i])
            np.random.seed(fix_seed_list[i])

            exp = Exp(configs)
            exp.train()

            torch.cuda.empty_cache()
        exp.test()
    else:
        exp = Exp(configs)
        exp.test()
        torch.cuda.empty_cache()

if __name__ == "__main__":
    # warp the codes, such that errors will only be outputted from the main process
    try:
        if not configs.sweep:
            main()
        else:
            import wandb
            sweep_configuration = {
                "method": "grid",
                "metric": {"goal": "minimize", "name": "loss_test"},
                "parameters": {
                    "learning_rate": {"values": [0.01, 0.001, 0.0001, 0.00001]},
                    "batch_size": {"values": [16, 32, 64, 128]},
                },
            }
            temp_file_path = "storage/tmp.txt"
            if accelerator.is_main_process:
                sweep_id = wandb.sweep(sweep=sweep_configuration, project="YOUR_PROJECT_NAME")
                with open(temp_file_path, mode='w', encoding="utf-8") as f:
                    f.write(sweep_id)
            accelerator.wait_for_everyone()
            sweep_id = None
            with open(temp_file_path, mode='r', encoding="utf-8") as f:
                sweep_id = f.readline()
            wandb.agent(
                sweep_id, 
                function=main, 
                project="YOUR_PROJECT_NAME",
                count=16
            )
    except KeyboardInterrupt:
        if accelerator.is_main_process:
            print("\nProcess interrupted...")
    except Exception as e:
        if accelerator.is_main_process:
            logger.exception(f"{e}", stack_info=True)
            exit(1)
