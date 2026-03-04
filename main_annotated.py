"""
================================================================================
APN 时间序列预测项目 - 主程序入口文件
================================================================================

本文件说明：
  - 项目的执行入口
  - 管理三种工作模式：(1)超参数搜索 (2)普通训练 (3)仅测试
  - 初始化全局参数、随机种子、GPU配置
  - 处理多GPU训练和错误管理

================================================================================
"""

import random        # Python标准库：随机数生成
import datetime      # Python标准库：日期和时间处理

import torch         # 深度学习框架：PyTorch
import numpy as np   # 科学计算库：NumPy

# 导入实验框架
from exp.exp_main import Exp_Main           # 主实验类，包含训练和测试方法
                                            # 继承自exp_basic.py的Exp_Basic

# 导入全局配置和工具
from utils.globals import logger, accelerator  # logger:日志记录系统
                                                # accelerator:HuggingFace分布式训练工具
from utils.configs import configs              # 全局配置对象，存储所有命令行参数


def main():
    """
    ============================================================================
    【主函数】协调整个训练或测试流程
    ============================================================================
    
    支持三种模式：
      1. 超参数搜索模式  → if configs.sweep == 1
      2. 普通训练模式    → elif configs.is_training == 1
      3. 仅测试模式      → else (configs.is_training == 0)
    """

    # ============================================================================
    # 【第一步】生成多个随机种子列表
    # ============================================================================
    # 用途：支持多次重复实验（configs.itr表示重复次数）
    # 
    # 举例：
    #   如果 configs.itr = 5，则 fix_seed_list = [2024, 2025, 2026, 2027, 2028]
    #   这样5次实验使用不同的随机种子，但保证可重现性
    fix_seed_list = range(2024, 2024 + configs.itr)

    # ============================================================================
    # 【第二步】自动检查GPU可用性
    # ============================================================================
    # 逻辑：
    #   IF 用户设置了 --use_gpu 1 AND GPU硬件可用
    #   THEN 使用GPU
    #   ELSE 自动降级到CPU
    #
    # 好处：
    #   - 避免代码在没有GPU的机器上崩溃
    #   - 用户不用手动改参数就能跨设备运行
    configs.use_gpu = True if torch.cuda.is_available() and configs.use_gpu else False

    # ============================================================================
    # 【第三步】选择实验类
    # ============================================================================
    # 说明：虽然这里只有Exp_Main，但保留此行便于未来扩展其他实验类
    Exp = Exp_Main


    # ============================================================================
    # 【工作模式一】超参数搜索（Hyperparameter Sweep）
    # ============================================================================
    if configs.sweep:
        """
        激活条件：--sweep 1
        
        工作原理：
          - 使用 Weights & Biases (wandb) 库进行网格搜索
          - 同时在多个GPU上运行多个超参数组合
          - 每个GPU独立运行一个组合（NOT 一个组合用所有GPU）
          - wandb自动跟踪、比较、可视化结果
        
        重要提示：
          - wandb.sweep 仅在主进程创建sweep_id
          - wandb.agent 在每个进程都创建，通过磁盘临时文件获取sweep_id
          - accelerate.backward 和 accelerate.log 在sweep中不使用
        """
        logger.info('>>>>>>> sweeping start <<<<<<<')

        # ------生成时间戳作为此次实验的文件夹名------
        # 格式示例：2025_0122_1430（年_月日_时分）
        subfolder = datetime.datetime.now().strftime("%Y_%m%d_%H%M")
        configs.subfolder_train = subfolder

        # ------【重要】自动启用wandb日志------
        # sweep模式必须启用wandb，所以自动设置此项
        # 这样用户不需要同时指定 --sweep 1 --wandb 1
        configs.wandb = 1
        logger.debug('wandb=1: Weight & Bias logging is automatically enabled')

        # ------【重要】超参数搜索只训练一次------
        # 用户指定的--itr参数会被忽略，强制设置为1
        # 原因：sweep的多次循环来自wandb的网格搜索，不需要这里再循环
        configs.itr = 1
        configs.itr_i = 0
        logger.debug('itr=1: training iteration is automatically overwritten to 1')

        # ========== 【关键】设置随机种子以确保实验可重现性 ==========
        # 为什么需要三个？
        #   1. random.seed() → Python标准库random模块
        #   2. torch.manual_seed() → PyTorch的CPU操作
        #   3. np.random.seed() → NumPy的随机数生成
        # 
        # 【注意】如果使用GPU，理想上还应该：
        #   torch.cuda.manual_seed_all(seed)  # 但此代码中没有显式设置
        
        random.seed(fix_seed_list[configs.itr_i])
        torch.manual_seed(fix_seed_list[configs.itr_i])
        np.random.seed(fix_seed_list[configs.itr_i])

        # ========== 【执行】创建实验对象并运行 ==========
        # 初始化实验类，传入全局配置
        exp = Exp(configs)

        # 训练模型（wandb会自动记录训练曲线）
        exp.train()

        # 在测试集上评估模型（wandb会记录最终指标）
        exp.test()


    # ============================================================================
    # 【工作模式二】普通训练（Normal Training）
    # ============================================================================
    elif configs.is_training:
        """
        激活条件：--is_training 1（默认）
        
        工作流程：
          1. 循环 configs.itr 次（默认5次）
          2. 每次使用不同的随机种子
          3. 在验证集上选出最优模型
          4. 所有itr次的模型都训练完后，在测试集上统一评估
        """

        # 生成时间戳作为此次训练的文件夹名
        subfolder = datetime.datetime.now().strftime("%Y_%m%d_%H%M")
        configs.subfolder_train = subfolder

        # ========== 【循环】重复训练configs.itr次 ==========
        # 为什么要重复多次？
        #   - 神经网络初始化随机，多次训练得到多个模型
        #   - 可以计算性能的平均值和方差
        #   - 提高实验的鲁棒性和可信度
        
        for i in range(configs.itr):
            # 记录当前是第几次迭代（0-based）
            configs.itr_i = i

            # ------设置随机种子（和sweep模式相同）------
            # 第1次迭代用 fix_seed_list[0] = 2024
            # 第2次迭代用 fix_seed_list[1] = 2025
            # ...依此类推
            random.seed(fix_seed_list[i])
            torch.manual_seed(fix_seed_list[i])
            np.random.seed(fix_seed_list[i])

            # ------【执行】训练模型------
            # 创建新的实验对象（每次迭代都是全新对象）
            exp = Exp(configs)
            
            # 训练模型并在验证集上寻找最优权重
            exp.train()

            # ------【清理】释放GPU显存------
            # 在CPU上进行反向传播需要存储梯度，占用显存
            # 每个迭代后清理，为下一次迭代腾出空间
            torch.cuda.empty_cache()

        # ========== 【最终】在测试集上统一评估 ==========
        # 使用最后一次迭代中训练出的模型
        # 计算 MAE, MSE, RMSE, MAPE 等指标
        exp.test()


    # ============================================================================
    # 【工作模式三】仅测试（Test Only）
    # ============================================================================
    else:
        """
        激活条件：--is_training 0
        
        用途：
          - 加载已训练的模型权重（--checkpoints_test指定路径）
          - 在测试集上评估性能
          - 不进行任何训练
        
        常见场景：
          1. 复现他人论文的结果
          2. 对比不同模型的性能
          3. 在新数据集上测试已训练模型
        """
        
        # 创建实验对象
        exp = Exp(configs)
        
        # 仅执行测试（不训练）
        exp.test()
        
        # 释放GPU显存
        torch.cuda.empty_cache()


# ================================================================================
# 【程序入口】使用if __name__ == "__main__"保护
# ================================================================================
if __name__ == "__main__":
    """
    为什么需要此保护？
      - 当脚本被导入为模块时，if __name__ == "__main__"下的代码不会执行
      - 防止在多进程环境下重复执行初始化代码
      - 在分布式训练中特别重要
    """

    try:
        # ========== 【分支一】正常训练或测试流程 ==========
        if not configs.sweep:
            # 直接调用main()执行训练或测试
            main()

        # ========== 【分支二】超参数搜索流程 ==========
        else:
            """
            wandb sweep的执行流程：
              1. 主进程创建sweep任务，获取sweep_id
              2. sweep_id通过临时文件共享给其他进程
              3. 所有进程调用wandb.agent()，按sweep_id获取超参数
              4. 每个进程运行main()函数，使用分配的超参数
            """
            
            # 导入wandb库
            import wandb

            # ------定义超参数搜索配置------
            sweep_configuration = {
                "method": "grid",  # 使用网格搜索（枚举所有组合）
                
                "metric": {        # 优化目标
                    "goal": "minimize",      # 最小化此指标
                    "name": "loss_test"      # 使用测试集损失
                },
                
                "parameters": {    # 超参数搜索空间
                    "learning_rate": {
                        "values": [0.01, 0.001, 0.0001, 0.00001]  # 4个值
                    },
                    "batch_size": {
                        "values": [16, 32, 64, 128]  # 4个值
                    },
                    # 总组合数：4 × 4 = 16 种
                },
            }

            # 临时文件路径，用于主进程和其他进程共享sweep_id
            temp_file_path = "storage/tmp.txt"

            # ------【仅主进程】创建sweep任务------
            # 只有accelerator.is_main_process为True的进程才执行此代码
            # 其他进程会在accelerator.wait_for_everyone()处等待
            if accelerator.is_main_process:
                # 向wandb提交sweep配置
                sweep_id = wandb.sweep(
                    sweep=sweep_configuration,
                    project="YOUR_PROJECT_NAME"  # 修改为你的wandb项目名
                )
                
                # 将sweep_id写入临时文件，其他进程可以读取
                with open(temp_file_path, mode='w', encoding="utf-8") as f:
                    f.write(sweep_id)

            # ------【同步点】等待主进程完成=====
            # 确保所有进程都走到这里后再继续
            # 这样其他进程可以读取到sweep_id
            accelerator.wait_for_everyone()

            # ------【所有进程】从文件读取sweep_id------
            sweep_id = None
            with open(temp_file_path, mode='r', encoding="utf-8") as f:
                sweep_id = f.readline()

            # ------【所有进程】启动sweep agent------
            # 每个进程都会调用wandb.agent()
            # wandb会根据sweep_id分配不同的超参数给各进程
            wandb.agent(
                sweep_id,                         # sweep任务ID
                function=main,                    # 每次迭代调用main()函数
                project="YOUR_PROJECT_NAME",      # 同上，修改为你的项目名
                count=16                          # 运行16个sweep样本
                                                  # （与超参数组合数一致）
            )

    # ========== 【异常处理一】用户中断（Ctrl+C） ==========
    except KeyboardInterrupt:
        # 仅主进程输出中断消息
        if accelerator.is_main_process:
            print("\nProcess interrupted...")

    # ========== 【异常处理二】其他运行时错误 ==========
    except Exception as e:
        # 仅主进程输出错误信息和堆栈跟踪
        if accelerator.is_main_process:
            logger.exception(f"{e}", stack_info=True)
            exit(1)  # 非零退出码表示错误
