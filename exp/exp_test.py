from pathlib import Path
import datetime
import warnings
import yaml
import json
from collections import OrderedDict
from typing import Generator
from dataclasses import asdict
import importlib

import numpy as np
from tqdm import tqdm
import torch
from torch import optim, Tensor
from torch.nn import Module
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR, LRScheduler
from accelerate import load_checkpoint_in_model

from data.data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, test_params_and_flops, test_peak_gpu_memory, test_training_step_time, test_inference_step_time
from utils.metrics import metric
from utils.globals import logger, accelerator
from utils.ExpConfigs import ExpConfigs

warnings.filterwarnings('ignore')


class Exp_Main(Exp_Basic):
    def __init__(self, configs: ExpConfigs):
        super(Exp_Main, self).__init__(configs)

    def _build_model(self) -> Module:
        model_module = importlib.import_module("models." + self.configs.model_name)
        model = model_module.Model(self.configs)
        return model

    def _get_data(self, flag: str) -> tuple[Dataset, DataLoader]:
        data_set, data_loader = data_provider(self.configs, flag)
        return data_set, data_loader

    def _select_optimizer(self, model: Module) -> optim.Optimizer:
        model_optim = optim.Adam(model.parameters(), lr=self.configs.learning_rate)
        return model_optim

    def _select_lr_scheduler(self, optimizer: optim.Optimizer) -> LRScheduler:
        if self.configs.lr_scheduler == 'ExponentialDecayLR':
            scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: 0.5 ** epoch)
        elif self.configs.lr_scheduler == 'ManualMilestonesLR':
            from lr_schedulers.ManualMilestonesLR import ManualMilestonesLR
            user_milestones = {2:5e-5, 4:1e-5, 6:5e-6, 8:1e-6, 10:5e-7, 15:1e-7, 20:5e-8}
            milestones = {k-1: v for k, v in user_milestones.items()}
            scheduler = ManualMilestonesLR(optimizer, milestones)
        elif self.configs.lr_scheduler == 'DelayedStepDecayLR':
            scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: 1.0 if epoch < 2 else (0.8 ** (epoch - 2)))
        elif self.configs.lr_scheduler == 'CosineAnnealingLR':
            scheduler = CosineAnnealingLR(optimizer, T_max=self.configs.train_epochs, eta_min=0.0)
        elif self.configs.lr_scheduler == "MultiStepLR":
            scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer, milestones=[0.75 * self.configs.train_epochs, 0.9 * self.configs.train_epochs], gamma=0.1
            )
        elif self.configs.lr_scheduler == 'constant':
            scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: 1.0)
        else:
            logger.exception(f"Unknown lr scheduler '{self.configs.lr_scheduler}'", stack_info=True)
            exit(1)
        return scheduler

    def _select_criterion(self) -> Module:
        loss_module = importlib.import_module("loss_fns." + self.configs.loss)
        criterion = loss_module.Loss(self.configs)
        return criterion

    def _get_state_dict(self, path: Path) -> OrderedDict:
        logger.info(f"Loading model checkpoint from {path}")
        state_dict = torch.load(path)
        new_state_dict = OrderedDict()
        if_fixed = False
        for key, value in state_dict.items():
            if 's4' in key and (('B' in key or 'P' in key or 'w' in key) and ('weight' not in key)):
                if_fixed = True
                continue
            new_state_dict[key] = value.contiguous()
        if if_fixed:
            logger.warning("Automatically fixed model state dict errors. It may cause unexpected behavior!")
        return new_state_dict

    def _check_model_outputs(self, batch:dict, outputs:dict) -> None:
        if type(outputs) is not dict:
            logger.exception(f"Expect model's forward function to return dict. Current output's data type is {type(outputs)}.", stack_info=True)
            exit(1)
        if self.configs.task_name in ["short_term_forecast", "long_term_forecast"]:
            if "true" in outputs.keys() and not torch.equal(batch["y"], outputs["true"]):
                logger.warning(f"Model's outputs['true'] is not equal to input's batch['y']. Please confirm that you are not using input's batch['y'] as ground truth. This is expected in some models such as diffusion.")

    def _merge_gathered_dicts(self, dicts: list[dict]) -> dict:
        merged_dict = {}
        keys_not_returned = []
        for d in dicts:
            for key, tensor in d.items():
                if type(tensor).__name__ != "Tensor":
                    if key not in keys_not_returned:
                        keys_not_returned.append(key)
                        logger.warning(f"{key=} will not be gathered for metric calculation in test, since its value has data type '{type(tensor).__name__}', which is not 'Tensor'")
                    continue
                if key in merged_dict:
                    merged_dict[key] = torch.cat((merged_dict[key], tensor.detach().cpu()), dim=0)
                else:
                    merged_dict[key] = tensor.detach().cpu()
        return merged_dict

    def vali(self, model_train: Module, vali_loader: DataLoader, criterion: Module, current_epoch: int, train_stage: int) -> np.ndarray:
        # Sanity Check 模式下不建议跑验证，因为我们只关心 Train Loss 是否归零
        total_loss = []
        model_train.eval()
        with torch.no_grad():
            with tqdm(total=len(vali_loader), leave=False, desc="Validating") as it:
                batch: dict[str, Tensor]
                for i, batch in enumerate(vali_loader):
                    # 为了加速 Sanity Check，只跑几个 batch 验证一下即可，不需要全跑
                    if i > 2: break 
                    
                    if not self.configs.use_multi_gpu:
                        batch = {k: v.to(f"cuda:{self.configs.gpu_id}") for k, v in batch.items()}

                    outputs: dict[str, Tensor] = model_train(
                        exp_stage="val",
                        train_stage=train_stage,
                        **batch
                    )

                    loss: Tensor = criterion(
                        exp_stage="val",
                        model=model_train,
                        **outputs
                    )["loss"]
                    total_loss.append(loss.item())

                    if accelerator.is_main_process:
                        it.update()
                        it.set_postfix(loss=f"{loss.item():.2e}")
        total_loss = np.average(total_loss) if len(total_loss) > 0 else 0.0
        model_train.train()
        return total_loss

    def train(self) -> None:
        logger.info('>>>>>>> [SANITY CHECK MODE] training start <<<<<<<')
        logger.warning("!!! 注意：正在运行过拟合测试。验证集和早停已被禁用/简化，只使用一个Batch进行训练 !!!")
        
        base_path = Path(self.configs.checkpoints)
        if self.configs.ablation_name:
            base_path = base_path / self.configs.ablation_name
        path = base_path / self.configs.dataset_name / self.configs.model_name / self.configs.model_id / f"{self.configs.seq_len}_{self.configs.pred_len}" / self.configs.subfolder_train / f"iter{self.configs.itr_i}"
        path.mkdir(parents=True, exist_ok=True)
        
        with open(path / "configs.yaml", 'w', encoding='utf-8') as f:
            yaml.dump(asdict(self.configs), f, default_flow_style=False)

        accelerator.project_configuration.set_directories(project_dir=path)

        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')

        model_train = self._build_model()
        model_optim = self._select_optimizer(model_train)
        lr_scheduler = self._select_lr_scheduler(model_optim)
        criterion = self._select_criterion()

        if not self.configs.sweep:
            train_loader, vali_loader, model_train, model_optim = accelerator.prepare(
                train_loader, vali_loader, model_train, model_optim
            )
            accelerator.register_for_checkpointing(model_optim)
        else:
            model_train, model_optim = accelerator.prepare(model_train, model_optim)

        initial_optimizer_state = model_optim.state_dict()
        initial_scheduler_state = lr_scheduler.state_dict()

        if not self.configs.use_multi_gpu:
            model_train = model_train.to(f"cuda:{self.configs.gpu_id}")

        # ============================================================
        # 【SANITY CHECK 核心修改】: 锁定一个 Fixed Batch
        # ============================================================
        print("\n" + "="*50)
        print("  正在提取 Fixed Batch 用于过拟合测试...")
        # 从 loader 中取出一个 batch，并固定住
        train_iter = iter(train_loader)
        fixed_batch = next(train_iter)
        
        # 简单打印一下 shape 确认没取错
        first_key = next(iter(fixed_batch))
        print(f"  Fixed Batch Shape ({first_key}): {fixed_batch[first_key].shape}")
        print("="*50 + "\n")
        # ============================================================

        for train_stage in range(1, self.configs.n_train_stages + 1):
            # Sanity Check 不需要早停，或者把 patience 设无限大
            early_stopping = EarlyStopping(patience=99999, verbose=True) 
            
            logger.info(f"Train stage {train_stage}/{self.configs.n_train_stages} starts.")
            
            # Epoch 循环
            for epoch in tqdm(range(self.configs.train_epochs), desc="Overfitting Epochs"):
                train_loss = []
                model_train.train()
                
                # ========================================================
                # 【SANITY CHECK 修改】: 
                # 不再循环整个 loader，而是强制使用 fixed_batch 跑一次 (或多次)
                # ========================================================
                
                # 模拟跑这一个 batch
                # 注意：fixed_batch 已经在 accelerator.prepare 后取出，通常已经在正确设备上
                # 如果没有，下面的代码会处理
                batch = fixed_batch 
                
                model_optim.zero_grad()
                if not self.configs.use_multi_gpu:
                    batch = {k: v.to(f"cuda:{self.configs.gpu_id}") for k, v in batch.items()}

                outputs: dict[str, Tensor] = model_train(
                    exp_stage="train",
                    train_stage=train_stage,
                    **batch
                )

                if epoch == 0:
                    self._check_model_outputs(batch, outputs)
                
                loss: Tensor = criterion(
                    exp_stage="train",
                    model=model_train,
                    **outputs
                )["loss"]

                train_loss.append(loss.item())

                if self.configs.sweep:
                    loss.backward(retain_graph=self.configs.retain_graph)
                else:
                    accelerator.backward(loss, retain_graph=self.configs.retain_graph)
                model_optim.step()

                # 打印当前 Epoch 的 Loss (非常关键)
                if epoch % 1 == 0: # 每轮都打
                    current_loss = loss.item()
                    logger.info(f"Epoch: {epoch + 1} | Train Loss: {current_loss:.7f}")

                # ========================================================
                # 验证与保存逻辑 (Sanity Check 可大幅简化)
                # ========================================================
                # 只有当 Loss 降得非常低时才去跑一下验证，或者干脆不跑
                # 这里为了保留代码结构，我们仅仅做记录，不触发 Early Stopping
                
                if epoch % 10 == 0: # 每10轮记录一下
                     pass # 跳过繁琐的验证

                lr_scheduler.step()

            # Reset optimizer (通常 Sanity Check 跑一次就行了，这里保留原逻辑)
            model_optim.load_state_dict(initial_optimizer_state)
            lr_scheduler.load_state_dict(initial_scheduler_state)

    def test(self) -> None:
        # Sanity Check 不需要 Test，直接跳过
        logger.info('>>>>>>> [SANITY CHECK] Testing skipped <<<<<<<')
        return