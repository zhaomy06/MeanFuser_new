from typing import Tuple
from pathlib import Path
import logging
import os
import random
import datetime
import numpy as np
import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from swanlab.integration.pytorch_lightning import SwanLabLogger
from pytorch_lightning.strategies import DDPStrategy
from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import SceneFilter
from navsim.common.dataloader import SceneLoader
from navsim.planning.training.dataset import CacheOnlyDataset, Dataset
from navsim.planning.training.agent_lightning_module import AgentLightningModule

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/training"
CONFIG_NAME = "default_training"


def build_training_logger(cfg: DictConfig):
    if 'debug' in cfg.experiment_name:
        return None

    if os.environ.get("USE_SWANLAB", "0") != "1":
        return None

    tags = [tag for tag in os.environ.get("SWANLAB_TAGS", "").split(",") if tag]
    return SwanLabLogger(
        project=os.environ.get("SWANLAB_PROJECT", cfg.experiment_name),
        workspace=os.environ.get("SWANLAB_WORKSPACE") or None,
        experiment_name=os.environ.get("SWANLAB_EXPERIMENT_NAME", f"{cfg.experiment_name}_{cfg.experiment_uid}"),
        logdir=os.environ.get("SWANLAB_LOGDIR", f"{cfg.output_dir}/swanlab"),
        save_dir=cfg.output_dir,
        mode=os.environ.get("SWANLAB_MODE") or None,
        tags=tags or None,
    )

def build_datasets(cfg: DictConfig, agent: AbstractAgent) -> Tuple[Dataset, Dataset]:
    """
    Builds training and validation datasets from omega config
    :param cfg: omegaconf dictionary
    :param agent: interface of agents in NAVSIM
    :return: tuple for training and validation dataset
    """
    train_scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    if train_scene_filter.log_names is not None:
        train_scene_filter.log_names = [
            log_name for log_name in train_scene_filter.log_names if log_name in cfg.train_logs
        ]
    else:
        train_scene_filter.log_names = cfg.train_logs

    val_scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    if val_scene_filter.log_names is not None:
        val_scene_filter.log_names = [log_name for log_name in val_scene_filter.log_names if log_name in cfg.val_logs]
    else:
        val_scene_filter.log_names = cfg.val_logs

    data_path = Path(cfg.navsim_log_path)
    sensor_blobs_path = Path(cfg.get("sensor_blobs_path", cfg.get("original_sensor_path")))

    train_scene_loader = SceneLoader(
        sensor_blobs_path=sensor_blobs_path,
        data_path=data_path,
        scene_filter=train_scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    val_scene_loader = SceneLoader(
        sensor_blobs_path=sensor_blobs_path,
        data_path=data_path,
        scene_filter=val_scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    train_data = Dataset(
        scene_loader=train_scene_loader,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        cache_path=cfg.cache_path,
        force_cache_computation=cfg.force_cache_computation,
    )

    val_data = Dataset(
        scene_loader=val_scene_loader,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        cache_path=cfg.cache_path,
        force_cache_computation=cfg.force_cache_computation,
    )

    return train_data, val_data


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main entrypoint for training an agent.
    :param cfg: omegaconf dictionary
    """

    pl.seed_everything(cfg.seed, workers=True)
    
    logger.info(f"Global Seed set to {cfg.seed}")
    logger.info(f"Path where all results are stored: {cfg.output_dir}")

    logger.info("Building Agent")
    cfg.agent.max_epochs = cfg.trainer.params.max_epochs
    cfg.agent.config.output_dir = cfg.output_dir
    agent: AbstractAgent = instantiate(cfg.agent)

    logger.info("Building Lightning Module")
    lightning_module = AgentLightningModule(
        agent=agent,
    )
    validation_disabled = cfg.trainer.params.get("limit_val_batches", 1.0) == 0

    if cfg.use_cache_without_dataset:
        logger.info("Using cached data without building SceneLoader")
        assert (
            not cfg.force_cache_computation
        ), "force_cache_computation must be False when using cached data without building SceneLoader"
        assert (
            cfg.cache_path is not None
        ), "cache_path must be provided when using cached data without building SceneLoader"
        train_data = CacheOnlyDataset(
            cache_path=cfg.cache_path,
            feature_builders=agent.get_feature_builders(),
            target_builders=agent.get_target_builders(),
            log_names=cfg.train_logs,
            is_training=True,
        )
        if validation_disabled:
            logger.info("Skipping validation dataset construction because limit_val_batches=0")
            val_data = None
        else:
            val_data = CacheOnlyDataset(
                cache_path=cfg.cache_path,
                feature_builders=agent.get_feature_builders(),
                target_builders=agent.get_target_builders(),
                log_names=cfg.val_logs,
                is_training=False,
            )
    else:
        logger.info("Building SceneLoader")
        train_data, val_data = build_datasets(cfg, agent)

    logger.info("Building Datasets")
    train_dataloader = DataLoader(train_data, **cfg.dataloader.params, shuffle=True)
    val_dataloader = None if val_data is None else DataLoader(val_data, **cfg.dataloader.params, shuffle=False)
    logger.info("Num training samples: %d", len(train_data))
    if val_data is not None:
        logger.info("Num validation samples: %d", len(val_data))

    training_logger = build_training_logger(cfg)

    logger.info("Building Trainer")
    if cfg.trainer.params.get('strategy') is not None:
        cfg.trainer.params.__delattr__('strategy')
    trainer = pl.Trainer(**cfg.trainer.params,
                            callbacks=agent.get_training_callbacks(),
                            logger=training_logger,
                            strategy=DDPStrategy(
                                static_graph=False, 
                                timeout=datetime.timedelta(seconds=3600),
                                find_unused_parameters=True,)
                    )
    resume_from_checkpoint = cfg.get("resume_from_checkpoint", None)
    if resume_from_checkpoint:
        resume_from_checkpoint = str(resume_from_checkpoint)
        logger.info("Resuming training from checkpoint: %s", resume_from_checkpoint)
    else:
        resume_from_checkpoint = None
    
    logger.info("Starting Training")
    trainer.fit(
        model=lightning_module,
        train_dataloaders=train_dataloader,
        val_dataloaders=val_dataloader,
        ckpt_path=resume_from_checkpoint,
    )


if __name__ == "__main__":
    main()
