import logging
import os
import pickle
import random
from pathlib import Path
from typing import Any, Dict, List

import hydra
import numpy as np
import pytorch_lightning as pl
import torch
import torch.distributed as dist
from hydra.utils import instantiate
from nuplan.planning.script.builders.logging_builder import build_logger
from omegaconf import DictConfig, ListConfig
from torch.utils.data import DataLoader

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import SensorConfig
from navsim.common.dataloader import MetricCacheLoader, SceneLoader
from navsim.planning.training.agent_lightning_module import AgentLightningModule
from navsim.planning.training.dataset import CacheOnlyDataset


logger = logging.getLogger(__name__)

CONFIG_PATH = "config/pdm_scoring"
CONFIG_NAME = "default_run_pdm_score"


def _as_list(value: Any, name: str) -> List[str]:
    if value is None:
        raise ValueError(f"Missing required config value: {name}")
    if isinstance(value, (list, ListConfig)):
        return [str(item) for item in value]
    return [item for item in str(value).split(",") if item]


def _rank() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return 0


def _reset_predict_seed(cfg: DictConfig) -> None:
    seed = cfg.get("predict_seed", None)
    if seed is None:
        return
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_agent_checkpoint(agent: AbstractAgent, ckpt_path: Path) -> None:
    state_dict: Dict[str, Any] = torch.load(ckpt_path, map_location=torch.device("cpu"))["state_dict"]
    agent.load_state_dict({key.replace("agent.", ""): value for key, value in state_dict.items()}, strict=True)
    if _rank() == 0:
        print(f"Loaded model from {ckpt_path}", flush=True)


def _merge_predictions(predictions: List[Any]) -> Dict[str, Any]:
    merged_predictions: Dict[str, Any] = {}
    for proc_prediction in predictions:
        if proc_prediction is None:
            continue
        for item in proc_prediction:
            merged_predictions.update(item)
    return merged_predictions


def _save_predictions(predictions: Dict[str, Any], prediction_pkl_path: Path) -> None:
    prediction_pkl_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = prediction_pkl_path.with_suffix(prediction_pkl_path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        pickle.dump(predictions, f)
    os.replace(tmp_path, prediction_pkl_path)
    print(f"Subscore/Trajectories saved to {prediction_pkl_path}", flush=True)


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    build_logger(cfg)

    ckpt_paths = [Path(path) for path in _as_list(cfg.get("multi_ckpt_paths", None), "multi_ckpt_paths")]
    prediction_pkl_paths = [Path(path) for path in _as_list(cfg.get("multi_prediction_pkl_paths", None), "multi_prediction_pkl_paths")]
    if len(ckpt_paths) != len(prediction_pkl_paths):
        raise ValueError("multi_ckpt_paths and multi_prediction_pkl_paths must have the same length")
    if not ckpt_paths:
        raise ValueError("No checkpoints were provided")

    cfg.agent.checkpoint_path = str(ckpt_paths[0])
    scene_filter = instantiate(cfg.train_test_split.scene_filter)
    scene_loader = SceneLoader(
        sensor_blobs_path=None,
        data_path=Path(cfg.navsim_log_path),
        scene_filter=instantiate(cfg.train_test_split.scene_filter),
        sensor_config=SensorConfig.build_no_sensors(),
    )
    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))

    agent: AbstractAgent = instantiate(cfg.agent)
    _load_agent_checkpoint(agent, ckpt_paths[0])

    dataset = CacheOnlyDataset(
        cache_path=cfg.cache_path,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        log_names=scene_filter.log_names,
        is_training=False,
    )
    dataloader = DataLoader(dataset, **cfg.dataloader.params, shuffle=False)

    tokens_to_evaluate = list(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
    logger.info(f"Prepared shared dataloader for {len(tokens_to_evaluate)} scenarios and {len(ckpt_paths)} checkpoints.")

    lightning_module = AgentLightningModule(agent=agent)
    trainer = pl.Trainer(**cfg.trainer.params, callbacks=agent.get_training_callbacks(), logger=False)

    for ckpt_path, prediction_pkl_path in zip(ckpt_paths, prediction_pkl_paths):
        cfg.agent.checkpoint_path = str(ckpt_path)
        _load_agent_checkpoint(agent, ckpt_path)
        agent.eval()
        _reset_predict_seed(cfg)

        predictions = trainer.predict(lightning_module, dataloader, return_predictions=True)

        if dist.is_available() and dist.is_initialized():
            dist.barrier()
            all_predictions = [None for _ in range(dist.get_world_size())]
            dist.all_gather_object(all_predictions, predictions)
        else:
            all_predictions = [predictions]

        if _rank() == 0:
            _save_predictions(_merge_predictions(all_predictions), prediction_pkl_path)

        if dist.is_available() and dist.is_initialized():
            dist.barrier()


if __name__ == "__main__":
    main()