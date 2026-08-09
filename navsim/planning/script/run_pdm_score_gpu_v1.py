# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import os
import pickle
import traceback
import uuid
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import hydra
import numpy as np
import pandas as pd
from dataclasses import asdict
import pytorch_lightning as pl
import torch.distributed as dist
from hydra.utils import instantiate
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.geometry.convert import relative_to_absolute_poses
from nuplan.planning.script.builders.logging_builder import build_logger
from nuplan.planning.utils.multithreading.worker_utils import worker_map
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import PDMResults, SensorConfig
from navsim.common.dataloader import MetricCacheLoader, SceneFilter, SceneLoader
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.script.builders.worker_pool_builder import build_worker
# from navsim.planning.script.run_pdm_score import create_scene_aggregators, calculate_individual_mapping_scores, compute_final_scores
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.training.agent_lightning_module import AgentLightningModule
from navsim.planning.training.dataset import CacheOnlyDataset


logger = logging.getLogger(__name__)

CONFIG_PATH = "config/pdm_scoring"
CONFIG_NAME = "default_run_pdm_score"


def _get_pipeline_mode(cfg: DictConfig) -> str:
    mode = str(cfg.get("pipeline_mode", "full"))
    if mode not in {"full", "predict_only", "score_only"}:
        raise ValueError(f"Unsupported pipeline_mode={mode!r}. Expected full, predict_only, or score_only.")
    return mode


def _get_prediction_pkl_path(cfg: DictConfig) -> Path:
    path = cfg.get("prediction_pkl_path", None)
    if path is None:
        path = os.path.join(
            os.path.dirname(cfg.output_dir),
            cfg.agent.checkpoint_path.split('/')[-1].split('.ckpt')[-2] + '.pkl',
        )
    return Path(path)


def _merge_predictions(predictions: List[Any]) -> Dict[str, Any]:
    merged_predictions: Dict[str, Any] = {}
    for proc_prediction in predictions:
        if proc_prediction is None:
            continue
        for prediction in proc_prediction:
            merged_predictions.update(prediction)
    return merged_predictions


def _chunk_tokens(tokens: List[str]) -> List[List[str]]:
    tokens_per_chunk = int(os.environ.get("PDM_SCORE_TOKENS_PER_CHUNK", "0"))
    if tokens_per_chunk <= 0:
        return [tokens]
    return [tokens[idx: idx + tokens_per_chunk] for idx in range(0, len(tokens), tokens_per_chunk)]


def _build_score_data_points(cfg: DictConfig, scene_loader: SceneLoader, model_trajectory: Dict[str, Any]) -> List[Dict[str, Any]]:
    data_points: List[Dict[str, Any]] = []
    for log_file, tokens_list in scene_loader.get_tokens_list_per_log().items():
        for token_chunk in _chunk_tokens(tokens_list):
            data_points.append(
                {
                    "cfg": cfg,
                    "log_file": log_file,
                    "tokens": token_chunk,
                    "model_trajectory": model_trajectory,
                }
            )
    return data_points


def _run_prediction(cfg: DictConfig, agent: AbstractAgent, dataloader: DataLoader) -> Dict[str, Any]:
    trainer = pl.Trainer(**cfg.trainer.params, callbacks=agent.get_training_callbacks(), logger=False)
    predictions = trainer.predict(
        AgentLightningModule(agent=agent),
        dataloader,
        return_predictions=True,
    )

    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        all_predictions = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(all_predictions, predictions)
        if dist.get_rank() != 0:
            return {}
    else:
        all_predictions = [predictions]

    return _merge_predictions(all_predictions)


def _save_predictions(predictions: Dict[str, Any], prediction_pkl_path: Path) -> None:
    prediction_pkl_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = prediction_pkl_path.with_suffix(prediction_pkl_path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        pickle.dump(predictions, f)
    os.replace(tmp_path, prediction_pkl_path)
    print(f'Subscore/Trajectories saved to {prediction_pkl_path}')


def _load_predictions(prediction_pkl_path: Path) -> Dict[str, Any]:
    with prediction_pkl_path.open("rb") as f:
        return pickle.load(f)


def _score_predictions(cfg: DictConfig, scene_loader: SceneLoader, model_trajectory: Dict[str, Any]) -> Path:
    data_points = _build_score_data_points(cfg, scene_loader, model_trajectory)

    worker = build_worker(cfg)
    score_rows: List[pd.DataFrame] = worker_map(worker, run_pdm_score, data_points)

    pdm_score_df = pd.DataFrame(score_rows)
    num_sucessful_scenarios = pdm_score_df["valid"].sum()
    num_failed_scenarios = len(pdm_score_df) - num_sucessful_scenarios
    average_row = pdm_score_df.drop(columns=["token", "valid"]).mean(skipna=True)
    average_row["token"] = "average"
    average_row["valid"] = pdm_score_df["valid"].all()
    pdm_score_df.loc[len(pdm_score_df)] = average_row

    save_path = Path(cfg.output_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")
    result_csv = save_path / f"{timestamp}.csv"
    pdm_score_df.to_csv(result_csv)

    logger.info(
        f"""
        Finished running evaluation.
            Number of successful scenarios: {num_sucessful_scenarios}.
            Number of failed scenarios: {num_failed_scenarios}.
            Final pdm score of valid results: {pdm_score_df["score"].mean()}.
            Results are stored in: {result_csv}.
        """
    )
    return result_csv


def run_pdm_score(args: List[Dict[str, Union[List[str], DictConfig]]]) -> List[pd.DataFrame]:
    """
    Helper function to run PDMS evaluation in.
    :param args: input arguments
    """
    node_id = int(os.environ.get("NODE_RANK", 0))
    thread_id = str(uuid.uuid4())
    logger.info(f"Starting worker in thread_id={thread_id}, node_id={node_id}")

    log_names = [a["log_file"] for a in args]
    tokens = [t for a in args for t in a["tokens"]]
    cfg: DictConfig = args[0]["cfg"]
    model_trajectory = args[0]['model_trajectory']

    simulator: PDMSimulator = instantiate(cfg.simulator)
    scorer: PDMScorer = instantiate(cfg.scorer)
    assert (
            simulator.proposal_sampling == scorer.proposal_sampling
    ), "Simulator and scorer proposal sampling has to be identical"
    # agent: AbstractAgent = instantiate(cfg.agent)
    # agent.initialize()

    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
    scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    scene_filter.log_names = log_names
    scene_filter.tokens = tokens
    scene_loader = SceneLoader(
        sensor_blobs_path=Path(cfg.sensor_blobs_path),
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
        sensor_config=None,
    )

    tokens_to_evaluate = list(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
    pdm_results: List[pd.DataFrame] = []
    for idx, (token) in enumerate(tokens_to_evaluate):
        logger.info(
            f"Processing scenario {idx + 1} / {len(tokens_to_evaluate)} in thread_id={thread_id}, node_id={node_id}"
        )
        score_row: Dict[str, Any] = {"token": token, "valid": True}
        try:
            metric_cache = metric_cache_loader.get_from_token(token)
            trajectory = model_trajectory[token]['trajectory']
            pdm_result = pdm_score(
                metric_cache=metric_cache,
                model_trajectory=trajectory,
                future_sampling=simulator.proposal_sampling,
                simulator=simulator,
                scorer=scorer,
            )
            score_row.update(asdict(pdm_result))
        except Exception as e:
            logger.warning(f"----------- Agent failed for token {token}:")
            traceback.print_exc()
            score_row["valid"] = False

        pdm_results.append(score_row)

    return pdm_results


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main entrypoint for running PDMS evaluation.
    :param cfg: omegaconf dictionary
    """
    build_logger(cfg)

    pipeline_mode = _get_pipeline_mode(cfg)
    prediction_pkl_path = _get_prediction_pkl_path(cfg)

    if pipeline_mode != "score_only":
        agent: AbstractAgent = instantiate(cfg.agent)
        agent.initialize()
    else:
        agent = None

    # Extract scenes based on scene-loader to know which tokens to distribute across workers
    scene_filter = instantiate(cfg.train_test_split.scene_filter)

    scene_loader = SceneLoader(
        sensor_blobs_path=None,
        data_path=Path(cfg.navsim_log_path),
        scene_filter=instantiate(cfg.train_test_split.scene_filter),
        sensor_config=SensorConfig.build_no_sensors(),
    )
    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))

    dataloader = None
    if pipeline_mode != "score_only":
        dataset = CacheOnlyDataset(
            cache_path=cfg.cache_path,
            feature_builders=agent.get_feature_builders(),
            target_builders=agent.get_target_builders(),
            log_names=scene_filter.log_names,
            is_training=False,
        )
        dataloader = DataLoader(dataset, **cfg.dataloader.params, shuffle=False)
    
    tokens_to_evaluate = list(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
    num_missing_metric_cache_tokens = len(set(scene_loader.tokens) - set(metric_cache_loader.tokens))
    num_unused_metric_cache_tokens = len(set(metric_cache_loader.tokens) - set(scene_loader.tokens))
    if num_missing_metric_cache_tokens > 0:
        logger.warning(f"Missing metric cache for {num_missing_metric_cache_tokens} tokens. Skipping these tokens.")
    if num_unused_metric_cache_tokens > 0:
        logger.warning(f"Unused metric cache for {num_unused_metric_cache_tokens} tokens. Skipping these tokens.")
    logger.info(f"Starting pdm scoring of {len(tokens_to_evaluate)} scenarios...")

    if pipeline_mode == "score_only":
        merged_predictions = _load_predictions(prediction_pkl_path)
    else:
        merged_predictions = _run_prediction(cfg, agent, dataloader)
        if not merged_predictions:
            return None
        _save_predictions(merged_predictions, prediction_pkl_path)
        if pipeline_mode == "predict_only":
            return None

    _score_predictions(cfg, scene_loader, merged_predictions)


if __name__ == "__main__":
    main()
