# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Precision regression for the GLM Loop MoE tensor-parallel reduction."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from xllm.python import distributed


@pytest.mark.parametrize("has_local_route", [True, False])
def test_moe_rounds_after_tp_reduction(monkeypatch: pytest.MonkeyPatch, has_local_route: bool) -> None:
    if "torch_npu" not in sys.modules:
        monkeypatch.setitem(sys.modules, "torch_npu", ModuleType("torch_npu"))

    from xllm.python.models import glm_loop

    cfg = {"n_routed_experts": 2, "num_experts_per_tok": 1, "routed_scaling_factor": 1.0}
    moe = glm_loop._MoE(cfg, torch.device("cpu"), rank=0, size=2)
    moe.gate = torch.zeros((2, 1))
    moe.correction = torch.tensor([1.0, 0.0] if has_local_route else [0.0, 1.0])
    moe.shared = torch.nn.Identity()
    moe.shared.forward = lambda x: torch.ones_like(x)
    hidden = torch.zeros((1, 1), dtype=torch.bfloat16)

    kernel_outputs = iter((torch.ones((1, 2), dtype=hidden.dtype), torch.full_like(hidden, 2**-8)))
    monkeypatch.setattr(glm_loop, "_grouped_mm", lambda *args: next(kernel_outputs))

    def tp_all_reduce(value: torch.Tensor) -> None:
        if value is not attention_output:
            assert value.dtype == torch.float32
            # Rank 0 plus its peer contribute one BF16 ULP above 1.0.
            value.add_(2**-8 if has_local_route else 2**-7)

    attention_output = torch.zeros_like(hidden)
    monkeypatch.setattr(distributed, "tp_all_reduce", tp_all_reduce)
    layer = SimpleNamespace(
        size=2,
        shared_ep_across_tp_groups=False,
        ordered_ffn_reduce=False,
        attn=lambda *args: (attention_output, None),
        input_norm=torch.nn.Identity(),
        mlp=moe,
        post_norm=torch.nn.Identity(),
    )
    result, _ = glm_loop._DecoderLayer.forward(layer, hidden, None, None, None, None, None, [], None)
    torch.testing.assert_close(result, torch.full_like(hidden, 1 + 2**-7), rtol=0, atol=0)


def test_ffn_partial_sum_follows_tp_rank_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch_npu", sys.modules.get("torch_npu", ModuleType("torch_npu")))
    from xllm.python.models.glm_loop import _tp_sum_in_rank_order

    partial = torch.tensor([[1e10, 1.0]], dtype=torch.bfloat16)
    gathered = torch.cat((partial.float(), -partial.float(), torch.tensor([[1.0, 2.0]])))

    def tp_all_gather(value: torch.Tensor, dim: int, world_size: int) -> torch.Tensor:
        assert dim == 0 and world_size == 3
        torch.testing.assert_close(value, partial.float())
        return gathered

    monkeypatch.setattr(distributed, "tp_all_gather", tp_all_gather)
    torch.testing.assert_close(_tp_sum_in_rank_order(partial, 3), torch.tensor([[1.0, 2.0]]))


def test_cross_dp_ep_shards_experts_by_ep_and_tokens_by_tp(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch_npu", sys.modules.get("torch_npu", ModuleType("torch_npu")))
    from xllm.python.models import glm_loop

    cfg = {
        "n_routed_experts": 256,
        "num_experts_per_tok": 8,
        "routed_scaling_factor": 1.0,
        "ep_size": 16,
        "ep_rank": 11,
        "cross_dp_ep": True,
    }
    moe = glm_loop._MoE(cfg, torch.device("cpu"), rank=3, size=8)
    assert (moe.local, moe.start) == (16, 176)
    assert (moe.owner_count, moe.token_owner_rank) == (8, 3)


@pytest.mark.parametrize("dummy", [False, True])
def test_cross_dp_ep_aligns_dispatch_shapes_for_uneven_replicas(monkeypatch: pytest.MonkeyPatch, dummy: bool) -> None:
    monkeypatch.setitem(sys.modules, "torch_npu", sys.modules.get("torch_npu", ModuleType("torch_npu")))
    from xllm.python.models import glm_loop

    moe = glm_loop._MoE(
        {
            "n_routed_experts": 4,
            "num_experts_per_tok": 1,
            "routed_scaling_factor": 1.0,
            "ep_size": 4,
            "ep_rank": 2,
            "cross_dp_ep": True,
        },
        torch.device("cpu"),
        rank=0,
        size=2,
    )
    metadata = SimpleNamespace(is_dummy=dummy, dp_execution_token_counts=(3, 9))
    monkeypatch.setattr(glm_loop, "get_forward_context", lambda: SimpleNamespace(metadata=metadata))
    rows = 0 if dummy else 3
    hidden = torch.ones(rows, 2, dtype=torch.bfloat16)

    def dispatch(value: torch.Tensor, routing: object, active_rows: int | None) -> torch.Tensor:
        assert value.shape == (9, 2)
        assert active_rows == rows
        torch.testing.assert_close(value[:rows], hidden)
        torch.testing.assert_close(value[rows:], torch.zeros(9 - rows, 2, dtype=value.dtype))
        return value.float()

    monkeypatch.setattr(moe, "_dispatch_experts", dispatch)
    torch.testing.assert_close(moe._forward_ep(hidden, None), hidden.float())


def test_cross_dp_graph_dispatch_mask_tracks_live_and_idle_slots(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch_npu", sys.modules.get("torch_npu", ModuleType("torch_npu")))
    from xllm.python.models import glm_loop

    moe = glm_loop._MoE(
        {
            "n_routed_experts": 4,
            "num_experts_per_tok": 1,
            "routed_scaling_factor": 1.0,
            "ep_size": 4,
            "ep_rank": 2,
            "cross_dp_ep": True,
        },
        torch.device("cpu"),
        rank=0,
        size=2,
    )
    metadata = SimpleNamespace(dsa_graph_mode=True, slot_mapping=torch.tensor([128, 129, -1, 0]))
    monkeypatch.setattr(glm_loop, "get_forward_context", lambda: SimpleNamespace(metadata=metadata))
    monkeypatch.setattr(glm_loop, "in_acl_graph", lambda: True)
    monkeypatch.setattr(distributed, "moe_ep_comm_name", lambda device: "ep4", raising=False)
    masks = []

    def dispatch(**kwargs: object) -> tuple:
        masks.append(kwargs["x_active_mask"].clone())
        return torch.zeros(2, 2), None, None, torch.tensor([1]), None, None, None

    monkeypatch.setattr(glm_loop.torch_npu, "npu_moe_distribute_dispatch_v2", dispatch, raising=False)
    monkeypatch.setattr(
        glm_loop.torch_npu, "npu_moe_distribute_combine_v2", lambda **kwargs: torch.zeros(2, 2), raising=False
    )

    def experts(value: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
        assert value.shape == (2, 2)
        torch.testing.assert_close(groups, torch.tensor([2]))
        return value

    monkeypatch.setattr(moe, "_experts_forward", experts)
    hidden = torch.zeros(4, 2, dtype=torch.bfloat16)
    routing = (torch.zeros(4, 1, dtype=torch.long), torch.ones(4, 1))
    moe._dispatch_experts(hidden, routing)
    metadata.slot_mapping.zero_()
    moe._dispatch_experts(hidden, routing)
    torch.testing.assert_close(masks[0], torch.tensor([True, False]))
    torch.testing.assert_close(masks[1], torch.tensor([False, False]))


@pytest.mark.parametrize("tp,dp,quantized", [(8, 2, True), (16, 1, True), (8, 1, False)])
def test_serving_defaults_follow_weights_and_topology_without_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tp: int, dp: int, quantized: bool
) -> None:
    import json

    monkeypatch.setitem(sys.modules, "torch_npu", sys.modules.get("torch_npu", ModuleType("torch_npu")))
    from xllm.python.models import glm_loop

    if torch._C._get_privateuse1_backend_name() == "privateuseone":
        torch.utils.rename_privateuse1_backend("npu")
    for name in (
        "DETERMINISTIC",
        "REF_TP8",
        "FUSED_SWIGLU",
        "NATIVE_DECODE",
        "PAGED_SFA",
        "DRAFT_GRAPH",
        "MTP_PRELAUNCH",
        "MTP_TOPK_REUSE",
    ):
        monkeypatch.delenv("XLLM_GLM_LOOP_" + name, raising=False)
    monkeypatch.setattr(glm_loop, "current_platform", SimpleNamespace(get_ascend_soc_generation=lambda: "a5"))
    deterministic = []
    groups = []
    monkeypatch.setattr(torch, "use_deterministic_algorithms", deterministic.append)
    monkeypatch.setattr(distributed, "init_group", lambda *args: groups.append(args), raising=False)
    monkeypatch.setattr(torch.ops.xllm_ops, "sparse_flash_attention_lse", object(), raising=False)
    config = {
        "hidden_size": 1024,
        "vocab_size": 1024,
        "num_attention_heads": 16,
        "n_routed_experts": 32,
        "intermediate_size": 1024,
        "moe_intermediate_size": 1024,
        "kv_lora_rank": 128,
        "n_group": 1,
        "topk_group": 1,
        "norm_topk_prob": True,
        "rope_interleave": True,
        "indexer_rope_interleave": True,
        "rope_parameters": {"rope_type": "default"},
    }
    root = {"text_config": config}
    if quantized:
        root["quantization_config"] = {
            "quant_method": "mxfp8",
            "fmt": "e4m3",
            "scale_fmt": "ue8m0",
            "weight_block_size": [1, 32],
        }
    (tmp_path / "config.json").write_text(json.dumps(root))
    if not quantized:
        with pytest.raises(ValueError, match="requires MXFP8"):
            glm_loop._loop_config(
                {
                    "tp_size": tp,
                    "tp_rank": 0,
                    "ep_size": 8,
                    "ep_rank": 0,
                    "dp_size": dp,
                    "device": "npu:0",
                    "model_path": str(tmp_path),
                }
            )
        return
    cfg, _, _, _ = glm_loop._loop_config(
        {
            "tp_size": tp,
            "tp_rank": 0,
            "ep_size": 16 if quantized else 8,
            "ep_rank": 0,
            "dp_size": dp,
            "device": "npu:0",
            "model_path": str(tmp_path),
            "enable_graph": quantized,
            "enable_schedule_overlap": True,
            "python_rendezvous_host": "localhost",
            "python_rendezvous_port": 12345,
        }
    )
    assert deterministic == [True]
    assert cfg["reference_tp8"] == (tp == 16)
    assert len(groups) == (2 if tp == 16 else 0)
    assert cfg["cross_dp_ep"] == (dp == 2)
    assert cfg["first_draft_prelaunch"] == (dp == 1 and quantized)
    assert cfg["draft_graph"] == quantized
    assert not cfg["fp8_kv"]
    assert cfg["fused_swiglu"] == cfg["shared_mx_prolog"] == quantized
    assert all(
        cfg[key]
        for key in (
            "native_topk",
            "native_decode",
            "o_proj_ceil",
            "fused_residual_norm",
            "shared_expert_overlap",
            "owner_routing",
            "paged_sfa",
        )
    )


def test_paired_ep_batches_large_draft_prefill(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python.models import glm_loop

    monkeypatch.setenv("HCCL_BUFFSIZE", "512")
    moe = glm_loop._MoE(
        {
            "n_routed_experts": 256,
            "num_experts_per_tok": 8,
            "routed_scaling_factor": 1.0,
            "ep_size": 8,
            "ep_rank": 4,
            "prefill_cp": True,
            "local_tp_size": 4,
        },
        torch.device("cpu"),
        rank=0,
        size=4,
    )
    rows = torch.arange(4096).view(-1, 1)
    hidden = rows.expand(-1, 6144)
    batches = []

    def dispatch(value, routing, active_rows=None, *, owner_lane=None):
        ids, scales = routing
        assert owner_lane == 1
        assert active_rows is None
        torch.testing.assert_close(value[:, :1], ids)
        torch.testing.assert_close(ids, scales)
        batches.append(value.shape[0])
        return value[:, :1]

    monkeypatch.setattr(moe, "_dispatch_experts", dispatch)
    torch.testing.assert_close(moe._forward_ep(hidden, (rows, rows), owner_lane=1), rows)
    assert len(batches) > 1
    assert all(0 < n <= 8 * 71 for n in batches)
    assert all(n % 8 == 0 for n in batches[:-1])
