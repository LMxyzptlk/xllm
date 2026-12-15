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

"""Numerical regression tests for GLM Loop's short prefill and cache paths."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize(
    ("weight_dtype", "graph", "use_bf16"),
    [(torch.float8_e4m3fn, False, True), (torch.float8_e4m3fn, True, False), (torch.bfloat16, False, False)],
)
def test_attention_projection_preserves_non_mxfp8_and_graph_kernels(
    monkeypatch: pytest.MonkeyPatch, weight_dtype: torch.dtype, graph: bool, use_bf16: bool
) -> None:
    monkeypatch.setitem(sys.modules, "torch_npu", sys.modules.get("torch_npu", ModuleType("torch_npu")))
    from xllm.python.models import glm_loop

    monkeypatch.setattr(glm_loop, "in_acl_graph", lambda: graph)
    layer = glm_loop._MxLinear(torch.device("cpu"))
    layer.weight = torch.ones(64, 2, dtype=torch.float32).to(weight_dtype)
    if weight_dtype == torch.float8_e4m3fn:
        layer.scale = torch.full((1, 2, 2), 127, dtype=torch.uint8)
    fallback = torch.zeros(1, 2, dtype=torch.bfloat16)
    monkeypatch.setattr(layer, "forward", lambda x: fallback)
    x = torch.ones(1, 64, dtype=torch.bfloat16)
    expected = torch.full_like(fallback, 64) if use_bf16 else fallback
    torch.testing.assert_close(glm_loop._attention_linear(layer, x), expected)


def test_expanded_prefill_masks_future_and_keeps_query_heads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch_npu", sys.modules.get("torch_npu", ModuleType("torch_npu")))
    from xllm.python.models.glm_loop import _attend_expanded

    query = torch.zeros(2, 2, 2, dtype=torch.bfloat16)
    keys = torch.tensor([[[1, 1], [5, 1], [12, 1]]], dtype=query.dtype)
    uk = torch.ones(2, 1, 1, dtype=query.dtype)
    uv = torch.tensor([[[1]], [[2]]], dtype=query.dtype)
    valid = torch.tensor([[True, True, False], [True, True, True]])
    expected = torch.tensor([[[3], [6]], [[6], [12]]], dtype=query.dtype)
    torch.testing.assert_close(_attend_expanded(query, keys, valid, uk, uv, 1.0), expected, atol=0, rtol=0)


def test_decode_merge_weights_banks_by_softmax_denominators(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch_npu", sys.modules.get("torch_npu", ModuleType("torch_npu")))
    from xllm.python.models.glm_loop import _merge_banks

    prefix = torch.tensor([[[2.0, 4.0]]], dtype=torch.bfloat16)
    window = torch.tensor([[[6.0, 12.0]]], dtype=prefix.dtype)
    prefix_lse = torch.tensor([[[3.0]]]).log()
    window_lse = torch.zeros_like(prefix_lse)
    expected = torch.tensor([[[3.0, 6.0]]], dtype=prefix.dtype)
    torch.testing.assert_close(_merge_banks(prefix, prefix_lse, window, window_lse), expected, atol=0, rtol=0)


def test_ordered_topk_selects_earliest_ties_and_preserves_causality(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch_npu", sys.modules.get("torch_npu", ModuleType("torch_npu")))
    from xllm.python.models.glm_loop import _ordered_topk

    scores = torch.tensor([[0.0, 2.0, 2.0, 3.0, 4.0]]).expand(4, -1)
    causal_ends = torch.tensor([0, 1, 4, 5])
    expected = torch.tensor([[-1, -1], [0, -1], [1, 3], [3, 4]])
    torch.testing.assert_close(_ordered_topk(scores, causal_ends, 2), expected)
    torch.testing.assert_close(_ordered_topk(scores[:2], causal_ends[:2], 8)[1], torch.tensor([0, -1, -1, -1, -1]))


def test_dual_bank_merge_ignores_empty_bank_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch_npu", sys.modules.get("torch_npu", ModuleType("torch_npu")))
    from xllm.python.models.glm_loop import _merge_banks

    prefix = torch.tensor([[[float("nan")]], [[4.0]], [[float("nan")]]], dtype=torch.bfloat16)
    window = torch.tensor([[[2.0]], [[float("nan")]], [[float("nan")]]], dtype=prefix.dtype)
    prefix_lse = torch.tensor([[[-torch.inf]], [[0.0]], [[-torch.inf]]])
    window_lse = torch.tensor([[[0.0]], [[-torch.inf]], [[-torch.inf]]])
    torch.testing.assert_close(
        _merge_banks(prefix, prefix_lse, window, window_lse),
        torch.tensor([2.0, 4.0, 0.0], dtype=prefix.dtype).view_as(prefix),
    )


def test_graph_indexer_uses_each_verify_rows_kv_length(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch_npu", sys.modules.get("torch_npu", ModuleType("torch_npu")))
    from xllm.python.models import glm_loop

    page_size, topk, window = 128, 2048, 128
    lengths = torch.arange(topk - 1, topk + 3, dtype=torch.int32)
    table = torch.arange(17, 0, -1, dtype=torch.int32).repeat(4, 1)
    metadata = SimpleNamespace(
        block_table=table,
        kv_seq_lens=lengths,
        kv_seq_lens_host_values=lengths.tolist(),
        is_dummy=False,
        is_mixed=False,
        is_prefill=False,
        is_chunked_prefill=False,
    )
    model = SimpleNamespace(index_topk=topk, graph_native_topk=True)
    inputs = SimpleNamespace(metadata=metadata, input_ids=torch.zeros(4))
    assert glm_loop._GlmLoopModel.can_execute_graph(model, inputs)
    model.graph_native_topk = False
    assert not glm_loop._GlmLoopModel.can_execute_graph(model, inputs)
    monkeypatch.setattr(glm_loop, "in_acl_graph", lambda: True)
    monkeypatch.setattr(glm_loop, "get_forward_context", lambda: SimpleNamespace(metadata=metadata))
    requests = glm_loop._graph_decode_rows(metadata, page_size, window)
    positions = torch.arange(topk)
    ranked = lengths[:, None] - 1 - positions

    def select_native(q, cache, weights, query_ends, kv_lengths, block_table):
        torch.testing.assert_close(query_ends, torch.arange(1, 5, dtype=torch.int32))
        assert kv_lengths is lengths and block_table is table
        return ranked

    cfg = {"index_n_heads": 1, "index_head_dim": 2, "index_topk": topk, "hidden_size": 2, "native_topk": True}
    indexer = glm_loop._Indexer(cfg, torch.device("cpu"), 2)
    indexer.key = indexer.query = torch.nn.Identity()
    monkeypatch.setattr(indexer, "_select_native", select_native)
    x = torch.zeros(4, 2, dtype=torch.bfloat16)
    cos = torch.ones(4, 1, 1, dtype=x.dtype)
    sin = torch.zeros_like(cos)
    cache = torch.zeros(18, page_size, 2, dtype=x.dtype)
    selected = torch.cat(indexer(x, x, cos, sin, cache, torch.arange(4), requests))
    torch.testing.assert_close(selected[:2], positions.expand(2, -1))
    torch.testing.assert_close(selected[2:], ranked[2:])

    for row, request in enumerate(requests):
        length = int(lengths[row])
        swa = torch.arange(length - window, length)
        torch.testing.assert_close(request.window_indices[0], swa)
        for logical in (selected[row], swa):
            slots = glm_loop._paged_slots(request.block_table, request.causal_ends, logical[None, :], page_size)
            live = logical.clamp_max(length - 1)
            expected_slots = table[row][live // page_size] * page_size + live % page_size
            torch.testing.assert_close(slots[0], expected_slots)


@pytest.mark.parametrize("graph_dummy", [False, True])
def test_pd_signals_each_logical_cache_bank_in_order(monkeypatch: pytest.MonkeyPatch, graph_dummy: bool) -> None:
    monkeypatch.setitem(sys.modules, "torch_npu", sys.modules.get("torch_npu", ModuleType("torch_npu")))
    from xllm.python.models import glm_loop

    layout = glm_loop._Layout(prelude=26, loop=28, cycles=2, coda=24, window=128)
    caches = [SimpleNamespace(key=torch.empty(1, 128, 1)) for _ in range(106)]
    metadata = SimpleNamespace(is_dummy=graph_dummy, dsa_graph_mode=graph_dummy)
    monkeypatch.setattr(
        glm_loop,
        "get_forward_context",
        lambda: SimpleNamespace(layer_caches=caches, metadata=metadata, cp_context=None),
    )
    monkeypatch.setattr(glm_loop, "_decode_requests", lambda *args, **kwargs: ([], torch.empty(0, dtype=torch.long)))
    events = []
    monkeypatch.setattr(glm_loop, "wait_for_layer_load", lambda slot: events.append(("wait", slot)))
    monkeypatch.setattr(glm_loop, "record_layer_event", lambda slot: events.append(("ready", slot)))

    def layer(value, cos, sin, slots, cache, source, requests, indices, pcp, sharded_kv):
        assert pcp is None and sharded_kv is None
        slot = next(i for i, bank in enumerate(caches) if bank is cache)
        if layout.loop_end <= slot < layout.loop_end + layout.loop:
            assert source is caches[slot - layout.loop]
        else:
            assert source is None
        events.append(("write", slot))
        return value, indices

    model = SimpleNamespace(
        replica_local_dp=False,
        cross_dp_ep=graph_dummy,
        layout=layout,
        kv_split_size=1,
        layers=[layer] * 78,
        embed_tokens=lambda ids: torch.ones(ids.numel(), 2),
        gates=[lambda x: torch.zeros_like(x[:, :1])] * 2,
        inv_freq=torch.ones(1),
        _rotary_positions=lambda positions: positions.reshape(-1, 1),
        norm=torch.nn.Identity(),
    )
    glm_loop._GlmLoopModel.forward(model, torch.tensor([0]), torch.tensor([0]))
    assert events == [(phase, slot) for slot in range(106) for phase in ("wait", "write", "ready")]


def test_mrope_selects_the_configured_axis_and_keeps_text_positions() -> None:
    from xllm.python.models.glm_loop import _GlmLoopModel, _mrope_axes

    model = _GlmLoopModel.__new__(_GlmLoopModel)
    torch.nn.Module.__init__(model)
    model.register_buffer("mrope_axes", torch.tensor(_mrope_axes([2, 3, 3], 16)))
    positions = torch.tensor([[1, 2], [11, 12], [21, 22]])
    expected = torch.tensor([[1, 11, 21, 1, 11, 21, 11, 21], [2, 12, 22, 2, 12, 22, 12, 22]])
    torch.testing.assert_close(model._rotary_positions(positions), expected)

    text_positions = torch.arange(4)
    text_axes = model._rotary_positions(text_positions.expand(3, -1))
    torch.testing.assert_close(text_axes, model._rotary_positions(text_positions).expand_as(text_axes))


@pytest.mark.parametrize("is_draft,reuse_topk", [(False, False), (True, False), (True, True)])
def test_idle_dp_replica_skips_model_and_cache_access(
    monkeypatch: pytest.MonkeyPatch, is_draft: bool, reuse_topk: bool
) -> None:
    monkeypatch.setitem(sys.modules, "torch_npu", sys.modules.get("torch_npu", ModuleType("torch_npu")))
    from xllm.python.models import glm_loop

    # An idle replica has no KV banks or model layers to execute.
    monkeypatch.setattr(
        glm_loop, "get_forward_context", lambda: SimpleNamespace(metadata=SimpleNamespace(is_dummy=True))
    )
    model = SimpleNamespace(
        replica_local_dp=True,
        norm=SimpleNamespace(weight=torch.ones(4, dtype=torch.bfloat16)),
        supports_mtp_topk_reuse=reuse_topk,
        index_topk=8,
    )
    model_class = glm_loop._GlmLoopMtpModel if is_draft else glm_loop._GlmLoopModel
    result = model_class.forward(model, torch.tensor([1, 2]), torch.tensor([0, 1]))
    hidden = result.hidden_states if reuse_topk else result
    torch.testing.assert_close(hidden, torch.zeros(2, 4, dtype=torch.bfloat16))
    if reuse_topk:
        torch.testing.assert_close(result.mtp_topk_indices, torch.arange(8).expand(2, -1))


@pytest.mark.parametrize("rank, expected", [(0, [(0, 2, 12), (2, 3, 17)]), (1, [(0, 2, 14), (2, 4, 16)])])
def test_pcp_request_rows_keep_absolute_prefix(rank: int, expected: list[tuple[int, int, int]]) -> None:
    from xllm.python.models.glm_loop import _pcp_request_rows, _RequestRows

    prefix = 10
    length = 7
    ends = torch.arange(prefix + 1, prefix + length + 1)
    window = ends[:, None] - 2 + torch.arange(2)
    request = _RequestRows(
        0, length, torch.arange(prefix + length), ends, window, torch.zeros((1, 1), dtype=torch.int32), True
    )
    plan = SimpleNamespace(cp_size=2, cp_rank=rank)
    segments = _pcp_request_rows([request], plan)
    assert [(rows.start, rows.stop, rows.slots.numel()) for rows in segments] == expected
    for rows, (start, stop, end) in zip(segments, expected, strict=True):
        torch.testing.assert_close(rows.causal_ends, torch.arange(end - (stop - start) + 1, end + 1))
        torch.testing.assert_close(rows.window_indices, rows.causal_ends[:, None] - 2 + torch.arange(2))


@pytest.mark.parametrize("ep_size, cp_size", [(16, 1), (16, 2), (8, 2)])
def test_reference_ep16_ffn_reduces_on_every_primary_tp_rank(
    monkeypatch: pytest.MonkeyPatch, ep_size: int, cp_size: int
) -> None:
    from xllm.python.models import glm_loop

    class Attention(torch.nn.Module):
        def forward(self, x, *_):
            return x, None

    class MoE(torch.nn.Module):
        def __init__(self, *_):
            super().__init__()

        def forward(self, x):
            return x.float()

    reductions = []
    monkeypatch.setattr(glm_loop, "_Mla", lambda *_: Attention())
    monkeypatch.setattr(glm_loop, "_MoE", MoE)
    monkeypatch.setattr(glm_loop.distributed, "all_reduce_", lambda _, group: reductions.append(group))
    monkeypatch.setattr(glm_loop.distributed, "broadcast_", lambda *_: None)
    monkeypatch.setattr(glm_loop.distributed, "all_gather", lambda x, *_: torch.cat((x, x)), raising=False)

    tp_size = ep_size // cp_size
    local_tp_size = ep_size // 2
    tp_group = "tp" if cp_size == 2 else "glm_loop_local_tp"
    x = torch.ones(1, 4, dtype=torch.bfloat16)
    for ep_rank in range(ep_size):
        config = {
            "reference_tp8": cp_size == 1,
            "local_tp_size": local_tp_size,
            "prefill_cp": cp_size == 2,
            "ep_rank": ep_rank,
            "ep_size": ep_size,
            "local_tp_group": tp_group,
            "rms_norm_eps": 1e-5,
            "hidden_size": 4,
            "mlp_layer_types": ["sparse"],
        }
        layer = glm_loop._DecoderLayer(config, 0, torch.device("cpu"), ep_rank % tp_size, tp_size)
        reductions.clear()
        layer(x, None, None, None, None, None, [], None)
        assert reductions == [tp_group] * (2 if ep_rank < local_tp_size else 1), ep_rank


def test_paired_tp_keeps_rank_local_bf16_reduce_order(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python.models import glm_loop

    groups = []

    def gather(x: torch.Tensor, dim: int, world_size: int, group_name: str) -> torch.Tensor:
        groups.append((group_name, world_size))
        if group_name == "cp":
            return torch.cat((x, x.new_full(x.shape, 2**-9)), dim=dim)
        return torch.cat((x, x.new_tensor([[-1], [0]])), dim=dim)

    monkeypatch.setattr(glm_loop.distributed, "all_gather", gather, raising=False)
    partials = glm_loop._gather_paired_tp(torch.ones(1, 1, dtype=torch.bfloat16), 0, 2)
    assert groups == [("cp", 2), ("tp", 2)]
    assert glm_loop._sum_from_local_rank(partials, 0).item() == 0
    assert glm_loop._sum_from_local_rank(partials, 2).item() == 2**-9


def test_sharded_prefill_accepts_attention_projection_rows() -> None:
    from xllm.python.models import glm_loop

    x = torch.ones((2, 4), dtype=torch.bfloat16)
    slots = torch.arange(x.shape[0])
    pcp = SimpleNamespace()
    layer = SimpleNamespace(
        size=1,
        projection_parts=2,
        shared_ep_across_tp_groups=False,
        input_norm=torch.nn.Identity(),
        post_norm=torch.nn.Identity(),
        mlp=torch.nn.Identity(),
        attn=lambda *_: (x.repeat(2, 1), None),
    )
    hidden, _ = glm_loop._DecoderLayer.forward(layer, x, None, None, slots, None, None, [], None, pcp)
    torch.testing.assert_close(hidden, 6 * x)
    layer.attn = lambda *_: (x, None)
    with pytest.raises(ValueError, match="returned 2 rows, expected 4"):
        glm_loop._DecoderLayer.forward(layer, x, None, None, slots, None, None, [], None, pcp)


@pytest.mark.parametrize("owner", [0, 1])
def test_sharded_loop_kv_preserves_causal_order_across_banks(monkeypatch: pytest.MonkeyPatch, owner: int) -> None:
    from xllm.python.attention.backend import LayerCache
    from xllm.python.models import glm_loop

    metadata = SimpleNamespace(
        block_table=torch.tensor([[3, 1], [3, 1]], dtype=torch.int32),
        slot_mapping=torch.tensor([15, 4, 5, 6]),
        kv_seq_lens_host_values=[5, 7],
        q_cu_seq_lens_host_values=[0, 2, 4],
        is_prefill=False,
        is_chunked_prefill=False,
    )
    layout = glm_loop.KVShardLayout(physical_dim=2, dcp_size=2, dcp_rank=owner)
    batch = glm_loop._ShardedKvBatch.build(metadata, layout)
    torch.testing.assert_close(batch.pages, torch.tensor([1, 3]))
    if owner == 0:
        torch.testing.assert_close(batch.write_rows, torch.tensor([1, 2]))
        torch.testing.assert_close(batch.write_slots, torch.tensor([2, 3]))
    else:
        torch.testing.assert_close(batch.write_rows, torch.tensor([0, 3]))
        torch.testing.assert_close(batch.write_slots, torch.tensor([7, 2]))
    requests = glm_loop._request_rows(metadata, 2, 3, torch.device("cpu"), sharded_kv=batch)
    torch.testing.assert_close(requests[1].causal_ends, torch.tensor([6, 7], dtype=torch.int32))
    torch.testing.assert_close(requests[1].block_table, torch.tensor([[6, 7, 2, 3]], dtype=torch.int32))

    for bank_offset in (0, 100):
        local = [torch.arange(8).view(4, 2, 1, 1) + r * 10 + bank_offset for r in (0, 1)]

        def gather(
            tensor: torch.Tensor, *, dim: int, world_size: int, group_name: str, banks: list[torch.Tensor] = local
        ) -> torch.Tensor:
            assert (dim, world_size, group_name) == (0, 2, "cp")
            pages = [data.index_select(0, batch.pages) for data in banks]
            pieces = [torch.cat((page, page + 50), dim=-1) for page in pages]
            torch.testing.assert_close(tensor, pieces[owner])
            return torch.cat(pieces, dim=0)

        monkeypatch.setattr(glm_loop.distributed, "all_gather", gather, raising=False)
        latent, rotary = batch.materialize(LayerCache(key=local[owner], value=local[owner] + 50))
        expected = torch.tensor([6, 7, 16, 17, 2, 3, 12]) + bank_offset
        torch.testing.assert_close(latent[requests[1].slots, 0], expected)
        torch.testing.assert_close(rotary[requests[1].slots, 0], expected + 50)


def test_sharded_loop_current_kv_keeps_rank_local_values(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python.attention.backend import LayerCache
    from xllm.python.models import glm_loop

    metadata = SimpleNamespace(
        block_table=torch.tensor([[3, 1]], dtype=torch.int32),
        slot_mapping=torch.tensor([13, 14, 4, -1]),
    )
    layout = glm_loop.KVShardLayout(physical_dim=2, dcp_size=2, dcp_rank=0)
    batch = glm_loop._ShardedKvBatch.build(metadata, layout, preserve_local_kv=True)
    bank = torch.arange(8).view(4, 2, 1, 1)

    def gather(tensor: torch.Tensor, **_: object) -> torch.Tensor:
        return torch.cat((tensor, tensor + 10), dim=0)

    monkeypatch.setattr(glm_loop.distributed, "all_gather", gather, raising=False)
    latent = torch.tensor([[100], [200], [300], [400]])
    key, rotary = batch.materialize(LayerCache(key=bank, value=bank + 50), (latent, latent + 50))

    expected = torch.tensor([300, 3, 12, 13, 6, 100, 200, 17])
    torch.testing.assert_close(key[:, 0], expected)
    torch.testing.assert_close(rotary[:, 0], expected + 50)
    torch.testing.assert_close(bank.flatten(), torch.arange(8))


def test_sharded_graph_kv_uses_fixed_owner_slots_and_preserves_verify_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python.attention.backend import LayerCache
    from xllm.python.models import glm_loop

    monkeypatch.setattr(glm_loop, "in_acl_graph", lambda: True)
    metadata = SimpleNamespace(
        block_table=torch.tensor([[3, 8], [3, 1], [0, 0]], dtype=torch.int32),
        kv_seq_lens=torch.tensor([4, 5, 1]),
        slot_mapping=torch.tensor([15, 4, -1]),
    )
    layout = glm_loop.KVShardLayout(physical_dim=2, dcp_size=2, dcp_rank=0)
    batch = glm_loop._ShardedKvBatch.build(metadata, layout, preserve_local_kv=True)
    torch.testing.assert_close(batch.pages, torch.tensor([3, 0, 3, 1, 0, 0]))
    torch.testing.assert_close(batch.write_slots, torch.tensor([0, 2, 0]))
    torch.testing.assert_close(batch.graph_index_slots, torch.tensor([15, 4, 0]))
    torch.testing.assert_close(batch.index_table[1], torch.tensor([6, 7, 2, 3], dtype=torch.int32))

    def gather(tensor: torch.Tensor, **_: object) -> torch.Tensor:
        return torch.cat((tensor, tensor + 10), dim=0)

    monkeypatch.setattr(glm_loop.distributed, "all_gather", gather, raising=False)
    bank = torch.arange(8).view(4, 2, 1, 1)
    latent = torch.tensor([[100], [200], [300]])
    key, rotary = batch.materialize(LayerCache(key=bank, value=bank + 50), (latent, latent + 50))
    torch.testing.assert_close(key[[3, 11, 12], 0], torch.tensor([100, 100, 200]))
    torch.testing.assert_close(rotary[[3, 11, 12], 0], torch.tensor([150, 150, 250]))
