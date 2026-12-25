"""Small CPU exercises, without pretrained weights or network access."""

import numpy as np
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from residual_memory import checkpoints
from residual_memory.archive import ArchiveConfig, ArchiveStore
from residual_memory.caches import BUDGET, kv_tokens, run_caches
from residual_memory.common import episodes
from residual_memory.data import Corpus, CorpusWriter, LaneBatcher, episode_targets
from residual_memory.evaluate import summarize
from residual_memory.evaluation import evaluate_memory, frozen_references, key_token_mask
from residual_memory.matrix import DeltaStore, StoreConfig
from residual_memory.memory import MemoryConfig, attach_memory
from residual_memory.segments import SegmentRunner
from residual_memory.trainer import TrainConfig, Trainer
from residual_memory.weighting import retrieval_evidence, token_weights


def backbone():
    torch.manual_seed(4)
    cfg = Qwen3Config(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=2048,
        attn_implementation="sdpa",
    )
    return Qwen3ForCausalLM(cfg).eval().requires_grad_(False)


def config(kind):
    return MemoryConfig(
        kind,
        seed=1,
        read_layer=1,
        address_hidden=32,
        key_width=64,
        archive_units=8,
        archive_budget=4096,
        archive_neighbours=4,
    )


def panel(tmp_path):
    writer = CorpusWriter(tmp_path)
    for i, name in enumerate(("a", "b")):
        writer.add(name, "books", "test", np.random.default_rng(i).integers(1, 96, 96))
    return dict(
        segment=16,
        local_context=8,
        visible_prefix=16,
        target_tokens=8,
        prefix_tokens=96,
        target_starts=[56, 72],
        streams=[dict(id="a", donor="b", domain="books"), dict(id="b", donor="a", domain="books")],
    ), Corpus(tmp_path)


def test_budget_and_training_schedule():
    archive = config("archive")
    assert (archive.match_scale, archive.match_threshold) == (30.0, 0.85)
    assert (MemoryConfig("matrix").read_layer, archive.reader_rank) == (8, 21)
    assert DeltaStore(StoreConfig()).state_bytes() == BUDGET == 52_551_692
    store = ArchiveStore(ArchiveConfig())
    assert store.config.capacity == 260055 and store.state_bytes() <= BUDGET
    assert [kv_tokens(BUDGET, b) for b in (16, 8, 4, 2)] == [356, 669, 1266, 2278]
    assert sum(map(episode_targets, episodes(20))) == 20_000_000
    np.testing.assert_allclose(
        token_weights(np.array([1.0, 10.0, 0.0]), np.array([1.0, 0.0, 10.0])), [1.0, 5.0, 0.2]
    )


def test_repeat_loss_requires_a_reachable_write():
    tokens = np.arange(1024)
    tokens[800] = tokens[256]
    short, long = np.ones(1024), np.ones(1024)
    short[800] = 4.0
    chunks = [dict(start=i, length=256) for i in range(0, 1024, 256)]
    starts = np.zeros(1024, dtype=np.int64)

    def selected(carry):
        return list(retrieval_evidence(tokens, short, long, starts, chunks, carry_query=carry))

    assert selected(True) == [(799, 256, False)]
    assert not selected(False)
    starts[512:] = 512
    assert not selected(True)


@pytest.mark.parametrize("kind", ["matrix", "archive"])
def test_frozen_backbone_replay_and_resume(tmp_path, kind):
    _, corpus = panel(tmp_path)
    plan = [dict(id=s, bucket=0, units=[[s, 0, 63]]) for s in ("a", "b")]
    batcher = LaneBatcher(corpus, plan, batch=2, segments=2, window=16)
    model = backbone()
    original = model.get_input_embeddings().weight.detach().clone()
    attach_memory(model, config(kind), [0.1, 0.1])
    cfg = TrainConfig(batch=2, segments=2, window=16)
    trainer = Trainer(model, cfg)
    before = model.residual_memory.address.weight.detach().clone()
    packet = batcher.next()
    selected = packet["inputs"] > 85
    trace = trainer.step(packet, retrieval=selected)
    assert trace["retrieval_count"] == int(selected.sum()) and np.isfinite(trace["gradient_norm"])
    assert not torch.equal(before, model.residual_memory.address.weight)
    assert torch.equal(original, model.get_input_embeddings().weight)
    assert model.get_input_embeddings().weight.grad is None
    path = tmp_path / "resume.pt"
    checkpoints.save(path, model, trainer=trainer.state_dict())
    loaded = backbone()
    state = checkpoints.load(path, loaded, scales=[0.1, 0.1])
    resumed = Trainer(loaded, cfg)
    resumed.load_state_dict(state["trainer"])
    packet = batcher.next()
    assert trainer.step(packet) == resumed.step(packet)
    for n, p in checkpoints.trainable(model).items():
        torch.testing.assert_close(p, checkpoints.trainable(loaded)[n])


@pytest.mark.parametrize("kind", ["matrix", "archive"])
def test_shift_padding_reset_and_evaluation(tmp_path, kind):
    spec, corpus = panel(tmp_path)
    model = backbone()
    mem = attach_memory(model, config(kind), [0.1, 0.1])
    runner = SegmentRunner(model, 2, 16)
    queries = torch.randn(2, 4, 64)
    mem.token_mask = torch.tensor([[True, False, True, False], [False] * 4])
    mem.state["last_query"].fill_(1.0)
    keys, last = mem._stream_keys(queries)
    assert torch.all(keys[0, 0] == 1.0) and torch.all(keys[0, 1] == 0.0)
    torch.testing.assert_close(keys[0, 2], queries[0, 0])
    torch.testing.assert_close(last[0], queries[0, 2])
    assert torch.all(last[1] == 1.0)
    runner.reset_rows(torch.tensor([False, True]))
    assert torch.all(mem.state["last_query"][1] == 0.0)
    result = evaluate_memory(model, spec, corpus)
    assert set(result["a"]) == {"own", "empty", "swapped"}
    assert np.asarray(result["b"]["own"]).shape == (2, 8)
    assert np.isfinite(result["b"]["own"]).all()


def test_cache_scoring_and_domain_aggregation(tmp_path):
    spec, corpus = panel(tmp_path)
    model = backbone()
    refs = frozen_references(model, spec, corpus)
    assert np.asarray(refs["a"]["full"]).shape == (2, 8)
    scores = run_caches(model, spec, corpus, settings=((2, 12),))
    assert len(scores["a"]) == 4
    np.testing.assert_array_equal(key_token_mask([3.0, 4.0, 5.0], [1.0, 1.0, 2.0]), [False, True, False])
    rows = [dict(id="a", domain="books"), dict(id="b", domain="code")]
    refs = {"a": dict(window=[5, 5, 0], full=[1, 1, 1]), "b": dict(window=[5, 0, 0], full=[1, 1, 1])}
    pred = {s: dict(own=[v] * 3) for s, v in [("a", 2), ("b", 4)]}
    result = summarize(rows, refs, [pred])["key"]
    assert result["tokens"] == 3 and result["delta_local"] == 2
