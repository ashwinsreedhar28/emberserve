"""PR 4 unit tests: rolling chunk-hash DAG stateless compaction & sleeping-branch L2 retention."""

from __future__ import annotations

import pytest
import torch

from emberserve.config import EngineConfig, ModelConfig
from emberserve.engine import LLMEngine
from emberserve.kv.block_manager import BlockManager
from emberserve.kv.prefix_cache import EvictionPriority, winnow_anchors
from emberserve.llm import LLM
from emberserve.model.qwen2 import Qwen2ForCausalLM, reset_parameters_deterministic
from emberserve.sched.request import SamplingParams
from tests.test_prefix_cache import check_invariants

CFG = ModelConfig.tiny(num_hidden_layers=3)
BLOCK = 4


def _make_engine(
    *,
    num_l1_blocks: int,
    num_l2_blocks: int,
    enable_dag: bool,
) -> LLMEngine:
    model = Qwen2ForCausalLM(CFG)
    reset_parameters_deterministic(model, 29)
    ecfg = EngineConfig(
        device="cpu",
        dtype=torch.float32,
        block_size=BLOCK,
        num_gpu_blocks=num_l1_blocks,
        num_host_blocks=num_l2_blocks,
        enable_prefix_caching=True,
        enable_dag_eviction=enable_dag,
        max_num_seqs=16,
        max_num_batched_tokens=256,
        max_model_len=256,
        attn_backend="paged_torch",
    )
    return LLMEngine(model, CFG, ecfg, tokenizer=None)


@pytest.mark.parametrize("block_size", [4, 16])
@pytest.mark.parametrize("summary_delta", [1, 2, 3, 5, 7, 9, 11, 13, 15])
def test_winnow_anchors_shift_invariance_across_unaligned_compaction(
    block_size: int, summary_delta: int
) -> None:
    g = torch.Generator().manual_seed(500 + block_size + summary_delta)
    prefix = torch.randint(2, 250, (2 * block_size,), generator=g).tolist()
    stale_mid = torch.randint(2, 250, (4 * block_size,), generator=g).tolist()
    surviving_tail = torch.randint(2, 250, (3 * block_size,), generator=g).tolist()
    summary = torch.randint(2, 250, (summary_delta,), generator=g).tolist()

    pre_compact = prefix + stale_mid + surviving_tail
    post_compact = prefix + summary + surviving_tail

    anc_pre = winnow_anchors(pre_compact, block_size)
    anc_post = winnow_anchors(post_compact, block_size)

    old_tail = set().union(*anc_pre[3:])
    new_post = set().union(*anc_post[2:])
    assert len(old_tail & new_post) >= 1, (
        f"winnow_anchors missed surviving tail under shift delta={summary_delta} (bs={block_size})"
    )


def test_stateless_compaction_reclaims_middle_blocks_without_l2_spill_and_purges_l2() -> None:
    # 1. Reclaim in L1 before spilling to L2: dead blocks must never consume L2 D2H bandwidth.
    bm = BlockManager(
        num_blocks=16,
        block_size=BLOCK,
        enable_prefix_caching=True,
        num_host_blocks=16,
        enable_dag_eviction=True,
    )
    g = torch.Generator().manual_seed(611)
    sys_toks = torch.randint(2, 200, (12,), generator=g).tolist()      # 3 blocks
    stale_view = torch.randint(2, 200, (20,), generator=g).tolist()    # 5 blocks
    recent_tail = torch.randint(2, 200, (16,), generator=g).tolist()   # 4 blocks
    turn1 = sys_toks + stale_view + recent_tail + [201, 202]           # 50 toks -> 13 blocks

    bm.allocate_with_prefix(0, turn1)
    bm.register_full_blocks(0, turn1)
    bm.free(0)
    assert bm.last_lineage is not None and bm.last_lineage.kind == "root"

    # Unrelated normal cached sequence occupying 3 blocks (must survive ahead of DEAD_COMPACTED).
    other = torch.randint(2, 200, (14,), generator=g).tolist()         # 3 full blocks + 2
    bm.allocate_with_prefix(1, other)
    bm.register_full_blocks(1, other)
    bm.free(1)

    # Turn 2 compacts `stale_view` (20 toks) into a 7-tok summary (-13 shift, not % 4 == 0!).
    summary = [210, 211, 212, 213, 214, 215, 216]
    turn2 = sys_toks + summary + recent_tail + [220, 221, 222]         # 38 toks -> 10 blocks
    _, cached = bm.allocate_with_prefix(2, turn2)
    assert bm.last_lineage is not None and bm.last_lineage.kind == "compaction"
    assert cached == 12  # 3 leading system blocks reused

    pc = bm._prefix
    assert pc is not None
    # All 9 superseded full blocks of turn1 (5 stale_view + 4 shifted tail) became DEAD_COMPACTED;
    # allocating turn2 popped from DEAD_COMPACTED without spilling those dead blocks to L2!
    assert len(bm.consume_pending_d2h()) == 0
    assert pc.stats().l2_spills == 0
    assert pc.stats().compaction_reclaimed > 0
    # And `other`'s 3 normal blocks were NOT evicted because DEAD_COMPACTED absorbed allocation!
    other_hashes = bm.full_chain_hashes(other)
    assert all(pc.lookup(h) is not None for h in other_hashes)
    bm.free(2)
    check_invariants(bm)

    # 2. If pre-compaction blocks had already spilled to L2 earlier, compaction purges them from L2.
    bm2 = BlockManager(
        num_blocks=13,
        block_size=BLOCK,
        enable_prefix_caching=True,
        num_host_blocks=16,
        enable_dag_eviction=True,
    )
    bm2.allocate_with_prefix(10, turn1)
    bm2.register_full_blocks(10, turn1)
    bm2.free(10)
    turn1_hashes = bm2.full_chain_hashes(turn1)

    # Force turn1's blocks out of L1 into L2 via disjoint churn.
    churn = torch.randint(2, 200, (50,), generator=g).tolist()
    bm2.allocate_with_prefix(11, churn)
    bm2.register_full_blocks(11, churn)
    bm2.free(11)
    _ = bm2.consume_pending_d2h()
    pc2 = bm2._prefix
    assert pc2 is not None
    assert sum(1 for h in turn1_hashes[3:] if pc2.l2_lookup(h) is not None) == 9

    # Now Turn 2 arrives compacted: all 9 superseded blocks are immediately purged from L2!
    bm2.allocate_with_prefix(12, turn2)
    assert bm2.last_lineage is not None and bm2.last_lineage.kind == "compaction"
    assert all(pc2.l2_lookup(h) is None for h in turn1_hashes[3:])
    bm2.free(12)
    check_invariants(bm2)


def test_sleeping_parent_branch_retained_in_l2_across_subagent_and_churn() -> None:
    g = torch.Generator().manual_seed(733)
    sys_toks = torch.randint(2, 200, (8,), generator=g).tolist()       # 2 blocks shared root
    parent_ctx = torch.randint(2, 200, (32,), generator=g).tolist()    # 8 blocks parent work
    parent_t1 = sys_toks + parent_ctx + [230, 231]                     # 42 toks (10 full blocks)
    subagent_t1 = sys_toks + torch.randint(2, 200, (18,), generator=g).tolist()  # forks at sys!
    churn_reqs = [
        torch.randint(2, 200, (22,), generator=g).tolist() for _ in range(6)
    ]  # 6 x 5 full blocks = 30 blocks of single-shot background churn (> L1=12 + L2=14!)
    parent_wake = sys_toks + parent_ctx + [240, 241, 242]              # 43 toks (10 cached blocks!)

    sp = SamplingParams.greedy(4, ignore_eos=True)

    # Reference uncached oracle for exact token verification on wake.
    ref_model = Qwen2ForCausalLM(CFG)
    reset_parameters_deterministic(ref_model, 29)
    ref_eng = LLMEngine(
        ref_model,
        CFG,
        EngineConfig(
            device="cpu", dtype=torch.float32, block_size=BLOCK, num_gpu_blocks=64,
            attn_backend="paged_torch", enable_prefix_caching=False,
        ),
        tokenizer=None,
    )
    expected_wake_tokens = LLM.from_engine(ref_eng).generate([parent_wake], sp)[0].output_token_ids

    # Arm A: Flat timestamp LRU (enable_dag=False) loses the sleeping parent branch under churn.
    eng_lru = _make_engine(num_l1_blocks=12, num_l2_blocks=14, enable_dag=False)
    LLM.from_engine(eng_lru).generate([parent_t1], sp)
    LLM.from_engine(eng_lru).generate([subagent_t1], sp)
    for c in churn_reqs:
        LLM.from_engine(eng_lru).generate([c], sp)
    n_lru_before = len(eng_lru.stats)
    out_lru = LLM.from_engine(eng_lru).generate([parent_wake], sp)[0].output_token_ids
    lru_wake_prefill_tokens = eng_lru.stats[n_lru_before].num_tokens

    # Arm B: DAG-aware eviction (enable_dag=True) detects the subagent fork, protects the
    # sleeping parent branch in L2, and restores all 10 full blocks (40 tokens) on wake!
    eng_dag = _make_engine(num_l1_blocks=12, num_l2_blocks=14, enable_dag=True)
    LLM.from_engine(eng_dag).generate([parent_t1], sp)
    LLM.from_engine(eng_dag).generate([subagent_t1], sp)
    pc_dag = eng_dag.block_manager._prefix
    assert pc_dag is not None and pc_dag.dag is not None
    assert pc_dag.dag.branches_detected >= 1
    parent_hashes = eng_dag.block_manager.full_chain_hashes(parent_t1)
    assert all(
        pc_dag._hash_prio.get(h) == EvictionPriority.SLEEPING_BRANCH for h in parent_hashes
    )

    for c in churn_reqs:
        LLM.from_engine(eng_dag).generate([c], sp)
    n_dag_before = len(eng_dag.stats)
    out_dag = LLM.from_engine(eng_dag).generate([parent_wake], sp)[0].output_token_ids
    dag_wake_prefill_tokens = eng_dag.stats[n_dag_before].num_tokens

    assert out_lru == expected_wake_tokens
    assert out_dag == expected_wake_tokens
    # Flat LRU evicted all 10 parent blocks -> had to recompute all 43 prompt tokens!
    assert lru_wake_prefill_tokens == 43
    # DAG eviction preserved all 10 parent blocks in L2 -> computed only the 3 new tokens!
    assert dag_wake_prefill_tokens == 3
    check_invariants(eng_dag.block_manager)


def test_concurrent_sibling_rollouts_sharing_early_file_do_not_ping_pong_compaction() -> None:
    """Two concurrent Best-of-N rollouts on the same issue that both view the same file early
    in their history must be classified as sibling branches, never false-positive compactions."""
    bm = BlockManager(
        num_blocks=32,
        block_size=BLOCK,
        enable_prefix_caching=True,
        num_host_blocks=32,
        enable_dag_eviction=True,
    )
    g = torch.Generator().manual_seed(808)
    shared_issue = torch.randint(2, 200, (12,), generator=g).tolist()  # 3 blocks
    shared_file = torch.randint(2, 200, (12,), generator=g).tolist()   # 3 blocks
    # Rollout A diverges at block 3, views shared_file, then has its own unique recent tail A.
    rollout_a = (
        shared_issue
        + [11, 12, 13, 14]
        + shared_file
        + torch.randint(2, 200, (16,), generator=g).tolist()
        + [201]
    )
    # Rollout B diverges at block 3 with different action, also views shared_file, unique tail B.
    rollout_b = (
        shared_issue
        + [21, 22, 23, 24]
        + shared_file
        + torch.randint(2, 200, (16,), generator=g).tolist()
        + [202]
    )

    bm.allocate_with_prefix(0, rollout_a)
    bm.register_full_blocks(0, rollout_a)
    bm.free(0)

    bm.allocate_with_prefix(1, rollout_b)
    assert bm.last_lineage is not None
    assert bm.last_lineage.kind == "branch_fork"
    assert len(bm.last_lineage.dead_compacted_hashes) == 0
    bm.register_full_blocks(1, rollout_b)
    bm.free(1)
    check_invariants(bm)


def test_subagent_viewing_same_repo_file_not_misclassified_as_compaction() -> None:
    """A sub-agent forking inside the initial prompt (`best_k < initial_blocks`) that views the
    same repository file as the parent's recent tail must be classified as `branch_fork`, while a
    root-preserving context shrinkage (`best_k >= initial_blocks`) is classified as `compaction`."""
    bm = BlockManager(
        num_blocks=40,
        block_size=BLOCK,
        enable_prefix_caching=True,
        num_host_blocks=32,
        enable_dag_eviction=True,
    )
    g = torch.Generator().manual_seed(919)
    sys_hdr = torch.randint(2, 200, (8,), generator=g).tolist()       # 2 blocks (subagent fork point)
    user_task = torch.randint(2, 200, (8,), generator=g).tolist()     # +2 blocks -> initial_blocks = 4
    mid_work = torch.randint(2, 200, (16,), generator=g).tolist()     # 4 blocks (compacted later)
    shared_repo_file = torch.randint(2, 200, (16,), generator=g).tolist()  # 4 blocks viewed by both

    # Turn 0 establishes `initial_blocks = 4`.
    t0 = sys_hdr + user_task + [201, 202]
    bm.allocate_with_prefix(0, t0)
    bm.register_full_blocks(0, t0)
    bm.free(0)

    # Turn 1 grows parent trajectory to 12 full blocks ending with `shared_repo_file`.
    t1 = sys_hdr + user_task + mid_work + shared_repo_file + [203, 204]
    bm.allocate_with_prefix(1, t1)
    bm.register_full_blocks(1, t1)
    bm.free(1)
    assert bm.last_lineage is not None and bm.last_lineage.kind == "append"

    # Sub-agent forks at `sys_hdr` (2 blocks < initial_blocks=4) and opens `shared_repo_file`.
    sub_prompt = sys_hdr + [211, 212, 213, 214] + shared_repo_file + [215]
    bm.allocate_with_prefix(2, sub_prompt)
    assert bm.last_lineage is not None
    assert bm.last_lineage.kind == "branch_fork"
    assert len(bm.last_lineage.dead_compacted_hashes) == 0
    bm.register_full_blocks(2, sub_prompt)
    bm.free(2)

    # Parent compacts `mid_work` while retaining `sys_hdr + user_task` (4 blocks >= initial_blocks=4).
    t2_compacted = sys_hdr + user_task + [221, 222, 223] + shared_repo_file + [224]
    bm.allocate_with_prefix(3, t2_compacted)
    assert bm.last_lineage is not None
    assert bm.last_lineage.kind == "compaction"
    assert len(bm.last_lineage.dead_compacted_hashes) > 0
    bm.register_full_blocks(3, t2_compacted)
    bm.free(3)
    check_invariants(bm)
