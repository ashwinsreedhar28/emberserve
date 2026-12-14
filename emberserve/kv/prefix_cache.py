"""PrefixCache: content-addressed KV block index with L2 Host-DRAM tier and DAG eviction.

A full block's causal identity is a chain hash of its own token ids and the hash of the
block before it, so equal chain hashes guarantee identical token prefixes from position 0.

Extensions beyond single-tier timestamp LRU:
* Three-tier `EvictionPriority` queue (`DEAD_COMPACTED < NORMAL < SLEEPING_BRANCH`) in both
  L1 (GPU HBM) and optional L2 (pinned Host DRAM, `num_l2_blocks > 0`).
* Stateless `LineageDAG` using O(N) shift-invariant winnowed rolling token-window anchors
  to distinguish mid-conversation history compaction (immediately reclaiming superseded
  middle/suffix blocks without spilling them to L2) from sub-agent / parallel tool branching
  (protecting sleeping parent branches in L2 Host DRAM).
"""

from __future__ import annotations

import hashlib
import struct
from collections import OrderedDict, deque
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum

MASK64 = (1 << 64) - 1
RK_BASE = 0x9E3779B97F4A7C15


class EvictionPriority(IntEnum):
    DEAD_COMPACTED = 0   # superseded pre-compaction blocks: reclaim first, never spill to L2
    NORMAL = 1           # standard single-path timestamp LRU
    SLEEPING_BRANCH = 2  # paused parent / forked sub-agent branches: retain in L2


@dataclass
class PrefixCacheStats:
    hits: int  # eligible prompt blocks served from cache (L1 + L2)
    misses: int  # eligible prompt blocks that had to be computed
    evictions: int  # L1 evictions
    num_cached_blocks: int  # L1 blocks registered under a hash (shared or evictable)
    num_evictable: int  # L1 evictable blocks
    l2_hits: int = 0
    l2_spills: int = 0
    l2_evictions: int = 0
    num_l2_cached_blocks: int = 0
    compaction_reclaimed: int = 0
    sleeping_protected: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


def _splitmix64(x: int) -> int:
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & MASK64
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB & MASK64
    return (x ^ (x >> 31)) & MASK64


def winnow_anchors(token_ids: Sequence[int], block_size: int) -> tuple[frozenset[int], ...]:
    """O(N) shift-invariant winnowed rolling token-window anchors grouped per block.

    Uses k-gram width `W = min(8, max(2, block_size // 2))` and winnowing window
    `w = max(1, block_size - W + 1)` (`W + w - 1 == block_size` when `block_size >= 2`),
    so any surviving verbatim substring of at least `block_size` tokens after an arbitrary
    unaligned mid-prompt compaction shares at least one identical anchor hash.
    """
    n = len(token_ids)
    if n == 0 or block_size <= 0:
        return ()
    num_buckets = (n + block_size - 1) // block_size
    w_gram = min(8, max(2, block_size // 2)) if block_size >= 4 else 1
    m = n - w_gram + 1
    if m <= 0:
        return tuple(frozenset() for _ in range(num_buckets))

    base_pow = pow(RK_BASE, w_gram - 1, 1 << 64)
    rolling = [0] * m
    h = 0
    for j in range(w_gram):
        h = (h * RK_BASE + (int(token_ids[j]) + 1)) & MASK64
    rolling[0] = _splitmix64(h)
    for p in range(1, m):
        lead = ((int(token_ids[p - 1]) + 1) * base_pow) & MASK64
        h = (((h - lead) & MASK64) * RK_BASE + (int(token_ids[p + w_gram - 1]) + 1)) & MASK64
        rolling[p] = _splitmix64(h)

    win = max(1, block_size - w_gram + 1)
    buckets: list[set[int]] = [set() for _ in range(num_buckets)]
    if m <= win:
        best_idx = 0
        best_val = rolling[0]
        for idx in range(1, m):
            if rolling[idx] <= best_val:
                best_val = rolling[idx]
                best_idx = idx
        buckets[best_idx // block_size].add(best_val)
    else:
        dq: deque[int] = deque()
        for p in range(m):
            val = rolling[p]
            while dq and rolling[dq[-1]] >= val:
                dq.pop()
            dq.append(p)
            if dq[0] <= p - win:
                dq.popleft()
            if p >= win - 1:
                idx = dq[0]
                buckets[idx // block_size].add(rolling[idx])
    return tuple(frozenset(b) for b in buckets)


@dataclass
class _TrajectoryLeaf:
    leaf_id: int
    chain_hashes: tuple[int, ...]
    block_anchors: tuple[frozenset[int], ...]
    num_tokens: int
    initial_blocks: int
    step: int


@dataclass(frozen=True)
class LineageDecision:
    kind: str  # "root" | "append" | "compaction" | "branch_fork"
    dead_compacted_hashes: frozenset[int] = frozenset()
    sleeping_branch_hashes: frozenset[int] = frozenset()
    shared_prefix_blocks: int = 0


class LineageDAG:
    """Stateless turn-lineage tracker inferring mid-turn compaction vs sleeping branches."""

    def __init__(self, max_leaves: int = 256) -> None:
        self.max_leaves = max_leaves
        self._leaves: OrderedDict[int, _TrajectoryLeaf] = OrderedDict()
        self._fork_degree: dict[int, int] = {}
        self._branch_pins: dict[int, int] = {}
        self._next_leaf_id = 1
        self._step = 0
        self.compactions_detected = 0
        self.branches_detected = 0

    @staticmethod
    def _lcp(a: Sequence[int], b: Sequence[int]) -> int:
        limit = min(len(a), len(b))
        k = 0
        while k < limit and a[k] == b[k]:
            k += 1
        return k

    def _pin_branch_hashes(self, hashes: Sequence[int]) -> None:
        for h in hashes:
            self._branch_pins[h] = self._branch_pins.get(h, 0) + 1

    def _unpin_branch_hashes(self, hashes: Sequence[int]) -> None:
        for h in hashes:
            cur = self._branch_pins.get(h, 0)
            if cur <= 1:
                self._branch_pins.pop(h, None)
            else:
                self._branch_pins[h] = cur - 1

    def is_branch_pinned(self, h: int) -> bool:
        return self._branch_pins.get(h, 0) > 0

    def _evict_oldest_leaf_if_needed(self) -> None:
        while len(self._leaves) > self.max_leaves:
            _, old = self._leaves.popitem(last=False)
            self._unpin_branch_hashes(old.chain_hashes)

    def observe_turn(
        self,
        token_ids: Sequence[int],
        chain_hashes: Sequence[int],
        block_size: int,
    ) -> LineageDecision:
        self._step += 1
        ch_tuple = tuple(chain_hashes)
        n_full = len(ch_tuple)
        if n_full == 0:
            return LineageDecision(kind="root")

        anchors = winnow_anchors(token_ids, block_size)
        best_leaf: _TrajectoryLeaf | None = None
        best_k = 0
        for leaf in reversed(self._leaves.values()):
            k = self._lcp(leaf.chain_hashes, ch_tuple)
            if k > best_k:
                best_k = k
                best_leaf = leaf

        if best_leaf is None or best_k == 0:
            lid = self._next_leaf_id
            self._next_leaf_id += 1
            self._leaves[lid] = _TrajectoryLeaf(
                leaf_id=lid,
                chain_hashes=ch_tuple,
                block_anchors=anchors,
                num_tokens=len(token_ids),
                initial_blocks=n_full,
                step=self._step,
            )
            self._evict_oldest_leaf_if_needed()
            return LineageDecision(kind="root")

        m = len(best_leaf.chain_hashes)
        # 1. Exact full-block prefix continuation (normal multi-turn append).
        if best_k == m:
            best_leaf.chain_hashes = ch_tuple
            best_leaf.block_anchors = anchors
            best_leaf.num_tokens = len(token_ids)
            best_leaf.step = self._step
            self._leaves.move_to_end(best_leaf.leaf_id)
            return LineageDecision(kind="append", shared_prefix_blocks=best_k)

        # 2. Divergence at block `best_k < m`: test for mid-prompt compaction vs branch fork.
        # Compare against `best_leaf`'s MOST RECENT tail blocks (`max(best_k + 1, m - 3)..m`),
        # which carry this specific trajectory's latest assistant/tool turns and are never
        # shared by an independent sibling rollout that merely opened the same repo file earlier.
        tail_start = max(best_k + 1, m - 3)
        recent_tail_anchors: set[int] = set()
        for b_anc in best_leaf.block_anchors[tail_start:]:
            recent_tail_anchors.update(b_anc)
        new_post_anchors: set[int] = set()
        for b_anc in anchors[best_k:]:
            new_post_anchors.update(b_anc)

        fork_hash = ch_tuple[best_k - 1]
        known_fork = self._fork_degree.get(fork_hash, 0) > 0
        has_tail_continuity = bool(new_post_anchors & recent_tail_anchors)
        shrank = len(token_ids) < best_leaf.num_tokens
        preserves_task_root = (
            best_k >= best_leaf.initial_blocks or m == best_leaf.initial_blocks
        )
        is_compaction = (
            not known_fork
            and shrank
            and preserves_task_root
            and (
                has_tail_continuity
                or (
                    best_k > best_leaf.initial_blocks
                    and len(token_ids) + block_size <= best_leaf.num_tokens
                )
            )
        )

        if is_compaction:
            self.compactions_detected += 1
            keep_set = set(ch_tuple)
            dead = frozenset(
                h for h in best_leaf.chain_hashes[best_k:]
                if h not in keep_set and not self.is_branch_pinned(h)
            )
            best_leaf.chain_hashes = ch_tuple
            best_leaf.block_anchors = anchors
            best_leaf.num_tokens = len(token_ids)
            best_leaf.step = self._step
            self._leaves.move_to_end(best_leaf.leaf_id)
            return LineageDecision(
                kind="compaction",
                dead_compacted_hashes=dead,
                shared_prefix_blocks=best_k,
            )

        # 3. Sub-agent / tool-branch fork: protect the sleeping parent/sibling branch in L2.
        self.branches_detected += 1
        self._fork_degree[fork_hash] = self._fork_degree.get(fork_hash, 0) + 1
        sleeping = frozenset(best_leaf.chain_hashes)
        self._pin_branch_hashes(best_leaf.chain_hashes[:best_k])
        lid = self._next_leaf_id
        self._next_leaf_id += 1
        self._leaves[lid] = _TrajectoryLeaf(
            leaf_id=lid,
            chain_hashes=ch_tuple,
            block_anchors=anchors,
            num_tokens=len(token_ids),
            initial_blocks=n_full,
            step=self._step,
        )
        self._pin_branch_hashes(ch_tuple[:best_k])
        self._evict_oldest_leaf_if_needed()
        return LineageDecision(
            kind="branch_fork",
            sleeping_branch_hashes=sleeping,
            shared_prefix_blocks=best_k,
        )

    def reset(self) -> None:
        self._leaves.clear()
        self._fork_degree.clear()
        self._branch_pins.clear()
        self._next_leaf_id = 1
        self._step = 0
        self.compactions_detected = 0
        self.branches_detected = 0


class PrefixCache:
    """hash -> L1 block id (and optional L2 block id) with 3-tier priority LRU eviction."""

    def __init__(self, num_l2_blocks: int = 0, enable_dag_eviction: bool = False) -> None:
        assert num_l2_blocks >= 0
        self.num_l2_blocks = num_l2_blocks
        self._block_of: dict[int, int] = {}  # hash -> l1_block_id
        self._hash_of: dict[int, int] = {}   # l1_block_id -> hash
        self._evict_tiers: tuple[
            OrderedDict[int, None],
            OrderedDict[int, None],
            OrderedDict[int, None],
        ] = (OrderedDict(), OrderedDict(), OrderedDict())
        self._prio_of: dict[int, EvictionPriority] = {}
        self._hash_prio: dict[int, EvictionPriority] = {}

        # Optional L2 Host-DRAM block index.
        self._l2_free: deque[int] = deque(range(num_l2_blocks))
        self._l2_block_of: dict[int, int] = {}  # hash -> l2_block_id
        self._l2_hash_of: dict[int, int] = {}   # l2_block_id -> hash
        self._l2_tiers: tuple[
            OrderedDict[int, None],
            OrderedDict[int, None],
            OrderedDict[int, None],
        ] = (OrderedDict(), OrderedDict(), OrderedDict())
        self._l2_prio_of: dict[int, EvictionPriority] = {}

        self.dag: LineageDAG | None = LineageDAG() if enable_dag_eviction else None

        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.l2_hits = 0
        self.l2_spills = 0
        self.l2_evictions = 0
        self.compaction_reclaimed = 0
        self.sleeping_protected = 0

    # ---- hashing -------------------------------------------------------------
    @staticmethod
    def block_hash(
        prev_hash: int | None, token_ids: tuple[int, ...], salt: int = 0
    ) -> int:
        """Chain hash of one full block: 64-bit blake2b over (prev_hash, token_ids[, salt])."""
        h = hashlib.blake2b(digest_size=8)
        h.update(struct.pack("<?Q", prev_hash is not None, prev_hash or 0))
        h.update(struct.pack(f"<{len(token_ids)}q", *token_ids))
        if salt:
            h.update(struct.pack("<Q", salt & MASK64))
        return int.from_bytes(h.digest(), "little")

    # ---- L1 hash <-> block ---------------------------------------------------
    def lookup(self, h: int) -> int | None:
        """L1 block holding the prefix with hash `h`, or None."""
        return self._block_of.get(h)

    def insert(self, h: int, block_id: int) -> bool:
        """Register L1 `block_id` under `h`. First writer of a prefix wins."""
        owner = self._block_of.get(h)
        if owner is not None:
            return owner == block_id
        assert block_id not in self._hash_of, "block already registered under another hash"
        self._block_of[h] = block_id
        self._hash_of[block_id] = h
        self._prio_of[block_id] = self._hash_prio.get(h, EvictionPriority.NORMAL)
        return True

    def remove(self, block_id: int) -> None:
        """Forget L1 `block_id` entirely (its hash and any evictable entry)."""
        h = self._hash_of.pop(block_id, None)
        if h is not None:
            del self._block_of[h]
        prio = self._prio_of.pop(block_id, None)
        if prio is not None:
            self._evict_tiers[prio].pop(block_id, None)
        else:
            for tier in self._evict_tiers:
                tier.pop(block_id, None)

    def hash_of(self, block_id: int) -> int | None:
        return self._hash_of.get(block_id)

    def priority_of(self, block_id: int) -> EvictionPriority:
        return self._prio_of.get(block_id, EvictionPriority.NORMAL)

    @property
    def num_cached_blocks(self) -> int:
        return len(self._hash_of)

    # ---- L1 evictable priority-LRU -------------------------------------------
    def mark_evictable(
        self, block_id: int, priority: EvictionPriority | None = None
    ) -> None:
        """Park a registered L1 block whose refcount just dropped to 0."""
        assert block_id in self._hash_of, "only hashed blocks are evictable"
        assert not self.is_evictable(block_id), "already evictable"
        h = self._hash_of[block_id]
        prio = (
            priority
            if priority is not None
            else self._hash_prio.get(h, self._prio_of.get(block_id, EvictionPriority.NORMAL))
        )
        self._prio_of[block_id] = prio
        self._evict_tiers[prio][block_id] = None

    def unmark(self, block_id: int) -> None:
        """A lookup hit resurrected the L1 block: it is referenced again."""
        prio = self._prio_of.get(block_id)
        if prio is not None and block_id in self._evict_tiers[prio]:
            del self._evict_tiers[prio][block_id]
            if prio == EvictionPriority.DEAD_COMPACTED:
                self._prio_of[block_id] = EvictionPriority.NORMAL
                h = self._hash_of.get(block_id)
                if h is not None:
                    self._hash_prio[h] = EvictionPriority.NORMAL
            return
        for tier in self._evict_tiers:
            if block_id in tier:
                del tier[block_id]
                return
        raise AssertionError("block is not evictable")

    def is_evictable(self, block_id: int) -> bool:
        prio = self._prio_of.get(block_id)
        if prio is not None:
            return block_id in self._evict_tiers[prio]
        return any(block_id in tier for tier in self._evict_tiers)

    @property
    def num_evictable(self) -> int:
        return sum(len(t) for t in self._evict_tiers)

    def peek_victim(self) -> tuple[int, int, EvictionPriority] | None:
        """Inspect `(l1_block_id, hash, priority)` of the next L1 eviction victim."""
        for prio in (
            EvictionPriority.DEAD_COMPACTED,
            EvictionPriority.NORMAL,
            EvictionPriority.SLEEPING_BRANCH,
        ):
            tier = self._evict_tiers[prio]
            if tier:
                block_id = next(iter(tier))
                return block_id, self._hash_of[block_id], prio
        return None

    def evict_one(self) -> int | None:
        """Drop the lowest-priority / oldest evictable L1 block and return its id."""
        for prio in (
            EvictionPriority.DEAD_COMPACTED,
            EvictionPriority.NORMAL,
            EvictionPriority.SLEEPING_BRANCH,
        ):
            tier = self._evict_tiers[prio]
            if tier:
                block_id, _ = tier.popitem(last=False)
                self.remove(block_id)
                self.evictions += 1
                if prio == EvictionPriority.DEAD_COMPACTED:
                    self.compaction_reclaimed += 1
                return block_id
        return None

    # ---- L2 Host-DRAM index --------------------------------------------------
    @property
    def num_l2_cached_blocks(self) -> int:
        return len(self._l2_hash_of)

    def l2_lookup(self, h: int) -> int | None:
        return self._l2_block_of.get(h)

    def l2_hash_of(self, l2_block_id: int) -> int | None:
        return self._l2_hash_of.get(l2_block_id)

    def l2_touch(
        self, l2_block_id: int, priority: EvictionPriority | None = None
    ) -> None:
        assert l2_block_id in self._l2_hash_of
        cur_prio = self._l2_prio_of[l2_block_id]
        new_prio = max(cur_prio, priority) if priority is not None else cur_prio
        if new_prio != cur_prio:
            self._l2_tiers[cur_prio].pop(l2_block_id, None)
            self._l2_prio_of[l2_block_id] = new_prio
            self._l2_tiers[new_prio][l2_block_id] = None
        else:
            self._l2_tiers[cur_prio].move_to_end(l2_block_id)

    def l2_remove(self, l2_block_id: int) -> None:
        h = self._l2_hash_of.pop(l2_block_id, None)
        if h is not None:
            self._l2_block_of.pop(h, None)
        prio = self._l2_prio_of.pop(l2_block_id, None)
        if prio is not None:
            self._l2_tiers[prio].pop(l2_block_id, None)
        self._l2_free.append(l2_block_id)

    def l2_alloc_for_hash(
        self,
        h: int,
        priority: EvictionPriority = EvictionPriority.NORMAL,
        exclude_ids: set[int] | None = None,
    ) -> tuple[int, bool] | None:
        """Ensure `h` has an L2 slot. Returns `(l2_id, needs_d2h_copy)` or None."""
        if self.num_l2_blocks <= 0 or priority == EvictionPriority.DEAD_COMPACTED:
            return None
        existing = self._l2_block_of.get(h)
        if existing is not None:
            self.l2_touch(existing, priority)
            return existing, False

        l2_id: int | None = None
        if self._l2_free:
            l2_id = self._l2_free.popleft()
        else:
            for prio in (
                EvictionPriority.DEAD_COMPACTED,
                EvictionPriority.NORMAL,
                EvictionPriority.SLEEPING_BRANCH,
            ):
                tier = self._l2_tiers[prio]
                for cand in list(tier.keys()):
                    if exclude_ids and cand in exclude_ids:
                        continue
                    del tier[cand]
                    old_h = self._l2_hash_of.pop(cand)
                    self._l2_block_of.pop(old_h, None)
                    self._l2_prio_of.pop(cand, None)
                    self.l2_evictions += 1
                    l2_id = cand
                    break
                if l2_id is not None:
                    break
        if l2_id is None:
            return None

        eff_prio = max(priority, self._hash_prio.get(h, EvictionPriority.NORMAL))
        self._l2_block_of[h] = l2_id
        self._l2_hash_of[l2_id] = h
        self._l2_prio_of[l2_id] = eff_prio
        self._l2_tiers[eff_prio][l2_id] = None
        self.l2_spills += 1
        return l2_id, True

    # ---- priority updates (PR 4 compaction & sleeping branches) --------------
    def set_hash_priority(self, h: int, priority: EvictionPriority) -> None:
        self._hash_prio[h] = priority
        if priority == EvictionPriority.SLEEPING_BRANCH:
            self.sleeping_protected += 1

        b_l1 = self._block_of.get(h)
        if b_l1 is not None:
            old_prio = self._prio_of.get(b_l1, EvictionPriority.NORMAL)
            if self.is_evictable(b_l1) and old_prio != priority:
                self._evict_tiers[old_prio].pop(b_l1, None)
                self._prio_of[b_l1] = priority
                if priority == EvictionPriority.DEAD_COMPACTED:
                    self._evict_tiers[priority][b_l1] = None
                    self._evict_tiers[priority].move_to_end(b_l1, last=False)
                else:
                    self._evict_tiers[priority][b_l1] = None
            else:
                self._prio_of[b_l1] = priority

        b_l2 = self._l2_block_of.get(h)
        if b_l2 is not None:
            if priority == EvictionPriority.DEAD_COMPACTED:
                self.l2_remove(b_l2)
                self.compaction_reclaimed += 1
            else:
                old_l2_prio = self._l2_prio_of[b_l2]
                if old_l2_prio != priority:
                    self._l2_tiers[old_l2_prio].pop(b_l2, None)
                    self._l2_prio_of[b_l2] = priority
                    self._l2_tiers[priority][b_l2] = None

    def apply_lineage(
        self, token_ids: Sequence[int], chain_hashes: Sequence[int], block_size: int
    ) -> LineageDecision | None:
        if self.dag is None:
            return None
        dec = self.dag.observe_turn(token_ids, chain_hashes, block_size)
        for h in dec.sleeping_branch_hashes:
            if self._hash_prio.get(h) != EvictionPriority.SLEEPING_BRANCH:
                self.set_hash_priority(h, EvictionPriority.SLEEPING_BRANCH)
        for h in dec.dead_compacted_hashes:
            self.set_hash_priority(h, EvictionPriority.DEAD_COMPACTED)
        return dec

    # ---- stats ---------------------------------------------------------------
    def record(self, hits: int, misses: int, l2_hits: int = 0) -> None:
        """Account one prefix match: `hits` total blocks reused (`l2_hits` from L2)."""
        self.hits += hits
        self.misses += misses
        self.l2_hits += l2_hits

    @property
    def hit_rate(self) -> float:
        return self.stats().hit_rate

    def stats(self) -> PrefixCacheStats:
        return PrefixCacheStats(
            hits=self.hits,
            misses=self.misses,
            evictions=self.evictions,
            num_cached_blocks=self.num_cached_blocks,
            num_evictable=self.num_evictable,
            l2_hits=self.l2_hits,
            l2_spills=self.l2_spills,
            l2_evictions=self.l2_evictions,
            num_l2_cached_blocks=self.num_l2_cached_blocks,
            compaction_reclaimed=self.compaction_reclaimed,
            sleeping_protected=self.sleeping_protected,
        )

    def reset(self) -> None:
        self._block_of.clear()
        self._hash_of.clear()
        for tier in self._evict_tiers:
            tier.clear()
        self._prio_of.clear()
        self._hash_prio.clear()
        self._l2_free = deque(range(self.num_l2_blocks))
        self._l2_block_of.clear()
        self._l2_hash_of.clear()
        for tier in self._l2_tiers:
            tier.clear()
        self._l2_prio_of.clear()
        if self.dag is not None:
            self.dag.reset()
        self.hits = self.misses = self.evictions = 0
        self.l2_hits = self.l2_spills = self.l2_evictions = 0
        self.compaction_reclaimed = self.sleeping_protected = 0
