"""BlockManager: allocates fixed-size KV cache blocks across L1 HBM and optional L2 Host DRAM.

Pure Python, no tensors. This is the PagedAttention bookkeeping layer:
  * a free list of physical L1 block ids (`0 .. num_blocks - 1`)
  * one block table (list of physical L1 block ids) per active sequence
  * slot mapping: logical token position -> physical slot = block_id * block_size + offset
  * optional L2 Host-DRAM spill (`_pending_d2h`) and prefetch (`_pending_h2d`) queues when
    `num_host_blocks > 0`, plus stateless DAG compaction / sleeping-branch eviction when
    `enable_dag_eviction` is enabled.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from emberserve.kv.prefix_cache import (
    EvictionPriority,
    LineageDecision,
    PrefixCache,
    PrefixCacheStats,
)


class OutOfBlocksError(RuntimeError):
    pass


@dataclass
class BlockManagerStats:
    num_blocks: int
    num_free: int  # allocatable L1 blocks: free list + evictable
    num_used: int
    used_token_slots: int  # tokens actually stored
    allocated_token_slots: int  # num_used * block_size
    num_evictable: int = 0
    num_host_blocks: int = 0
    prefix_cache: PrefixCacheStats | None = None

    @property
    def utilization(self) -> float:
        """Fraction of allocated slots holding a real token (1.0 = no internal fragmentation)."""
        return self.used_token_slots / self.allocated_token_slots if self.allocated_token_slots else 1.0


@dataclass(frozen=True)
class PrefixMatch:
    """Dry-run result of `BlockManager.match_prefix`: what an allocation would reuse.

    Valid only until the next mutation of the BlockManager.
    """

    hits: tuple[tuple[int, int], ...]  # L1 (hash, l1_block_id) hits
    chain_hash: int | None  # hash of the prefix covered by L1 + L2 hits
    num_cached_tokens: int  # (len(hits) + len(l2_hits)) * block_size
    num_new_blocks: int  # L1 blocks to pop (L2 restorations + uncached blocks)
    num_evictable_hits: int  # L1 hits currently parked in the evictable queue
    l2_hits: tuple[tuple[int, int], ...] = ()  # L2 (hash, l2_block_id) hits
    # Ordered prefix chain: `(tier, hash, block_id)` with `tier == 1` (L1) or `tier == 2` (L2).
    hit_tiers: tuple[tuple[int, int, int], ...] = ()

    @property
    def num_hits(self) -> int:
        return len(self.hits) + len(self.l2_hits)

    @property
    def num_l1_hits(self) -> int:
        return len(self.hits)

    @property
    def num_l2_hits(self) -> int:
        return len(self.l2_hits)


class BlockManager:
    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        enable_prefix_caching: bool = False,
        num_host_blocks: int = 0,
        enable_dag_eviction: bool = False,
    ) -> None:
        assert num_blocks > 0 and block_size > 0 and num_host_blocks >= 0
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_host_blocks = num_host_blocks
        self.enable_dag_eviction = enable_dag_eviction
        self._free: deque[int] = deque(range(num_blocks))
        self._ref_count: list[int] = [0] * num_blocks
        self._tables: dict[int, list[int]] = {}
        self._num_tokens: dict[int, int] = {}
        self._prefix: PrefixCache | None = None
        self._registered: dict[int, tuple[int, int | None]] = {}
        self._dag_observed_blocks: dict[int, int] = {}
        # Pending physical block transfers `[(src_block, dst_block), ...]` drained by LLMEngine.
        self._pending_d2h: list[tuple[int, int]] = []  # (l1_src, l2_dst)
        self._pending_h2d: list[tuple[int, int]] = []  # (l2_src, l1_dst)
        self.last_lineage: LineageDecision | None = None
        if enable_prefix_caching or num_host_blocks > 0 or enable_dag_eviction:
            self.enable_prefix_caching(
                num_host_blocks=num_host_blocks,
                enable_dag_eviction=enable_dag_eviction,
            )

    def enable_prefix_caching(
        self,
        num_host_blocks: int | None = None,
        enable_dag_eviction: bool | None = None,
    ) -> None:
        """Turn on prefix caching (idempotent). Only valid before any allocation."""
        if num_host_blocks is not None:
            self.num_host_blocks = num_host_blocks
        if enable_dag_eviction is not None:
            self.enable_dag_eviction = enable_dag_eviction
        if self._prefix is None:
            assert not self._tables, "enable prefix caching before allocating"
            self._prefix = PrefixCache(
                num_l2_blocks=self.num_host_blocks,
                enable_dag_eviction=self.enable_dag_eviction,
            )
        else:
            if self.num_host_blocks > 0 and self._prefix.num_l2_blocks == 0:
                assert not self._tables, "configure host blocks before allocating"
                self._prefix = PrefixCache(
                    num_l2_blocks=self.num_host_blocks,
                    enable_dag_eviction=self.enable_dag_eviction,
                )
            elif self.enable_dag_eviction and self._prefix.dag is None:
                self._prefix = PrefixCache(
                    num_l2_blocks=self.num_host_blocks,
                    enable_dag_eviction=True,
                )

    @property
    def prefix_caching_enabled(self) -> bool:
        return self._prefix is not None

    # ---- pending DMA queues --------------------------------------------------
    def consume_pending_d2h(self) -> list[tuple[int, int]]:
        pairs = self._pending_d2h
        if not pairs:
            return []
        self._pending_d2h = []
        return pairs

    def consume_pending_h2d(self) -> list[tuple[int, int]]:
        pairs = self._pending_h2d
        if not pairs:
            return []
        self._pending_h2d = []
        return pairs

    @property
    def has_pending_h2d(self) -> bool:
        return bool(self._pending_h2d)

    # ---- queries -------------------------------------------------------------
    @property
    def num_free_blocks(self) -> int:
        """Allocatable L1 blocks: the free list plus evictable cached blocks."""
        return len(self._free) + self.num_evictable_blocks

    @property
    def num_evictable_blocks(self) -> int:
        return self._prefix.num_evictable if self._prefix is not None else 0

    def blocks_needed(self, num_tokens: int) -> int:
        return (num_tokens + self.block_size - 1) // self.block_size

    def has_sequence(self, seq_id: int) -> bool:
        return seq_id in self._tables

    def get_block_table(self, seq_id: int) -> list[int]:
        return self._tables[seq_id]

    def get_num_tokens(self, seq_id: int) -> int:
        return self._num_tokens[seq_id]

    def can_allocate(self, num_tokens: int) -> bool:
        return self.blocks_needed(num_tokens) <= self.num_free_blocks

    def can_append_slots(self, seq_id: int, num_new_tokens: int = 1) -> bool:
        need_blocks = (
            self.blocks_needed(self._num_tokens[seq_id] + num_new_tokens)
            - len(self._tables[seq_id])
        )
        return need_blocks <= 0 or need_blocks <= self.num_free_blocks

    def stats(self) -> BlockManagerStats:
        used = self.num_blocks - self.num_free_blocks
        return BlockManagerStats(
            num_blocks=self.num_blocks,
            num_free=self.num_free_blocks,
            num_used=used,
            used_token_slots=sum(self._num_tokens.values()),
            allocated_token_slots=sum(len(t) for t in self._tables.values()) * self.block_size,
            num_evictable=self.num_evictable_blocks,
            num_host_blocks=self.num_host_blocks,
            prefix_cache=self._prefix.stats() if self._prefix is not None else None,
        )

    # ---- mutation --------------------------------------------------------------
    def _pop_free(self, exclude_l2_ids: set[int] | None = None) -> int:
        """Pop an L1 block from `_free`, or evict the lowest-priority cached L1 block
        (demoting non-dead blocks to L2 Host DRAM when configured)."""
        if self._free:
            b = self._free.popleft()
        else:
            prefix = self._prefix
            if prefix is None:
                raise OutOfBlocksError("no free KV blocks")
            victim = prefix.peek_victim()
            if victim is None:
                raise OutOfBlocksError("no free KV blocks")
            vic_b, vic_h, vic_prio = victim
            if self.num_host_blocks > 0 and vic_prio != EvictionPriority.DEAD_COMPACTED:
                l2_res = prefix.l2_alloc_for_hash(
                    vic_h, priority=vic_prio, exclude_ids=exclude_l2_ids
                )
                if l2_res is not None:
                    l2_id, needs_d2h = l2_res
                    if needs_d2h:
                        self._pending_d2h.append((vic_b, l2_id))
            b = prefix.evict_one()
            assert b == vic_b
        assert self._ref_count[b] == 0
        self._ref_count[b] = 1
        return b

    def _release(self, block_id: int) -> None:
        assert self._ref_count[block_id] > 0
        self._ref_count[block_id] -= 1
        if self._ref_count[block_id] > 0:
            return
        if self._prefix is not None and self._prefix.hash_of(block_id) is not None:
            self._prefix.mark_evictable(block_id)
        else:
            self._free.append(block_id)

    def allocate(self, seq_id: int, num_tokens: int) -> list[int]:
        assert seq_id not in self._tables, f"seq {seq_id} already allocated"
        n = self.blocks_needed(num_tokens)
        if n > self.num_free_blocks:
            raise OutOfBlocksError(f"need {n} blocks, have {self.num_free_blocks}")
        table = [self._pop_free() for _ in range(n)]
        self._tables[seq_id] = table
        self._num_tokens[seq_id] = num_tokens
        if self._prefix is not None:
            self._registered[seq_id] = (0, None)
        return table

    def append_slots(self, seq_id: int, num_new_tokens: int = 1) -> list[int]:
        table = self._tables[seq_id]
        cur = self._num_tokens[seq_id]
        nxt = cur + num_new_tokens
        if nxt <= len(table) * self.block_size:
            self._num_tokens[seq_id] = nxt
            return []
        need = self.blocks_needed(nxt) - len(table)
        if need > self.num_free_blocks:
            raise OutOfBlocksError(f"need {need} blocks, have {self.num_free_blocks}")
        new = [self._pop_free() for _ in range(need)]
        table.extend(new)
        self._num_tokens[seq_id] = nxt
        return new

    def truncate(self, seq_id: int, num_tokens: int) -> list[int]:
        table = self._tables[seq_id]
        cur = self._num_tokens[seq_id]
        assert 0 <= num_tokens <= cur, (num_tokens, cur)
        keep = self.blocks_needed(num_tokens) if num_tokens else 0
        keep = max(keep, self._registered[seq_id][0]) if seq_id in self._registered else keep
        released = table[keep:]
        del table[keep:]
        for b in released:
            self._release(b)
        self._num_tokens[seq_id] = num_tokens
        return released

    def free(self, seq_id: int) -> None:
        table = self._tables.pop(seq_id, None)
        self._num_tokens.pop(seq_id, None)
        self._registered.pop(seq_id, None)
        self._dag_observed_blocks.pop(seq_id, None)
        if table is None:
            return
        for b in (reversed(table) if self._prefix is not None else table):
            self._release(b)

    def reset(self) -> None:
        self._free = deque(range(self.num_blocks))
        self._ref_count = [0] * self.num_blocks
        self._tables.clear()
        self._num_tokens.clear()
        self._registered.clear()
        self._dag_observed_blocks.clear()
        self._pending_d2h.clear()
        self._pending_h2d.clear()
        self.last_lineage = None
        if self._prefix is not None:
            self._prefix.reset()

    # ---- slot mapping ------------------------------------------------------------
    def slot_mapping(self, seq_id: int, start_pos: int, num_tokens: int) -> list[int]:
        table = self._tables[seq_id]
        assert start_pos + num_tokens <= len(table) * self.block_size, "slots not allocated"
        out = []
        for pos in range(start_pos, start_pos + num_tokens):
            out.append(table[pos // self.block_size] * self.block_size + pos % self.block_size)
        return out

    # ---- sharing -----------------------------------------------------------------
    def ref_count(self, block_id: int) -> int:
        return self._ref_count[block_id]

    def share_block(self, block_id: int) -> None:
        if self._ref_count[block_id] == 0:
            assert self._prefix is not None and self._prefix.is_evictable(block_id), \
                "cannot share a free block"
            self._prefix.unmark(block_id)
        self._ref_count[block_id] += 1

    # ---- prefix caching (L1 + L2 + stateless DAG lineage) ------------------------
    def _block_tokens(self, token_ids: list[int], i: int) -> tuple[int, ...]:
        return tuple(token_ids[i * self.block_size:(i + 1) * self.block_size])

    @staticmethod
    def _salt_at(
        block_idx: int, steer_start_block: int | None, steer_salt: int
    ) -> int:
        if steer_salt and steer_start_block is not None and block_idx >= steer_start_block:
            return steer_salt
        return 0

    def _lineage_tokens(
        self,
        token_ids: list[int],
        steer_start_block: int | None,
        steer_salt: int,
    ) -> list[int]:
        """Mix `steer_salt` into post-fork token anchors so differently-steered branches
        over identical raw token suffixes register as DAG `branch_fork` rather than compaction."""
        if not steer_salt or steer_start_block is None:
            return token_ids
        fork_tok = steer_start_block * self.block_size
        if fork_tok >= len(token_ids):
            return token_ids
        tag = int(steer_salt & 0x3FFFFFFFFFFFFFFF)
        return token_ids[:fork_tok] + [int(t) ^ tag for t in token_ids[fork_tok:]]

    def full_chain_hashes(
        self,
        token_ids: list[int],
        *,
        steer_start_block: int | None = None,
        steer_salt: int = 0,
    ) -> list[int]:
        prefix = self._prefix
        assert prefix is not None, "prefix caching is disabled"
        n_full = len(token_ids) // self.block_size
        out: list[int] = []
        prev: int | None = None
        for i in range(n_full):
            salt = self._salt_at(i, steer_start_block, steer_salt)
            prev = prefix.block_hash(prev, self._block_tokens(token_ids, i), salt=salt)
            out.append(prev)
        return out

    def match_prefix(
        self,
        token_ids: list[int],
        *,
        steer_start_block: int | None = None,
        steer_salt: int = 0,
    ) -> PrefixMatch:
        """Dry run: walk L1 and L2 caches over full blocks of `token_ids` until first miss.

        Leaves at least one token to compute so the model produces logits for the last token.
        """
        prefix = self._prefix
        assert prefix is not None, "prefix caching is disabled"
        n = len(token_ids)
        max_hits = (n - 1) // self.block_size
        l1_hits: list[tuple[int, int]] = []
        l2_hits: list[tuple[int, int]] = []
        hit_tiers: list[tuple[int, int, int]] = []
        prev: int | None = None
        evictable = 0
        for i in range(max_hits):
            salt = self._salt_at(i, steer_start_block, steer_salt)
            h = prefix.block_hash(prev, self._block_tokens(token_ids, i), salt=salt)
            b_l1 = prefix.lookup(h)
            if b_l1 is not None:
                l1_hits.append((h, b_l1))
                hit_tiers.append((1, h, b_l1))
                evictable += prefix.is_evictable(b_l1)
                prev = h
                continue
            b_l2 = prefix.l2_lookup(h)
            if b_l2 is not None:
                l2_hits.append((h, b_l2))
                hit_tiers.append((2, h, b_l2))
                prev = h
                continue
            break
        total_hits = len(l1_hits) + len(l2_hits)
        return PrefixMatch(
            hits=tuple(l1_hits),
            chain_hash=prev,
            num_cached_tokens=total_hits * self.block_size,
            num_new_blocks=self.blocks_needed(n) - len(l1_hits),
            num_evictable_hits=evictable,
            l2_hits=tuple(l2_hits),
            hit_tiers=tuple(hit_tiers),
        )

    def can_allocate_with_prefix(
        self,
        token_ids: list[int],
        match: PrefixMatch | None = None,
        *,
        steer_start_block: int | None = None,
        steer_salt: int = 0,
    ) -> bool:
        m = (
            match
            if match is not None
            else self.match_prefix(
                token_ids, steer_start_block=steer_start_block, steer_salt=steer_salt
            )
        )
        return m.num_new_blocks <= self.num_free_blocks - m.num_evictable_hits

    def _match_is_fresh(self, m: PrefixMatch) -> bool:
        prefix = self._prefix
        assert prefix is not None
        if m.hit_tiers:
            for tier, h, b in m.hit_tiers:
                if tier == 1 and prefix.lookup(h) != b:
                    return False
                if tier == 2 and prefix.l2_lookup(h) != b:
                    return False
            return True
        return all(prefix.lookup(h) == b for h, b in m.hits)

    def allocate_with_prefix(
        self,
        seq_id: int,
        token_ids: list[int],
        match: PrefixMatch | None = None,
        *,
        steer_start_block: int | None = None,
        steer_salt: int = 0,
    ) -> tuple[list[int], int]:
        """Allocate an L1 table for a new sequence, sharing L1 hits, promoting L2 hits via
        `_pending_h2d`, and updating stateless DAG compaction/branch priorities when enabled."""
        assert seq_id not in self._tables, f"seq {seq_id} already allocated"
        prefix = self._prefix
        assert prefix is not None, "prefix caching is disabled"

        # If DAG eviction is enabled, observe the incoming turn's lineage first so any
        # superseded pre-compaction blocks become DEAD_COMPACTED before `_pop_free` runs.
        if prefix.dag is not None:
            chain_hashes = self.full_chain_hashes(
                token_ids, steer_start_block=steer_start_block, steer_salt=steer_salt
            )
            lin_tokens = self._lineage_tokens(token_ids, steer_start_block, steer_salt)
            self.last_lineage = prefix.apply_lineage(lin_tokens, chain_hashes, self.block_size)
            self._dag_observed_blocks[seq_id] = len(chain_hashes)
            if match is not None and not self._match_is_fresh(match):
                match = None

        m = (
            match
            if match is not None
            else self.match_prefix(
                token_ids, steer_start_block=steer_start_block, steer_salt=steer_salt
            )
        )
        assert self._match_is_fresh(m), "stale PrefixMatch"
        if not self.can_allocate_with_prefix(
            token_ids, m, steer_start_block=steer_start_block, steer_salt=steer_salt
        ):
            raise OutOfBlocksError(
                f"need {m.num_new_blocks} blocks, have "
                f"{self.num_free_blocks - m.num_evictable_hits}"
            )

        # Pin L2 blocks being restored so L1->L2 eviction spills cannot evict them mid-step.
        pinned_l2 = {b for _, b in m.l2_hits}
        for _, b_l2 in m.l2_hits:
            prefix.l2_touch(b_l2)

        # Share every L1 hit first so `_pop_free` cannot evict an L1 block in `m.hits`.
        for _, b_l1 in m.hits:
            self.share_block(b_l1)

        table: list[int] = []
        if m.hit_tiers:
            for tier, h, b in m.hit_tiers:
                if tier == 1:
                    table.append(b)
                else:
                    dst_l1 = self._pop_free(exclude_l2_ids=pinned_l2)
                    prefix.insert(h, dst_l1)
                    self._pending_h2d.append((b, dst_l1))
                    table.append(dst_l1)
        else:
            for _, b in m.hits:
                table.append(b)

        uncached_blocks = self.blocks_needed(len(token_ids)) - m.num_hits
        table.extend(
            self._pop_free(exclude_l2_ids=pinned_l2) for _ in range(uncached_blocks)
        )
        self._tables[seq_id] = table
        self._num_tokens[seq_id] = len(token_ids)
        self._registered[seq_id] = (m.num_hits, m.chain_hash)
        eligible = max(0, (len(token_ids) - 1) // self.block_size)
        prefix.record(
            hits=m.num_hits,
            misses=eligible - m.num_hits,
            l2_hits=m.num_l2_hits,
        )
        return table, m.num_cached_tokens

    def num_registered_blocks(self, seq_id: int) -> int:
        return self._registered[seq_id][0]

    def register_full_blocks(
        self,
        seq_id: int,
        token_ids: list[int],
        *,
        steer_start_block: int | None = None,
        steer_salt: int = 0,
    ) -> int:
        prefix = self._prefix
        assert prefix is not None, "prefix caching is disabled"
        assert len(token_ids) <= self._num_tokens[seq_id], "tokens beyond the reserved slots"
        table = self._tables[seq_id]
        n_reg, prev = self._registered[seq_id]
        n_full = len(token_ids) // self.block_size
        n_obs = self._dag_observed_blocks.get(seq_id, 0)
        need_dag_extend = prefix.dag is not None and n_full > n_obs
        chain: list[int] = []
        if need_dag_extend:
            chain = self.full_chain_hashes(
                token_ids[: n_full * self.block_size],
                steer_start_block=steer_start_block,
                steer_salt=steer_salt,
            )
        for i in range(n_reg, n_full):
            salt = self._salt_at(i, steer_start_block, steer_salt)
            h = (
                chain[i]
                if chain
                else prefix.block_hash(prev, self._block_tokens(token_ids, i), salt=salt)
            )
            assert prefix.hash_of(table[i]) is None, "fresh block already hashed"
            prefix.insert(h, table[i])
            prev = h
        self._registered[seq_id] = (max(n_full, n_reg), prev)
        if need_dag_extend:
            # Extend trajectory leaf in the DAG when decode generated new full blocks.
            lin_tokens = self._lineage_tokens(
                token_ids[: n_full * self.block_size], steer_start_block, steer_salt
            )
            prefix.apply_lineage(lin_tokens, chain, self.block_size)
            self._dag_observed_blocks[seq_id] = n_full
        return max(n_full - n_reg, 0)
