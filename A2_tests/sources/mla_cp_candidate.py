# SPDX-License-Identifier: Apache-2.0
# Reduced to the definitions used by the offline harness.
from __future__ import annotations

class AscendMlaDCPImpl:
    def _required_dcp_current_kv_capacity(self) -> int:
        """Upper bound on query rows in a DCP decode graph."""
        decode_query_len = 1
        if self.speculative_config is not None:
            decode_query_len += self.speculative_config.num_speculative_tokens or 0
        scheduler_config = self.vllm_config.scheduler_config
        return min(
            scheduler_config.max_num_batched_tokens,
            scheduler_config.max_num_seqs * decode_query_len,
        )

    def _required_dcp_prefill_current_kv_capacity(self) -> int:
        """Upper bound on current rows in a DCP prefill graph."""
        return self.vllm_config.scheduler_config.max_num_batched_tokens

    def _allocate_dcp_current_kv_buffers(
        self,
        max_tokens: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Current-KV workspaces are consumed by MLA kernels, independently of
        # the scheduler's logical block size and DCP interleave size.
        block_size = AscendMLABackend.get_supported_kernel_block_sizes()[0]
        cache_shape = (cdiv(max_tokens, block_size), block_size, self.num_kv_heads)
        return (
            torch.empty((*cache_shape, self.kv_lora_rank), dtype=self.dtype, device=device),
            torch.empty((*cache_shape, self.qk_rope_head_dim), dtype=self.dtype, device=device),
            torch.arange(max_tokens, dtype=torch.int64, device=device),
        )

    def _get_dcp_prefill_buffers(
        self, capacity: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reuse current prefill KV only for a serialized target forward."""
        parallel = getattr(self.vllm_config, "parallel_config", None)
        if (
            getattr(parallel, "use_ubatching", True)
            or self.speculative_config is not None
            or self.is_draft_model
            or not is_workspace_manager_initialized()
        ):
            return self._allocate_dcp_current_kv_buffers(capacity, device)

        manager = current_workspace_manager()
        if manager.is_locked():
            return self._allocate_dcp_current_kv_buffers(capacity, device)

        # K-RoPE aliases this storage through _forward_prefill. The next
        # layer may reuse it only after this layer's attention on the same
        # stream. Decode and the per-layer history caches stay independent.
        key = (
            "ascend_mla_dcp_prefill_current_kv",
            id(self.vllm_config),
            device,
            self.dtype,
            capacity,
            AscendMLABackend.get_supported_kernel_block_sizes()[0],
            self.num_kv_heads,
            self.kv_lora_rank,
            self.qk_rope_head_dim,
        )
        return manager.get_persistent_resource(key, lambda: self._allocate_dcp_current_kv_buffers(capacity, device))

    def _prepare_dcp_current_kv_buffers(self) -> None:
        uses_prolog_v3_writer = self.supports_prolog_v3_writer()
        if self._dcp_current_kv_buffers is not None and (
            not uses_prolog_v3_writer or self._dcp_prefill_current_kv_buffers is not None
        ):
            # Graph capture stores these buffer addresses. A weight reload must
            # not replace the allocation out from under a captured graph.
            return
        assert self.fused_qkv_a_proj is not None
        device = self.fused_qkv_a_proj.weight.device
        if self._dcp_current_kv_buffers is None:
            decode_capacity = self._required_dcp_current_kv_capacity()
            if not uses_prolog_v3_writer:
                # The legacy MLAPO DCP contract retains its operator token cap.
                decode_capacity = min(decode_capacity, MLAPO_MAX_SUPPORTED_TOKENS)
            self._dcp_current_kv_buffers = self._allocate_dcp_current_kv_buffers(decode_capacity, device)
        if uses_prolog_v3_writer and self._dcp_prefill_current_kv_buffers is None:
            # Mixed batches keep decode and prefill current chunks alive until
            # their attention kernels run, so the two workspaces are disjoint.
            prefill_capacity = self._required_dcp_prefill_current_kv_capacity()
            self._dcp_prefill_current_kv_buffers = self._get_dcp_prefill_buffers(prefill_capacity, device)

    def _dcp_current_kv_buffers_are_sufficient(self) -> bool:
        """Whether allocation-time buffers cover every admitted DCP graph."""
        decode_buffers = self._dcp_current_kv_buffers
        if decode_buffers is None or self._required_dcp_current_kv_capacity() > decode_buffers[2].numel():
            return False
        if not self.supports_prolog_v3_writer():
            return True
        prefill_buffers = self._dcp_prefill_current_kv_buffers
        return (
            prefill_buffers is not None
            and self._required_dcp_prefill_current_kv_capacity() <= prefill_buffers[2].numel()
        )

    def _prefill_requires_current_kv(self, attn_metadata: AscendMLAMetadata) -> bool:
        """Whether DCP prefill attention needs the complete current chunk."""
        return (
            self.use_dcp
            and attn_metadata.prefill is not None
            and attn_metadata.num_actual_tokens > attn_metadata.num_decode_tokens
        )
