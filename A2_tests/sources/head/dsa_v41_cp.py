# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Selected definitions for the standalone C2 metadata benchmark.

class AscendDSAV41PCPMetadataBuilder:
    def build(
        self,
        common_prefix_len,
        common_attn_metadata: AscendCommonAttentionMetadata,
        fast_build=False,
        num_actual_reqs: int | None = None,
        **kwargs: Any,
    ) -> AscendDSAV41Metadata:
        if not common_attn_metadata.pcp_partitioned:
            # Replicated draft decode uses the ordinary metadata on every rank.
            if num_actual_reqs is not None:
                kwargs["num_actual_reqs"] = num_actual_reqs
            metadata = super().build(common_prefix_len, common_attn_metadata, fast_build, **kwargs)
            self._attach_dcp_read_layout(metadata)
            return metadata
        pcp_context = common_attn_metadata.pcp_context
        pcp_cache_group_idx = common_attn_metadata.pcp_cache_group_idx
        assert pcp_context is not None and pcp_cache_group_idx is not None
        batch_shared = kwargs.get("common_v41_batch_metadata")
        if batch_shared is None:
            batch_shared = {}
        # Query overrides do not change PCP request layout. Query-dependent
        # outputs are scoped separately by the base metadata builder.
        shared = batch_shared.setdefault(("v41_pcp_specialized", id(self.vllm_config), None), {})
        full_graph_mode = bool(kwargs.get("full_graph_mode", False))
        signature = (
            common_attn_metadata.num_reqs,
            common_attn_metadata.num_input_tokens,
            common_attn_metadata.num_actual_tokens,
            num_actual_reqs,
            full_graph_mode,
        )
        cached_signature = shared.setdefault("signature", signature)
        if cached_signature != signature:
            raise ValueError("V4.1 PCP metadata sharing requires matching batch signatures")
        mode = shared.get("mode")
        if mode is None:
            has_prefill = has_requests_to_run_as_prefill(pcp_context.global_batch)
            mode = (has_prefill, has_prefill or self._is_decode_sharded)
            shared["mode"] = mode
        has_prefill, needs_global_metadata = mode
        self._global_builder.take_device_metadata_tasks()

        if needs_global_metadata:
            prepared_context = shared.get("pcp_context")
            if prepared_context is None:
                prepared_context = self._pcp_context_owner._prepare_graph_pcp_context(
                    pcp_context, full_graph_mode=full_graph_mode
                )
                shared["pcp_context"] = prepared_context
            pcp_context = prepared_context
            assert pcp_context is not None
            global_common = shared.get("global_common")
            if global_common is None:
                global_common = AscendDSAPCPMetadataBuilder._build_global_common_attn_metadata(
                    pcp_context, pcp_cache_group_idx, common_attn_metadata
                )
                if full_graph_mode:
                    global_common = AscendDSAPCPMetadataBuilder._build_graph_common_attn_metadata(
                        global_common, pcp_context.global_batch.num_reqs
                    )
                shared["global_common"] = global_common
            else:
                global_common = global_common.replace(
                    block_table_tensor=pcp_context.global_block_tables[pcp_cache_group_idx],
                    slot_mapping=pcp_context.global_slot_mappings[pcp_cache_group_idx],
                    max_seq_len=common_attn_metadata.max_seq_len,
                    causal=common_attn_metadata.causal,
                )

        local_common = self._build_local_common_attn_metadata(
            pcp_context, common_attn_metadata, pcp_cache_group_idx, has_prefill
        )
        if full_graph_mode:
            offsets = shared.get("local_graph_offsets")
            if offsets is None:
                local_common = AscendDSAPCPMetadataBuilder._build_graph_common_attn_metadata(
                    local_common, num_actual_reqs
                )
                offsets = (local_common.query_start_loc, local_common.query_start_loc_cpu)
                shared["local_graph_offsets"] = offsets
            else:
                local_common = local_common.replace(query_start_loc=offsets[0], query_start_loc_cpu=offsets[1])

        kwargs["common_v41_batch_metadata"] = shared
        if needs_global_metadata:
            global_kwargs = dict(kwargs)
            global_kwargs.update(
                num_actual_reqs=pcp_context.global_batch.num_reqs,
                build_query=False,
                update_cache=True,
            )
            global_rope = self._build_pcp_rope_views(
                global_common, global_cache=True, shared_rope=shared.setdefault("global_rope", {})
            )
            if global_rope is not None:
                global_kwargs["rope_views"] = global_rope
            global_metadata = self._build_global_metadata(common_prefix_len, global_common, fast_build, global_kwargs)
            self._attach_dcp_read_layout(global_metadata, global_cache=True)

        if needs_global_metadata and local_common.num_actual_tokens == 0:
            local_metadata = self._build_empty_local_metadata(local_common)
            local_metadata.is_runtime_idle_dp = kwargs.get("is_runtime_idle_dp", False)
        else:
            local_kwargs = dict(kwargs)
            local_kwargs.update(
                num_actual_reqs=local_common.num_reqs if num_actual_reqs is None else num_actual_reqs,
                build_query=True,
                update_cache=not needs_global_metadata or self._cache_kind == "compressor_state",
            )
            # Local C2 pooling only reads the ring. Prefill cache writes use
            # the global completion mask, source positions and RoPE tables.
            if has_prefill and self._cache_kind == "compressor_state" and not self._uses_a5_packed_cache:
                local_kwargs["c2_ring_only"] = True
            for name in ("common_v41_metadata", "common_v41_batch_metadata"):
                cache = kwargs.get(name)
                if cache is not None:
                    local_kwargs[name] = cache.setdefault("pcp_local", {})
            local_rope = self._build_pcp_rope_views(
                local_common, global_cache=False, shared_rope=shared.setdefault("local_rope", {})
            )
            if local_rope is not None:
                local_kwargs["rope_views"] = local_rope
            local_metadata = super().build(common_prefix_len, local_common, fast_build, **local_kwargs)

        if not needs_global_metadata:
            self._attach_dcp_read_layout(local_metadata)
            return local_metadata
        if (layout := global_metadata.dcp_read_layout) is not None:
            # All ranks pack the global request list in the same order. Kernels
            # index rows in local query order, including repeated PCP fragments.
            rows = pcp_context.local_to_global_req_indices
            if rows is None:
                if not pcp_context.global_batch.is_dummy:
                    raise ValueError("Missing global request rows for V4.1 PCP+DCP")
                rows = (0,) * local_metadata.num_reqs
            key = ("dcp_query_rows", layout.block_table.device, rows)
            indices = shared.get(key)
            if indices is None:
                indices = torch.tensor(rows, device=layout.block_table.device, dtype=torch.long)
                shared[key] = indices
            local_metadata.dcp_read_layout = layout.for_query_rows(indices, local_metadata.num_reqs)
        c2_metadata = shared.get("c2_metadata")
        if c2_metadata is None and kwargs.get("build_compressor_metadata", True):
            c2_metadata = build_v41_pcp_c2_metadata(
                pcp_context.global_batch,
                self._pcp_world_size,
                self._pcp_rank,
                self._seq_lens.device,
                rank_segments=pcp_context.segments_by_rank,
                min_send_rows=local_common.num_input_tokens if full_graph_mode else 0,
                num_local_reqs=local_common.num_reqs,
                num_ring_rows=global_common.num_input_tokens if full_graph_mode else 0,
                buffers=self._pcp_context_owner._c2_metadata_buffers if full_graph_mode else None,
                buffer_capacity=max(self._max_tokens, self._seq_lens.numel()),
            )
            shared["c2_metadata"] = c2_metadata
        return AscendDSAV41PCPMetadata.from_local_metadata(
            local_metadata, global_metadata, local_common.num_input_tokens, pcp_context.hidden_restore_idx, c2_metadata
        )


class _ReplicatedCacheMetadataBuilder:
    def _build_global_metadata(self, common_prefix_len, common, fast_build, kwargs):
        global_kwargs = dict(kwargs)
        shared = kwargs.get("common_v41_metadata")
        if shared is not None:
            global_kwargs["common_v41_metadata"] = shared.setdefault("cp_global", {})
        batch_shared = kwargs.get("common_v41_batch_metadata")
        if batch_shared is not None:
            global_kwargs["common_v41_batch_metadata"] = batch_shared.setdefault("cp_global", {})
        return self._global_builder.build(common_prefix_len, common, fast_build, **global_kwargs)
