# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Selected definitions for the standalone C2 metadata benchmark.

class DecodeReplayPrefixViews:
    """Keep bounded per-size prefix views of a builder's persistent buffers."""

    def __init__(self, max_size: int = 32) -> None:
        self._max_size = max_size
        self._buffers: tuple[torch.Tensor, ...] = ()
        self._views_by_size: dict[int, tuple[torch.Tensor, ...]] = {}

    def get(self, buffers: tuple[torch.Tensor, ...], size: int) -> tuple[torch.Tensor, ...]:
        if len(buffers) != len(self._buffers) or any(
            current is not previous for current, previous in zip(buffers, self._buffers)
        ):
            self._buffers = buffers
            self._views_by_size = {}
        views = self._views_by_size.get(size)
        if views is not None:
            return views
        if len(self._views_by_size) >= self._max_size:
            del self._views_by_size[next(iter(self._views_by_size))]
        views = tuple(buffer if buffer.shape[0] == size else buffer[:size] for buffer in buffers)
        self._views_by_size[size] = views
        return views


class AscendDSAV41MetadataBuilder:
    def _publish_task(
        self,
        shared: dict[Hashable, Any],
        key: str,
        buffer: torch.Tensor,
        stage: DeviceMetadataStage,
        run,
    ) -> torch.Tensor:
        existing = shared.get(key)
        if existing is not None:
            return existing
        shared[key] = buffer
        if self._device_metadata_enabled and not (
            self._device_metadata_in_graph and stage == DeviceMetadataStage.COMPRESSOR
        ):
            self._device_metadata_tasks = (
                *self._device_metadata_tasks,
                DeviceMetadataTask(stage, run, id(buffer)),
            )
        else:
            run()
        return buffer

    def take_device_metadata_tasks(self) -> tuple[DeviceMetadataTask, ...]:
        tasks = self._device_metadata_tasks
        self._device_metadata_tasks = ()
        return tasks


class AscendDSAV41StateMetadataBuilder:
    def _build_compressor_cache(
        self, common, req: AscendDSAV41Metadata, *, c2_ring_only: bool = False, **kwargs
    ) -> None:
        """Publish C2 ring updates and source RoPE metadata for the state cache."""
        req.c2_ring_metadata = None
        req.c2_complete_mask = None
        req.c2_source_positions = None
        req.c2_source_cos = None
        req.c2_source_sin = None
        req.c2_metadata_group_id = None
        if (
            self._build_compressor_metadata
            and kwargs.get("build_compressor_metadata", True)
            and req.cache_kind == "compressor_state"
            and req.positions is not None
        ):
            (ring_buffer,) = self._c2_ring_replay_views.get((self._c2_ring_metadata,), 5 * req.num_reqs)
            ring_meta = ring_buffer.view(5, req.num_reqs)
            input_positions = req.positions
            if c2_ring_only:
                full_source_cos = full_source_sin = None
            elif self._supports_device_ops:
                assert self._c2_full_source_rope is not None, (
                    "Enable device metadata before building compressor metadata"
                )
                full_source_cos, full_source_sin = self._c2_full_source_rope
                complete_mask, source_positions, source_cos, source_sin = self._c2_token_replay_views.get(
                    (self._c2_complete_mask, self._c2_source_positions, self._c2_source_cos, self._c2_source_sin),
                    req.num_input_tokens,
                )
            else:
                full_source_cos = full_source_sin = None
                complete_mask, source_positions = self._c2_token_replay_views.get(
                    (self._c2_complete_mask, self._c2_source_positions), req.num_input_tokens
                )
                source_cos = source_sin = None

            def build_c2_metadata() -> None:
                if self._uses_a5_packed_cache and full_source_cos is not None and full_source_sin is not None:
                    build_c2_ring_metadata(
                        common.query_start_loc,
                        req.seq_lens,
                        input_positions,
                        common.block_table_tensor,
                        full_source_cos,
                        full_source_sin,
                        req.num_reqs,
                        req.num_input_tokens,
                        req.num_actual_reqs,
                        req.num_actual_tokens,
                        ring_metadata_output=ring_meta,
                        complete_mask_output=complete_mask,
                        source_positions_output=source_positions,
                        cos_output=source_cos,
                        sin_output=source_sin,
                    )
                    return
                starts = common.query_start_loc[: req.num_reqs].int()
                ends = common.query_start_loc[1 : req.num_reqs + 1].int()
                query_lens = ends - starts
                first_blocks = common.block_table_tensor[: req.num_reqs, 0]
                live = (torch.arange(req.num_reqs, device=starts.device) < req.num_actual_reqs) & (first_blocks > 0)
                used = (ends.clamp_max(req.num_actual_tokens) - starts).clamp_min(0)
                used = torch.where(live, used, 0)
                ring_meta[0].copy_((req.seq_lens - query_lens).clamp_min(0))
                ring_meta[1].copy_(used)
                ring_meta[2].copy_(starts)
                ring_meta[3].copy_(starts)
                ring_meta[4].copy_(torch.where(used > 0, first_blocks, 0))
                if c2_ring_only:
                    return
                valid_end = common.query_start_loc[req.num_actual_reqs].clamp_max(req.num_actual_tokens)
                token_indices = torch.arange(req.num_input_tokens, device=input_positions.device)
                valid = token_indices < valid_end
                token_has_ring = torch.zeros(req.num_input_tokens, dtype=torch.bool, device=input_positions.device)
                if req.num_reqs > 0 and req.num_actual_tokens > 0:
                    token_req_ids = torch.searchsorted(
                        ends, token_indices[: req.num_actual_tokens].to(ends.dtype), right=True
                    )
                    token_req_ids = token_req_ids.clamp_max(req.num_reqs - 1)
                    token_has_ring[: req.num_actual_tokens] = first_blocks[token_req_ids] > 0
                complete = (input_positions.remainder(2) == 1) & valid & token_has_ring
                complete_mask.copy_(complete)
                source_positions.copy_(
                    torch.where(
                        complete,
                        input_positions - 1,
                        torch.zeros_like(input_positions),
                    )
                )
                if full_source_cos is not None and full_source_sin is not None:
                    gather_idx = source_positions.reshape(-1, 1, 1, 1).expand(
                        req.num_input_tokens,
                        1,
                        1,
                        full_source_cos.shape[-1],
                    )
                    torch.gather(
                        full_source_cos,
                        0,
                        gather_idx,
                        out=source_cos,
                    )
                    torch.gather(
                        full_source_sin,
                        0,
                        gather_idx,
                        out=source_sin,
                    )

            self._publish_task(
                self.common_v41_metadata,
                "c2:compressor",
                self._c2_complete_mask,
                DeviceMetadataStage.COMPRESSOR,
                build_c2_metadata,
            )
            req.c2_ring_metadata = ring_meta
            req.c2_metadata_group_id = None if self._device_metadata_in_graph else id(self._c2_complete_mask)
            if not c2_ring_only:
                req.c2_complete_mask = complete_mask
                req.c2_source_positions = source_positions
                req.c2_source_cos = source_cos
                req.c2_source_sin = source_sin
