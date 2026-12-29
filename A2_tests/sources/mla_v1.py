# SPDX-License-Identifier: Apache-2.0
# Reduced to the definitions used by the offline harness.
from __future__ import annotations

PROLOG_V3_SUPPORTED_INPUT_SIZES = (1024, 2048, 3072, 4096, 5120, 6144, 7168, 7680, 8192)

class AscendMLABackend:
    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        return [128]

class DecodeMLAPreprocessResult(NamedTuple):
    ql_nope: torch.Tensor | None = None
    q_pe: torch.Tensor | None = None
    k_nope: torch.Tensor | None = None
    k_pe: torch.Tensor | None = None
    decode_q_wo_k_up: torch.Tensor | None = None
    dequant_scale_q_nope: torch.Tensor | None = None
    current_k_nope: torch.Tensor | None = None
    current_k_pe: torch.Tensor | None = None
    packed_query: torch.Tensor | None = None

class PrefillMLAPreprocessResult(NamedTuple):
    q_nope: torch.Tensor | None = None
    q_pe: torch.Tensor | None = None
    k_nope: torch.Tensor | None = None
    k_pe: torch.Tensor | None = None
    value: torch.Tensor | None = None

class AscendMLAImpl:
    def _prolog_v3_writer_workspace(self, num_tokens, kv_cache, slots):
        """Stage interleaved components without copying the history cache."""
        needs_dense_writer = any(cache.stride(1) != cache.shape[2] * cache.shape[3] for cache in kv_cache)
        if not getattr(self, "use_flashmla", False) or not needs_dense_writer:
            return kv_cache, slots, False
        buffers = self._flashmla_writer_buffers
        if buffers is None or num_tokens > buffers[2].numel():
            raise RuntimeError("FlashMLA PROLOG writer workspace does not cover the scheduled token rows")
        nope, rope, indices = buffers
        num_blocks = cdiv(num_tokens, nope.shape[1])
        return (nope[:num_blocks], rope[:num_blocks]), indices[:num_tokens], True

    def _compute_prefill_context(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_c_and_k_pe_cache: tuple[torch.Tensor],
        rope_dim: int,
        attn_metadata: AscendMLAMetadata,
        prefix_output: torch.Tensor,
        prefix_lse: torch.Tensor,
    ):
        assert len(kv_c_and_k_pe_cache) > 1
        prefill_metadata = attn_metadata.prefill
        if prefill_metadata is None or prefill_metadata.chunked_context is None:
            return prefix_output, prefix_lse

        current_attn_result = prefix_output, prefix_lse
        iters = len(prefill_metadata.chunked_context.seq_tot)
        actual_seq_lengths_q = prefill_metadata.actual_seq_lengths_q

        if iters == 0:
            return prefix_output, prefix_lse

        num_tokens = q_nope.size(0)
        D = self.v_head_dim
        H = self.num_heads

        if prefix_lse.dim() == 2:
            prefix_lse = prefix_lse.transpose(0, 1).unsqueeze(-1)
        prefix_output = prefix_output.to(torch.float32)
        prefix_lse = prefix_lse.to(torch.float32)
        out_list = [prefix_output.reshape(num_tokens * H, D)]
        lse_list = [prefix_lse.reshape(num_tokens * H)]
        lse_anchor = None
        has_context = False

        if self.head_padding > 0:
            query = torch.cat((q_nope, q_pe), dim=-1)

        common_kwargs = {
            "num_heads": self.num_heads,
            "num_key_value_heads": self.num_heads,
            "input_layout": "TND",
            "atten_mask": None,
            "sparse_mode": 0,
            "scale": self.scale,
            "antiquant_mode": 0,
            "antiquant_scale": None,
            "softmax_lse_flag": True,
            "actual_seq_lengths": actual_seq_lengths_q,
        }

        for i in range(iters):
            kv_c_normed, k_pe = self._load_context_chunk(kv_c_and_k_pe_cache, attn_metadata, i, rope_dim, q_pe.dtype)
            if kv_c_normed.numel() == 0:
                continue
            kv_c_normed = kv_c_normed.reshape(-1, kv_c_normed.shape[-1])
            if self.fa_quant_layer and self.support_fp8_attention:
                kv_c_normed = torch.mul(kv_c_normed.to(self.fak_descale_float.dtype), self.fak_descale_float).to(
                    torch.bfloat16
                )
            kv_nope = self.kv_b_proj(kv_c_normed)[0].view(-1, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
            k_nope, v = kv_nope.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
            k_pe = k_pe.expand((*k_nope.shape[:-1], -1))

            actual_seq_lengths_kv = prefill_metadata.chunked_context.chunk_actual_seq_lengths_kv_list[i]
            common_kwargs["actual_seq_lengths_kv"] = actual_seq_lengths_kv

            if self.head_padding > 0:
                key = torch.cat((k_nope, k_pe), dim=-1)
            else:
                # mla_nope_chunked_ctx: with qk_rope_head_dim == 0 the rope
                # operands are empty and FIA rejects them, same as the decode
                # and non-chunked prefill paths.
                if self.qk_rope_head_dim > 0:
                    common_kwargs["query_rope"] = q_pe
                    common_kwargs["key_rope"] = k_pe.contiguous()
                query = q_nope
                key = k_nope

            chunk_out, chunk_lse = torch_npu.npu_fused_infer_attention_score(
                query, key.contiguous(), v.contiguous(), **common_kwargs
            )

            if chunk_lse.dim() == 2:
                chunk_lse = chunk_lse.transpose(0, 1).unsqueeze(-1)
            if self.head_padding > 0 or self.qk_rope_head_dim == 0:
                _mask_empty_context_lse(chunk_lse, actual_seq_lengths_q, actual_seq_lengths_kv)
            chunk_out = chunk_out.to(torch.float32)
            chunk_lse = chunk_lse.to(torch.float32)
            out_list.append(chunk_out.reshape(num_tokens * H, D))
            lse_list.append(chunk_lse.reshape(num_tokens * H))
            has_context = True
            if len(out_list) == ATTENTION_UPDATE_MAX_INPUTS:
                # CANN npu_attention_update accepts at most 16 output/LSE pairs
                # per call. Merge at this limit and retain the aggregate as one
                # pair so subsequent chunks cannot exceed the operator limit.
                merged_out, merged_lse, lse_anchor = merge_prefill_chunks(
                    out_list, lse_list, lse_anchor, return_lse=True
                )
                out_list = [merged_out]
                lse_list = [merged_lse]

        if not has_context:
            return current_attn_result
        if len(out_list) == 1:
            # Exact flush boundaries (16, 31, 46, ...) already hold the result.
            output_final = out_list[0]
        else:
            output_final, _, _ = merge_prefill_chunks(out_list, lse_list, lse_anchor, return_lse=False)
        return output_final.view(num_tokens, H, D), None

    def _forward_prefill(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        value: torch.Tensor,
        kv_c_and_k_pe_cache: tuple[torch.Tensor],
        attn_metadata: AscendMLAMetadata,
    ) -> torch.Tensor:
        assert attn_metadata.prefill is not None
        assert len(kv_c_and_k_pe_cache) > 1
        num_tokens = q_nope.size(0)
        prefill_meta = attn_metadata.prefill

        actual_seq_lengths_q = prefill_meta.actual_seq_lengths_q
        actual_seq_lengths_kv = actual_seq_lengths_q.copy()

        # FIA with TND layout only supports bfloat16, convert if needed
        original_dtype = q_nope.dtype
        need_dtype_convert = original_dtype != torch.bfloat16
        if need_dtype_convert:
            q_nope = q_nope.to(torch.bfloat16)
            q_pe = q_pe.to(torch.bfloat16)
            k_nope = k_nope.to(torch.bfloat16)
            k_pe = k_pe.to(torch.bfloat16)
            value = value.to(torch.bfloat16)

        attn_output = torch.empty(num_tokens, self.num_heads, self.v_head_dim, dtype=q_nope.dtype, device=q_nope.device)
        attn_lse = torch.empty(self.num_heads, num_tokens, dtype=torch.float32, device=q_nope.device)

        common_kwargs = {
            "num_heads": self.num_heads,
            "num_key_value_heads": self.num_heads,
            "input_layout": "TND",
            "atten_mask": prefill_meta.attn_mask,
            "sparse_mode": 3,
            "scale": self.scale,
            "antiquant_mode": 0,
            "antiquant_scale": None,
            "block_table": None,
            "block_size": 0,
            "softmax_lse_flag": True,
            "actual_seq_lengths": actual_seq_lengths_q,
            "actual_seq_lengths_kv": actual_seq_lengths_kv,
        }

        if self.head_padding > 0:
            query = torch.cat((q_nope, q_pe), dim=-1)
            key = torch.cat((k_nope, k_pe), dim=-1)
        else:
            if self.qk_rope_head_dim > 0:
                common_kwargs["query_rope"] = q_pe
                common_kwargs["key_rope"] = k_pe.contiguous()
            query, key = q_nope, k_nope

        attn_output, attn_lse = torch_npu.npu_fused_infer_attention_score(
            query, key.contiguous(), value.contiguous(), **common_kwargs
        )

        attn_output, attn_lse = self._compute_prefill_context(
            q_nope, q_pe, kv_c_and_k_pe_cache, self.qk_rope_head_dim, attn_metadata, attn_output, attn_lse
        )

        attn_output = attn_output.reshape([num_tokens, self.num_heads * self.v_head_dim])

        # Convert back to original dtype if needed
        if need_dtype_convert:
            attn_output = attn_output.to(original_dtype)

        return attn_output

    @staticmethod
    def _get_context_prolog_quant_method(layer: torch.nn.Module | None):
        return getattr(getattr(layer, "quant_method", None), "quant_method", None)

    def supports_prolog_v3_quantization(self) -> bool:
        """Whether both PROLOG_V3 projections use a supported quantization scheme.

        PROLOG_V3's weight-quantization modes describe the complete projection
        set. Mixed native/quantized projections and FP8 W8A8 must therefore
        keep the legacy cache layout and preprocessing path.
        """
        fused_quant_type = type(self._get_context_prolog_quant_method(self.fused_qkv_a_proj))
        q_quant_type = type(self._get_context_prolog_quant_method(self.q_proj))
        if fused_quant_type != q_quant_type:
            return False
        return fused_quant_type in (
            type(None),
            AscendW8A8LinearMethod,
            AscendW8A8DynamicLinearMethod,
            AscendW8A8MXFP8DynamicLinearMethod,
        )

    def supports_prolog_v3_projection(self) -> bool:
        """Whether this MLA layer has the compressed-query ProLog contract."""
        return (
            self.fused_qkv_a_proj is not None
            and self.q_proj is not None
            and self.q_lora_rank is not None
            and self.q_a_layernorm is not None
            and self.kv_a_layernorm is not None
        )

    def supports_prolog_v3_dtype(self) -> bool:
        """Whether the layer dtype matches PROLOG_V3's BF16 contract.

        The integration does not cast FP16 activations, native weights,
        normalization parameters, RoPE tables, or the unquantized cache.
        Quantized projections still require BF16 normalization/RoPE/cache
        tensors, so unsupported FP16 layers stay on the legacy dense layout.
        """
        return self.dtype == torch.bfloat16

    def _supports_prolog_v3_ops(self) -> bool:
        return (
            hasattr(torch_npu, "npu_mla_prolog_v3")
            and self.supports_prolog_v3_projection()
            and not getattr(self, "qkv_a_gate_fused", False)
            and not getattr(self.q_proj, "_chunk_size", 0)
        )

    def _supports_prolog_v3_input_size(self) -> bool:
        return getattr(self.fused_qkv_a_proj, "input_size", None) in PROLOG_V3_SUPPORTED_INPUT_SIZES

    def _supports_strided_mla_projection(self) -> bool:
        """Shared projection, dtype and quantization requirements for MLA writers."""
        return (
            self.use_mla_rope
            and self.qk_rope_head_dim > 0
            and self.supports_prolog_v3_dtype()
            and not self.fa_quant_layer
            and self._supports_prolog_v3_ops()
            and self.supports_prolog_v3_quantization()
        )

    def supports_prolog_v3_writer(self) -> bool:
        """Check the actual A-projection width, including Eagle3's concatenation."""
        return self._supports_strided_mla_projection() and self._supports_prolog_v3_input_size()

    def _prepare_prolog_v3_weights(self) -> dict[str, Any]:
        """Return the cached private PROLOG_V3 projection weights.

        The cache is intentionally stable after the first call: ACL graphs may
        capture these tensor addresses.  Weight reloads refresh it in place
        through ``_refresh_prolog_v3_weights``.
        """
        prepared = getattr(self, "_prolog_v3_weights", None)
        if prepared is not None:
            return prepared
        prepared = self._build_prolog_v3_weights()
        self._prolog_v3_weights = prepared
        return prepared

    def _build_prolog_v3_weights(self) -> dict[str, Any]:
        """Build private PROLOG_V3 weights without changing native projections.

        Both DSpark context writes and the strided-cache MLA path need the
        operator's projection layout while the original linear modules remain
        available for their regular forward paths.
        """
        assert self.fused_qkv_a_proj is not None, "PROLOG_V3 requires fused_qkv_a_proj"
        assert self.q_proj is not None, "PROLOG_V3 requires q_proj"
        assert self.q_lora_rank is not None, "PROLOG_V3 requires q_lora_rank"
        assert self.q_a_layernorm is not None, "PROLOG_V3 requires q_a_layernorm"
        assert self.kv_a_layernorm is not None, "PROLOG_V3 requires kv_a_layernorm"
        # Bound the KV-A slice when Kimi-K3 fused its output gate into the
        # projection; the gate shard must not leak into the PROLOG_V3 weights.
        kv_end = self._fused_qkv_a_kv_end
        if getattr(self.q_proj, "_chunk_size", 0):
            raise RuntimeError("PROLOG_V3 does not support chunked q_proj weights.")

        quant_method = self._get_context_prolog_quant_method(self.fused_qkv_a_proj)
        quant_type = type(quant_method) if quant_method is not None else None
        if quant_type is not None and quant_type not in (
            AscendW8A8LinearMethod,
            AscendW8A8DynamicLinearMethod,
            AscendW8A8MXFP8DynamicLinearMethod,
        ):
            raise RuntimeError(
                "PROLOG_V3 supports native, W8A8, W8A8Dynamic, and "
                f"W8A8MXFP8Dynamic projections, got {quant_type.__name__}."
            )

        # MLAPO and FA-quant already prepare the exact PROLOG_V3 weight layout.
        # Reuse it when present: some PD decode configurations free the source
        # linear weights after this preparation to save NPU memory.
        existing_weights = (
            getattr(self, "weight_dq", None),
            getattr(self, "weight_dkv_kr", None),
            getattr(self, "weight_uq_qr", None),
        )
        if all(weight is not None for weight in existing_weights):
            prepared = {
                "quant_type": quant_type,
                "weight_dq": self.weight_dq,
                "weight_dkv_kr": self.weight_dkv_kr,
                "weight_uq_qr": self.weight_uq_qr,
                "weight_uk": self.mlapo_W_UK_T,
                "num_heads": self.mlapo_num_heads,
            }
            if quant_type is not None:
                prepared.update(
                    dequant_scale_w_dq=self.dequant_scale_w_dq,
                    dequant_scale_w_dkv_kr=self.dequant_scale_w_dkv_kr,
                    dequant_scale_w_uq_qr=self.dequant_scale_w_uq_qr,
                )
            return prepared

        fused_weight = self.fused_qkv_a_proj.weight.data
        weight_uq_qr = self.q_proj.weight.data
        weight_uk = self.mlapo_W_UK_T
        if getattr(self, "use_pcp", False) and quant_type is AscendW8A8LinearMethod:
            # The A5 cannot clone an INT8 view in an internal format. Split
            # the logical ND matrix first and pack each component independently.
            if is_internal_npu_format(fused_weight):
                fused_weight = torch_npu.npu_format_cast(fused_weight, ACL_FORMAT_FRACTAL_ND)
            if is_internal_npu_format(weight_uq_qr):
                weight_uq_qr = torch_npu.npu_format_cast(weight_uq_qr, ACL_FORMAT_FRACTAL_ND)
        prolog_num_heads = getattr(self, "num_heads", weight_uk.shape[0])
        if quant_type is None:
            # Native Linear stores [out, in], while PROLOG_V3 consumes [in, out].
            fused_weight = fused_weight.T
            weight_uq_qr = weight_uq_qr.T
            if getattr(self, "head_padding", 0) > 0:
                weight_uq_qr = weight_uq_qr.view(
                    self.q_lora_rank,
                    self.num_heads,
                    self.qk_head_dim,
                )
                weight_uq_qr = F.pad(weight_uq_qr, (0, 0, 0, self.head_padding))
                # NZ conversion needs a materialized 2-D matrix rather than
                # a view retaining the padded 3-D base storage layout.
                weight_uq_qr = weight_uq_qr.view(
                    self.q_lora_rank,
                    self.num_heads_padded * self.qk_head_dim,
                ).clone()
                if weight_uk.shape[0] == self.num_heads:
                    weight_uk = F.pad(weight_uk, (0, 0, 0, 0, 0, self.head_padding))
                prolog_num_heads = self.num_heads_padded

        prepared = {
            "quant_type": quant_type,
            "weight_dq": torch_npu.npu_format_cast(
                fused_weight[..., : self.q_lora_rank].contiguous(), ACL_FORMAT_FRACTAL_NZ
            ),
            "weight_dkv_kr": torch_npu.npu_format_cast(
                fused_weight[..., self.q_lora_rank : kv_end].contiguous(), ACL_FORMAT_FRACTAL_NZ
            ),
            "weight_uq_qr": torch_npu.npu_format_cast(weight_uq_qr.contiguous(), ACL_FORMAT_FRACTAL_NZ),
            "weight_uk": weight_uk.contiguous(),
            "num_heads": prolog_num_heads,
        }

        if quant_type in (AscendW8A8LinearMethod, AscendW8A8DynamicLinearMethod):
            # W8A8 and W8A8_DYNAMIC both keep per-channel scales as 1-D
            # tensors after weight processing. A5's FP8-attention capability
            # does not change this INT8 scheme's scale layout.
            fused_scale = self.fused_qkv_a_proj.weight_scale.to(torch.float).unsqueeze(0)  # type: ignore[union-attr]
            uq_scale = self.q_proj.weight_scale.data.to(torch.float).unsqueeze(0)
            prepared.update(
                dequant_scale_w_dq=fused_scale[..., : self.q_lora_rank],
                dequant_scale_w_dkv_kr=fused_scale[..., self.q_lora_rank : kv_end],
                dequant_scale_w_uq_qr=uq_scale,
            )
        elif quant_type is AscendW8A8MXFP8DynamicLinearMethod:
            fused_scale = self.fused_qkv_a_proj.weight_scale.transpose(0, 1)  # type: ignore[union-attr]
            fused_scale = fused_scale.reshape(-1, fused_scale.shape[1] * fused_scale.shape[2])
            uq_scale = self.q_proj.weight_scale.data.transpose(0, 1)  # type: ignore[union-attr]
            uq_scale = uq_scale.reshape(-1, uq_scale.shape[1] * uq_scale.shape[2])
            prepared.update(
                dequant_scale_w_dq=fused_scale[: self.q_lora_rank, ...],
                dequant_scale_w_dkv_kr=fused_scale[self.q_lora_rank : kv_end, ...],
                dequant_scale_w_uq_qr=uq_scale,
            )

        return prepared

    def _validate_mla_cache_layout(self, kv_cache: tuple[torch.Tensor, torch.Tensor]) -> None:
        """Validate component-major MLA views or slices of a token-interleaved MLA page."""
        nope_cache, rope_cache = kv_cache
        if nope_cache.dim() != 4 or rope_cache.dim() != 4:
            raise RuntimeError(
                f"MLA KV caches must be 4-D, got nope={tuple(nope_cache.shape)} and rope={tuple(rope_cache.shape)}."
            )
        if self.num_kv_heads != 1 or nope_cache.shape[2] != 1 or rope_cache.shape[2] != 1:
            raise RuntimeError("MLA KV cache layout requires one KV head.")
        if nope_cache.shape[-1] != self.kv_lora_rank or rope_cache.shape[-1] != self.qk_rope_head_dim:
            raise RuntimeError(
                "MLA KV cache dimensions do not match MLA geometry: "
                f"nope={tuple(nope_cache.shape)}, rope={tuple(rope_cache.shape)}, "
                f"kv_lora_rank={self.kv_lora_rank}, rope_dim={self.qk_rope_head_dim}."
            )
        if nope_cache.shape[:2] != rope_cache.shape[:2] or nope_cache.stride(0) != rope_cache.stride(0):
            raise RuntimeError(
                "MLA KV caches must share block geometry: "
                f"nope shape={tuple(nope_cache.shape)} stride={tuple(nope_cache.stride())}, "
                f"rope shape={tuple(rope_cache.shape)} stride={tuple(rope_cache.stride())}."
            )

        if self._is_token_fused_mla_cache(nope_cache, rope_cache):
            return

        # Component-major pages can have a padded block stride.
        for name, cache in (("NoPE", nope_cache), ("RoPE", rope_cache)):
            if cache.stride(3) != 1:
                raise RuntimeError(f"Component-major MLA {name} cache must have a contiguous last axis.")
            if cache.stride(2) != cache.shape[3]:
                raise RuntimeError(f"Component-major MLA {name} cache must have a contiguous head axis.")
            if cache.stride(1) != cache.shape[2] * cache.stride(2):
                raise RuntimeError(f"Component-major MLA {name} cache must have a contiguous token axis.")

    def _is_token_fused_mla_cache(self, nope_cache: torch.Tensor, rope_cache: torch.Tensor) -> bool:
        fused_dim = self.kv_lora_rank + self.qk_rope_head_dim
        return (
            nope_cache.untyped_storage().data_ptr() == rope_cache.untyped_storage().data_ptr()
            and rope_cache.storage_offset() - nope_cache.storage_offset() == self.kv_lora_rank
            and nope_cache.stride(3) == rope_cache.stride(3) == 1
            and nope_cache.stride(2) == rope_cache.stride(2) == fused_dim
            and nope_cache.stride(1) == rope_cache.stride(1) == fused_dim
        )

    def _cache_requires_prolog_v3_writer(self, kv_cache: tuple[torch.Tensor, ...] | torch.Tensor) -> bool:
        """Whether the legacy RMSNorm/RoPE cache writer is unsafe for this cache.

        ``aclnnKvRmsNormRopeCache`` marks its cache references ``AutoContiguous``.
        Component-major and token-fused MLA pages are intentionally strided, so
        routing them through that operator materializes a large contiguous copy.
        PROLOG_V3 marks the same references ``IgnoreContiguous`` and is the
        supported writer on A2/A3/A5.
        """
        if not self.supports_prolog_v3_writer():
            return False
        if not isinstance(kv_cache, tuple) or len(kv_cache) != 2:
            return False
        nope_cache, rope_cache = kv_cache
        if nope_cache.is_contiguous() and rope_cache.is_contiguous():
            return False
        try:
            self._validate_mla_cache_layout(kv_cache)
        except RuntimeError:
            return False
        return True

    @staticmethod
    def _flatten_prolog_rope_table(table: torch.Tensor, num_tokens: int) -> torch.Tensor:
        if table.dim() < 2:
            raise RuntimeError(f"PROLOG_V3 rope table must be at least 2-D, got shape={tuple(table.shape)}.")
        table = table.reshape(-1, table.shape[-1])
        if table.shape[0] != num_tokens:
            raise RuntimeError(f"PROLOG_V3 rope table length mismatch: table={table.shape[0]}, tokens={num_tokens}.")
        return table.contiguous()

    def _prepare_prolog_v3_token(self, token_x: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any], dict[str, Any]]:
        weights = self._prepare_prolog_v3_weights()
        quant_type = weights["quant_type"]
        token_x = token_x.contiguous()
        branch: dict[str, Any] = {
            "dequant_scale_x": None,
            "dequant_scale_w_dq": None,
            "dequant_scale_w_uq_qr": None,
            "dequant_scale_w_dkv_kr": None,
            "weight_quant_mode": 0,
        }
        if quant_type in (AscendW8A8LinearMethod, AscendW8A8DynamicLinearMethod):
            token_x, dequant_scale_x = torch_npu.npu_dynamic_quant(token_x)
            branch.update(
                dequant_scale_x=dequant_scale_x.view(-1, 1),
                dequant_scale_w_dq=weights["dequant_scale_w_dq"],
                dequant_scale_w_uq_qr=weights["dequant_scale_w_uq_qr"],
                dequant_scale_w_dkv_kr=weights["dequant_scale_w_dkv_kr"],
                weight_quant_mode=2,
            )
        elif quant_type is AscendW8A8MXFP8DynamicLinearMethod:
            token_x, dynamic_scale = torch_npu.npu_dynamic_mx_quant(token_x, dst_type=torch.float8_e4m3fn)
            branch.update(
                dequant_scale_x=dynamic_scale.reshape(token_x.shape[0], -1).view(torch.float8_e8m0fnu),
                dequant_scale_w_dq=weights["dequant_scale_w_dq"].view(torch.float8_e8m0fnu),
                dequant_scale_w_uq_qr=weights["dequant_scale_w_uq_qr"].view(torch.float8_e8m0fnu),
                dequant_scale_w_dkv_kr=weights["dequant_scale_w_dkv_kr"].view(torch.float8_e8m0fnu),
                weight_quant_mode=3,
            )
        return token_x, branch, weights

    def _run_prolog_v3(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor],
        slots: torch.Tensor,
        *,
        quantize_query: bool,
        quantize_kv: bool | None = None,
    ):
        if cos is None or sin is None:
            raise RuntimeError("PROLOG_V3 MLA preprocessing requires cos/sin tables.")
        assert self.q_a_layernorm is not None
        assert self.kv_a_layernorm is not None
        num_tokens = hidden_states.shape[0]
        token_x, branch, weights = self._prepare_prolog_v3_token(hidden_states)
        rope_sin = self._flatten_prolog_rope_table(sin, num_tokens)
        rope_cos = self._flatten_prolog_rope_table(cos, num_tokens)
        writer_cache, writer_slots, scatter_history = self._prolog_v3_writer_workspace(num_tokens, kv_cache, slots)
        if quantize_kv is None:
            quantize_kv = self.fa_quant_layer
        outputs = torch_npu.npu_mla_prolog_v3(
            token_x=token_x,
            weight_dq=weights["weight_dq"],
            weight_uq_qr=weights["weight_uq_qr"],
            weight_uk=weights["weight_uk"],
            weight_dkv_kr=weights["weight_dkv_kr"],
            rmsnorm_gamma_cq=self.q_a_layernorm.weight.data,
            rmsnorm_gamma_ckv=self.kv_a_layernorm.weight.data,
            rope_sin=rope_sin,
            rope_cos=rope_cos,
            kv_cache=writer_cache[0],
            kr_cache=writer_cache[1],
            cache_index=writer_slots.view(-1).to(torch.int64).contiguous(),
            rmsnorm_epsilon_cq=self.q_a_layernorm.variance_epsilon,
            rmsnorm_epsilon_ckv=self.kv_a_layernorm.variance_epsilon,
            cache_mode="PA_BSND",
            query_norm_flag=False,
            query_quant_mode=1 if (quantize_query and self.fa_quant_layer) else 0,
            kv_cache_quant_mode=int(quantize_kv),
            ckvkr_repo_mode=0,
            quant_scale_repo_mode=0,
            # PROLOG quantization tiles are independent of KV cache page size.
            tile_size=128,
            quant_scale_ckv=(
                (self.fak_descale_reciprocal if self.support_fp8_attention else self.quant_kscale[:, :1])
                if quantize_kv
                else None
            ),
            **branch,
        )
        if scatter_history:
            # Keep this integration's dense writer workspace until token-fused
            # component view strides are verified with the deployed PROLOG version.
            # Scatter with the original slots into rank-owned history; this
            # workspace is not the complete current KV.
            DeviceOperator.reshape_and_cache(
                key=writer_cache[0].flatten(0, 1)[:num_tokens],
                value=writer_cache[1].flatten(0, 1)[:num_tokens],
                key_cache=kv_cache[0],
                value_cache=kv_cache[1],
                slot_mapping=slots,
            )
        return outputs

    def _unpack_prolog_decode_q(self, q_nope, q_rope, num_tokens):
        heads = self._prolog_v3_weights["num_heads"]
        q_nope = q_nope.view(num_tokens, heads, self.kv_lora_rank)
        q_rope = q_rope.view(num_tokens, heads, self.qk_rope_head_dim)
        if heads > self.num_heads:
            q_nope = q_nope[:, : self.num_heads]
            q_rope = q_rope[:, : self.num_heads]
        return q_nope, q_rope

    def _get_dcp_current_kv_workspace(
        self,
        num_tokens: int,
        kv_cache: tuple[torch.Tensor, torch.Tensor],
        *,
        prefill: bool = False,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return a private full current-KV workspace for one DCP graph phase."""
        attribute = "_dcp_prefill_current_kv_buffers" if prefill else "_dcp_current_kv_buffers"
        dcp_current_kv_buffers = getattr(self, attribute, None)
        assert dcp_current_kv_buffers is not None
        current_nope_cache, current_pe_cache, current_indices = dcp_current_kv_buffers
        assert num_tokens <= current_indices.numel()
        block_size = kv_cache[0].shape[1]
        num_current_blocks = cdiv(num_tokens, block_size)
        current_nope_cache = current_nope_cache[:num_current_blocks]
        current_pe_cache = current_pe_cache[:num_current_blocks]
        return (
            (current_nope_cache, current_pe_cache),
            current_indices[:num_tokens],
            current_nope_cache.flatten(0, 1)[:num_tokens],
            current_pe_cache.flatten(0, 1)[:num_tokens],
        )

    def mla_preprocess_prolog_v3(self, hidden_states, kv_cache, attn_metadata):
        """Use PROLOG_V3 for both decode and prefill MLA preprocessing.

        This path is selected only for strided MLA caches.  It lets PROLOG_V3
        own Q projection, KV RMSNorm, RoPE, and the cache write, avoiding the
        ``AutoContiguous`` copy in ``aclnnKvRmsNormRopeCache``.  DCP keeps the
        complete current chunk in a private workspace and scatters only its
        rank-owned rows into the strided history cache.
        """
        num_decode_tokens = attn_metadata.num_decode_tokens
        num_actual_tokens = attn_metadata.num_actual_tokens
        decode_requires_current_kv = self._decode_requires_current_kv(attn_metadata)
        prefill_requires_current_kv = self._prefill_requires_current_kv(attn_metadata)
        decode_result = None
        prefill_result = None
        assert self.layer_name is not None

        # PROLOG_V3 writes decode KV before its prefill sub-branch. Consume the
        # connector load once before either sub-branch can access the cache.
        wait_for_kv_layer_from_connector(self.layer_name)
        if self.layerwise_kv_cache_hook is not None:
            self.layerwise_kv_cache_hook.wait_for_layer(self.layer_name)

        if num_decode_tokens > 0:
            flash = attn_metadata.external_flashmla
            history_slots = flash.slots if flash is not None else attn_metadata.slot_mapping[:num_decode_tokens]
            current_k_nope = current_k_pe = None
            if decode_requires_current_kv:
                # DCP split attention needs the complete current chunk while the
                # paged cache keeps only this rank's history rows. Write the
                # current chunk to stable private buffers first, then scatter the
                # rank-owned rows into the strided history cache.
                prolog_cache, prolog_slots, current_k_nope, current_k_pe = self._get_dcp_current_kv_workspace(
                    num_decode_tokens, kv_cache
                )
            else:
                prolog_cache = kv_cache
                prolog_slots = history_slots

            prolog_outputs = self._run_prolog_v3(
                hidden_states[:num_decode_tokens],
                attn_metadata.decode.cos,
                attn_metadata.decode.sin,
                prolog_cache,
                prolog_slots,
                quantize_query=True,
            )
            decode_q_nope, decode_q_pe, decode_dequant_scale = prolog_outputs[:3]
            decode_q_nope, decode_q_pe = self._unpack_prolog_decode_q(decode_q_nope, decode_q_pe, num_decode_tokens)
            decode_q_nope, decode_q_pe = self.reorg_decode_q(decode_q_nope, decode_q_pe)
            if decode_requires_current_kv:
                DeviceOperator.reshape_and_cache(
                    key=current_k_nope,
                    value=current_k_pe,
                    key_cache=kv_cache[0],
                    value_cache=kv_cache[1],
                    slot_mapping=history_slots,
                )
            decode_result = DecodeMLAPreprocessResult(
                decode_q_nope,
                decode_q_pe,
                kv_cache[0],
                kv_cache[1],
                dequant_scale_q_nope=decode_dequant_scale,
                current_k_nope=current_k_nope,
                current_k_pe=current_k_pe,
            )

        if num_actual_tokens > num_decode_tokens:
            if attn_metadata.prefill is None or attn_metadata.prefill.cos is None or attn_metadata.prefill.sin is None:
                raise RuntimeError("PROLOG_V3 prefill requires prefill cos/sin tables.")
            prefill_slots = attn_metadata.slot_mapping[num_decode_tokens:num_actual_tokens]
            num_prefill_tokens = num_actual_tokens - num_decode_tokens
            # Metadata can include graph padding beyond the actual prefill rows.
            prefill_cos = attn_metadata.prefill.cos[:num_prefill_tokens]
            prefill_sin = attn_metadata.prefill.sin[:num_prefill_tokens]

            # PROLOG_V3 returns the MLAPO-absorbed query (latent dimension).
            # The prefill attention kernel below consumes the unabsorbed query
            # (qk_nope_head_dim), so keep the original query projection here.
            assert self.fused_qkv_a_proj is not None
            assert self.q_a_layernorm is not None
            qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]
            q_c, _ = qkv_lora.split(
                [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                dim=-1,
            )
            q_c = self.q_a_layernorm(q_c)
            prefill_q_c = q_c[num_decode_tokens:num_actual_tokens]
            prefill_q = self.q_proj(prefill_q_c)[0].view(-1, self.num_heads, self.qk_head_dim)
            prefill_q_nope = prefill_q[..., : self.qk_nope_head_dim]
            prefill_q_pe = prefill_q[..., self.qk_nope_head_dim :]
            prefill_q_pe = self.rope_single(
                prefill_q_pe,
                prefill_cos,
                prefill_sin,
            )

            if prefill_requires_current_kv:
                # DCP slot mappings use -1 for real current rows owned by
                # another rank. Keep the complete chunk in the private
                # workspace, then scatter only this rank's owned rows.
                (
                    prolog_cache,
                    prolog_slots,
                    prefill_current_k_nope,
                    prefill_current_k_pe,
                ) = self._get_dcp_current_kv_workspace(num_prefill_tokens, kv_cache, prefill=True)
            else:
                prolog_cache = kv_cache
                prolog_slots = prefill_slots

            prolog_outputs = self._run_prolog_v3(
                hidden_states[num_decode_tokens:num_actual_tokens],
                prefill_cos,
                prefill_sin,
                prolog_cache,
                prolog_slots,
                quantize_query=False,
            )

            if prefill_requires_current_kv:
                DeviceOperator.reshape_and_cache(
                    key=prefill_current_k_nope,
                    value=prefill_current_k_pe,
                    key_cache=kv_cache[0],
                    value_cache=kv_cache[1],
                    slot_mapping=prefill_slots,
                )
            else:
                prefill_current_k_nope, prefill_current_k_pe = self._gather_current_kv_from_cache(
                    kv_cache, prefill_slots
                )
            if self.fa_quant_layer and self.support_fp8_attention:
                prefill_current_k_nope = torch.mul(
                    prefill_current_k_nope.to(self.fak_descale_float.dtype), self.fak_descale_float
                ).to(prefill_current_k_nope.dtype)
            projected = self.kv_b_proj(prefill_current_k_nope.reshape(-1, self.kv_lora_rank))[0]
            projected = projected.view(-1, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
            prefill_k_nope, prefill_value = projected.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
            prefill_k_pe = prefill_current_k_pe.view(-1, self.num_kv_heads, self.qk_rope_head_dim).expand(
                (*prefill_k_nope.shape[:-1], -1)
            )
            prefill_result = PrefillMLAPreprocessResult(
                prefill_q_nope,
                prefill_q_pe,
                prefill_k_nope,
                prefill_k_pe,
                prefill_value,
            )

        if num_decode_tokens > 0 or num_actual_tokens > num_decode_tokens:
            notify_kv_cache_written(self.layer_name)
        return decode_result, prefill_result

    def rope_single(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_mla_rope:
            return x
        B, N, D = x.shape
        S = 1
        if D == 0:
            return x
        x = x.view(B, N, S, D)
        x = torch_npu.npu_interleave_rope(x, cos, sin)
        return x.view(B, N, D)

    @property
    def _fused_qkv_a_kv_end(self) -> int | None:
        """End offset of the KV-A shard inside the fused QKV-A projection.

        Kimi-K3 appends its output gate after ``[q_a | kv_a]``. ``None`` means
        the plain two-shard layout, where the KV-A shard runs to the end.
        """
        if not getattr(self, "qkv_a_gate_fused", False):
            return None
        return self.q_lora_rank + self.kv_lora_rank + self.qk_rope_head_dim
