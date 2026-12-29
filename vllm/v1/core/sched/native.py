# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools
import time
from collections import defaultdict
from collections.abc import Iterable
from typing import TYPE_CHECKING

from vllm.config import VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalRegistry
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.interface import PauseState, SchedulerInterface
from vllm.v1.core.sched.output import (
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.engine import (
    EngineCoreEventType,
    EngineCoreOutput,
    EngineCoreOutputs,
    FinishReason,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup
from vllm.v1.metrics.stats import PrefixCacheStats, SchedulerStats
from vllm.v1.outputs import DraftTokenIds, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.spec_decode.metrics import SpecDecodingStats
from vllm.v1.structured_output import StructuredOutputManager

if TYPE_CHECKING:
    from vllm._rust_scheduler import Scheduler
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector import (
        NixlPushConnector,
    )


_NO_BLOCKS = KVCacheBlocks(())


def _native_group(
    group: KVCacheGroup, config: VllmConfig, zero_new_blocks: bool
) -> dict:
    manager = group.manager_cls
    params = group.manager_config.params
    retained_tokens = admission_blocks = draft_blocks = 0
    if group.host_resident:
        raise ValueError("Native scheduling requires device-resident KV groups")
    if manager is FullAttentionManager:
        # Includes QSA and compressed MLA and index pages. The unit is the
        # logical block size, not the number of compressed rows in the page.
        kind = "paged"
    elif manager is CircularBufferManager:
        kind = "ring"
    elif manager is SlidingWindowManager:
        kind = "window"
        retained_tokens = group.sliding_window_reach
        admission_blocks = manager.max_admission_blocks(
            group.manager_config,
            group.block_size,
            config.max_in_flight_tokens,
            config.model_config.max_model_len,
        )
        assert admission_blocks is not None
    elif manager is MambaManager:
        assert isinstance(params, MambaManager.Params)
        if params.enable_prefix_caching:
            raise ValueError("Native recurrent prefix checkpoints are not implemented")
        kind = "recurrent"
        draft_blocks = params.num_speculative_blocks
    else:
        raise ValueError(f"Unsupported native KV group: {manager.__name__}")
    return dict(
        block_size=group.block_size,
        zero_on_alloc=zero_new_blocks and manager.zeroes_new_blocks,
        kind=kind,
        retained_tokens=retained_tokens,
        admission_blocks=admission_blocks,
        draft_blocks=draft_blocks,
    )


def build_native_scheduler(
    config: VllmConfig, cache: KVCacheConfig, block_size: int, hash_block_size: int
) -> "Scheduler":
    """Lower the resolved model layout once; Rust owns all later page decisions."""
    from vllm._rust_scheduler import Scheduler

    sched = config.scheduler_config
    parallel = config.parallel_config
    if config.max_concurrent_batches != 1 or sched.policy != "fcfs":
        raise ValueError("Native scheduling currently requires synchronous FCFS")
    if (
        parallel.decode_context_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
    ):
        raise ValueError("Native scheduling does not support context parallelism")
    if (
        not sched.enable_chunked_prefill
        or sched.long_prefill_token_threshold_adaptive
        or sched.prefill_schedule_interval != 1
    ):
        raise ValueError("Native scheduling requires fixed-cadence chunked prefill")
    spec = config.speculative_config
    if spec and spec.num_speculative_tokens_per_batch_size:
        raise ValueError("Native scheduling requires a fixed speculative width")
    transfer = config.kv_transfer_config
    if transfer is not None and (
        transfer.kv_connector != "NixlPushConnector"
        or transfer.kv_buffer_device != "cuda"
        or len(cache.transfer_group_ids) != len(cache.kv_cache_groups)
    ):
        raise ValueError("Native P/D requires NIXL Push with all KV groups on CUDA")
    prefix = None
    if config.cache_config.enable_prefix_caching:
        windows = {g.prefix_replay_tokens for g in cache.kv_cache_groups} - {0}
        dense_groups = [g for g in cache.kv_cache_groups if g.prefix_cacheable]
        if (
            transfer is not None
            or len(windows) != 1
            or not dense_groups
            or config.cache_config.prefix_caching_hash_algo != "sha256"
            or any(
                (g.manager_cls is FullAttentionManager) != g.prefix_cacheable
                or g.manager_cls is MambaManager
                or (
                    g.manager_cls is SlidingWindowManager and not g.prefix_replay_tokens
                )
                for g in cache.kv_cache_groups
            )
        ):
            raise ValueError(
                "Native prefix caching requires local DeepSeek bounded replay "
                "with SHA-256"
            )
        prefix = dict(
            hash_block_size=hash_block_size,
            alignment=block_size,
            replay_tokens=windows.pop(),
            hash_lookahead=config.num_hash_lookahead_tokens,
        )
    return Scheduler(
        cache.num_blocks,
        [
            _native_group(group, config, cache.needs_kv_cache_zeroing)
            for group in cache.kv_cache_groups
        ],
        max_running=sched.max_num_active_seqs or sched.max_num_seqs,
        max_scheduled=sched.max_num_scheduled_tokens or sched.max_num_batched_tokens,
        max_input=sched.max_num_batched_tokens,
        max_model_len=config.model_config.max_model_len,
        prefill_chunk=sched.long_prefill_token_threshold,
        draft_slots=spec.max_num_new_slots_for_drafting if spec else 0,
        lookahead=config.num_lookahead_tokens,
        prefill_lookahead=config.num_prefill_lookahead_tokens,
        reserve_prompt=sched.scheduler_reserve_full_isl,
        watermark=int(sched.watermark * cache.num_blocks),
        transfer=dict(
            max_receiving=sched.max_num_inflight_kv_loads,
            max_starts=sched.max_async_kv_loads_per_step or sched.max_num_seqs,
            speculative_tokens=config.num_scheduled_spec_tokens,
            recompute_failed=transfer.kv_load_failure_policy == "recompute",
        )
        if transfer is not None
        else None,
        prefix=prefix,
    )


class NativeScheduler(SchedulerInterface):
    """Adapt the synchronous Rust scheduler to the existing worker protocol."""

    connector: "NixlPushConnector | None"
    ec_connector = None
    uses_request_block_hashes = False

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        structured_output_manager: StructuredOutputManager,
        block_size: int,
        hash_block_size: int | None = None,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
        include_finished_set: bool = False,
        log_stats: bool = False,
    ) -> None:
        if (
            include_finished_set
            or vllm_config.model_config.runner_type != "generate"
            or vllm_config.model_config.is_diffusion
            or vllm_config.ec_transfer_config is not None
            or vllm_config.aux_output_config.enabled
            or (
                vllm_config.kv_events_config
                and vllm_config.kv_events_config.enable_kv_cache_events
            )
            or vllm_config.watermark_config is not None
            or vllm_config.observability_config.per_request_spec_decode_metrics
            != "none"
        ):
            raise ValueError("Native scheduling requires text generation")
        self.kv_cache_config = kv_cache_config
        self._core = build_native_scheduler(
            vllm_config, kv_cache_config, block_size, hash_block_size or block_size
        )
        self.connector = None
        if vllm_config.kv_transfer_config is not None:
            from vllm.distributed.kv_transfer.kv_connector.factory import (
                KVConnectorFactory,
            )
            from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
            from vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector import (
                NixlPushConnector,
            )

            connector = KVConnectorFactory.create_connector(
                vllm_config, KVConnectorRole.SCHEDULER, kv_cache_config
            )
            assert isinstance(connector, NixlPushConnector)
            self.connector = connector
        self.num_spec_tokens = vllm_config.num_scheduled_spec_tokens
        self.log_stats = log_stats
        self._prefix_enabled = vllm_config.cache_config.enable_prefix_caching
        self._prefix_stats = PrefixCacheStats()
        self._preemptions = 0
        self._pause_state = PauseState.UNPAUSED
        self._next_id = itertools.count()
        self._id_by_request: dict[str, int] = {}
        # Transfers can outlive the client request and worker batch.
        self._transfers: dict[str, int] = {}
        # Python metadata is only used to form worker and frontend messages.
        self._metadata: dict[int, Request] = {}

    def add_request(self, request: Request) -> None:
        if (
            self.has_request(request.request_id)
            or request.request_id in self._transfers
        ):
            raise VLLMValidationError("Native scheduling requires unique request IDs.")
        params = request.sampling_params
        prompt = request.prompt_token_ids
        if (
            params is None
            or not prompt
            or request.mm_features
            or request.lora_request
            or request.prompt_embeds is not None
            or request.resumable
            or request.use_structured_output
            or params.repetition_detection is not None
        ):
            raise VLLMValidationError(
                "Native scheduling supports non-resumable text generation without "
                "LoRA, structured output, or repetition detection."
            )
        id = next(self._next_id)
        export = False
        import_tokens = 0
        if self.connector is not None:
            self.connector.on_new_request(request)
            transfer = request.kv_transfer_params or {}
            export = bool(transfer.get("do_remote_decode"))
            if not request.skip_reading_external_kv:
                import_tokens, _ = self.connector.get_num_new_matched_tokens(request, 0)
                assert import_tokens is not None
        self._core.add(
            id,
            prompt,
            request.max_tokens,
            params.eos_token_id,
            params.stop_token_ids or [],
            export,
            import_tokens,
            (request.cache_salt, request.prefix_cache_hit_limit)
            if self._prefix_enabled
            else None,
        )
        self._id_by_request[request.request_id] = id
        self._metadata[id] = request
        if request.prefill_stats is not None:
            request.prefill_stats.set(len(prompt), 0, 0)
        if self.log_stats:
            request.record_event(EngineCoreEventType.QUEUED)

    def has_request(self, request_id: str) -> bool:
        return request_id in self._id_by_request

    def finish_requests(
        self, request_ids: str | Iterable[str] | None, finished_status: RequestStatus
    ) -> list[Request]:
        if request_ids is None:
            ids = list(self._id_by_request.values())
        else:
            if isinstance(request_ids, str):
                request_ids = (request_ids,)
            ids = [
                self._id_by_request[req]
                for req in dict.fromkeys(request_ids)
                if req in self._id_by_request
            ]
        self._core.abort(ids)
        requests = [self._metadata[id] for id in ids]
        for request in requests:
            request.status = finished_status
            del self._id_by_request[request.request_id]
            if self.connector is not None:
                self.connector.request_finished_all_groups(request, ())
        return requests

    def get_kv_connector(self) -> "NixlPushConnector | None":
        return self.connector

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        rows, preempted, finished, zero, skip_drafts, receives = self._core.schedule(
            self.pause_state == PauseState.PAUSED_NEW,
            self.pause_state == PauseState.PAUSED_ALL,
        )
        plan = SchedulerOutput.make_empty()
        cached: CachedRequestData = plan.scheduled_cached_reqs
        if self.log_stats:
            timestamp = time.monotonic()
            self._preemptions += len(preempted)
            for id in preempted:
                request = self._metadata[id]
                request.num_preemptions += 1
                request.record_event(EngineCoreEventType.PREEMPTED, timestamp)
        for id, prefill, start, count, output_count, hit, drafts, groups in rows:
            request = self._metadata[id]
            req_id = request.request_id
            blocks = tuple(groups) if groups is not None else None
            if prefill is not None:
                assert blocks is not None
                request.num_computed_tokens = start
                request.replay_start = start if hit else 0
                if hit and request.prefill_stats is not None:
                    request.prefill_stats.set(request.num_prompt_tokens, hit, 0)
                plan.scheduled_new_reqs.append(
                    NewRequestData.from_request(request, blocks, prefill)
                )
                if self.connector is not None:
                    self.connector.update_state_after_alloc(request, _NO_BLOCKS, 0)
                if self.log_stats:
                    request.record_event(EngineCoreEventType.SCHEDULED, timestamp)
                    if self._prefix_enabled:
                        self._prefix_stats.record(
                            num_tokens=len(prefill),
                            num_hits=hit,
                            preempted=request.num_preemptions > 0,
                        )
            else:
                cached.req_ids.append(req_id)
                cached.new_block_ids.append(blocks)
                cached.num_computed_tokens.append(start)
                cached.num_output_tokens.append(output_count)
            plan.num_scheduled_tokens[req_id] = count
            plan.total_num_scheduled_tokens += count
            if drafts:
                plan.scheduled_spec_decode_tokens[req_id] = drafts
        plan.preempted_req_ids = {self._metadata[id].request_id for id in preempted}
        plan.finished_req_ids = {self._metadata.pop(id).request_id for id in finished}
        plan.new_block_ids_to_zero = zero or None
        plan.num_spec_tokens_to_schedule = self.num_spec_tokens
        plan.skip_drafts = skip_drafts
        if self.connector is not None:
            push = self.connector.connector_scheduler
            assert push is not None
            for id, hit, blocks in receives:
                request = self._metadata[id]
                push.stage_receive(request, tuple(blocks))
                self._transfers[request.request_id] = id
                if request.prefill_stats is not None:
                    request.prefill_stats.set(request.num_prompt_tokens, 0, hit)
            plan.kv_connector_metadata = self.connector.build_connector_meta(plan)
        return plan

    def get_grammar_bitmask(self, scheduler_output: SchedulerOutput) -> None:
        return None

    def update_from_output(
        self, scheduler_output: SchedulerOutput, model_runner_output: ModelRunnerOutput
    ) -> dict[int, EngineCoreOutputs]:
        output = model_runner_output
        index = {
            self._id_by_request[req]: i
            for i, req in enumerate(output.req_ids)
            if req in self._id_by_request
        }
        completed = self._core.complete(
            [
                (id, output.sampled_token_ids[i] if output.sampled_token_ids else [])
                for id, i in index.items()
            ]
        )
        clients: dict[int, list[EngineCoreOutput]] = defaultdict(list)
        drafts = scheduler_output.scheduled_spec_decode_tokens
        spec_stats = (
            SpecDecodingStats.new(self.num_spec_tokens)
            if self.log_stats and drafts
            else None
        )
        for id, tokens, finish, offer, published_prefix in completed:
            request = self._metadata[id]
            req_id = request.request_id
            i = index[id]
            if spec_stats is not None and (scheduled := drafts.get(req_id)):
                proposed = output.num_drafted_tokens_per_req
                verified = output.num_verified_tokens_per_req
                spec_stats.observe_draft_stats_per_req(
                    num_draft_tokens=proposed[i]
                    if proposed is not None
                    else len(scheduled),
                    num_verified_tokens=verified[i]
                    if verified is not None
                    else len(scheduled),
                    num_accepted_tokens=len(output.sampled_token_ids[i]) - 1,
                )
            if (
                output.num_nans_in_logits is not None
                and req_id in output.num_nans_in_logits
            ):
                request.num_nans_in_logits = output.num_nans_in_logits[req_id]
            params = request.sampling_params
            assert params is not None
            reason = None
            stop_token = None
            transfer_params = None
            prefill_stats = request.take_prefill_stats()
            if prefill_stats is not None:
                prefill_stats.finalize(published_prefix)
            if finish is not None:
                name, stop_token = finish
                reason = FinishReason.STOP if name == "stop" else FinishReason.LENGTH
                request.status = (
                    RequestStatus.FINISHED_STOPPED
                    if reason == FinishReason.STOP
                    else RequestStatus.FINISHED_LENGTH_CAPPED
                )
                del self._id_by_request[req_id]
                if self.connector is not None:
                    groups = ()
                    if offer is not None:
                        request.num_computed_tokens, blocks = offer
                        groups = tuple(blocks)
                        self._transfers[req_id] = id
                    _, transfer_params = self.connector.request_finished_all_groups(
                        request, groups
                    )
                    if (
                        prefill_stats is not None
                        and transfer_params is not None
                        and transfer_params.get("do_remote_prefill")
                    ):
                        transfer_params["remote_prefill_cached_tokens"] = (
                            prefill_stats.num_cached_tokens
                        )
            clients[request.client_index].append(
                EngineCoreOutput(
                    request_id=req_id,
                    new_token_ids=tokens,
                    new_logprobs=output.logprobs.slice_request(i, len(tokens))
                    if output.logprobs is not None and params.num_logprobs is not None
                    else None,
                    new_prompt_logprobs_tensors=output.prompt_logprobs_dict.get(req_id),
                    prompt_token_id_logprobs=output.prompt_token_id_logprobs_dict.get(
                        req_id
                    ),
                    finish_reason=reason,
                    stop_reason=stop_token,
                    kv_transfer_params=transfer_params,
                    events=request.take_events(),
                    prefill_stats=prefill_stats,
                    trace_headers=request.trace_headers,
                    num_nans_in_logits=request.num_nans_in_logits,
                    new_sampling_mask=output.sampling_masks.slice_request(
                        i, len(tokens)
                    )
                    if output.sampling_masks is not None
                    else None,
                )
            )
        if self.connector is not None:
            self._complete_transfers(output.kv_connector_output, clients)
        result = {
            client: EngineCoreOutputs(outputs=outs) for client, outs in clients.items()
        }
        if (stats := self.make_stats()) is not None:
            stats.spec_decoding_stats = spec_stats
            stats.cudagraph_stats = output.cudagraph_stats
            stats.iteration_records = output.iteration_records
            if (
                output.kv_connector_output is not None
                and (transfer_stats := output.kv_connector_output.kv_connector_stats)
                is not None
            ):
                stats.kv_connector_stats = transfer_stats.to_dict()
            target = next(iter(result.values()), None)
            if target is None:
                result[0] = target = EngineCoreOutputs()
            target.scheduler_stats = stats
        return result

    def _complete_transfers(
        self,
        output: KVConnectorOutput | None,
        clients: dict[int, list[EngineCoreOutput]],
    ) -> None:
        assert self.connector is not None
        if output is None:
            return
        self.connector.update_connector_output(output)
        received, sent = [], []
        for req_id in output.finished_recving or ():
            if (id := self._transfers.pop(req_id, None)) is not None:
                ok = req_id not in output.failed_recving
                received.append((id, ok))
                if (
                    not ok
                    and (request := self._metadata.get(id)) is not None
                    and request.prefill_stats is not None
                ):
                    request.prefill_stats.set(request.num_prompt_tokens, 0, 0)
        for req_id in output.finished_sending or ():
            if (id := self._transfers.pop(req_id, None)) is not None:
                sent.append(id)
        if not received and not sent:
            return
        for id in self._core.transfer_events(received, sent):
            request = self._metadata[id]
            request.status = RequestStatus.FINISHED_ERROR
            self.connector.request_finished_all_groups(request, ())
            del self._id_by_request[request.request_id]
            clients[request.client_index].append(
                EngineCoreOutput(
                    request_id=request.request_id,
                    new_token_ids=[],
                    finish_reason=FinishReason.ERROR,
                    events=request.take_events(),
                    trace_headers=request.trace_headers,
                )
            )

    def update_draft_token_ids(self, draft_token_ids: DraftTokenIds) -> None:
        self._core.set_drafts(
            [
                (self._id_by_request[req], drafts)
                for req, drafts in zip(
                    draft_token_ids.req_ids, draft_token_ids.draft_token_ids
                )
                if req in self._id_by_request
            ]
        )

    def update_draft_token_ids_in_output(
        self, draft_token_ids: DraftTokenIds, scheduler_output: SchedulerOutput
    ) -> None:
        raise NotImplementedError(
            "Only asynchronous schedulers update drafts in output"
        )

    def get_request_counts(self) -> tuple[int, int]:
        running, waiting, _ = self._core.counts()
        return running, waiting

    def get_num_unfinished_requests(self) -> int:
        return self._core.unfinished(
            self.pause_state == PauseState.PAUSED_NEW,
            self.pause_state == PauseState.PAUSED_ALL,
        )

    def has_requests(self) -> bool:
        return super().has_requests() or (
            self.connector is not None and self.connector.has_pending_push_work()
        )

    def has_finished_requests(self) -> bool:
        return self._core.counts()[2]

    def get_kv_cache_usage(self) -> float:
        return self._core.cache_usage()

    @property
    def pause_state(self) -> PauseState:
        return self._pause_state

    def set_pause_state(self, pause_state: PauseState) -> None:
        self._pause_state = pause_state

    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        reset = self._core.reset_cache(reset_running_requests)
        self._prefix_stats.reset |= reset
        return reset

    def reset_encoder_cache(self) -> None:
        pass

    def make_stats(self) -> SchedulerStats | None:
        if not self.log_stats:
            return None
        running, waiting = self.get_request_counts()
        preemptions, self._preemptions = self._preemptions, 0
        prefix_stats, self._prefix_stats = self._prefix_stats, PrefixCacheStats()
        return SchedulerStats(
            num_running_reqs=running,
            num_waiting_reqs=waiting,
            num_preempted_reqs=preemptions,
            kv_cache_usage=self.get_kv_cache_usage(),
            prefix_cache_stats=prefix_stats,
        )

    def shutdown(self) -> None:
        self._core.abort(list(self._id_by_request.values()))
        self._id_by_request.clear()
        self._metadata.clear()
        if self.connector is not None:
            self.connector.shutdown()
