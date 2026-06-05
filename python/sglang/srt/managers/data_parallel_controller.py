# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""A controller that dispatches requests to multiple data parallel workers."""

import faulthandler
import copy
import logging
import multiprocessing as mp
import signal
import threading
import time
from enum import Enum, auto
from typing import Callable, List, Optional, Tuple

import psutil
import setproctitle
import zmq

from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import compute_dp_attention_world_info
from sglang.srt.managers.io_struct import (
    ActiveRanksOutput,
    BlockReqInput,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
    WatchLoadUpdateReq,
)
from sglang.srt.managers.schedule_batch import Req, RequestStage
from sglang.srt.managers.scheduler import run_scheduler_process
from sglang.srt.metrics.cpu_monitor import start_cpu_monitor_thread
from sglang.srt.server_args import (
    DP_ATTENTION_HANDSHAKE_PORT_DELTA,
    PortArgs,
    ServerArgs,
)
from sglang.srt.tracing.trace import (
    process_tracing_init,
    trace_get_proc_propagate_context,
    trace_set_proc_propagate_context,
    trace_set_thread_info,
    trace_slice_end,
    trace_slice_start,
)
from sglang.srt.utils import numa_utils
from sglang.srt.utils.common import (
    bind_port,
    configure_ipv6,
    configure_logger,
    get_zmq_socket,
    kill_itself_when_parent_died,
    maybe_reindex_device_id,
)
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from sglang.srt.utils.watchdog import Watchdog
from sglang.utils import TypeBasedDispatcher, get_exception_traceback

logger = logging.getLogger(__name__)


class LoadBalanceMethod(Enum):
    """Load balance method."""

    ROUND_ROBIN = auto()
    FOLLOW_BOOTSTRAP_ROOM = auto()
    TOTAL_REQUESTS = auto()
    TOTAL_TOKENS = auto()
    THRESH_DPLB = auto()
    SBS = auto()
    GRAHAM_LB = auto()

    @classmethod
    def from_str(cls, method: str):
        method = method.upper()
        try:
            return cls[method]
        except KeyError as exc:
            raise ValueError(f"Invalid load balance method: {method}") from exc


class DPBudget:
    def __init__(self, dp_size: int):
        self.dp_size = dp_size
        self.total_requests = [0] * dp_size
        self.total_tokens = [0] * dp_size
        self.max_seq_lens = [0] * dp_size
        self.padded_bss = [-1] * dp_size
        self.pending_requests = [0] * dp_size
        self.pending_tokens = [0] * dp_size
        self.pending_max_seq_lens = [0] * dp_size
        self.lookahead_arrival_rate = None
        self.lookahead_window_size = 1
        self.use_lookahead_projected_concurrency = False

        # THRESH_DPLB parameters
        self.t = 52  # Threshold
        self.alpha_pre = 1.4455e-6
        self.alpha_post = 1.4229e-6
        self.beta = 0.1234
        self.lambda_val = 1.0
        self.epsilon = 1e-9  # Avoid division by zero

        # GRAHAM_LB parameters (graham_linear, Qwen3-30B-A3B on A800)
        # Calibrated with the real seq_lens distribution from Mooncake total_tokens_20000 (holdout MAPE 2.691%)
        self.graham_alpha1 = 8.072246e-07   # ms / token  (L_sum term)
        self.graham_alpha2 = 1.170087e-05   # ms / token  (L_max term)
        self.graham_alpha3 = 7.794456e-04   # ms / request (BS term)
        self.graham_c0     = 1.187949e-02  # ms           (fixed overhead)

    def update_budget(self, load_update: WatchLoadUpdateReq):
        """Update the budget."""
        for load in load_update.loads:
            self.total_requests[load.dp_rank] = load.num_reqs
            self.total_tokens[load.dp_rank] = load.num_tokens
            self.max_seq_lens[load.dp_rank] = load.max_seq_len
            self.padded_bss[load.dp_rank] = load.padded_bs
            self.pending_requests[load.dp_rank] = 0
            self.pending_tokens[load.dp_rank] = 0
            self.pending_max_seq_lens[load.dp_rank] = 0

    @staticmethod
    def get_input_len(req: Req = None) -> int:
        if req is None:
            return 0
        input_ids = getattr(req, "input_ids", None)
        if input_ids is not None:
            return len(input_ids)
        origin_input_ids = getattr(req, "origin_input_ids", None)
        if origin_input_ids is not None:
            return len(origin_input_ids)
        return 0

    @staticmethod
    def get_original_dispatch_input_len(req: Req = None) -> int:
        if req and hasattr(req, "input_ids"):
            return len(req.input_ids)
        return 0

    def get_projected_requests(self, dp_rank: int) -> int:
        return self.total_requests[dp_rank] + self.pending_requests[dp_rank]

    def get_projected_tokens(self, dp_rank: int) -> int:
        return self.total_tokens[dp_rank] + self.pending_tokens[dp_rank]

    def get_projected_max_seq_len(self, dp_rank: int) -> int:
        return max(self.max_seq_lens[dp_rank], self.pending_max_seq_lens[dp_rank])

    def get_effective_bs(self, dp_rank: int) -> int:
        padded_bs = self.padded_bss[dp_rank]
        if padded_bs > 0:
            return max(self.total_requests[dp_rank], padded_bs)
        return self.total_requests[dp_rank]

    def get_threshold_phase_bs(self) -> int:
        if self.use_lookahead_projected_concurrency:
            if not self.total_requests:
                return 0
            return max(self.get_effective_bs(i) for i in range(self.dp_size))
        return (
            max(self.padded_bss)
            if self.padded_bss and max(self.padded_bss) > 0
            else 0
        )

    def dispatch(
        self,
        method: LoadBalanceMethod,
        req: Req = None,
        *,
        update_max_seq_len: bool = False,
    ):
        if method == LoadBalanceMethod.TOTAL_REQUESTS:
            target_rank = self.total_requests.index(min(self.total_requests))
        elif method == LoadBalanceMethod.TOTAL_TOKENS:
            # Use total_requests as a tie-breaker when total_tokens are equal
            target_rank = min(
                range(self.dp_size),
                key=lambda i: (self.total_tokens[i], self.total_requests[i]),
            )
        elif method == LoadBalanceMethod.THRESH_DPLB:
            target_rank = self._dispatch_threshdplb(req)
        elif method == LoadBalanceMethod.GRAHAM_LB:
            target_rank = self._dispatch_graham_lb(req)
        elif method == LoadBalanceMethod.SBS:
            target_rank = self._dispatch_sbs(req)
        else:
            return None

        # Heuristic update: increment both total_requests and total_tokens
        self.total_requests[target_rank] += 1
        input_len = (
            self.get_input_len(req)
            if self.use_lookahead_projected_concurrency
            else self.get_original_dispatch_input_len(req)
        )
        if input_len:
            self.total_tokens[target_rank] += input_len
            if update_max_seq_len:
                self.max_seq_lens[target_rank] = max(
                    self.max_seq_lens[target_rank], input_len
                )
        return target_rank

    def dispatch_window(
        self, method: LoadBalanceMethod, reqs: List[Req]
    ) -> List[Tuple[Req, int]]:
        projected_budget = copy.copy(self)
        projected_budget.total_requests = [
            self.get_projected_requests(i) for i in range(self.dp_size)
        ]
        projected_budget.total_tokens = [
            self.get_projected_tokens(i) for i in range(self.dp_size)
        ]
        projected_budget.max_seq_lens = [
            self.get_projected_max_seq_len(i) for i in range(self.dp_size)
        ]
        projected_budget.padded_bss = self.padded_bss.copy()
        projected_budget.pending_requests = [0] * self.dp_size
        projected_budget.pending_tokens = [0] * self.dp_size
        projected_budget.pending_max_seq_lens = [0] * self.dp_size
        projected_budget.use_lookahead_projected_concurrency = True
        base_requests = projected_budget.total_requests.copy()
        base_tokens = projected_budget.total_tokens.copy()

        sorted_reqs = sorted(reqs, key=self.get_input_len, reverse=True)
        assignments = []
        assigned_max_seq_lens = [0] * self.dp_size
        for req in sorted_reqs:
            target_rank = projected_budget.dispatch(
                method, req, update_max_seq_len=True
            )
            assignments.append((req, target_rank))
            assigned_max_seq_lens[target_rank] = max(
                assigned_max_seq_lens[target_rank], self.get_input_len(req)
            )

        for i in range(self.dp_size):
            self.pending_requests[i] += (
                projected_budget.total_requests[i] - base_requests[i]
            )
            self.pending_tokens[i] += projected_budget.total_tokens[i] - base_tokens[i]
            self.pending_max_seq_lens[i] = max(
                self.pending_max_seq_lens[i], assigned_max_seq_lens[i]
            )
        return assignments

    def update_lookahead_window_size(
        self,
        collected_count: int,
        elapsed_s: float,
        min_size: int,
        max_size: int,
        ewma_alpha: float,
        gamma: float,
    ) -> int:
        min_size = max(1, min_size)
        max_size = max(min_size, max_size)

        if collected_count <= 0 or elapsed_s <= 0:
            self.lookahead_window_size = min(
                max(self.lookahead_window_size, min_size), max_size
            )
            return self.lookahead_window_size

        instant_rate = collected_count / elapsed_s
        if self.lookahead_arrival_rate is None:
            self.lookahead_arrival_rate = instant_rate
        else:
            self.lookahead_arrival_rate = (
                ewma_alpha * instant_rate
                + (1.0 - ewma_alpha) * self.lookahead_arrival_rate
            )

        next_size = min_size + int(gamma * self.lookahead_arrival_rate)
        self.lookahead_window_size = min(max(next_size, min_size), max_size)
        return self.lookahead_window_size

    def _dispatch_threshdplb(self, req: Req):
        """THRESH_DPLB scheduling method with phase-aware dispatch.

        Before threshold: score = alpha_pre * (total_tokens + input_len) + lambda / max(t - 1 - requests, 0) + epsilon
        After threshold: score = alpha_post * total_tokens * (1 + beta * IF)
        where IF = max_seq_len / mean_seq_len - 1 and mean_seq_len = total_tokens / num_requests
        """
        # Get input_len for the current request
        input_len = (
            self.get_input_len(req)
            if self.use_lookahead_projected_concurrency
            else self.get_original_dispatch_input_len(req)
        )

        phase_bs = self.get_threshold_phase_bs()

        if phase_bs < self.t:
            # ===== Before threshold =====
            # score = alpha_pre * (total_tokens + input_len) + lambda / (max(t - 1 - requests, 0) + epsilon)
            best_rank = None
            min_score = float('inf')

            for i in range(self.dp_size):
                candidate_bs = (
                    self.get_effective_bs(i)
                    if self.use_lookahead_projected_concurrency
                    else self.total_requests[i]
                )
                denom = max(self.t - 1 - candidate_bs, 0) + self.epsilon
                score = self.alpha_pre * (self.total_tokens[i] + input_len) + \
                        self.lambda_val / denom

                if score < min_score:
                    min_score = score
                    best_rank = i

            return best_rank
        else:
            # ===== After threshold =====
            # 1. Compute the current score for each DP rank
            # mean_seq_len = total_tokens / num_requests (average sequence length of this rank's batch)
            current_scores = []
            for i in range(self.dp_size):
                mean_seq_len = self.total_tokens[i] / self.total_requests[i] if self.total_requests[i] > 0 else 1
                IF = (self.max_seq_lens[i] / mean_seq_len) - 1 if mean_seq_len > 0 else 0
                score = self.alpha_post * self.total_tokens[i] * (1 + self.beta * IF)
                current_scores.append(score)

            # 2. Record the maximum load score and its corresponding DP rank
            max_score = max(current_scores)
            max_score_rank = current_scores.index(max_score)

            # 3. Iterate over every DP rank, assuming the new request is assigned to it
            best_rank = None
            min_max_load = float('inf')
            best_requests = float('inf')  # Used as a tie-breaker

            for candidate in range(self.dp_size):
                # Simulate assigning the request to this candidate
                new_tokens = self.total_tokens[candidate] + input_len
                new_requests = self.total_requests[candidate] + 1
                new_max_seq = max(self.max_seq_lens[candidate], input_len)

                # Compute the candidate's new mean_seq_len and IF
                new_mean_seq = new_tokens / new_requests if new_requests > 0 else 1
                new_IF = (new_max_seq / new_mean_seq) - 1 if new_mean_seq > 0 else 0
                new_score = self.alpha_post * new_tokens * (1 + self.beta * new_IF)

                # Compute the maximum load in this scenario
                # Scores of other ranks stay unchanged (mean_seq_len is rank-local)
                if candidate == max_score_rank:
                    # The original max-load rank changed, so recompute the maximum
                    scenario_max_load = max(new_score, max(s for j, s in enumerate(current_scores) if j != candidate))
                else:
                    scenario_max_load = max(new_score, max_score)

                # Choose the minimum max load; tie-break by the lowest concurrency
                if scenario_max_load < min_max_load or \
                   (scenario_max_load == min_max_load and self.total_requests[candidate] < best_requests):
                    min_max_load = scenario_max_load
                    best_rank = candidate
                    best_requests = self.total_requests[candidate]

            return best_rank

    def _dispatch_graham_lb(self, req: Req):
        """GRAHAM_LB scheduling method: same as THRESH_DPLB before the threshold.
        After the threshold, use the graham_linear formula to estimate decode latency as the load score:
          score = α₁·L_sum + α₂·L_max + α₃·BS + c₀
        Choose the rank that minimizes the global maximum load (minimax).
        """
        input_len = (
            self.get_input_len(req)
            if self.use_lookahead_projected_concurrency
            else self.get_original_dispatch_input_len(req)
        )

        phase_bs = self.get_threshold_phase_bs()

        if phase_bs < self.t:
            # ===== Before threshold: same as THRESH_DPLB =====
            best_rank = None
            min_score = float("inf")
            for i in range(self.dp_size):
                candidate_bs = (
                    self.get_effective_bs(i)
                    if self.use_lookahead_projected_concurrency
                    else self.total_requests[i]
                )
                denom = max(self.t - 1 - candidate_bs, 0) + self.epsilon
                score = self.alpha_pre * (self.total_tokens[i] + input_len) + \
                        self.lambda_val / denom
                if score < min_score:
                    min_score = score
                    best_rank = i
            return best_rank
        else:
            # ===== After threshold: graham_linear minimax =====
            def graham_score(l_sum, l_max, bs):
                return (self.graham_alpha1 * l_sum +
                        self.graham_alpha2 * l_max +
                        self.graham_alpha3 * bs +
                        self.graham_c0)

            current_scores = [
                graham_score(
                    self.total_tokens[i],
                    self.max_seq_lens[i],
                    self.total_requests[i],
                )
                for i in range(self.dp_size)
            ]
            max_score = max(current_scores)
            max_score_rank = current_scores.index(max_score)

            best_rank = None
            min_max_load = float("inf")
            best_requests = float("inf")

            for candidate in range(self.dp_size):
                new_l_sum = self.total_tokens[candidate] + input_len
                new_l_max = max(self.max_seq_lens[candidate], input_len)
                new_bs    = self.total_requests[candidate] + 1
                new_score = graham_score(new_l_sum, new_l_max, new_bs)

                if candidate == max_score_rank:
                    others = (s for j, s in enumerate(current_scores) if j != candidate)
                    scenario_max = max(new_score, max(others, default=0.0))
                else:
                    scenario_max = max(new_score, max_score)

                if scenario_max < min_max_load or (
                    scenario_max == min_max_load
                    and self.total_requests[candidate] < best_requests
                ):
                    min_max_load = scenario_max
                    best_rank = candidate
                    best_requests = self.total_requests[candidate]

            return best_rank

    def _dispatch_sbs(self, req: Req):
        """SBS scheduling method: choose the rank with the fewest requests first, then the fewest tokens on ties."""
        target_rank = min(
            range(self.dp_size),
            key=lambda i: (self.total_requests[i], self.total_tokens[i]),
        )
        return target_rank


class DataParallelController:
    """A controller that dispatches requests to multiple data parallel workers."""

    def __init__(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
        run_scheduler_process_func: Callable,
    ) -> None:
        # Parse args
        self.server_args = server_args
        self.port_args = port_args
        self.load_balance_method = LoadBalanceMethod.from_str(
            server_args.load_balance_method
        )
        self.run_scheduler_process_func = run_scheduler_process_func

        # For DP balance
        self.global_balance_id = 0

        # Init inter-process communication
        self.context = zmq.Context(1 + server_args.dp_size)
        if server_args.node_rank == 0:
            self.recv_from_tokenizer = get_zmq_socket(
                self.context, zmq.PULL, port_args.scheduler_input_ipc_name, False
            )

        # Dispatch method
        self.round_robin_counter = 0
        dispatch_lookup = {
            LoadBalanceMethod.ROUND_ROBIN: self.round_robin_scheduler,
            LoadBalanceMethod.FOLLOW_BOOTSTRAP_ROOM: self.follow_bootstrap_room_scheduler,
            LoadBalanceMethod.TOTAL_REQUESTS: self.total_requests_scheduler,
            LoadBalanceMethod.TOTAL_TOKENS: self.total_tokens_scheduler,
            LoadBalanceMethod.THRESH_DPLB: self.threshdplb_scheduler,
            LoadBalanceMethod.SBS: self.sbs_scheduler,
            LoadBalanceMethod.GRAHAM_LB: self.graham_lb_scheduler,
        }
        self.dispatching = dispatch_lookup[self.load_balance_method]

        # Load balance budget
        self.dp_budget = DPBudget(server_args.dp_size)
        self.dp_lookahead_window_min_size = server_args.dp_lookahead_window_min_size
        self.dp_lookahead_window_max_size = (
            server_args.dp_lookahead_window_max_size
            if server_args.dp_lookahead_window_max_size is not None
            else max(1, 3 * server_args.dp_size)
        )
        self.dp_lookahead_window_ewma_alpha = (
            server_args.dp_lookahead_window_ewma_alpha
        )
        self.dp_lookahead_window_gamma = server_args.dp_lookahead_window_gamma
        self.dp_budget.lookahead_window_size = self.dp_lookahead_window_min_size
        self.dp_lookahead_window_enabled = (
            server_args.enable_dp_lookahead_window
            and self.load_balance_method
            in (
                LoadBalanceMethod.TOTAL_REQUESTS,
                LoadBalanceMethod.TOTAL_TOKENS,
                LoadBalanceMethod.THRESH_DPLB,
                LoadBalanceMethod.SBS,
                LoadBalanceMethod.GRAHAM_LB,
            )
        )
        if (
            server_args.enable_dp_lookahead_window
            and not self.dp_lookahead_window_enabled
        ):
            logger.warning(
                "Adaptive DP lookahead window is only applied to load-balance "
                "methods that use DP budget state. Current method=%s.",
                server_args.load_balance_method,
            )

        # To protect changing env vars to set CUDA_VISIBLE_DEVICES.
        self.env_lock = threading.Lock()

        # Launch data parallel workers
        self.scheduler_procs = []
        self.workers: List[zmq.Socket] = [None] * server_args.dp_size
        self.status: List[bool] = [True] * server_args.dp_size

        if server_args.enable_dp_attention:
            self.launch_dp_attention_schedulers(server_args, port_args)
            self.control_message_step = server_args.tp_size
        else:
            self.launch_dp_schedulers(server_args, port_args)
            self.control_message_step = 1

        self.init_dispatcher()

        self.soft_watchdog = Watchdog.create(
            debug_name="DataParallelController",
            watchdog_timeout=server_args.soft_watchdog_timeout,
            soft=True,
            test_stuck_time=envs.SGLANG_TEST_STUCK_DP_CONTROLLER.get(),
        )

        if server_args.enable_metrics:
            start_cpu_monitor_thread("data_parallel_controller")

    def send_to_all_workers(self, obj):
        for i, worker in enumerate(self.workers):
            if self.status[i]:
                worker.send_pyobj(obj)

    def send_control_message(self, obj):
        # Send control messages to first worker of tp group
        for worker in self.workers[:: self.control_message_step]:
            worker.send_pyobj(obj)

    def handle_load_update_req(self, obj):
        self.dp_budget.update_budget(obj)

    def update_active_ranks(self, ranks: ActiveRanksOutput):
        self.status = ranks.status

    def dispatching_with_trace(self, req: Req):
        self._dispatch_trace_start(req)
        self.dispatching(req)
        self._dispatch_trace_end(req)

    def _dispatch_trace_start(self, req: Req):
        if self.server_args.enable_trace:
            trace_set_proc_propagate_context(req.rid, req.trace_context)
            trace_slice_start(RequestStage.DC_DISPATCH, req.rid)
            req.trace_context = trace_get_proc_propagate_context(req.rid)

    def _dispatch_trace_end(self, req: Req):
        if self.server_args.enable_trace:
            trace_slice_end(RequestStage.DC_DISPATCH, req.rid, thread_finish_flag=True)

    @staticmethod
    def _is_lookahead_request(obj) -> bool:
        return isinstance(obj, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput))

    @staticmethod
    def _lookahead_collection_elapsed(first_request_time_s: float, now_s: float) -> float:
        return max(now_s - first_request_time_s, 0.0)

    def _maybe_set_default_bootstrap_room(self, req: Req):
        if not hasattr(req, "bootstrap_room"):
            return
        if (
            req.bootstrap_room is None
            and self.server_args.disaggregation_decode_enable_fake_auto
        ):
            req.bootstrap_room = self.round_robin_counter
            self.round_robin_counter = (self.round_robin_counter + 1) % len(
                self.workers
            )

    def _dispatch_lookahead_window(self, window: List[Req]):
        dispatchable_reqs = []
        for req in window:
            if getattr(req, "data_parallel_rank", None) is not None:
                self._dispatch_trace_start(req)
                self.maybe_external_dp_rank_routing(req)
                self._dispatch_trace_end(req)
                continue
            self._maybe_set_default_bootstrap_room(req)
            dispatchable_reqs.append(req)

        for req, target_worker in self.dp_budget.dispatch_window(
            self.load_balance_method, dispatchable_reqs
        ):
            self._dispatch_trace_start(req)
            self.workers[target_worker].send_pyobj(req)
            self._dispatch_trace_end(req)

    def init_dispatcher(self):
        self._request_dispatcher = TypeBasedDispatcher(
            [
                (TokenizedGenerateReqInput, self.dispatching_with_trace),
                (TokenizedEmbeddingReqInput, self.dispatching_with_trace),
                (BlockReqInput, self.send_to_all_workers),
                (WatchLoadUpdateReq, self.handle_load_update_req),
                (ActiveRanksOutput, self.update_active_ranks),
            ]
        )
        self._request_dispatcher.add_fallback_fn(self.send_control_message)

    def launch_dp_schedulers(self, server_args, port_args):
        base_gpu_id = 0

        threads = []
        sockets = []
        ready_events = []
        for dp_rank in range(server_args.dp_size):
            tmp_port_args = PortArgs.init_new(server_args)
            tmp_port_args.tokenizer_ipc_name = port_args.tokenizer_ipc_name
            tmp_port_args.detokenizer_ipc_name = port_args.detokenizer_ipc_name

            # This port is checked free in PortArgs.init_new.
            # We hold it first so that the next dp worker gets a different port
            sockets.append(bind_port(tmp_port_args.nccl_port))

            ready_event = threading.Event()
            ready_events.append(ready_event)

            # Create a thread for each worker
            thread = threading.Thread(
                target=self.launch_tensor_parallel_group_thread,
                args=(server_args, tmp_port_args, base_gpu_id, dp_rank, ready_event),
            )
            threads.append(thread)
            base_gpu_id += (
                server_args.tp_size * server_args.pp_size * server_args.gpu_id_step
            )

            if server_args.node_rank == 0:
                self.workers[dp_rank] = get_zmq_socket(
                    self.context,
                    zmq.PUSH,
                    tmp_port_args.scheduler_input_ipc_name,
                    True,
                )

        # Free all sockets before starting the threads to launch TP workers
        for sock in sockets:
            sock.close()

        # Start all threads
        for thread in threads:
            thread.start()
        for event in ready_events:
            event.wait()

    def launch_tensor_parallel_group_thread(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
        base_gpu_id: int,
        dp_rank: int,
        ready_event: threading.Event,
    ):
        self.launch_tensor_parallel_group(server_args, port_args, base_gpu_id, dp_rank)
        ready_event.set()

        # This thread cannot be closed because otherwise the `kill_itself_when_parent_died`
        # function in scheduler.py will kill the scheduler.
        while True:
            time.sleep(30 * 24 * 3600)

    def _broadcast_worker_ports(
        self, server_args: ServerArgs, worker_ports: Optional[List[int]] = None
    ) -> List[int]:
        """Broadcast worker ports from node 0 to all other nodes.

        Node 0 acts as the server, waiting for all other nodes to connect and
        sending them the pre-allocated worker ports. Other nodes act as clients,
        connecting to node 0 to receive their copy of the worker ports.

        Args:
            server_args: Server arguments containing node configuration.
            worker_ports: Pre-allocated worker ports to broadcast.

        Returns:
            List of worker ports (same on all nodes after broadcast).
        """
        # Determine the endpoint for inter-node communication
        if server_args.dist_init_addr is None:
            endpoint = f"tcp://127.0.0.1:{server_args.port + DP_ATTENTION_HANDSHAKE_PORT_DELTA}"
        elif server_args.dist_init_addr.startswith("["):  # ipv6 address
            port, host = configure_ipv6(server_args.dist_init_addr)
            endpoint = f"tcp://{host}:{int(port) + DP_ATTENTION_HANDSHAKE_PORT_DELTA}"
        else:
            host, port = server_args.dist_init_addr.split(":")
            endpoint = f"tcp://{host}:{int(port) + DP_ATTENTION_HANDSHAKE_PORT_DELTA}"

        if server_args.node_rank == 0:
            # Node 0: Broadcast worker ports to all other nodes
            return self._broadcast_ports_as_server(
                endpoint, server_args.nnodes - 1, worker_ports
            )
        else:
            # Other nodes: Receive worker ports from node 0
            return self._receive_ports_as_client(endpoint, server_args.node_rank)

    def _broadcast_ports_as_server(
        self, endpoint: str, expected_clients: int, worker_ports: List[int]
    ) -> List[int]:
        """Broadcast worker ports to all client nodes."""
        logger.debug(f"Broadcasting worker ports to {expected_clients} client nodes")
        logger.debug(f"Worker ports: {worker_ports}")

        rep_socket = get_zmq_socket(self.context, zmq.REP, endpoint, True)

        try:
            connected_clients = 0
            while connected_clients < expected_clients:
                # Wait for client handshake
                client_rank = rep_socket.recv().decode()
                logger.debug(f"Received handshake from node {client_rank}")

                # Send worker ports to client
                rep_socket.send_pyobj(worker_ports)
                connected_clients += 1
                logger.debug(
                    f"Sent worker ports to {connected_clients}/{expected_clients} nodes"
                )

            logger.debug("Worker port broadcast completed")
            return worker_ports
        finally:
            rep_socket.close()

    def _receive_ports_as_client(self, endpoint: str, node_rank: int) -> List[int]:
        """Receive worker ports from the server node."""
        logger.debug(f"Connecting to node 0 to receive worker ports")

        req_socket = get_zmq_socket(self.context, zmq.REQ, endpoint, False)
        req_socket.setsockopt(zmq.RCVTIMEO, 600 * 1000)  # 10 minute timeout
        req_socket.setsockopt(zmq.SNDTIMEO, 600 * 1000)

        try:
            # Send handshake with our node rank
            req_socket.send(str(node_rank).encode())

            # Receive worker ports
            worker_ports = req_socket.recv_pyobj()
            logger.debug(f"Received {len(worker_ports)} worker ports from node 0")
            return worker_ports
        except zmq.Again:
            logger.error("Timeout waiting for worker ports from node 0")
            raise RuntimeError(
                "Failed to receive worker ports from node 0 within timeout"
            )
        finally:
            req_socket.close()

    def launch_dp_attention_schedulers(
        self, server_args: ServerArgs, port_args: PortArgs
    ):
        # Pre-allocate worker ports on node 0 to avoid conflicts
        worker_ports = []
        if server_args.node_rank == 0:
            for dp_rank in range(server_args.dp_size):
                port_and_socket = get_zmq_socket(self.context, zmq.PUSH)
                worker_ports.append(port_and_socket[0])
                self.workers[dp_rank] = port_and_socket[1]
                logger.debug(f"Assigned port {port_and_socket[0]} to worker {dp_rank}")

        broadcasted_ports = self._broadcast_worker_ports(
            server_args, worker_ports if worker_ports else None
        )
        self.launch_tensor_parallel_group(
            server_args, port_args, 0, None, broadcasted_ports
        )

    def launch_tensor_parallel_group(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
        base_gpu_id: int,
        dp_rank: Optional[int],
        worker_ports: Optional[List[int]] = None,
    ):
        if not server_args.enable_dp_attention:
            logger.info(f"Launch DP{dp_rank} starting at GPU #{base_gpu_id}.")

        memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=server_args.enable_memory_saver
        )

        scheduler_pipe_readers = []

        pp_size_per_node = max(server_args.pp_size // server_args.nnodes, 1)
        nnodes_per_pp_rank = max(server_args.nnodes // server_args.pp_size, 1)
        pp_rank_range = range(
            pp_size_per_node * (server_args.node_rank // nnodes_per_pp_rank),
            pp_size_per_node * (server_args.node_rank // nnodes_per_pp_rank + 1),
        )

        nnodes_per_tp_group = nnodes_per_pp_rank
        tp_size_per_node = server_args.tp_size // nnodes_per_tp_group
        tp_rank_range = range(
            tp_size_per_node * (server_args.node_rank % nnodes_per_tp_group),
            tp_size_per_node * (server_args.node_rank % nnodes_per_tp_group + 1),
        )

        for pp_rank in pp_rank_range:
            for tp_rank in tp_rank_range:
                rank_port_args = port_args

                if server_args.enable_dp_attention:
                    # dp attention has different sharding logic
                    _, _, dp_rank = compute_dp_attention_world_info(
                        server_args.enable_dp_attention,
                        tp_rank,
                        server_args.tp_size,
                        server_args.dp_size,
                    )
                    # compute zmq ports for this dp rank
                    rank_port_args = PortArgs.init_new(
                        server_args, dp_rank, worker_ports
                    )
                    # Data parallelism reuses the tensor parallelism group,
                    # so all dp ranks should use the same nccl port.
                    rank_port_args.nccl_port = port_args.nccl_port

                reader, writer = mp.Pipe(duplex=False)
                gpu_id = (
                    server_args.base_gpu_id
                    + base_gpu_id
                    + ((pp_rank % pp_size_per_node) * tp_size_per_node)
                    + (tp_rank % tp_size_per_node) * server_args.gpu_id_step
                )
                moe_ep_rank = tp_rank // (server_args.tp_size // server_args.ep_size)
                with self.env_lock, maybe_reindex_device_id(gpu_id) as gpu_id:
                    proc = mp.Process(
                        target=self.run_scheduler_process_func,
                        args=(
                            server_args,
                            rank_port_args,
                            gpu_id,
                            tp_rank,
                            moe_ep_rank,
                            pp_rank,
                            dp_rank,
                            writer,
                        ),
                    )
                    with memory_saver_adapter.configure_subprocess(), numa_utils.configure_subprocess(
                        server_args, gpu_id
                    ):
                        proc.start()
                self.scheduler_procs.append(proc)
                scheduler_pipe_readers.append(reader)

        # Wait for model to finish loading
        scheduler_info = []
        for i in range(len(scheduler_pipe_readers)):
            scheduler_info.append(scheduler_pipe_readers[i].recv())

        self.max_total_num_tokens = scheduler_info[0]["max_total_num_tokens"]
        self.max_req_input_len = scheduler_info[0]["max_req_input_len"]

    def maybe_external_dp_rank_routing(self, req: Req):
        if req.data_parallel_rank is not None:
            logger.debug(f"Direct routing to DP rank {req.data_parallel_rank}")
            self.workers[req.data_parallel_rank].send_pyobj(req)
            return True
        return False

    def round_robin_scheduler(self, req: Req):
        if self.maybe_external_dp_rank_routing(req):
            return

        while True:
            if self.status[self.round_robin_counter]:
                logger.debug(f"Choose worker {self.round_robin_counter}")
                # Set default bootstrap_room if in FAKE auto mode and room is None
                if (
                    req.bootstrap_room is None
                    and self.server_args.disaggregation_decode_enable_fake_auto
                ):
                    req.bootstrap_room = self.round_robin_counter
                self.workers[self.round_robin_counter].send_pyobj(req)
                self.round_robin_counter = (self.round_robin_counter + 1) % len(
                    self.workers
                )
                break
            self.round_robin_counter = (self.round_robin_counter + 1) % len(
                self.workers
            )

    def follow_bootstrap_room_scheduler(self, req: Req):
        if self.maybe_external_dp_rank_routing(req):
            return

        # Set default bootstrap_room if in FAKE auto mode and room is None
        if (
            req.bootstrap_room is None
            and self.server_args.disaggregation_decode_enable_fake_auto
        ):
            req.bootstrap_room = self.round_robin_counter
            self.round_robin_counter = (self.round_robin_counter + 1) % len(
                self.workers
            )

        assert req.bootstrap_room is not None, (
            "req.bootstrap_room should not be None. Do not send requests directly to "
            "prefill or decode instances; send to the router instead."
        )
        target_rank = req.bootstrap_room % len(self.workers)
        self.workers[target_rank].send_pyobj(req)

    def total_requests_scheduler(self, req: Req):
        if self.maybe_external_dp_rank_routing(req):
            return
        # Set default bootstrap_room if in FAKE auto mode and room is None
        if (
            req.bootstrap_room is None
            and self.server_args.disaggregation_decode_enable_fake_auto
        ):
            req.bootstrap_room = self.round_robin_counter
            self.round_robin_counter = (self.round_robin_counter + 1) % len(
                self.workers
            )
        target_worker = self.dp_budget.dispatch(LoadBalanceMethod.TOTAL_REQUESTS)
        self.workers[target_worker].send_pyobj(req)

    def total_tokens_scheduler(self, req: Req):
        if self.maybe_external_dp_rank_routing(req):
            return
        # Set default bootstrap_room if in FAKE auto mode and room is None
        if (
            req.bootstrap_room is None
            and self.server_args.disaggregation_decode_enable_fake_auto
        ):
            req.bootstrap_room = self.round_robin_counter
            self.round_robin_counter = (self.round_robin_counter + 1) % len(
                self.workers
            )
        target_worker = self.dp_budget.dispatch(LoadBalanceMethod.TOTAL_TOKENS)
        self.workers[target_worker].send_pyobj(req)

    def threshdplb_scheduler(self, req: Req):
        if self.maybe_external_dp_rank_routing(req):
            return
        # Set default bootstrap_room if in FAKE auto mode and room is None
        if (
            req.bootstrap_room is None
            and self.server_args.disaggregation_decode_enable_fake_auto
        ):
            req.bootstrap_room = self.round_robin_counter
            self.round_robin_counter = (self.round_robin_counter + 1) % len(
                self.workers
            )
        target_worker = self.dp_budget.dispatch(LoadBalanceMethod.THRESH_DPLB, req)
        self.workers[target_worker].send_pyobj(req)

    def graham_lb_scheduler(self, req: Req):
        if self.maybe_external_dp_rank_routing(req):
            return
        if (
            req.bootstrap_room is None
            and self.server_args.disaggregation_decode_enable_fake_auto
        ):
            req.bootstrap_room = self.round_robin_counter
            self.round_robin_counter = (self.round_robin_counter + 1) % len(
                self.workers
            )
        target_worker = self.dp_budget.dispatch(LoadBalanceMethod.GRAHAM_LB, req)
        self.workers[target_worker].send_pyobj(req)

    def sbs_scheduler(self, req: Req):
        if self.maybe_external_dp_rank_routing(req):
            return
        # Set default bootstrap_room if in FAKE auto mode and room is None
        if (
            req.bootstrap_room is None
            and self.server_args.disaggregation_decode_enable_fake_auto
        ):
            req.bootstrap_room = self.round_robin_counter
            self.round_robin_counter = (self.round_robin_counter + 1) % len(
                self.workers
            )
        target_worker = self.dp_budget.dispatch(LoadBalanceMethod.SBS, req)
        self.workers[target_worker].send_pyobj(req)

    def event_loop(self):
        if not self.dp_lookahead_window_enabled:
            while True:
                while True:
                    self.soft_watchdog.feed()
                    try:
                        recv_req = self.recv_from_tokenizer.recv_pyobj(zmq.NOBLOCK)
                    except zmq.ZMQError:
                        break
                    self._request_dispatcher(recv_req)

        while True:
            window = []
            first_request_time_s = None
            target_window_size = max(1, self.dp_budget.lookahead_window_size)
            while len(window) < target_window_size:
                self.soft_watchdog.feed()
                try:
                    recv_req = self.recv_from_tokenizer.recv_pyobj(zmq.NOBLOCK)
                except zmq.ZMQError:
                    break

                if self._is_lookahead_request(recv_req):
                    if first_request_time_s is None:
                        first_request_time_s = time.perf_counter()
                    window.append(recv_req)
                else:
                    self._request_dispatcher(recv_req)

            if not window:
                continue

            now = time.perf_counter()
            collection_elapsed_s = self._lookahead_collection_elapsed(
                first_request_time_s, now
            )
            self._dispatch_lookahead_window(window)
            self.dp_budget.update_lookahead_window_size(
                collected_count=len(window),
                elapsed_s=collection_elapsed_s,
                min_size=self.dp_lookahead_window_min_size,
                max_size=self.dp_lookahead_window_max_size,
                ewma_alpha=self.dp_lookahead_window_ewma_alpha,
                gamma=self.dp_lookahead_window_gamma,
            )


def run_data_parallel_controller_process(
    server_args: ServerArgs,
    port_args: PortArgs,
    pipe_writer,
    run_scheduler_process_func: Callable = run_scheduler_process,
):
    setproctitle.setproctitle("sglang::data_parallel_controller")
    faulthandler.enable()
    kill_itself_when_parent_died()
    parent_process = psutil.Process().parent()

    configure_logger(server_args)
    if server_args.enable_trace:
        process_tracing_init(server_args.otlp_traces_endpoint, "sglang")
        thread_label = "DP Controller"
        if server_args.disaggregation_mode == "prefill":
            thread_label = "Prefill DP Controller"
        elif server_args.disaggregation_mode == "decode":
            thread_label = "Decode DP Controller"
        trace_set_thread_info(thread_label)

    try:
        controller = DataParallelController(
            server_args, port_args, run_scheduler_process_func
        )
        pipe_writer.send(
            {
                "status": "ready",
                "max_total_num_tokens": controller.max_total_num_tokens,
                "max_req_input_len": controller.max_req_input_len,
            }
        )
        if server_args.node_rank == 0:
            controller.event_loop()
        for proc in controller.scheduler_procs:
            proc.join()
            logger.error(
                f"Scheduler or DataParallelController {proc.pid} terminated with {proc.exitcode}"
            )
    except Exception:
        traceback = get_exception_traceback()
        logger.error(f"DataParallelController hit an exception: {traceback}")
        parent_process.send_signal(signal.SIGQUIT)
