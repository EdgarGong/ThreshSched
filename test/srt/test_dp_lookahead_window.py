import unittest
from types import SimpleNamespace

from sglang.srt.managers.io_struct import GetLoadReqOutput, WatchLoadUpdateReq
from sglang.srt.managers.data_parallel_controller import (
    DPBudget,
    DataParallelController,
    LoadBalanceMethod,
)


def make_req(input_len: int):
    return SimpleNamespace(
        input_ids=list(range(input_len)),
        data_parallel_rank=None,
        bootstrap_room=None,
    )


class TestDPLookaheadWindow(unittest.TestCase):
    def test_dispatch_window_sorts_by_input_len_and_commits_pending_state(self):
        budget = DPBudget(dp_size=2)
        short_req = make_req(1)
        long_req = make_req(10)
        mid_req = make_req(2)

        assignments = budget.dispatch_window(
            LoadBalanceMethod.TOTAL_TOKENS,
            [short_req, long_req, mid_req],
        )

        self.assertEqual(
            assignments,
            [(long_req, 0), (mid_req, 1), (short_req, 1)],
        )
        self.assertEqual(budget.total_requests, [0, 0])
        self.assertEqual(budget.total_tokens, [0, 0])
        self.assertEqual(budget.max_seq_lens, [0, 0])
        self.assertEqual(budget.pending_requests, [1, 2])
        self.assertEqual(budget.pending_tokens, [10, 3])
        self.assertEqual(budget.pending_max_seq_lens, [10, 2])

    def test_dispatch_window_carries_pending_state_across_burst_windows(self):
        budget = DPBudget(dp_size=2)

        first_window = budget.dispatch_window(
            LoadBalanceMethod.TOTAL_TOKENS,
            [make_req(10), make_req(2), make_req(1)],
        )
        second_window = budget.dispatch_window(
            LoadBalanceMethod.TOTAL_TOKENS,
            [make_req(10), make_req(2), make_req(1)],
        )

        self.assertEqual(first_window[0][1], 0)
        self.assertEqual(second_window[0][1], 1)

    def test_worker_load_update_overrides_projected_pending_state(self):
        budget = DPBudget(dp_size=2)
        budget.dispatch_window(
            LoadBalanceMethod.TOTAL_TOKENS,
            [make_req(10), make_req(2), make_req(1)],
        )

        budget.update_budget(
            WatchLoadUpdateReq(
                loads=[
                    GetLoadReqOutput(
                        dp_rank=0,
                        num_reqs=1,
                        num_waiting_reqs=0,
                        num_tokens=10,
                        ts_tic=2.0,
                        max_seq_len=10,
                        padded_bs=1,
                    )
                ]
            )
        )

        self.assertEqual(budget.total_requests, [1, 0])
        self.assertEqual(budget.total_tokens, [10, 0])
        self.assertEqual(budget.pending_requests, [0, 2])
        self.assertEqual(budget.pending_tokens, [0, 3])

    def test_dispatch_window_updates_projected_concurrency_for_threshold_phase(self):
        budget = DPBudget(dp_size=2)
        budget.t = 2
        budget.padded_bss = [1, 1]
        budget.total_requests = [1, 1]
        budget.total_tokens = [0, 100]
        budget.max_seq_lens = [1, 100]

        first_req = make_req(100)
        second_req = make_req(100)

        assignments = budget.dispatch_window(
            LoadBalanceMethod.THRESH_DPLB,
            [first_req, second_req],
        )

        self.assertEqual(assignments, [(first_req, 0), (second_req, 1)])
        self.assertEqual(budget.total_requests, [1, 1])
        self.assertEqual(budget.pending_requests, [1, 1])
        self.assertEqual(budget.padded_bss, [1, 1])

    def test_update_lookahead_window_size_uses_ewma_and_bounds(self):
        budget = DPBudget(dp_size=4)

        next_size = budget.update_lookahead_window_size(
            collected_count=3,
            elapsed_s=0.1,
            min_size=1,
            max_size=12,
            ewma_alpha=0.2,
            gamma=0.05,
        )

        self.assertEqual(next_size, 2)
        self.assertEqual(budget.lookahead_window_size, 2)
        self.assertAlmostEqual(budget.lookahead_arrival_rate, 30.0)

    def test_lookahead_collection_elapsed_excludes_idle_time(self):
        controller = DataParallelController.__new__(DataParallelController)

        elapsed = controller._lookahead_collection_elapsed(
            first_request_time_s=100.0,
            now_s=100.2,
        )

        self.assertAlmostEqual(elapsed, 0.2)

    def test_controller_dispatches_window_in_lpt_order_with_projected_state(self):
        class FakeWorker:
            def __init__(self):
                self.sent = []

            def send_pyobj(self, req):
                self.sent.append(req)

        controller = DataParallelController.__new__(DataParallelController)
        controller.server_args = SimpleNamespace(
            enable_trace=False,
            disaggregation_decode_enable_fake_auto=False,
        )
        controller.load_balance_method = LoadBalanceMethod.TOTAL_TOKENS
        controller.workers = [FakeWorker(), FakeWorker()]
        controller.round_robin_counter = 0
        controller.dp_budget = DPBudget(dp_size=2)

        short_req = make_req(1)
        long_req = make_req(10)
        mid_req = make_req(2)

        controller._dispatch_lookahead_window([short_req, long_req, mid_req])

        self.assertEqual(controller.workers[0].sent, [long_req])
        self.assertEqual(controller.workers[1].sent, [mid_req, short_req])
        self.assertEqual(controller.dp_budget.total_requests, [0, 0])
        self.assertEqual(controller.dp_budget.total_tokens, [0, 0])
        self.assertEqual(controller.dp_budget.pending_requests, [1, 2])
        self.assertEqual(controller.dp_budget.pending_tokens, [10, 3])

    def test_total_tokens_scheduler_keeps_original_no_lookahead_path(self):
        class FakeWorker:
            def __init__(self):
                self.sent = []

            def send_pyobj(self, req):
                self.sent.append(req)

        controller = DataParallelController.__new__(DataParallelController)
        controller.server_args = SimpleNamespace(
            disaggregation_decode_enable_fake_auto=False,
        )
        controller.workers = [FakeWorker(), FakeWorker()]
        controller.round_robin_counter = 0
        controller.dp_budget = DPBudget(dp_size=2)

        req = make_req(7)
        controller.total_tokens_scheduler(req)

        self.assertEqual(controller.workers[0].sent, [req])
        self.assertEqual(controller.dp_budget.total_requests, [1, 0])
        self.assertEqual(controller.dp_budget.total_tokens, [0, 0])

    def test_lookahead_enablement_is_gated_by_server_arg(self):
        def make_controller(enable_lookahead: bool):
            controller = DataParallelController.__new__(DataParallelController)
            controller.load_balance_method = LoadBalanceMethod.TOTAL_TOKENS
            controller.dp_lookahead_window_enabled = (
                enable_lookahead
                and controller.load_balance_method
                in (
                    LoadBalanceMethod.TOTAL_REQUESTS,
                    LoadBalanceMethod.TOTAL_TOKENS,
                    LoadBalanceMethod.THRESH_DPLB,
                    LoadBalanceMethod.SBS,
                    LoadBalanceMethod.GRAHAM_LB,
                )
            )
            return controller

        self.assertFalse(make_controller(False).dp_lookahead_window_enabled)
        self.assertTrue(make_controller(True).dp_lookahead_window_enabled)


if __name__ == "__main__":
    unittest.main()
