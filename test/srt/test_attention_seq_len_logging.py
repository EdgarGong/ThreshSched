import unittest
import tempfile
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "python"
    / "sglang"
    / "srt"
    / "utils"
    / "attention_seq_len_logging.py"
)
spec = spec_from_file_location("attention_seq_len_logging", MODULE_PATH)
attention_seq_len_logging = module_from_spec(spec)
spec.loader.exec_module(attention_seq_len_logging)
format_attention_seq_lens_log = attention_seq_len_logging.format_attention_seq_lens_log
create_attention_seq_lens_file_logger = (
    attention_seq_len_logging.create_attention_seq_lens_file_logger
)


class TestAttentionSeqLenLogging(unittest.TestCase):
    def test_formats_attention_seq_lens_log(self):
        msg = format_attention_seq_lens_log(
            gpu_id=2,
            dp_rank=1,
            tp_rank=3,
            attn_dp_rank=1,
            attn_tp_rank=0,
            seq_lens=[7, 11, 13],
        )

        self.assertIn("Attention seq lens", msg)
        self.assertIn("gpu: 2", msg)
        self.assertIn("dp: 1", msg)
        self.assertIn("tp: 3", msg)
        self.assertIn("#seq: 3", msg)
        self.assertIn("min: 7", msg)
        self.assertIn("max: 13", msg)
        self.assertIn("mean: 10.33", msg)
        self.assertIn("sum: 31", msg)
        self.assertIn("seq_lens: [7, 11, 13]", msg)

    def test_truncates_very_large_batches(self):
        msg = format_attention_seq_lens_log(
            gpu_id=0,
            dp_rank=None,
            tp_rank=0,
            attn_dp_rank=0,
            attn_tp_rank=0,
            seq_lens=list(range(130)),
        )

        self.assertIn("#seq: 130", msg)
        self.assertIn("seq_lens: [0, 1, 2", msg)
        self.assertIn("...(+2 more)]", msg)

    def test_file_logger_writes_attention_seq_lens_to_dedicated_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = Path(tmpdir) / "seq_lens.log"
            logger = create_attention_seq_lens_file_logger(
                str(log_file), prefix=" DP0 TP0 EP0"
            )

            logger.info("Attention seq lens, gpu: 0, mean: 10.00")

            content = log_file.read_text(encoding="utf-8")
            self.assertIn(" DP0 TP0 EP0] Attention seq lens", content)
            self.assertIn("gpu: 0, mean: 10.00", content)


if __name__ == "__main__":
    unittest.main()
