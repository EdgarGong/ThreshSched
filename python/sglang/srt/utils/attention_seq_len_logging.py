import logging
import os
from typing import Optional, Sequence


MAX_ATTENTION_SEQ_LENS_LOG_ITEMS = 128


def create_attention_seq_lens_file_logger(
    log_file: str,
    *,
    prefix: str = "",
    log_level: str = "INFO",
) -> logging.Logger:
    os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)

    logger_name = f"sglang.attention_seq_lens.{os.path.abspath(log_file)}.{prefix}"
    seq_lens_logger = logging.getLogger(logger_name)
    seq_lens_logger.setLevel(getattr(logging, log_level.upper()))
    seq_lens_logger.propagate = False

    if not seq_lens_logger.handlers:
        handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        handler.setFormatter(
            logging.Formatter(
                fmt=f"[%(asctime)s{prefix}] %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        seq_lens_logger.addHandler(handler)

    return seq_lens_logger


def format_attention_seq_lens_log(
    *,
    gpu_id: int,
    dp_rank: Optional[int],
    tp_rank: int,
    attn_dp_rank: int,
    attn_tp_rank: int,
    seq_lens: Sequence[int],
) -> str:
    count = len(seq_lens)
    seq_lens_preview = list(seq_lens[:MAX_ATTENTION_SEQ_LENS_LOG_ITEMS])
    preview = ", ".join(str(x) for x in seq_lens_preview)
    if count > MAX_ATTENTION_SEQ_LENS_LOG_ITEMS:
        preview += f", ...(+{count - MAX_ATTENTION_SEQ_LENS_LOG_ITEMS} more)"

    dp_rank_msg = dp_rank if dp_rank is not None else attn_dp_rank
    if count == 0:
        min_len = max_len = total_len = 0
        mean_len = 0.0
    else:
        min_len = min(seq_lens)
        max_len = max(seq_lens)
        total_len = sum(seq_lens)
        mean_len = total_len / count

    return (
        "Attention seq lens, "
        f"gpu: {gpu_id}, "
        f"dp: {dp_rank_msg}, "
        f"tp: {tp_rank}, "
        f"attn_dp: {attn_dp_rank}, "
        f"attn_tp: {attn_tp_rank}, "
        f"#seq: {count}, "
        f"min: {min_len}, "
        f"max: {max_len}, "
        f"mean: {mean_len:.2f}, "
        f"sum: {total_len}, "
        f"seq_lens: [{preview}]"
    )
