#!/usr/bin/env python3
"""ATK CvFusedDoubleBenchmarkAccuracyCompare + 0-ULP ExactBitwise comparator.

Directly mirrors Mega_Moe/atk/NEW_Run_Mega_Moe/comparison/compare_common.py
(ATK atk.configs.results_config + CvFusedDoubleBenchmarkAccuracyCompare),
extended with FP8 E4M3FN / INT16 exact 0-ULP bitwise verification.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import torch

try:
    from pydantic import BaseModel, ConfigDict
except ImportError:  # pragma: no cover - optional dependency fallback
    BaseModel = None
    ConfigDict = None


if BaseModel is not None:

    class ResultConfigBase(ABC, BaseModel):
        model_config = ConfigDict(ignored_types=(type(lambda x: x),), extra="allow")

        @abstractmethod
        def update(self, **kwargs):
            pass

    class AccuracyConfig(ResultConfigBase):
        name: Optional[str] = None
        rank: Optional[int] = None
        result: Optional[bool] = False
        max_diff: Optional[float] = None
        diff_percent: Optional[float] = None
        error_info: Optional[str] = None
        new_benchmark_indicate: Optional[dict[str, Any]] = None
        exact_bitwise_0ulp: Optional[bool] = None

        def update(self, **kwargs):
            for key, value in kwargs.items():
                if value is None:
                    continue
                setattr(self, key, value)

        def dump_dict(self) -> dict[str, Any]:
            return self.model_dump(exclude_none=True)

else:

    class ResultConfigBase(ABC):
        @abstractmethod
        def update(self, **kwargs):
            pass

    class AccuracyConfig(ResultConfigBase):
        def __init__(self, **kwargs: Any) -> None:
            self.name: Optional[str] = None
            self.rank: Optional[int] = None
            self.result: Optional[bool] = False
            self.max_diff: Optional[float] = None
            self.diff_percent: Optional[float] = None
            self.error_info: Optional[str] = None
            self.new_benchmark_indicate: Optional[dict[str, Any]] = None
            self.exact_bitwise_0ulp: Optional[bool] = None
            self.update(**kwargs)

        def update(self, **kwargs: Any) -> None:
            for key, value in kwargs.items():
                if value is None:
                    continue
                setattr(self, key, value)

        def dump_dict(self) -> dict[str, Any]:
            return {k: v for k, v in self.__dict__.items() if v is not None}


def compute_relative_error(
    local_output: torch.Tensor, remote_output: torch.Tensor, small_value: float = 1e-7
) -> torch.Tensor:
    diff_value = torch.abs(torch.subtract(local_output, remote_output))
    return diff_value / (torch.abs(remote_output) + small_value)


def compute_root_mean_squared_error(local_output: torch.Tensor, remote_output: torch.Tensor) -> float:
    diff_value = torch.subtract(local_output, remote_output)
    return float(torch.sqrt(torch.sum(diff_value * diff_value) / diff_value.numel()).item())


class CvFusedDoubleBenchmarkAccuracyCompare:
    """Exact ATK cv_fused_double_benchmark thresholds from Mega_Moe/atk/NEW_Run_Mega_Moe."""

    error_thds = {
        torch.float16: 2**-11,
        torch.bfloat16: 2**-8,
        torch.float32: 2**-14,
    }
    thresholds = {
        torch.float16: 2**-16,
        torch.bfloat16: 2**-16,
        torch.float32: 2**-30,
    }
    max_re_ratio = 5
    avg_re_ratio = 1.5
    root_mean_squared_ratio = 1.5
    number_count_radio = 2

    def compute_with_golden(self, actual: torch.Tensor, golden: torch.Tensor) -> list[float]:
        dtype = actual.dtype
        if dtype not in self.error_thds:
            actual = actual.to(torch.float32)
            dtype = torch.float32
        self.small_domain_threshold = self.error_thds[dtype]
        self.abs_err_threshold = self.thresholds[dtype]
        actual = actual.to(golden.dtype)
        actual_l, golden_l, actual_s, golden_s = self.partition_value_range(actual, golden)
        res = self.get_result(actual_l, golden_l)
        res.extend(self.get_result_small_domain(actual_s, golden_s))
        return res

    def partition_value_range(self, actual: torch.Tensor, golden: torch.Tensor):
        actual_fla = actual.flatten()
        golden_fla = golden.flatten()
        mask = torch.abs(golden_fla) > self.small_domain_threshold
        return actual_fla[mask], golden_fla[mask], actual_fla[~mask], golden_fla[~mask]

    def get_result_small_domain(self, actual: torch.Tensor, golden: torch.Tensor) -> list[int]:
        if golden.numel() == 0:
            return [0]
        diff = torch.abs(actual - golden)
        return [int(torch.sum(diff > self.abs_err_threshold).item())]

    def get_result(self, actual: torch.Tensor, golden: torch.Tensor) -> list[float]:
        if golden.numel() == 0:
            return [0.0, 0.0, 0.0, 0.0]
        rel = compute_relative_error(actual, golden)
        return [
            float(torch.max(rel).item()),
            float(torch.mean(rel).item()),
            compute_root_mean_squared_error(actual, golden),
            0.0,
        ]


def get_re_ratio(output_relative_error: float, golden_relative_error: float, thd: float) -> float:
    return output_relative_error / max(golden_relative_error, thd)


def record_exact_0ulp_cv_result(
    rank: int,
    name: str,
    accuracy_configs: list[dict[str, Any]] | None = None,
) -> bool:
    """Fast-path CV record when output, bm_golden, and golden_raw are byte-identical (0-ULP).

    Mathematically identical to running CvFusedDoubleBenchmarkAccuracyCompare on identical
    tensors: every element has diff == 0.0, NaN/Inf masks match identically, and all error
    ratios are identically 0.0.
    """
    if accuracy_configs is not None:
        cmp = CvFusedDoubleBenchmarkAccuracyCompare()
        cfg = AccuracyConfig(
            name=name,
            rank=rank,
            result=True,
            exact_bitwise_0ulp=True,
            error_info="",
            new_benchmark_indicate={
                "最大相对误差比例": [True, 0.0, cmp.max_re_ratio],
                "平均相对误差比例": [True, 0.0, cmp.avg_re_ratio],
                "均方根误差比例": [True, 0.0, cmp.root_mean_squared_ratio],
                "小值域数错误差比例": [True, 0.0, cmp.number_count_radio],
                "Actual_最大相对误差": 0.0,
                "Actual_平均相对误差": 0.0,
                "Actual_均方根误差": 0.0,
                "Actual_小值域数错数量": 0,
                "Benchmark_最大相对误差": 0.0,
                "Benchmark_平均相对误差": 0.0,
                "Benchmark_均方根误差": 0.0,
                "Benchmark_小值域数错数量": 0,
            },
        )
        accuracy_configs.append(cfg.dump_dict())
    return True


def get_cv_fused_double_result(
    rank: int,
    output: torch.Tensor,
    golden: torch.Tensor,
    bm_golden: torch.Tensor,
    name: str,
    accuracy_configs: list[dict[str, Any]] | None = None,
) -> bool:
    """Evaluate ATK cv_fused_double_benchmark (3-way: DUT vs CPU FP64 golden vs NPU benchmark)."""
    raw_out = output.contiguous()
    raw_bm = bm_golden.contiguous()

    # Exact 0-ULP bitwise verification against NPU benchmark (and golden when same dtype)
    exact_o_n = bool(torch.equal(raw_out.view(torch.uint8), raw_bm.view(torch.uint8)))

    # Normalize FP8 / INT16 into float32 for numeric double-benchmark statistics
    if raw_out.dtype in (torch.float16, torch.bfloat16, torch.float32):
        calc_dtype = raw_out.dtype
        out_num = raw_out.reshape(-1)
        bm_num = raw_bm.reshape(-1).to(calc_dtype)
    else:
        calc_dtype = torch.float32
        out_num = raw_out.to(torch.float32).reshape(-1)
        bm_num = raw_bm.to(torch.float32).reshape(-1)

    gold_num = golden.reshape(-1).to(torch.float64)

    # Filter non-finite elements for SPEC cases (checked separately by exact bitwise mask)
    finite_mask = (
        torch.isfinite(gold_num) & torch.isfinite(out_num.to(torch.float64)) & torch.isfinite(bm_num.to(torch.float64))
    )
    nonfinite_exact = True
    if not bool(finite_mask.all().item()):
        # Ensure NaN/Inf positions match identically across g/n/o
        nonfinite_exact = (
            bool(torch.equal(torch.isnan(out_num), torch.isnan(gold_num)))
            and bool(torch.equal(torch.isposinf(out_num), torch.isposinf(gold_num)))
            and bool(torch.equal(torch.isneginf(out_num), torch.isneginf(gold_num)))
            and bool(torch.equal(torch.isnan(bm_num), torch.isnan(gold_num)))
            and exact_o_n
        )
        out_num = out_num[finite_mask]
        bm_num = bm_num[finite_mask]
        gold_num = gold_num[finite_mask]

    cmp = CvFusedDoubleBenchmarkAccuracyCompare()
    cmp.error_thd = cmp.error_thds[calc_dtype]
    cmp.threshold = cmp.thresholds[calc_dtype]

    if gold_num.numel() == 0:
        output_result = [0.0, 0.0, 0.0, 0.0, 0]
        golden_result = [0.0, 0.0, 0.0, 0.0, 0]
    else:
        output_result = cmp.compute_with_golden(out_num, gold_num)
        golden_result = cmp.compute_with_golden(bm_num, gold_num)

    max_re = get_re_ratio(output_result[0], golden_result[0], cmp.error_thd)
    avg_re = get_re_ratio(output_result[1], golden_result[1], cmp.error_thd)
    rmse_re = get_re_ratio(output_result[2], golden_result[2], cmp.error_thd)
    cnt_re = output_result[4] / max(golden_result[4], 1)

    flags = [
        max_re <= cmp.max_re_ratio,
        avg_re <= cmp.avg_re_ratio,
        rmse_re <= cmp.root_mean_squared_ratio,
        nonfinite_exact,
        cnt_re <= cmp.number_count_radio,
    ]
    acc_pass = all(flags) and exact_o_n

    if accuracy_configs is not None:
        err_parts = []
        if not flags[0]:
            err_parts.append(f"最大相对误差比例({max_re})超过阈值({cmp.max_re_ratio})")
        if not flags[1]:
            err_parts.append(f"平均相对误差比例({avg_re})超过阈值({cmp.avg_re_ratio})")
        if not flags[2]:
            err_parts.append(f"均方根误差比例({rmse_re})超过阈值({cmp.root_mean_squared_ratio})")
        if not flags[4]:
            err_parts.append(f"小值域数错误差比例({cnt_re})超过阈值({cmp.number_count_radio})")
        if not exact_o_n:
            err_parts.append("0-ULP逐字节比对失败(DUT vs NPU Benchmark)")
        if not nonfinite_exact:
            err_parts.append("非有限值(NaN/Inf)位置掩码不一致")

        cfg = AccuracyConfig(
            name=name,
            rank=rank,
            result=acc_pass,
            exact_bitwise_0ulp=exact_o_n,
            error_info=("[ERROR]: " + "; ".join(err_parts)) if err_parts else "",
            new_benchmark_indicate={
                "最大相对误差比例": [flags[0], max_re, cmp.max_re_ratio],
                "平均相对误差比例": [flags[1], avg_re, cmp.avg_re_ratio],
                "均方根误差比例": [flags[2], rmse_re, cmp.root_mean_squared_ratio],
                "小值域数错误差比例": [flags[4], cnt_re, cmp.number_count_radio],
                "Actual_最大相对误差": output_result[0],
                "Actual_平均相对误差": output_result[1],
                "Actual_均方根误差": output_result[2],
                "Actual_小值域数错数量": output_result[4],
                "Benchmark_最大相对误差": golden_result[0],
                "Benchmark_平均相对误差": golden_result[1],
                "Benchmark_均方根误差": golden_result[2],
                "Benchmark_小值域数错数量": golden_result[4],
            },
        )
        accuracy_configs.append(cfg.dump_dict())
    return acc_pass
