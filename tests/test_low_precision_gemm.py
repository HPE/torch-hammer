# Copyright 2024-2026 Hewlett Packard Enterprise Development LP
# SPDX-License-Identifier: Apache-2.0
"""
Tests for the low-precision GEMM formats (FP8, MX, NVFP4, INT8) of the Batched GEMM benchmark.

These run on a CPU-only PyTorch.  The GPU-only gate is bypassed where noted so the
real operand builders, kernel adapter and correctness checks run on the CPU kernels
PyTorch ships for FP8 TensorWise/RowWise and ``torch._int_mm``.
"""
import logging
from unittest.mock import MagicMock

import pytest
import torch


CPU = torch.device("cpu")
# torch.nn.functional.scaled_mm is newer than torch._scaled_mm, whose CPU kernel only does TensorWise
HAS_PUBLIC_SCALED_MM = hasattr(torch.nn.functional, "scaled_mm")
needs_public_scaled_mm = pytest.mark.skipif(not HAS_PUBLIC_SCALED_MM,
                                            reason="needs torch.nn.functional.scaled_mm (newer PyTorch)")


# ── dtype labels ─────────────────────────────────────────────────────────
class TestGemmDtypeLabel:

    @pytest.mark.parametrize("precision,scaling,label", [
        ("float8_e4m3fn", "TensorWise", "float8_e4m3fn/TensorWise"),
        ("float8_e5m2", "RowWise", "float8_e5m2/RowWise"),
        ("float8_e4m3fn", "BlockWise128x128", "float8_e4m3fn/BlockWise128x128"),
        ("mxfp8", "TensorWise", "mxfp8"),
        ("mxfp4", "TensorWise", "mxfp4"),
        ("nvfp4", "TensorWise", "nvfp4"),
        ("int8", "TensorWise", "int8"),
    ])
    def test_low_precision_labels(self, th, precision, scaling, label):
        assert th.gemm_dtype_label(precision, scaling) == label

    @pytest.mark.parametrize("precision", ["float16", "bfloat16", "float32", "float64", "complex64", "complex128"])
    def test_existing_precisions_keep_their_label(self, th, precision):
        assert th.gemm_dtype_label(precision, "TensorWise") == precision


# ── option validation shared by CLI and YAML ─────────────────────────────
class TestGemmOptionProblem:

    @pytest.mark.parametrize("precision", ["float8_e4m3fn", "float8_e5m2"])
    @pytest.mark.parametrize("scaling", ["TensorWise", "RowWise", "BlockWise1x128", "BlockWise128x128"])
    def test_fp8_accepts_every_scaling(self, th, precision, scaling):
        assert th.gemm_option_problem(precision, scaling, tf32=False) is None

    @pytest.mark.parametrize("precision", ["mxfp8", "mxfp4", "nvfp4", "int8", "float32", "bfloat16"])
    def test_default_scaling_accepted_for_every_format(self, th, precision):
        assert th.gemm_option_problem(precision, "TensorWise", tf32=False) is None

    @pytest.mark.parametrize("precision,expected", [
        ("mxfp8", "BlockWise1x32"),
        ("mxfp4", "BlockWise1x32"),
        ("nvfp4", "BlockWise1x16"),
        ("int8", "not scaled"),
        ("float32", "not scaled"),
    ])
    def test_non_default_scaling_rejected_for_formats_without_choice(self, th, precision, expected):
        problem = th.gemm_option_problem(precision, "RowWise", tf32=False)
        assert problem is not None
        assert "float8_e4m3fn" in problem and expected in problem

    def test_unknown_scaling_rejected(self, th):
        assert "BlockWise1x64" in th.gemm_option_problem("float8_e4m3fn", "BlockWise1x64", tf32=False)

    def test_unknown_precision_rejected(self, th):
        assert "float8_e4m3" in th.gemm_option_problem("float8_e4m3", "TensorWise", tf32=False)

    @pytest.mark.parametrize("precision", ["float8_e4m3fn", "float8_e5m2", "mxfp8", "mxfp4", "nvfp4", "int8"])
    def test_tf32_rejected_with_low_precision(self, th, precision):
        problem = th.gemm_option_problem(precision, "TensorWise", tf32=True)
        assert problem is not None and "TF32" in problem

    @pytest.mark.parametrize("precision", ["float32", "float64", "bfloat16", "complex64"])
    def test_tf32_still_allowed_for_existing_precisions(self, th, precision):
        assert th.gemm_option_problem(precision, "TensorWise", tf32=True) is None


class TestShapeProblem:

    @pytest.mark.parametrize("precision,scaling", [
        ("float8_e4m3fn", "TensorWise"), ("float8_e5m2", "RowWise"),
        ("float8_e4m3fn", "BlockWise1x128"), ("float8_e4m3fn", "BlockWise128x128"),
        ("mxfp8", None), ("mxfp4", None), ("nvfp4", None), ("int8", None),
    ])
    def test_default_shape_is_valid_for_every_format(self, th, precision, scaling):
        assert th.low_precision_shape_problem(precision, scaling or "TensorWise", 512, 512, 512) is None

    @pytest.mark.parametrize("precision,m,n,k,needle", [
        ("nvfp4", 512, 512, 520, "K"),            # packed FP4 K/2 must be a multiple of 16
        ("mxfp8", 512, 512, 48, "K"),             # MX block of 32 along K
        ("mxfp4", 512, 520, 512, "N"),
        ("float8_e4m3fn", 512, 512, 200, "K"),
        ("int8", 16, 512, 512, "M"),              # torch._int_mm needs M > 16
        ("int8", 512, 516, 512, "N"),
    ])
    def test_misaligned_shapes_are_named(self, th, precision, m, n, k, needle):
        problem = th.low_precision_shape_problem(precision, "TensorWise", m, n, k)
        assert problem is not None and needle in problem and precision in problem

    def test_blockwise_128_needs_k_multiple_of_128(self, th):
        assert th.low_precision_shape_problem("float8_e4m3fn", "BlockWise1x128", 512, 512, 192) is not None
        assert th.low_precision_shape_problem("float8_e4m3fn", "TensorWise", 512, 512, 192) is None

    def test_blockwise_128x128_needs_n_multiple_of_128(self, th):
        assert th.low_precision_shape_problem("float8_e4m3fn", "BlockWise128x128", 512, 192, 512) is not None
        assert th.low_precision_shape_problem("float8_e4m3fn", "BlockWise1x128", 512, 192, 512) is None

    def test_existing_precisions_have_no_shape_rules(self, th):
        assert th.low_precision_shape_problem("float32", "TensorWise", 3, 5, 7) is None


# ── bytes / arithmetic intensity ─────────────────────────────────────────
class TestLowPrecisionBytes:

    def test_fp8_tensorwise_counts_operands_scales_and_bf16_output(self, th):
        b, m, n, k = 2, 256, 128, 64
        expected = b * ((m * k + k * n) * 1 + 2 * 4 + m * n * 2)
        assert th.low_precision_gemm_bytes("float8_e4m3fn", "TensorWise", b, m, n, k) == expected

    def test_fp8_rowwise_scales_are_one_fp32_per_row_and_column(self, th):
        m, n, k = 256, 128, 64
        expected = (m * k + k * n) + (m + n) * 4 + m * n * 2
        assert th.low_precision_gemm_bytes("float8_e5m2", "RowWise", 1, m, n, k) == expected

    def test_fp4_counts_half_a_byte_per_element(self, th):
        m = n = k = 256
        scales = 2 * 256 * (k // 16)          # padded to 128 rows and 4 scale columns: already aligned
        expected = (m * k + k * n) * 0.5 + scales * 1 + m * n * 2
        assert th.low_precision_gemm_bytes("nvfp4", "TensorWise", 1, m, n, k) == expected

    def test_block_scales_are_padded_to_the_swizzled_layout(self, th):
        m, n, k = 100, 100, 64                 # rows pad to 128, K/32 = 2 scale columns pad to 4
        scales = 2 * 128 * 4
        expected = (m * k + k * n) * 1 + scales + m * n * 2
        assert th.low_precision_gemm_bytes("mxfp8", "TensorWise", 1, m, n, k) == expected

    def test_int8_has_no_scales_and_int32_output(self, th):
        m, n, k = 64, 32, 16
        expected = (m * k + k * n) + m * n * 4
        assert th.low_precision_gemm_bytes("int8", "TensorWise", 1, m, n, k) == expected

    def test_dtype_bytes_lists_low_precision_formats(self, th):
        assert th.DTYPE_BYTES["mxfp4"] == 0.5
        assert th.DTYPE_BYTES["nvfp4"] == 0.5
        assert th.DTYPE_BYTES["float8_e4m3fn"] == 1
        assert th.DTYPE_BYTES["int8"] == 1


class TestLaunchBoundNote:

    def test_small_gemm_gets_a_note(self, th):
        assert "launch-bound" in th._launch_bound_note(512, 512, 512)

    def test_large_gemm_gets_none(self, th):
        assert th._launch_bound_note(8192, 8192, 8192) is None


# ── correctness verdict, checksum, reference ─────────────────────────────
class TestCorrectnessVerdict:

    def test_clean_run_has_no_failures(self, th):
        assert th._correctness_verdict(True, "fp32", 0) == []

    def test_summing_allowance_is_full_to_512_then_shrinks_as_sqrt_k(self, th):
        full = th.REFERENCE_ATOL_FACTOR
        assert th._reference_atol_factor(16) == th._reference_atol_factor(512) == full
        assert th._reference_atol_factor(2048) == pytest.approx(full / 2)
        assert th._reference_atol_factor(8192) == pytest.approx(full / 4)

    def test_changed_result_fails(self, th):
        assert th._correctness_verdict(False, "none", None) == ["Result changed during run"]

    def test_any_value_outside_tolerance_fails(self, th):
        assert th._correctness_verdict(True, "fp32", 1) == ["Wrong result vs FP32 reference"]

    def test_fp32_reference_without_a_count_fails(self, th):
        assert th._correctness_verdict(True, "fp32", None) == ["Wrong result vs FP32 reference"]

    def test_inexact_integer_result_fails(self, th):
        assert th._correctness_verdict(True, "exact", 1) == ["Wrong result vs exact integer reference"]

    def test_skipped_reference_is_not_a_failure(self, th):
        assert th._correctness_verdict(True, "skipped: needs 9000 MiB, 100 MiB free", None) == []


class TestTensorChecksum:

    def test_equal_tensors_have_equal_checksums(self, th):
        a = torch.arange(64, dtype=torch.float32).to(torch.bfloat16).reshape(8, 8)
        assert th._tensor_checksum(a) == th._tensor_checksum(a.clone())

    def test_one_bit_changes_the_checksum(self, th):
        a = torch.zeros(8, 8, dtype=torch.bfloat16)
        b = a.clone()
        b[3, 4] = 1.0
        assert th._tensor_checksum(a) != th._tensor_checksum(b)

    def test_checksum_is_16_hex_chars_and_layout_independent(self, th):
        a = torch.arange(12, dtype=torch.int32).reshape(3, 4)
        digest = th._tensor_checksum(a)
        assert len(digest) == 16 and int(digest, 16) >= 0
        assert th._tensor_checksum(a.t().contiguous().t()) == digest


class TestReferenceHelpers:

    def test_relative_frobenius_error(self, th):
        expected = torch.ones(4, 4)
        actual = expected * 1.01
        assert th._relative_frobenius_error(actual, expected) == pytest.approx(0.01, rel=1e-4)

    def test_highest_precision_is_restored(self, th):
        before = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("high")
        try:
            with th._highest_matmul_precision():
                assert torch.get_float32_matmul_precision() == "highest"
            assert torch.get_float32_matmul_precision() == "high"
        finally:
            torch.set_float32_matmul_precision(before)


# ── cross-GPU checksum comparison ────────────────────────────────────────
class TestChecksumMismatches:

    def test_all_equal(self, th):
        assert th.checksum_mismatches({0: "a", 1: "a", 2: "a"}) == {}

    def test_single_gpu(self, th):
        assert th.checksum_mismatches({0: "a"}) == {}

    def test_minority_gpu_is_flagged_against_lowest_majority_gpu(self, th):
        assert th.checksum_mismatches({0: "a", 1: "b", 2: "a", 3: "a"}) == {1: 0}

    def test_majority_reference_is_its_lowest_gpu(self, th):
        assert th.checksum_mismatches({0: "b", 1: "a", 2: "a"}) == {0: 1}

    def test_no_majority_flags_every_gpu(self, th):
        assert th.checksum_mismatches({0: "a", 1: "b"}) == {0: 1, 1: 0}

    def test_even_split_flags_every_gpu(self, th):
        assert th.checksum_mismatches({0: "a", 1: "a", 2: "b", 3: "b"}) == {0: 2, 1: 2, 2: 0, 3: 0}


def _lp_bench(checksum, failures=None, m=512, label="float8_e4m3fn/TensorWise", seed=1939):
    return {
        "name": "Batched GEMM", "mean": 1.0, "min": 1.0, "max": 1.0, "unit": "GFLOP/s",
        "params": {
            "dtype": label, "format": label.split("/")[0], "scaling": "TensorWise", "method": "loop",
            "seed": seed, "batch": 4, "m": m, "n": 512, "k": 512, "result_checksum": checksum,
            "correctness": {"repeatable": True, "checksum": checksum, "kernel_rel_err": 1e-3,
                            "reference": "fp32", "failures": list(failures or [])},
        },
    }


def _gpu(index, *benches, model="GPU-X"):
    return {"gpu_index": index, "model": model, "serial": f"S{index}", "benchmarks": list(benches)}


class TestAnnotateCrossGpuChecksums:

    def test_minority_gpu_gets_failure(self, th):
        results = [_gpu(0, _lp_bench("aa")), _gpu(1, _lp_bench("bb")), _gpu(2, _lp_bench("aa"))]
        th.annotate_cross_gpu_checksums(results)
        assert th.correctness_failures(results[1]["benchmarks"][0]) == ["Differs from GPU 0"]
        assert th.correctness_failures(results[0]["benchmarks"][0]) == []
        assert results[1]["benchmarks"][0]["params"]["correctness"]["cross_gpu"] == "mismatch"
        assert results[0]["benchmarks"][0]["params"]["correctness"]["cross_gpu"] == "match"

    def test_different_shapes_are_not_compared(self, th):
        results = [_gpu(0, _lp_bench("aa", m=512)), _gpu(1, _lp_bench("bb", m=1024))]
        th.annotate_cross_gpu_checksums(results)
        assert all(not th.correctness_failures(r["benchmarks"][0]) for r in results)

    def test_different_models_are_not_compared(self, th):
        results = [_gpu(0, _lp_bench("aa"), model="A"), _gpu(1, _lp_bench("bb"), model="B")]
        th.annotate_cross_gpu_checksums(results)
        assert all(not th.correctness_failures(r["benchmarks"][0]) for r in results)

    def test_different_seeds_are_not_compared(self, th):
        results = [_gpu(0, _lp_bench("aa", seed=1)), _gpu(1, _lp_bench("bb", seed=2))]
        th.annotate_cross_gpu_checksums(results)
        assert all(not th.correctness_failures(r["benchmarks"][0]) for r in results)

    def test_repeats_compare_like_with_like(self, th):
        results = [_gpu(0, _lp_bench("aa"), _lp_bench("aa")), _gpu(1, _lp_bench("aa"), _lp_bench("cc")),
                   _gpu(2, _lp_bench("aa"), _lp_bench("aa"))]
        th.annotate_cross_gpu_checksums(results)
        assert th.correctness_failures(results[1]["benchmarks"][1]) == ["Differs from GPU 0"]
        assert th.correctness_failures(results[1]["benchmarks"][0]) == []

    def test_benchmarks_without_checksum_are_ignored(self, th):
        plain = {"name": "Batched GEMM", "mean": 1.0, "params": {"dtype": "float32"}}
        results = [_gpu(0, plain), _gpu(1, dict(plain, params={"dtype": "float32"}))]
        th.annotate_cross_gpu_checksums(results)
        assert results[0]["benchmarks"][0]["params"] == {"dtype": "float32"}


# ── exit code ────────────────────────────────────────────────────────────
class TestRunExitCode:

    def test_clean_run_exits_zero(self, th):
        assert th.run_exit_code([_gpu(0, _lp_bench("aa"))]) == 0

    def test_correctness_failure_exits_three(self, th):
        assert th.run_exit_code([_gpu(0, _lp_bench("aa")), _gpu(1, _lp_bench("aa", ["Result changed during run"]))]) == 3

    def test_all_skipped_exits_zero(self, th):
        skip = th.skipped_benchmark("Batched GEMM", "mxfp4", "GFLOP/s", "requires a CUDA or ROCm GPU")
        assert th.run_exit_code([{"gpu_index": 0, "benchmarks": [], "skipped": [skip]}]) == 0

    def test_no_results_exits_zero(self, th):
        assert th.run_exit_code([]) == 0

    def test_all_skipped_detection(self, th):
        skip = th.skipped_benchmark("Batched GEMM", "mxfp4", "GFLOP/s", "why")
        assert th.all_benchmarks_skipped([{"benchmarks": [], "skipped": [skip]}])
        assert not th.all_benchmarks_skipped([{"benchmarks": [_lp_bench("a")], "skipped": [skip]}])
        assert not th.all_benchmarks_skipped([{"benchmarks": [], "skipped": []}])


# ── stress sizing ────────────────────────────────────────────────────────
class TestLowPrecisionStressSizing:

    @pytest.mark.parametrize("precision", ["float8_e4m3fn", "mxfp8", "mxfp4", "nvfp4", "int8"])
    def test_sides_are_block_aligned_and_fit(self, th, precision):
        log = MagicMock()
        params = th.calculate_stress_params("gemm", precision, 40_000.0, log)
        side, batch = params["m"], params["batch_count_gemm"]
        assert side % 128 == 0
        assert th.low_precision_shape_problem(precision, "BlockWise128x128" if precision.startswith("float8")
                                              else "TensorWise", side, side, side) is None
        used = th.low_precision_gemm_bytes(precision, "TensorWise", batch, side, side, side)
        assert used <= 40_000.0 * 1024**2 * th.MEMORY_STRESS_TEST_RATIO

    def test_fp4_fits_larger_matrices_than_fp8(self, th):
        log = MagicMock()
        fp4 = th.calculate_stress_params("gemm", "nvfp4", 40_000.0, log)["m"]
        fp8 = th.calculate_stress_params("gemm", "float8_e4m3fn", 40_000.0, log)["m"]
        assert fp4 >= fp8


# ── device layer: probe and operands on CPU ──────────────────────────────
class TestProbe:

    @pytest.mark.parametrize("device", ["cpu", "mps"])
    def test_non_gpu_devices_are_unsupported(self, th, device):
        with pytest.raises(th.LowPrecisionGemmUnsupported, match="requires a CUDA or ROCm GPU"):
            th._low_precision_backend(torch.device(device), "float8_e4m3fn", "TensorWise")

    @pytest.mark.parametrize("precision,scaling", [
        ("float8_e4m3fn", "TensorWise"), pytest.param("float8_e4m3fn", "RowWise", marks=needs_public_scaled_mm),
        ("float8_e5m2", "TensorWise"), pytest.param("float8_e5m2", "RowWise", marks=needs_public_scaled_mm),
    ])
    def test_fp8_probe_runs_on_cpu_kernels(self, th, precision, scaling):
        backend = th._probe_low_precision_backend(CPU, precision, scaling)
        assert backend.kernel.api in ("torch.nn.functional.scaled_mm", "torch._scaled_mm")

    def test_float8_e5m2_pairs_with_e4m3(self, th):
        backend = th._probe_low_precision_backend(CPU, "float8_e5m2", "TensorWise")
        assert backend.element_dtypes == (torch.float8_e5m2, torch.float8_e4m3fn)

    def test_int8_probe_uses_int_mm(self, th):
        assert th._probe_low_precision_backend(CPU, "int8", None).kernel.api == "torch._int_mm"

    @needs_public_scaled_mm
    def test_public_api_preferred(self, th):
        backend = th._probe_low_precision_backend(CPU, "float8_e4m3fn", "TensorWise")
        assert backend.kernel.api == "torch.nn.functional.scaled_mm"

    def test_falls_back_to_legacy_api_without_public_one(self, th, monkeypatch):
        monkeypatch.delattr(torch.nn.functional, "scaled_mm", raising=False)
        backend = th._probe_low_precision_backend(CPU, "float8_e4m3fn", "TensorWise")
        assert backend.kernel.api == "torch._scaled_mm"

    def test_mxfp4_has_no_legacy_fallback(self, th, monkeypatch):
        monkeypatch.delattr(torch.nn.functional, "scaled_mm", raising=False)
        with pytest.raises(th.LowPrecisionGemmUnsupported, match="mxfp4"):
            th._probe_low_precision_backend(CPU, "mxfp4", "BlockWise1x32")

    def test_unsupported_runtime_error_becomes_reason(self, th):
        # The CPU kernels reject MX scales; the reason must carry the API and PyTorch's message
        with pytest.raises(th.LowPrecisionGemmUnsupported,
                           match=r"mxfp8 is not supported on this device \(torch\.\S*scaled_mm: \S"):
            th._probe_low_precision_backend(CPU, "mxfp8", "BlockWise1x32")

    def test_probe_result_is_cached_per_device_and_format(self, th, monkeypatch):
        calls = []

        def fake_probe(dev, precision, scaling):
            calls.append(precision)
            raise th.LowPrecisionGemmUnsupported("nope")

        monkeypatch.setattr(th, "_probe_low_precision_backend", fake_probe)
        monkeypatch.setattr(th, "_LOW_PRECISION_PROBE_CACHE", {})
        fake_gpu = torch.device("cuda", 0)
        for _ in range(3):
            with pytest.raises(th.LowPrecisionGemmUnsupported, match="nope"):
                th._low_precision_backend(fake_gpu, "nvfp4", "BlockWise1x16")
        assert calls == ["nvfp4"]


class TestOperandBuilders:

    def _shape(self, th, batch=2, m=64, n=32, k=64):
        return th._GemmShape(batch, m, n, k)

    def test_operands_are_identical_for_the_same_seed(self, th):
        shape = self._shape(th)
        dtypes = (torch.float8_e4m3fn, torch.float8_e4m3fn)
        first = th._build_low_precision_operands("float8_e4m3fn", "RowWise", dtypes, shape, CPU)
        second = th._build_low_precision_operands("float8_e4m3fn", "RowWise", dtypes, shape, CPU)
        assert torch.equal(first.a[1].view(torch.uint8), second.a[1].view(torch.uint8))
        assert torch.equal(first.scale_b[0], second.scale_b[0])

    def test_b_operand_is_column_major(self, th):
        shape = self._shape(th)
        ops = th._build_low_precision_operands("float8_e5m2", "TensorWise",
                                               (torch.float8_e5m2, torch.float8_e4m3fn), shape, CPU)
        assert ops.b[0].shape == (64, 32) and ops.b[0].stride() == (1, 64)
        assert ops.a[0].dtype == torch.float8_e5m2 and ops.b[0].dtype == torch.float8_e4m3fn

    def test_rowwise_scale_shapes(self, th):
        shape = self._shape(th)
        dtypes = (torch.float8_e4m3fn, torch.float8_e4m3fn)
        ops = th._build_low_precision_operands("float8_e4m3fn", "RowWise", dtypes, shape, CPU)
        assert ops.scale_a[0].shape == (64, 1) and ops.scale_b[0].shape == (1, 32)

    def test_fp8_dequantized_reference_applies_the_decode_scale(self, th):
        shape = self._shape(th, batch=1)
        dtypes = (torch.float8_e4m3fn, torch.float8_e4m3fn)
        ops = th._build_low_precision_operands("float8_e4m3fn", "TensorWise", dtypes, shape, CPU)
        deq_a, deq_b = ops.dequantized()
        assert deq_a.dtype == torch.float32 and deq_a.shape == (64, 64) and deq_b.shape == (64, 32)
        assert deq_a.abs().max() > 1.0        # scale was applied, not 1/448 of the data

    def test_fp4_operands_are_packed(self, th):
        shape = self._shape(th)
        dtypes = (torch.float4_e2m1fn_x2, torch.float4_e2m1fn_x2)
        ops = th._build_low_precision_operands("nvfp4", "BlockWise1x16", dtypes, shape, CPU)
        assert ops.a[0].shape == (64, 32) and ops.b[0].shape == (32, 32)
        assert ops.scale_a[0].dtype == torch.float8_e4m3fn
        assert ops.scale_a[0].numel() == 128 * 4      # 64 rows pad to 128; K/16 = 4 scale columns
        deq_a, deq_b = ops.dequantized()               # decoded through the FP4 table, unpacked along K
        assert deq_a.shape == (64, 64) and deq_b.shape == (64, 32) and deq_a.dtype == torch.float32

    def test_fp4_decode_covers_every_code(self, th):
        codes = torch.arange(16, dtype=torch.uint8)
        packed = (codes | (codes.flip(0) << 4)).view(torch.float4_e2m1fn_x2).reshape(1, 16)
        decoded = th._to_float32(packed, packed_dim=1)[0]
        assert decoded[::2].tolist() == [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                                         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
        assert decoded[1::2].tolist() == decoded[::2].flip(0).tolist()

    @pytest.mark.parametrize("precision", ["mxfp4", "nvfp4"])
    def test_fp4_reference_checks_every_value(self, th, precision):
        ops = th._build_low_precision_operands(precision, th.gemm_scaling_mode(precision, "TensorWise"),
                                               None, th._GemmShape(1, 96, 80, 256), CPU)
        deq_a, deq_b = ops.dequantized()
        out = (deq_a @ deq_b).to(torch.bfloat16)
        clean = th._reference_check(precision, ops, out, CPU)
        assert clean.kind == "fp32" and clean.bad_values == 0 and clean.checked_values == 96 * 80
        out[10, 20] += 8
        assert th._reference_check(precision, ops, out, CPU).bad_values == 1

    def test_rocm_block_scales_are_plain_rows_without_padding(self, th, monkeypatch):
        monkeypatch.setattr(torch.version, "hip", "7.0")
        ops = th._build_low_precision_operands("mxfp4", "BlockWise1x32", None, th._GemmShape(1, 100, 80, 64), CPU)
        assert ops.scale_a[0].numel() == 100 * 2 and ops.scale_b[0].numel() == 80 * 2   # K/32 = 2, no padding
        expected = (100 * 64 + 64 * 80) * 0.5 + (100 + 80) * 2 + 100 * 80 * 2
        assert th.low_precision_gemm_bytes("mxfp4", "TensorWise", 1, 100, 80, 64) == expected

    def test_mx_scales_are_e8m0_ones(self, th):
        shape = self._shape(th)
        dtypes = (torch.float4_e2m1fn_x2, torch.float4_e2m1fn_x2)
        ops = th._build_low_precision_operands("mxfp4", "BlockWise1x32", dtypes, shape, CPU)
        assert ops.scale_b[0].dtype == torch.float8_e8m0fnu
        assert torch.all(ops.scale_b[0].float() == 1.0)

    def test_int8_operands(self, th):
        shape = self._shape(th)
        ops = th._build_low_precision_operands("int8", None, (torch.int8, torch.int8), shape, CPU)
        assert ops.a[0].dtype == torch.int8 and ops.b[0].shape == (64, 32)
        assert ops.b[0].stride() == (1, 64)   # column-major B selects the fast torch._int_mm kernel
        assert ops.scale_a[0] is None


# ── the benchmark itself ─────────────────────────────────────────────────
@pytest.fixture
def bench_env(th, parser):
    tel = th.CpuTelemetry(0)
    tel.reset_stats()
    thread = th.TelemetryThread(tel, CPU, sample_interval_ms=50)
    thread.latest_reading = tel.read()
    thread.get_iteration_telemetry = lambda i: tel.read()
    log = logging.getLogger("test_low_precision")
    log.setLevel(logging.WARNING)
    prn = th.VerbosePrinter(log, ["vendor", "model", "device_id"], 0)
    args = parser.parse_args(["--warmup", "1", "--skip-telemetry-first-n", "0",
                              "--batch-count-gemm", "2", "--m", "64", "--n", "32", "--k", "64",
                              "--inner-loop-batched-gemm", "2"])
    args.temp_warn_C, args.temp_critical_C, args.power_warn_pct = 90.0, 95.0, 98.0
    args._hardware_baselines = None
    return args, tel, thread, log, prn


def _run(th, env, precision, scaling="TensorWise"):
    args, tel, thread, log, prn = env
    args.precision_gemm = precision
    args.gemm_scaling = scaling
    return th.batched_gemm_test(args, CPU, log, tel, thread, prn)


@pytest.fixture
def allow_cpu(th, monkeypatch):
    """Let the low-precision path use PyTorch's CPU FP8/INT8 kernels (production skips CPU)."""
    monkeypatch.setattr(th, "_low_precision_backend", th._probe_low_precision_backend)


class TestLowPrecisionGemmBenchmark:

    @pytest.mark.parametrize("precision", ["float8_e4m3fn", "mxfp4", "nvfp4", "int8"])
    def test_cpu_run_is_skipped_with_gpu_reason(self, th, bench_env, precision):
        result = _run(th, bench_env, precision)
        assert th.is_skipped(result)
        assert result["reason"] == "requires a CUDA or ROCm GPU"
        assert result["params"]["dtype"] == th.gemm_dtype_label(precision, "TensorWise")

    @pytest.mark.parametrize("scaling", ["TensorWise", pytest.param("RowWise", marks=needs_public_scaled_mm)])
    def test_fp8_run_records_correctness_and_params(self, th, bench_env, allow_cpu, scaling):
        result = _run(th, bench_env, "float8_e4m3fn", scaling)
        params = result["params"]
        assert result["unit"] == "GFLOP/s" and result["mean"] > 0
        assert params["dtype"] == f"float8_e4m3fn/{scaling}"
        assert params["format"] == "float8_e4m3fn" and params["scaling"] == scaling
        assert params["method"] == "loop" and params["api"] in ("torch.nn.functional.scaled_mm", "torch._scaled_mm")
        assert params["flops_per_iter"] == 2 * 2 * 64 * 32 * 64
        assert params["arithmetic_intensity"] == pytest.approx(params["flops_per_iter"] / params["bytes_per_iter"])
        correctness = params["correctness"]
        assert correctness["repeatable"] is True and correctness["reference"] == "fp32"
        assert correctness["kernel_rel_err"] < 1e-2
        assert correctness["bad_values"] == 0 and correctness["checked_values"] == 64 * 32
        assert correctness["failures"] == []
        assert params["result_checksum"] == correctness["checksum"]
        assert th.correctness_failures(result) == []

    @needs_public_scaled_mm
    def test_e5m2_run(self, th, bench_env, allow_cpu):
        result = _run(th, bench_env, "float8_e5m2", "RowWise")
        assert result["params"]["element_dtypes"] == "float8_e5m2 x float8_e4m3fn"
        assert result["params"]["correctness"]["failures"] == []

    def test_seed_sets_the_inputs(self, th, bench_env, allow_cpu):
        args = bench_env[0]
        default = _run(th, bench_env, "float8_e4m3fn")["params"]
        args.gemm_seed = 7
        other = _run(th, bench_env, "float8_e4m3fn")["params"]
        again = _run(th, bench_env, "float8_e4m3fn")["params"]
        assert default["seed"] == 1939 and other["seed"] == 7
        assert other["result_checksum"] != default["result_checksum"]
        assert other["result_checksum"] == again["result_checksum"]
        assert other["correctness"]["failures"] == []

    def test_int8_run_reports_gops_and_exact_reference(self, th, bench_env, allow_cpu):
        result = _run(th, bench_env, "int8")
        assert result["unit"] == "GOP/s"
        assert result["params"]["api"] == "torch._int_mm"
        assert result["params"]["correctness"]["reference"] == "exact"
        assert result["params"]["correctness"]["bad_values"] == 0
        assert result["params"]["correctness"]["failures"] == []

    def test_batch_of_one_is_a_single_call(self, th, bench_env, allow_cpu):
        bench_env[0].batch_count_gemm = 1
        assert _run(th, bench_env, "float8_e4m3fn")["params"]["method"] == "single"

    def test_checksum_identical_across_runs(self, th, bench_env, allow_cpu):
        first = _run(th, bench_env, "float8_e4m3fn")["params"]["result_checksum"]
        assert _run(th, bench_env, "float8_e4m3fn")["params"]["result_checksum"] == first

    def test_changing_result_fails_repeatability(self, th, bench_env, monkeypatch):
        real = th._probe_low_precision_backend(CPU, "float8_e4m3fn", "TensorWise")
        calls = {"n": 0}

        def drifting(a, b, scale_a, scale_b):
            calls["n"] += 1
            out = real.kernel(a, b, scale_a, scale_b)
            return out + calls["n"]                      # a different answer on every call

        backend = real._replace(kernel=th._GemmKernel("fake", drifting))
        monkeypatch.setattr(th, "_low_precision_backend", lambda *a: backend)
        result = _run(th, bench_env, "float8_e4m3fn")
        assert "Result changed during run" in th.correctness_failures(result)

    def test_wrong_kernel_fails_fp32_reference(self, th, bench_env, monkeypatch):
        real = th._probe_low_precision_backend(CPU, "float8_e4m3fn", "TensorWise")
        backend = real._replace(kernel=th._GemmKernel("fake", lambda a, b, sa, sb: real.kernel(a, b, sa, sb) * 1.5))
        monkeypatch.setattr(th, "_low_precision_backend", lambda *a: backend)
        result = _run(th, bench_env, "float8_e4m3fn")
        assert th.correctness_failures(result) == ["Wrong result vs FP32 reference"]
        assert result["params"]["correctness"]["kernel_rel_err"] == pytest.approx(0.5, rel=0.05)

    @staticmethod
    def _corrupting(th, precision, scaling, corrupt):
        """The real CPU kernel with ``corrupt(out)`` applied to every result, so the fault is repeatable."""
        real = th._probe_low_precision_backend(CPU, precision, scaling)

        def kernel(a, b, scale_a, scale_b):
            out = real.kernel(a, b, scale_a, scale_b).clone()
            corrupt(out)
            return out
        return real._replace(kernel=th._GemmKernel("fake", kernel))

    def test_one_wrong_value_fails_fp32_reference(self, th, bench_env, monkeypatch):
        def corrupt(out):
            out[5, 7] += 2.0                             # small next to the whole matrix, large for one value
        backend = self._corrupting(th, "float8_e4m3fn", "TensorWise", corrupt)
        monkeypatch.setattr(th, "_low_precision_backend", lambda *a: backend)
        correctness = _run(th, bench_env, "float8_e4m3fn")["params"]["correctness"]
        assert correctness["kernel_rel_err"] < 1e-2      # a whole-matrix error would have passed it
        assert correctness["bad_values"] == 1
        assert correctness["failures"] == ["Wrong result vs FP32 reference"]

    def test_nan_fails_fp32_reference(self, th, bench_env, monkeypatch):
        def corrupt(out):
            out[0, 0] = float("nan")
        backend = self._corrupting(th, "float8_e4m3fn", "TensorWise", corrupt)
        monkeypatch.setattr(th, "_low_precision_backend", lambda *a: backend)
        correctness = _run(th, bench_env, "float8_e4m3fn")["params"]["correctness"]
        assert correctness["bad_values"] == 1
        assert correctness["failures"] == ["Wrong result vs FP32 reference"]

    def test_int8_checks_every_row(self, th, bench_env, monkeypatch):
        monkeypatch.setattr(th, "INT8_REFERENCE_CHUNK_ROWS", 16)

        def corrupt(out):
            out[-1, -1] += 1                             # last row of the last chunk
        backend = self._corrupting(th, "int8", None, corrupt)
        monkeypatch.setattr(th, "_low_precision_backend", lambda *a: backend)
        correctness = _run(th, bench_env, "int8")["params"]["correctness"]
        assert correctness["bad_values"] == 1 and correctness["checked_values"] == 64 * 32
        assert correctness["failures"] == ["Wrong result vs exact integer reference"]

    def test_reference_skipped_when_memory_is_short(self, th, bench_env, allow_cpu, monkeypatch):
        monkeypatch.setattr(th, "_free_device_memory_bytes", lambda dev: 1024)
        correctness = _run(th, bench_env, "float8_e4m3fn")["params"]["correctness"]
        assert correctness["reference"].startswith("skipped: ")
        assert correctness["kernel_rel_err"] is None and correctness["bad_values"] is None
        assert correctness["failures"] == []

    def test_misaligned_shape_is_skipped_with_reason(self, th, bench_env, allow_cpu):
        bench_env[0].k = 100
        result = _run(th, bench_env, "float8_e4m3fn")
        assert th.is_skipped(result) and "K" in result["reason"]

    @pytest.mark.parametrize("hip,precision,k,expected", [
        ("7.0", "mxfp8", 160, 256), ("7.0", "mxfp4", 64, 128), ("7.0", "mxfp8", 256, 256),
        ("7.0", "float8_e4m3fn", 160, 160), (None, "mxfp8", 160, 160),
    ])
    def test_rocm_mx_k_rounds_up_to_128(self, th, monkeypatch, hip, precision, k, expected):
        monkeypatch.setattr(torch.version, "hip", hip)
        assert th.rocm_mx_k(precision, k) == expected

    def test_rocm_mx_k_rounding_is_logged_and_used(self, th, bench_env, monkeypatch, caplog):
        monkeypatch.setattr(torch.version, "hip", "7.0")
        seen = []

        def stop(dev, precision, scaling, shape):
            seen.append(shape.k)
            raise th.LowPrecisionGemmUnsupported("stop")
        monkeypatch.setattr(th, "_ready_low_precision_backend", stop)
        bench_env[0].k = 160
        with caplog.at_level(logging.WARNING):
            _run(th, bench_env, "mxfp8")
        assert seen == [256] and bench_env[0].k == 160
        assert "K=160 rounded up to K=256: on some ROCm versions, mxfp8 can give wrong results or hang" in caplog.text

    def test_unsupported_probe_is_skipped_with_reason(self, th, bench_env, allow_cpu):
        result = _run(th, bench_env, "mxfp8")
        assert th.is_skipped(result) and result["reason"].startswith("mxfp8 is not supported on this device (torch.")

    def test_faulty_gpu_during_probe_is_a_failure_not_a_skip(self, th, bench_env, allow_cpu, monkeypatch):
        def fault(dev):
            raise RuntimeError("HIP error: an illegal memory access was encountered")
        monkeypatch.setattr(th, "_raise_if_device_faulty", fault)
        assert _run(th, bench_env, "mxfp8") is None

    def test_out_of_memory_during_probe_is_not_unsupported(self, th, monkeypatch):
        def oom(a, b, scale_a, scale_b):
            raise th._OUT_OF_MEMORY("out of memory")
        monkeypatch.setattr(th, "_kernel_candidates", lambda p, s: [th._GemmKernel("fake", oom)])
        with pytest.raises(th._OUT_OF_MEMORY):
            th._probe_low_precision_backend(CPU, "float8_e4m3fn", "TensorWise")

    def test_timed_loop_restores_slow_sampling_after_a_crash(self, th, bench_env):
        args, _, thread, log, prn = bench_env
        thread.set_active = MagicMock()

        def crash():
            raise RuntimeError("kernel failed")
        work = th._TimedWork(run_once=crash, operations=1, dtype_label="x", metric="gflops", log_tag="[t]")
        with pytest.raises(RuntimeError):
            th._timed_gemm_loop(args, CPU, log, thread, prn, work)
        assert thread.set_active.call_args_list[-1].args == (False,)


class TestCrossGpuOnlyFailures:

    def test_counts_benchmarks_failed_only_by_the_parent(self, th):
        results = [_gpu(0, _lp_bench("aa")), _gpu(1, _lp_bench("bb")), _gpu(2, _lp_bench("aa")),
                   _gpu(3, _lp_bench("aa", ["Result changed during run"]))]
        th.annotate_cross_gpu_checksums(results)
        assert th.cross_gpu_only_failures(results) == 1     # GPU 3 was already failed by its worker
