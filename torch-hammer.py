#!/usr/bin/env python3
# Copyright 2024-2026 Hewlett Packard Enterprise Development LP
#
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
#
# Author: Isa Wazirzada

# ───────────────────────────────────────────────────────────────────────
from __future__ import annotations

import argparse
import collections
import contextlib
import ctypes
import functools
import glob
import hashlib
import json
import logging
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
import warnings

try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False
try:
    import setproctitle
    SETPROCTITLE_AVAILABLE = True
except ImportError:
    SETPROCTITLE_AVAILABLE = False
# Auto-detect and set ROCM_PATH if not already configured
if "ROCM_PATH" not in os.environ:
    # Try common ROCm installation paths
    rocm_paths = [
        "/opt/rocm",  # Standard symlink
        "/opt/rocm-6.1.0",
        "/opt/rocm-6.0.0",
        "/usr/lib64/rocm",
    ]
    # Also check for versioned installs
    try:
        import glob
        versioned = sorted(glob.glob("/opt/rocm-*"), reverse=True)
        rocm_paths = ["/opt/rocm"] + versioned + rocm_paths
    except Exception:
        pass
    
    for path in rocm_paths:
        if os.path.isdir(path) and os.path.exists(os.path.join(path, "lib", "libamd_smi.so")):
            os.environ["ROCM_PATH"] = path
            break
    else:
        # Fallback
        os.environ["ROCM_PATH"] = "/opt/rocm"

# ───────────────────────────────────────────────────────────────────────
# PRE-TORCH CPU THREADING SETUP  ───────────────────────────────────────
# Set OpenMP environment BEFORE importing torch for optimal CPU performance.
# These must be set before the OpenMP runtime initializes.
# The process CPU mask, captured before torch loads: OpenMP later pins the main thread to one core
# (OMP_PROC_BIND), so sched_getaffinity(0) read after that sees one core's CPUs, not the node's.
_STARTUP_CPU_AFFINITY = frozenset(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None


def _get_physical_core_count_early(cpu_dir: str = "/sys/devices/system/cpu", allowed=None) -> int:
    """Physical cores among ``allowed`` CPUs (the whole node when None), detectable before torch import."""
    try:
        # Linux: count unique (package, core) pairs among allowed CPUs
        cores_seen = set()
        if os.path.isdir(cpu_dir):
            for entry in os.listdir(cpu_dir):
                if entry.startswith("cpu") and entry[3:].isdigit():
                    if allowed is not None and int(entry[3:]) not in allowed:
                        continue
                    topo = os.path.join(cpu_dir, entry, "topology", "core_id")
                    pkg = os.path.join(cpu_dir, entry, "topology", "physical_package_id")
                    if os.path.exists(topo) and os.path.exists(pkg):
                        with open(topo) as f:
                            core_id = f.read().strip()
                        with open(pkg) as f:
                            package_id = f.read().strip()
                        cores_seen.add((package_id, core_id))
            if cores_seen:
                return len(cores_seen)
    except Exception:
        pass
    # macOS
    if platform.system() == "Darwin":
        try:
            import subprocess
            result = subprocess.run(["sysctl", "-n", "hw.physicalcpu"],
                                    capture_output=True, text=True, check=True)
            return int(result.stdout.strip())
        except Exception:
            pass
    # Fallback: assume 2-way SMT
    logical = len(allowed) if allowed else (os.cpu_count() or 1)
    return max(1, logical // 2)

# Set OMP environment early (before torch import) for CPU-only systems
# These are no-ops if GPU is later detected.  Deliberately the whole node: GPU runs inherit this
# value, and CPU runs size their threads from the process affinity in setup_cpu_threading().
if "OMP_NUM_THREADS" not in os.environ:
    _early_cores = _get_physical_core_count_early()
    os.environ["OMP_NUM_THREADS"] = str(_early_cores)
    os.environ["OMP_PROC_BIND"] = "spread"
    os.environ["OMP_PLACES"] = "cores"

from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple
import multiprocessing
import threading

# ───────────────────────────────────────────────────────────────────────
# PRE-TORCH WARNING FILTER  ─────────────────────────────────────────────
# PyTorch probes for NumPy at import time and emits a UserWarning when it
# is absent ("Failed to initialize NumPy: No module named 'numpy'").
# Torch Hammer never uses NumPy, so the message is noise — silence just
# that one case. A NumPy that is present but broken produces a different
# message and is intentionally left visible. Must run BEFORE `import torch`.
# (GitHub issue #41)
warnings.filterwarnings(
    "ignore",
    message=r"Failed to initialize NumPy: No module named 'numpy'",
    category=UserWarning,
)

import torch

# ───────────────────────────────────────────────────────────────────────
# ASCII BANNER  ─────────────────────────────────────────────────────────
TORCH_HAMMER_BANNER = r'''
╔═══════════════════════════════════════════════════════════════════════════╗
║                                                                           ║
║      🔥  ████████╗ ██████╗ ██████╗  ██████╗██╗  ██╗  🔥                   ║
║          ╚══██╔══╝██╔═══██╗██╔══██╗██╔════╝██║  ██║                       ║
║     ░░░░    ██║   ██║   ██║██████╔╝██║     ███████║    ░░░░               ║
║    ░░░░░    ██║   ██║   ██║██╔══██╗██║     ██╔══██║   ░░░░░               ║
║     ░░░░    ██║   ╚██████╔╝██║  ██║╚██████╗██║  ██║    ░░░░               ║
║             ╚═╝    ╚═════╝ ╚═╝  ╚═╝ ╚═════╝╚═╝  ╚═╝                       ║
║                                                                           ║
║         ██╗  ██╗ █████╗ ███╗   ███╗███╗   ███╗███████╗██████╗  🔨         ║
║         ██║  ██║██╔══██╗████╗ ████║████╗ ████║██╔════╝██╔══██╗            ║
║         ███████║███████║██╔████╔██║██╔████╔██║█████╗  ██████╔╝            ║
║         ██╔══██║██╔══██║██║╚██╔╝██║██║╚██╔╝██║██╔══╝  ██╔══██╗   ⚡       ║
║         ██║  ██║██║  ██║██║ ╚═╝ ██║██║ ╚═╝ ██║███████╗██║  ██║            ║
║         ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝     ╚═╝╚═╝     ╚═╝╚══════╝╚═╝  ╚═╝            ║
║                                                                           ║
║            ▄▄▄▄▄▄▄▄▄▄▄   Forged with PyTorch   ▄▄▄▄▄▄▄▄▄▄▄                ║
║           ═══════════════════════════════════════════════════             ║
║                      GPU/CPU/APU Micro-Benchmark Suite                    ║
╚═══════════════════════════════════════════════════════════════════════════╝
'''

# Easter egg quotes for --forge mode
FORGE_QUOTES = [
    "Strike while the GPU is hot! 🔥",
    "Forging tensors in the fires of compute...",
    "The hammer falls, the benchmarks rise.",
    "In the forge of silicon, performance is born.",
    "Every GPU has its breaking point.",
    "Tempering your hardware with mathematical fury.",
    "The anvil of compute awaits your workload.",
    "From raw silicon to refined performance.",
    "Heat, pressure, tensors. The recipe for truth.",
    "Your GPU called. It wants a challenge.",
    "Benchmarking: because 'it feels fast' isn't a metric.",
    "May your thermals be cool and your FLOPS be high.",
    "The forge remembers every tensor it has shaped.",
    "PyTorch + Hammer = Truth about your hardware.",
]

# ANSI color codes for animated banner
ANSI_COLORS = {
    'red': '\033[91m',
    'orange': '\033[38;5;208m',
    'yellow': '\033[93m',
    'white': '\033[97m',
    'reset': '\033[0m',
    'bold': '\033[1m',
    'dim': '\033[2m',
}

def print_banner():
    """Print the Torch Hammer ASCII banner."""
    print(TORCH_HAMMER_BANNER)

def print_forge_banner():
    """Easter egg: Animated banner with fire effect and random quote."""
    import sys
    
    # Check if terminal supports colors
    is_tty = sys.stdout.isatty()
    
    # Fire gradient frames for animation
    fire_frames = [
        ['red', 'orange', 'yellow', 'white'],
        ['orange', 'yellow', 'white', 'yellow'],
        ['yellow', 'white', 'yellow', 'orange'],
        ['white', 'yellow', 'orange', 'red'],
        ['yellow', 'orange', 'red', 'orange'],
        ['orange', 'red', 'orange', 'yellow'],
    ]
    
    banner_lines = TORCH_HAMMER_BANNER.strip().split('\n')
    
    if is_tty:
        # Animated version
        try:
            for frame_idx in range(12):  # 2 full cycles
                colors = fire_frames[frame_idx % len(fire_frames)]
                sys.stdout.write('\033[H\033[J')  # Clear screen
                
                for i, line in enumerate(banner_lines):
                    # Color based on position (top = hottest)
                    color_idx = min(i // 6, len(colors) - 1)
                    color = ANSI_COLORS.get(colors[color_idx], '')
                    reset = ANSI_COLORS['reset']
                    
                    # Make fire emojis and special chars extra bright
                    if is_tty:
                        line = line.replace('🔥', f"{ANSI_COLORS['bold']}🔥{reset}{color}")
                        line = line.replace('🔨', f"{ANSI_COLORS['bold']}🔨{reset}{color}")
                        line = line.replace('⚡', f"{ANSI_COLORS['yellow']}⚡{reset}{color}")
                    
                    print(f"{color}{line}{reset}")
                
                time.sleep(0.15)
            
            # Final static frame with quote
            sys.stdout.write('\033[H\033[J')  # Clear one more time
            color = ANSI_COLORS['orange']
            reset = ANSI_COLORS['reset']
            bold = ANSI_COLORS['bold']
            
            for line in banner_lines:
                print(f"{color}{line}{reset}")
            
            # Random quote
            quote = random.choice(FORGE_QUOTES)
            print()
            print(f"{bold}  ⚒️  {quote}{reset}")
            print()
            
        except (KeyboardInterrupt, Exception):
            # Fallback to static if animation fails
            print(TORCH_HAMMER_BANNER)
            quote = random.choice(FORGE_QUOTES)
            print(f"\n  ⚒️  {quote}\n")
    else:
        # Non-TTY: static banner with quote
        print(TORCH_HAMMER_BANNER)
        quote = random.choice(FORGE_QUOTES)
        print(f"\n  ⚒️  {quote}\n")

# ───────────────────────────────────────────────────────────────────────
# HARDWARE BASELINES  ─────────────────────────────────────────
# Optional: Hardware performance baselines for validation
# By default, validation is DISABLED. To enable:
#   1. Use --baseline-file to load custom baselines from JSON/YAML
#   2. See baselines/ directory for example files
# This empty dict ensures validation is opt-in, not mandatory
HARDWARE_BASELINES = {}

def load_hardware_baselines(filepath: str) -> Dict[str, Any]:
    """Load hardware baselines from external JSON or YAML file."""
    try:
        if filepath.endswith('.yaml') or filepath.endswith('.yml'):
            if not YAML_AVAILABLE:
                print(f"Warning: Cannot load {filepath} - PyYAML not installed")
                return {}
            import yaml
            with open(filepath, 'r') as f:
                return yaml.safe_load(f)
        elif filepath.endswith('.json'):
            import json
            with open(filepath, 'r') as f:
                return json.load(f)
        else:
            print(f"Warning: Unknown baseline file format: {filepath}")
            return {}
    except Exception as e:
        print(f"Warning: Could not load baseline file {filepath}: {e}")
        return {}


def _low_precision_format_of(dtype_label: str) -> Optional[LowPrecisionFormat]:
    """Look up the low-precision format named in a dtype label such as "float8_e5m2/RowWise"; None for other dtypes."""
    return LOW_PRECISION_GEMM_FORMATS.get(dtype_label.replace('torch.', '').split('/')[0])


def _baseline_dtype_key(bench_config: dict, dtype: str) -> str:
    """Pick the baseline key for a dtype: the full label (e.g. "float8_e4m3fn/RowWise") if the baseline
    lists it, otherwise the format name before the slash."""
    return dtype if dtype in bench_config else dtype.split('/')[0]


def validate_performance(model_name: str, benchmark: str, dtype: str, measured_value: float, 
                        unit: str = "gflops", tf32_mode: bool = False, 
                        logger = None,
                        efficiency_warn_pct: float = 70.0, 
                        baselines: Dict[str, Any] = None) -> Dict[str, Any]:
    """
    Validate measured performance against hardware baselines for ALL benchmarks.
    
    Supports two baseline formats:
    
    1. NEW (target-based):
       benchmarks:
         batched_gemm:
           float32:
             target_gflops: 49000.0
             min_efficiency: 90.0
    
    2. OLD (theoretical peak):
       fp32_tflops: 66.9
       memory_bandwidth_gbps: 4800.0
    
    NEW format takes precedence. Falls back to OLD for backward compatibility.
    
    Returns validation result with warnings if performance is unexpectedly low.
    Optional validation - gracefully skips if baselines not available.
    """
    result = {
        'valid': True,
        'baseline': None,
        'expected': None,
        'efficiency': None,
        'warning': None
    }
    
    # Use provided baselines or fall back to built-in
    baseline_db = baselines if baselines is not None else HARDWARE_BASELINES
    
    # Skip validation if no baselines available
    if not baseline_db:
        return result
    
    # Find matching baseline
    baseline = None
    for known_model, specs in baseline_db.items():
        if known_model in model_name:
            baseline = specs
            break
    
    if not baseline:
        return result  # No baseline available for this hardware
    
    result['baseline'] = baseline
    
    # Normalize benchmark and dtype names for lookup
    benchmark_normalized = benchmark.lower().replace(' ', '_').replace('-', '_')
    dtype_normalized = dtype.replace('torch.', '')
    
    # TRY NEW FORMAT FIRST: benchmarks.<name>.<dtype>.target_*
    benchmarks_section = baseline.get('benchmarks', {})
    if benchmarks_section and benchmark_normalized in benchmarks_section:
        bench_config = benchmarks_section[benchmark_normalized]
        
        # Handle TF32 mode (special case - uses float32 tensor but different target)
        dtype_lookup = 'tf32' if tf32_mode else _baseline_dtype_key(bench_config, dtype_normalized)
        
        if dtype_lookup in bench_config:
            dtype_config = bench_config[dtype_lookup]
            
            # Get target value based on unit
            target = None
            if unit.lower() in ['gflop/s', 'gflops']:
                target = dtype_config.get('target_gflops')
            elif unit.lower() in ['gb/s', 'gbps']:
                target = dtype_config.get('target_gbps')
            elif unit.lower() in ['mlup/s', 'mlups']:
                target = dtype_config.get('target_mlups')
            elif unit.lower() in ['img/s', 'images/s']:
                target = dtype_config.get('target_imgps')
            elif unit.lower() in ['gop/s', 'gops']:
                target = dtype_config.get('target_gops')
            
            if target:
                result['expected'] = target
                efficiency = (measured_value / target) * 100.0
                result['efficiency'] = efficiency
                
                # Get benchmark-specific threshold or fall back to default
                threshold = dtype_config.get('min_efficiency', efficiency_warn_pct)
                
                # Validate
                if efficiency < threshold:
                    result['valid'] = False
                    result['warning'] = f"[WARN] Performance below target: {efficiency:.1f}% of expected {target:.1f} {unit} (threshold: {threshold:.0f}%)"
                    if logger:
                        logger.warning(f"Performance below target: {measured_value:.1f} {unit} vs {target:.1f} {unit} expected ({efficiency:.1f}%)")
                elif efficiency >= 100.0:
                    if logger:
                        logger.info(f"✅ Excellent performance: {efficiency:.1f}% of target ({target:.1f} {unit})")
                elif efficiency >= threshold:
                    if logger:
                        logger.info(f"✅ Good performance: {efficiency:.1f}% of target ({target:.1f} {unit})")
                
                return result  # NEW format handled successfully
    
    # FALLBACK TO OLD FORMAT: fp32_tflops, memory_bandwidth_gbps
    benchmark_upper = benchmark.upper()
    
    # Determine expected performance based on benchmark and dtype
    
    # COMPUTE-BOUND TESTS: Validate against TFLOPS
    if benchmark_upper in ['BATCHED GEMM', 'GEMM', 'CONVOLUTION', 'EINSUM ATTENTION', '3D FFT']:
        peak_unit = 'TFLOPS'
        low_precision = _low_precision_format_of(dtype)
        if low_precision is not None:
            expected_tflops = baseline.get(low_precision.baseline_key, None)
            dtype_key = low_precision.baseline_key.split('_')[0].upper()
            peak_unit = 'TOPS' if low_precision.unit == 'GOP/s' else 'TFLOPS'
        elif tf32_mode and 'tf32_tflops' in baseline:
            expected_tflops = baseline['tf32_tflops']
            dtype_key = 'TF32'
        elif dtype in ['float32', 'torch.float32']:
            expected_tflops = baseline.get('fp32_tflops', None)
            dtype_key = 'FP32'
        elif dtype in ['float64', 'torch.float64']:
            expected_tflops = baseline.get('fp64_tflops', None)
            dtype_key = 'FP64'
        elif dtype in ['float16', 'torch.float16', 'bfloat16', 'torch.bfloat16']:
            expected_tflops = baseline.get('fp16_tflops', None)
            dtype_key = 'FP16'
        elif dtype in ['complex64', 'torch.complex64']:
            # Complex64 uses 2x float32 ops, similar throughput to FP32
            expected_tflops = baseline.get('fp32_tflops', None)
            dtype_key = 'Complex64'
        elif dtype in ['complex128', 'torch.complex128']:
            # Complex128 uses 2x float64 ops
            expected_tflops = baseline.get('fp64_tflops', None)
            dtype_key = 'Complex128'
        else:
            return result
        
        if expected_tflops:
            result['expected'] = expected_tflops
            measured_tflops = measured_value / 1000.0  # Convert GFLOPS to TFLOPS
            efficiency = (measured_tflops / expected_tflops) * 100.0
            result['efficiency'] = efficiency
            
            # Different efficiency thresholds for different benchmarks
            if benchmark_upper in ['CONVOLUTION', '3D FFT']:
                # Conv/FFT can be slightly lower due to memory access patterns
                threshold = efficiency_warn_pct * 0.85  # 85% of threshold (e.g., 60% instead of 70%)
            else:
                threshold = efficiency_warn_pct
            
            # Warn if efficiency is below threshold
            if efficiency < threshold:
                result['valid'] = False
                result['warning'] = f"[WARN] Low efficiency: {efficiency:.1f}% of peak {dtype_key} ({expected_tflops:.1f} {peak_unit})"
                if logger:
                    logger.warning(f"Performance below expected: {measured_tflops:.1f} {peak_unit} vs "
                                   f"{expected_tflops:.1f} {peak_unit} peak ({efficiency:.1f}%)")
            elif efficiency > 95.0:
                if logger:
                    logger.info(f"Excellent performance: {efficiency:.1f}% of peak {dtype_key}")
    
    # MEMORY-BOUND TESTS: Validate against memory bandwidth (GB/s)
    elif benchmark_upper in ['MEMORY TRAFFIC', 'HEAT EQUATION', 'SCHRÖDINGER EQUATION']:
        expected_bandwidth = baseline.get('memory_bandwidth_gbps', None)
        
        if expected_bandwidth:
            result['expected'] = expected_bandwidth
            # measured_value is already in GB/s for these benchmarks
            efficiency = (measured_value / expected_bandwidth) * 100.0
            result['efficiency'] = efficiency
            
            # Memory-bound codes typically achieve 60-90% of peak BW
            mem_threshold = efficiency_warn_pct * 0.7  # Lower threshold for memory tests (e.g., 50% instead of 70%)
            
            if efficiency < mem_threshold:
                result['valid'] = False
                result['warning'] = f"[WARN] Low memory efficiency: {efficiency:.1f}% of peak BW ({expected_bandwidth:.1f} GB/s)"
                if logger:
                    logger.warning(f"Memory bandwidth below expected: {measured_value:.1f} GB/s vs {expected_bandwidth:.1f} GB/s peak ({efficiency:.1f}%)")
            elif efficiency > 85.0:
                if logger:
                    logger.info(f"Excellent memory bandwidth: {efficiency:.1f}% of peak")
    
    return result

# ───────────────────────────────────────────────────────────────────────
# 1.  TELEMETRY  ────────────────────────────────────────────────────────
class TelemetryBase:
    """Abstract base; subclasses fill `supported` and `read()`"""

    supported: List[str] = ["vendor", "model", "device_id"]

    def read(self) -> Dict[str, Any]:
        raise NotImplementedError

    def schema(self) -> List[str]:
        return self.supported
    
    def get_stats(self, skip_first_n=0) -> Dict[str, Any]:
        """Return min/max statistics collected during benchmark."""
        return {}
    
    def reset_stats(self):
        """Clear accumulated statistics to start fresh."""
        pass

    def shutdown(self):
        pass


# ── NVIDIA ‑ NVML ─────────────────────────────────────────────────────
class NVMLTelemetry(TelemetryBase):
    supported = [
        "hostname", "vendor", "model", "device_id", "serial",
        "sm_util", "mem_bw_util", "mem_util",
        "gpu_clock", "mem_clock", "vbst_sync",
        "power_W", "temp_gpu_C", "temp_hbm_C",
        "mem_used_MB", "mem_total_MB", "mem_free_MB",
        "hw_slowdown", "sw_slowdown", "power_limit", "throttled",
    ]
    def __init__(self, index):
        import socket
        try:
            import pynvml as nv
            nv.nvmlInit()
        except ImportError:
            print("The pynvml package is missing, exiting...")
            sys.exit(1)
        # Nice trick from
        # https://stackoverflow.com/questions/30185706/what-is-the-correct-way-of-getting-a-base-or-short-hostname
        self.hostname = socket.gethostname().split('.', 1)[0]
        self.nv = nv
        self.h = nv.nvmlDeviceGetHandleByIndex(index)
        self.idx = index
        self._model = nv.nvmlDeviceGetName(self.h)
        self.hbm_temp_available = False
        if hasattr(self.nv, "NVML_TEMPERATURE_SENSOR_MEMORY"):
            self.hbm_temp_available = True
        # Min/max/mean tracking for telemetry
        self.readings = {
            'temp_gpu_C': [], 'temp_hbm_C': [], 'power_W': [],
            'gpu_clock': [], 'sm_util': [], 'mem_bw_util': [],
            'mem_used_MB': [], 'vbst_sync': []
        }
        # Track if throttling occurred at any point
        self.throttle_detected = False
        self.hw_slowdown_count = 0
        self.sw_slowdown_count = 0
        self.power_limit_count = 0
        self.max_temp_hbm = 0  # Initialize HBM temp tracking
        # Track max power limit and ECC errors
        try:
            self.power_limit_W = nv.nvmlDeviceGetPowerManagementLimit(self.h) / 1000.0
        except Exception:
            self.power_limit_W = None  # Not supported on this GPU
        self.ecc_errors_initial = self._get_ecc_errors()
        self.ecc_errors_current = 0

    def read(self):
        nv, h = self.nv, self.h
        gpu_clock = nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)
        power_W = nv.nvmlDeviceGetPowerUsage(h) / 1e3
        temp_gpu_C = nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)
        util_rates = nv.nvmlDeviceGetUtilizationRates(h)  # Call once, reuse
        
        # Read VBST (VBOOST sync status)
        vbst_sync = "N/A"
        try:
            vbst_sync = nv.nvmlDeviceGetSyncBoostParts(h)
        except Exception:
            pass  # VBST not available on all GPU models
        
        d = {
            "vendor": "NVIDIA",
            "model": self._model,
            "device_id": self.idx,
            "hostname": self.hostname,
            "serial": nv.nvmlDeviceGetSerial(h),
            "sm_util": util_rates.gpu,
            "mem_bw_util": util_rates.memory,
            "gpu_clock": gpu_clock,
            "mem_clock": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM),
            "vbst_sync": vbst_sync,
            "power_W": power_W,
            "temp_gpu_C": temp_gpu_C,
        }
        
        # HBM temperature - always include field for CSV alignment
        if self.hbm_temp_available:
            try:
                temp_hbm = nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_SENSOR_MEMORY)
                d["temp_hbm_C"] = temp_hbm
                self.max_temp_hbm = max(self.max_temp_hbm, temp_hbm)
            except Exception:
                d["temp_hbm_C"] = "N/A"  # Sensor query failed
        else:
            d["temp_hbm_C"] = "N/A"
        
        # Memory usage tracking
        try:
            mem_info = nv.nvmlDeviceGetMemoryInfo(h)
            d["mem_used_MB"] = mem_info.used / 1024**2
            d["mem_total_MB"] = mem_info.total / 1024**2
            d["mem_free_MB"] = mem_info.free / 1024**2
        except Exception as e:
            logging.debug(f"GPU {self.idx} memory read failed: {e}")
            d["mem_used_MB"] = "N/A"
            d["mem_total_MB"] = "N/A"
            d["mem_free_MB"] = "N/A"
        
        # Collect readings for statistics
        self.readings['temp_gpu_C'].append(temp_gpu_C)
        self.readings['power_W'].append(power_W)
        self.readings['gpu_clock'].append(gpu_clock)
        self.readings['sm_util'].append(d['sm_util'])
        self.readings['mem_bw_util'].append(d['mem_bw_util'])
        if d['temp_hbm_C'] != 'N/A':
            self.readings['temp_hbm_C'].append(d['temp_hbm_C'])
        if d['mem_used_MB'] != 'N/A':
            self.readings['mem_used_MB'].append(d['mem_used_MB'])
        if vbst_sync != 'N/A':
            self.readings['vbst_sync'].append(vbst_sync)
        
        # Check for throttling - full reasons except SW Power Cap
        try:
            reasons = nv.nvmlDeviceGetCurrentClocksThrottleReasons(h)
            hw_slowdown = bool(reasons & nv.nvmlClocksThrottleReasonHwSlowdown)
            sw_slowdown = bool(reasons & nv.nvmlClocksThrottleReasonSwThermalSlowdown)
            power_limit = bool(reasons & nv.nvmlClocksThrottleReasonHwPowerBrakeSlowdown)
            d["hw_slowdown"] = 1 if hw_slowdown else 0
            d["sw_slowdown"] = 1 if sw_slowdown else 0
            d["power_limit"] = 1 if power_limit else 0
            d["throttled"] = 1 if (hw_slowdown or sw_slowdown or power_limit) else 0
            
            # Track throttling events
            if hw_slowdown or sw_slowdown or power_limit:
                self.throttle_detected = True
                if hw_slowdown:
                    self.hw_slowdown_count += 1
                if sw_slowdown:
                    self.sw_slowdown_count += 1
                if power_limit:
                    self.power_limit_count += 1
        except Exception as e:
            logging.debug(f"GPU {self.idx} throttle query failed: {e}")
            d["hw_slowdown"] = 0
            d["sw_slowdown"] = 0
            d["power_limit"] = 0
            d["throttled"] = 0

        return d

    def get_stats(self, skip_first_n=0):
        """Return min/mean/max statistics collected during benchmark.
        
        Args:
            skip_first_n: Skip first N readings when calculating mean (to avoid warmup skew)
        """
        stats = {}
        for key, vals in self.readings.items():
            if vals:
                # Use all values for min/max, skip first N for mean
                stats[f"{key}_min"] = min(vals)
                vals_for_mean = vals[skip_first_n:] if len(vals) > skip_first_n else vals
                stats[f"{key}_mean"] = statistics.mean(vals_for_mean)
                stats[f"{key}_max"] = max(vals)
        return stats
    
    def reset_stats(self):
        """Clear accumulated statistics to start fresh."""
        for key in self.readings:
            self.readings[key] = []
        self.throttle_detected = False
        self.hw_slowdown_count = 0
        self.sw_slowdown_count = 0
        self.power_limit_count = 0
        self.ecc_errors_initial = self._get_ecc_errors()
    
    def _get_ecc_errors(self):
        """Get total ECC errors (single-bit + double-bit, volatile + aggregate)."""
        try:
            nv, h = self.nv, self.h
            sbe_volatile = nv.nvmlDeviceGetTotalEccErrors(h, nv.NVML_MEMORY_ERROR_TYPE_CORRECTED, nv.NVML_VOLATILE_ECC)
            dbe_volatile = nv.nvmlDeviceGetTotalEccErrors(h, nv.NVML_MEMORY_ERROR_TYPE_UNCORRECTED, nv.NVML_VOLATILE_ECC)
            return sbe_volatile + dbe_volatile
        except Exception:
            return 0
    
    def check_thermal_warnings(self, log=None, temp_warn=90.0, temp_critical=95.0, power_warn_pct=98.0) -> Dict[str, Any]:
        """Check for thermal or power warnings. Returns dict with warnings.
        
        Args:
            log: Logger instance for warnings
            temp_warn: Temperature warning threshold in Celsius
            temp_critical: Temperature critical threshold in Celsius  
            power_warn_pct: Power limit warning threshold in percent
        """
        warnings = {'thermal': [], 'power': [], 'ecc': []}
        
        # Check HBM temperature limits (NVIDIA)
        if 'temp_hbm_C_max' in self.get_stats():
            hbm_max = self.get_stats()['temp_hbm_C_max']
            if hbm_max >= temp_critical:
                msg = f"[CRIT] HBM temperature reached {hbm_max}°C (limit: {temp_critical}°C)"
                warnings['thermal'].append(msg)
                if log:
                    log.error(msg)
            elif hbm_max >= temp_warn:
                msg = f"[WARN] HBM temperature reached {hbm_max}°C (approaching {temp_critical}°C limit)"
                warnings['thermal'].append(msg)
                if log:
                    log.warning(msg)
        
        # Check GPU temperature (fallback for non-HBM or other telemetry)
        if 'temp_gpu_C_max' in self.get_stats():
            gpu_max = self.get_stats()['temp_gpu_C_max']
            if gpu_max >= temp_critical:
                msg = f"[CRIT] GPU temperature reached {gpu_max}°C (limit: {temp_critical}°C)"
                warnings['thermal'].append(msg)
                if log:
                    log.error(msg)
            elif gpu_max >= temp_warn:
                msg = f"[WARN] GPU temperature reached {gpu_max}°C (approaching {temp_critical}°C limit)"
                warnings['thermal'].append(msg)
                if log:
                    log.warning(msg)
        
        # Check power limit proximity
        if self.power_limit_W and 'power_W_max' in self.get_stats():
            power_max = self.get_stats()['power_W_max']
            power_pct = (power_max / self.power_limit_W) * 100
            if power_pct >= power_warn_pct:
                msg = f"[WARN] Power limit reached: {power_max:.0f}W / {self.power_limit_W:.0f}W ({power_pct:.1f}%)"
                warnings['power'].append(msg)
                if log:
                    log.warning(msg)
        
        # Check for new ECC errors (NVIDIA)
        current_ecc = self._get_ecc_errors()
        new_ecc = current_ecc - self.ecc_errors_initial
        if new_ecc > 0:
            msg = f"[WARN] Detected {new_ecc} new ECC error(s) during benchmark"
            warnings['ecc'].append(msg)
            if log:
                log.warning(msg)
        self.ecc_errors_current = new_ecc
        
        return warnings
    
    def shutdown(self):
        self.nv.nvmlShutdown()


# ── AMD ROCm (rocm-smi) ───────────────────────────────────────────────
# Newer AMD GPUs report "N/A" for throttle_status. Instead, gpu_metrics keeps a running total of
# the time the GPU spent held back by each limit: the power cap (ppt), chip temperature, memory
# temperature, voltage regulator temperature, and the PROCHOT overheat signal.
_AMD_RESIDENCY_FIELDS = {'ppt': 'ppt_residency_acc', 'socket_thm': 'socket_thm_residency_acc',
                         'hbm_thm': 'hbm_thm_residency_acc', 'vr_thm': 'vr_thm_residency_acc',
                         'prochot': 'prochot_residency_acc'}
# The limits that count as thermal throttling. The power cap is left out on purpose.
_AMD_THERMAL_RESIDENCY = ('socket_thm', 'hbm_thm', 'vr_thm', 'prochot')


def _amd_power_limit_w(amdsmi, handle, index: int) -> Optional[float]:
    """Read the GPU's power cap in watts, or None if amdsmi cannot report it.

    amdsmi normally reports the cap in microwatts. A value above 100,000 cannot be watts, so it
    is converted from microwatts; a smaller value is taken to be watts already.
    """
    try:
        cap = amdsmi.amdsmi_get_power_cap_info(handle).get('power_cap')
    except Exception as e:
        logging.debug(f"AMD GPU {index} power cap query failed: {e}")
        return None
    if not isinstance(cap, (int, float)) or isinstance(cap, bool) or cap <= 0:
        return None
    return cap / 1e6 if cap > 100_000 else float(cap)


class RocmTelemetry(TelemetryBase):
    GPU_FIELDS = [
        "vendor", "model", "device_id", "serial", "sm_util", "mem_util",
        "gpu_clock", "mem_clock", "power_W", "temp_gpu_C",
        "mem_used_MB", "mem_total_MB", "mem_free_MB", "throttled"
    ]
    CPU_FIELDS = [
        "vendor", "model", "device_id", "serial", "cpu_power_W", "soc_temp_C"
    ]

    def __init__(self, index):
        import socket
        import amdsmi
        from amdsmi.amdsmi_exception import AmdSmiException
        from amdsmi import AmdSmiInitFlags
        os.environ["AMDSMI_GPU_METRICS_CACHE_MS"] = str(200)
        self.hostname = socket.gethostname().split('.', 1)[0]
        self.amdsmi = amdsmi  # Store module reference for use in read()
        self.idx = index  # Store PyTorch device index for correct GPU labeling
        amdsmi.amdsmi_init()
        self.handles = amdsmi.amdsmi_get_processor_handles()
        self.handle = self.handles[index]
        board_info = amdsmi.amdsmi_get_gpu_board_info(self.handle)

        # amdsmi reports a missing field as an empty string or "N/A"; treat both as unknown.
        def known(val):
            return val if isinstance(val, str) and val.strip() and val.strip() != "N/A" else None

        # Try asic_info if board_info is empty
        try:
            asic_info = amdsmi.amdsmi_get_gpu_asic_info(self.handle)
        except Exception:
            asic_info = {}
        self._model = (known(board_info.get("product_name")) or
                       known(board_info.get("model_number")) or
                       known(asic_info.get("market_name")))
        if not self._model:
            # amdsmi may report no product name; fall back to PyTorch's device name.
            try:
                self._model = known(torch.cuda.get_device_name(index)) or "AMD GPU"
            except Exception:
                self._model = "AMD GPU"
        
        # Get serial number - try multiple sources
        valid_serial = known
        
        self._serial = None
        # Try board_info first
        for key in ["product_serial", "serial_number", "serial", "fru_id"]:
            if valid_serial(board_info.get(key)):
                self._serial = board_info[key]
                break
        # Try asic_info (asic_serial is usually the best source on MI300A)
        if not self._serial:
            for key in ["asic_serial", "serial"]:
                if valid_serial(asic_info.get(key)):
                    self._serial = asic_info[key]
                    break
        # Try UUID as fallback
        if not self._serial:
            try:
                uuid = amdsmi.amdsmi_get_gpu_device_uuid(self.handle)
                if valid_serial(uuid):
                    self._serial = uuid
            except Exception:
                pass
        # Try VBIOS serial
        if not self._serial:
            try:
                vbios_info = amdsmi.amdsmi_get_gpu_vbios_info(self.handle)
                for key in ["serial", "part_number"]:
                    if valid_serial(vbios_info.get(key)):
                        self._serial = vbios_info[key]
                        break
            except Exception:
                pass
        if not self._serial:
            self._serial = "N/A"
        self._ptype = amdsmi.amdsmi_get_processor_type(self.handle)
        self._is_gpu = isinstance(self._ptype, dict) and self._ptype.get('processor_type') == 'AMD_GPU'
        
        # If processor_type detection failed, try to detect GPU by calling a GPU-specific API
        if not self._is_gpu:
            try:
                # Try to get GPU metrics - this only works on actual GPUs
                test_metrics = amdsmi.amdsmi_get_gpu_metrics_info(self.handle)
                if test_metrics and isinstance(test_metrics, dict):
                    self._is_gpu = True
                    logging.debug(f"AMD device {index}: Detected as GPU via metrics API")
            except Exception:
                pass  # Not a GPU or API not available
        
        logging.debug(f"AMD device {index}: ptype={self._ptype}, is_gpu={self._is_gpu}, model={self._model}")
        self.supported = self.GPU_FIELDS if self._is_gpu else self.CPU_FIELDS
        # Telemetry tracking
        self.readings = {
            'temp_gpu_C': [], 'power_W': [], 'gpu_clock': [],
            'sm_util': [], 'mem_util': [], 'mem_used_MB': []
        }
        # Track if throttling occurred at any point
        self.throttle_detected = False
        self.throttle_count = 0
        self.thermal_throttle_count = 0
        self._residency_prev = None       # limit counters at the last reading, to see which went up
        # Track if we've warned about unsupported CPU/APU metrics (warn once, not every read)
        self._cpu_power_warned = False
        self._cpu_temp_warned = False
        
        self.power_limit_W = _amd_power_limit_w(amdsmi, self.handle, index) if self._is_gpu else None

    def read(self):
        if self._is_gpu:  # GPU
            # Use gpu_metrics_info for comprehensive telemetry in one call
            try:
                metrics = self.amdsmi.amdsmi_get_gpu_metrics_info(self.handle)
            except Exception as e:
                logging.warning(f"AMD GPU metrics read failed: {e}")
                metrics = {}
            
            # GPU Utilization (from metrics)
            util = metrics.get('average_gfx_activity', 'N/A')
            
            # Memory Utilization (from metrics)
            mem_util = metrics.get('average_umc_activity', 'N/A')
            
            # GPU Clock (from metrics, already in MHz)
            gpu_clk = metrics.get('current_gfxclk', metrics.get('average_gfxclk_frequency', 'N/A'))
            if gpu_clk == 'N/A' or gpu_clk == 0:
                gpu_clk = "N/A"
            
            # Memory Clock (from metrics, already in MHz)
            mem_clk = metrics.get('current_uclk', metrics.get('average_uclk_frequency', 'N/A'))
            if mem_clk == 'N/A' or mem_clk == 0:
                mem_clk = "N/A"
            
            # Power — try current first (MI300), then average (MI250).
            # Keys may exist with value 'N/A' or 0; treat both as missing.
            power = metrics.get('current_socket_power')
            if power in (None, 'N/A', 0):
                power = metrics.get('average_socket_power')
            if power in (None, 'N/A', 0):
                power = "N/A"
            
            # Temperature (from metrics, try multiple sources)
            temp = metrics.get('temperature_edge', 'N/A')
            if temp == 'N/A' or temp is None:
                temp = metrics.get('temperature_hotspot', 'N/A')
            if temp == 'N/A' or temp is None:
                temp = metrics.get('temperature_mem', 'N/A')
            
            # Memory usage (still need separate API calls)
            try:
                mem_total = self.amdsmi.amdsmi_get_gpu_memory_total(self.handle, self.amdsmi.AmdSmiMemoryType.VRAM)
                mem_used = self.amdsmi.amdsmi_get_gpu_memory_usage(self.handle, self.amdsmi.AmdSmiMemoryType.VRAM)
                mem_total_MB = mem_total / 1024**2
                mem_used_MB = mem_used / 1024**2
                mem_free_MB = mem_total_MB - mem_used_MB
            except Exception as e:
                logging.warning(f"AMD memory usage read failed: {e}")
                mem_used_MB = mem_total_MB = mem_free_MB = "N/A"
            
            # AMD throttle detection, from the metrics already fetched above.
            # Newer GPUs report "N/A" in throttle_status and count the time spent at each limit
            # instead. If a counter went up since the last reading, the GPU hit that limit in between.
            # Only temperature limits count as throttling. Running at the power cap is normal under
            # full load, so it is not reported (the NVIDIA code ignores its software power cap too).
            # Older GPUs report a throttle_status bitmask instead of the counters.
            throttled = 0
            thermal_slowdown = 0  # Per-sample thermal flag (melt mode ignores power-cap throttling)
            throttle_reason = ""
            try:
                rises = self._residency_rises(metrics)
                if rises is not None:
                    thermal = [name for name in _AMD_THERMAL_RESIDENCY if rises.get(name, 0) > 0]
                    if thermal:
                        throttled = thermal_slowdown = 1
                        self.throttle_detected = True
                        self.throttle_count += 1
                        self.thermal_throttle_count += 1
                        throttle_reason = "THERMAL(" + ",".join(thermal) + ")"
                        logging.debug(f"AMD GPU throttle: {throttle_reason}")
                    raw_status = None                  # the counters are trusted; ignore the bitmask
                else:
                    raw_status = metrics.get('throttle_status', 0)
                # amdsmi reports an unsupported field as "N/A". That means unknown, not throttled.
                throttle_status = raw_status if isinstance(raw_status, int) and not isinstance(raw_status, bool) else 0
                # Bit meanings vary between GPU generations. Bit 0 is the power cap, which is normal, so it is ignored.
                if throttle_status & ~0x1:
                    throttled = 1
                    self.throttle_detected = True
                    self.throttle_count += 1
                    
                    reasons = []
                    if throttle_status & 0x2:  # Thermal limit
                        reasons.append("THERMAL")
                        thermal_slowdown = 1
                        self.thermal_throttle_count += 1
                    if throttle_status & 0x4:  # Current limit
                        reasons.append("CURRENT")
                    if not reasons:
                        reasons.append(f"0x{throttle_status:x}")  # Unknown bits, show hex
                    
                    throttle_reason = ",".join(reasons)
                    logging.debug(f"AMD GPU throttle: status=0x{throttle_status:x} ({throttle_reason})")
            except Exception as e:
                logging.debug(f"AMD GPU throttle check failed: {e}")
                throttled = 0
            
            # Collect readings for statistics
            if util != 'N/A':
                self.readings['sm_util'].append(util)
            if mem_util != 'N/A':
                self.readings['mem_util'].append(mem_util)
            if gpu_clk != 'N/A':
                self.readings['gpu_clock'].append(gpu_clk)
            if power != 'N/A':
                self.readings['power_W'].append(power)
            if temp != 'N/A':
                self.readings['temp_gpu_C'].append(temp)
            if mem_used_MB != 'N/A':
                self.readings['mem_used_MB'].append(mem_used_MB)
            
            return {
                "vendor": "AMD",
                "model": self._model,
                "device_id": self.idx,
                "hostname": self.hostname,
                "serial": self._serial,
                "sm_util": util,
                "mem_util": mem_util,
                "gpu_clock": gpu_clk,
                "mem_clock": mem_clk,
                "power_W": power,
                "temp_gpu_C": temp,
                "mem_used_MB": mem_used_MB,
                "mem_total_MB": mem_total_MB,
                "mem_free_MB": mem_free_MB,
                "throttled": throttled,
                "thermal_slowdown": thermal_slowdown,
            }
        else:  # CPU/APU
            try:
                power = self.amdsmi.amdsmi_get_cpu_socket_power(self.handle) / 1000.0
            except Exception as e:
                if not self._cpu_power_warned:
                    logging.debug(f"AMD CPU/APU power not available (HSMP not supported): {e}")
                    self._cpu_power_warned = True
                power = "N/A"
            try:
                temp = self.amdsmi.amdsmi_get_cpu_socket_temperature(self.handle)
            except Exception as e:
                if not self._cpu_temp_warned:
                    logging.debug(f"AMD CPU/APU temp not available (HSMP not supported): {e}")
                    self._cpu_temp_warned = True
                temp = "N/A"
            return {
                "vendor": "AMD",
                "model": self._model,
                "device_id": self.idx,
                "hostname": self.hostname,
                "serial": self._serial,
                "cpu_power_W": power,
                "soc_temp_C": temp,
            }

    def get_stats(self, skip_first_n=0):
        """Return min/mean/max statistics collected during benchmark.
        
        Args:
            skip_first_n: Skip first N readings when calculating mean (to avoid warmup skew)
        """
        stats = {}
        for key, vals in self.readings.items():
            if vals:
                stats[f"{key}_min"] = min(vals)
                vals_for_mean = vals[skip_first_n:] if len(vals) > skip_first_n else vals
                stats[f"{key}_mean"] = statistics.mean(vals_for_mean)
                stats[f"{key}_max"] = max(vals)
        return stats
    
    def _residency_rises(self, metrics) -> Optional[Dict[str, int]]:
        """Return how much each limit counter went up since the previous reading.

        Returns None if this GPU has none of these counters (the caller then uses throttle_status),
        and an empty dict on the first reading, when there is nothing to compare with.
        """
        current = {name: metrics.get(field) for name, field in _AMD_RESIDENCY_FIELDS.items()}
        current = {name: v for name, v in current.items() if isinstance(v, int) and not isinstance(v, bool)}
        if not current:
            return None
        previous, self._residency_prev = self._residency_prev, current
        if previous is None:
            return {}
        return {name: v - previous[name] for name, v in current.items()
                if name in previous and v >= previous[name]}      # skip a counter that went down (wrapped or reset)

    def reset_stats(self):
        """Clear accumulated statistics to start fresh."""
        for key in self.readings:
            self.readings[key] = []
        self.throttle_detected = False
        self.throttle_count = 0
        self.thermal_throttle_count = 0
        self._residency_prev = None       # limit time from before the reset is not charged to the next benchmark

    def check_thermal_warnings(self, log=None, temp_warn=90.0, temp_critical=95.0, power_warn_pct=98.0) -> Dict[str, Any]:
        """Check for thermal or power warnings on AMD GPU/APU.
        
        Args:
            log: Logger instance for warnings
            temp_warn: Temperature warning threshold in Celsius
            temp_critical: Temperature critical threshold in Celsius  
            power_warn_pct: Power limit warning threshold in percent
        """
        warnings = {'thermal': [], 'power': [], 'throttle': []}
        
        # Check GPU temperature (for GPUs only)
        if self._is_gpu and 'temp_gpu_C_max' in self.get_stats():
            gpu_max = self.get_stats()['temp_gpu_C_max']
            if gpu_max >= temp_critical:
                msg = f"[CRIT] GPU temperature reached {gpu_max}°C (limit: {temp_critical}°C)"
                warnings['thermal'].append(msg)
                if log:
                    log.error(msg)
            elif gpu_max >= temp_warn:
                msg = f"[WARN] GPU temperature reached {gpu_max}°C (approaching {temp_critical}°C limit)"
                warnings['thermal'].append(msg)
                if log:
                    log.warning(msg)
        
        # Check power limit proximity (for GPUs with power cap info)
        if self.power_limit_W and 'power_W_max' in self.get_stats():
            power_max = self.get_stats()['power_W_max']
            power_pct = (power_max / self.power_limit_W) * 100
            if power_pct >= power_warn_pct:
                msg = f"[WARN] Power limit reached: {power_max:.0f}W / {self.power_limit_W:.0f}W ({power_pct:.1f}%)"
                warnings['power'].append(msg)
                if log:
                    log.warning(msg)
        
        # Report THERMAL throttling only (power cap throttling is expected/normal)
        if self.thermal_throttle_count > 0:
            msg = f"[WARN] THERMAL throttling detected in {self.thermal_throttle_count} telemetry reading(s)"
            warnings['throttle'].append(msg)
            if log:
                log.warning(msg)
        
        return warnings
    
    def shutdown(self):
        try:
            self.amdsmi.amdsmi_shut_down()
        except Exception:
            pass



# ── Intel dGPU (Placeholder) ─────────────────────────────────────────
class IntelTelemetry(TelemetryBase):
    def __init__(self, index):
        import socket
        self.idx = index
        self.hostname = socket.gethostname().split('.', 1)[0]

    def read(self):
        return {
            "vendor": "Intel",
            "model": "Intel_GPU",
            "device_id": self.idx,
            "hostname": self.hostname,
        }


# ── CPU (Linux procfs/sysfs) ───────────────────────────────────────────
CPU_CLOCK_SAMPLE_CORES_PER_SOCKET = 8  # Per-core cpufreq reads interrupt the core on ARM (CPPC); cap them
# Whole-node files grow with the CPU count and are parsed in Python while holding the GIL, which stalls
# benchmarks that make many short calls; read them at most this often and repeat the last value in between.
# Power, temperature and memory keep the sample rate.
CPU_STAT_INTERVAL_S = 1.0
CPU_CPUINFO_CLOCK_INTERVAL_S = 1.0
CPU_SET_REFRESH_S = 5.0  # Re-read the process CPU set this often; --cpu-list binds after telemetry starts
_CPU_ZONE_TYPE_HINTS = ("cpu", "pkg", "package", "soc")  # thermal_zone types that describe the CPU
# ARM CPUs report only numeric IDs in /proc/cpuinfo ("CPU implementer", "CPU part"), so their names come
# from these tables.  Only cores torch-hammer has been tested on are listed; others are reported by their
# raw IDs.  To name a core you have tested, add its IDs here (grep -m2 -E "implementer|part" /proc/cpuinfo);
# the Linux kernel lists known IDs as ARM_CPU_IMP_* / *_CPU_PART_* in arch/arm64/include/asm/cputype.h
# (https://github.com/torvalds/linux/blob/master/arch/arm64/include/asm/cputype.h).
_ARM_IMPLEMENTERS = {0x41: "ARM"}
_ARM_PARTS = {(0x41, 0xd4f): "Neoverse-V2"}  # NVIDIA Grace
_LEADING_NUMBER_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)")  # also parses pm_counters "312 W 1730... us"
_SOCKET_LABEL_RE = re.compile(r"(?:package id|socket)\s*(\d+)", re.IGNORECASE)


class _SysfsReader:
    """Keeps hot sysfs/procfs files open and re-reads them from offset 0 (cheap at 10 Hz)."""

    def __init__(self):
        self._fds: Dict[str, int] = {}

    def read(self, path: str, cache: bool = True) -> str:
        if not cache and path not in self._fds:
            with open(path, "rb") as f:
                return f.read(4096).decode(errors="replace")
        fd = self._fds.get(path)
        if fd is None:
            fd = os.open(path, os.O_RDONLY)
            self._fds[path] = fd
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            return os.read(fd, 4096).decode(errors="replace")
        except OSError:
            self._fds.pop(path, None)
            os.close(fd)
            raise

    def number(self, path: str, cache: bool = True) -> float:
        match = _LEADING_NUMBER_RE.match(self.read(path, cache))
        if not match:
            raise ValueError(f"no number in {path}")
        return float(match.group(1))

    def close(self):
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass  # shutdown cleanup: a descriptor that is already closed or invalid needs no handling
        self._fds = {}


class CpuTelemetry(TelemetryBase):
    """CPU telemetry from Linux /proc and /sys; identity fields only elsewhere.

    Every source is probed once.  A sensor that is missing or unreadable is left
    out of ``supported`` and never raises from ``read()``.

    Multi-socket: CPUs map to sockets via ``topology/physical_package_id``.  The
    benchmark's sockets are those holding a CPU any of its threads may run on
    (re-read every ``CPU_SET_REFRESH_S``); aggregates cover only them
    (utilization/clock mean, temperature max, power sum).  On multi-socket nodes
    ``*_sN`` fields describe each whole socket, whether the benchmark uses it or
    not, when the sensor-to-socket mapping is unambiguous.

    Utilization is per physical core: a core counts as busy as its busiest
    hardware thread, so idle SMT siblings don't halve a saturated core.
    """

    IDENTITY_FIELDS = ["hostname", "vendor", "model", "device_id"]
    _NOT_TRACKED = ("device_id", "mem_total_MB", "mem_free_MB")

    def __init__(self, index, device=None, root: str = "/", cpus=None):
        import socket
        self.idx = index
        self.hostname = socket.gethostname().split('.', 1)[0]
        self._root = root
        self._vendor = platform.processor() or "CPU"
        self._model = platform.machine()
        self._io = _SysfsReader()
        self._lock = threading.Lock()
        self.readings: Dict[str, List[float]] = {}
        self.supported = list(self.IDENTITY_FIELDS)

        # A GPU device that falls back here keeps identity-only telemetry: no extra reads beside a GPU benchmark
        device_type = getattr(device, "type", "cpu") if device is not None else "cpu"
        self._sensors = device_type == "cpu" and os.path.isfile(self._p("proc", "stat"))
        if not self._sensors:
            return
        self._probe_identity()
        self._probe_topology(cpus)
        self._probe_util()
        self._probe_clock()
        self._probe_temp()
        self._probe_power()
        self._probe_mem()

    # ── probing ──────────────────────────────────────────────────────
    def _p(self, *parts) -> str:
        return os.path.join(self._root, *parts)

    def _try_number(self, path: str, cache: bool = True) -> Optional[float]:
        try:
            return self._io.number(path, cache)
        except (OSError, ValueError):
            return None

    def _try_text(self, path: str) -> Optional[str]:
        try:
            return self._io.read(path, cache=False).strip()
        except OSError:
            return None

    def _add_fields(self, *names):
        for name in names:
            if name not in self.supported:
                self.supported.append(name)

    def _probe_identity(self):
        info: Dict[str, str] = {}
        try:
            with open(self._p("proc", "cpuinfo")) as f:
                for line in f:
                    if not line.strip():
                        if info:
                            break  # the first processor block is enough
                        continue
                    key, _, value = line.partition(":")
                    info.setdefault(key.strip(), value.strip())
        except OSError:
            return
        if info.get("vendor_id"):
            self._vendor = info["vendor_id"]
        if info.get("model name"):
            self._model = " ".join(info["model name"].split())
        elif "CPU implementer" in info:
            try:
                impl = int(info["CPU implementer"], 16)
                part = int(info.get("CPU part", "0"), 16)
            except ValueError:
                return
            name = _ARM_IMPLEMENTERS.get(impl, f"0x{impl:02x}")
            self._vendor = "ARM" if impl == 0x41 else f"ARM ({name})"
            self._model = f"{name} {_ARM_PARTS.get((impl, part), f'part 0x{part:03x}')}"

    @staticmethod
    def _parse_cpu_ranges(text: str) -> List[int]:
        cpus = []
        for part in text.split(","):
            part = part.strip()
            if "-" in part:
                lo, hi = part.split("-")
                cpus.extend(range(int(lo), int(hi) + 1))
            elif part:
                cpus.append(int(part))
        return cpus

    def _allowed_cpus(self, status_path: str) -> List[int]:
        for line in (self._try_text(status_path) or "").splitlines():
            if line.startswith("Cpus_allowed_list:"):
                try:
                    return self._parse_cpu_ranges(line.split(":", 1)[1])
                except ValueError:
                    return []
        return []

    def _process_cpus(self) -> List[int]:
        """CPUs any thread of this process may run on.

        A single thread's mask is misleading: OpenMP (OMP_PROC_BIND) pins the main thread to one
        core and the telemetry thread pins itself to another, so take the union over all threads.
        """
        cpus = set()
        task_dir = self._p("proc", "self", "task")
        try:
            tids = os.listdir(task_dir)
        except OSError:
            tids = []
        for tid in tids:
            cpus.update(self._allowed_cpus(os.path.join(task_dir, tid, "status")))
        if not cpus:
            cpus.update(self._allowed_cpus(self._p("proc", "self", "status")))
        if cpus:
            return sorted(cpus)
        if hasattr(os, "sched_getaffinity"):
            return sorted(os.sched_getaffinity(0))
        return list(range(os.cpu_count() or 1))

    def _thread_count(self) -> int:
        try:
            return len(os.listdir(self._p("proc", "self", "task")))
        except OSError:
            return 0

    def _set_cpus(self, cpus):
        self._cpus = sorted(c for c in cpus if c in self._socket_of) or sorted(self._socket_of)
        self._bench_sockets = sorted({self._socket_of[c] for c in self._cpus})
        self._cpus_read_at = time.monotonic()
        self._threads_seen = self._thread_count()

    def _refresh_cpus(self, now):
        if self._fixed_cpus:
            return
        # Telemetry starts before OpenMP spawns its workers; re-read as soon as the thread count changes
        if now - self._cpus_read_at < CPU_SET_REFRESH_S and self._thread_count() == self._threads_seen:
            return
        self._set_cpus(self._process_cpus())

    def _probe_topology(self, cpus):
        cpu_dir = self._p("sys", "devices", "system", "cpu")
        self._socket_of: Dict[int, int] = {}
        self._core_of: Dict[int, int] = {}  # CPU -> lowest-numbered hardware thread of its physical core
        try:
            entries = os.listdir(cpu_dir)
        except OSError:
            entries = []
        for entry in entries:
            if entry.startswith("cpu") and entry[3:].isdigit():
                cpu = int(entry[3:])
                topo = os.path.join(cpu_dir, entry, "topology")
                pkg = self._try_number(os.path.join(topo, "physical_package_id"), cache=False)
                self._socket_of[cpu] = int(pkg) if pkg is not None and pkg >= 0 else 0
                try:
                    self._core_of[cpu] = min(self._parse_cpu_ranges(
                        self._try_text(os.path.join(topo, "thread_siblings_list")) or str(cpu)))
                except ValueError:
                    self._core_of[cpu] = cpu
        self._fixed_cpus = cpus is not None
        listed = sorted(cpus) if cpus is not None else self._process_cpus()
        for cpu in listed:
            self._socket_of.setdefault(cpu, 0)
            self._core_of.setdefault(cpu, cpu)
        self._all_sockets = sorted(set(self._socket_of.values()))
        self._multi_socket = len(self._all_sockets) > 1
        self._set_cpus(listed)

    def _probe_util(self):
        self._prev_stat = self._read_proc_stat()  # baseline, so the first read() already has utilization
        self._last_util: Optional[Dict[str, float]] = None
        self._util_read_at = float("-inf")
        if self._prev_stat:
            self._add_fields("cpu_util")
            if self._multi_socket:
                self._add_fields(*(f"cpu_util_s{s}" for s in self._all_sockets))

    def _read_cpuinfo_mhz(self) -> Dict[int, float]:
        mhz: Dict[int, float] = {}
        cpu = None
        try:
            with open(self._p("proc", "cpuinfo")) as f:
                for line in f:
                    if line.startswith("processor"):
                        cpu = int(line.split(":", 1)[1])
                    elif line.startswith("cpu MHz") and cpu is not None:
                        mhz[cpu] = float(line.split(":", 1)[1])
        except (OSError, ValueError):
            return {}
        return mhz

    def _probe_clock(self):
        # acpi-cpufreq reports the requested P-state in scaling_cur_freq (flat at the base clock while
        # cores boost well above it); /proc/cpuinfo "cpu MHz" is the delivered clock (APERF/MPERF)
        self._clock_paths: Dict[int, List[str]] = {}
        self._cpuinfo_clock: Dict[str, Any] = {}
        driver = self._try_text(self._p("sys", "devices", "system", "cpu", f"cpu{self._cpus[0]}",
                                        "cpufreq", "scaling_driver"))
        if driver == "acpi-cpufreq":
            mhz = self._read_cpuinfo_mhz()
            if mhz:
                self._cpuinfo_clock = {"at": time.monotonic(), "mhz": mhz}
                self._add_fields("cpu_clock")
                if self._multi_socket:
                    self._add_fields(*(f"cpu_clock_s{s}" for s in self._all_sockets))
                return
        # Sample whole sockets so per-socket fields are stable when the benchmark's CPU set changes
        for sock in self._all_sockets:
            cores = sorted({self._core_of[c] for c in self._socket_of if self._socket_of[c] == sock})
            step = max(1, len(cores) // CPU_CLOCK_SAMPLE_CORES_PER_SOCKET)
            paths = []
            for cpu in cores[::step][:CPU_CLOCK_SAMPLE_CORES_PER_SOCKET]:
                path = self._p("sys", "devices", "system", "cpu", f"cpu{cpu}", "cpufreq", "scaling_cur_freq")
                if self._try_number(path) is not None:
                    paths.append(path)
            if paths:
                self._clock_paths[sock] = paths
        if self._clock_paths:
            self._add_fields("cpu_clock")
            if self._multi_socket:
                self._add_fields(*(f"cpu_clock_s{s}" for s in sorted(self._clock_paths)))

    def _hwmon_dirs(self) -> List[Tuple[str, str]]:
        base = self._p("sys", "class", "hwmon")
        try:
            entries = sorted(os.listdir(base))
        except OSError:
            return []
        out = []
        for entry in entries:
            path = os.path.join(base, entry)
            out.append((path, (self._try_text(os.path.join(path, "name")) or "").lower()))
        return out

    def _probe_temp(self):
        # A sensor is either mapped to a socket ({socket: path}) or unmapped (aggregate only)
        self._temp_mapped: Dict[int, str] = {}
        self._temp_unmapped: List[str] = []
        amd = []
        for path, name in self._hwmon_dirs():
            if name == "coretemp":
                for label_file in sorted(glob.glob(os.path.join(path, "temp*_label"))):
                    m = re.match(r"package id\s*(\d+)", self._try_text(label_file) or "", re.IGNORECASE)
                    value_path = label_file[:-len("_label")] + "_input"
                    if m and self._try_number(value_path) is not None:
                        self._temp_mapped[int(m.group(1))] = value_path
            elif name in ("k10temp", "zenpower"):
                labels = {(self._try_text(f) or "").lower(): f[:-len("_label")] + "_input"
                          for f in sorted(glob.glob(os.path.join(path, "temp*_label")))}
                # Tctl carries an offset on some older parts, so prefer Tdie
                chosen = labels.get("tdie") or labels.get("tctl") or os.path.join(path, "temp1_input")
                if self._try_number(chosen) is not None:
                    pci = os.path.basename(os.path.realpath(os.path.join(path, "device")))
                    amd.append((pci, chosen))
        if amd:
            amd.sort()  # PCI address order: 00:18.3 is socket 0, 00:19.3 socket 1, ...
            if len(amd) == len(self._all_sockets):
                self._temp_mapped.update({s: p for s, (_, p) in zip(self._all_sockets, amd)})
            else:
                self._temp_unmapped.extend(p for _, p in amd)
        if not self._temp_mapped and not self._temp_unmapped:
            for zone in sorted(glob.glob(self._p("sys", "class", "thermal", "thermal_zone*"))):
                zone_type = (self._try_text(os.path.join(zone, "type")) or "").lower()
                value_path = os.path.join(zone, "temp")
                if any(h in zone_type for h in _CPU_ZONE_TYPE_HINTS) and self._try_number(value_path) is not None:
                    self._temp_unmapped.append(value_path)
        if self._temp_mapped or self._temp_unmapped:
            self._add_fields("temp_cpu_C")
            if self._multi_socket and not self._temp_unmapped:
                self._add_fields(*(f"temp_cpu_C_s{s}" for s in sorted(self._temp_mapped)))

    def _probe_power(self):
        """Pick the first readable power source.

        Standard Linux first: RAPL powercap, AMD HSMP hwmon (per socket, world-readable on EPYC),
        then other CPU hwmon sensors; Cray pm_counters (board level) last.
        """
        self._power_kind: Optional[str] = None  # "gauge" (W), "rapl" (µJ counter) or "hwmon" (µW)
        self._power_mapped: Dict[int, str] = {}
        self._power_unmapped: Optional[str] = None
        self._rapl_prev: Dict[int, Tuple[float, float]] = {}
        self._rapl_range: Dict[int, float] = {}
        self._cap_paths: Dict[int, str] = {}
        self._cap_values: Dict[int, float] = {}
        self._caps_read_at = float("-inf")
        for probe in (self._probe_rapl, self._probe_hsmp, self._probe_hwmon_cpu_power, self._probe_pm_counters):
            if probe():
                break
        if self._power_kind:
            self._add_fields("power_W")
            if self._multi_socket and self._power_mapped:
                self._add_fields(*(f"power_W_s{s}" for s in sorted(self._power_mapped)))
        if self._cap_paths:
            self._add_fields("power_cap_W")
            if self._multi_socket:
                self._add_fields(*(f"power_cap_W_s{s}" for s in sorted(self._cap_paths)))

    def _probe_rapl(self) -> bool:
        for zone in sorted(glob.glob(self._p("sys", "class", "powercap", "intel-rapl:*"))):
            if os.path.basename(zone).count(":") != 1:
                continue  # sub-domains (core, dram) live at intel-rapl:N:M
            m = re.match(r"package-(\d+)$", self._try_text(os.path.join(zone, "name")) or "")
            if not m:
                continue
            energy = os.path.join(zone, "energy_uj")
            max_range = self._try_number(os.path.join(zone, "max_energy_range_uj"), cache=False)
            value = self._try_number(energy)
            if max_range and value is not None:
                sock = int(m.group(1))
                self._power_mapped[sock] = energy
                self._rapl_range[sock] = max_range
                self._rapl_prev[sock] = (value, time.monotonic())
            else:
                logging.debug(f"RAPL {energy} not readable (root-only since Linux 5.10); skipping")
        if self._power_mapped:
            self._power_kind = "rapl"
            return True
        return False

    def _probe_hsmp(self) -> bool:
        """AMD HSMP: one amd_hsmp_hwmon per socket, power1_input (µW) and power1_cap (µW)."""
        found = []
        for path, name in self._hwmon_dirs():
            if name != "amd_hsmp_hwmon":
                continue
            value = os.path.join(path, "power1_input")
            if self._try_number(value) is not None:
                acpi = os.path.basename(os.path.realpath(os.path.join(path, "device")))
                found.append((acpi, value, os.path.join(path, "power1_cap")))
        if not found or len(found) != len(self._all_sockets):
            if found:
                logging.debug(f"{len(found)} amd_hsmp_hwmon devices for {len(self._all_sockets)} sockets; skipping")
            return False
        found.sort()  # ACPI instance order (AMDI0097:00, :01, ...) is socket order
        for sock, (_, value, cap) in zip(self._all_sockets, found):
            self._power_mapped[sock] = value
            if self._try_number(cap, cache=False) is not None:
                self._cap_paths[sock] = cap
        self._power_kind = "hwmon"
        return True

    def _probe_hwmon_cpu_power(self) -> bool:
        mapped: Dict[int, str] = {}
        unmapped: Optional[str] = None
        for path, name in self._hwmon_dirs():
            for value_path in sorted(glob.glob(os.path.join(path, "power*_average")) +
                                     glob.glob(os.path.join(path, "power*_input"))):
                stem = re.sub(r"_(average|input)$", "", value_path)
                label = self._try_text(stem + "_label") or self._try_text(stem + "_oem_info") or ""
                text = f"{name} {label}".lower()
                # Only CPU sensors: module/node meters would include GPUs or memory
                if "cpu" not in text or "module" in text or self._try_number(value_path) is None:
                    continue
                m = _SOCKET_LABEL_RE.search(label)
                if m:
                    mapped.setdefault(int(m.group(1)), value_path)
                elif unmapped is None:
                    unmapped = value_path
        if mapped and set(self._bench_sockets) <= set(mapped):
            self._power_kind, self._power_mapped = "hwmon", mapped
        elif unmapped:
            self._power_kind, self._power_unmapped = "hwmon", unmapped
        return self._power_kind is not None

    def _probe_pm_counters(self) -> bool:
        pm = self._p("sys", "cray", "pm_counters")
        per_socket = {s: os.path.join(pm, f"cpu{s}_power") for s in self._all_sockets}
        if self._multi_socket and all(self._try_number(p) is not None for p in per_socket.values()):
            self._power_kind, self._power_mapped = "gauge", per_socket
        elif self._try_number(os.path.join(pm, "cpu_power")) is not None:
            # Node CPU total: includes sockets outside the benchmark's affinity set
            self._power_kind, self._power_unmapped = "gauge", os.path.join(pm, "cpu_power")
        return self._power_kind is not None

    def _probe_mem(self):
        if self._read_meminfo() is not None:
            self._add_fields("mem_used_MB", "mem_total_MB", "mem_free_MB")

    # ── sampling ─────────────────────────────────────────────────────
    def _read_proc_stat(self) -> Optional[Dict[int, Tuple[int, int]]]:
        out: Dict[int, Tuple[int, int]] = {}
        try:
            with open(self._p("proc", "stat")) as f:
                for line in f:
                    if not line.startswith("cpu"):
                        break  # per-CPU lines come first; skip the long intr/softirq lines
                    fields = line.split()
                    if fields[0] == "cpu":
                        continue
                    ticks = [int(v) for v in fields[1:9]]  # user..steal; guest is already in user
                    idle = ticks[3] + (ticks[4] if len(ticks) > 4 else 0)  # idle + iowait
                    out[int(fields[0][3:])] = (sum(ticks), idle)
        except (OSError, ValueError, IndexError):
            return None
        return out or None

    def _read_meminfo(self) -> Optional[Dict[str, float]]:
        try:
            mem = {}
            for line in self._io.read(self._p("proc", "meminfo")).splitlines():
                key, _, rest = line.partition(":")
                if key in ("MemTotal", "MemAvailable"):
                    mem[key] = float(rest.split()[0]) / 1024.0  # kB -> MB
            return mem if "MemTotal" in mem and "MemAvailable" in mem else None
        except (OSError, ValueError, IndexError):
            return None

    def _sample_util(self, d, now):
        if self._last_util is not None and now - self._util_read_at < CPU_STAT_INTERVAL_S:
            d.update(self._last_util)
            return
        util: Dict[str, float] = {}
        self._compute_util(util)
        self._last_util, self._util_read_at = util, now
        d.update(util)

    def _compute_util(self, d):
        cur = self._read_proc_stat()
        prev, self._prev_stat = self._prev_stat, cur
        if not cur or not prev:
            return
        core_busy: Dict[int, float] = {}  # physical core -> busiest hardware thread
        for cpu, (total, idle) in cur.items():
            if cpu not in prev or cpu not in self._socket_of:
                continue
            d_total = total - prev[cpu][0]
            if d_total <= 0:
                continue
            busy = min(100.0, max(0.0, 100.0 * (d_total - (idle - prev[cpu][1])) / d_total))
            core = self._core_of[cpu]
            core_busy[core] = max(busy, core_busy.get(core, 0.0))
        bench_cores = {self._core_of[c] for c in self._cpus}
        values = [b for core, b in core_busy.items() if core in bench_cores]
        if values:
            d["cpu_util"] = round(statistics.mean(values), 1)
        if self._multi_socket:
            per_socket: Dict[int, List[float]] = {}
            for core, b in core_busy.items():
                per_socket.setdefault(self._socket_of[core], []).append(b)
            for sock, vals in sorted(per_socket.items()):
                d[f"cpu_util_s{sock}"] = round(statistics.mean(vals), 1)

    def _sample_clock(self, d, now):
        if self._cpuinfo_clock:
            self._sample_cpuinfo_clock(d, now)
            return
        per_socket = {}
        for sock, paths in self._clock_paths.items():
            vals = [v for v in (self._try_number(p) for p in paths) if v is not None]
            if vals:
                per_socket[sock] = statistics.mean(vals) / 1000.0  # kHz -> MHz
        bench = [mhz for sock, mhz in per_socket.items() if sock in self._bench_sockets]
        if bench:
            d["cpu_clock"] = int(round(statistics.mean(bench)))
            if self._multi_socket:
                for sock, mhz in sorted(per_socket.items()):
                    d[f"cpu_clock_s{sock}"] = int(round(mhz))

    def _sample_cpuinfo_clock(self, d, now):
        cache = self._cpuinfo_clock
        if now - cache["at"] >= CPU_CPUINFO_CLOCK_INTERVAL_S:
            mhz = self._read_cpuinfo_mhz()
            if mhz:
                cache["mhz"], cache["at"] = mhz, now
        core_mhz: Dict[int, float] = {}  # SMT siblings share a clock; an idle sibling under-reports it
        for cpu, value in cache["mhz"].items():
            if cpu in self._core_of:
                core = self._core_of[cpu]
                core_mhz[core] = max(value, core_mhz.get(core, 0.0))
        bench_cores = {self._core_of[c] for c in self._cpus}
        bench = [v for core, v in core_mhz.items() if core in bench_cores]
        if bench:
            d["cpu_clock"] = int(round(statistics.mean(bench)))
        if self._multi_socket:
            per_socket: Dict[int, List[float]] = {}
            for core, v in core_mhz.items():
                per_socket.setdefault(self._socket_of[core], []).append(v)
            for sock, vals in sorted(per_socket.items()):
                d[f"cpu_clock_s{sock}"] = int(round(statistics.mean(vals)))

    def _sample_temp(self, d, now):
        mapped = {}
        for sock, path in self._temp_mapped.items():
            value = self._try_number(path)
            if value is not None:
                mapped[sock] = value / 1000.0  # m°C -> °C
        unmapped = [v / 1000.0 for v in (self._try_number(p) for p in self._temp_unmapped) if v is not None]
        bench = [t for s, t in mapped.items() if s in self._bench_sockets] or list(mapped.values())
        candidates = bench + unmapped
        if candidates:
            d["temp_cpu_C"] = round(max(candidates), 1)  # the hottest socket is the one that throttles
            if self._multi_socket and not self._temp_unmapped:
                for sock, temp in sorted(mapped.items()):
                    d[f"temp_cpu_C_s{sock}"] = round(temp, 1)

    def _sample_power(self, d, now):
        scale = 1e-6 if self._power_kind == "hwmon" else 1.0  # hwmon reports µW
        if self._power_unmapped:
            value = self._try_number(self._power_unmapped)
            if value is not None:
                d["power_W"] = round(value * scale, 1)
            return
        per_socket: Dict[int, float] = {}
        for sock, path in self._power_mapped.items():
            value = self._try_number(path)
            if value is None:
                continue
            if self._power_kind == "rapl":
                prev = self._rapl_prev.get(sock)
                self._rapl_prev[sock] = (value, now)
                if prev is None or now <= prev[1]:
                    continue
                delta = value - prev[0]
                if delta < 0:
                    delta += self._rapl_range[sock]  # counter wrapped
                per_socket[sock] = delta / 1e6 / (now - prev[1])  # µJ over s -> W
            else:
                per_socket[sock] = value * scale
        bench = [w for s, w in per_socket.items() if s in self._bench_sockets]
        if bench:
            d["power_W"] = round(sum(bench), 1)
        if self._multi_socket:
            for sock, watts in sorted(per_socket.items()):
                d[f"power_W_s{sock}"] = round(watts, 1)

    def _sample_power_cap(self, d, now):
        # Caps change only by admin action; each HSMP read is an SMU mailbox call, so read them rarely
        if now - self._caps_read_at >= CPU_SET_REFRESH_S:
            for sock, path in self._cap_paths.items():
                value = self._try_number(path, cache=False)
                if value is not None:
                    self._cap_values[sock] = value * 1e-6  # µW -> W
            self._caps_read_at = now
        bench = [w for s, w in self._cap_values.items() if s in self._bench_sockets]
        if bench:
            d["power_cap_W"] = round(sum(bench), 1)
        if self._multi_socket:
            for sock, watts in sorted(self._cap_values.items()):
                d[f"power_cap_W_s{sock}"] = round(watts, 1)

    def _sample_mem(self, d, now):
        mem = self._read_meminfo()
        if mem:
            d["mem_total_MB"] = mem["MemTotal"]
            d["mem_free_MB"] = mem["MemAvailable"]
            d["mem_used_MB"] = mem["MemTotal"] - mem["MemAvailable"]

    def read(self):
        d = {
            "vendor": self._vendor,
            "model": self._model,
            "device_id": self.idx,
            "hostname": self.hostname,
        }
        if not self._sensors:
            return d
        # Called from the telemetry thread and from the main thread (summaries); rate state must not interleave
        with self._lock:
            now = time.monotonic()
            try:
                self._refresh_cpus(now)
            except Exception as e:
                logging.debug(f"CPU telemetry CPU-set refresh failed: {e}")
            for sample in (self._sample_util, self._sample_clock, self._sample_temp,
                           self._sample_power, self._sample_power_cap, self._sample_mem):
                try:
                    sample(d, now)
                except Exception as e:  # a sensor quirk must never break the poll loop
                    logging.debug(f"CPU telemetry {sample.__name__} failed: {e}")
            for key, value in d.items():
                if key not in self._NOT_TRACKED and isinstance(value, (int, float)):
                    self.readings.setdefault(key, []).append(value)
        return d

    def get_stats(self, skip_first_n=0):
        stats = {}
        with self._lock:
            for key, vals in self.readings.items():
                if vals:
                    stats[f"{key}_min"] = min(vals)
                    vals_for_mean = vals[skip_first_n:] if len(vals) > skip_first_n else vals
                    stats[f"{key}_mean"] = statistics.mean(vals_for_mean)
                    stats[f"{key}_max"] = max(vals)
        return stats

    def reset_stats(self):
        with self._lock:
            self.readings = {}

    def shutdown(self):
        self._io.close()


# ── Factory selecting best available backend ───────────────────────────
def make_telemetry(index: int, device: torch.device) -> TelemetryBase:
    # Use AMD telemetry if PyTorch was built for ROCm or rocm-smi is installed. The ROCm build is
    # the more reliable sign: newer ROCm releases deprecate rocm-smi, and it is often not on PATH.
    # The amd-smi tool alone is not used as a sign: hosts with AMD CPUs and NVIDIA GPUs may have it.
    rocm = bool(getattr(torch.version, "hip", None)) or shutil.which("rocm-smi")
    if shutil.which("nvidia-smi") and not rocm:
        try:
            import pynvml
            return NVMLTelemetry(index)
        except Exception as e:
            print(f"Warning: Could not initialize Nvidia telemetry {e}")
    if rocm:
        try:
            return RocmTelemetry(index)
        except Exception as e:
            print(f"Warning: Could not load AMD telemetry: {e}")
            pass
    if device.type == "xpu":
        return IntelTelemetry(index)
    return CpuTelemetry(index, device)


# ── Background Telemetry Thread ────────────────────────────────────────
# Constants for telemetry thread configuration
TELEMETRY_IDLE_INTERVAL_MS = 500  # Sampling interval when benchmark not active

# ── Memory Management Constants ────────────────────────────────────────
# Conservative memory thresholds to avoid OOM during stress testing
MEMORY_TOTAL_CAPACITY_RATIO = 0.60  # Use at most 60% of total GPU memory
MEMORY_FREE_USAGE_RATIO = 0.90  # Use at most 90% of currently free memory
MEMORY_STRESS_TEST_RATIO = 0.50  # Use 50% of available for stress test sizing
MEMORY_SPARSE_OPS_RATIO = 0.60  # Extra margin for sparse ops workspace
MEMORY_DEFAULT_MPS_MB = 8000  # Conservative fallback for Apple Metal (8GB)
MEMORY_DEFAULT_CPU_MB = 16000  # Fallback for CPU mode (16GB)
MEMORY_DEFAULT_FALLBACK_MB = 8000  # Ultimate fallback (8GB)

# ── Melt Mode (TIM settling) Constants ─────────────────────────────────
# Thermal Interface Material on freshly installed GPU modules settles only
# under thermal *cycling* (CUG 2026, §5): many short GEMM bursts separated by
# a cool gap, until performance stops climbing.  Defaults mirror xkdgemm.sh
# --tim-settling; every value is also a CLI flag / YAML key.
MELT_BURST_MS = 140           # Target length of one hot burst
MELT_COOL_MS = 100            # Minimum cool gap per cycle, reload included (sleep tops it up)
MELT_MNK = 4096               # Melt GEMM side; independent of the characterization --m/--n/--k
MELT_BATCH = 8                # Melt GEMM batch; independent of --batch-count-gemm
MELT_MAX_DURATION_S = 3600.0  # Melt is a fixed dose: cycle for an hour, then judge the final window.
MELT_MIN_DURATION_S = 3600.0  # min == max by default; a lower min lets a known-settled module stop early
MELT_WINDOW_S = 60            # Trailing window used for the settled decision
MELT_BIN_S = 10.0             # Bin width inside the window; plateau CV is taken over bin means
MELT_MIN_BINS = 3             # Fewest non-empty bins that can make a plateau judgement
MELT_PLATEAU_CV_PCT = 1.0     # Max coefficient of variation of the per-bin mean GFLOPS
MELT_SETTLED_PCT = 98.0       # Window mean must reach this % of the best window
MELT_TEMP_SLOPE_C_PER_MIN = 0.5   # Max |slope| of the bin-mean GPU temperature, °C/min; 0 disables the rule.
                                  # TIM spreading keeps lowering die temperature at equal power after
                                  # GFLOP/s has plateaued (field run 2, GPU1: -1.1 °C/min at the 300 s gate)
MELT_TEMP_WINDOW_S = 300.0        # Horizon for the temperature slope.  Thermal time
                                  # constants are minutes: a 60 s window sees -0.4 °C/min where the 5 min
                                  # trend is -1.1 (field run 2, GPU1), and its estimate carries ±0.2 °C/min noise
MELT_TEMP_SIBLING_WARN_C = 5.0    # Multi-GPU parent: warn when a GPU ends the dose this much hotter
                                  # than its equal-power siblings; 0 disables.  Never gates SETTLED.
                                  # Healthy GPUs end within ~2 °C of each other (4 GH200 nodes);
                                  # field run 5 GPU1 ended +8.1 °C, field run 3 GPU2 +10.7 °C
MELT_SIBLING_POWER_TOLERANCE_PCT = 5.0   # Siblings must draw mean power within this % of each other

STANDARD_PRECISIONS = ("bfloat16", "float16", "float32", "float64", "complex64", "complex128")


class LowPrecisionFormat(NamedTuple):
    """Properties of one low-precision format accepted by --precision-gemm."""
    element_bytes: float           # bytes per value; 0.5 for FP4, which packs two values per byte
    scale_block: Optional[int]     # block size: how many values along K share one scale factor (MX, NVFP4)
    fixed_scaling: Optional[str]   # scaling mode the format always uses (MX, NVFP4); None for FP8 and INT8
    scaling_is_chosen: bool        # True for FP8, where --gemm-scaling picks the scaling mode
    output_bytes: int              # bytes per result value: bfloat16 for the float formats, int32 for INT8
    unit: str
    fp32_reference: bool           # results can be checked against FP32 math (INT8 is checked exactly instead)
    baseline_key: str              # baseline-file key holding the GPU's peak rate for this format


LOW_PRECISION_GEMM_FORMATS: Dict[str, LowPrecisionFormat] = {
    "float8_e4m3fn": LowPrecisionFormat(element_bytes=1, scale_block=None, fixed_scaling=None,
                                        scaling_is_chosen=True, output_bytes=2, unit="GFLOP/s",
                                        fp32_reference=True, baseline_key="fp8_tflops"),
    "float8_e5m2": LowPrecisionFormat(element_bytes=1, scale_block=None, fixed_scaling=None,
                                      scaling_is_chosen=True, output_bytes=2, unit="GFLOP/s",
                                      fp32_reference=True, baseline_key="fp8_tflops"),
    "mxfp8": LowPrecisionFormat(element_bytes=1, scale_block=32, fixed_scaling="BlockWise1x32",
                                scaling_is_chosen=False, output_bytes=2, unit="GFLOP/s",
                                fp32_reference=True, baseline_key="fp8_tflops"),
    "mxfp4": LowPrecisionFormat(element_bytes=0.5, scale_block=32, fixed_scaling="BlockWise1x32",
                                scaling_is_chosen=False, output_bytes=2, unit="GFLOP/s",
                                fp32_reference=True, baseline_key="fp4_tflops"),
    "nvfp4": LowPrecisionFormat(element_bytes=0.5, scale_block=16, fixed_scaling="BlockWise1x16",
                                scaling_is_chosen=False, output_bytes=2, unit="GFLOP/s",
                                fp32_reference=True, baseline_key="fp4_tflops"),
    "int8": LowPrecisionFormat(element_bytes=1, scale_block=None, fixed_scaling=None,
                               scaling_is_chosen=False, output_bytes=4, unit="GOP/s",
                               fp32_reference=False, baseline_key="int8_tops"),
}
GEMM_PRECISION_CHOICES = STANDARD_PRECISIONS + tuple(LOW_PRECISION_GEMM_FORMATS)
GEMM_SCALING_CHOICES = ("TensorWise", "RowWise", "BlockWise1x128", "BlockWise128x128")  # FP8 only
DEFAULT_GEMM_SCALING = "TensorWise"

DTYPE_BYTES = {
    "float16": 2, "bfloat16": 2, "float32": 4, "float64": 8,
    "complex64": 8, "complex128": 16,
    **{name: fmt.element_bytes for name, fmt in LOW_PRECISION_GEMM_FORMATS.items()},
}
MELT_MAX_WORKING_SET_MB = 4096  # --stress-test cap on melt operands (A+B); the cool gap only needs
                                # ~100 ms of H2D traffic, and the host mirrors this footprint
MELT_PROGRESS_INTERVAL_S = 60  # Progress log cadence during an unattended melt
MELT_CALIBRATION_MATMULS = 3   # Timed matmuls used to size one burst
MELT_RELOAD_SAMPLE_CYCLES = 10  # Cycles whose reload time is measured before the cool-gap line is logged
MELT_MIN_MS_PER_MATMUL = 1.0   # Below this a matmul is too small to heat a die
MELT_MAX_OPS_PER_BURST = 200   # Above this the burst is launch-bound, not compute-bound
MELT_BENCHMARK_NAME = "Melt"
# Extra keys melt_test() adds to its perf dict (exported to JSON alongside the common ones)
MELT_RESULT_FIELDS = ('settled', 'settle_s', 'cycles', 'start_gflops', 'plateau_gflops',
                      'thermal_throttle_cycles', 'last_throttle_s', 'ops_per_burst',
                      'burst_ms_measured', 'reload_path', 'reload_ms_measured', 'duty_cycle_pct',
                      'power_min_W', 'power_max_W', 'stop_reason', 'stop_rules_failed',
                      'plateau_cv_pct', 'cycle_cv_pct',
                      'temp_slope_c_per_min', 'window_temp_mean_C', 'temp_mean_C', 'temp_max_C',
                      'temp_sibling_delta_C', 'start_temp_C', 'end_temp_C', 'power_mean_W',
                      'start_throttle_cycles', 'end_throttle_cycles')

class TelemetryThread:
    """Background thread for continuous telemetry monitoring with zero GPU interrupts."""
    
    def __init__(self, telemetry: TelemetryBase, device: torch.device, sample_interval_ms: float = 100):
        self.telemetry = telemetry
        self.device = device
        self.sample_interval_ms = sample_interval_ms
        self.idle_interval_ms = TELEMETRY_IDLE_INTERVAL_MS
        
        # Thread control
        self.running = False
        self.active = False  # Benchmark running flag
        self.thread = None
        
        # Thread-safe data structures
        self.lock = threading.Lock()
        self.latest_reading = {}
        self.all_samples = []  # All telemetry samples with timestamps
        
        # Per-iteration tracking
        self.current_iteration = None
        self.iteration_start_time = None
        self.iteration_samples = {}  # iteration_num -> [samples]
    
    def start(self):
        """Start background telemetry thread."""
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._poll_loop, daemon=True)
        self.thread.start()
    
    def stop(self):
        """Stop background telemetry thread."""
        self.running = False
        if self.thread:
            self.thread.join(timeout=2.0)
    
    def set_active(self, active: bool):
        """Set benchmark active state (affects sampling rate)."""
        with self.lock:
            self.active = active
    
    def mark_iteration_start(self, iteration_num: int):
        """Mark start of benchmark iteration for time-windowed telemetry."""
        with self.lock:
            self.current_iteration = iteration_num
            self.iteration_start_time = time.perf_counter()
            if iteration_num not in self.iteration_samples:
                self.iteration_samples[iteration_num] = []
    
    def mark_iteration_end(self, iteration_num: int):
        """Mark end of benchmark iteration."""
        with self.lock:
            self.current_iteration = None
            self.iteration_start_time = None

    def clear_iteration_samples(self):
        """Forget per-iteration samples so the next benchmark starts clean.

        Iteration numbers restart at 0 for every benchmark; without this the
        samples of iteration *i* from one benchmark would be prepended to
        iteration *i* of the next.
        """
        with self.lock:
            self.iteration_samples = {}
    
    def get_latest(self) -> Dict[str, Any]:
        """Get most recent telemetry reading (non-blocking)."""
        with self.lock:
            return self.latest_reading.copy() if self.latest_reading else {}
    
    def get_iteration_telemetry(self, iteration_num: int) -> Optional[Dict[str, Any]]:
        """Get aggregated telemetry for specific iteration (min/mean/max)."""
        with self.lock:
            samples = self.iteration_samples.get(iteration_num, [])
            if not samples:
                return self.latest_reading.copy() if self.latest_reading else {}
            
            # Aggregate numeric fields across all samples in iteration window
            aggregated = samples[0].copy()  # Start with first sample
            numeric_fields = {k: [] for k in samples[0].keys() 
                            if isinstance(samples[0][k], (int, float)) and k not in ('device_id',)}
            
            for sample in samples:
                for field in numeric_fields:
                    if field in sample and isinstance(sample[field], (int, float)):
                        numeric_fields[field].append(sample[field])
            
            # Use mean values for the iteration
            for field, values in numeric_fields.items():
                if values:
                    aggregated[field] = int(statistics.mean(values)) if isinstance(values[0], int) else statistics.mean(values)
            
            return aggregated
    
    def _poll_loop(self):
        """Background polling loop with adaptive sampling."""
        # Pin telemetry thread to dedicated CPU (last in affinity set) to avoid contention
        import os
        if hasattr(os, 'sched_getaffinity'):
            try:
                current_affinity = os.sched_getaffinity(0)
                if len(current_affinity) > 1:
                    # Reserve highest-numbered CPU for telemetry, rest for main thread
                    telemetry_cpu = max(current_affinity)
                    os.sched_setaffinity(0, {telemetry_cpu})
                    # Note: Can't easily log here since this runs in background thread
                    # but this ensures telemetry doesn't compete with benchmark compute
            except (AttributeError, OSError):
                # Not available on this platform (macOS, Windows) or permission denied
                pass
        
        while self.running:
            try:
                # Read telemetry (this is the ONLY place tel.read() is called during benchmarks)
                reading = self.telemetry.read()
                timestamp = time.perf_counter()
                
                # Thread-safe update
                with self.lock:
                    self.latest_reading = reading
                    self.all_samples.append((timestamp, reading))
                    
                    # Associate with current iteration if active
                    if self.current_iteration is not None:
                        self.iteration_samples[self.current_iteration].append(reading)
                
                # Adaptive sleep interval
                interval = self.sample_interval_ms if self.active else self.idle_interval_ms
                time.sleep(interval / 1000.0)
                
            except Exception as e:
                # Don't crash thread on telemetry errors
                time.sleep(0.5)
                continue


# ───────────────────────────────────────────────────────────────────────
# 2.  VERBOSE PRINTER  ─────────────────────────────────────────────────
class VerbosePrinter:
    def __init__(self, logger, schema: List[str], gpu_id: int):
        self.log = logger
        self.schema = ["vendor", "model"] + [k for k in schema if k not in ("vendor", "model")]
        self.gpu_id = gpu_id
        self.last_header_keys = None
        self.repeat_num = 1  # Current repeat number

    def emit(self, i, test, dtype, metric_name, metric_val, tel_data: Dict[str, Any]):
        """Emit verbose output with pre-fetched telemetry data (no blocking read)."""
        _i = i + 1
        row = {
            "repeat": self.repeat_num,
            "iter": _i,
            "test": test,
            "dtype": dtype,
            metric_name: f"{metric_val:.2f}",
        }
        for k in self.schema:
            row[k] = tel_data.get(k, "")
        
        # Print header if keys changed (different metric name or first time)
        current_keys = tuple(row.keys())
        if current_keys != self.last_header_keys:
            self.log.info(", ".join(row.keys()))
            self.last_header_keys = current_keys
        
        # Format values with reasonable precision for floats
        def format_value(v):
            if isinstance(v, float):
                return f"{v:.2f}"
            return str(v)
        
        self.log.info(", ".join(format_value(v) for v in row.values()))


# ───────────────────────────────────────────────────────────────────────
# 3.  TIMER  ───────────────────────────────────────────────────────────
class Timer:
    """CUDA events for GPU, perf_counter for CPU."""

    def __init__(self, device: torch.device):
        self.cuda = device.type == "cuda"
        if self.cuda:
            self.s = torch.cuda.Event(enable_timing=True)
            self.e = torch.cuda.Event(enable_timing=True)

    def __enter__(self):
        if self.cuda:
            self.s.record()
        else:
            self.t0 = time.perf_counter()
        return self

    def __exit__(self, *_):
        if self.cuda:
            self.e.record()
            self.e.synchronize()
            # Explicit sync for ROCm/HIP - events don't imply host sync like CUDA
            if torch.version.hip:
                torch.cuda.synchronize()
            self.elapsed = self.s.elapsed_time(self.e) / 1e3
        else:
            self.elapsed = time.perf_counter() - self.t0


# ───────────────────────────────────────────────────────────────────────
# 4.  SMALL HELPERS  ───────────────────────────────────────────────────
CPU_FILL_CHUNK_ELEMS = 1 << 22  # fixed chunk size, so CPU operand values don't depend on the thread count
# (cpus, interleave nodes) for the fill threads, set by configure_cpu_fill() on CPU runs; None leaves them as created
_CPU_FILL_PLACEMENT: Optional[Tuple[List[int], List[int]]] = None


def random_operand(shape, dtype, dev, spread: bool = True) -> torch.Tensor:
    """Uniform [0, 1) operand of ``shape`` on ``dev``.

    Non-CPU devices get exactly ``torch.rand`` as before (``spread`` is ignored).  On CPU, ``torch.rand``
    fills on a single thread, so a large operand takes seconds to minutes; fill it in
    fixed-size chunks across a thread pool instead, spreading its pages over the run's NUMA nodes.
    Each chunk has its own generator seeded from the default CPU generator, so ``torch.manual_seed``
    still fixes the values whatever the thread count.

    ``spread=False`` fills on the calling thread, keeping the operand on its NUMA node; use it for
    operands read by a single-threaded kernel, which pays for every remote page.
    """
    if dev.type != "cpu":
        return torch.rand(*shape, device=dev, dtype=dtype)
    if not spread:
        return torch.rand(*shape, dtype=dtype)
    return _parallel_rand_cpu(tuple(shape), dtype)


def _parallel_rand_cpu(shape, dtype, workers: Optional[int] = None) -> torch.Tensor:
    out = torch.empty(shape, dtype=dtype)
    flat = out.view(-1)
    n_chunks = -(-flat.numel() // CPU_FILL_CHUNK_ELEMS)
    if n_chunks == 0:
        return out
    base = int(torch.randint(0, 2**62, (1,)).item())

    def fill(i):
        chunk = flat[i * CPU_FILL_CHUNK_ELEMS:(i + 1) * CPU_FILL_CHUNK_ELEMS]
        torch.rand(chunk.shape, generator=torch.Generator().manual_seed(base + i), dtype=dtype, out=chunk)

    workers = min(workers or torch.get_num_threads(), n_chunks)
    if workers <= 1:
        for i in range(n_chunks):
            fill(i)
    else:
        from concurrent.futures import ThreadPoolExecutor
        # torch.rand releases the GIL, so chunks fill in parallel
        with ThreadPoolExecutor(workers, initializer=_place_fill_thread, initargs=(_CPU_FILL_PLACEMENT,)) as pool:
            list(pool.map(fill, range(n_chunks)))
    return out


def _place_fill_thread(placement) -> None:
    """Pool initializer: run on all the run's CPUs (threads inherit the creator's mask, and OpenMP may
    have pinned the main thread to one core) and interleave the pages this thread first touches."""
    if placement is None:
        return
    cpus, nodes = placement
    try:
        if cpus and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, cpus)
        if nodes:
            _set_mempolicy_interleave(nodes)
    except OSError as e:
        logging.debug(f"CPU fill thread placement failed: {e}")


def gflops(flops: float, secs: float) -> float:
    return flops / secs / 1e9


def _format_telemetry_compact(tel_data: Dict[str, Any]) -> str:
    """Format telemetry data in compact human-readable form."""
    parts = []
    
    # Device info - smart label based on vendor
    device_id = tel_data.get('device_id', '?')
    vendor = tel_data.get('vendor', '')
    model = tel_data.get('model', '')
    
    # Determine appropriate label
    if vendor in ('NVIDIA Corporation', 'Advanced Micro Devices, Inc. [AMD/ATI]', 'NVIDIA', 'AMD'):
        parts.append(f"GPU{device_id}")
    elif vendor in ('CPU', 'GenuineIntel', 'AuthenticAMD') or vendor.startswith('ARM') or \
         'arm' in model.lower() or 'x86' in model.lower() or \
         model in ('arm64', 'aarch64', 'x86_64', 'i386', 'i686'):
        # CPU or Apple Silicon (MPS) - show model name
        parts.append(model if model else 'CPU')
    elif vendor == '' and model:
        # Empty vendor but we have a model - likely CPU
        parts.append(model)
    else:
        # Unknown device type
        parts.append(f"Device{device_id}")
    
    # Utilization
    if 'sm_util' in tel_data and tel_data['sm_util'] != 'N/A':
        parts.append(f"SM:{tel_data['sm_util']}%")
    if 'mem_bw_util' in tel_data and tel_data['mem_bw_util'] != 'N/A':
        parts.append(f"MemBW:{tel_data['mem_bw_util']}%")
    if 'cpu_util' in tel_data:
        parts.append(f"Util:{tel_data['cpu_util']:.0f}%")
    
    # Temperature
    if 'temp_gpu_C' in tel_data and tel_data['temp_gpu_C'] != 'N/A':
        parts.append(f"Temp:{tel_data['temp_gpu_C']}°C")
    if 'temp_cpu_C' in tel_data:
        parts.append(f"Temp:{tel_data['temp_cpu_C']:.0f}°C")
    
    # Power - handle both numeric and string values safely
    if 'power_W' in tel_data and tel_data['power_W'] != 'N/A':
        try:
            parts.append(f"Power:{float(tel_data['power_W']):.0f}W")
        except (ValueError, TypeError):
            pass  # Skip if not convertible to float
    
    # Clock
    if 'gpu_clock' in tel_data and tel_data['gpu_clock'] != 'N/A':
        parts.append(f"Clock:{tel_data['gpu_clock']}MHz")
    if 'cpu_clock' in tel_data:
        parts.append(f"Clock:{tel_data['cpu_clock']}MHz")
    
    # Memory usage
    if 'mem_used_MB' in tel_data and tel_data['mem_used_MB'] != 'N/A':
        used = tel_data['mem_used_MB'] / 1024  # GB
        if 'mem_total_MB' in tel_data and tel_data['mem_total_MB'] != 'N/A':
            total = tel_data['mem_total_MB'] / 1024  # GB
            pct = (tel_data['mem_used_MB'] / tel_data['mem_total_MB']) * 100
            parts.append(f"Mem:{used:.1f}/{total:.1f}GB({pct:.0f}%)")
        else:
            parts.append(f"Mem:{used:.1f}GB")
    
    return " | ".join(parts)


# ───────────────────────────────────────────────────────────────────────
# 4a′. COMPACT CSV HELPERS  ────────────────────────────────────────────

def _temp_max_c(tel_s: Dict[str, Any]) -> str:
    """Max device temperature for the compact CSV: GPU die, else CPU package."""
    temp = tel_s.get('temp_gpu_C_max') or tel_s.get('temp_cpu_C_max')
    return f"{temp:.0f}" if temp else ''


def _compact_csv_columns(verbose: bool = False) -> list:
    """Return ordered column names for compact CSV output.

    Base columns (14):
        hostname, gpu, gpu_model, serial, benchmark, dtype, iterations,
        runtime_s, min, mean, max, unit, power_avg_w, temp_max_c

    With --verbose (19): appends sm_util_mean, mem_bw_util_mean,
        gpu_clock_mean, mem_used_gb_mean, throttled
    """
    cols = [
        "hostname", "gpu", "gpu_model", "serial",
        "benchmark", "dtype", "iterations", "runtime_s",
        "min", "mean", "max", "unit",
        "power_avg_w", "temp_max_c",
    ]
    if verbose:
        cols += [
            "sm_util_mean", "mem_bw_util_mean",
            "gpu_clock_mean", "mem_used_gb_mean", "throttled",
        ]
    return cols


def _emit_compact_csv(row: dict, verbose: bool = False,
                      header: bool = False, file=None) -> None:
    """Print a single compact CSV row (and optional header) to *file*.

    *file* defaults to ``sys.stdout`` so that CSV data always goes to
    stdout even when the logging framework is redirected to stderr or a
    log file.
    """
    import csv, io
    out = file or sys.stdout
    cols = _compact_csv_columns(verbose)
    if header:
        print(",".join(cols), file=out, flush=True)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    writer.writerow({c: row.get(c, "") for c in cols})
    print(buf.getvalue().rstrip("\r\n"), file=out, flush=True)


def _compact_row(perf: dict, tel_data: dict, gpu_index: int,
                 hostname: str, verbose: bool = False) -> dict:
    """Build the compact CSV row for one finished benchmark.

    Pure function shared by ``--compact`` (stdout) and ``--csv-output``
    (file) so both channels carry byte-identical rows.
    """
    tel_s = perf.get('telemetry', {})
    row = {
        'hostname':       hostname,
        'gpu':            gpu_index,
        'gpu_model':      tel_data.get('model', ''),
        'serial':         tel_data.get('serial', ''),
        'benchmark':      perf['name'],
        'dtype':          perf.get('params', {}).get('dtype', ''),
        'iterations':     perf.get('iterations', ''),
        'runtime_s':      perf.get('runtime_s', ''),
        'min':            f"{perf['min']:.4f}",
        'mean':           f"{perf['mean']:.4f}",
        'max':            f"{perf['max']:.4f}",
        'unit':           perf['unit'],
        'power_avg_w':    f"{tel_s.get('power_W_mean', 0):.1f}" if tel_s.get('power_W_mean') else '',
        'temp_max_c':     _temp_max_c(tel_s),
    }
    if verbose:
        row.update({
            'sm_util_mean':     f"{tel_s['sm_util_mean']:.0f}" if 'sm_util_mean' in tel_s else '',
            'mem_bw_util_mean': f"{tel_s['mem_bw_util_mean']:.0f}" if 'mem_bw_util_mean' in tel_s else '',
            'gpu_clock_mean':   f"{tel_s['gpu_clock_mean']:.0f}" if 'gpu_clock_mean' in tel_s else '',
            'mem_used_gb_mean': f"{tel_s['mem_used_MB_mean'] / 1024:.2f}" if 'mem_used_MB_mean' in tel_s else '',
            'throttled':        'true' if perf.get('throttled') else 'false',
        })
    return row


def _unique_output_path(path: str) -> Path:
    """Insert ``<hostname>_<timestamp>`` before the suffix of *path*.

    Fleet runs write to a shared filesystem, so every node (and every run)
    needs its own file for the same ``--csv-output`` / ``--summary-csv`` /
    ``--json-output`` argument.
    """
    import socket
    from datetime import datetime
    hostname = socket.gethostname().split('.', 1)[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path_obj = Path(path)
    return path_obj.with_name(f"{path_obj.stem}_{hostname}_{timestamp}{path_obj.suffix}")


def _start_csv_output(path: str, verbose: bool = False) -> str:
    """Create the ``--csv-output`` file with its header; return the unique path."""
    csv_path = _unique_output_path(path)
    with open(csv_path, 'w', newline='') as fh:
        print(",".join(_compact_csv_columns(verbose)), file=fh)
    return str(csv_path)


def _append_csv_output_row(row: dict, path: str, verbose: bool = False) -> None:
    """Append one compact row to the ``--csv-output`` file.

    The file is opened per row so no handle outlives a single write:
    multi-GPU workers append concurrently, and a crash mid-run leaves
    every completed row on disk.
    """
    with open(path, 'a', newline='') as fh:
        _emit_compact_csv(row, verbose=verbose, header=False, file=fh)


# ───────────────────────────────────────────────────────────────────────
# 4a″. SUMMARY TABLE / --summary-csv HELPERS  ─────────────────────────

_SUMMARY_CSV_FIELDNAMES = ['test', 'dtype', 'gpu', 'serial', 'performance', 'unit',
                           'power_avg_W', 'temp_max_C', 'status', 'notes']


def _is_melt(bench: dict) -> bool:
    return bench.get('name') == MELT_BENCHMARK_NAME


SKIPPED_STATUS = "SKIPPED"
EXIT_CORRECTNESS_FAILURE = 3
# Per-GPU correctness data in a result's params; ignored when matching the same test across GPUs.
_CORRECTNESS_PARAM_KEYS = ('result_checksum', 'correctness')


def skipped_benchmark(name: str, dtype: str, unit: str, reason: str) -> dict:
    """Build the record a benchmark returns when it cannot run on this device.

    A benchmark that tried to run and failed returns None instead.
    """
    return {'name': name, 'status': SKIPPED_STATUS, 'unit': unit, 'reason': reason, 'params': {'dtype': dtype}}


def is_skipped(record) -> bool:
    return isinstance(record, dict) and record.get('status') == SKIPPED_STATUS


def correctness_failures(bench: dict) -> List[str]:
    """List the reasons this result is wrong; empty if it passed every correctness check."""
    return list(bench.get('params', {}).get('correctness', {}).get('failures', []))


def _comparable_params(params: dict) -> dict:
    """Return params without the per-GPU correctness data, so the same test on different GPUs compares equal."""
    return {key: value for key, value in params.items() if key not in _CORRECTNESS_PARAM_KEYS}


def checksum_mismatches(checksums: Dict[int, str]) -> Dict[int, int]:
    """Find the GPUs whose result checksum disagrees, and name a GPU each one disagrees with.

    Returns {gpu: other_gpu}, or {} when every checksum matches. If more than half
    of the GPUs agree, each GPU outside that majority is flagged against the
    lowest-numbered majority GPU. If no checksum has a majority, every GPU is
    flagged against the lowest-numbered GPU whose checksum differs from its own.
    """
    counts = collections.Counter(checksums.values())
    if len(counts) <= 1:
        return {}
    majority, votes = counts.most_common(1)[0]
    if 2 * votes > len(checksums):
        reference = min(gpu for gpu, checksum in checksums.items() if checksum == majority)
        return {gpu: reference for gpu, checksum in checksums.items() if checksum != majority}
    return {gpu: min(other for other, theirs in checksums.items() if theirs != checksum)
            for gpu, checksum in checksums.items()}


def _checksum_groups(results: List[dict]) -> List[Dict[int, dict]]:
    """Group the benchmarks that should give identical results on different GPUs.

    Benchmarks belong together when they ran on the same GPU model with the same benchmark,
    format, scaling, seed, shape and method, and are the same repeat: with --repeats, each
    GPU's first run is compared with the other GPUs' first runs, and so on.
    Returns a list of {gpu_index: benchmark} groups."""
    groups: Dict[tuple, Dict[int, dict]] = {}
    for result in results:
        occurrences = collections.Counter()
        for bench in result.get('benchmarks', []):
            params = (bench or {}).get('params', {})
            if 'result_checksum' not in params:
                continue
            key = (result.get('model'), bench['name'], params.get('dtype'), params.get('format'),
                   params.get('scaling'), params.get('seed'), params.get('batch'), params.get('m'),
                   params.get('n'), params.get('k'), params.get('method'))
            occurrences[key] += 1
            groups.setdefault(key + (occurrences[key],), {})[result['gpu_index']] = bench
    return list(groups.values())


def annotate_cross_gpu_checksums(results: List[dict]) -> None:
    """Mark each checksummed benchmark as matching the other GPUs or not; a mismatch is a correctness failure."""
    for members in _checksum_groups(results):
        if len(members) < 2:
            continue
        mismatches = checksum_mismatches({gpu: b['params']['result_checksum'] for gpu, b in members.items()})
        for gpu, bench in members.items():
            correctness = bench['params'].setdefault('correctness', {})
            correctness['cross_gpu'] = "mismatch" if gpu in mismatches else "match"
            if gpu in mismatches:
                correctness.setdefault('failures', []).append(f"{CROSS_GPU_FAILURE_PREFIX} {mismatches[gpu]}")


CROSS_GPU_FAILURE_PREFIX = "Differs from GPU"


def cross_gpu_only_failures(results: List[dict]) -> int:
    """Count benchmarks whose only failure is a mismatch with another GPU.

    The per-GPU workers counted these as passed: the mismatch is found only after every GPU finishes.
    """
    return sum(1 for result in results for bench in result.get('benchmarks', []) if bench
               and correctness_failures(bench)
               and all(f.startswith(CROSS_GPU_FAILURE_PREFIX) for f in correctness_failures(bench)))


def run_exit_code(results: List[dict]) -> int:
    """Return the run's exit code: EXIT_CORRECTNESS_FAILURE if any benchmark on any device gave a wrong result, else 0."""
    wrong = any(correctness_failures(bench) for result in results for bench in result.get('benchmarks', []) if bench)
    return EXIT_CORRECTNESS_FAILURE if wrong else 0


def all_benchmarks_skipped(results: List[dict]) -> bool:
    return any(r.get('skipped') for r in results) and not any(r.get('benchmarks') for r in results)


def _format_melt_duration(seconds: float) -> str:
    """``"45 s"`` below two minutes, ``"78.4 min"`` above — melts span both scales."""
    return f"{seconds:.0f} s" if seconds < 120 else f"{seconds / 60:.1f} min"


def _melt_trajectory_note(bench: dict) -> str:
    """``"(23,900 → 54,120)"`` — where the module started and where it ended up."""
    start, plateau = bench.get('start_gflops'), bench.get('plateau_gflops')
    if start is None or plateau is None:
        return ""
    return f" ({start:,.0f} → {plateau:,.0f})"


def _melt_sibling_note(bench: dict) -> str:
    """``" · hot vs siblings (+15.3 °C)"`` once the multi-GPU parent has found an offset, else empty."""
    delta = bench.get('temp_sibling_delta_C')
    return f" · hot vs siblings ({delta:+.1f} °C)" if delta is not None else ""


def _melt_status(bench: dict) -> Tuple[str, str]:
    """Melt PASS/FAIL is "settled / not settled".

    Thermal throttling *during* a melt is the expected signature of unsettled
    TIM, so the generic "Throttled" verdict does not apply.  A sibling
    temperature offset is appended as a note; it never changes the status.
    """
    trajectory = _melt_trajectory_note(bench) + _melt_sibling_note(bench)
    if bench.get('settled'):
        settle_s = bench.get('settle_s')
        detail = f" in {_format_melt_duration(settle_s)}" if settle_s is not None else ""
        return "PASS", f"Settled{detail}{trajectory}"
    return "FAIL", f"Not settled{trajectory}"


def _summary_performance(bench: dict) -> float:
    """The headline number for the summary table.

    For melt that is the plateau the GPU reached, not the whole-run mean,
    which the throttled start drags down.  JSON keeps the raw cycle stats.
    """
    if _is_melt(bench) and bench.get('plateau_gflops') is not None:
        return bench['plateau_gflops']
    return bench['mean']


def _unsettled_melts(benchmarks: List[dict]) -> List[dict]:
    return [b for b in benchmarks if b and _is_melt(b) and not b.get('settled')]


def _run_closing_line(dev_label: str, benchmarks: List[dict]) -> str:
    """Return the last line logged for a device: [OK], or [FAIL] if a melt did not settle or a result was wrong.

    A failure goes last because that is where the reader looks.
    """
    unsettled = _unsettled_melts(benchmarks)
    if unsettled:
        runtime_s = unsettled[-1].get('runtime_s') or 0.0
        return (f"[FAIL] Melt: {dev_label} NOT SETTLED after {_format_melt_duration(runtime_s)} "
                f"— see 'NOT SETTLED' line above")
    wrong = [b for b in benchmarks if b and correctness_failures(b)]
    if wrong:
        bench = wrong[0]
        return (f"[FAIL] Correctness: {bench['name']} ({bench['params'].get('dtype')}) on {dev_label}: "
                f"{'; '.join(correctness_failures(bench))}")
    return f"[OK] Benchmark run finished on {dev_label}"


def _multi_gpu_melt_closing_line(results: List[dict]) -> Optional[str]:
    """Parent-side closing line naming every GPU whose melt did not settle, or None."""
    failed = [r['gpu_index'] for r in results if _unsettled_melts(r.get('benchmarks', []))]
    if not failed:
        return None
    gpus = ", ".join(f"GPU {g}" for g in sorted(failed))
    return f"[FAIL] Melt: NOT SETTLED on {gpus} — see 'NOT SETTLED' lines above"


def _gpus_with_wrong_results(results: List[dict]) -> str:
    """List the GPUs with a correctness failure, e.g. "GPU 1, GPU 3"; empty if there are none."""
    failed = sorted({r['gpu_index'] for r in results for b in r.get('benchmarks', []) if b and correctness_failures(b)})
    return ", ".join(f"GPU {g}" for g in failed)


def _multi_gpu_correctness_closing_line(results: List[dict]) -> Optional[str]:
    """Return a multi-GPU run's closing [FAIL] line naming every GPU with a wrong or inconsistent result, or None."""
    gpus = _gpus_with_wrong_results(results)
    if not gpus:
        return None
    return f"[FAIL] Correctness: wrong or inconsistent results on {gpus}; see the summary table"


class _SiblingTempWarning(NamedTuple):
    gpu_index: int
    delta_c: float
    own_temp_c: float
    sibling_median_c: float
    power_w: float
    message: str


class _MeltThermalReading(NamedTuple):
    gpu_index: int
    bench: dict
    temp_c: float
    power_w: float


def _melt_thermal_readings(results: List[dict]) -> List[_MeltThermalReading]:
    """One ``(gpu, melt result, end-of-dose temp, mean power)`` per GPU whose melt has both numbers.

    The temperature is ``end_temp_C`` (the last ``--melt-window-s``), not the
    run average: a GPU that started hot and cooled to match its siblings is
    fine, and one that is still hotter after the dose is the one to look at.
    """
    readings = []
    for result in results:
        for bench in result.get('benchmarks', []):
            if not (bench and _is_melt(bench)):
                continue
            temp, power = bench.get('end_temp_C'), bench.get('telemetry', {}).get('power_W_mean')
            if temp is not None and power:
                readings.append(_MeltThermalReading(result['gpu_index'], bench, temp, power))
                break
    return readings


def _sibling_temp_message(gpu_index: int, delta_c: float, own_c: float, median_c: float, power_w: float) -> str:
    return (f"[GPU{gpu_index} Melt] ends the dose {delta_c:.1f} °C hotter than siblings at equal power "
            f"({own_c:.1f} vs {median_c:.1f} °C @ {power_w:.0f} W) — check thermal path "
            f"(TIM coverage, mount pressure, coolant flow position)")


def _melt_sibling_temp_warnings(results: List[dict], warn_c: float,
                                power_tolerance_pct: float = MELT_SIBLING_POWER_TOLERANCE_PCT
                                ) -> List[_SiblingTempWarning]:
    """GPUs whose end-of-dose temperature exceeds the median of their equal-power siblings by > ``warn_c``.

    TIM spreading lowers thermal resistance, so at equal power a well-seated
    module runs cooler; a GPU that is much hotter than siblings drawing the
    same power has a thermal-path problem even if its GFLOP/s settled.
    Siblings are other GPUs with a melt result whose mean power is within
    ``power_tolerance_pct`` of this GPU's; without one there is no comparison.
    ``warn_c`` ≤ 0 disables.  Diagnostic only — never gates SETTLED.
    """
    if warn_c <= 0:
        return []
    readings = _melt_thermal_readings(results)
    warnings = []
    for reading in readings:
        tolerance_w = reading.power_w * power_tolerance_pct / 100.0
        siblings = [other.temp_c for other in readings
                    if other.gpu_index != reading.gpu_index and abs(other.power_w - reading.power_w) <= tolerance_w]
        if not siblings:
            continue
        median_c = statistics.median(siblings)
        delta_c = reading.temp_c - median_c
        if delta_c > warn_c:
            warnings.append(_SiblingTempWarning(
                reading.gpu_index, delta_c, reading.temp_c, median_c, reading.power_w,
                _sibling_temp_message(reading.gpu_index, delta_c, reading.temp_c, median_c, reading.power_w)))
    return warnings


def _annotate_sibling_temp_deltas(results: List[dict], warnings: List[_SiblingTempWarning]) -> None:
    """Store each warning's offset on that GPU's melt result (summary note and JSON ``temp_sibling_delta_C``)."""
    deltas = {warning.gpu_index: round(warning.delta_c, 1) for warning in warnings}
    for reading in _melt_thermal_readings(results):
        if reading.gpu_index in deltas:
            reading.bench['temp_sibling_delta_C'] = deltas[reading.gpu_index]


def _melt_sibling_warn_threshold(results: List[dict], args) -> float:
    """The threshold the melts ran with (so a YAML ``temp_sibling_warn_c`` applied in the children counts), else the flag."""
    for reading in _melt_thermal_readings(results):
        configured = reading.bench.get('params', {}).get('temp_sibling_warn_c')
        if configured is not None:
            return configured
    return args.melt_temp_sibling_warn_c


def _summary_status(bench: dict, tel_stats: dict, efficiency_warn_pct: float) -> Tuple[str, str]:
    """Return ``(status, notes)`` for one benchmark on one GPU. A wrong result is FAIL, however well it performed."""
    if _is_melt(bench):
        return _melt_status(bench)
    status, note = _performance_status(bench, tel_stats, efficiency_warn_pct)
    failures = correctness_failures(bench)
    if failures:
        return "FAIL", "; ".join(failures + ([note] if note else []))
    return status, note


def _performance_status(bench: dict, tel_stats: dict, efficiency_warn_pct: float) -> Tuple[str, str]:
    throttled = (bench.get('throttled', False) or tel_stats.get('throttled', False)
                 or bench.get('telemetry', {}).get('throttled', False))
    efficiency = bench.get('efficiency_pct', None)
    if throttled:
        return "FAIL", "Throttled"
    if efficiency is not None and efficiency < efficiency_warn_pct:
        return "FAIL", f"Low efficiency ({efficiency:.0f}%)"
    return "PASS", ""


def _summary_display_label(bench: dict, dtype: str) -> str:
    """Table heading for a benchmark, with extra context when the same
    benchmark may appear several times with different parameters."""
    params = bench.get('params', {})
    extra_parts = []
    if 'pattern' in params:
        extra_parts.append(params['pattern'])
    if not extra_parts:
        return f"{bench['name']} ({dtype})"
    return f"{bench['name']} ({dtype}, {', '.join(extra_parts)})"


def _mark_fastest(group_results: List[dict]) -> None:
    """Annotate the fastest clean row(s) of a multi-GPU group with "Fastest"."""
    measured = [r for r in group_results if r['performance'] is not None]
    if len(measured) <= 1:
        return
    fastest_perf = max(r['performance'] for r in measured)
    for r in measured:
        if r['performance'] == fastest_perf and not r['notes']:
            r['notes'] = "Fastest"


def _summary_group(groups: Dict[str, dict], test_key: str, record: dict, dtype: str) -> dict:
    if test_key not in groups:
        groups[test_key] = {
            'name': record['name'],
            'dtype': dtype,
            'unit': record['unit'],
            'display_label': _summary_display_label(record, dtype),
            'results': [],
        }
    return groups[test_key]


def _skipped_summary_row(skip: dict, gpu_idx: int, serial: str) -> dict:
    return {'gpu': gpu_idx, 'serial': serial, 'performance': None, 'power_avg': None, 'temp_max': None,
            'status': SKIPPED_STATUS, 'notes': skip['reason']}


def _format_summary_table_row(r: dict, unit: str) -> str:
    """Format one row of the multi-GPU BENCHMARK SUMMARY table; a SKIPPED row shows N/A for its numbers."""
    perf_str = f"{r['performance']:.1f} {unit}" if r['performance'] is not None else "N/A"
    power_str = f"{r['power_avg']:.0f}W" if r['power_avg'] else "N/A"
    temp_str = f"{r['temp_max']:.0f}C" if r['temp_max'] else "N/A"
    return (f"{r['gpu']:<4} | {r['serial']:<12} | {perf_str:<13} | {power_str:<10} | {temp_str:<9} | "
            f"{r['status']:<6} | {r['notes']}")


def _group_summary_benchmarks(results: List[dict], efficiency_warn_pct: float) -> Dict[str, dict]:
    """Group per-GPU benchmark results for the summary table and CSV.

    Groups are keyed by position index + name + dtype so that distinct
    config entries for the same benchmark (e.g. memory_traffic streaming
    vs random) stay separate.  SKIPPED benchmarks get groups of their
    own, whose keys sort after every completed one.  Each group's ``results`` are sorted by GPU
    index and the fastest clean row is marked when >1 GPU ran the test.
    """
    groups: Dict[str, dict] = {}
    for result in results:
        gpu_idx = result['gpu_index']
        serial = result.get('serial', 'N/A')
        tel_stats = result.get('telemetry_stats', {})

        for bench_idx, bench in enumerate(result.get('benchmarks', [])):
            if not bench:
                continue
            dtype = bench.get('params', {}).get('dtype', 'unknown')
            group = _summary_group(groups, f"{bench_idx:03d}_{bench['name']}_{dtype}", bench, dtype)
            status, notes = _summary_status(bench, tel_stats, efficiency_warn_pct)
            # Use per-benchmark telemetry if available, fallback to overall stats
            bench_tel = bench.get('telemetry', {})
            group['results'].append({
                'gpu': gpu_idx,
                'serial': serial,
                'performance': _summary_performance(bench),
                'power_avg': bench_tel.get('power_W_mean', tel_stats.get('power_W_mean', 0)),
                'temp_max': bench_tel.get('temp_gpu_C_max', tel_stats.get('temp_gpu_C_max', 0)),
                'status': status,
                'notes': notes,
            })

        for skip_idx, skip in enumerate(result.get('skipped', [])):
            dtype = skip['params']['dtype']
            group = _summary_group(groups, f"skip_{skip_idx:03d}_{skip['name']}_{dtype}", skip, dtype)
            group['results'].append(_skipped_summary_row(skip, gpu_idx, serial))

    for group in groups.values():
        group['results'].sort(key=lambda r: r['gpu'])
        _mark_fastest(group['results'])
    return groups


def _build_summary_rows(results: List[dict], efficiency_warn_pct: float) -> List[dict]:
    """Flatten grouped results into ``--summary-csv`` rows.

    Rows follow the summary table order (benchmark position, then GPU) and
    carry exactly ``_SUMMARY_CSV_FIELDNAMES``.  Works for any number of
    GPUs — a single-GPU run yields one row per benchmark.
    """
    groups = _group_summary_benchmarks(results, efficiency_warn_pct)
    rows = []
    for test_key in sorted(groups):
        group = groups[test_key]
        for r in group['results']:
            rows.append({
                'test': group['name'],
                'dtype': group['dtype'],
                'gpu': r['gpu'],
                'serial': r['serial'],
                'performance': r['performance'],
                'unit': group['unit'],
                'power_avg_W': r['power_avg'],
                'temp_max_C': r['temp_max'],
                'status': r['status'],
                'notes': r['notes'],
            })
    return rows


def _write_summary_csv(rows: List[dict], path: str, log) -> Optional[Path]:
    """Write summary rows to ``_unique_output_path(path)``.

    Returns the written path, or ``None`` (after a warning) when the file
    cannot be created — results were already reported, so the run goes on.
    """
    import csv
    csv_path = _unique_output_path(path)
    try:
        with open(csv_path, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=_SUMMARY_CSV_FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)
    except OSError as e:
        log.warning(f"Failed to export CSV summary: {e}")
        return None
    log.info(f"Summary exported to CSV: {csv_path}")
    return csv_path


# ───────────────────────────────────────────────────────────────────────
# Syslog / dmesg structured output  (--syslog, --syslog-dmesg)
# ───────────────────────────────────────────────────────────────────────
class SyslogReporter:
    """Write structured key=value entries to syslog.

    Reads existing result dicts produced by ``_log_summary`` — no new
    hardware queries.  Severity is derived from the threshold flags that
    the user already provides (``--temp-warn-C``, ``--temp-critical-C``,
    ``--efficiency-warn-pct``).
    """

    def __init__(self, tag: str = "torch-hammer",
                 temp_warn: float = 90.0,
                 temp_critical: float = 95.0,
                 efficiency_warn: float = 70.0,
                 run_id: str | None = None) -> None:
        import syslog as _syslog
        self._syslog = _syslog
        _syslog.openlog(tag, _syslog.LOG_PID, _syslog.LOG_USER)
        self.temp_warn = temp_warn
        self.temp_critical = temp_critical
        self.efficiency_warn = efficiency_warn
        if run_id is None:
            import uuid
            run_id = uuid.uuid4().hex[:8]
        self.run_id = run_id

    # ── formatting helpers ──────────────────────────────────────────

    @staticmethod
    def _kv(d: dict) -> str:
        """Flatten *d* into a syslog-safe ``key=value`` string."""
        return " ".join(
            f"{k}={str(v).replace(' ', '_')}"
            for k, v in d.items()
            if v is not None and v != ""
        )

    def _priority(self, result: dict) -> int:
        """Derive syslog priority from existing threshold fields."""
        s = self._syslog
        if result.get("status") == "FAIL":
            return s.LOG_ERR
        temp = result.get("temp_max_c")
        if temp is not None:
            try:
                temp = float(temp)
                if temp >= self.temp_critical:
                    return s.LOG_CRIT
                if temp >= self.temp_warn:
                    return s.LOG_WARNING
            except (TypeError, ValueError):
                pass
        if result.get("throttled") in ("true", True):
            return s.LOG_WARNING
        eff = result.get("efficiency_pct")
        if eff is not None:
            try:
                if float(eff) < self.efficiency_warn:
                    return s.LOG_WARNING
            except (TypeError, ValueError):
                pass
        return s.LOG_INFO

    # ── public API ──────────────────────────────────────────────────

    def run_start(self, hostname: str, gpu_count: int) -> str:
        from datetime import datetime, timezone
        ts = datetime.now(timezone.utc).isoformat()
        msg = f"RUN_START run_id={self.run_id} ts={ts} host={hostname} gpus={gpu_count}"
        self._syslog.syslog(self._syslog.LOG_INFO, msg)
        return msg

    def bench_result(self, row: dict) -> str:
        line = f"BENCH_RESULT {self._kv(row)}"
        self._syslog.syslog(self._priority(row), line)
        return line

    def bench_skip(self, row: dict) -> str:
        """Log a BENCH_SKIP line for a benchmark that could not run on this device.

        It is logged at NOTICE priority, not as an error, because a skip says nothing bad about the hardware.
        """
        line = f"BENCH_SKIP {self._kv(row)}"
        self._syslog.syslog(self._syslog.LOG_NOTICE, line)
        return line

    def run_end(self, passed: int, failed: int, elapsed: float, skipped: int = 0) -> str:
        from datetime import datetime, timezone
        ts = datetime.now(timezone.utc).isoformat()
        msg = (f"RUN_END run_id={self.run_id} ts={ts} passed={passed} failed={failed} skipped={skipped} "
               f"total_elapsed={elapsed:.1f}s")
        self._syslog.syslog(self._syslog.LOG_INFO, msg)
        return msg

    def close(self) -> None:
        self._syslog.closelog()


class DmesgWriter:
    """Write to ``/dev/kmsg`` for kernel ring-buffer correlation.

    Falls back gracefully when the device is not available or the process
    lacks ``CAP_SYSLOG`` / root privileges.
    """

    def __init__(self, log: logging.Logger | None = None) -> None:
        self._fd = None
        try:
            self._fd = open("/dev/kmsg", "w")          # noqa: SIM115
        except PermissionError:
            if log:
                log.warning(
                    "--syslog-dmesg: cannot write to /dev/kmsg (Permission denied). "
                    "Requires root or CAP_SYSLOG. Continuing with syslog only. "
                    "Hint: sudo setcap cap_syslog+ep $(which python3)")
        except FileNotFoundError:
            if log:
                log.warning(
                    "--syslog-dmesg: /dev/kmsg not found (not Linux?). "
                    "Continuing with syslog only.")

    @property
    def available(self) -> bool:
        return self._fd is not None

    def write(self, msg: str) -> None:
        if self._fd is not None:
            try:
                self._fd.write(f"torch-hammer: {msg}\n")
                self._fd.flush()
            except OSError:
                pass  # Ring buffer full or fd closed — never crash

    def close(self) -> None:
        if self._fd is not None:
            self._fd.close()
            self._fd = None


def _build_syslog_row(perf: dict, tel_data: dict, gpu_index: int,
                      verbose: bool = False,
                      run_id: str = "") -> dict:
    """Build a syslog KV row from a ``perf_summary`` dict.

    Mirrors the logic in ``_compact_row`` so that the syslog KV
    fields are consistent with compact-mode CSV columns.
    """
    import socket
    hostname = tel_data.get('hostname') or socket.gethostname().split('.', 1)[0]
    tel_s = perf.get('telemetry', {})

    row: dict = {}
    if run_id:
        row['run_id'] = run_id
    row.update({
        'hostname':    hostname,
        'gpu':         gpu_index,
        'gpu_model':   tel_data.get('model', ''),
        'serial':      tel_data.get('serial', ''),
        'benchmark':   perf['name'],
        'dtype':       perf.get('params', {}).get('dtype', ''),
        'iterations':  perf.get('iterations', ''),
        'runtime_s':   perf.get('runtime_s', ''),
        'min':         f"{perf['min']:.4f}",
        'mean':        f"{perf['mean']:.4f}",
        'max':         f"{perf['max']:.4f}",
        'unit':        perf['unit'],
        'power_avg_w': f"{tel_s.get('power_W_mean', 0):.1f}" if tel_s.get('power_W_mean') else '',
        'temp_max_c':  _temp_max_c(tel_s),
        'status':      'PASS',
    })

    # Efficiency percentage (if baselines were evaluated)
    if 'efficiency_pct' in perf:
        row['efficiency_pct'] = f"{perf['efficiency_pct']:.1f}"

    # Throttle flag
    if perf.get('throttled'):
        row['throttled'] = 'true'

    # Melt (TIM settling): status follows the settled decision, not throttling
    if _is_melt(perf):
        row['status'] = _melt_status(perf)[0]
        row['settled'] = 'true' if perf.get('settled') else 'false'
        if perf.get('settle_s') is not None:
            row['settle_s'] = f"{perf['settle_s']:.1f}"

    failures = correctness_failures(perf)
    if failures:
        row['status'] = 'FAIL'
        row['correctness'] = '; '.join(failures)

    if verbose:
        row.update({
            'sm_util_mean':     f"{tel_s['sm_util_mean']:.0f}" if 'sm_util_mean' in tel_s else '',
            'mem_bw_util_mean': f"{tel_s['mem_bw_util_mean']:.0f}" if 'mem_bw_util_mean' in tel_s else '',
            'gpu_clock_mean':   f"{tel_s['gpu_clock_mean']:.0f}" if 'gpu_clock_mean' in tel_s else '',
            'mem_used_gb_mean': f"{tel_s['mem_used_MB_mean'] / 1024:.2f}" if 'mem_used_MB_mean' in tel_s else '',
            'throttled':        'true' if perf.get('throttled') else 'false',
        })

    return row


def _build_syslog_skip_row(skip: dict, tel_data: dict, gpu_index: int, run_id: str = "") -> dict:
    """Build the key=value fields of a BENCH_SKIP line: which GPU skipped which benchmark, and why."""
    import socket
    row: dict = {'run_id': run_id} if run_id else {}
    row.update({
        'hostname':  tel_data.get('hostname') or socket.gethostname().split('.', 1)[0],
        'gpu':       gpu_index,
        'gpu_model': tel_data.get('model', ''),
        'serial':    tel_data.get('serial', ''),
        'benchmark': skip['name'],
        'dtype':     skip['params']['dtype'],
        'status':    SKIPPED_STATUS,
        'reason':    skip['reason'],
    })
    return row


def _syslog_tally_key(perf) -> str:
    """Return which RUN_END count a benchmark adds to: "failed" if it errored or gave a wrong result,
    "skipped" if it could not run, otherwise "passed"."""
    if is_skipped(perf):
        return "skipped"
    if perf is None or correctness_failures(perf):
        return "failed"
    return "passed"


def _log_summary(name, vals, unit, logger, tel, device, params=None, baselines=None, verbose=False, skip_telemetry=10, tel_thread=None, runtime_s=None):
    s = dict(min=min(vals), mean=statistics.mean(vals), max=max(vals))
    tel_data = tel.read()
    tel_stats = tel.get_stats(skip_first_n=skip_telemetry)
    gpu_id = tel_data.get('device_id', '?')
    
    # Get device-appropriate label (GPU0, MPS, or CPU)
    dev_label = device_label(device, gpu_id)
    
    # Build header with benchmark name and performance
    perf_str = f"{s['min']:.2f} / {s['mean']:.2f} / {s['max']:.2f} {unit}"
    
    # Collect per-iteration telemetry with performance values and timestamps
    iteration_telemetry = []
    if tel_thread:
        with tel_thread.lock:
            # Samples stored per iteration are the same objects as in all_samples;
            # an identity index keeps this linear for long runs (melt: 10^4+ cycles).
            sample_timestamps = {id(reading): ts for ts, reading in tel_thread.all_samples}
            # Get all iterations that have telemetry samples
            for iter_num in sorted(tel_thread.iteration_samples.keys()):
                samples = tel_thread.iteration_samples[iter_num]
                if samples and iter_num < len(vals):
                    # Get corresponding performance value and timestamp
                    perf_value = vals[iter_num]
                    # Use timestamp from first sample in iteration window
                    timestamp = sample_timestamps.get(id(samples[0]))
                    
                    iteration_telemetry.append({
                        'iteration': iter_num,
                        'timestamp': timestamp,
                        'performance': perf_value,
                        'unit': unit,
                        'telemetry': samples[0]  # First sample in iteration window
                    })
    
    # Return performance summary for multi-GPU aggregation
    perf_summary = {
        'name': name,
        'min': s['min'],
        'mean': s['mean'],
        'max': s['max'],
        'unit': unit,
        'iterations': len(vals),
        'runtime_s': round(runtime_s, 3) if runtime_s is not None else None,
        'params': params or {},  # Include test parameters
        'telemetry': tel_stats or {},  # Include telemetry stats for this benchmark
        'iteration_telemetry': iteration_telemetry  # Per-iteration telemetry with perf + timestamp
    }
    
    # Throttle warning - check if throttling occurred during entire run
    throttle_msg = ""
    if hasattr(tel, 'throttle_detected') and tel.throttle_detected:
        if hasattr(tel, 'hw_slowdown_count'):  # NVIDIA
            reasons = []
            if tel.hw_slowdown_count > 0:
                reasons.append(f"HW_THERMAL({tel.hw_slowdown_count}x)")
            if tel.sw_slowdown_count > 0:
                reasons.append(f"SW_THERMAL({tel.sw_slowdown_count}x)")
            if tel.power_limit_count > 0:
                reasons.append(f"HW_POWER_BRAKE({tel.power_limit_count}x)")
            throttle_msg = f" [THROTTLED: {', '.join(reasons)}]"
        else:  # AMD
            reasons = []
            if getattr(tel, 'thermal_throttle_count', 0):
                reasons.append(f"THERMAL({tel.thermal_throttle_count}x)")
            throttle_msg = (f" [THROTTLED: {', '.join(reasons)}]" if reasons
                            else f" [THROTTLED ({tel.throttle_count}x readings)]")

    # Record throttling in every mode, not only --verbose: the summary table uses it to set the status
    if hasattr(tel, 'throttle_detected') and tel.throttle_detected:
        perf_summary['throttled'] = True
        if hasattr(tel, 'hw_slowdown_count'):  # NVIDIA
            perf_summary['hw_thermal_count'] = tel.hw_slowdown_count
            perf_summary['sw_thermal_count'] = tel.sw_slowdown_count
            perf_summary['power_limit_count'] = tel.power_limit_count
        else:  # AMD
            perf_summary['throttle_count'] = tel.throttle_count
    
    # Skip detailed logging in verbose mode - just return summary data
    # In verbose mode, user sees CSV rows during run and table at end
    if verbose:
        # Still do baseline validation to populate perf_summary
        if params and tel_data:
            model_name = tel_data.get('model', '')
            dtype = params.get('dtype', '')
            tf32_mode = params.get('tf32', False)
            
            validation = validate_performance(model_name, name, dtype, s['mean'], unit, tf32_mode, logger, baselines=baselines)
            if validation['warning']:
                perf_summary['efficiency_pct'] = validation['efficiency']
                perf_summary['expected_tflops'] = validation['expected']
            elif validation['efficiency']:
                perf_summary['efficiency_pct'] = validation['efficiency']
        
        # Calculate power efficiency for summary
        if tel_stats and 'power_W_mean' in tel_stats:
            avg_power = tel_stats['power_W_mean']
            if unit == "GFLOP/s" and avg_power > 0:
                perf_summary['gflops_per_watt'] = s['mean'] / avg_power
            elif unit == "GB/s" and avg_power > 0:
                perf_summary['gbps_per_watt'] = s['mean'] / avg_power
        
        return perf_summary
    
    # Non-verbose mode: log detailed summary blocks
    logger.info(f"{'='*80}")
    logger.info(f"[{dev_label} {name}] Performance: {perf_str} (min/mean/max){throttle_msg}")
    
    # Power efficiency metrics
    if tel_stats and 'power_W_mean' in tel_stats:
        avg_power = tel_stats['power_W_mean']
        if unit == "GFLOP/s" and avg_power > 0:
            gflops_per_watt = s['mean'] / avg_power
            perf_summary['gflops_per_watt'] = gflops_per_watt
            logger.info(f"[{dev_label} {name}] Power Efficiency: {gflops_per_watt:.2f} GFLOP/s/W (avg)")
        elif unit == "GB/s" and avg_power > 0:
            gbps_per_watt = s['mean'] / avg_power
            perf_summary['gbps_per_watt'] = gbps_per_watt
            logger.info(f"[{dev_label} {name}] Power Efficiency: {gbps_per_watt:.3f} GB/s/W (avg)")
    
    # Baseline validation for known hardware
    if params and tel_data:
        model_name = tel_data.get('model', '')
        dtype = params.get('dtype', '')
        tf32_mode = params.get('tf32', False)
        
        validation = validate_performance(model_name, name, dtype, s['mean'], unit, tf32_mode, logger, baselines=baselines)
        if validation['warning']:
            logger.warning(f"[{dev_label} {name}] {validation['warning']}")
            perf_summary['efficiency_pct'] = validation['efficiency']
            perf_summary['expected_tflops'] = validation['expected']
        elif validation['efficiency']:
            perf_summary['efficiency_pct'] = validation['efficiency']
            logger.info(f"[{dev_label} {name}] Hardware Efficiency: {validation['efficiency']:.1f}% of theoretical peak")
    
    # Log comprehensive telemetry statistics
    if tel_stats:
        logger.info(f"[{dev_label} {name}] Telemetry Statistics (min / mean / max):")
        
        # Group related metrics
        if 'sm_util_min' in tel_stats:
            logger.info(f"[{dev_label} {name}]   SM Utilization:  {tel_stats['sm_util_min']:.0f}% / {tel_stats['sm_util_mean']:.0f}% / {tel_stats['sm_util_max']:.0f}%")
        if 'mem_bw_util_min' in tel_stats:
            logger.info(f"[{dev_label} {name}]   Mem BW Util:     {tel_stats['mem_bw_util_min']:.0f}% / {tel_stats['mem_bw_util_mean']:.0f}% / {tel_stats['mem_bw_util_max']:.0f}%")
        if 'mem_util_min' in tel_stats:  # AMD
            logger.info(f"[{dev_label} {name}]   Mem Utilization: {tel_stats['mem_util_min']:.0f}% / {tel_stats['mem_util_mean']:.0f}% / {tel_stats['mem_util_max']:.0f}%")
        
        if 'temp_gpu_C_min' in tel_stats:
            logger.info(f"[{dev_label} {name}]   GPU Temp:        {tel_stats['temp_gpu_C_min']:.0f}°C / {tel_stats['temp_gpu_C_mean']:.0f}°C / {tel_stats['temp_gpu_C_max']:.0f}°C")
        if 'temp_hbm_C_min' in tel_stats:
            logger.info(f"[{dev_label} {name}]   HBM Temp:        {tel_stats['temp_hbm_C_min']:.0f}°C / {tel_stats['temp_hbm_C_mean']:.0f}°C / {tel_stats['temp_hbm_C_max']:.0f}°C")
        if 'cpu_util_min' in tel_stats:
            logger.info(f"[{dev_label} {name}]   CPU Utilization: {tel_stats['cpu_util_min']:.0f}% / {tel_stats['cpu_util_mean']:.0f}% / {tel_stats['cpu_util_max']:.0f}%")
        if 'temp_cpu_C_min' in tel_stats:
            logger.info(f"[{dev_label} {name}]   CPU Temp:        {tel_stats['temp_cpu_C_min']:.0f}°C / {tel_stats['temp_cpu_C_mean']:.0f}°C / {tel_stats['temp_cpu_C_max']:.0f}°C")
        
        if 'power_W_min' in tel_stats:
            logger.info(f"[{dev_label} {name}]   Power:           {tel_stats['power_W_min']:.0f}W / {tel_stats['power_W_mean']:.0f}W / {tel_stats['power_W_max']:.0f}W")
        
        if 'gpu_clock_min' in tel_stats:
            logger.info(f"[{dev_label} {name}]   GPU Clock:       {tel_stats['gpu_clock_min']:.0f}MHz / {tel_stats['gpu_clock_mean']:.0f}MHz / {tel_stats['gpu_clock_max']:.0f}MHz")
        if 'cpu_clock_min' in tel_stats:
            logger.info(f"[{dev_label} {name}]   CPU Clock:       {tel_stats['cpu_clock_min']:.0f}MHz / {tel_stats['cpu_clock_mean']:.0f}MHz / {tel_stats['cpu_clock_max']:.0f}MHz")
        
        if 'mem_used_MB_min' in tel_stats:
            min_gb = tel_stats['mem_used_MB_min'] / 1024
            mean_gb = tel_stats['mem_used_MB_mean'] / 1024
            max_gb = tel_stats['mem_used_MB_max'] / 1024
            logger.info(f"[{dev_label} {name}]   Memory Used:     {min_gb:.1f}GB / {mean_gb:.1f}GB / {max_gb:.1f}GB")
    
    logger.info(f"{'='*80}")
    return perf_summary


# ───────────────────────────────────────────────────────────────────────
# 4b. DEVICE LABELING HELPER  ──────────────────────────────────────────
def device_label(device: torch.device, index: Any = 0) -> str:
    """Get human-readable device label for logging.
    
    Args:
        device: PyTorch device object
        index: GPU index (int) or fallback value (str like '?'). Non-int values default to 0.
    
    Returns:
        "GPU0", "GPU1", etc. for CUDA
        "MPS" for Apple Metal
        "CPU" for CPU-only mode
    """
    if device.type == "cuda":
        # Prefer device.index (set by torch.device('cuda:N')) over telemetry-derived index
        # This avoids race conditions with background telemetry thread and
        # incorrect device_id from AMD amdsmi handle ordering in multi-process runs
        if device.index is not None:
            return f"GPU{device.index}"
        idx = index if isinstance(index, int) else 0
        return f"GPU{idx}"
    elif device.type == "mps":
        return "MPS"
    else:
        return "CPU"


# ───────────────────────────────────────────────────────────────────────
# 4c. NUMA & CPU AFFINITY HELPERS  ─────────────────────────────────────
@functools.lru_cache(maxsize=None)
def _amdsmi_gpu_numa_node(gpu_index: int) -> Optional[int]:
    """NUMA node of a ROCm GPU as amdsmi reports it, or None if it cannot be determined.

    PyTorch numbers only the GPUs it can see, so the index is first mapped through
    HIP_VISIBLE_DEVICES (or CUDA_VISIBLE_DEVICES) and then ROCR_VISIBLE_DEVICES, which
    batch schedulers such as Slurm set. Anything ambiguous, such as a GPU UUID in those
    lists, returns None so the caller falls back to its other methods.
    """
    if not getattr(torch.version, "hip", None):
        return None
    index = gpu_index
    for names in (("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"), ("ROCR_VISIBLE_DEVICES",)):
        value = next((os.environ[n] for n in names if os.environ.get(n, "").strip()), "")
        if not value:
            continue
        entries = [e.strip() for e in value.split(",") if e.strip()]
        if index >= len(entries) or not entries[index].isdigit():
            return None
        index = int(entries[index])
    try:
        import amdsmi
        amdsmi.amdsmi_init()
        handles = amdsmi.amdsmi_get_processor_handles()
        if index >= len(handles):
            return None
        node = int(amdsmi.amdsmi_topo_get_numa_node_number(handles[index]))
    except Exception:
        return None
    return node if node >= 0 else None


def get_gpu_numa_node(gpu_index: int) -> int:
    """Get CPU NUMA node for a GPU (NVIDIA and AMD).
    
    For NVIDIA: Uses nvidia-smi topo to get CPU NUMA affinity.
    For AMD: Uses amdsmi on ROCm builds of PyTorch, then rocm-smi --showtoponuma, then sysfs.
    """
    # Try NVIDIA first
    if shutil.which("nvidia-smi"):
        try:
            # Parse nvidia-smi topo -m for accurate CPU NUMA affinity
            result = subprocess.run(
                ["nvidia-smi", "topo", "-m"],
                capture_output=True, text=True, check=True
            )
            # Parse output: look for GPU{index} row and extract NUMA Affinity column
            lines = result.stdout.strip().split('\n')
            for line in lines:
                if line.startswith(f'GPU{gpu_index}'):
                    # Format: GPU0  X  NV6  NV6  NV6  0-71  0  4
                    # Columns: GPU, connections..., CPU Affinity, NUMA Affinity, GPU NUMA ID
                    parts = line.split()
                    # NUMA Affinity is second-to-last column
                    if len(parts) >= 2:
                        try:
                            numa_affinity = int(parts[-2])
                            return numa_affinity if numa_affinity >= 0 else 0
                        except ValueError:
                            pass
        except Exception:
            pass
    
    # AMD: amdsmi knows each GPU's NUMA node; rocm-smi is no longer shipped with newer ROCm
    numa_node = _amdsmi_gpu_numa_node(gpu_index)
    if numa_node is not None:
        return numa_node

    # Try AMD rocm-smi
    if shutil.which("rocm-smi"):
        try:
            # rocm-smi --showtoponuma shows NUMA node for each GPU
            result = subprocess.run(
                ["rocm-smi", "--showtoponuma"],
                capture_output=True, text=True, check=True
            )
            # Parse output - look for GPU[index] and its NUMA node
            # Format varies, look for patterns like "GPU[0]" or "GPU 0" followed by NUMA info
            lines = result.stdout.strip().split('\n')
            for i, line in enumerate(lines):
                if f'GPU[{gpu_index}]' in line or f'GPU {gpu_index}' in line:
                    # Look for NUMA node number in this or following lines
                    for check_line in [line] + lines[i+1:i+3]:
                        # Look for patterns like "NUMA node: 0" or just a number
                        import re
                        numa_match = re.search(r'NUMA[^0-9]*(\d+)', check_line, re.IGNORECASE)
                        if numa_match:
                            return int(numa_match.group(1))
                        # Also check for just "Node: X" pattern
                        node_match = re.search(r'Node[^0-9]*(\d+)', check_line, re.IGNORECASE)
                        if node_match:
                            return int(node_match.group(1))
        except Exception:
            pass
    
    # Fallback: try sysfs for any GPU type
    # Try render node first (more reliable for AMD)
    for path_pattern in [
        f"/sys/class/drm/renderD{128 + gpu_index}/device/numa_node",
        f"/sys/class/drm/card{gpu_index}/device/numa_node",
    ]:
        try:
            if os.path.exists(path_pattern):
                with open(path_pattern) as f:
                    numa_node = int(f.read().strip())
                    return numa_node if numa_node >= 0 else 0
        except Exception:
            pass
    
    return 0  # Default to NUMA node 0


def get_numa_cpus(numa_node: int) -> List[int]:
    """Get CPU cores for a NUMA node."""
    try:
        cpulist_path = f"/sys/devices/system/node/node{numa_node}/cpulist"
        if os.path.exists(cpulist_path):
            with open(cpulist_path) as f:
                cpulist = f.read().strip()
                # Parse ranges like "0-15,32-47"
                cpus = []
                for part in cpulist.split(','):
                    if '-' in part:
                        start, end = map(int, part.split('-'))
                        cpus.extend(range(start, end + 1))
                    else:
                        cpus.append(int(part))
                return cpus
    except Exception as e:
        logging.warning(f"Could not read NUMA CPU list: {e}")
    return []


def format_cpu_list(cpus: List[int]) -> str:
    """Format CPU list as compact ranges (e.g., '0-15,32-47' instead of full list)."""
    if not cpus:
        return "[]"
    
    cpus_sorted = sorted(cpus)
    ranges = []
    start = cpus_sorted[0]
    end = cpus_sorted[0]
    
    for cpu in cpus_sorted[1:]:
        if cpu == end + 1:
            end = cpu
        else:
            ranges.append(f"{start}-{end}" if start != end else f"{start}")
            start = end = cpu
    
    # Add final range
    ranges.append(f"{start}-{end}" if start != end else f"{start}")
    return ",".join(ranges)


def set_cpu_affinity(cpus: List[int], quiet: bool = False) -> bool:
    """Set CPU affinity for current process.
    
    Args:
        cpus: List of CPU cores to pin to
        quiet: If True, suppress logging (caller will log instead)
    """
    try:
        import os
        if hasattr(os, 'sched_setaffinity'):
            os.sched_setaffinity(0, cpus)
            if not quiet:
                logging.info(f"CPU affinity: pinned to {format_cpu_list(cpus)}")
            return True
    except Exception as e:
        logging.warning(f"Could not set CPU affinity: {e}")
    return False


def get_gpu_numa_mapping(gpu_indices: List[int]) -> Dict[int, List[int]]:
    """Get mapping of NUMA nodes to GPUs for intelligent CPU distribution.
    
    Returns:
        Dict mapping NUMA node ID to list of GPU indices on that node
    """
    numa_to_gpus = {}
    for gpu_idx in gpu_indices:
        numa_node = get_gpu_numa_node(gpu_idx)
        if numa_node not in numa_to_gpus:
            numa_to_gpus[numa_node] = []
        numa_to_gpus[numa_node].append(gpu_idx)
    return numa_to_gpus


def distribute_cpus_for_gpus(gpu_indices: List[int]) -> Dict[int, List[int]]:
    """Assign CPUs per GPU from its NUMA domain.
    
    Each GPU gets:
      - One dedicated CPU for benchmark (starting from 2nd core, skipping core 0)
      - Last CPU in its NUMA domain for telemetry
    
    For 1:1 GPU:NUMA mapping (e.g., GH200), each GPU has its own telemetry CPU.
    For multi-GPU per NUMA, GPUs on the same NUMA share the telemetry CPU.
    
    Example: GH200 (1 GPU per NUMA, CPUs 0-17 per domain)
      NUMA0: GPU 0 → [1, 17]   (benchmark=1, telemetry=17)
      NUMA1: GPU 1 → [19, 35]  (benchmark=19, telemetry=35)
      NUMA2: GPU 2 → [37, 53]  (benchmark=37, telemetry=53)
      NUMA3: GPU 3 → [55, 71]  (benchmark=55, telemetry=71)
    
    Example: 4 GPUs on NUMA0 (CPUs 0-31)
      GPU 0 → [1, 31]   (benchmark=1, telemetry=31 shared)
      GPU 1 → [2, 31]   (benchmark=2, telemetry=31 shared)
      GPU 2 → [3, 31]
      GPU 3 → [4, 31]
    
    Returns:
        Dict mapping GPU index to list of CPU cores [benchmark_cpu, telemetry_cpu]
    """
    numa_to_gpus = get_gpu_numa_mapping(gpu_indices)
    gpu_to_cpus = {}
    allowed = _STARTUP_CPU_AFFINITY
    # GPUs whose NUMA node has none of the CPUs this process may use (e.g. a batch job's limit)
    gpus_without_local_cpus = []
    
    for numa_node, gpus_on_node in numa_to_gpus.items():
        all_cpus = get_numa_cpus(numa_node)
        if allowed:
            # Keep only the CPUs this process may use; pinning to any other CPU fails.
            all_cpus = [c for c in all_cpus if c in allowed]
            if not all_cpus:
                gpus_without_local_cpus.extend(gpus_on_node)
                continue
        if all_cpus:
            _assign_cpus(sorted(gpus_on_node), all_cpus, gpu_to_cpus)
    
    if gpus_without_local_cpus:
        # Give these GPUs allowed CPUs that no other GPU has taken, so they do not all land on one
        # core. If every allowed CPU is already taken, share them.
        used = {c for cpus in gpu_to_cpus.values() for c in cpus}
        pool = [c for c in sorted(allowed) if c not in used] or sorted(allowed)
        _assign_cpus(sorted(gpus_without_local_cpus), pool, gpu_to_cpus)
    
    return gpu_to_cpus


def _assign_cpus(gpus: List[int], cpus: List[int], gpu_to_cpus: Dict[int, List[int]]) -> None:
    """Give each GPU one benchmark CPU plus the shared telemetry CPU, recording them in gpu_to_cpus.

    The first CPU is kept free for interrupts and the last runs telemetry, so benchmark CPUs come
    from those in between. With fewer than three CPUs, some must be shared. If there are more
    GPUs than benchmark CPUs, the GPUs take turns.
    """
    telemetry_cpu = cpus[-1]
    if len(cpus) > 2:
        benchmark_cpus = cpus[1:-1]
    elif len(cpus) == 2:
        benchmark_cpus = [cpus[0]]
    else:
        benchmark_cpus = cpus           # single core, must share
    for i, gpu_idx in enumerate(gpus):
        gpu_to_cpus[gpu_idx] = [benchmark_cpus[i % len(benchmark_cpus)], telemetry_cpu]   # out of CPUs: start over


def parse_cpu_gpu_map(map_str: str) -> Dict[int, List[int]]:
    """Parse CPU-GPU mapping string like '0:0-15,1:16-31,2:32-47'."""
    mapping = {}
    for entry in map_str.split(','):
        if ':' not in entry:
            continue
        gpu_part, cpu_part = entry.split(':', 1)
        gpu_id = int(gpu_part.strip())
        
        cpus = []
        for cpu_range in cpu_part.split(','):
            cpu_range = cpu_range.strip()
            if '-' in cpu_range:
                start, end = map(int, cpu_range.split('-'))
                cpus.extend(range(start, end + 1))
            else:
                cpus.append(int(cpu_range))
        mapping[gpu_id] = cpus
    return mapping


def parse_cpu_list(cpu_list_str: str) -> List[int]:
    """Parse CPU list string like '0-23,48-71' into list of CPU IDs.
    
    Args:
        cpu_list_str: CPU specification (e.g., '0-23,48-71' or 'all')
    
    Returns:
        List of CPU core IDs
    """
    if cpu_list_str.lower() == 'all':
        return list(range(os.cpu_count() or 1))
    
    cpus = []
    for part in cpu_list_str.split(','):
        part = part.strip()
        if '-' in part:
            start, end = map(int, part.split('-'))
            cpus.extend(range(start, end + 1))
        else:
            cpus.append(int(part))
    return sorted(set(cpus))


def get_physical_core_count(cpu_dir: str = "/sys/devices/system/cpu") -> int:
    """Physical CPU cores this process may run on (excluding hyperthreads).

    Counting the whole node oversubscribes restricted allocations: a one-CPU Slurm step
    (``srun --pty bash``) would run one thread per node core on that single core.
    """
    return _get_physical_core_count_early(cpu_dir, allowed=_STARTUP_CPU_AFFINITY)


def setup_cpu_threading(device: torch.device, args, log) -> None:
    """Configure optimal CPU threading for CPU-only mode.
    
    Sets OMP_NUM_THREADS and thread binding for maximum CPU utilization.
    Only applies when running in CPU-only mode (no GPU/MPS).
    
    Args:
        device: PyTorch device (should be cpu)
        args: Parsed arguments (may have cpu_list override)
        log: Logger instance
    """
    if device.type != "cpu":
        return  # Only for CPU-only mode
    cpus = _setup_cpu_thread_count(args, log)
    configure_cpu_fill(cpus, getattr(args, 'cpu_interleave', True), log)


def _setup_cpu_thread_count(args, log) -> List[int]:
    """Size torch's thread pool for a CPU run; return the CPUs the benchmark may use."""
    # Check for user override via --cpu-list
    if hasattr(args, 'cpu_list') and args.cpu_list:
        cpus = parse_cpu_list(args.cpu_list)
        num_threads = len(cpus)
        log.info(f"CPU threading: using {num_threads} cores from --cpu-list ({format_cpu_list(cpus)})")
        
        # Set thread count
        torch.set_num_threads(num_threads)
        os.environ["OMP_NUM_THREADS"] = str(num_threads)
        
        # Set CPU affinity if available
        if hasattr(os, 'sched_setaffinity'):
            try:
                os.sched_setaffinity(0, cpus)
                os.environ["GOMP_CPU_AFFINITY"] = format_cpu_list(cpus).replace(",", " ")
            except Exception as e:
                log.warning(f"Could not set CPU affinity: {e}")
        return cpus
    
    # Default: use all physical cores (no hyperthreads)
    physical_cores = get_physical_core_count()
    logical_cores = len(_STARTUP_CPU_AFFINITY) if _STARTUP_CPU_AFFINITY else (os.cpu_count() or 1)
    node_logical = os.cpu_count() or logical_cores
    
    log.info(f"CPU threading: {physical_cores} physical cores available ({logical_cores} logical)")
    if logical_cores < node_logical:
        log.warning(f"CPU threading: process may use only {logical_cores} of {node_logical} logical CPUs "
                    f"(e.g. Slurm step without -c); request more CPUs to load the whole node")
    
    # Set PyTorch thread count (works at runtime)
    torch.set_num_threads(physical_cores)
    
    # Note: OMP_NUM_THREADS, OMP_PROC_BIND, OMP_PLACES were set early (before torch import)
    # Verify they match our detected core count
    omp_threads = os.environ.get("OMP_NUM_THREADS", "not set")
    log.info(f"CPU threading: torch.set_num_threads({physical_cores}), OMP_NUM_THREADS={omp_threads}")
    return sorted(_STARTUP_CPU_AFFINITY) if _STARTUP_CPU_AFFINITY else list(range(os.cpu_count() or 1))


# Linux set_mempolicy(2); glibc has no wrapper, so call the syscall directly
_MPOL_INTERLEAVE = 3
_SET_MEMPOLICY_SYSCALL = {"x86_64": 238, "aarch64": 237}


def _parse_id_list(text: str) -> List[int]:
    """Parse a sysfs id list such as ``0-3,16-19`` (empty text gives [])."""
    ids = []
    for part in text.strip().split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-")
            ids.extend(range(int(lo), int(hi) + 1))
        elif part:
            ids.append(int(part))
    return ids


def numa_nodes_for_cpus(cpus, node_dir: str = "/sys/devices/system/node") -> List[int]:
    """NUMA nodes that hold at least one of ``cpus`` and have memory.

    CPU-less memory nodes (CXL, HBM) are excluded: interleaving onto them would slow the benchmark.
    """
    cpus = set(cpus)
    try:
        with open(os.path.join(node_dir, "has_memory")) as f:
            with_memory = set(_parse_id_list(f.read()))
        entries = os.listdir(node_dir)
    except (OSError, ValueError):
        return []
    nodes = []
    for entry in entries:
        if not (entry.startswith("node") and entry[4:].isdigit()):
            continue
        node = int(entry[4:])
        try:
            with open(os.path.join(node_dir, entry, "cpulist")) as f:
                node_cpus = set(_parse_id_list(f.read()))
        except (OSError, ValueError):
            continue
        if node in with_memory and node_cpus & cpus:
            nodes.append(node)
    return sorted(nodes)


def _set_mempolicy_interleave(nodes: List[int]) -> None:
    """Interleave this thread's future page allocations across ``nodes`` (raises OSError on failure)."""
    import ctypes
    nr = _SET_MEMPOLICY_SYSCALL.get(platform.machine())
    if platform.system() != "Linux" or nr is None:
        raise OSError(f"set_mempolicy not supported on {platform.system()} {platform.machine()}")
    words = max(nodes) // 64 + 1
    mask = (ctypes.c_ulong * words)()
    for node in nodes:
        mask[node // 64] |= 1 << (node % 64)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    # maxnode counts bits plus one: the kernel discards the last bit (as libnuma does)
    if libc.syscall(ctypes.c_long(nr), ctypes.c_int(_MPOL_INTERLEAVE), mask, ctypes.c_ulong(words * 64 + 1)) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))


def configure_cpu_fill(cpus, interleave: bool, log, node_dir: str = "/sys/devices/system/node") -> List[int]:
    """Set where ``random_operand`` fills CPU operands; return the NUMA nodes they interleave across.

    Linux places a page on the node of the thread that first writes it.  The fill threads run on
    ``cpus`` and, with ``interleave``, take an interleave memory policy, so operand pages spread
    evenly across the run's NUMA nodes instead of piling onto one, so cores on other sockets don't
    read them remotely.  Only the fill threads get the policy: interleaving everything, as
    ``numactl --interleave=all`` does, also spreads the BLAS threads' private buffers, which slows
    fp32 GEMM markedly.
    """
    global _CPU_FILL_PLACEMENT
    nodes = numa_nodes_for_cpus(cpus, node_dir) if interleave else []
    if len(nodes) < 2:
        nodes = []
    elif not _interleave_works(nodes):
        log.warning(f"CPU operands: could not interleave across NUMA nodes {format_cpu_list(nodes)}; "
                    f"filling with the default (local) placement")
        nodes = []
    _CPU_FILL_PLACEMENT = (sorted(cpus), nodes)
    if nodes:
        log.info(f"CPU operands: interleaved across NUMA nodes {format_cpu_list(nodes)} "
                 f"(--no-cpu-interleave to disable)")
    return nodes


def _interleave_works(nodes: List[int]) -> bool:
    """Try the policy on a throwaway thread (a policy is per thread, so this changes nothing else)."""
    result = []

    def probe():
        try:
            _set_mempolicy_interleave(nodes)
            result.append(True)
        except OSError as e:
            logging.debug(f"set_mempolicy failed: {e}")

    t = threading.Thread(target=probe)
    t.start()
    t.join()
    return bool(result)


def get_available_memory_mb(device: torch.device) -> float:
    """Get available GPU memory in MB (portable across CUDA/ROCm/MPS)."""
    if device.type == "cuda":
        try:
            # Clear PyTorch cache first to get accurate reading
            torch.cuda.empty_cache()
            free_mem, total_mem = torch.cuda.mem_get_info(device.index)
            free_mb = free_mem / 1024**2
            total_mb = total_mem / 1024**2
            
            # Use whichever is smaller: configured ratio of total OR free memory
            # This handles cases where memory is already allocated
            conservative_total = total_mb * MEMORY_TOTAL_CAPACITY_RATIO
            return min(conservative_total, free_mb * MEMORY_FREE_USAGE_RATIO)
        except Exception:
            # Fallback: total memory with conservative margin
            try:
                total = torch.cuda.get_device_properties(device.index).total_memory / 1024**2
                return total * MEMORY_TOTAL_CAPACITY_RATIO
            except Exception:
                return MEMORY_DEFAULT_FALLBACK_MB
    elif device.type == "mps":
        # Apple Metal - no direct query, use conservative estimate
        return MEMORY_DEFAULT_MPS_MB
    else:
        return MEMORY_DEFAULT_CPU_MB


_STRESS_GEMM_BATCH = 64            # Smaller batch to reduce memory pressure
_STRESS_GEMM_SIDE_RANGE = (512, 16384)


def _square_gemm_stress_dims(usable_bytes: float, bytes_per_elem: int,
                             per_matrix_cap_bytes: Optional[float] = None) -> Tuple[int, int]:
    """``(batch, side)`` for a square batched GEMM that fits ``usable_bytes``.

    GEMM holds 2 inputs + 1 output = 3 matrices of ``B*side²`` elements; an
    optional per-matrix cap lets a caller bound the size below what memory
    would allow.
    """
    per_matrix_bytes = usable_bytes / 3
    if per_matrix_cap_bytes is not None:
        per_matrix_bytes = min(per_matrix_bytes, per_matrix_cap_bytes)
    batch = _STRESS_GEMM_BATCH
    side = int((per_matrix_bytes / bytes_per_elem / batch) ** 0.5)
    low, high = _STRESS_GEMM_SIDE_RANGE
    return batch, max(low, min(side, high))


def _melt_stress_dims(usable_bytes: float, bytes_per_elem: int) -> Tuple[int, int]:
    """Melt sizes like GEMM but never beyond ``MELT_MAX_WORKING_SET_MB`` of operands.

    The cool gap only needs to idle the SMs for ~100 ms of host→device traffic
    (4 GB at 25–50 GB/s already is), and the host mirrors the operand set; so
    the cap is deliberately independent of how much GPU memory is available.
    """
    operand_cap_bytes = MELT_MAX_WORKING_SET_MB * 1024**2
    return _square_gemm_stress_dims(usable_bytes, bytes_per_elem, per_matrix_cap_bytes=operand_cap_bytes / 2)


def _melt_host_footprint_bytes(batch: int, m: int, n: int, k: int, bytes_per_elem: int) -> int:
    """Host memory the h2d cool gap mirrors: one copy of A (B×M×K) and B (B×K×N)."""
    return batch * (m * k + k * n) * bytes_per_elem


def calculate_stress_params(benchmark: str, precision: str, available_mb: float, log, args=None) -> Dict[str, int]:
    """Calculate maximum stress test parameters that fit in memory.
    
    If args is provided, uses CLI-specified values where available (e.g., density).
    Only auto-calculates size parameters to fit memory.
    """
    bytes_per_elem = DTYPE_BYTES.get(precision, 4)
    
    # Use configured ratio of available memory for safety
    # (PyTorch overhead, workspace buffers, gradients, etc.)
    usable_mb = available_mb * MEMORY_STRESS_TEST_RATIO
    usable_bytes = usable_mb * 1024**2
    
    params = {}
    
    if benchmark == "gemm" and precision in LOW_PRECISION_GEMM_FORMATS:
        scaling = getattr(args, 'gemm_scaling', DEFAULT_GEMM_SCALING) if args else DEFAULT_GEMM_SCALING
        batch, side = _low_precision_gemm_stress_dims(usable_bytes, precision, scaling)
        params = {"m": side, "n": side, "k": side, "batch_count_gemm": batch}
        est_mb = low_precision_gemm_bytes(precision, scaling, batch, side, side, side) / 1024**2
        log.info(f"[Stress Test] GEMM ({gemm_dtype_label(precision, scaling)}): {batch}x{side}x{side}x{side} "
                 f"(est {est_mb:.0f}MB of {available_mb:.0f}MB available)")

    elif benchmark == "gemm":
        batch, side = _square_gemm_stress_dims(usable_bytes, bytes_per_elem)
        params = {"m": side, "n": side, "k": side, "batch_count_gemm": batch}
        est_mb = batch * 3 * side * side * bytes_per_elem / 1024**2
        log.info(f"[Stress Test] GEMM: {batch}x{side}x{side}x{side} (est {est_mb:.0f}MB of {available_mb:.0f}MB available)")

    elif benchmark == "melt":
        batch, side = _melt_stress_dims(usable_bytes, bytes_per_elem)
        params = {"melt_m": side, "melt_n": side, "melt_k": side, "melt_batch_count": batch}
        operand_mb = _melt_host_footprint_bytes(batch, side, side, side, bytes_per_elem) / 1024**2
        log.info(f"[Stress Test] Melt: {batch}x{side}x{side}x{side} (operands {operand_mb:.0f}MB, "
                 f"cap {MELT_MAX_WORKING_SET_MB}MB; host mirror ≈ {operand_mb:.0f}MB, pinned allocator may round up)")
    
    elif benchmark == "convolution":
        # Conv: input (B*Ci*H*W) + output (B*Co*H*W) + weights (Co*Ci*K*K)
        # Assume Co=4*Ci, optimize spatial size
        batch = 128
        ci, co, kernel = 64, 256, 3
        # Total ≈ B*Ci*H*W + B*Co*H*W + Co*Ci*K*K
        # ≈ B*H*W*(Ci+Co) dominant
        spatial_elems = usable_bytes / bytes_per_elem / (batch * (ci + co) + co * ci * kernel * kernel)
        side = int(spatial_elems ** 0.5)
        side = max(128, min(side, 4096))
        params = {"batch_count_convolution": batch, "in_channels": ci, 
                 "out_channels": co, "height": side, "width": side, "kernel_size": kernel}
        est_mb = (batch * ci * side * side + batch * co * side * side) * bytes_per_elem / 1024**2
        log.info(f"[Stress Test] Conv: {batch}x{ci}→{co}x{side}x{side} (est {est_mb:.0f}MB of {available_mb:.0f}MB available)")
    
    elif benchmark == "fft":
        # FFT: 1 input + 1 output (complex) = 2x memory
        batch = 64  # Smaller batch
        total_elems = usable_bytes / bytes_per_elem / 2  # Input + output
        cube_side = int((total_elems / batch) ** (1/3))
        cube_side = max(128, min(cube_side, 1024))
        params = {"batch_count_fft": batch, "nx": cube_side, "ny": cube_side, "nz": cube_side}
        est_mb = batch * 2 * cube_side**3 * bytes_per_elem / 1024**2
        log.info(f"[Stress Test] FFT: {batch}x{cube_side}³ (est {est_mb:.0f}MB of {available_mb:.0f}MB available)")
    
    elif benchmark == "einsum":
        # Einsum: 2 inputs (B*H*Q*D each), output (B*H*Q*Q)
        # Total ≈ 2*B*H*Q*D + B*H*Q*Q
        batch, heads = 64, 32  # Smaller batch
        d_model = 128  # Fixed
        # Solve for Q: 2*B*H*Q*D + B*H*Q*Q ≈ usable_bytes / bytes_per_elem
        # Dominated by B*H*Q*Q for large Q
        q_squared = usable_bytes / bytes_per_elem / (batch * heads) - 2 * d_model
        seq_len = int(q_squared ** 0.5)
        seq_len = max(128, min(seq_len, 8192))
        params = {"batch_count_einsum": batch, "heads": heads, "seq_len": seq_len, "d_model": d_model}
        est_mb = (2 * batch * heads * seq_len * d_model + batch * heads * seq_len * seq_len) * bytes_per_elem / 1024**2
        log.info(f"[Stress Test] Einsum: {batch}x{heads}x{seq_len}x{d_model} (est {est_mb:.0f}MB of {available_mb:.0f}MB available)")
    
    elif benchmark == "memory":
        # Memory: 1 vector (N elements) + index vector (int64 = 8 bytes)
        total_elems = usable_bytes / (bytes_per_elem + 8)  # Data + indices
        size = int(total_elems)
        size = max(1_000_000, min(size, 1_000_000_000))
        params = {"memory_size": size}
        est_mb = size * (bytes_per_elem + 8) / 1024**2
        log.info(f"[Stress Test] Memory: {size} elements (est {est_mb:.0f}MB of {available_mb:.0f}MB available)")
    
    elif benchmark == "heat":
        # Heat: 2 grids (N*N each for current and next)
        total_elems = usable_bytes / bytes_per_elem / 2
        grid_side = int(total_elems ** 0.5)
        grid_side = max(512, min(grid_side, 16384))
        params = {"heat_grid_size": grid_side}
        est_mb = 2 * grid_side * grid_side * bytes_per_elem / 1024**2
        log.info(f"[Stress Test] Heat: {grid_side}x{grid_side} grid (est {est_mb:.0f}MB of {available_mb:.0f}MB available)")
    
    elif benchmark == "schrodinger":
        # Schrödinger: 1D vector (N elements, complex128 = 16 bytes fixed)
        total_elems = usable_bytes / 16  # Force complex128
        size = int(total_elems)
        size = max(10_000, min(size, 100_000_000))
        params = {"schrodinger_grid_size": size}
        est_mb = size * 16 / 1024**2
        log.info(f"[Stress Test] Schrödinger: {size} grid (est {est_mb:.0f}MB of {available_mb:.0f}MB available)")
    
    elif benchmark == "atomic":
        # Atomic: 1 target array (N) + 1 index array (int64) + 1 source array (N_updates)
        # Memory is dominated by index array for large update counts
        # Use fixed target size, scale updates based on memory
        target_size = 1_000_000  # 1M elements fixed (small to maximize contention)
        # Index array is int64 (8 bytes), source array is dtype
        # Total = target_size*bytes + num_updates*8 + num_updates*bytes
        max_updates = usable_bytes / (8 + bytes_per_elem)  # Per update: index + value
        num_updates = int(max_updates)
        num_updates = max(1_000_000, min(num_updates, 100_000_000))  # 1M to 100M updates
        params = {"atomic_target_size": target_size, "atomic_num_updates": num_updates}
        est_mb = (target_size * bytes_per_elem + num_updates * (8 + bytes_per_elem)) / 1024**2
        log.info(f"[Stress Test] Atomic: {num_updates} updates to {target_size} target (est {est_mb:.0f}MB of {available_mb:.0f}MB available)")
    
    elif benchmark == "sparse":
        # Sparse MM: sparse (M*K, nnz elements) * dense (K*N) = output (M*N)
        # Memory = nnz*bytes + nnz*2*int64 (COO indices) + K*N*bytes (dense B) + M*N*bytes (output C)
        # For density d: nnz = M*K*d
        # Use CLI-provided density if available, otherwise default to 10%
        density = getattr(args, 'sparse_density', 0.10) if args else 0.10
        # Optimize for square matrices with given density
        # Total for M=N=K=side: side^2*d*(bytes+16) + side^2*bytes (B) + side^2*bytes (C)
        #                     = side^2 * (d*(bytes+16) + 2*bytes)
        # PyTorch sparse ops need extra workspace, apply additional safety margin
        conservative_bytes = usable_bytes * MEMORY_SPARSE_OPS_RATIO
        side_sq = conservative_bytes / (density * (bytes_per_elem + 16) + 2 * bytes_per_elem)
        side = int(side_sq ** 0.5)
        side = max(1024, min(side, 8192))  # Cap at 8192 to avoid extreme memory usage
        nnz = int(side * side * density)
        params = {"sparse_m": side, "sparse_n": side, "sparse_k": side, "sparse_density": density}
        est_mb = (nnz * (bytes_per_elem + 16) + 2 * side * side * bytes_per_elem) / 1024**2
        log.info(f"[Stress Test] Sparse MM: {side}x{side} @ {density*100:.1f}% density (~{nnz} nnz, est {est_mb:.0f}MB of {available_mb:.0f}MB available)")
    
    return params


_STRESS_PRECISION_ATTRS = {
    "gemm": "precision_gemm",
    "convolution": "precision_convolution",
    "fft": "precision_fft",
    "einsum": "precision_einsum",
    "memory": "precision_memory",
    "heat": "precision_heat",
    "schrodinger": "precision_schrodinger",
    "atomic": "precision_atomic",
    "sparse": "precision_sparse",
    "melt": "precision_melt",
}


def apply_stress_params(args, bench_key, available_mb, log):
    """Size one benchmark to fill available memory and write the sizes onto args.

    ``bench_key`` is a calculate_stress_params key (gemm, convolution, fft, einsum,
    memory, heat, schrodinger, atomic, sparse). Every key calculate_stress_params
    returns is the matching args attribute name, so the result is applied as-is.
    """
    precision = getattr(args, _STRESS_PRECISION_ATTRS[bench_key])
    params = calculate_stress_params(bench_key, precision, available_mb, log, args)
    for attr_name, value in params.items():
        setattr(args, attr_name, value)


# ───────────────────────────────────────────────────────────────────────
# 4c. ITERATION CONTROL HELPERS ────────────────────────────────────────
def should_continue_iterations(args, iteration: int, vals: List[float], start_time: float) -> bool:
    """
    Determine if benchmark should continue based on duration or iteration limits.
    
    Returns: True if should continue, False if stopping criteria met
    """
    # Check minimum iterations first
    if iteration < args.min_iterations:
        return True
    
    # Check maximum iterations
    if args.max_iterations and iteration >= args.max_iterations:
        logging.debug(f"Stopping: reached max_iterations ({args.max_iterations})")
        return False
    
    # Check duration limit
    if args.duration:
        elapsed = time.perf_counter() - start_time
        if elapsed >= args.duration:
            logging.debug(f"Stopping: duration {elapsed:.1f}s >= {args.duration}s")
            return False
    
    # Default: continue
    return True


# ───────────────────────────────────────────────────────────────────────
# 5.  BENCHMARKS  ───────────────────────────────────────────────────────
def batched_gemm_test(a, dev, log, tel, tel_thread, prn):
    if a.precision_gemm in LOW_PRECISION_GEMM_FORMATS:
        return low_precision_gemm_test(a, dev, log, tel, tel_thread, prn)
    gpu_id = tel_thread.get_latest().get('device_id', '?')
    try:
        dtype = getattr(torch, a.precision_gemm)
        dtype_str = str(dtype).split(".")[-1]
        if a.batched_gemm_TF32_mode and dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            dtype = torch.float32
            dtype_str = "TF32"

        B, M, N, K = a.batch_count_gemm, a.m, a.n, a.k
        dev_lbl = device_label(dev, gpu_id)
        log.info(f"[{dev_lbl} GEMM] Allocating tensors ({B}x{M}x{K} + {B}x{K}x{N})...")
        A, Bm = (
            random_operand((B, M, K), dtype, dev),
            random_operand((B, K, N), dtype, dev),
        )
        flops = 2 * B * M * N * K * (4 if dtype.is_complex else 1)

        log.info(f"[{dev_lbl} GEMM] Warmup ({a.warmup} iterations)...")
        for _ in range(a.warmup):
            torch.matmul(A, Bm)
        log.info(f"[{dev_lbl} GEMM] Starting timed iterations...")

        tel_thread.set_active(True)  # Fast sampling during benchmark
        vals = []
        start_time = time.perf_counter()
        i = 0
        max_iters = a.max_iterations if a.max_iterations else a.inner_loop_batched_gemm
        while i < max_iters and should_continue_iterations(a, i, vals, start_time):
            tel_thread.mark_iteration_start(i)
            with Timer(dev) as t:
                torch.matmul(A, Bm)  # PURE GPU work - zero interrupts!
            tel_thread.mark_iteration_end(i)
            val = gflops(flops, t.elapsed)
            vals.append(val)
            if a.verbose:
                tel_data = tel_thread.get_iteration_telemetry(i)
                prn.emit(i, "gemm", dtype_str, "gflops", val, tel_data)
            elif a.duration and (i + 1) % 10 == 0:
                elapsed = time.perf_counter() - start_time
                log.info(f"[{dev_lbl} Batched GEMM] Progress: {i+1} iterations, {elapsed:.1f}s elapsed")
            elif not a.duration and (i + 1) % max(1, a.inner_loop_batched_gemm // 4) == 0:
                log.info(f"[{dev_lbl} Batched GEMM] Progress: {i+1}/{a.inner_loop_batched_gemm} iterations")
            i += 1
        tel_thread.set_active(False)  # Back to slow sampling
        
        # Check for thermal warnings
        if hasattr(tel, 'check_thermal_warnings'):
            tel.check_thermal_warnings(log, a.temp_warn_C, a.temp_critical_C, a.power_warn_pct)
        params = {
            'dtype': dtype_str,
            'batch': B,
            'm': M,
            'n': N,
            'k': K,
            'tf32': a.batched_gemm_TF32_mode if dev.type == "cuda" else False
        }
        baselines = getattr(a, '_hardware_baselines', None)
        return _log_summary("Batched GEMM", vals, "GFLOP/s", log, tel, dev, params, baselines, verbose=a.verbose, skip_telemetry=a.skip_telemetry_first_n, tel_thread=tel_thread, runtime_s=time.perf_counter() - start_time)
    except Exception as e:
        dev_label_str = device_label(dev, gpu_id)
        log.error(f"[{dev_label_str} Batched GEMM] Failed: {e}")
        import traceback
        log.error(f"[{dev_label_str} Batched GEMM] Traceback: {traceback.format_exc()}")
        return None


# ───────────────────────────────────────────────────────────────────────
# 5′. LOW-PRECISION GEMM (FP8 / MX / NVFP4 / INT8)  ─────────────────────
# These formats run on their own path, not batched_gemm_test's torch.matmul. PyTorch's
# low-precision matmuls take one matrix pair at a time, so a batch is a loop.

# Every GPU in a run generates the same random inputs from this seed, so their results
# can be compared exactly: a GPU whose answer differs from its peers is faulty.
# 1939 is the year HP was founded.
DEFAULT_GEMM_SEED = 1939
GEMM_SEED_LIMIT = 2**64                # seeds must be below this (PyTorch's limit)

# Size of the small multiply run at startup to check that a format works on this GPU.
LOW_PRECISION_PROBE_SIDE = 128

# How close each result must be to the same multiply done in FP32. Two allowances add up:
#  - one bfloat16 rounding step of the value, because the GPU stores results in bfloat16;
#  - a small share of the size of the summed terms, for rounding while adding up K products.
#    It is full up to K = 512 and shrinks for larger K, because rounding errors partly
#    cancel out over long sums.
# On the NVIDIA GPUs measured, the largest error used less than a quarter of the allowance;
# the AMD GPUs tested also stayed within it.
REFERENCE_RTOL = 2.0 ** -7
REFERENCE_ATOL_FACTOR = 2.0 ** -11
REFERENCE_ATOL_FULL_K = 512

# --stress-test makes every matrix side a multiple of this, which every format accepts.
LOW_PRECISION_STRESS_ALIGNMENT = 128

# Below this much work per multiply, launch overhead dominates the timing; the log says so.
LAUNCH_BOUND_FLOPS = 1e10

# INT8 inputs are small integers, so the exact answer can be computed for comparison.
# The check runs in chunks of this many rows to limit memory.
INT8_OPERAND_RANGE = (-8, 8)
INT8_REFERENCE_CHUNK_ROWS = 1024

_FP8_FORMATS = tuple(name for name, fmt in LOW_PRECISION_GEMM_FORMATS.items() if fmt.scaling_is_chosen)
# Element types of the A and B inputs for each format. PyTorch has no kernel that multiplies
# e5m2 by e5m2, so float8_e5m2 runs with B in e4m3.
_ELEMENT_DTYPE_NAMES = {
    "float8_e4m3fn": ("float8_e4m3fn", "float8_e4m3fn"),
    "float8_e5m2": ("float8_e5m2", "float8_e4m3fn"),
    "mxfp8": ("float8_e4m3fn", "float8_e4m3fn"),
    "mxfp4": ("float4_e2m1fn_x2", "float4_e2m1fn_x2"),
    "nvfp4": ("float4_e2m1fn_x2", "float4_e2m1fn_x2"),
    "int8": ("int8", "int8"),
}
# Some AMD GPUs use "fnuz" FP8 types (no negative zero, a different NaN) instead of the standard ones.
_FNUZ_DTYPE_NAMES = {"float8_e4m3fn": "float8_e4m3fnuz", "float8_e5m2": "float8_e5m2fnuz"}
# Type of each format's block scales: MX stores a power of two, NVFP4 an FP8 e4m3 number.
_BLOCK_SCALE_DTYPE_NAMES = {"mxfp8": "float8_e8m0fnu", "mxfp4": "float8_e8m0fnu", "nvfp4": "float8_e4m3fn"}
# How each scaling mode scales A and B. The two match, except in BlockWise128x128, where A has one
# scale per 1x128 strip and B one per 128x128 tile.
_SCALING_RECIPES = {
    "TensorWise": ("TensorWise", "TensorWise"),
    "RowWise": ("RowWise", "RowWise"),
    "BlockWise1x128": ("BlockWise1x128", "BlockWise1x128"),
    "BlockWise128x128": ("BlockWise1x128", "BlockWise128x128"),
    "BlockWise1x32": ("BlockWise1x32", "BlockWise1x32"),
    "BlockWise1x16": ("BlockWise1x16", "BlockWise1x16"),
}
_SWIZZLED_SCALINGS = frozenset({"BlockWise1x32", "BlockWise1x16"})   # modes whose scales CUDA wants swizzled


def _block_scales_swizzled() -> bool:
    """True on CUDA, which wants MX and NVFP4 block scales in a tiled ("swizzled") layout; ROCm wants plain row order."""
    return not torch.version.hip
_SCALE_ELEMENT_BYTES = {"TensorWise": 4, "RowWise": 4, "BlockWise1x128": 4, "BlockWise128x128": 4,
                        "BlockWise1x32": 1, "BlockWise1x16": 1}
# Scaling modes the older torch._scaled_mm supports, per format. It is the fallback for
# PyTorch builds without torch.nn.functional.scaled_mm.
_LEGACY_SCALED_MM_SCALINGS = {"float8_e4m3fn": {"TensorWise", "RowWise"}, "float8_e5m2": {"TensorWise", "RowWise"},
                              "mxfp8": {"BlockWise1x32"}, "nvfp4": {"BlockWise1x16"}}


def gemm_scaling_mode(precision: str, requested: str) -> Optional[str]:
    """Return the scaling mode a format runs with: the requested one for FP8, the format's fixed one
    for MX and NVFP4, and None for INT8 and the standard precisions."""
    fmt = LOW_PRECISION_GEMM_FORMATS.get(precision)
    if fmt is None:
        return None
    return requested if fmt.scaling_is_chosen else fmt.fixed_scaling


def gemm_dtype_label(precision: str, scaling: str = DEFAULT_GEMM_SCALING) -> str:
    """Return the dtype label for logs and results: "float8_e4m3fn/RowWise" for FP8, where the scaling
    mode changes the kernel, and the precision name alone otherwise."""
    fmt = LOW_PRECISION_GEMM_FORMATS.get(precision)
    return f"{precision}/{scaling}" if fmt and fmt.scaling_is_chosen else precision


def gemm_option_problem(precision: str, scaling: str, tf32: bool) -> Optional[str]:
    """Explain why this GEMM precision, scaling and TF32 setting do not go together, or return None.

    Used for both command-line options and YAML config entries.
    """
    if precision not in GEMM_PRECISION_CHOICES:
        return f"unknown GEMM precision '{precision}' (choose from {', '.join(GEMM_PRECISION_CHOICES)})"
    if scaling not in GEMM_SCALING_CHOICES:
        return f"unknown GEMM scaling '{scaling}' (choose from {', '.join(GEMM_SCALING_CHOICES)})"
    fmt = LOW_PRECISION_GEMM_FORMATS.get(precision)
    if scaling != DEFAULT_GEMM_SCALING and not (fmt and fmt.scaling_is_chosen):
        own = f"always uses {fmt.fixed_scaling}" if fmt and fmt.fixed_scaling else "is not scaled"
        return f"GEMM scaling {scaling} applies only to {' and '.join(_FP8_FORMATS)}; {precision} {own}"
    if tf32 and fmt:
        return f"TF32 mode applies to float32 GEMMs only and cannot be combined with {precision}"
    return None


def gemm_seed_problem(seed) -> Optional[str]:
    """Explain why seed is not a valid GEMM seed, or return None. Used for both the command line and YAML."""
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < GEMM_SEED_LIMIT:
        return f"GEMM seed must be an integer from 0 to 2**64 - 1, got {seed!r}"
    return None


class _ShapeRule(NamedTuple):
    """A size rule for one GEMM dimension: at least ``minimum``, and a multiple of ``multiple``."""
    dim: str
    multiple: int = 1
    minimum: int = 1

    def violated_by(self, value: int) -> bool:
        return value < self.minimum or value % self.multiple != 0

    def describe(self) -> str:
        parts = []
        if self.minimum > 1:
            parts.append(f"{self.dim} > {self.minimum - 1}")
        if self.multiple > 1:
            parts.append(f"{self.dim} a multiple of {self.multiple}")
        return " and ".join(parts) or f"{self.dim} >= 1"


def _low_precision_shape_rules(precision: str, scaling: Optional[str]) -> List[_ShapeRule]:
    """The size rules M, K and N must meet for this format and scaling mode."""
    if precision == "int8":                                    # what torch._int_mm accepts
        return [_ShapeRule("M", minimum=17), _ShapeRule("K", 8), _ShapeRule("N", 8)]
    fmt = LOW_PRECISION_GEMM_FORMATS[precision]
    k_multiple = 32 if fmt.element_bytes < 1 else 16           # FP4 packs 2 values per byte; rows must still be a multiple of 16 bytes
    k_multiple = max(k_multiple, fmt.scale_block or 1)
    n_multiple = 16
    if scaling in ("BlockWise1x128", "BlockWise128x128"):
        k_multiple = 128
    if scaling == "BlockWise128x128":
        n_multiple = 128
    return [_ShapeRule("M"), _ShapeRule("K", k_multiple), _ShapeRule("N", n_multiple)]


def low_precision_shape_problem(precision: str, scaling: str, m: int, n: int, k: int) -> Optional[str]:
    """Explain why an M x N x K GEMM cannot run in this format, or return None (always None for standard precisions)."""
    if precision not in LOW_PRECISION_GEMM_FORMATS:
        return None
    dims = {"M": m, "N": n, "K": k}
    for rule in _low_precision_shape_rules(precision, gemm_scaling_mode(precision, scaling)):
        if rule.violated_by(dims[rule.dim]):
            return (f"{gemm_dtype_label(precision, scaling)} needs {rule.describe()} "
                    f"(got {rule.dim}={dims[rule.dim]})")
    return None


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _round_up(a: int, b: int) -> int:
    return _ceil_div(a, b) * b


def _scale_elements(scaling: Optional[str], m: int, n: int, k: int, block: Optional[int]) -> int:
    """Count the scale values of one GEMM (A and B together), including any padding PyTorch requires."""
    if scaling is None:
        return 0
    if scaling == "TensorWise":
        return 2
    if scaling == "RowWise":
        return m + n
    k_blocks_128 = _ceil_div(k, 128)
    if scaling == "BlockWise1x128":
        return (m + n) * k_blocks_128
    if scaling == "BlockWise128x128":
        return m * k_blocks_128 + _round_up(k_blocks_128, 4) * _ceil_div(n, 128)
    if not _block_scales_swizzled():               # ROCm: plain row order, no padding
        return (m + n) * _ceil_div(k, block)
    k_blocks = _round_up(_ceil_div(k, block), 4)   # CUDA pads rows to a multiple of 128 and scale columns to a multiple of 4
    return (_round_up(m, 128) + _round_up(n, 128)) * k_blocks


def low_precision_gemm_bytes(precision: str, scaling: str, batch: int, m: int, n: int, k: int) -> float:
    """Estimate the bytes one timed iteration touches: inputs, scales and output of every GEMM in the batch."""
    fmt = LOW_PRECISION_GEMM_FORMATS[precision]
    mode = gemm_scaling_mode(precision, scaling)
    operands = (m * k + k * n) * fmt.element_bytes
    scales = _scale_elements(mode, m, n, k, fmt.scale_block) * _SCALE_ELEMENT_BYTES.get(mode, 0)
    return batch * (operands + scales + m * n * fmt.output_bytes)


def _launch_bound_note(m: int, n: int, k: int) -> Optional[str]:
    """A note for the log when each GEMM is too small for a meaningful measurement, else None."""
    operations = 2 * m * n * k
    if operations >= LAUNCH_BOUND_FLOPS:
        return None
    return (f"each GEMM is only {operations / 1e9:.2f} G operations, so results may be launch-bound; "
            f"use larger --m/--n/--k (e.g. 8192) for a compute-bound measurement")


def _low_precision_gemm_stress_dims(usable_bytes: float, precision: str, scaling: str) -> Tuple[int, int]:
    """Pick (batch, side) for --stress-test: a square GEMM, side a multiple of LOW_PRECISION_STRESS_ALIGNMENT,
    as large as fits in usable_bytes with its inputs, scales and output."""
    fmt = LOW_PRECISION_GEMM_FORMATS[precision]
    batch = _STRESS_GEMM_BATCH
    low, high = _STRESS_GEMM_SIDE_RANGE
    side = int((usable_bytes / (batch * (2 * fmt.element_bytes + fmt.output_bytes))) ** 0.5)
    side = max(low, min(side, high))
    side -= side % LOW_PRECISION_STRESS_ALIGNMENT
    while side > low and low_precision_gemm_bytes(precision, scaling, batch, side, side, side) > usable_bytes:
        side -= LOW_PRECISION_STRESS_ALIGNMENT
    return batch, side


# ── correctness ────────────────────────────────────────────────────────
def _correctness_verdict(repeatable: bool, reference: str, bad_values: Optional[int]) -> List[str]:
    """List why one low-precision GEMM failed its checks; an empty list means it passed."""
    failures = []
    if not repeatable:
        failures.append("Result changed during run")
    if reference == "fp32" and bad_values != 0:
        failures.append("Wrong result vs FP32 reference")
    if reference == "exact" and bad_values != 0:
        failures.append("Wrong result vs exact integer reference")
    return failures


def _tensor_checksum(tensor: torch.Tensor) -> str:
    """Return a short fingerprint of the tensor's exact bytes: the first 16 hex digits of their SHA-256 hash.

    Two results with the same checksum are, in practice, bit-for-bit identical.
    """
    host = tensor.detach().contiguous().cpu()
    view = (ctypes.c_char * (host.numel() * host.element_size())).from_address(host.data_ptr())
    return hashlib.sha256(view).hexdigest()[:16]


def _bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True if both tensors hold exactly the same bits. Unlike ==, this treats a repeated NaN as unchanged."""
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _relative_frobenius_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    diff = torch.linalg.norm(actual.to(expected.dtype) - expected)
    scale = torch.linalg.norm(expected)
    return float(diff / scale) if scale > 0 else float(diff)


@contextlib.contextmanager
def _highest_matmul_precision():
    """Force full FP32 matmuls inside the with-block; TF32 would make the reference itself less precise."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def _free_device_memory_bytes(dev: torch.device) -> Optional[int]:
    if dev.type != "cuda":
        return None
    try:
        return torch.cuda.mem_get_info(dev)[0]
    except RuntimeError:
        return None


def _memory_shortfall(dev: torch.device, needed_bytes: int) -> Optional[str]:
    free = _free_device_memory_bytes(dev)
    if free is None or needed_bytes <= free * MEMORY_FREE_USAGE_RATIO:
        return None
    return f"needs {needed_bytes / 1024**2:.0f} MiB, {free / 1024**2:.0f} MiB free"


# ── operands ───────────────────────────────────────────────────────────
class _GemmShape(NamedTuple):
    batch: int
    m: int
    n: int
    k: int


class _GemmOperands(NamedTuple):
    a: List[torch.Tensor]                    # one per batch element: M x K, row-major (FP4: two values per byte)
    b: List[torch.Tensor]                    # one per batch element: K x N, column-major (FP4: two values per byte)
    scale_a: List[Optional[torch.Tensor]]    # scales passed to the kernel; None for INT8
    scale_b: List[Optional[torch.Tensor]]
    decode_scales: Optional[Tuple[torch.Tensor, torch.Tensor]]   # turn element 0 back into real values; None for INT8

    def dequantized(self) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Return batch element 0's A and B as float32 values, decoded as the kernel decodes them; None for INT8."""
        if self.decode_scales is None:
            return None
        scale_a, scale_b = self.decode_scales
        return _to_float32(self.a[0], packed_dim=1) * scale_a, _to_float32(self.b[0], packed_dim=0) * scale_b


# Value of each of the 16 FP4 (E2M1) codes. The top bit is the sign; every code is a finite number.
_FP4_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _to_float32(t: torch.Tensor, packed_dim: int) -> torch.Tensor:
    """Convert t to float32.

    PyTorch cannot convert packed FP4 itself. Each byte is split into its two 4-bit codes, each
    code is looked up in _FP4_E2M1_VALUES, and the two values are placed side by side along
    packed_dim (the K dimension)."""
    if t.dtype != getattr(torch, "float4_e2m1fn_x2", None):
        return t.float()
    codes = t.view(torch.uint8)
    table = torch.tensor(_FP4_E2M1_VALUES, dtype=torch.float32, device=t.device)
    # It does not matter which half of the byte holds the first value: A and B are packed the same
    # way, so either order multiplies the same pairs and gives the same sums.
    pair = torch.stack((table[(codes & 0xF).int()], table[(codes >> 4).int()]), dim=packed_dim + 1)
    shape = list(t.shape)
    shape[packed_dim] *= 2
    return pair.reshape(shape)


def _build_low_precision_operands(precision: str, scaling: Optional[str], dtypes, shape: _GemmShape,
                                  dev: torch.device, seed: int = DEFAULT_GEMM_SEED) -> _GemmOperands:
    """Generate the inputs and scales from seed, so every GPU builds identical inputs.

    scaling is the mode the format actually runs with (from gemm_scaling_mode).
    """
    generator = torch.Generator(device=dev).manual_seed(seed)
    if precision == "int8":
        return _int8_operands(shape, dev, generator)
    if precision in _FP8_FORMATS:
        return _fp8_operands(scaling, dtypes, shape, dev, generator)
    return _block_scaled_operands(precision, dtypes, shape, dev, generator)


def _randn(rows: int, cols: int, dev: torch.device, generator) -> torch.Tensor:
    return torch.randn((rows, cols), generator=generator, device=dev, dtype=torch.float32)


def _fp8_quantize(x: torch.Tensor, rowwise: bool, dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    """Scale x to fill the FP8 type's range and convert it.

    Returns the FP8 tensor and the float32 scale that turns it back into real values:
    one per row for RowWise, otherwise one for the whole tensor.
    """
    fmax = torch.finfo(dtype).max
    amax = x.abs().amax(dim=1, keepdim=True) if rowwise else x.abs().amax()
    scale = (amax / fmax).clamp(min=torch.finfo(torch.float32).tiny)
    return (x / scale).clamp(-fmax, fmax).to(dtype), scale


def _blockwise_scale(recipe: str, rows: int, k: int, value: torch.Tensor) -> torch.Tensor:
    """Fill a scale tensor of the shape and layout scaled_mm expects for this block mode with one value.

    Every block gets the same scale, so the exact block layout cannot change the result.
    """
    k_blocks = _ceil_div(k, 128)
    if recipe == "BlockWise1x128":
        return value.expand(k_blocks, rows).contiguous().t()
    return value.expand(_ceil_div(rows, 128), _round_up(k_blocks, 4)).contiguous().t()   # BlockWise128x128


def _fp8_kernel_scale(recipe: str, decode: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """The scale in the form the kernel takes: as is for TensorWise and RowWise, spread over blocks otherwise."""
    if recipe in ("TensorWise", "RowWise"):
        return decode
    return _blockwise_scale(recipe, rows, k, decode)


def _fp8_operands(scaling: str, dtypes, shape: _GemmShape, dev: torch.device, generator) -> _GemmOperands:
    dtype_a, dtype_b = dtypes
    recipe_a, recipe_b = _SCALING_RECIPES[scaling]
    rowwise = scaling == "RowWise"
    a = torch.empty((shape.batch, shape.m, shape.k), dtype=dtype_a, device=dev)
    b_t = torch.empty((shape.batch, shape.n, shape.k), dtype=dtype_b, device=dev)   # B is built transposed, N x K
    scales_a, scales_b, decode_scales = [], [], None
    for i in range(shape.batch):   # one batch element at a time, to limit temporary float32 memory
        a[i], decode_a = _fp8_quantize(_randn(shape.m, shape.k, dev, generator), rowwise, dtype_a)
        b_t[i], decode_b_rows = _fp8_quantize(_randn(shape.n, shape.k, dev, generator), rowwise, dtype_b)
        decode_b = decode_b_rows.t()   # one scale per column of B
        scales_a.append(_fp8_kernel_scale(recipe_a, decode_a, shape.m, shape.k))
        scales_b.append(_fp8_kernel_scale(recipe_b, decode_b, shape.n, shape.k))
        if i == 0:
            decode_scales = (decode_a, decode_b)
    return _GemmOperands(list(a), [t.t() for t in b_t], scales_a, scales_b, decode_scales)


def _random_fp4(shape: Tuple[int, int, int], dev: torch.device, generator) -> torch.Tensor:
    """Random packed FP4 data: random bytes, each holding two values. Any byte is valid, since all 16 FP4 codes are finite."""
    raw = torch.randint(0, 256, shape, dtype=torch.uint8, generator=generator, device=dev)
    return raw.view(torch.float4_e2m1fn_x2)


def _random_fp8(shape: Tuple[int, int, int], dtype, dev: torch.device, generator) -> torch.Tensor:
    out = torch.empty(shape, dtype=dtype, device=dev)
    for i in range(shape[0]):
        out[i] = _randn(shape[1], shape[2], dev, generator).to(dtype)
    return out


def _unit_scales(dtype_name: str, count: int, dev: torch.device) -> torch.Tensor:
    """Return count scale values of 1.0. With every scale equal, the swizzled layout cannot change the result."""
    if dtype_name == "float8_e8m0fnu":   # in this type, the byte 127 means 1.0
        return torch.full((count,), 127, dtype=torch.uint8, device=dev).view(torch.float8_e8m0fnu)
    return torch.ones(count, device=dev).to(getattr(torch, dtype_name))


def _block_scaled_operands(precision: str, dtypes, shape: _GemmShape, dev: torch.device,
                           generator) -> _GemmOperands:
    fmt = LOW_PRECISION_GEMM_FORMATS[precision]
    if fmt.element_bytes < 1:
        a = _random_fp4((shape.batch, shape.m, shape.k // 2), dev, generator)
        b_t = _random_fp4((shape.batch, shape.n, shape.k // 2), dev, generator)
    else:
        a = _random_fp8((shape.batch, shape.m, shape.k), dtypes[0], dev, generator)
        b_t = _random_fp8((shape.batch, shape.n, shape.k), dtypes[1], dev, generator)
    k_blocks = _ceil_div(shape.k, fmt.scale_block)
    rows_a, rows_b = shape.m, shape.n
    if _block_scales_swizzled():                 # CUDA pads rows to a multiple of 128 and scale columns to a multiple of 4
        k_blocks, rows_a, rows_b = _round_up(k_blocks, 4), _round_up(rows_a, 128), _round_up(rows_b, 128)
    scale_dtype = _BLOCK_SCALE_DTYPE_NAMES[precision]
    scale_a = _unit_scales(scale_dtype, rows_a * k_blocks, dev)
    scale_b = _unit_scales(scale_dtype, rows_b * k_blocks, dev)
    one = torch.ones((), device=dev)
    decode_scales = (one, one) if fmt.fp32_reference else None
    return _GemmOperands(list(a), [t.t() for t in b_t], [scale_a] * shape.batch, [scale_b] * shape.batch,
                         decode_scales)


def _int8_operands(shape: _GemmShape, dev: torch.device, generator) -> _GemmOperands:
    low, high = INT8_OPERAND_RANGE
    a = torch.randint(low, high, (shape.batch, shape.m, shape.k), dtype=torch.int8, generator=generator, device=dev)
    # B is stored column-major, as for FP8. With a row-major B, torch._int_mm uses a much slower kernel.
    b_t = torch.randint(low, high, (shape.batch, shape.n, shape.k), dtype=torch.int8, generator=generator, device=dev)
    no_scales = [None] * shape.batch
    return _GemmOperands(list(a), [t.t() for t in b_t], no_scales, no_scales, None)


# ── choosing a kernel, and checking that it runs ───────────────────────
class LowPrecisionGemmUnsupported(Exception):
    """Raised when this GPU or PyTorch build cannot run the requested format; the message says why."""


class _GemmKernel(NamedTuple):
    """A PyTorch function that multiplies one low-precision A by B with their scales, and its name for logs."""
    api: str
    run: Callable

    def __call__(self, a, b, scale_a, scale_b) -> torch.Tensor:
        return self.run(a, b, scale_a, scale_b)


class _LowPrecisionBackend(NamedTuple):
    """The kernel and input element types that worked on this GPU."""
    kernel: _GemmKernel
    element_dtypes: Tuple[Any, Any]


def _scaled_mm_enums():
    """Return the ScalingType and SwizzleType enums of torch.nn.functional.scaled_mm, or None if this build lacks them."""
    functional = torch.nn.functional
    scaling_type = getattr(functional, "ScalingType", None) or getattr(functional, "_ScalingType", None)
    swizzle_type = getattr(functional, "SwizzleType", None) or getattr(functional, "_SwizzleType", None)
    if not hasattr(functional, "scaled_mm") or scaling_type is None or swizzle_type is None:
        return None
    return scaling_type, swizzle_type


def _public_scaled_mm_kernel(scaling: str) -> Optional[_GemmKernel]:
    """torch.nn.functional.scaled_mm set up for this scaling mode, or None if this build cannot do it."""
    enums = _scaled_mm_enums()
    if enums is None:
        return None
    scaling_type, swizzle_type = enums
    recipe_a, recipe_b = (getattr(scaling_type, name, None) for name in _SCALING_RECIPES[scaling])
    swizzled = scaling in _SWIZZLED_SCALINGS and _block_scales_swizzled()
    swizzle = getattr(swizzle_type, "SWIZZLE_32_4_4" if swizzled else "NO_SWIZZLE", None)
    if recipe_a is None or recipe_b is None or swizzle is None:
        return None
    scaled_mm = torch.nn.functional.scaled_mm

    def run(a, b, scale_a, scale_b):
        return scaled_mm(a, b, scale_a, recipe_a, scale_b, recipe_b, swizzle_a=swizzle, swizzle_b=swizzle,
                         output_dtype=torch.bfloat16)
    return _GemmKernel("torch.nn.functional.scaled_mm", run)


def _legacy_scaled_mm_kernel(precision: str, scaling: str) -> Optional[_GemmKernel]:
    """The older torch._scaled_mm, or None if it is missing or does not support this format and scaling."""
    if scaling not in _LEGACY_SCALED_MM_SCALINGS.get(precision, ()) or not hasattr(torch, "_scaled_mm"):
        return None

    def run(a, b, scale_a, scale_b):
        return torch._scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.bfloat16)
    return _GemmKernel("torch._scaled_mm", run)


def _int8_kernel() -> Optional[_GemmKernel]:
    if not hasattr(torch, "_int_mm"):
        return None
    return _GemmKernel("torch._int_mm", lambda a, b, scale_a, scale_b: torch._int_mm(a, b))


def _kernel_candidates(precision: str, scaling: Optional[str]) -> List[_GemmKernel]:
    """List the kernels to try, best first: torch.nn.functional.scaled_mm, then the older torch._scaled_mm
    (torch._int_mm only, for INT8)."""
    if precision == "int8":
        candidates = [_int8_kernel()]
    else:
        candidates = [_public_scaled_mm_kernel(scaling), _legacy_scaled_mm_kernel(precision, scaling)]
    return [kernel for kernel in candidates if kernel is not None]


def _element_dtype_candidates(precision: str) -> List[Tuple[Any, Any]]:
    """List the (A, B) element types to try. On ROCm, FP8 formats also try the fnuz types some AMD GPUs use."""
    names = [_ELEMENT_DTYPE_NAMES[precision]]
    if torch.version.hip and precision in _FP8_FORMATS:
        names.append(tuple(_FNUZ_DTYPE_NAMES[name] for name in names[0]))
    pairs = [tuple(getattr(torch, name, None) for name in pair) for pair in names]
    return [pair for pair in pairs if None not in pair]


def _one_line(error: Exception, limit: int = 200) -> str:
    text = " ".join(str(error).split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


# Errors that mean a kernel cannot run this format here.
_PROBE_ERRORS = (RuntimeError, NotImplementedError, TypeError, ValueError, AttributeError)
_OUT_OF_MEMORY = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)   # a RuntimeError, so caught first


def _probe_low_precision_backend(dev: torch.device, precision: str, scaling: str) -> _LowPrecisionBackend:
    """Find a kernel and element types that work on this GPU by running a small test GEMM with each.

    Returns the first combination that works. If none does, raises LowPrecisionGemmUnsupported
    with every error.
    """
    label = gemm_dtype_label(precision, scaling)
    mode = gemm_scaling_mode(precision, scaling)
    kernels = _kernel_candidates(precision, mode)
    if not kernels:
        raise LowPrecisionGemmUnsupported(f"this PyTorch build has no API for {label}")
    dtype_pairs = _element_dtype_candidates(precision)
    if not dtype_pairs:
        raise LowPrecisionGemmUnsupported(
            f"this PyTorch build has no {' / '.join(sorted(set(_ELEMENT_DTYPE_NAMES[precision])))} dtype")
    side = LOW_PRECISION_PROBE_SIDE
    errors = []
    for dtypes in dtype_pairs:
        for kernel in kernels:
            try:
                ops = _build_low_precision_operands(precision, mode, dtypes, _GemmShape(1, side, side, side), dev)
                kernel(ops.a[0], ops.b[0], ops.scale_a[0], ops.scale_b[0])
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                return _LowPrecisionBackend(kernel, dtypes)
            except _OUT_OF_MEMORY:
                raise                       # out of memory is a real failure, not a sign the format is unsupported
            except _PROBE_ERRORS as e:
                errors.append(f"{kernel.api}: {_one_line(e)}")
    _raise_if_device_faulty(dev)
    raise LowPrecisionGemmUnsupported(f"{label} is not supported on this device ({'; '.join(errors)})")


def _raise_if_device_faulty(dev: torch.device) -> None:
    """Run a plain bfloat16 matmul, which raises if the GPU itself is not working.

    Called after every kernel failed. Those failures mean "unsupported" only if this simple multiply still works.
    """
    side = LOW_PRECISION_PROBE_SIDE
    x = torch.ones((side, side), device=dev, dtype=torch.bfloat16)
    x @ x
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


# Result of the support check per (device, format, scaling mode): the working backend, or the
# reason the format is unsupported.
_LOW_PRECISION_PROBE_CACHE: Dict[Tuple[str, str, Optional[str]], Any] = {}


def _low_precision_backend(dev: torch.device, precision: str, scaling: str) -> _LowPrecisionBackend:
    """Return the working backend for this format on dev, running the support check only once per process.

    Raises LowPrecisionGemmUnsupported if the format cannot run here.
    """
    if dev.type != "cuda":
        raise LowPrecisionGemmUnsupported("requires a CUDA or ROCm GPU")
    key = (str(dev), precision, gemm_scaling_mode(precision, scaling))
    if key not in _LOW_PRECISION_PROBE_CACHE:
        try:
            _LOW_PRECISION_PROBE_CACHE[key] = _probe_low_precision_backend(dev, precision, scaling)
        except LowPrecisionGemmUnsupported as e:
            _LOW_PRECISION_PROBE_CACHE[key] = e
    cached = _LOW_PRECISION_PROBE_CACHE[key]
    if isinstance(cached, LowPrecisionGemmUnsupported):
        raise LowPrecisionGemmUnsupported(str(cached))
    return cached


# ── the benchmark ──────────────────────────────────────────────────────
# On some ROCm versions, MXFP8 / MXFP4 GEMMs can give wrong results or hang unless K is a multiple of 128.
ROCM_MX_K_MULTIPLE = 128


def rocm_mx_k(precision: str, k: int) -> int:
    """Return the K to run with: on ROCm, MXFP8 and MXFP4 round K up to a multiple of 128; otherwise K is unchanged."""
    if torch.version.hip and precision in ("mxfp8", "mxfp4"):
        return _round_up(k, ROCM_MX_K_MULTIPLE)
    return k


def adjusted_gemm_k(a, log, tag: str) -> int:
    """Return a.k adjusted by rocm_mx_k, and log a warning if it had to be rounded up."""
    k = rocm_mx_k(a.precision_gemm, a.k)
    if k != a.k:
        log.warning(f"{tag} K={a.k} rounded up to K={k}: on some ROCm versions, {a.precision_gemm} can give wrong "
                    f"results or hang unless K is a multiple of {ROCM_MX_K_MULTIPLE}")
    return k


def low_precision_gemm_test(a, dev, log, tel, tel_thread, prn):
    """Run the Batched GEMM benchmark in a low-precision format (FP8, MX, NVFP4 or INT8).

    Returns the performance summary, a SKIPPED record if this GPU or PyTorch build cannot run
    the format, or None if the run failed.
    """
    tag = _gemm_log_tag(dev, tel_thread)
    precision, scaling = a.precision_gemm, _gemm_scaling_arg(a)
    k = adjusted_gemm_k(a, log, tag)        # usually already done when the settings were applied
    if k != a.k:
        a = argparse.Namespace(**{**vars(a), "k": k})
    try:
        backend = _ready_low_precision_backend(dev, precision, scaling, _gemm_shape(a))
    except LowPrecisionGemmUnsupported as e:
        label = gemm_dtype_label(precision, scaling)
        log.warning(f"{tag} SKIPPED ({label}): {e}")
        return skipped_benchmark("Batched GEMM", label, LOW_PRECISION_GEMM_FORMATS[precision].unit, str(e))
    except Exception as e:                  # the GPU itself failed during the support check: a failure, not a skip
        return _gemm_failed(log, tag, e)
    try:
        return _run_low_precision_gemm(a, dev, log, tel, tel_thread, prn, backend)
    except Exception as e:
        return _gemm_failed(log, tag, e)


def _gemm_failed(log, tag: str, error: Exception) -> None:
    import traceback
    log.error(f"{tag} Failed: {error}")
    log.error(f"{tag} Traceback: {traceback.format_exc()}")
    return None


def _gemm_log_tag(dev, tel_thread) -> str:
    return f"[{device_label(dev, tel_thread.get_latest().get('device_id', '?'))} Batched GEMM]"


def _gemm_scaling_arg(a) -> str:
    return getattr(a, 'gemm_scaling', DEFAULT_GEMM_SCALING)


def _gemm_seed_arg(a) -> int:
    return getattr(a, 'gemm_seed', DEFAULT_GEMM_SEED)


def _gemm_shape(a) -> _GemmShape:
    return _GemmShape(a.batch_count_gemm, a.m, a.n, a.k)


def _ready_low_precision_backend(dev, precision: str, scaling: str, shape: _GemmShape) -> _LowPrecisionBackend:
    """Check the shape, then return a working backend; raises LowPrecisionGemmUnsupported if either fails."""
    problem = low_precision_shape_problem(precision, scaling, shape.m, shape.n, shape.k)
    if problem:
        raise LowPrecisionGemmUnsupported(problem)
    return _low_precision_backend(dev, precision, scaling)


def _gemm_element0(kernel: _GemmKernel, ops: _GemmOperands) -> torch.Tensor:
    return kernel(ops.a[0], ops.b[0], ops.scale_a[0], ops.scale_b[0])


def _gemm_batch(kernel: _GemmKernel, ops: _GemmOperands) -> None:
    for a, b, scale_a, scale_b in zip(ops.a, ops.b, ops.scale_a, ops.scale_b):
        kernel(a, b, scale_a, scale_b)


class _TimedWork(NamedTuple):
    """What the timed loop runs, and how to report it."""
    run_once: Callable[[], None]
    operations: int        # operations per call of run_once
    dtype_label: str
    metric: str            # rate name in --verbose output: gflops or gops
    log_tag: str


def _run_low_precision_gemm(a, dev, log, tel, tel_thread, prn, backend: _LowPrecisionBackend):
    """Build the inputs, warm up, time the batch, check the result, and return the summary."""
    precision, scaling, seed = a.precision_gemm, _gemm_scaling_arg(a), _gemm_seed_arg(a)
    fmt = LOW_PRECISION_GEMM_FORMATS[precision]
    label = gemm_dtype_label(precision, scaling)
    shape, tag = _gemm_shape(a), _gemm_log_tag(dev, tel_thread)
    log.info(f"{tag} Allocating {label} operands ({shape.batch}x{shape.m}x{shape.k} + "
             f"{shape.batch}x{shape.k}x{shape.n}, seed {seed}) for {backend.kernel.api}...")
    note = _launch_bound_note(shape.m, shape.n, shape.k)
    if note:
        log.info(f"{tag} Note: {note}")
    ops = _build_low_precision_operands(precision, gemm_scaling_mode(precision, scaling),
                                        backend.element_dtypes, shape, dev, seed)
    log.info(f"{tag} Warmup ({a.warmup} iterations)...")
    for _ in range(a.warmup):
        _gemm_batch(backend.kernel, ops)
    first = _gemm_element0(backend.kernel, ops).clone()
    work = _TimedWork(run_once=lambda: _gemm_batch(backend.kernel, ops),
                      operations=2 * shape.batch * shape.m * shape.n * shape.k, dtype_label=label,
                      metric="gops" if fmt.unit == "GOP/s" else "gflops", log_tag=tag)
    vals, runtime_s = _timed_gemm_loop(a, dev, log, tel_thread, prn, work)
    correctness = _low_precision_correctness(precision, ops, first, _gemm_element0(backend.kernel, ops), dev)
    _log_correctness(log, tag, label, correctness)
    if hasattr(tel, 'check_thermal_warnings'):
        tel.check_thermal_warnings(log, a.temp_warn_C, a.temp_critical_C, a.power_warn_pct)
    params = _low_precision_params(precision, scaling, seed, shape, backend, correctness)
    baselines = getattr(a, '_hardware_baselines', None)
    return _log_summary("Batched GEMM", vals, fmt.unit, log, tel, dev, params, baselines, verbose=a.verbose,
                        skip_telemetry=a.skip_telemetry_first_n, tel_thread=tel_thread, runtime_s=runtime_s)


def _timed_gemm_loop(a, dev, log, tel_thread, prn, work: _TimedWork) -> Tuple[List[float], float]:
    """Run the timed iterations and return (rates, runtime in seconds).

    The stopping rules and progress lines match the standard GEMM path. That path keeps its own
    copy of this loop so its behavior is exactly as before.
    """
    tag = work.log_tag
    log.info(f"{tag} Starting timed iterations...")
    tel_thread.set_active(True)
    vals = []
    start_time = time.perf_counter()
    i = 0
    max_iters = a.max_iterations if a.max_iterations else a.inner_loop_batched_gemm
    try:
        while i < max_iters and should_continue_iterations(a, i, vals, start_time):
            tel_thread.mark_iteration_start(i)
            with Timer(dev) as t:
                work.run_once()
            tel_thread.mark_iteration_end(i)
            vals.append(gflops(work.operations, t.elapsed))
            if a.verbose:
                prn.emit(i, "gemm", work.dtype_label, work.metric, vals[-1], tel_thread.get_iteration_telemetry(i))
            elif a.duration and (i + 1) % 10 == 0:
                log.info(f"{tag} Progress: {i+1} iterations, {time.perf_counter() - start_time:.1f}s elapsed")
            elif not a.duration and (i + 1) % max(1, a.inner_loop_batched_gemm // 4) == 0:
                log.info(f"{tag} Progress: {i+1}/{a.inner_loop_batched_gemm} iterations")
            i += 1
    finally:
        tel_thread.set_active(False)
    return vals, time.perf_counter() - start_time


def _low_precision_correctness(precision: str, ops: _GemmOperands, first: torch.Tensor, last: torch.Tensor,
                               dev: torch.device) -> Dict[str, Any]:
    """Check batch element 0's result: it must not change during the run, and must match a reference."""
    repeatable = _bitwise_equal(first, last)
    check = _reference_check(precision, ops, first, dev)
    return {
        "repeatable": repeatable,
        "checksum": _tensor_checksum(first),
        "kernel_rel_err": check.rel_err,
        "bad_values": check.bad_values,
        "checked_values": check.checked_values,
        "reference": check.kind,
        "failures": _correctness_verdict(repeatable, check.kind, check.bad_values),
    }


class _ReferenceCheck(NamedTuple):
    """The outcome of comparing a result with its reference."""
    kind: str                         # "fp32", "exact" (INT8), "none", or "skipped: <reason>"
    rel_err: Optional[float] = None   # error of the whole result relative to its size; logged, not judged
    bad_values: Optional[int] = None  # values outside tolerance (FP32) or not exactly equal (INT8); decides pass/fail
    checked_values: Optional[int] = None


def _reference_atol_factor(k: int) -> float:
    """Return the summing allowance for this K, as a share of the size of the summed terms.

    It is REFERENCE_ATOL_FACTOR up to K = REFERENCE_ATOL_FULL_K, then shrinks with the square root of K.
    """
    return REFERENCE_ATOL_FACTOR * min(1.0, (REFERENCE_ATOL_FULL_K / k) ** 0.5)


def _reference_check(precision: str, ops: _GemmOperands, out: torch.Tensor, dev: torch.device) -> _ReferenceCheck:
    """Compare batch element 0's result with a reference, value by value.

    Float formats are checked against the same multiply done in FP32, INT8 against the exact
    answer. The check is "none" if the inputs cannot be decoded, and skipped if the GPU does
    not have enough free memory for it.
    """
    if precision == "int8":
        return _exact_int8_reference(ops, out, dev)
    if ops.decode_scales is None:
        return _ReferenceCheck("none")
    fmt = LOW_PRECISION_GEMM_FORMATS[precision]
    m, n = out.shape[0], out.shape[1]
    k = ops.b[0].shape[0] * (2 if fmt.element_bytes < 1 else 1)   # FP4 packs two values per byte along K
    staging = 4 * (m * k + k * n) if fmt.element_bytes < 1 else 0   # extra temporary memory to decode FP4
    shortfall = _memory_shortfall(dev, 4 * (m * k + k * n + 4 * m * n) + m * n + staging)
    if shortfall:
        return _ReferenceCheck(f"skipped: {shortfall}")
    decoded_a, decoded_b = ops.dequantized()
    with _highest_matmul_precision():
        expected = decoded_a @ decoded_b
        magnitude = decoded_a.abs_() @ decoded_b.abs_()     # same multiply on absolute values: how large the summed terms are
    rel_err = _relative_frobenius_error(out, expected)
    error = out.float().sub_(expected).abs_()
    tolerance = expected.abs_().mul_(REFERENCE_RTOL).add_(magnitude, alpha=_reference_atol_factor(k))
    bad = int((~(error <= tolerance)).sum())                 # written this way so NaN and Inf count as bad
    return _ReferenceCheck("fp32", rel_err, bad, out.numel())


def _exact_int8_reference(ops: _GemmOperands, out: torch.Tensor, dev: torch.device) -> _ReferenceCheck:
    """Compare every value with the exact answer, computed in float64 a block of rows at a time.

    float64 gives the exact answer here because the inputs are small integers.
    """
    m, n = out.shape
    k = ops.b[0].shape[0]
    rows = min(INT8_REFERENCE_CHUNK_ROWS, m)
    shortfall = _memory_shortfall(dev, 8 * (rows * k + k * n + 2 * rows * n))
    if shortfall:
        return _ReferenceCheck(f"skipped: {shortfall}")
    b = ops.b[0].double()
    bad, diff_sq, ref_sq = 0, 0.0, 0.0
    for start in range(0, m, rows):
        expected = ops.a[0][start:start + rows].double() @ b
        diff = out[start:start + rows].double() - expected
        bad += int((diff != 0).sum())
        diff_sq += float(diff.square().sum())
        ref_sq += float(expected.square().sum())
    rel_err = (diff_sq / ref_sq) ** 0.5 if ref_sq > 0 else diff_sq ** 0.5
    return _ReferenceCheck("exact", rel_err, bad, out.numel())


def _reference_detail(correctness: Dict[str, Any]) -> str:
    """Format the comparison details for the log, e.g. ", 0 of 67,108,864 values outside tolerance,
    rel err 1.66e-03"; empty if nothing was compared."""
    parts = []
    if correctness.get("bad_values") is not None:
        verdict = "differ from the exact reference" if correctness.get("reference") == "exact" else "outside tolerance"
        parts.append(f"{correctness['bad_values']:,} of {correctness['checked_values']:,} values {verdict}")
    if correctness.get("kernel_rel_err") is not None:
        parts.append(f"rel err {correctness['kernel_rel_err']:.2e}")
    return "".join(f", {part}" for part in parts)


def _log_correctness(log, tag: str, label: str, correctness: Dict[str, Any]) -> None:
    detail = _reference_detail(correctness)
    if correctness["failures"]:
        log.error(f"{tag} CORRECTNESS FAIL ({label}): {'; '.join(correctness['failures'])} "
                  f"(reference {correctness['reference']}{detail})")
        return
    log.info(f"{tag} Correctness: repeatable, checksum {correctness['checksum']}, "
             f"reference {correctness['reference']}{detail}")


def _dtype_name(dtype) -> str:
    return str(dtype).split(".")[-1]


def _low_precision_params(precision: str, scaling: str, seed: int, shape: _GemmShape, backend: _LowPrecisionBackend,
                          correctness: Dict[str, Any]) -> Dict[str, Any]:
    flops = 2 * shape.batch * shape.m * shape.n * shape.k
    bytes_per_iter = low_precision_gemm_bytes(precision, scaling, shape.batch, shape.m, shape.n, shape.k)
    dtype_a, dtype_b = backend.element_dtypes
    return {
        'dtype': gemm_dtype_label(precision, scaling),
        'batch': shape.batch, 'm': shape.m, 'n': shape.n, 'k': shape.k,
        'tf32': False,
        'format': precision,
        'scaling': gemm_scaling_mode(precision, scaling),
        'seed': seed,
        'method': "single" if shape.batch == 1 else "loop",
        'api': backend.kernel.api,
        'element_dtypes': f"{_dtype_name(dtype_a)} x {_dtype_name(dtype_b)}",
        'flops_per_iter': flops,
        'bytes_per_iter': bytes_per_iter,
        'arithmetic_intensity': flops / bytes_per_iter,
        'result_checksum': correctness["checksum"],
        'correctness': correctness,
    }


# ───────────────────────────────────────────────────────────────────────
# 5a. MELT MODE (TIM SETTLING)  ─────────────────────────────────────────
# Thermal Interface Material on a freshly installed GPU module spreads only
# under thermal cycling: a short GEMM burst heats the die, a host→device
# matrix reload (SMs idle, copy engines busy) lets it cool, repeat.  The GPU
# starts heavily thermally throttled and climbs to a stable plateau; "settled"
# is decided on a trailing time window by the pure function melt_converged().
class MeltCycle(NamedTuple):
    """One heat/cool cycle of a melt run.

    The first four slots are the convergence record ``melt_converged`` reads:
    ``(t_s, gflops, thermal_throttled, temp_mean_C)``; plain tuples of three or
    four elements are accepted there too.
    """
    t_s: float
    gflops: float
    thermal_throttled: bool
    temp_mean_C: Optional[float] = None   # mean GPU temperature over the cycle's samples
    temp_max_C: Optional[float] = None
    power_min_W: Optional[float] = None
    power_max_W: Optional[float] = None
    reload_ms: float = 0.0
    power_mean_W: Optional[float] = None


def _sample_thermal_throttled(sample: Dict[str, Any]) -> bool:
    """True if a telemetry sample shows *thermal* slowdown.

    Power-brake (``power_limit``) is deliberately excluded: it is the configured
    power cap, not TIM.  CPU/MPS/Intel samples carry none of these keys.
    """
    return bool(sample.get('hw_slowdown') or sample.get('sw_slowdown')
                or sample.get('thermal_slowdown'))


class _CycleTelemetry(NamedTuple):
    thermal_throttled: bool
    power_min_W: Optional[float]
    power_max_W: Optional[float]
    temp_mean_C: Optional[float]
    temp_max_C: Optional[float]
    power_mean_W: Optional[float]


def _numeric_samples(samples: List[Dict[str, Any]], key: str) -> List[float]:
    return [s[key] for s in samples if isinstance(s.get(key), (int, float))]


def _melt_cycle_telemetry(tel_thread, cycle: int) -> _CycleTelemetry:
    """Throttle flag, power trough/peak and temperature mean/max over one cycle's samples."""
    with tel_thread.lock:
        samples = list(tel_thread.iteration_samples.get(cycle, []))
    thermal_throttled = any(_sample_thermal_throttled(s) for s in samples)
    powers = _numeric_samples(samples, 'power_W')
    temps = _numeric_samples(samples, 'temp_gpu_C')
    return _CycleTelemetry(thermal_throttled,
                           min(powers) if powers else None, max(powers) if powers else None,
                           statistics.mean(temps) if temps else None, max(temps) if temps else None,
                           statistics.mean(powers) if powers else None)


def _record_temp(record) -> Optional[float]:
    """Temperature slot of a convergence record; None for 3-tuples and CPU/MPS cycles."""
    return record[3] if len(record) > 3 else None


def _trailing_window(records, now_s: float, window_s: float) -> list:
    """Records with ``now_s - window_s <= t_s <= now_s``, oldest first.

    Records are appended in time order, so walking back from the newest and
    stopping at the first one outside the window keeps this O(window) per
    cycle instead of O(all cycles) — melt runs accumulate 10^4+ cycles.
    """
    cutoff = now_s - window_s
    window = []
    for record in reversed(records):
        if record[0] > now_s:
            continue
        if record[0] < cutoff:
            break
        window.append(record)
    window.reverse()
    return window


def _cv_pct(values: List[float]) -> float:
    mean = statistics.mean(values)
    return statistics.stdev(values) / mean * 100.0 if mean > 0 else float('inf')


_BIN_FIT_TOLERANCE = 1e-9   # relative; 0.6 / 0.2 is 2.9999999999999996 in binary floating point


def _bins_in_window(window_s: float, bin_s: float) -> int:
    """Number of whole bins of bin_s that fit in window_s (at least 1), tolerant of decimal rounding."""
    return max(1, int(window_s / bin_s + _BIN_FIT_TOLERANCE))


class _Bin(NamedTuple):
    t_centre_s: float
    mean: float


def _binned(window, now_s: float, window_s: float, bin_s: float, value_of) -> List[_Bin]:
    """Mean of ``value_of(record)`` per non-empty ``bin_s`` bin, bins aligned to the window end.

    Records whose value is None (no temperature on CPU/MPS) are skipped.
    """
    bin_count = _bins_in_window(window_s, bin_s)
    bins: List[List[float]] = [[] for _ in range(bin_count)]
    for record in window:
        value = value_of(record)
        if value is None:
            continue
        index = min(int((now_s - record[0]) // bin_s), bin_count - 1)
        bins[index].append(value)
    return [_Bin(now_s - (index + 0.5) * bin_s, statistics.mean(values))
            for index, values in enumerate(bins) if values]


def _bin_means(window, now_s: float, window_s: float, bin_s: float) -> List[float]:
    """Mean GFLOPS of each non-empty ``bin_s`` bin, bins aligned to the window end.

    Per-cycle GFLOPS of a ~140 ms burst jitter by 1–2 % under DVFS even on a
    perfectly settled die; averaging each bin first measures whether the
    *plateau* moves, not whether individual bursts do.
    """
    return [b.mean for b in _binned(window, now_s, window_s, bin_s, lambda record: record[1])]


def _least_squares_slope(xs: List[float], ys: List[float]) -> float:
    x_mean, y_mean = statistics.mean(xs), statistics.mean(ys)
    covariance = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    variance = sum((x - x_mean) ** 2 for x in xs)
    return covariance / variance


def _temp_slope_c_per_min(window, now_s: float, window_s: float, bin_s: float) -> Optional[float]:
    """Least-squares slope of the bin-mean temperature across bin centres, °C/min.

    None with fewer than ``MELT_MIN_BINS`` bins carrying temperature — the
    rule is then skipped, never failed.
    """
    bins = _binned(window, now_s, window_s, bin_s, _record_temp)
    if len(bins) < MELT_MIN_BINS:
        return None
    return _least_squares_slope([b.t_centre_s for b in bins], [b.mean for b in bins]) * 60.0


def _window_temp_mean(window) -> Optional[float]:
    temps = [temp for temp in map(_record_temp, window) if temp is not None]
    return statistics.mean(temps) if temps else None


class _WindowStats(NamedTuple):
    mean: float
    plateau_cv_pct: Optional[float]   # CV over bin means; None with too few bins
    cycle_cv_pct: float               # CV over individual cycles (reported, not judged)
    bins: int
    throttle_count: int


def _window_stats(window, now_s: float, window_s: float, bin_s: float) -> _WindowStats:
    """Stats of ≥2 records ``(t_s, gflops, thermal_throttled, ...)`` in the trailing window."""
    values = [r[1] for r in window]
    bin_means = _bin_means(window, now_s, window_s, bin_s)
    plateau_cv = _cv_pct(bin_means) if len(bin_means) >= MELT_MIN_BINS else None
    return _WindowStats(statistics.mean(values), plateau_cv, _cv_pct(values), len(bin_means),
                        sum(1 for r in window if r[2]))


def _raise_best(best: Optional[float], candidate: float) -> float:
    return candidate if best is None else max(best, candidate)


class _SettleRules(NamedTuple):
    """The thresholds one melt is judged against (see ``melt_converged``)."""
    min_duration_s: float
    window_s: float
    bin_s: float
    plateau_cv_pct: float
    settled_pct: float
    target_gflops: Optional[float]
    temp_slope_c_per_min: float
    temp_window_s: float

    @classmethod
    def from_args(cls, a) -> "_SettleRules":
        return cls(min_duration_s=a.melt_min_duration, window_s=a.melt_window_s, bin_s=a.melt_bin_s,
                   plateau_cv_pct=a.melt_plateau_cv_pct, settled_pct=a.melt_settled_pct,
                   target_gflops=a.melt_target_gflops, temp_slope_c_per_min=a.melt_temp_slope_c_per_min,
                   temp_window_s=a.melt_temp_window_s)

    @property
    def judges_temperature(self) -> bool:
        return self.temp_slope_c_per_min > 0


def melt_converged(records, now_s: float, *, min_duration_s: float, window_s: float, bin_s: float,
                   plateau_cv_pct: float, settled_pct: float,
                   target_gflops: Optional[float] = None,
                   temp_slope_c_per_min: float = MELT_TEMP_SLOPE_C_PER_MIN,
                   temp_window_s: float = MELT_TEMP_WINDOW_S,
                   best_window_mean: Optional[float] = None) -> Tuple[bool, Dict[str, Any]]:
    """Decide whether a melt run has settled, from its cycle records alone.

    ``records`` are ``(t_s, gflops, thermal_throttled[, temp_mean_C], ...)``
    tuples ordered by time.  All of the following must hold over the trailing
    ``window_s`` seconds:

    * ``now_s`` ≥ ``min_duration_s`` and the window holds ≥ 2 cycles spread
      over at least ``MELT_MIN_BINS`` non-empty ``bin_s`` bins;
    * no cycle in the window was thermally throttled;
    * coefficient of variation of the *per-bin mean* GFLOPS ≤ ``plateau_cv_pct``
      (per-cycle jitter under DVFS is reported as ``cycle_cv_pct`` but not judged);
    * window mean ≥ ``settled_pct`` % of the best *eligible* window mean seen
      so far — guards against "stable but still low".  A window is eligible
      to set the bar only if it could itself have been the plateau: past
      ``min_duration_s`` and free of thermal throttling.  Cold-boost windows
      inside the gate and throttled spikes therefore never trap an otherwise
      healthy GPU in "Not settled".  ``best_window_mean`` is passed in by the
      caller and returned updated in ``info['best']``;
    * window mean ≥ ``target_gflops`` when a floor is given;
    * |least-squares slope of the bin-mean GPU temperature| ≤
      ``temp_slope_c_per_min`` over the trailing ``temp_window_s`` seconds —
      a longer horizon than the performance window, because thermal time
      constants are minutes.  Performance saturates once the die is
      below the throttle point, but spreading TIM keeps lowering its
      temperature at equal power — so temperature still carries information
      after GFLOP/s has stopped moving.  Only the *trend* is judged, never an
      absolute temperature (inlet water 15–39 °C has no performance effect;
      an absolute threshold would be site-dependent).  Skipped, not failed,
      with fewer than ``MELT_MIN_BINS`` temperature bins (CPU/MPS: no
      temperature at all) or when the limit is 0.

    Returns ``(settled, info)`` where ``info`` carries ``window_mean``,
    ``window_cv`` (bin-based), ``cycle_cv_pct``, ``bins``, ``best``,
    ``throttle_count``, ``temp_slope_c_per_min`` (None when skipped),
    ``window_temp_mean_C``, ``rules_failed`` (names, in evaluation order) and
    a human-readable ``reason`` (the first failing rule).
    """
    rules = _SettleRules(min_duration_s, window_s, bin_s, plateau_cv_pct, settled_pct, target_gflops,
                         temp_slope_c_per_min, temp_window_s)
    info: Dict[str, Any] = {'window_mean': None, 'window_cv': None, 'cycle_cv_pct': None, 'bins': 0,
                            'best': best_window_mean, 'throttle_count': 0,
                            'temp_slope_c_per_min': None, 'window_temp_mean_C': None,
                            'rules_failed': [], 'reason': ''}
    window = _trailing_window(records, now_s, window_s)
    if len(window) < 2:
        info['reason'] = f"fewer than 2 cycles in the last {window_s:g} s"
        return False, info

    stats = _window_stats(window, now_s, window_s, bin_s)
    eligible = now_s >= min_duration_s and stats.throttle_count == 0
    best = _raise_best(best_window_mean, stats.mean) if eligible else best_window_mean
    temp_slope = _judged_temp_slope(records, window, now_s, rules)
    info.update(window_mean=stats.mean, window_cv=stats.plateau_cv_pct, cycle_cv_pct=stats.cycle_cv_pct,
                bins=stats.bins, best=best, throttle_count=stats.throttle_count,
                temp_slope_c_per_min=temp_slope, window_temp_mean_C=_window_temp_mean(window))

    failures = _plateau_rule_failures(stats, temp_slope, now_s, best, rules)
    info['rules_failed'] = [name for name, _ in failures]
    info['reason'] = failures[0][1] if failures else "settled"
    return not failures, info


def _judged_temp_slope(records, window, now_s: float, rules: _SettleRules) -> Optional[float]:
    """Temperature slope over the temperature horizon, or None when the rule is off or short of bins."""
    if not rules.judges_temperature:
        return None
    if rules.temp_window_s != rules.window_s:
        window = _trailing_window(records, now_s, rules.temp_window_s)
    return _temp_slope_c_per_min(window, now_s, rules.temp_window_s, rules.bin_s)


def _plateau_rule_failures(stats: _WindowStats, temp_slope: Optional[float], now_s: float,
                           best: Optional[float], rules: _SettleRules) -> List[Tuple[str, str]]:
    """Every settled rule that fails, as ``(rule_name, reason)`` in evaluation order."""
    failures = []
    if now_s < rules.min_duration_s:
        failures.append(("min_duration", f"min duration {rules.min_duration_s:g} s not reached"))
    if stats.throttle_count:
        failures.append(("thermal_throttle", f"thermal throttling in window ({stats.throttle_count} cycles)"))
    if stats.plateau_cv_pct is None:
        failures.append(("bins", f"not enough bins ({stats.bins} of {MELT_MIN_BINS} needed, {rules.bin_s:g} s each)"))
    elif stats.plateau_cv_pct > rules.plateau_cv_pct:
        failures.append(("plateau_cv", f"plateau CV {stats.plateau_cv_pct:.2f}% > {rules.plateau_cv_pct:g}%"))
    if best is not None and stats.mean < best * rules.settled_pct / 100.0:   # best is None only in an ineligible window
        failures.append(("below_best", f"window mean is {stats.mean / best * 100:.1f}% of best ({best:,.0f}), "
                                       f"need {rules.settled_pct:g}%"))
    if rules.target_gflops is not None and stats.mean < rules.target_gflops:
        failures.append(("below_target", f"window mean {stats.mean:,.0f} below target {rules.target_gflops:,.0f} GFLOP/s"))
    if temp_slope is not None and abs(temp_slope) > rules.temp_slope_c_per_min:
        failures.append(("temp_slope", f"temperature still trending {temp_slope:+.1f} °C/min "
                                       f"(limit {rules.temp_slope_c_per_min:g})"))
    return failures


class _ConvergenceTracker:
    """Carries the best eligible window mean across ``melt_converged`` calls."""

    def __init__(self, rules: _SettleRules):
        self._rules = rules
        self.best_window_mean: Optional[float] = None

    @classmethod
    def from_args(cls, a) -> "_ConvergenceTracker":
        return cls(_SettleRules.from_args(a))

    def update(self, records, now_s: float) -> Tuple[bool, Dict[str, Any]]:
        settled, info = melt_converged(records, now_s, best_window_mean=self.best_window_mean,
                                       **self._rules._asdict())
        self.best_window_mean = info['best']
        return settled, info


def _seconds_with_minutes(seconds: float) -> str:
    """``"3600 s (60 min)"`` — operators think in minutes, flags are in seconds."""
    return f"{seconds:g} s ({seconds / 60:g} min)"


def _melt_dry_run_line(args) -> str:
    melt_b, melt_m, melt_n, melt_k = _melt_dims(args)
    bytes_per_elem = DTYPE_BYTES.get(args.precision_melt, 4)
    tensor_mb = _melt_host_footprint_bytes(melt_b, melt_m, melt_n, melt_k, bytes_per_elem) / 1024**2
    return (f"  - Melt (TIM settling, runs first): {melt_b}x{melt_m}x{melt_n}x{melt_k} ({args.precision_melt}) ~{tensor_mb:.1f}MB, "
            f"burst {args.melt_burst_ms:g}ms, cool {args.melt_cool_ms:g}ms, window {args.melt_window_s:g}s, "
            f"bin {args.melt_bin_s:g}s, {_temp_rule_summary(args)}, "
            f"min {_seconds_with_minutes(args.melt_min_duration)}, max {_seconds_with_minutes(args.melt_max_duration)}"
            f"{' [melt-only]' if args.melt_only else ''}")


def _temp_rule_summary(args) -> str:
    """``temp slope ≤ 0.5 °C/min over 300 s``, or ``temp slope off``."""
    if args.melt_temp_slope_c_per_min <= 0:
        return "temp slope off"
    return f"temp slope ≤ {args.melt_temp_slope_c_per_min:g} °C/min over {args.melt_temp_window_s:g} s"


def _annotate_dry_run_skips(selected: List[str], melt_only: bool) -> List[str]:
    """With ``--melt-only`` every line after the melt line is announced as skipped."""
    if not melt_only or not selected:
        return selected
    return selected[:1] + [f"{line} (skipped: --melt-only)" for line in selected[1:]]


def _melt_dims(a) -> Tuple[int, int, int, int]:
    """``(batch, m, n, k)`` for melt — its own flags only; the characterization sizes are not used."""
    return a.melt_batch_count, a.melt_m, a.melt_n, a.melt_k


def _cool_sleep_s(cool_ms: float, reload_elapsed_s: float) -> float:
    """Sleep needed to stretch a reload of ``reload_elapsed_s`` to the ``cool_ms`` floor.

    On NVLink-C2C a reload takes a few ms against a 140 ms burst; without a
    floor the duty cycle is ~98 % hot — steady state, not thermal cycling.
    """
    return max(0.0, cool_ms / 1000.0 - reload_elapsed_s)


def _duty_cycle_pct(burst_ms: float, cool_ms: float, reload_ms: float) -> float:
    """Share of each cycle spent hot, given the cool gap is the longer of floor and reload."""
    cool = max(cool_ms, reload_ms)
    return burst_ms / (burst_ms + cool) * 100.0 if burst_ms + cool > 0 else 0.0


def _cool_gap_line(tag: str, path: str, reload_ms: float, cool_ms: float, burst_ms: float) -> str:
    duty = _duty_cycle_pct(burst_ms, cool_ms, reload_ms)
    topped_up = reload_ms < cool_ms
    tail = f"sleep to {cool_ms:g} ms floor" if topped_up else f"no sleep (already past the {cool_ms:g} ms floor)"
    return f"{tag} Cool gap: {path} reload {reload_ms:.1f} ms + {tail} (duty cycle {duty:.0f}% hot)"


def _burst_too_small_warning(ops_per_burst: int, ms_per_matmul: float) -> Optional[str]:
    """Warn when the calibrated burst cannot heat a die (tiny matrices, launch-bound loop)."""
    if ms_per_matmul >= MELT_MIN_MS_PER_MATMUL and ops_per_burst <= MELT_MAX_OPS_PER_BURST:
        return None
    return (f"burst is {ops_per_burst} matmuls of {ms_per_matmul:.2f} ms — too small to heat the die; "
            f"increase --melt-m/n/k or --melt-batch-count")


class _InPlaceCoolGap:
    """Cool gap for devices without a real host→device path (CPU, MPS)."""
    path = "uniform_"

    def __init__(self, A, Bm):
        self.A, self.Bm = A, Bm

    def reload(self, cycle: int) -> None:
        self.A.uniform_()
        self.Bm.uniform_()

    def release(self) -> None:
        self.A = self.Bm = None


class _HostReloadCoolGap:
    """xkdgemm-faithful cool gap: refill an operand from host memory.

    One pre-generated host copy per operand; cycles alternate which operand is
    reloaded (A on even, B on odd) so every cycle moves a full matrix over the
    host→device link.  During the copy the SMs are idle while the copy engines
    work — that idle gap is the "cool" half of the thermal cycle.  The host
    footprint is exactly one operand set, ``B·(M·K + K·N)·bytes``; call
    ``release()`` when done so the pinned memory is returned before the next
    benchmark.
    """

    def __init__(self, A, Bm, pin_memory: bool):
        self.path = "h2d_pinned" if pin_memory else "h2d_pageable"
        self._targets = [A, Bm]
        self._host = [self._host_copy_like(A, pin_memory), self._host_copy_like(Bm, pin_memory)]

    @staticmethod
    def _host_copy_like(t, pin_memory: bool):
        return torch.rand(t.shape, dtype=t.dtype, pin_memory=pin_memory)

    @property
    def host_bytes(self) -> int:
        return sum(h.numel() * h.element_size() for h in self._host)

    def reload(self, cycle: int) -> None:
        operand = cycle % 2
        target = self._targets[operand]
        target.copy_(self._host[operand], non_blocking=True)
        if target.is_cuda:
            torch.cuda.synchronize()

    def release(self) -> None:
        self._host = []
        self._targets = []


def _make_melt_cool_gap(A, Bm, dev, log, tag: str):
    """Pick the cool-gap strategy for *dev* and log which one is in use."""
    if dev.type != "cuda":
        log.info(f"{tag} Cool gap: in-place uniform_() refill ({dev.type} has no host→device path)")
        return _InPlaceCoolGap(A, Bm)
    try:
        gap = _HostReloadCoolGap(A, Bm, pin_memory=True)
    except RuntimeError as e:
        log.warning(f"{tag} Could not pin host buffers ({e}); falling back to pageable host memory")
        gap = _HostReloadCoolGap(A, Bm, pin_memory=False)
    log.info(f"{tag} Cool gap: host→device reload from {gap.path} buffers, alternating A/B each cycle "
             f"(host footprint ≈ {gap.host_bytes / 1024**2:.0f} MB; pinned allocator may round up)")
    return gap


def _calibrate_ops_per_burst(A, Bm, dev, burst_ms: float) -> Tuple[int, float]:
    """``(ops_per_burst, ms_per_matmul)`` so one burst lasts about ``burst_ms``."""
    samples_ms = []
    for _ in range(MELT_CALIBRATION_MATMULS):
        with Timer(dev) as t:
            torch.matmul(A, Bm)
        samples_ms.append(t.elapsed * 1e3)
    ms_per_matmul = statistics.median(samples_ms)
    if ms_per_matmul <= 0:
        return 1, ms_per_matmul
    return max(1, round(burst_ms / ms_per_matmul)), ms_per_matmul


def _format_power_range(power_range: Optional[Tuple[float, float]]) -> str:
    if power_range is None:
        return "power n/a"
    return f"power {power_range[0]:.0f}–{power_range[1]:.0f} W"


def _format_temp_trend(temp_mean_c: Optional[float], slope_c_per_min: Optional[float]) -> str:
    """``temp 46.1 °C (−0.2 °C/min)``; the slope is dropped when the rule is skipped."""
    if temp_mean_c is None:
        return "temp n/a"
    if slope_c_per_min is None:
        return f"temp {temp_mean_c:.1f} °C"
    signed_slope = f"{slope_c_per_min:+.1f}".replace("-", "−")
    return f"temp {temp_mean_c:.1f} °C ({signed_slope} °C/min)"


def _melt_progress_line(tag: str, elapsed_s: float, max_s: float, cycle_count: int,
                        info: Dict[str, Any], power_range: Optional[Tuple[float, float]]) -> str:
    mean = info['window_mean']
    window = "n/a"
    if mean is not None:
        plateau_cv = f"{info['window_cv']:.1f}%" if info['window_cv'] is not None else "n/a"
        window = f"{mean:,.0f} GFLOP/s, CV {plateau_cv} (cycle {info['cycle_cv_pct']:.1f}%)"
    best = f"{info['best']:,.0f}" if info['best'] is not None else "n/a"
    temp = _format_temp_trend(info.get('window_temp_mean_C'), info.get('temp_slope_c_per_min'))
    return (f"{tag} {elapsed_s / 60:.1f}/{max_s / 60:.1f} min | {cycle_count:,} cycles | window {window} | "
            f"best {best} | {_format_power_range(power_range)} | {temp} | not settled: {info['reason']}")


def _melt_verdict_lines(tag: str, outcome: Dict[str, Any], runtime_s: float) -> List[Tuple[int, str]]:
    """``(log level, message)`` lines for the end of a melt.

    SETTLED is one INFO line.  NOT SETTLED is a WARNING plus follow-ups:
    which rule was still blocking when the run stopped, and what to do next.
    When the *only* blocker was the plateau-CV rule on a flat, throttle-free,
    at-best window, the diagnosis is measurement noise — the module is not
    blamed and the "rerun" advice is dropped.
    """
    settled = outcome['settled']
    power = outcome.get('power_min_W'), outcome.get('power_max_W')
    power_range = None if power[0] is None or power[1] is None else power
    temp = outcome.get('window_temp_mean_C')
    headline = (f"{tag} {'SETTLED' if settled else 'NOT SETTLED'} after {_format_melt_duration(runtime_s)} "
                f"(cycles {outcome['cycles']:,}): {outcome['start_gflops']:,.0f} → {outcome['plateau_gflops']:,.0f} GFLOP/s, "
                f"{_format_power_range(power_range)}, {'temp n/a' if temp is None else f'temp {temp:.0f} °C'}")
    before_after = (logging.INFO, _melt_before_after_line(outcome))
    if settled:
        return [(logging.INFO, headline), before_after]
    if _noise_limited(outcome):
        return [
            (logging.WARNING, headline),
            before_after,
            (logging.WARNING, f"  blocking rule at stop: {outcome['stop_reason']} — performance is flat and "
                              "throttle-free; this is most likely measurement noise, not TIM. "
                              "Consider --melt-plateau-cv-pct 2 or a larger --melt-bin-s"),
        ]
    last = outcome.get('last_throttle_s')
    last_text = f"last thermal throttle at {last / 60:.1f} min" if last is not None else "no thermal throttle seen"
    return [
        (logging.WARNING, headline),
        before_after,
        (logging.WARNING, f"  blocking rule at stop: {outcome.get('stop_reason', 'unknown')}; {last_text}; "
                          f"{outcome['thermal_throttle_cycles']} throttled cycles total"),
        (logging.WARNING, "  next: rerun --melt once; a second NOT SETTLED points at the module "
                          "(TIM / cold plate / coolant), not the tool"),
    ]


def _typographic_sign(value: float, fmt: str) -> str:
    """``+0.7`` / ``−8.8`` — a real minus sign, as in the progress line."""
    return format(value, fmt).replace("-", "−")


def _melt_before_after_line(outcome: Dict[str, Any]) -> str:
    """``  start → end: temp 67.7 → 58.9 °C (−8.8 at 423 W) | 52,154 → 52,521 GFLOP/s (+0.7%) | thermal throttle 18 → 0 cycles``

    Start is the first window of the run, end the last; power is the run
    mean.  This is the dose's effect in one line, whatever the verdict.
    """
    start_temp, end_temp, power = outcome.get('start_temp_C'), outcome.get('end_temp_C'), outcome.get('power_mean_W')
    if start_temp is None or end_temp is None:
        temp = "temp n/a"
    else:
        at_power = f" at {power:.0f} W" if power is not None else ""
        temp = f"temp {start_temp:.1f} → {end_temp:.1f} °C ({_typographic_sign(end_temp - start_temp, '+.1f')}{at_power})"
    start_gflops, end_gflops = outcome['start_gflops'], outcome['plateau_gflops']
    change_pct = (end_gflops - start_gflops) / start_gflops * 100.0 if start_gflops else 0.0
    return (f"  start → end: {temp} | {start_gflops:,.0f} → {end_gflops:,.0f} GFLOP/s "
            f"({_typographic_sign(change_pct, '+.1f')}%) | "
            f"thermal throttle {outcome['start_throttle_cycles']} → {outcome['end_throttle_cycles']} cycles")


def _noise_limited(outcome: Dict[str, Any]) -> bool:
    """Only the plateau-CV rule failed at stop and the run never throttled."""
    return outcome.get('stop_rules_failed') == ['plateau_cv'] and not outcome.get('thermal_throttle_cycles')


def _leading_window(records: List[MeltCycle], window_s: float) -> List[MeltCycle]:
    """Cycles of the first ``window_s`` seconds (the cold, possibly throttled start)."""
    t0 = records[0].t_s
    return [r for r in records if r.t_s <= t0 + window_s]


def _last_window(records: List[MeltCycle], window_s: float) -> List[MeltCycle]:
    """Cycles of the last ``window_s`` seconds (the plateau, if settled)."""
    return _trailing_window(records, records[-1].t_s, window_s)


def _mean_gflops(window: List[MeltCycle]) -> float:
    return statistics.mean(r.gflops for r in window)


def _mean_or_none(values: List[Optional[float]]) -> Optional[float]:
    present = [v for v in values if v is not None]
    return statistics.mean(present) if present else None


def _throttled_cycles(window: List[MeltCycle]) -> int:
    return sum(1 for r in window if r.thermal_throttled)


def _window_power_range(window: List[MeltCycle]) -> Optional[Tuple[float, float]]:
    """``(trough, peak)`` W over the window's cycles, or None without power telemetry."""
    lows = [r.power_min_W for r in window if r.power_min_W is not None]
    highs = [r.power_max_W for r in window if r.power_max_W is not None]
    if not lows or not highs:
        return None
    return min(lows), max(highs)


def _trailing_window_power_range(records: List[MeltCycle], window_s: float) -> Optional[Tuple[float, float]]:
    return _window_power_range(_last_window(records, window_s)) if records else None


def _attach_melt_trajectory(perf: Dict[str, Any], records: List[MeltCycle]) -> None:
    """Add per-cycle power trough/peak, mean temperature and the thermal flag to iteration_telemetry."""
    for entry in perf.get('iteration_telemetry', []):
        cycle = records[entry['iteration']]
        entry['power_min_W'] = cycle.power_min_W
        entry['power_max_W'] = cycle.power_max_W
        entry['temp_mean_C'] = cycle.temp_mean_C
        entry['thermal_throttled'] = cycle.thermal_throttled


class _MeltWorkload:
    """Everything one heat/cool cycle needs: operands, the cool gap and the burst size.

    Mutable on purpose: ``release()`` drops the operand references so the
    device memory can really be returned before the next benchmark starts.
    """

    def __init__(self, A, Bm, cool_gap, ops_per_burst: int, ms_per_matmul: float, dtype_str: str):
        self.A, self.Bm, self.cool_gap = A, Bm, cool_gap
        self.ops_per_burst, self.ms_per_matmul, self.dtype_str = ops_per_burst, ms_per_matmul, dtype_str
        B, M, K = A.shape
        N = Bm.shape[2]
        self.dims = (B, M, N, K)
        self.flops_per_burst = 2 * B * M * N * K * ops_per_burst

    @property
    def burst_ms_measured(self) -> float:
        return self.ops_per_burst * self.ms_per_matmul

    def burst(self) -> None:
        for _ in range(self.ops_per_burst):
            torch.matmul(self.A, self.Bm)

    def release(self) -> None:
        self.cool_gap.release()
        self.A = self.Bm = None


class _MeltRun(NamedTuple):
    records: List[MeltCycle]
    settled: bool
    settle_s: Optional[float]
    stop_info: Dict[str, Any]   # the melt_converged info at the last evaluation


def _timed_cool_gap(cool_gap, cycle: int, cool_ms: float) -> float:
    """Reload (SMs idle), then sleep up to the ``cool_ms`` floor; returns the reload time in ms."""
    reload_start = time.perf_counter()
    cool_gap.reload(cycle)
    reload_elapsed_s = time.perf_counter() - reload_start
    sleep_s = _cool_sleep_s(cool_ms, reload_elapsed_s)
    if sleep_s > 0:
        time.sleep(sleep_s)
    return reload_elapsed_s * 1e3


def _median_reload_ms(records: List[MeltCycle]) -> float:
    return statistics.median(r.reload_ms for r in records) if records else 0.0


def _run_melt_cycles(a, dev, log, tel_thread, prn, workload: _MeltWorkload, tag: str) -> _MeltRun:
    """Heat/cool until settled or ``--melt-max-duration``.

    The rules are evaluated on every cycle past the gate *before* the hard
    stop is checked, so a fixed dose (min == max) ends with the verdict of
    the rules on the final window, not with an automatic NOT SETTLED.

    The telemetry window of a cycle spans burst *and* cool gap (``mark_iteration_end``
    comes after the reload and sleep) so the per-cycle ``power_min_W`` is the
    trough of the thermal cycle, not the minimum during the hot burst.  The
    GFLOPS timer wraps the burst only.
    """
    records: List[MeltCycle] = []
    tracker = _ConvergenceTracker.from_args(a)
    settled, settle_s = False, None
    info: Dict[str, Any] = {'reason': 'no cycle completed', 'rules_failed': [], 'window_cv': None, 'cycle_cv_pct': None,
                            'temp_slope_c_per_min': None, 'window_temp_mean_C': None}
    cool_gap_logged = False
    start = time.perf_counter()
    next_progress = start + MELT_PROGRESS_INTERVAL_S
    cycle = 0
    while True:
        tel_thread.mark_iteration_start(cycle)
        with Timer(dev) as t:
            workload.burst()                                              # HOT
        reload_ms = _timed_cool_gap(workload.cool_gap, cycle, a.melt_cool_ms)  # COOL
        tel_thread.mark_iteration_end(cycle)
        val = gflops(workload.flops_per_burst, t.elapsed)
        cycle_tel = _melt_cycle_telemetry(tel_thread, cycle)
        elapsed = time.perf_counter() - start
        records.append(MeltCycle(elapsed, val, cycle_tel.thermal_throttled,
                                 temp_mean_C=cycle_tel.temp_mean_C, temp_max_C=cycle_tel.temp_max_C,
                                 power_min_W=cycle_tel.power_min_W, power_max_W=cycle_tel.power_max_W,
                                 reload_ms=reload_ms, power_mean_W=cycle_tel.power_mean_W))
        if a.verbose:
            prn.emit(cycle, "melt", workload.dtype_str, "gflops", val, tel_thread.get_iteration_telemetry(cycle))
        if not cool_gap_logged and len(records) >= MELT_RELOAD_SAMPLE_CYCLES:
            log.info(_cool_gap_line(tag, workload.cool_gap.path, _median_reload_ms(records),
                                    a.melt_cool_ms, workload.burst_ms_measured))
            cool_gap_logged = True

        settled, info = tracker.update(records, elapsed)
        if settled:
            settle_s = elapsed
            break
        if elapsed >= a.melt_max_duration:
            break
        if time.perf_counter() >= next_progress:
            log.info(_melt_progress_line(tag, elapsed, a.melt_max_duration, len(records), info,
                                         _trailing_window_power_range(records, a.melt_window_s)))
            next_progress += MELT_PROGRESS_INTERVAL_S
        cycle += 1
    if not cool_gap_logged:
        log.info(_cool_gap_line(tag, workload.cool_gap.path, _median_reload_ms(records),
                                a.melt_cool_ms, workload.burst_ms_measured))
    return _MeltRun(records, settled, settle_s, info)


def _prepare_melt_workload(a, dev, log, tag: str) -> _MeltWorkload:
    """Allocate operands, choose the cool gap, warm up and calibrate the burst."""
    dtype = getattr(torch, a.precision_melt)
    dtype_str = str(dtype).split(".")[-1]
    B, M, N, K = _melt_dims(a)

    log.info(f"{tag} Allocating tensors ({B}x{M}x{K} + {B}x{K}x{N}, {dtype_str})...")
    A = random_operand((B, M, K), dtype, dev)
    Bm = random_operand((B, K, N), dtype, dev)
    cool_gap = _make_melt_cool_gap(A, Bm, dev, log, tag)

    log.info(f"{tag} Warmup ({a.warmup} iterations)...")
    for _ in range(a.warmup):
        torch.matmul(A, Bm)
    ops_per_burst, ms_per_matmul = _calibrate_ops_per_burst(A, Bm, dev, a.melt_burst_ms)
    log.info(f"{tag} Calibrated burst ≈ {ops_per_burst * ms_per_matmul:.1f} ms = {ops_per_burst} matmuls "
             f"({ms_per_matmul:.2f} ms each, target {a.melt_burst_ms:g} ms)")
    too_small = _burst_too_small_warning(ops_per_burst, ms_per_matmul)
    if too_small:
        log.warning(f"{tag} {too_small}")
    return _MeltWorkload(A, Bm, cool_gap, ops_per_burst, ms_per_matmul, dtype_str)


def _melt_params(a, workload: _MeltWorkload) -> Dict[str, Any]:
    B, M, N, K = workload.dims
    return {
        'dtype': workload.dtype_str, 'batch': B, 'm': M, 'n': N, 'k': K,
        'burst_ms': a.melt_burst_ms, 'cool_ms': a.melt_cool_ms,
        'window_s': a.melt_window_s, 'bin_s': a.melt_bin_s, 'min_duration': a.melt_min_duration,
        'max_duration': a.melt_max_duration, 'plateau_cv_pct': a.melt_plateau_cv_pct,
        'settled_pct': a.melt_settled_pct, 'target_gflops': a.melt_target_gflops,
        'temp_slope_c_per_min': a.melt_temp_slope_c_per_min, 'temp_window_s': a.melt_temp_window_s,
        'temp_sibling_warn_c': a.melt_temp_sibling_warn_c,
    }


def _melt_outcome_fields(run: _MeltRun, workload: _MeltWorkload, window_s: float, cool_ms: float) -> Dict[str, Any]:
    """The ``MELT_RESULT_FIELDS`` added on top of the ``_log_summary`` dict."""
    records = run.records
    throttled_cycles = [r for r in records if r.thermal_throttled]
    reload_ms = _median_reload_ms(records)
    power_range = _trailing_window_power_range(records, window_s)
    start, end = _leading_window(records, window_s), _last_window(records, window_s)
    return {
        'settled': run.settled,
        'settle_s': round(run.settle_s, 3) if run.settle_s is not None else None,
        'cycles': len(records),
        'start_gflops': _mean_gflops(start),
        'plateau_gflops': _mean_gflops(end),
        'start_temp_C': _round_or_none(_mean_or_none([r.temp_mean_C for r in start]), 1),
        'end_temp_C': _round_or_none(_mean_or_none([r.temp_mean_C for r in end]), 1),
        'start_throttle_cycles': _throttled_cycles(start),
        'end_throttle_cycles': _throttled_cycles(end),
        'power_mean_W': _round_or_none(_mean_or_none([r.power_mean_W for r in records]), 1),
        'thermal_throttle_cycles': len(throttled_cycles),
        'last_throttle_s': round(throttled_cycles[-1].t_s, 3) if throttled_cycles else None,
        'ops_per_burst': workload.ops_per_burst,
        'burst_ms_measured': workload.burst_ms_measured,
        'reload_path': workload.cool_gap.path,
        'reload_ms_measured': round(reload_ms, 3),
        'duty_cycle_pct': round(_duty_cycle_pct(workload.burst_ms_measured, cool_ms, reload_ms), 1),
        'power_min_W': power_range[0] if power_range else None,
        'power_max_W': power_range[1] if power_range else None,
        'stop_reason': run.stop_info['reason'],
        'stop_rules_failed': list(run.stop_info['rules_failed']),
        'plateau_cv_pct': _round_or_none(run.stop_info.get('window_cv')),
        'cycle_cv_pct': _round_or_none(run.stop_info.get('cycle_cv_pct')),
        'temp_slope_c_per_min': _round_or_none(run.stop_info.get('temp_slope_c_per_min')),
        'window_temp_mean_C': _round_or_none(run.stop_info.get('window_temp_mean_C'), 1),
        'temp_mean_C': _round_or_none(_run_temp_mean(records), 1),
        'temp_max_C': _run_temp_max(records),
        'temp_sibling_delta_C': None,   # filled in by the multi-GPU parent, see _melt_sibling_temp_warnings
    }


def _run_temp_mean(records: List[MeltCycle]) -> Optional[float]:
    return _mean_or_none([r.temp_mean_C for r in records])


def _run_temp_max(records: List[MeltCycle]) -> Optional[float]:
    temps = [r.temp_max_C for r in records if r.temp_max_C is not None]
    return max(temps) if temps else None


def _round_or_none(value: Optional[float], digits: int = 3) -> Optional[float]:
    return round(value, digits) if value is not None else None


def melt_test(a, dev, log, tel, tel_thread, prn):
    """Melt mode: thermal-cycle a GPU with GEMM bursts until its TIM has settled.

    Follows the benchmark contract and reuses ``_log_summary``; the returned
    dict additionally carries ``MELT_RESULT_FIELDS`` (``settled``,
    ``settle_s``, ...) and per-cycle power/throttle data in
    ``iteration_telemetry``.
    """
    gpu_id = tel_thread.get_latest().get('device_id', '?')
    tag = f"[{device_label(dev, gpu_id)} {MELT_BENCHMARK_NAME}]"
    workload = None
    try:
        workload = _prepare_melt_workload(a, dev, log, tag)
        log.info(f"{tag} Cycling until settled (window {a.melt_window_s:g} s in {a.melt_bin_s:g} s bins, "
                 f"plateau CV ≤ {a.melt_plateau_cv_pct:g}%, "
                 f"≥ {a.melt_settled_pct:g}% of best, {_temp_rule_summary(a)}, "
                 f"min {a.melt_min_duration:g} s, max {a.melt_max_duration:g} s)...")

        tel_thread.clear_iteration_samples()
        tel_thread.set_active(True)
        start_time = time.perf_counter()
        run = _run_melt_cycles(a, dev, log, tel_thread, prn, workload, tag)
        runtime_s = time.perf_counter() - start_time
        tel_thread.set_active(False)

        if hasattr(tel, 'check_thermal_warnings'):
            tel.check_thermal_warnings(log, a.temp_warn_C, a.temp_critical_C, a.power_warn_pct)

        outcome = _melt_outcome_fields(run, workload, a.melt_window_s, a.melt_cool_ms)
        for level, line in _melt_verdict_lines(tag, outcome, runtime_s):
            log.log(level, line)

        baselines = getattr(a, '_hardware_baselines', None)
        perf = _log_summary(MELT_BENCHMARK_NAME, [r.gflops for r in run.records], "GFLOP/s", log, tel, dev,
                            _melt_params(a, workload), baselines, verbose=a.verbose,
                            skip_telemetry=a.skip_telemetry_first_n, tel_thread=tel_thread, runtime_s=runtime_s)
        perf.update(outcome)
        _attach_melt_trajectory(perf, run.records)
        tel_thread.clear_iteration_samples()   # no melt samples bleed into the next benchmark
        return perf
    except Exception as e:
        log.error(f"{tag} Failed: {e}")
        import traceback
        log.error(f"{tag} Traceback: {traceback.format_exc()}")
        return None
    finally:
        _release_melt_workload(workload, dev)


def _release_melt_workload(workload: Optional[_MeltWorkload], dev) -> None:
    """Drop the operands and the (possibly pinned) host mirror, then return cached device memory.

    ``workload.release()`` clears the tensor references held by the workload
    itself (the caller keeps only the workload object), so ``empty_cache()``
    really can hand the blocks back before the next benchmark allocates.
    """
    if workload is None:
        return
    workload.release()
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def convolution_test(a, dev, log, tel, tel_thread, prn):
    gpu_id = tel_thread.get_latest().get('device_id', '?')
    try:
        B, Ci, Co, H, W, K = (
            a.batch_count_convolution,
            a.in_channels,
            a.out_channels,
            a.height,
            a.width,
            a.kernel_size,
        )
        dtype = getattr(torch, a.precision_convolution)
        dtype_str = str(dtype).split(".")[-1]
        dev_lbl = device_label(dev, gpu_id)
        log.info(f"[{dev_lbl} Conv] Allocating tensors ({B}x{Ci}x{H}x{W})...")
        x = random_operand((B, Ci, H, W), dtype, dev)
        conv = torch.nn.Conv2d(Ci, Co, K).to(dev, dtype=dtype)
        log.info(f"[{dev_lbl} Conv] Warmup ({a.warmup} iterations)...")
        for _ in range(a.warmup):
            conv(x)
        log.info(f"[{dev_lbl} Conv] Starting timed iterations...")

        tel_thread.set_active(True)
        vals = []
        start_time = time.perf_counter()
        i = 0
        if a.duration:
            max_iters = a.max_iterations if a.max_iterations else float('inf')
        else:
            max_iters = a.max_iterations if a.max_iterations else a.inner_loop_convolution
        while i < max_iters and should_continue_iterations(a, i, vals, start_time):
            tel_thread.mark_iteration_start(i)
            with Timer(dev) as t:
                conv(x)
            tel_thread.mark_iteration_end(i)
            # t.elapsed is in ms, so (1000 * B) / ms = B / second = images/second
            val = 1000 * B / t.elapsed
            vals.append(val)
            if a.verbose:
                tel_data = tel_thread.get_iteration_telemetry(i)
                prn.emit(i, "conv", dtype_str, "img_s", val, tel_data)
            elif a.duration and (i + 1) % 10 == 0:
                elapsed = time.perf_counter() - start_time
                log.info(f"[{dev_lbl} Convolution] Progress: {i+1} iterations, {elapsed:.1f}s elapsed")
            elif not a.duration and (i + 1) % max(1, a.inner_loop_convolution // 4) == 0:
                log.info(f"[{dev_lbl} Convolution] Progress: {i+1}/{a.inner_loop_convolution} iterations")
            i += 1
        tel_thread.set_active(False)
        
        # Check for thermal warnings
        if hasattr(tel, 'check_thermal_warnings'):
            tel.check_thermal_warnings(log, a.temp_warn_C, a.temp_critical_C, a.power_warn_pct)
        params = {
            'dtype': dtype_str,
            'batch': B,
            'in_channels': Ci,
            'out_channels': Co,
            'height': H,
            'width': W,
            'kernel': K
        }
        baselines = getattr(a, '_hardware_baselines', None)
        return _log_summary("Convolution", vals, "img/s", log, tel, dev, params, baselines, verbose=a.verbose, skip_telemetry=a.skip_telemetry_first_n, tel_thread=tel_thread, runtime_s=time.perf_counter() - start_time)
    except Exception as e:
        dev_label_str = device_label(dev, gpu_id)
        log.error(f"[{dev_label_str} Convolution] Failed: {e}")
        import traceback
        log.error(f"[{dev_label_str} Convolution] Traceback: {traceback.format_exc()}")
        return None


def fft_test(a, dev, log, tel, tel_thread, prn):
    gpu_id = tel_thread.get_latest().get('device_id', '?')
    dev_lbl = device_label(dev, gpu_id)
    try:
        B, NX, NY, NZ = a.batch_count_fft, a.nx, a.ny, a.nz
        dtype = getattr(torch, a.precision_fft)
        dtype_str = str(dtype).split(".")[-1]

        # Probe the FFT on a tiny tensor first. torch.fft has no half-precision
        # kernels on CPU and ROCm (cuFFT on CUDA supports every dtype torch-hammer
        # offers), so skip gracefully instead of crashing mid-run.  (GitHub issue #45)
        try:
            torch.fft.fftn(torch.rand(2, 2, 2, device=dev, dtype=dtype))
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        except (RuntimeError, NotImplementedError, TypeError) as e:
            reason = " ".join(str(e).split())
            log.warning(f"[{dev_lbl} 3-D FFT] dtype {dtype_str} not supported for FFT on this device: {reason}; skipping")
            return skipped_benchmark("3D FFT", dtype_str, "GFLOP/s", f"dtype not supported for FFT on this device: {reason}")

        log.info(f"[{dev_lbl} FFT] Allocating tensors ({B}x{NX}x{NY}x{NZ})...")
        x = random_operand((B, NX, NY, NZ), dtype, dev)
        # FFT flops: 5*N*log2(N) per dimension - assumes power-of-2 for radix-2 FFT
        # Non-power-of-2 uses Bluestein/mixed-radix (formula is approximate)
        flops = 5 * B * NX * NY * NZ * (NX.bit_length() - 1)

        log.info(f"[{dev_lbl} FFT] Warmup ({a.warmup} iterations)...")
        for _ in range(a.warmup):
            torch.fft.fftn(x)
        log.info(f"[{dev_lbl} FFT] Starting timed iterations...")

        tel_thread.set_active(True)
        vals = []
        start_time = time.perf_counter()
        i = 0
        if a.duration:
            max_iters = a.max_iterations if a.max_iterations else float('inf')
        else:
            max_iters = a.max_iterations if a.max_iterations else a.inner_loop_fft
        while i < max_iters and should_continue_iterations(a, i, vals, start_time):
            tel_thread.mark_iteration_start(i)
            with Timer(dev) as t:
                torch.fft.fftn(x)
            tel_thread.mark_iteration_end(i)
            val = gflops(flops, t.elapsed)
            vals.append(val)
            if a.verbose:
                tel_data = tel_thread.get_iteration_telemetry(i)
                prn.emit(i, "fft3d", dtype_str, "gflops", val, tel_data)
            elif a.duration and (i + 1) % 10 == 0:
                elapsed = time.perf_counter() - start_time
                log.info(f"[{dev_lbl} 3-D FFT] Progress: {i+1} iterations, {elapsed:.1f}s elapsed")
            elif not a.duration and (i + 1) % max(1, a.inner_loop_fft // 4) == 0:
                log.info(f"[{dev_lbl} 3-D FFT] Progress: {i+1}/{a.inner_loop_fft} iterations")
            i += 1
        tel_thread.set_active(False)
        
        # Check for thermal warnings
        if hasattr(tel, 'check_thermal_warnings'):
            tel.check_thermal_warnings(log, a.temp_warn_C, a.temp_critical_C, a.power_warn_pct)
        params = {
            'dtype': dtype_str,
            'batch': B,
            'nx': NX,
            'ny': NY,
            'nz': NZ
        }
        baselines = getattr(a, '_hardware_baselines', None)
        return _log_summary("3D FFT", vals, "GFLOP/s", log, tel, dev, params, baselines, verbose=a.verbose, skip_telemetry=a.skip_telemetry_first_n, tel_thread=tel_thread, runtime_s=time.perf_counter() - start_time)
    except Exception as e:
        dev_label_str = device_label(dev, gpu_id)
        log.error(f"[{dev_label_str} 3-D FFT] Failed: {e}")
        import traceback
        log.error(f"[{dev_label_str} 3-D FFT] Traceback: {traceback.format_exc()}")
        return None


def einsum_test(a, dev, log, tel, tel_thread, prn):
    gpu_id = tel_thread.get_latest().get('device_id', '?')
    try:
        B, H, Q, D = a.batch_count_einsum, a.heads, a.seq_len, a.d_model
        dtype = getattr(torch, a.precision_einsum)
        dtype_str = str(dtype).split(".")[-1]
        dev_lbl = device_label(dev, gpu_id)

        log.info(f"[{dev_lbl} Einsum] Allocating tensors ({B}x{H}x{Q}x{D})...")
        q = random_operand((B, H, Q, D), dtype, dev)
        k = random_operand((B, H, Q, D), dtype, dev)
        flops = 2 * B * H * Q * Q * D

        log.info(f"[{dev_lbl} Einsum] Warmup ({a.warmup} iterations)...")
        for _ in range(a.warmup):
            torch.einsum("bhqd,bhkd->bhqk", q, k)
        log.info(f"[{dev_lbl} Einsum] Starting timed iterations...")

        tel_thread.set_active(True)
        vals = []
        start_time = time.perf_counter()
        i = 0
        if a.duration:
            max_iters = a.max_iterations if a.max_iterations else float('inf')
        else:
            max_iters = a.max_iterations if a.max_iterations else a.inner_loop_einsum
        while i < max_iters and should_continue_iterations(a, i, vals, start_time):
            tel_thread.mark_iteration_start(i)
            with Timer(dev) as t:
                torch.einsum("bhqd,bhkd->bhqk", q, k)
            tel_thread.mark_iteration_end(i)
            val = gflops(flops, t.elapsed)
            vals.append(val)
            if a.verbose:
                tel_data = tel_thread.get_iteration_telemetry(i)
                prn.emit(i, "einsum", dtype_str, "gflops", val, tel_data)
            elif a.duration and (i + 1) % 10 == 0:
                elapsed = time.perf_counter() - start_time
                log.info(f"[{dev_lbl} Einsum] Progress: {i+1} iterations, {elapsed:.1f}s elapsed")
            elif not a.duration and (i + 1) % max(1, a.inner_loop_einsum // 4) == 0:
                log.info(f"[{dev_lbl} Einsum] Progress: {i+1}/{a.inner_loop_einsum} iterations")
            i += 1
        tel_thread.set_active(False)
        
        # Check for thermal warnings
        if hasattr(tel, 'check_thermal_warnings'):
            tel.check_thermal_warnings(log, a.temp_warn_C, a.temp_critical_C, a.power_warn_pct)
        params = {
            'dtype': dtype_str,
            'batch': B,
            'heads': H,
            'seq_len': Q,
            'head_dim': D
        }
        baselines = getattr(a, '_hardware_baselines', None)
        return _log_summary("Einsum Attention", vals, "GFLOP/s", log, tel, dev, params, baselines, verbose=a.verbose, skip_telemetry=a.skip_telemetry_first_n, tel_thread=tel_thread, runtime_s=time.perf_counter() - start_time)
    except Exception as e:
        dev_label_str = device_label(dev, gpu_id)
        log.error(f"[{dev_label_str} Einsum] Failed: {e}")
        import traceback
        log.error(f"[{dev_label_str} Einsum] Traceback: {traceback.format_exc()}")
        return None


def memory_traffic_test(a, dev, log, tel, tel_thread, prn):
    gpu_id = tel_thread.get_latest().get('device_id', '?')
    dev_lbl = device_label(dev, gpu_id)
    try:
        N, ITR = a.memory_size, a.memory_iterations
        dtype = getattr(torch, a.precision_memory)
        dtype_str = str(dtype).split(".")[-1]

        log.info(f"[{dev_lbl} Memory] Allocating tensor ({N} elements)...")
        data = random_operand((N,), dtype, dev)
        log.info(f"[{dev_lbl} Memory] Starting {a.memory_pattern} pattern test...")
        
        # Define access pattern based on --memory-pattern
        pattern = a.memory_pattern
        if pattern == "random":
            # Random indexing - stresses memory system with unpredictable access
            def phase():
                idx = torch.randint(0, N, (N,), device=dev)
                data[idx] += data
            bytes_iter = data.element_size() * N * 2
        elif pattern == "streaming":
            # Sequential streaming - measures peak bandwidth with predictable access
            chunk_size = N // 100  # Process in chunks for better measurement
            def phase():
                for start in range(0, N, chunk_size):
                    end = min(start + chunk_size, N)
                    data[start:end] += 1.0
            bytes_iter = data.element_size() * N * 2  # Read + write
        elif pattern == "unit":
            # Unit-stride sequential - optimal for cache/coalescing
            def phase():
                data[:] = data[:] * 1.01 + 0.01
            bytes_iter = data.element_size() * N * 2
        else:
            log.error(f"Unknown memory pattern: {pattern}")
            return None

        tel_thread.set_active(True)
        vals = []
        start_time = time.perf_counter()
        i = 0
        if a.duration:
            max_iters = a.max_iterations if a.max_iterations else float('inf')
        else:
            max_iters = a.max_iterations if a.max_iterations else a.inner_loop_memory_traffic
        while i < max_iters and should_continue_iterations(a, i, vals, start_time):
            tel_thread.mark_iteration_start(i)
            with Timer(dev) as t:
                for _ in range(ITR):
                    phase()
            tel_thread.mark_iteration_end(i)
            val = bytes_iter * ITR / t.elapsed / 1e9
            vals.append(val)
            if a.verbose:
                tel_data = tel_thread.get_iteration_telemetry(i)
                prn.emit(i, "mem", dtype_str, "gb_s", val, tel_data)
            elif a.duration and (i + 1) % 10 == 0:
                elapsed = time.perf_counter() - start_time
                log.info(f"[{dev_lbl} Memory traffic] Progress: {i+1} iterations, {elapsed:.1f}s elapsed")
            elif not a.duration and (i + 1) % max(1, a.inner_loop_memory_traffic // 4) == 0:
                log.info(f"[{dev_lbl} Memory traffic] Progress: {i+1}/{a.inner_loop_memory_traffic} iterations")
            i += 1
        tel_thread.set_active(False)
        
        # Check for thermal warnings
        if hasattr(tel, 'check_thermal_warnings'):
            tel.check_thermal_warnings(log, a.temp_warn_C, a.temp_critical_C, a.power_warn_pct)
        params = {
            'dtype': dtype_str,
            'size': N,
            'pattern': pattern,
            'iterations': ITR
        }
        baselines = getattr(a, '_hardware_baselines', None)
        return _log_summary("Memory Traffic", vals, "GB/s", log, tel, dev, params, baselines, verbose=a.verbose, skip_telemetry=a.skip_telemetry_first_n, tel_thread=tel_thread, runtime_s=time.perf_counter() - start_time)
    except Exception as e:
        log.error(f"[{dev_lbl} Memory traffic] Failed: {e}")
        import traceback
        log.error(f"[{dev_lbl} Memory traffic] Traceback: {traceback.format_exc()}")
        return None


def laplacian_heat_equation(a, dev, log, tel, tel_thread, prn):
    gpu_id = tel_thread.get_latest().get('device_id', '?')
    dev_lbl = device_label(dev, gpu_id)
    try:
        N, steps = a.heat_grid_size, a.heat_time_steps
        dtype = getattr(torch, a.precision_heat)
        dtype_str = str(dtype).split(".")[-1]

        log.info(f"[{dev_lbl} Heat] Allocating grid ({N}x{N})...")
        u = random_operand((N, N), dtype, dev)
        coeff = a.alpha * a.delta_t
        log.info(f"[{dev_lbl} Heat] Starting simulation ({steps} time steps)...")

        tel_thread.set_active(True)
        vals = []
        start_time = time.perf_counter()
        i = 0
        max_iters = a.max_iterations if a.max_iterations else steps
        while i < max_iters and should_continue_iterations(a, i, vals, start_time):
            tel_thread.mark_iteration_start(i)
            with Timer(dev) as t:
                u_new = u.clone()
                u_new[1:-1, 1:-1] = (
                    u[1:-1, 1:-1]
                    + coeff
                    * (
                        u[2:, 1:-1]
                        + u[:-2, 1:-1]
                        + u[1:-1, 2:]
                        + u[1:-1, :-2]
                        - 4 * u[1:-1, 1:-1]
                    )
                )
                u = u_new
            tel_thread.mark_iteration_end(i)
            mlups = (N - 2) ** 2 / t.elapsed / 1e6
            vals.append(mlups)
            if a.verbose:
                tel_data = tel_thread.get_iteration_telemetry(i)
                prn.emit(i, "heat", dtype_str, "mlups", mlups, tel_data)
            elif a.duration and (i + 1) % 10 == 0:
                elapsed = time.perf_counter() - start_time
                log.info(f"[{dev_lbl} Heat Equation] Progress: {i+1} iterations, {elapsed:.1f}s elapsed")
            elif not a.duration and (i + 1) % max(1, steps // 4) == 0:
                log.info(f"[{dev_lbl} Heat Equation] Progress: {i+1}/{steps} time steps")
            i += 1
        tel_thread.set_active(False)
        
        # Check for thermal warnings
        if hasattr(tel, 'check_thermal_warnings'):
            tel.check_thermal_warnings(log, a.temp_warn_C, a.temp_critical_C, a.power_warn_pct)
        
        params = {
            'dtype': dtype_str,
            'grid_size': N,
            'time_steps': steps,
            'alpha': a.alpha,
            'delta_t': a.delta_t
        }
        baselines = getattr(a, '_hardware_baselines', None)
        return _log_summary("Heat Equation", vals, "MLUPS", log, tel, dev, params, baselines, verbose=a.verbose, skip_telemetry=a.skip_telemetry_first_n, tel_thread=tel_thread, runtime_s=time.perf_counter() - start_time)
    except Exception as e:
        log.error(f"[{dev_lbl} Heat Equation] Failed: {e}")
        import traceback
        log.error(f"[{dev_lbl} Heat Equation] Traceback: {traceback.format_exc()}")
        return None


def schrodinger_equation(a, dev, log, tel, tel_thread, prn):
    gpu_id = tel_thread.get_latest().get('device_id', '?')
    dev_lbl = device_label(dev, gpu_id)
    try:
        N, steps = a.schrodinger_grid_size, a.schrodinger_time_steps
        dx, dt, ħ, m = (
            a.schrodinger_delta_x,
            a.schrodinger_delta_t,
            a.schrodinger_hbar,
            a.schrodinger_mass,
        )
        dtype = getattr(torch, a.precision_schrodinger)
        dtype_str = str(dtype).split(".")[-1]

        # Probe the complex arithmetic this benchmark needs on a tiny tensor.
        # `1j * x` promotes real dtypes to a complex dtype whose kernel support
        # depends on the device and torch version (e.g. bfloat16 -> BComplex32
        # has no CUDA kernels on torch 2.14; float16 -> ComplexHalf has no CPU
        # exp). Skip gracefully instead of crashing mid-run.  (GitHub issue #43)
        try:
            xp = torch.linspace(-1, 1, 4, device=dev, dtype=dtype)
            ψp = torch.exp(-xp**2) * torch.exp(1j * xp)
            ψp += 0.1 * (-1j * ((ψp.roll(-1, 0) - 2 * ψp + ψp.roll(1, 0)) + ψp))
            complex_dtype_str = str(ψp.dtype).split(".")[-1]
            del xp, ψp
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        except (RuntimeError, NotImplementedError, TypeError) as e:
            reason = " ".join(str(e).split())
            log.warning(f"[{dev_lbl} Schrödinger Equation] dtype {dtype_str} not supported for complex wave-function "
                        f"arithmetic on this device: {reason}; skipping")
            return skipped_benchmark("Schrödinger Equation", dtype_str, "iter/s",
                                     f"dtype not supported for complex arithmetic on this device: {reason}")
        log.info(f"[{dev_lbl} Schrödinger Equation] Using complex dtype {complex_dtype_str} for wave function")

        log.info(f"[{dev_lbl} Schrödinger] Allocating grid ({N} points)...")
        x = torch.linspace(-10, 10, N, device=dev, dtype=dtype)
        ψ = torch.exp(-x**2) * torch.exp(1j * x)
        if a.schrodinger_potential == "harmonic":
            V = 0.5 * x**2
        else:
            V = torch.where(torch.abs(x) < 1, torch.tensor(0, dtype=dtype, device=dev), torch.tensor(10, dtype=dtype, device=dev))

        Ck, Cv = -1j * ħ / (2 * m * dx**2), -1j * dt / ħ
        log.info(f"[{dev_lbl} Schrödinger] Starting simulation ({steps} time steps)...")

        tel_thread.set_active(True)
        vals = []
        start_time = time.perf_counter()
        i = 0
        max_iters = a.max_iterations if a.max_iterations else steps
        while i < max_iters and should_continue_iterations(a, i, vals, start_time):
            tel_thread.mark_iteration_start(i)
            with Timer(dev) as t:
                lap = (ψ.roll(-1, 0) - 2 * ψ + ψ.roll(1, 0)) / dx**2
                ψ += dt * (Ck * lap + Cv * V * ψ)
            tel_thread.mark_iteration_end(i)
            iter_per_sec = 1.0 / t.elapsed
            vals.append(iter_per_sec)
            if a.verbose:
                tel_data = tel_thread.get_iteration_telemetry(i)
                prn.emit(i, "schrod", dtype_str, "iter/s", iter_per_sec, tel_data)
            elif a.duration and (i + 1) % 10 == 0:
                elapsed = time.perf_counter() - start_time
                log.info(f"[{dev_lbl} Schrödinger Equation] Progress: {i+1} iterations, {elapsed:.1f}s elapsed")
            elif not a.duration and (i + 1) % max(1, steps // 4) == 0:
                log.info(f"[{dev_lbl} Schrödinger Equation] Progress: {i+1}/{steps} time steps")
            i += 1
        tel_thread.set_active(False)
        
        # Check for thermal warnings
        if hasattr(tel, 'check_thermal_warnings'):
            tel.check_thermal_warnings(log, a.temp_warn_C, a.temp_critical_C, a.power_warn_pct)
        
        params = {
            'dtype': dtype_str,
            'grid_size': N,
            'time_steps': steps,
            'potential': a.schrodinger_potential
        }
        baselines = getattr(a, '_hardware_baselines', None)
        return _log_summary("Schrödinger Equation", vals, "iter/s", log, tel, dev, params, baselines, verbose=a.verbose, skip_telemetry=a.skip_telemetry_first_n, tel_thread=tel_thread, runtime_s=time.perf_counter() - start_time)
    except Exception as e:
        log.error(f"[{dev_lbl} Schrödinger Equation] Failed: {e}")
        import traceback
        log.error(f"[{dev_lbl} Schrödinger Equation] Traceback: {traceback.format_exc()}")
        return None


def atomic_contention_test(a, dev, log, tel, tel_thread, prn):
    """Stress L2 cache atomic units with high-contention scatter_add operations.
    
    This test creates contention by having many threads repeatedly update 
    a small target array, stressing atomic operations and L2 cache.
    """
    gpu_id = tel.read().get('device_id', tel_thread.get_latest().get('device_id', '?'))
    dev_lbl = device_label(dev, gpu_id)
    try:
        N = a.atomic_target_size
        num_updates = a.atomic_num_updates
        dtype = getattr(torch, a.precision_atomic)
        dtype_str = str(dtype).split(".")[-1]
        
        # Check dtype support for scatter_add_
        # scatter_add_ supports: float16, bfloat16, float32, float64 (no complex, no int)
        supported_dtypes = {torch.float16, torch.bfloat16, torch.float32, torch.float64}
        if dtype not in supported_dtypes:
            log.warning(f"[{dev_lbl} Atomic Contention] dtype {dtype_str} not supported for scatter_add_, skipping")
            return None
        
        # Test if dtype is actually available on this device
        try:
            test_tensor = torch.zeros(10, device=dev, dtype=dtype)
            test_idx = torch.zeros(10, device=dev, dtype=torch.long)
            test_src = torch.ones(10, device=dev, dtype=dtype)
            test_tensor.scatter_add_(0, test_idx, test_src)
            del test_tensor, test_idx, test_src
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        except (RuntimeError, TypeError) as e:
            log.warning(f"[{dev_lbl} Atomic Contention] dtype {dtype_str} not supported on this device: {e}")
            return None
        
        # Estimate memory requirements before allocation
        bytes_per_elem = dtype.itemsize if hasattr(dtype, 'itemsize') else 4
        est_target_mb = N * bytes_per_elem / 1024**2
        est_indices_mb = num_updates * 8 / 1024**2  # int64 indices
        est_src_mb = num_updates * bytes_per_elem / 1024**2
        est_total_mb = est_target_mb + est_indices_mb + est_src_mb
        
        if dev.type == "cuda":
            try:
                free_mb = torch.cuda.mem_get_info(dev.index if dev.index is not None else 0)[0] / 1024**2
                if est_total_mb * 1.2 > free_mb:  # 20% safety margin
                    log.warning(f"[{dev_lbl} Atomic Contention] Estimated memory {est_total_mb:.0f}MB exceeds available {free_mb:.0f}MB, skipping")
                    return None
            except Exception as e:
                log.debug(f"[{dev_lbl} Atomic Contention] Could not check memory: {e}")
        
        # Target tensor (small to maximize contention)
        log.info(f"[{dev_lbl} Atomic] Allocating tensors ({N} target, {num_updates} updates)...")
        target = torch.zeros(N, device=dev, dtype=dtype)
        
        # Index tensor - many threads hitting same locations (high contention)
        # All indices point to a small range to maximize atomic contention
        contention_range = min(N, a.atomic_contention_range)  # Configurable contention range
        indices = torch.randint(0, contention_range, (num_updates,), device=dev)
        src = torch.ones(num_updates, device=dev, dtype=dtype)
        
        log.info(f"[{dev_lbl} Atomic] Starting: {num_updates} updates to {N} element target (contention range: {contention_range})")
        
        # Warmup
        log.info(f"[{dev_lbl} Atomic] Warmup ({a.warmup} iterations)...")
        for _ in range(a.warmup):
            target.zero_()
            target.scatter_add_(0, indices, src)
            if dev.type == "cuda":
                torch.cuda.synchronize()
        log.info(f"[{dev_lbl} Atomic] Starting timed iterations...")
        
        tel_thread.set_active(True)
        vals = []
        start_time = time.perf_counter()
        i = 0
        max_iters = a.max_iterations if a.max_iterations else a.inner_loop_atomic
        
        while i < max_iters and should_continue_iterations(a, i, vals, start_time):
            tel_thread.mark_iteration_start(i)
            target.zero_()
            with Timer(dev) as t:
                target.scatter_add_(0, indices, src)
            tel_thread.mark_iteration_end(i)
            
            # Measure atomic ops per second (millions)
            mops = num_updates / t.elapsed / 1e6
            vals.append(mops)
            
            if a.verbose:
                tel_data = tel_thread.get_iteration_telemetry(i)
                prn.emit(i, "atomic", dtype_str, "mops", mops, tel_data)
            elif a.duration and (i + 1) % 10 == 0:
                elapsed = time.perf_counter() - start_time
                log.info(f"[{dev_lbl} Atomic Contention] Progress: {i+1} iterations, {elapsed:.1f}s elapsed")
            i += 1
        
        tel_thread.set_active(False)
        
        # Check for thermal warnings
        if hasattr(tel, 'check_thermal_warnings'):
            tel.check_thermal_warnings(log, a.temp_warn_C, a.temp_critical_C, a.power_warn_pct)
        
        params = {
            'dtype': dtype_str,
            'target_size': N,
            'num_updates': num_updates,
            'contention_range': contention_range
        }
        baselines = getattr(a, '_hardware_baselines', None)
        return _log_summary("Atomic Contention", vals, "Mops/s", log, tel, dev, params, baselines, 
                           verbose=a.verbose, skip_telemetry=a.skip_telemetry_first_n, tel_thread=tel_thread, runtime_s=time.perf_counter() - start_time)
    except Exception as e:
        log.error(f"[{dev_lbl} Atomic Contention] Failed: {e}")
        import traceback
        log.error(f"[{dev_lbl} Atomic Contention] Traceback: {traceback.format_exc()}")
        return None


def sparse_mm_test(a, dev, log, tel, tel_thread, prn):
    """Sparse matrix multiplication stress test (SpMM).
    
    Tests sparse tensor core performance with COO format sparse matrices.
    Important for GNN workloads and sparse transformer patterns.
    """
    gpu_id = tel.read().get('device_id', tel_thread.get_latest().get('device_id', '?'))
    dev_lbl = device_label(dev, gpu_id)
    try:
        M, N, K = a.sparse_m, a.sparse_n, a.sparse_k
        density = a.sparse_density
        dtype = getattr(torch, a.precision_sparse)
        dtype_str = str(dtype).split(".")[-1]
        
        # Calculate bytes per element
        dtype_bytes = {'float16': 2, 'bfloat16': 2, 'float32': 4, 'float64': 8}
        bytes_per_elem = dtype_bytes.get(dtype_str, 4)
        
        # Estimate memory requirements before allocating
        nnz = max(1, int(M * K * density))
        sparse_mem = nnz * (bytes_per_elem + 16)  # values + 2x int64 indices
        dense_mem = K * N * bytes_per_elem  # Dense B matrix
        output_mem = M * N * bytes_per_elem  # Output C matrix
        total_est_mb = (sparse_mem + dense_mem + output_mem) / 1024**2
        
        # Check available memory
        if dev.type == "cuda":
            try:
                free_mb = torch.cuda.mem_get_info(dev.index if dev.index is not None else 0)[0] / 1024**2
                if total_est_mb > free_mb * 0.90:  # 90% of free memory
                    log.error(f"[{dev_lbl} Sparse MM] Estimated memory {total_est_mb:.0f}MB exceeds available {free_mb:.0f}MB, skipping")
                    log.error(f"[{dev_lbl} Sparse MM] Try smaller sizes: --sparse-m/n/k or use --stress-test for auto-sizing")
                    return None
            except Exception as e:
                log.warning(f"[{dev_lbl} Sparse MM] Could not check memory: {e}")
        
        log.info(f"[{dev_lbl} Sparse MM] Estimated memory: {total_est_mb:.0f}MB (sparse:{sparse_mem/1024**2:.0f} + dense:{dense_mem/1024**2:.0f} + output:{output_mem/1024**2:.0f})")
        
        # Check dtype support for sparse operations
        # torch.sparse.mm supports: float32, float64 (limited support for float16/bfloat16)
        supported_dtypes = {torch.float32, torch.float64}
        # Try to extend support for half precision if available
        if dtype in {torch.float16, torch.bfloat16}:
            try:
                # Test if sparse ops work with this dtype
                test_indices = torch.tensor([[0, 1], [0, 1]], device=dev)
                test_values = torch.tensor([1.0, 1.0], device=dev, dtype=dtype)
                test_sparse = torch.sparse_coo_tensor(test_indices, test_values, (2, 2)).coalesce()
                test_dense = torch.ones(2, 2, device=dev, dtype=dtype)
                _ = torch.sparse.mm(test_sparse, test_dense)
                del test_sparse, test_dense, test_indices, test_values
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                supported_dtypes.add(dtype)  # It works!
            except (RuntimeError, TypeError):
                pass  # dtype not supported
        
        if dtype not in supported_dtypes:
            log.warning(f"[{dev_lbl} Sparse MM] dtype {dtype_str} not supported for sparse operations, skipping")
            return None
        
        log.info(f"[{dev_lbl} Sparse MM] Creating {M}x{K} sparse matrix with {density*100:.1f}% density ({nnz} non-zeros)")
        
        # Create sparse matrix in COO format
        log.info(f"[{dev_lbl} Sparse MM] Allocating index tensors...")
        row_indices = torch.randint(0, M, (nnz,), device=dev)
        col_indices = torch.randint(0, K, (nnz,), device=dev)
        indices = torch.stack([row_indices, col_indices])
        log.info(f"[{dev_lbl} Sparse MM] Allocating value tensor...")
        # CPU sparse.mm runs on one thread, which pays for every remote page: keep its operands local
        values = random_operand((nnz,), dtype, dev, spread=False)
        
        log.info(f"[{dev_lbl} Sparse MM] Creating sparse COO tensor...")
        sparse_A = torch.sparse_coo_tensor(indices, values, (M, K))
        log.info(f"[{dev_lbl} Sparse MM] Coalescing sparse tensor (this may take a while)...")
        sparse_A = sparse_A.coalesce()
        
        # Dense matrix B
        log.info(f"[{dev_lbl} Sparse MM] Allocating dense B matrix ({K}x{N})...")
        dense_B = random_operand((K, N), dtype, dev, spread=False)
        
        # Actual nnz after coalesce (duplicates removed)
        actual_nnz = sparse_A._nnz()
        
        log.info(f"[{dev_lbl} Sparse MM] Starting: ({M}x{K}) sparse @ ({K}x{N}) dense, nnz={actual_nnz}")
        
        # Warmup
        log.info(f"[{dev_lbl} Sparse MM] Starting warmup ({a.warmup} iterations)...")
        for wi in range(a.warmup):
            log.info(f"[{dev_lbl} Sparse MM] Warmup iteration {wi+1}/{a.warmup}...")
            _ = torch.sparse.mm(sparse_A, dense_B)
            if dev.type == "cuda":
                torch.cuda.synchronize()
        log.info(f"[{dev_lbl} Sparse MM] Warmup complete, starting timed iterations...")
        
        # Effective FLOPS: 2 * nnz * N (each non-zero contributes 2 ops per output column)
        flops = 2 * actual_nnz * N
        
        tel_thread.set_active(True)
        vals = []
        start_time = time.perf_counter()
        i = 0
        max_iters = a.max_iterations if a.max_iterations else a.inner_loop_sparse
        
        while i < max_iters and should_continue_iterations(a, i, vals, start_time):
            tel_thread.mark_iteration_start(i)
            with Timer(dev) as t:
                _ = torch.sparse.mm(sparse_A, dense_B)
            tel_thread.mark_iteration_end(i)
            
            val = gflops(flops, t.elapsed)
            vals.append(val)
            
            if a.verbose:
                tel_data = tel_thread.get_iteration_telemetry(i)
                prn.emit(i, "sparse_mm", dtype_str, "gflops", val, tel_data)
            elif a.duration and (i + 1) % 10 == 0:
                elapsed = time.perf_counter() - start_time
                log.info(f"[{dev_lbl} Sparse MM] Progress: {i+1} iterations, {elapsed:.1f}s elapsed")
            i += 1
        
        tel_thread.set_active(False)
        
        # Check for thermal warnings
        if hasattr(tel, 'check_thermal_warnings'):
            tel.check_thermal_warnings(log, a.temp_warn_C, a.temp_critical_C, a.power_warn_pct)
        
        params = {
            'dtype': dtype_str,
            'm': M,
            'n': N,
            'k': K,
            'density': density,
            'nnz': actual_nnz
        }
        baselines = getattr(a, '_hardware_baselines', None)
        return _log_summary("Sparse MM", vals, "GFLOP/s", log, tel, dev, params, baselines,
                           verbose=a.verbose, skip_telemetry=a.skip_telemetry_first_n, tel_thread=tel_thread, runtime_s=time.perf_counter() - start_time)
    except Exception as e:
        log.error(f"[{dev_lbl} Sparse MM] Failed: {e}")
        import traceback
        log.error(f"[{dev_lbl} Sparse MM] Traceback: {traceback.format_exc()}")
        return None


# ───────────────────────────────────────────────────────────────────────
# 6.  CLI & LOGGING  ───────────────────────────────────────────────────
def load_config(config_path):
    """Load YAML configuration file."""
    if not YAML_AVAILABLE:
        print("Error: PyYAML is not installed. Install with: pip install pyyaml")
        sys.exit(1)
    
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)
    except yaml.YAMLError as e:
        print(f"Error parsing YAML config: {e}")
        sys.exit(1)


def _config_get(bench_config, *keys, default=None):
    """Look up a value in a benchmark config dict, trying multiple key names in order.
    
    Supports both short generic keys (e.g., 'precision', 'batch_count') and
    full argparse attribute names (e.g., 'precision_gemm', 'batch_count_gemm').
    Returns the value from the first key found, or default if none match.
    """
    for key in keys:
        if key in bench_config:
            return bench_config[key]
    return default


# YAML ``name: melt`` keys (without the melt_ prefix) -> args attribute
_MELT_CONFIG_KEYS = {
    'precision': 'precision_melt',
    'm': 'melt_m',
    'n': 'melt_n',
    'k': 'melt_k',
    'batch_count': 'melt_batch_count',
    'burst_ms': 'melt_burst_ms',
    'cool_ms': 'melt_cool_ms',
    'max_duration': 'melt_max_duration',
    'min_duration': 'melt_min_duration',
    'window_s': 'melt_window_s',
    'bin_s': 'melt_bin_s',
    'plateau_cv_pct': 'melt_plateau_cv_pct',
    'settled_pct': 'melt_settled_pct',
    'target_gflops': 'melt_target_gflops',
    'temp_slope_c_per_min': 'melt_temp_slope_c_per_min',
    'temp_window_s': 'melt_temp_window_s',
    'temp_sibling_warn_c': 'melt_temp_sibling_warn_c',
}


def _apply_melt_config(args, bench_config):
    """Copy a ``name: melt`` entry onto args; short keys and full attribute names both work."""
    for short_key, attr_name in _MELT_CONFIG_KEYS.items():
        setattr(args, attr_name, _config_get(bench_config, short_key, attr_name,
                                             default=getattr(args, attr_name)))


# Settings a YAML batched_gemm entry may change; they are saved before the entry runs and restored after.
_GEMM_CONFIG_ATTRS = ('precision_gemm', 'gemm_scaling', 'gemm_seed', 'batch_count_gemm', 'm', 'n', 'k',
                      'batched_gemm_TF32_mode', 'inner_loop_batched_gemm')


def _gemm_config_values(bench_config, args) -> Dict[str, Any]:
    """Return the settings a YAML batched_gemm entry asks for, keyed by args attribute name.

    Precision, scaling and TF32 mode come only from the entry; if it leaves them out they are
    float32, TensorWise and off. Seed, sizes and iteration count fall back to the command line.
    """
    return {
        'precision_gemm': _config_get(bench_config, 'precision', 'precision_gemm', default='float32'),
        'gemm_scaling': _config_get(bench_config, 'scaling', 'gemm_scaling', default=DEFAULT_GEMM_SCALING),
        'gemm_seed': _config_get(bench_config, 'seed', 'gemm_seed', default=_gemm_seed_arg(args)),
        'batch_count_gemm': _config_get(bench_config, 'batch_count', 'batch_count_gemm', default=args.batch_count_gemm),
        'm': _config_get(bench_config, 'm', default=args.m),
        'n': _config_get(bench_config, 'n', default=args.n),
        'k': _config_get(bench_config, 'k', default=args.k),
        'batched_gemm_TF32_mode': _config_get(bench_config, 'tf32_mode', 'batched_gemm_TF32_mode', default=False),
        'inner_loop_batched_gemm': _config_get(bench_config, 'inner_loop', 'inner_loop_batched_gemm',
                                               default=args.inner_loop_batched_gemm),
    }


def _apply_gemm_config(args, bench_config):
    for attr_name, value in _gemm_config_values(bench_config, args).items():
        setattr(args, attr_name, value)


def _gemm_settings_problem(settings) -> Optional[str]:
    """Return the first problem with the GEMM settings, or None.

    Checks precision, scaling, TF32 mode, seed and matrix shape. The shape is not checked
    under --stress-test, which picks its own sizes.
    """
    problem = gemm_option_problem(settings.precision_gemm, settings.gemm_scaling,
                                  bool(settings.batched_gemm_TF32_mode))
    if problem is None:
        problem = gemm_seed_problem(_gemm_seed_arg(settings))
    if problem is None and not settings.stress_test:
        problem = low_precision_shape_problem(settings.precision_gemm, settings.gemm_scaling,
                                              settings.m, settings.n, settings.k)
    return problem


def _gemm_config_problem(bench_config, args) -> Optional[str]:
    settings = argparse.Namespace(**_gemm_config_values(bench_config, args), stress_test=args.stress_test)
    return _gemm_settings_problem(settings)


def _validate_gemm_args(parser, args) -> None:
    """Stop with a usage error if the GEMM options do not work together, before any GPU work starts."""
    problem = _gemm_settings_problem(args)
    if problem:
        parser.error(problem)


def _gemm_dry_run_line(args) -> str:
    bytes_per_elem = DTYPE_BYTES.get(args.precision_gemm, 4)
    batch, m, n, k = args.batch_count_gemm, args.m, args.n, args.k
    tensor_mb = (batch * m * k + batch * k * n) * bytes_per_elem / 1024**2
    label = gemm_dtype_label(args.precision_gemm, args.gemm_scaling)
    return f"  - Batched GEMM: {batch}x{m}x{n}x{k} ({label}) ~{tensor_mb:.1f}MB"


@functools.lru_cache(maxsize=None)
def _reference_parser():
    """A parser built once, used only to introspect flag definitions and defaults."""
    return build_parser()


def _parser_default(arg_name):
    return _reference_parser().get_default(arg_name)


def _yaml_name(option_string):
    """'--no-cpu-affinity' -> 'no_cpu_affinity' (the spelling used as a YAML key)."""
    return option_string.lstrip('-').replace('-', '_')


@functools.lru_cache(maxsize=None)
def _boolean_arg_info():
    """Map YAML key spellings to argparse destinations for every store_true/store_false flag.

    Returns ``(positive_names, negated_names)``. A store_true option such as
    ``--cpu-affinity`` yields ``positive_names['cpu_affinity'] == 'cpu_affinity'``;
    a store_false option such as ``--no-cpu-affinity`` (dest ``cpu_affinity``) yields
    ``negated_names['no_cpu_affinity'] == 'cpu_affinity'``. Derived from the parser so
    the set of recognised flags can never drift from the CLI definitions.
    """
    positive_names = {}
    negated_names = {}
    for action in _reference_parser()._actions:
        if isinstance(action, argparse._StoreTrueAction):
            names = positive_names
        elif isinstance(action, argparse._StoreFalseAction):
            names = negated_names
        else:
            continue
        for option_string in action.option_strings:
            names[_yaml_name(option_string)] = action.dest
    return positive_names, negated_names


def _is_boolean_setting(arg_name):
    positive_names, negated_names = _boolean_arg_info()
    return arg_name in positive_names or arg_name in negated_names


def _cli_set(dest, cli_args_set):
    """True if the CLI set *dest* under any spelling, positive (--x) or negated (--no-x)."""
    positive_names, negated_names = _boolean_arg_info()
    spellings = dict(positive_names, **negated_names)
    return any(name in cli_args_set for name, mapped_dest in spellings.items() if mapped_dest == dest)


def _apply_boolean_setting(args, arg_name, value, cli_args_set):
    """Apply a YAML boolean flag: the explicit value wins unless the CLI set that flag.

    A negated spelling (``no_cpu_affinity: true``) inverts the value and lands on the
    positive destination (``args.cpu_affinity = False``).
    """
    positive_names, negated_names = _boolean_arg_info()
    if arg_name in negated_names:
        dest, effective_value = negated_names[arg_name], not bool(value)
    else:
        dest, effective_value = positive_names[arg_name], bool(value)
    if not _cli_set(dest, cli_args_set):
        setattr(args, dest, effective_value)


_RUNTIME_SETTING_NAMES = ('duration', 'min_iterations', 'max_iterations',
                          'temp_warn_C', 'temp_critical_C', 'power_warn_pct',
                          'outlier_threshold_pct', 'efficiency_warn_pct')
_GLOBAL_RUNTIME_SETTING_NAMES = ('duration', 'min_iterations', 'max_iterations')


def _apply_runtime_setting(args, arg_name, value, cli_args_set):
    """Apply one runtime setting (duration, iteration bounds, thresholds) from YAML.

    The YAML value is used only when the CLI did not set the flag and the current
    value is still unset or still the parser default.
    """
    if not hasattr(args, arg_name) or arg_name in cli_args_set:
        return
    current = getattr(args, arg_name)
    if current is None:
        setattr(args, arg_name, value)
    elif arg_name in _RUNTIME_SETTING_NAMES and current == _parser_default(arg_name):
        setattr(args, arg_name, value)


def _melt_first(benchmark_list, melt_flag):
    """Return ``(ordered_list, changed)`` with the melt entry first.

    Melt (TIM settling) must precede characterization so the GPU is settled
    before anything is measured.  A ``name: melt`` entry found later in the
    list is hoisted; ``--melt`` / ``global: melt: true`` without an entry
    injects a default one.  ``changed`` tells the caller to log the reorder.
    """
    melt_entries = [b for b in benchmark_list if b.get('name') == 'melt']
    others = [b for b in benchmark_list if b.get('name') != 'melt']
    if not melt_entries:
        if not melt_flag:
            return list(benchmark_list), False
        return [{'name': 'melt'}] + others, True
    ordered = melt_entries + others
    return ordered, ordered != list(benchmark_list)


def apply_config_to_args(args, config):
    """Apply configuration file settings to args namespace. CLI args take precedence."""
    if not config:
        return args
    
    # Detect which args were explicitly set on CLI by checking sys.argv
    import sys
    cli_args_set = set()
    for arg in sys.argv[1:]:
        if arg.startswith('--'):
            cli_args_set.add(arg.lstrip('-').replace('-', '_'))
    
    # Apply global settings if not overridden by CLI
    global_settings = config.get('global', {})
    for key, value in global_settings.items():
        arg_name = key.replace('-', '_')
        # Skip if explicitly set on CLI
        if arg_name in cli_args_set:
            continue
        # Special case: if --verbose-file-only is set on CLI, don't apply verbose from YAML
        if arg_name == 'verbose' and 'verbose_file_only' in cli_args_set:
            continue
        if _is_boolean_setting(arg_name):
            _apply_boolean_setting(args, arg_name, value, cli_args_set)
            continue
        if arg_name in _GLOBAL_RUNTIME_SETTING_NAMES:
            _apply_runtime_setting(args, arg_name, value, cli_args_set)
            continue
        # Only apply if CLI didn't set it (i.e., still at default)
        if hasattr(args, arg_name):
            current = getattr(args, arg_name)
            # Check if this looks like a default value that wasn't explicitly set
            if arg_name in ['warmup'] and current == 10:  # Default warmup
                setattr(args, arg_name, value)
            elif arg_name in ['log_file', 'log_dir', 'temp_dir', 'csv_output'] and not current:
                setattr(args, arg_name, value)
    
    # Apply runtime settings (duration, iterations, thresholds)
    runtime_settings = config.get('runtime', {})
    for key, value in runtime_settings.items():
        _apply_runtime_setting(args, key.replace('-', '_'), value, cli_args_set)
    
    # Store benchmark list for multiple invocations
    benchmarks = config.get('benchmarks', [])
    benchmark_list = []
    valid_benchmark_names = {'batched_gemm', 'convolution', 'fft', 'einsum', 'memory_traffic', 'heat_equation', 'schrodinger', 'atomic_contention', 'sparse_mm', 'melt'}
    
    for idx, bench_config in enumerate(benchmarks):
        if not bench_config.get('enabled', True):
            continue
        
        # Validate benchmark name
        bench_name = bench_config.get('name', '')
        if bench_name not in valid_benchmark_names:
            print(f"WARNING: Config benchmark #{idx+1} has invalid name '{bench_name}'. Valid names: {', '.join(sorted(valid_benchmark_names))}")
            print(f"         This benchmark will be skipped during execution.")
        elif bench_name == 'batched_gemm':
            problem = _gemm_config_problem(bench_config, args)
            if problem:
                print(f"Error: Config benchmark #{idx+1} (batched_gemm): {problem}")
                sys.exit(1)
        
        benchmark_list.append(bench_config)
    
    # Store the benchmark list in args
    args.benchmark_list = benchmark_list if benchmark_list else None
    
    # If config has benchmarks section, disable CLI benchmark flags
    # (config benchmarks take precedence over CLI flags to avoid duplication)
    if benchmark_list:
        args.batched_gemm = False
        args.convolution = False
        args.fft = False
        args.einsum = False
        args.memory_traffic = False
        args.heat_equation = False
        args.schrodinger = False
        print(f"Config file specifies {len(benchmark_list)} benchmark(s). CLI benchmark flags disabled.")
    
    # Final override: if --verbose-file-only was set on CLI, ensure verbose stays False
    # (it will be set to True in init_logging() but only for logging level, not stdout)
    if 'verbose_file_only' in cli_args_set and args.verbose_file_only:
        args.verbose = False
    
    return args


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Help formatter that adds "(default: X)" only when the help text does not already mention a default."""

    def _get_help_string(self, action):
        if action.help and "default" in action.help.lower():
            return action.help
        return super()._get_help_string(action)


def build_parser():
    p = argparse.ArgumentParser("TORCH-HAMMER", formatter_class=_HelpFormatter)
    precision_choices = list(STANDARD_PRECISIONS)
    # global
    p.add_argument("--banner", action="store_true", help="Show ASCII banner at startup")
    # Easter egg: --forge is a hidden flag (not shown in help) for animated banner
    p.add_argument("--forge", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--config", type=str, help="Path to YAML configuration file")
    p.add_argument("--list-profiles", action="store_true", help="List available configuration profiles and exit")
    p.add_argument("--no-log", action="store_true")
    p.add_argument("--log-file", type=str)
    p.add_argument("--log-dir", type=str, help="Directory for per-GPU log files (multi-GPU only)")
    p.add_argument("--temp-dir", type=str, help="Directory for temp files (multi-GPU result collection). Falls back to TORCH_HAMMER_TEMP_DIR env var, then system temp.")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--verbose-file-only", action="store_true", help="With --verbose and --log-file/--log-dir, suppress stdout (file only)")
    p.add_argument("--compact", action="store_true", help="Machine-readable CSV output to stdout (one row per benchmark). Suppresses normal log chatter. Combine with --verbose for extra telemetry columns.")
    p.add_argument("--syslog", action="store_true", help="Write structured key=value benchmark results to syslog. Severity is auto-derived from --temp-warn-C, --temp-critical-C, --efficiency-warn-pct thresholds.")
    p.add_argument("--syslog-dmesg", action="store_true", help="Also write to /dev/kmsg for kernel ring-buffer correlation (requires --syslog, requires root or CAP_SYSLOG; Linux only).")
    p.add_argument("--dry-run", action="store_true", help="Show configuration and exit without running benchmarks")
    p.add_argument("--repeats", type=int, default=1, help="Number of times to repeat the entire benchmark suite")
    p.add_argument("--repeat-delay", type=float, default=0, help="Delay in seconds between repeats (for thermal stabilization)")
    p.add_argument("--stress-test", action="store_true", help="Automatically calculate maximum stress parameters based on available memory")
    p.add_argument("--shuffle", action="store_true", help="Randomize benchmark execution order")
    p.add_argument("--device-index", type=int, default=0, help="Single GPU index (ignored if --all-gpus or --gpu-list)")
    p.add_argument("--all-gpus", action="store_true", help="Run on all available GPUs")
    p.add_argument("--gpu-list", type=str, help="Comma-separated GPU indices (e.g., '0,2,3')")
    p.add_argument("--cpu-affinity", action="store_true", default=True, help="Enable NUMA-aware CPU binding (default: enabled)")
    p.add_argument("--no-cpu-affinity", action="store_false", dest="cpu_affinity", help="Disable NUMA-aware CPU binding (binding is on by default)")
    p.add_argument("--no-cpu-interleave", action="store_false", dest="cpu_interleave",
                   help="CPU runs: don't interleave memory across the run's NUMA nodes (default: interleave)")
    p.add_argument("--cpu-gpu-map", type=str, help="Manual CPU-GPU mapping (e.g., '0:0-15,1:16-31')")
    p.add_argument("--cpu-list", type=str, help="CPU cores for CPU-only mode (e.g., '0-23,48-71' or 'all'). Default: all physical cores")
    p.add_argument("--parent-cpu", type=int, default=None, help="Pin parent process to specific CPU core (default: last core of first NUMA node, -1 to disable)")
    p.add_argument("--startup-delay-per-gpu", type=float, default=0, help="Staggered startup delay in seconds per GPU (GPU N waits N*delay seconds). Helps avoid ROCm memory allocator contention.")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--skip-telemetry-first-n", type=int, default=10, help="Skip first N telemetry readings when calculating statistics (default: 10)")
    p.add_argument("--telemetry-interval-ms", type=int, default=100, help="Telemetry polling interval in milliseconds (default: 100). Higher values reduce telemetry resolution but may improve performance on some systems.")
    p.add_argument("--no-telemetry-thread", action="store_true", help="Disable background telemetry thread entirely (for debugging performance issues)")
    p.add_argument("--duration", type=float, help="Run for specified duration in seconds (overrides iteration counts)")
    p.add_argument("--min-iterations", type=int, default=10, help="Minimum iterations even if duration met")
    p.add_argument("--max-iterations", type=int, help="Maximum iterations regardless of duration")
    p.add_argument("--json-output", type=str, help="Path to output JSON file with all results and telemetry")
    p.add_argument("--summary-csv", type=str, help="Write the benchmark summary table (10 columns) to a CSV file on single- or multi-GPU runs. '<hostname>_<timestamp>' is inserted into the filename.")
    p.add_argument("--csv-output", type=str, help="Write the compact CSV (one row per benchmark, same columns as --compact; extra telemetry columns with --verbose) to a file while stdout keeps the normal layout. '<hostname>_<timestamp>' is inserted into the filename so nodes do not collide.")
    
    # Thermal/Performance thresholds (tunable across platforms)
    p.add_argument("--temp-warn-C", type=float, default=90.0, help="Temperature warning threshold in Celsius (default: 90)")
    p.add_argument("--temp-critical-C", type=float, default=95.0, help="Temperature critical threshold in Celsius (default: 95)")
    p.add_argument("--power-warn-pct", type=float, default=98.0, help="Power limit warning threshold in percent (default: 98)")
    p.add_argument("--outlier-threshold-pct", type=float, default=15.0, help="Multi-GPU outlier detection threshold in percent (default: 15)")
    p.add_argument("--efficiency-warn-pct", type=float, default=70.0,
                   help="Hardware efficiency threshold in percent: a result below it is FAIL in the summary (default: 70)")
    p.add_argument("--baseline-file", type=str, help="Load hardware baselines from JSON/YAML file (optional)")
    p.add_argument("--no-validation", action="store_true", help="Disable hardware performance validation")
    
    # batched gemm
    p.add_argument("--batched-gemm", action="store_true")
    p.add_argument("--batch-count-gemm", type=int, default=128)
    p.add_argument("--m", type=int, default=512)
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--k", type=int, default=512)
    p.add_argument("--inner-loop-batched-gemm", type=int, default=10)
    p.add_argument("--precision-gemm", default="float32", choices=list(GEMM_PRECISION_CHOICES),
                   help="GEMM data type; float8_e4m3fn, float8_e5m2, mxfp8, mxfp4, nvfp4 and int8 need a CUDA or ROCm GPU, "
                        "and a format this GPU or PyTorch build cannot run is reported as SKIPPED")
    p.add_argument("--gemm-scaling", default=DEFAULT_GEMM_SCALING, choices=GEMM_SCALING_CHOICES,
                   help="Scaling mode for float8_e4m3fn / float8_e5m2 GEMMs (mxfp8 and mxfp4 always use "
                        "BlockWise1x32, nvfp4 BlockWise1x16)")
    p.add_argument("--gemm-seed", type=int, default=DEFAULT_GEMM_SEED, metavar="N",
                   help=f"Random seed for the float8_e4m3fn, float8_e5m2, mxfp8, mxfp4, nvfp4 and int8 GEMM "
                        f"inputs; every GPU uses it, so their results can be "
                        f"compared. 0 <= N < 2**64")
    p.add_argument("--batched-gemm-TF32-mode", action="store_true")
    # convolution
    p.add_argument("--convolution", action="store_true")
    p.add_argument("--batch-count-convolution", type=int, default=128)
    p.add_argument("--in-channels", type=int, default=3)
    p.add_argument("--out-channels", type=int, default=64)
    p.add_argument("--height", type=int, default=128)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--kernel-size", type=int, default=3)
    p.add_argument("--inner-loop-convolution", type=int, default=10)
    p.add_argument("--precision-convolution", default="float32", choices=precision_choices)
    # fft
    p.add_argument("--fft", action="store_true")
    p.add_argument("--batch-count-fft", type=int, default=128)
    p.add_argument("--nx", type=int, default=128)
    p.add_argument("--ny", type=int, default=128)
    p.add_argument("--nz", type=int, default=128)
    p.add_argument("--inner-loop-fft", type=int, default=10)
    p.add_argument("--precision-fft", default="float32", choices=precision_choices)
    # einsum
    p.add_argument("--einsum", action="store_true")
    p.add_argument("--batch-count-einsum", type=int, default=128)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--inner-loop-einsum", type=int, default=10)
    p.add_argument("--precision-einsum", default="float32", choices=precision_choices)
    # memory
    p.add_argument("--memory-traffic", action="store_true")
    p.add_argument("--memory-size", type=int, default=1024)
    p.add_argument("--memory-iterations", type=int, default=10)
    p.add_argument("--memory-pattern", default="random", choices=["random", "streaming", "unit"], 
                   help="Memory access pattern: random (random indexing), streaming (sequential), unit (stride-1)")
    p.add_argument("--inner-loop-memory-traffic", type=int, default=10)
    p.add_argument("--precision-memory", default="float32", choices=precision_choices)
    # heat
    p.add_argument("--heat-equation", action="store_true")
    p.add_argument("--heat-grid-size", type=int, default=128)
    p.add_argument("--heat-time-steps", type=int, default=100)
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--delta-t", type=float, default=0.01)
    p.add_argument("--precision-heat", default="float32", choices=precision_choices)
    p.add_argument("--inner-loop-heat-equation", type=int, default=10)
    # schrod
    p.add_argument("--schrodinger", action="store_true")
    p.add_argument("--schrodinger-grid-size", type=int, default=128)
    p.add_argument("--schrodinger-time-steps", type=int, default=100)
    p.add_argument("--schrodinger-delta-x", type=float, default=0.1)
    p.add_argument("--schrodinger-delta-t", type=float, default=0.01)
    p.add_argument("--schrodinger-hbar", type=float, default=1.0)
    p.add_argument("--schrodinger-mass", type=float, default=1.0)
    p.add_argument("--schrodinger-potential", default="harmonic", choices=["harmonic", "barrier"])
    p.add_argument("--precision-schrodinger", default="float32", choices=precision_choices)
    p.add_argument("--inner-loop-schrodinger", type=int, default=10)
    # atomic contention (L2 cache stress)
    p.add_argument("--atomic-contention", action="store_true", help="Stress L2 cache atomic units with scatter_add operations")
    p.add_argument("--atomic-target-size", type=int, default=1_000_000, help="Size of target array for atomic updates")
    p.add_argument("--atomic-num-updates", type=int, default=10_000_000, help="Number of atomic scatter_add updates per iteration")
    p.add_argument("--atomic-contention-range", type=int, default=1024, help="Max unique indices for contention (lower = more contention, higher = less)")
    p.add_argument("--inner-loop-atomic", type=int, default=50)
    p.add_argument("--precision-atomic", default="float32", choices=["float16", "bfloat16", "float32", "float64"])
    # sparse matrix multiply
    p.add_argument("--sparse-mm", action="store_true", help="Sparse matrix multiplication (SpMM) stress test")
    p.add_argument("--sparse-m", type=int, default=8192, help="Sparse matrix rows")
    p.add_argument("--sparse-n", type=int, default=8192, help="Dense matrix columns / output columns")
    p.add_argument("--sparse-k", type=int, default=8192, help="Sparse matrix cols / Dense matrix rows")
    p.add_argument("--sparse-density", type=float, default=0.10, help="Sparse matrix density (0.10 = 10%% non-zeros, higher = more stress)")
    p.add_argument("--inner-loop-sparse", type=int, default=50)
    p.add_argument("--precision-sparse", default="float32", choices=["float16", "bfloat16", "float32", "float64"])
    melt = p.add_argument_group("melt mode (TIM settling)")
    melt.add_argument("--melt", "--tim-settle", dest="melt", action="store_true",
                      help="Run melt (TIM settling) before the selected benchmarks: GEMM bursts alternating with idle gaps "
                           "for a fixed duration, then a SETTLED or NOT SETTLED verdict per GPU")
    melt.add_argument("--melt-only", action="store_true", help="Run melt and skip all other benchmarks (implies --melt)")
    melt.add_argument("--precision-melt", default="float32", choices=["float16", "bfloat16", "float32", "float64"],
                      help="Data type (default: %(default)s); use float64 on data-center GPUs")
    melt.add_argument("--melt-m", type=int, default=MELT_MNK, help="Matrix dimension M (default: %(default)s; independent of --m)")
    melt.add_argument("--melt-n", type=int, default=MELT_MNK, help="Matrix dimension N (default: %(default)s; independent of --n)")
    melt.add_argument("--melt-k", type=int, default=MELT_MNK, help="Matrix dimension K (default: %(default)s; independent of --k)")
    melt.add_argument("--melt-batch-count", type=int, default=MELT_BATCH,
                      help="Number of matrices per batch (default: %(default)s; independent of --batch-count-gemm)")
    melt.add_argument("--melt-burst-ms", type=float, default=MELT_BURST_MS,
                      help="Target duration of each GEMM burst, in ms (default: %(default)s)")
    melt.add_argument("--melt-cool-ms", type=float, default=MELT_COOL_MS,
                      help="Minimum duration of each cool gap, in ms (default: %(default)s)")
    melt.add_argument("--melt-max-duration", type=float, default=MELT_MAX_DURATION_S,
                      help=f"Total melt duration, in s (default: %(default).0f = {MELT_MAX_DURATION_S / 60:.0f} min)")
    melt.add_argument("--melt-min-duration", type=float, default=MELT_MIN_DURATION_S,
                      help=f"Earliest time at which a GPU can be declared SETTLED, in s "
                           f"(default: %(default).0f = {MELT_MIN_DURATION_S / 60:.0f} min); "
                           "set to 300 to re-check a module that has already been melted")
    melt.add_argument("--melt-window-s", type=float, default=MELT_WINDOW_S,
                      help="Length of the evaluation window at the end of the run, in s (default: %(default)s)")
    melt.add_argument("--melt-bin-s", type=float, default=MELT_BIN_S,
                      help="Averaging interval within the window, in s; the window must contain at least 3 intervals (default: %(default)s)")
    melt.add_argument("--melt-plateau-cv-pct", type=float, default=MELT_PLATEAU_CV_PCT,
                      help="Maximum coefficient of variation of the interval-mean GFLOP/s, in %% (default: %(default)s)")
    melt.add_argument("--melt-settled-pct", type=float, default=MELT_SETTLED_PCT,
                      help="Minimum window mean, as a percentage of the best window mean so far; applies only when "
                           "--melt-min-duration is shorter than --melt-max-duration (default: %(default)s)")
    melt.add_argument("--melt-target-gflops", type=float, default=None,
                      help="Minimum window mean, in GFLOP/s; not applied unless set")
    melt.add_argument("--melt-temp-slope-c-per-min", type=float, default=MELT_TEMP_SLOPE_C_PER_MIN,
                      help="Maximum rate of temperature change, in °C/min; 0 disables the rule (default: %(default)s)")
    melt.add_argument("--melt-temp-window-s", type=float, default=MELT_TEMP_WINDOW_S,
                      help="Window over which the rate of temperature change is measured, in s (default: %(default).0f)")
    melt.add_argument("--melt-temp-sibling-warn-c", type=float, default=MELT_TEMP_SIBLING_WARN_C,
                      help="Multi-GPU runs: temperature excess over sibling GPUs at equal power "
                           f"(within {MELT_SIBLING_POWER_TOLERANCE_PCT:g}%%) that triggers a warning, in °C; "
                           "0 disables the warning (default: %(default)s)")
    return p


def _validate_melt_args(parser, args, log) -> None:
    """Reject contradictory melt flags before any GPU work starts.

    ``parser.error`` exits with the offending values; soft problems (a window
    that reaches into the min-duration gate, an inapplicable ``--duration``)
    are logged and the run proceeds.
    """
    if args.melt_only and not args.melt:
        args.melt = True
        log.info("--melt-only implies --melt")
    if not args.melt:
        return
    for flag, value in (("--melt-window-s", args.melt_window_s), ("--melt-burst-ms", args.melt_burst_ms),
                        ("--melt-max-duration", args.melt_max_duration)):
        if value <= 0:
            parser.error(f"{flag} must be > 0 (got {value:g})")
    if args.melt_min_duration > args.melt_max_duration:
        parser.error(f"--melt-min-duration ({args.melt_min_duration:g} s) must not exceed "
                     f"--melt-max-duration ({args.melt_max_duration:g} s)")
    if args.melt_cool_ms < 0:
        parser.error(f"--melt-cool-ms must be >= 0 (got {args.melt_cool_ms:g})")
    if not 0 < args.melt_settled_pct <= 100:
        parser.error(f"--melt-settled-pct must be in (0, 100] (got {args.melt_settled_pct:g})")
    for flag, value in (("--melt-plateau-cv-pct", args.melt_plateau_cv_pct),
                        ("--melt-temp-slope-c-per-min", args.melt_temp_slope_c_per_min),
                        ("--melt-temp-sibling-warn-c", args.melt_temp_sibling_warn_c)):
        if value < 0:
            parser.error(f"{flag} must be >= 0 (got {value:g})")
    if args.melt_temp_window_s <= 0:
        parser.error(f"--melt-temp-window-s must be > 0 (got {args.melt_temp_window_s:g})")
    if args.melt_temp_window_s < args.melt_window_s:
        args.melt_temp_window_s = args.melt_window_s
        log.info(f"--melt-temp-window-s raised to {args.melt_window_s:g} s to cover --melt-window-s")
    if args.melt_bin_s <= 0:
        parser.error(f"--melt-bin-s must be > 0 (got {args.melt_bin_s:g})")
    if _bins_in_window(args.melt_window_s, args.melt_bin_s) < MELT_MIN_BINS:
        parser.error(f"--melt-bin-s ({args.melt_bin_s:g} s) must fit {MELT_MIN_BINS} times into "
                     f"--melt-window-s ({args.melt_window_s:g} s)")
    if args.melt_window_s > args.melt_min_duration:
        log.warning(f"--melt-window-s ({args.melt_window_s:g} s) is longer than --melt-min-duration "
                    f"({args.melt_min_duration:g} s): window extends before the min-duration gate")
    if args.duration is not None:
        log.info("--duration does not apply to melt; use --melt-max-duration")

def init_logging(a, gpu_index=None, tel_data=None):
    """Set up logging. Returns logger.
    
    Args:
        a: Arguments namespace
        gpu_index: GPU device index (optional)
        tel_data: Telemetry data dict with 'hostname', 'serial', 'model' keys (optional)
    """
    if a.no_log:
        logging.disable(logging.CRITICAL)
        return logging.getLogger("nul")
    
    # --verbose-file-only implies verbose mode
    if a.verbose_file_only:
        a.verbose = True
    
    # Compact mode: suppress normal log output (CSV goes to stdout separately).
    # Use WARNING so only real problems appear on stderr.
    compact = getattr(a, 'compact', False)
    if compact:
        level = logging.WARNING
    else:
        level = logging.DEBUG if a.verbose else logging.INFO
    # Determine handlers based on log file settings
    handlers = []
    
    # In compact mode route log messages to stderr so stdout stays pure CSV
    if compact:
        handlers.append(logging.StreamHandler(sys.stderr))
    # Add stdout handler unless --verbose-file-only is set
    elif not a.verbose_file_only:
        handlers.append(logging.StreamHandler(sys.stdout))
    
    # Per-GPU log files for multi-GPU runs
    if a.log_dir and gpu_index is not None:
        Path(a.log_dir).mkdir(parents=True, exist_ok=True)
        
        # Build filename with available telemetry data
        # Determine device type from telemetry
        device_type = "cpu"
        if tel_data:
            vendor = tel_data.get('vendor', '').upper()
            if vendor in ['NVIDIA', 'AMD', 'INTEL']:
                device_type = "gpu"
            elif vendor == 'APPLE' or tel_data.get('model', '').lower().find('apple') >= 0:
                device_type = "mps"
        
        filename_parts = [f"{device_type}{gpu_index}"]
        if tel_data:
            if tel_data.get('hostname'):
                filename_parts.append(tel_data['hostname'])
            if tel_data.get('serial'):
                # Truncate long serials for readability
                serial = str(tel_data['serial'])
                if len(serial) > 12:
                    serial = serial[:12]
                filename_parts.append(serial)
        
        filename = "_".join(filename_parts)
        extension = ".csv" if a.verbose else ".log"
        log_path = Path(a.log_dir) / f"{filename}{extension}"
        handlers.append(logging.FileHandler(str(log_path)))
    elif a.log_file:
        handlers.append(logging.FileHandler(a.log_file))
    
    # If no handlers were added (e.g., --verbose-file-only without --log-file), add NullHandler to prevent default stdout
    if not handlers:
        handlers.append(logging.NullHandler())
    
    # Configure the specific logger we'll use, not the root logger
    logger_name = f"torchhammer_gpu{gpu_index}" if gpu_index is not None else "torchhammer"
    logger = logging.getLogger(logger_name)
    
    # Clear any existing handlers on this logger AND root logger
    # (This is critical to prevent handler accumulation across multiple runs)
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # Set level and add our handlers
    logger.setLevel(level)
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", datefmt="%Y-%m-%dT%H:%M:%S"))
        logger.addHandler(handler)
    
    # Prevent propagation to root logger to avoid duplicate output
    logger.propagate = False
    
    return logger


# ───────────────────────────────────────────────────────────────────────
# 7.  MAIN  ─────────────────────────────────────────────────────────────
def run_single_gpu(args, gpu_index: int, log=None):
    """Run benchmarks on a single device (GPU, MPS, or CPU) with optional CPU affinity."""
    import sys
    
    _quiet = getattr(args, 'compact', False)
    
    # Determine device type early for proper labeling
    # (Before we have the actual torch.device object)
    if torch.cuda.is_available():
        early_label = f"GPU{gpu_index}"
    elif torch.backends.mps.is_available():
        early_label = "MPS"
    else:
        early_label = "CPU"
    
    # Staggered startup to avoid ROCm/CUDA memory allocator contention
    # when multiple GPUs initialize simultaneously
    startup_delay = getattr(args, 'startup_delay_per_gpu', 0)
    if startup_delay > 0 and early_label.startswith("GPU"):
        delay = gpu_index * startup_delay
        if not _quiet:
            print(f"[{early_label}] Waiting {delay:.1f}s (staggered startup)...", file=sys.stderr, flush=True)
        time.sleep(delay)
    
    # Early progress message (before logging is set up)
    if not _quiet:
        print(f"[{early_label}] Initializing...", file=sys.stderr, flush=True)
    
    # Set unique process name for identification in ps/top/htop
    if SETPROCTITLE_AVAILABLE:
        import socket
        hostname = socket.gethostname().split('.', 1)[0]
        proc_suffix = f"gpu{gpu_index}" if early_label.startswith("GPU") else early_label.lower()
        setproctitle.setproctitle(f"torch-hammer-{proc_suffix}@{hostname}")
    
    # Set up device first
    if not _quiet:
        print(f"[{early_label}] Setting up PyTorch device...", file=sys.stderr, flush=True)
    if torch.cuda.is_available():
        dev = torch.device(f"cuda:{gpu_index}")
        torch.cuda.set_device(gpu_index)
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")
    
    # Now we have the device, get canonical label
    dev_label = device_label(dev, gpu_index)
    
    # Get telemetry data early for log filename generation
    if not _quiet:
        print(f"[{dev_label}] Initializing telemetry...", file=sys.stderr, flush=True)
    tel = make_telemetry(gpu_index, dev)
    tel_data = tel.read()
    
    # Initialize logging with telemetry data for proper filename
    # In multiprocessing spawn mode, logger needs to be recreated in child process
    if log is None:
        log = init_logging(args, gpu_index, tel_data)
    
    # CPU-only mode: configure optimal threading (uses all physical cores by default)
    if dev.type == "cpu":
        setup_cpu_threading(dev, args, log)
    
    if not _quiet:
        print(f"[{dev_label}] Ready.", file=sys.stderr, flush=True)
    
    log.info(f"Using device {dev}")
    log.info(f"Initial telemetry: {_format_telemetry_compact(tel_data)}")
    log.info(f"  Device: {tel_data.get('model', 'Unknown')} (Serial: {tel_data.get('serial', 'N/A')})")
    
    # Log NUMA topology for debugging multi-GPU performance issues
    numa_node = get_gpu_numa_node(gpu_index)
    numa_cpus = get_numa_cpus(numa_node)
    if dev.type == "cuda":
        log.info(f"  NUMA: GPU {gpu_index} on NUMA node {numa_node}, CPUs: {format_cpu_list(numa_cpus)}")
    else:
        # CPU or MPS mode - NUMA info is about the CPU topology, not GPU
        log.info(f"  NUMA: node {numa_node}, CPUs: {format_cpu_list(numa_cpus)}")
    
    # Handle CPU affinity
    if args.cpu_gpu_map:
        cpu_map = parse_cpu_gpu_map(args.cpu_gpu_map)
        if gpu_index in cpu_map:
            cpus = cpu_map[gpu_index]
            if set_cpu_affinity(cpus, quiet=True):
                log.info(f"CPU affinity: pinned to {format_cpu_list(cpus)} (manual)")
    elif args.cpu_affinity:
        # Use intelligent CPU distribution passed from main()
        if hasattr(args, '_cpu_distribution') and gpu_index in args._cpu_distribution:
            cpus = args._cpu_distribution[gpu_index]
            numa_node = get_gpu_numa_node(gpu_index)
            if set_cpu_affinity(cpus, quiet=True):
                log.info(f"CPU affinity: NUMA{numa_node} → pinned to {format_cpu_list(cpus)}")
        else:
            # Fallback to old behavior (bind all NUMA CPUs)
            numa_node = get_gpu_numa_node(gpu_index)
            cpus = get_numa_cpus(numa_node)
            if _STARTUP_CPU_AFFINITY:
                cpus = [c for c in cpus if c in _STARTUP_CPU_AFFINITY]
            if cpus and set_cpu_affinity(cpus, quiet=True):
                log.info(f"CPU affinity: NUMA{numa_node} → pinned to {format_cpu_list(cpus)}")
    
    prn = VerbosePrinter(log, tel.schema(), gpu_index)
    
    # Clear statistics from initial idle reading
    tel.reset_stats()
    
    # Start background telemetry thread (unless disabled for debugging)
    # IMPORTANT: Use conservative interval (default 1000ms) to avoid AMD SMI blocking GPU operations
    # AMD amdsmi_get_gpu_metrics_info() can cause PCIe bus contention and GPU stalls
    tel_interval = getattr(args, 'telemetry_interval_ms', 1000)
    no_tel_thread = getattr(args, 'no_telemetry_thread', False)
    
    if no_tel_thread:
        # Create a dummy telemetry thread that doesn't poll
        tel_thread = TelemetryThread(tel, dev, sample_interval_ms=999999)  # Effectively disabled
        # Pre-populate with one reading so get_latest() works
        tel_thread.latest_reading = tel.read()
        log.info("Telemetry thread DISABLED (--no-telemetry-thread)")
    else:
        tel_thread = TelemetryThread(tel, dev, sample_interval_ms=tel_interval)
        tel_thread.start()
        log.info(f"Started background telemetry thread ({tel_interval}ms sampling)")
    
    # Pin main thread to remaining CPUs (excluding telemetry CPU) - only if CPU affinity is enabled
    if args.cpu_affinity or args.cpu_gpu_map:
        import os
        if hasattr(os, 'sched_getaffinity'):
            try:
                current_affinity = os.sched_getaffinity(0)
                if len(current_affinity) > 1:
                    # Use all CPUs except the highest one (reserved for telemetry)
                    main_cpus = current_affinity - {max(current_affinity)}
                    os.sched_setaffinity(0, main_cpus)
                    log.info(f"Main thread pinned to CPUs: {format_cpu_list(sorted(main_cpus))}, telemetry on CPU {max(current_affinity)}")
            except (AttributeError, OSError):
                pass

    # Validate at least one benchmark is selected
    benchmarks_selected = any([
        args.batched_gemm, args.convolution, args.fft, args.einsum,
        args.memory_traffic, args.heat_equation, args.schrodinger,
        args.atomic_contention, args.sparse_mm, args.melt
    ]) or (hasattr(args, 'benchmark_list') and args.benchmark_list)
    
    if not benchmarks_selected:
        log.warning("No benchmarks selected. Use --batched-gemm, --convolution, --fft, --einsum, --memory-traffic, --heat-equation, --schrodinger, --atomic-contention, --sparse-mm, or --melt")
        return
    
    # If duration is specified without max_iterations, allow unlimited iterations
    # (duration will be the stopping criterion)
    if args.duration and not args.max_iterations:
        args.max_iterations = float('inf')
        log.info(f"Duration limit: {args.duration}s (iterations unlimited)")
    
    # Stress test mode: override parameters with memory-optimized values.
    # available_mb stays in scope for the config-file dispatch loop below.
    available_mb = get_available_memory_mb(dev) if args.stress_test else None
    if args.stress_test:
        log.info(f"[Stress Test] Available memory: {available_mb:.0f} MB")
        
        if args.batched_gemm:
            apply_stress_params(args, "gemm", available_mb, log)
        if args.convolution:
            apply_stress_params(args, "convolution", available_mb, log)
        if args.fft:
            apply_stress_params(args, "fft", available_mb, log)
        if args.einsum:
            apply_stress_params(args, "einsum", available_mb, log)
        if args.memory_traffic:
            apply_stress_params(args, "memory", available_mb, log)
        if args.heat_equation:
            apply_stress_params(args, "heat", available_mb, log)
        if args.schrodinger:
            apply_stress_params(args, "schrodinger", available_mb, log)
        if args.atomic_contention:
            apply_stress_params(args, "atomic", available_mb, log)
        if args.sparse_mm:
            apply_stress_params(args, "sparse", available_mb, log)
        if args.melt:
            apply_stress_params(args, "melt", available_mb, log)
    if args.batched_gemm:
        args.k = adjusted_gemm_k(args, log, f"[{dev_label} GEMM CONFIG]")
    
    # Dry-run mode: show configuration and exit
    if args.dry_run:
        log.info("=== DRY RUN MODE ===")
        tel_data = tel.read()
        log.info(f"Device: {dev}")
        log.info(f"GPU Model: {tel_data.get('model', 'N/A')}")
        if 'mem_total_MB' in tel_data:
            log.info(f"Total Memory: {tel_data.get('mem_total_MB', 'N/A')} MB")
        
        selected = []
        if args.melt:
            selected.append(_melt_dry_run_line(args))
        if args.batched_gemm:
            selected.append(_gemm_dry_run_line(args))
        if args.convolution:
            tensor_mb = args.batch_count_convolution * args.in_channels * args.height * args.width * 4 / 1024**2
            selected.append(f"  - Convolution: {args.batch_count_convolution}x{args.in_channels}x{args.height}x{args.width} ~{tensor_mb:.1f}MB")
        if args.fft:
            tensor_mb = args.batch_count_fft * args.nx * args.ny * args.nz * 4 / 1024**2
            selected.append(f"  - 3-D FFT: {args.batch_count_fft}x{args.nx}x{args.ny}x{args.nz} ~{tensor_mb:.1f}MB")
        if args.einsum:
            tensor_mb = 2 * args.batch_count_einsum * args.heads * args.seq_len * args.d_model * 4 / 1024**2
            selected.append(f"  - Einsum: {args.batch_count_einsum}x{args.heads}x{args.seq_len}x{args.d_model} ~{tensor_mb:.1f}MB")
        if args.memory_traffic:
            tensor_mb = args.memory_size * 4 / 1024**2
            selected.append(f"  - Memory Traffic: {args.memory_size} elements ~{tensor_mb:.1f}MB")
        if args.heat_equation:
            tensor_mb = args.heat_grid_size ** 2 * 4 / 1024**2
            selected.append(f"  - Heat Equation: {args.heat_grid_size}x{args.heat_grid_size} grid, {args.heat_time_steps} steps ~{tensor_mb:.1f}MB")
        if args.schrodinger:
            tensor_mb = args.schrodinger_grid_size * 16 / 1024**2  # complex128
            selected.append(f"  - Schrödinger: {args.schrodinger_grid_size} grid, {args.schrodinger_time_steps} steps ~{tensor_mb:.1f}MB")
        if args.atomic_contention:
            tensor_mb = (args.atomic_target_size * 4 + args.atomic_num_updates * 12) / 1024**2  # target + indices + src
            selected.append(f"  - Atomic Contention: {args.atomic_num_updates} updates to {args.atomic_target_size} target ~{tensor_mb:.1f}MB")
        if args.sparse_mm:
            nnz = int(args.sparse_m * args.sparse_k * args.sparse_density)
            tensor_mb = (nnz * 20 + args.sparse_k * args.sparse_n * 4 + args.sparse_m * args.sparse_n * 4) / 1024**2
            selected.append(f"  - Sparse MM: {args.sparse_m}x{args.sparse_k} @ {args.sparse_density*100:.1f}% ({nnz} nnz) ~{tensor_mb:.1f}MB")
        
        log.info("Selected Benchmarks:")
        for s in _annotate_dry_run_skips(selected, args.melt_only):
            log.info(s)
        log.info("=== END DRY RUN ===")
        tel.shutdown()
        return

    benchmark_results = []
    skipped_results = []
    
    # ── compact-mode helpers (closure over tel_data, args, gpu_index) ──
    _compact = getattr(args, 'compact', False)
    _compact_header_needed = _compact  # emit header before first row
    _is_single = (not getattr(args, 'all_gpus', False)
                  and not getattr(args, 'gpu_list', None))
    # --csv-output: in multi-GPU mode the parent created the file (with
    # header) and stashed its path on args; in single-GPU mode we own it.
    _csv_output_path = getattr(args, '_csv_output_path', None)
    _owns_csv_output = bool(getattr(args, 'csv_output', None)) and not _csv_output_path
    if _owns_csv_output:
        _csv_output_path = _start_csv_output(args.csv_output, args.verbose)

    def _maybe_emit_compact(perf):
        """With --compact or --csv-output, write a CSV row for the benchmark that just finished (not for a skip)."""
        nonlocal _compact_header_needed
        if perf is None or is_skipped(perf) or not (_compact or _csv_output_path):
            return
        import socket
        hostname = tel_data.get('hostname') or socket.gethostname().split('.', 1)[0]
        row = _compact_row(perf, tel_data, gpu_index, hostname, args.verbose)
        if _compact:
            # In single-GPU mode each process handles its own header;
            # in multi-GPU mode the parent emits the header before spawning.
            _emit_compact_csv(row, verbose=args.verbose,
                              header=(_compact_header_needed and _is_single))
            _compact_header_needed = False
        if _csv_output_path:
            _append_csv_output_row(row, _csv_output_path, args.verbose)
    
    # ── syslog helpers (closure over tel_data, args, gpu_index) ──
    _syslog_enabled = getattr(args, 'syslog', False)
    _syslog_reporter = None
    _dmesg_writer = None
    _sl_counts = {"passed": 0, "failed": 0, "skipped": 0}
    if _syslog_enabled:
        # In multi-GPU mode the parent stashes a shared run_id on args;
        # in single-GPU mode we let SyslogReporter auto-generate one.
        _sl_run_id = getattr(args, '_syslog_run_id', None)
        _syslog_reporter = SyslogReporter(
            temp_warn=getattr(args, 'temp_warn_C', 90.0),
            temp_critical=getattr(args, 'temp_critical_C', 95.0),
            efficiency_warn=getattr(args, 'efficiency_warn_pct', 70.0),
            run_id=_sl_run_id,
        )
        if getattr(args, 'syslog_dmesg', False):
            _dmesg_writer = DmesgWriter(log=log)
        # Emit RUN_START immediately (survives crashes)
        import socket as _sl_sock
        _sl_hostname = tel_data.get('hostname') or _sl_sock.gethostname().split('.', 1)[0]
        _sl_start_msg = _syslog_reporter.run_start(_sl_hostname, 1)
        if _dmesg_writer:
            _dmesg_writer.write(_sl_start_msg)
        _sl_run_start_time = time.perf_counter()

    def _maybe_emit_syslog(perf):
        """If --syslog, emit a KV entry for the just-finished benchmark."""
        if not _syslog_reporter:
            return
        _sl_counts[_syslog_tally_key(perf)] += 1
        if perf is None:
            return
        if is_skipped(perf):
            line = _syslog_reporter.bench_skip(
                _build_syslog_skip_row(perf, tel_data, gpu_index, run_id=_syslog_reporter.run_id))
        else:
            row = _build_syslog_row(perf, tel_data, gpu_index,
                                    verbose=args.verbose,
                                    run_id=_syslog_reporter.run_id)
            line = _syslog_reporter.bench_result(row)
        if _dmesg_writer:
            _dmesg_writer.write(line)

    def _record(perf):
        """Report a finished benchmark to CSV and syslog, and keep its result or skip record.

        perf is the result, a SKIPPED record, or None if the benchmark failed.
        """
        _maybe_emit_compact(perf)
        _maybe_emit_syslog(perf)
        if is_skipped(perf):
            skipped_results.append(perf)
        elif perf:
            benchmark_results.append(perf)

    # Repeat loop for running benchmark suite multiple times
    for repeat_num in range(1, args.repeats + 1):
        # Update repeat number in verbose printer
        prn.repeat_num = repeat_num
        
        if args.repeats > 1:
            log.info(f"\n{'='*60}")
            log.info(f"REPEAT {repeat_num}/{args.repeats}")
            log.info(f"{'='*60}\n")
        
        # Optional delay between repeats (for thermal stabilization)
        if repeat_num > 1 and args.repeat_delay > 0:
            log.info(f"Waiting {args.repeat_delay}s before next repeat...")
            time.sleep(args.repeat_delay)
        
        # Check if running from config file with benchmark list
        if hasattr(args, 'benchmark_list') and args.benchmark_list:
            # Shuffle benchmark list if requested
            benchmark_list = args.benchmark_list[:]
            if args.shuffle:
                random.shuffle(benchmark_list)
                log.info(f"Shuffled benchmark execution order")
            benchmark_list, melt_hoisted = _melt_first(benchmark_list, args.melt)
            if melt_hoisted:
                log.info("Melt (TIM settling) moved to the front: it always runs before other benchmarks")
            
            log.info(f"Running {len(benchmark_list)} benchmark(s) from config file:")
            for idx, bench_config in enumerate(benchmark_list):
                bench_name = bench_config.get('name', 'UNNAMED')
                # Look up precision using both short and full attribute name keys
                _prec_keys = {
                    'batched_gemm': ('precision', 'precision_gemm'),
                    'convolution': ('precision', 'precision_convolution'),
                    'fft': ('precision', 'precision_fft'),
                    'einsum': ('precision', 'precision_einsum'),
                    'memory_traffic': ('precision', 'precision_memory'),
                    'heat_equation': ('precision', 'precision_heat'),
                    'schrodinger': ('precision', 'precision_schrodinger'),
                    'atomic_contention': ('precision', 'precision_atomic'),
                    'sparse_mm': ('precision', 'precision_sparse'),
                    'melt': ('precision', 'precision_melt'),
                }
                precision = _config_get(bench_config, *_prec_keys.get(bench_name, ('precision',)), default='default')
                log.info(f"  {idx+1}. {bench_name} ({precision})")
            
            # Run benchmarks from config file list (supports multiple instances)
            for idx, bench_config in enumerate(benchmark_list):
                bench_name = bench_config.get('name', '')
                
                # Save original values to restore later
                original_values = {}
                
                # Apply benchmark-specific parameters
                if bench_name == 'melt':
                    for attr_name in _MELT_CONFIG_KEYS.values():
                        original_values[attr_name] = getattr(args, attr_name)
                    _apply_melt_config(args, bench_config)
                    if args.stress_test:
                        apply_stress_params(args, "melt", available_mb, log)
                    
                    # Reset telemetry stats before benchmark for per-benchmark isolation
                    tel.reset_stats()
                    perf = melt_test(args, dev, log, tel, tel_thread, prn)
                    
                    # Free GPU memory
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                
                elif bench_name == 'batched_gemm':
                    for attr_name in _GEMM_CONFIG_ATTRS:
                        original_values[attr_name] = getattr(args, attr_name)
                    _apply_gemm_config(args, bench_config)
                    if args.stress_test:
                        apply_stress_params(args, "gemm", available_mb, log)
                    args.k = adjusted_gemm_k(args, log, f"[{dev_label} GEMM CONFIG]")
                    
                    # DEBUG: Log parameters being used
                    log.info(f"[GPU{gpu_index} GEMM CONFIG] B={args.batch_count_gemm}, M={args.m}, N={args.n}, "
                             f"K={args.k}, dtype={gemm_dtype_label(args.precision_gemm, args.gemm_scaling)}, "
                             f"iters={args.inner_loop_batched_gemm}")
                    
                    # Reset telemetry stats before benchmark for per-benchmark isolation
                    tel.reset_stats()
                    perf = batched_gemm_test(args, dev, log, tel, tel_thread, prn)
                    
                    # Free GPU memory
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                
                elif bench_name == 'convolution':
                    original_values['precision_convolution'] = args.precision_convolution
                    original_values['batch_count_convolution'] = args.batch_count_convolution
                    original_values['in_channels'] = args.in_channels
                    original_values['out_channels'] = args.out_channels
                    original_values['height'] = args.height
                    original_values['width'] = args.width
                    original_values['kernel_size'] = args.kernel_size
                    original_values['inner_loop_convolution'] = args.inner_loop_convolution
                    
                    args.precision_convolution = _config_get(bench_config, 'precision', 'precision_convolution', default='float32')
                    args.batch_count_convolution = _config_get(bench_config, 'batch_count', 'batch_count_convolution', default=args.batch_count_convolution)
                    args.in_channels = _config_get(bench_config, 'in_channels', default=args.in_channels)
                    args.out_channels = _config_get(bench_config, 'out_channels', default=args.out_channels)
                    args.height = _config_get(bench_config, 'height', default=args.height)
                    args.width = _config_get(bench_config, 'width', default=args.width)
                    args.kernel_size = _config_get(bench_config, 'kernel_size', default=args.kernel_size)
                    args.inner_loop_convolution = _config_get(bench_config, 'inner_loop', 'inner_loop_convolution', default=args.inner_loop_convolution)
                    if args.stress_test:
                        apply_stress_params(args, "convolution", available_mb, log)
                    
                    # Reset telemetry stats before benchmark for per-benchmark isolation
                    tel.reset_stats()
                    perf = convolution_test(args, dev, log, tel, tel_thread, prn)
                    
                    # Free GPU memory
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                
                elif bench_name == 'fft':
                    original_values['precision_fft'] = args.precision_fft
                    original_values['batch_count_fft'] = args.batch_count_fft
                    original_values['nx'] = args.nx
                    original_values['ny'] = args.ny
                    original_values['nz'] = args.nz
                    original_values['inner_loop_fft'] = args.inner_loop_fft
                    
                    args.precision_fft = _config_get(bench_config, 'precision', 'precision_fft', default='float32')
                    args.batch_count_fft = _config_get(bench_config, 'batch_count', 'batch_count_fft', default=args.batch_count_fft)
                    args.nx = _config_get(bench_config, 'nx', default=args.nx)
                    args.ny = _config_get(bench_config, 'ny', default=args.ny)
                    args.nz = _config_get(bench_config, 'nz', default=args.nz)
                    args.inner_loop_fft = _config_get(bench_config, 'inner_loop', 'inner_loop_fft', default=args.inner_loop_fft)
                    if args.stress_test:
                        apply_stress_params(args, "fft", available_mb, log)
                    
                    # Reset telemetry stats before benchmark for per-benchmark isolation
                    tel.reset_stats()
                    perf = fft_test(args, dev, log, tel, tel_thread, prn)
                    
                    # Free GPU memory
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                
                elif bench_name == 'einsum':
                    original_values['precision_einsum'] = args.precision_einsum
                    original_values['batch_count_einsum'] = args.batch_count_einsum
                    original_values['heads'] = args.heads
                    original_values['seq_len'] = args.seq_len
                    original_values['d_model'] = args.d_model
                    original_values['inner_loop_einsum'] = args.inner_loop_einsum
                    
                    args.precision_einsum = _config_get(bench_config, 'precision', 'precision_einsum', default='float32')
                    args.batch_count_einsum = _config_get(bench_config, 'batch_count', 'batch_count_einsum', default=args.batch_count_einsum)
                    args.heads = _config_get(bench_config, 'heads', default=args.heads)
                    args.seq_len = _config_get(bench_config, 'seq_len', default=args.seq_len)
                    args.d_model = _config_get(bench_config, 'head_dim', 'd_model', default=args.d_model)
                    args.inner_loop_einsum = _config_get(bench_config, 'inner_loop', 'inner_loop_einsum', default=args.inner_loop_einsum)
                    if args.stress_test:
                        apply_stress_params(args, "einsum", available_mb, log)
                    
                    # Reset telemetry stats before benchmark for per-benchmark isolation
                    tel.reset_stats()
                    perf = einsum_test(args, dev, log, tel, tel_thread, prn)
                    
                    # Free GPU memory
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                
                elif bench_name == 'memory_traffic':
                    original_values['precision_memory'] = args.precision_memory
                    original_values['memory_size'] = args.memory_size
                    original_values['memory_iterations'] = args.memory_iterations
                    original_values['memory_pattern'] = args.memory_pattern
                    original_values['inner_loop_memory_traffic'] = args.inner_loop_memory_traffic
                    
                    args.precision_memory = _config_get(bench_config, 'precision', 'precision_memory', default='float32')
                    args.memory_size = _config_get(bench_config, 'size', 'memory_size', default=args.memory_size)
                    args.memory_iterations = _config_get(bench_config, 'iterations', 'memory_iterations', default=args.memory_iterations)
                    args.memory_pattern = _config_get(bench_config, 'pattern', 'memory_pattern', default=args.memory_pattern)
                    args.inner_loop_memory_traffic = _config_get(bench_config, 'inner_loop', 'inner_loop_memory_traffic', default=args.inner_loop_memory_traffic)
                    if args.stress_test:
                        apply_stress_params(args, "memory", available_mb, log)
                    
                    # Reset telemetry stats before benchmark for per-benchmark isolation
                    tel.reset_stats()
                    perf = memory_traffic_test(args, dev, log, tel, tel_thread, prn)
                    
                    # Free GPU memory
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                
                elif bench_name == 'heat_equation':
                    original_values['precision_heat'] = getattr(args, 'precision_heat', 'float64')
                    original_values['heat_grid_size'] = getattr(args, 'heat_grid_size', 128)
                    original_values['heat_time_steps'] = getattr(args, 'heat_time_steps', 100)
                    original_values['alpha'] = getattr(args, 'alpha', 0.01)
                    original_values['delta_t'] = getattr(args, 'delta_t', 0.01)
                    original_values['inner_loop_heat_equation'] = getattr(args, 'inner_loop_heat_equation', 10)
                    
                    args.precision_heat = _config_get(bench_config, 'precision', 'precision_heat', default='float64')
                    args.heat_grid_size = _config_get(bench_config, 'grid_size', 'heat_grid_size', default=getattr(args, 'heat_grid_size', 128))
                    args.heat_time_steps = _config_get(bench_config, 'time_steps', 'heat_time_steps', default=getattr(args, 'heat_time_steps', 100))
                    args.alpha = _config_get(bench_config, 'alpha', default=getattr(args, 'alpha', 0.01))
                    args.delta_t = _config_get(bench_config, 'delta_t', default=getattr(args, 'delta_t', 0.01))
                    args.inner_loop_heat_equation = _config_get(bench_config, 'inner_loop', 'inner_loop_heat_equation', default=getattr(args, 'inner_loop_heat_equation', 10))
                    if args.stress_test:
                        apply_stress_params(args, "heat", available_mb, log)
                    
                    # Reset telemetry stats before benchmark for per-benchmark isolation
                    tel.reset_stats()
                    perf = laplacian_heat_equation(args, dev, log, tel, tel_thread, prn)
                    
                    # Free GPU memory
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                
                elif bench_name == 'schrodinger':
                    original_values['precision_schrodinger'] = getattr(args, 'precision_schrodinger', 'complex128')
                    original_values['schrodinger_grid_size'] = getattr(args, 'schrodinger_grid_size', 128)
                    original_values['schrodinger_time_steps'] = getattr(args, 'schrodinger_time_steps', 100)
                    original_values['inner_loop_schrodinger'] = getattr(args, 'inner_loop_schrodinger', 10)
                    
                    args.precision_schrodinger = _config_get(bench_config, 'precision', 'precision_schrodinger', default='complex128')
                    args.schrodinger_grid_size = _config_get(bench_config, 'grid_size', 'schrodinger_grid_size', default=getattr(args, 'schrodinger_grid_size', 128))
                    args.schrodinger_time_steps = _config_get(bench_config, 'time_steps', 'schrodinger_time_steps', default=getattr(args, 'schrodinger_time_steps', 100))
                    args.inner_loop_schrodinger = _config_get(bench_config, 'inner_loop', 'inner_loop_schrodinger', default=getattr(args, 'inner_loop_schrodinger', 10))
                    if args.stress_test:
                        apply_stress_params(args, "schrodinger", available_mb, log)
                    
                    # Reset telemetry stats before benchmark for per-benchmark isolation
                    tel.reset_stats()
                    perf = schrodinger_equation(args, dev, log, tel, tel_thread, prn)
                    
                    # Free GPU memory
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                
                elif bench_name == 'atomic_contention':
                    original_values['precision_atomic'] = getattr(args, 'precision_atomic', 'float32')
                    original_values['atomic_target_size'] = getattr(args, 'atomic_target_size', 1_000_000)
                    original_values['atomic_num_updates'] = getattr(args, 'atomic_num_updates', 10_000_000)
                    original_values['atomic_contention_range'] = getattr(args, 'atomic_contention_range', 1024)
                    original_values['inner_loop_atomic'] = getattr(args, 'inner_loop_atomic', 50)
                    
                    args.precision_atomic = _config_get(bench_config, 'precision', 'precision_atomic', default='float32')
                    args.atomic_target_size = _config_get(bench_config, 'target_size', 'atomic_target_size', default=getattr(args, 'atomic_target_size', 1_000_000))
                    args.atomic_num_updates = _config_get(bench_config, 'num_updates', 'atomic_num_updates', default=getattr(args, 'atomic_num_updates', 10_000_000))
                    args.atomic_contention_range = _config_get(bench_config, 'contention_range', 'atomic_contention_range', default=getattr(args, 'atomic_contention_range', 1024))
                    args.inner_loop_atomic = _config_get(bench_config, 'inner_loop', 'inner_loop_atomic', default=getattr(args, 'inner_loop_atomic', 50))
                    if args.stress_test:
                        apply_stress_params(args, "atomic", available_mb, log)
                    
                    # Reset telemetry stats before benchmark for per-benchmark isolation
                    tel.reset_stats()
                    perf = atomic_contention_test(args, dev, log, tel, tel_thread, prn)
                    
                    # Free GPU memory
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                
                elif bench_name == 'sparse_mm':
                    original_values['precision_sparse'] = getattr(args, 'precision_sparse', 'float32')
                    original_values['sparse_m'] = getattr(args, 'sparse_m', 8192)
                    original_values['sparse_n'] = getattr(args, 'sparse_n', 8192)
                    original_values['sparse_k'] = getattr(args, 'sparse_k', 8192)
                    original_values['sparse_density'] = getattr(args, 'sparse_density', 0.01)
                    original_values['inner_loop_sparse'] = getattr(args, 'inner_loop_sparse', 50)
                    
                    args.precision_sparse = _config_get(bench_config, 'precision', 'precision_sparse', default='float32')
                    args.sparse_m = _config_get(bench_config, 'm', 'sparse_m', default=getattr(args, 'sparse_m', 8192))
                    args.sparse_n = _config_get(bench_config, 'n', 'sparse_n', default=getattr(args, 'sparse_n', 8192))
                    args.sparse_k = _config_get(bench_config, 'k', 'sparse_k', default=getattr(args, 'sparse_k', 8192))
                    args.sparse_density = _config_get(bench_config, 'density', 'sparse_density', default=getattr(args, 'sparse_density', 0.01))
                    args.inner_loop_sparse = _config_get(bench_config, 'inner_loop', 'inner_loop_sparse', default=getattr(args, 'inner_loop_sparse', 50))
                    if args.stress_test:
                        apply_stress_params(args, "sparse", available_mb, log)
                    
                    # Reset telemetry stats before benchmark for per-benchmark isolation
                    tel.reset_stats()
                    perf = sparse_mm_test(args, dev, log, tel, tel_thread, prn)
                    
                    # Free GPU memory
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                
                else:
                    # Unknown benchmark name in config file
                    log.warning(f"Unknown benchmark name '{bench_name}' in config file (benchmark #{idx+1}). Valid names: batched_gemm, convolution, fft, einsum, memory_traffic, heat_equation, schrodinger, atomic_contention, sparse_mm, melt")
                    continue
                
                # Report and keep the outcome before restoring the original settings
                _record(perf)
                
                # Restore original values after each benchmark
                for key, value in original_values.items():
                    setattr(args, key, value)
                
                if bench_name == 'melt' and args.melt_only and idx + 1 < len(benchmark_list):
                    log.info(f"--melt-only: skipping the remaining {len(benchmark_list) - idx - 1} benchmark(s)")
                    break
    
        else:
            # Run benchmarks based on CLI flags (original behavior)
            # Melt (TIM settling) always runs first so later measurements see a settled GPU
            if args.melt:
                tel.reset_stats()  # Per-benchmark telemetry isolation
                perf = melt_test(args, dev, log, tel, tel_thread, prn)
                _record(perf)
                if args.melt_only:
                    log.info("--melt-only: skipping all other selected benchmarks")
                    continue
            if args.batched_gemm:
                tel.reset_stats()  # Per-benchmark telemetry isolation
                perf = batched_gemm_test(args, dev, log, tel, tel_thread, prn)
                _record(perf)
            if args.convolution:
                tel.reset_stats()  # Per-benchmark telemetry isolation
                perf = convolution_test(args, dev, log, tel, tel_thread, prn)
                _record(perf)
            if args.fft:
                tel.reset_stats()  # Per-benchmark telemetry isolation
                perf = fft_test(args, dev, log, tel, tel_thread, prn)
                _record(perf)
            if args.einsum:
                tel.reset_stats()  # Per-benchmark telemetry isolation
                perf = einsum_test(args, dev, log, tel, tel_thread, prn)
                _record(perf)
            if args.memory_traffic:
                tel.reset_stats()  # Per-benchmark telemetry isolation
                perf = memory_traffic_test(args, dev, log, tel, tel_thread, prn)
                _record(perf)
            if args.heat_equation:
                tel.reset_stats()  # Per-benchmark telemetry isolation
                perf = laplacian_heat_equation(args, dev, log, tel, tel_thread, prn)
                _record(perf)
            if args.schrodinger:
                tel.reset_stats()  # Per-benchmark telemetry isolation
                perf = schrodinger_equation(args, dev, log, tel, tel_thread, prn)
                _record(perf)
            if args.atomic_contention:
                tel.reset_stats()  # Per-benchmark telemetry isolation
                perf = atomic_contention_test(args, dev, log, tel, tel_thread, prn)
                _record(perf)
            if args.sparse_mm:
                tel.reset_stats()  # Per-benchmark telemetry isolation
                perf = sparse_mm_test(args, dev, log, tel, tel_thread, prn)
                _record(perf)
    
    # End of repeat loop

    # Stop telemetry thread and get final reading
    tel_thread.stop()
    tel_data = tel_thread.get_latest()
    tel_stats = tel.get_stats(skip_first_n=args.skip_telemetry_first_n)
    
    # Only log these in non-verbose mode (verbose mode shows CSV only)
    if not args.verbose:
        log.info(f"Final telemetry: {_format_telemetry_compact(tel_data)}")
        tel.shutdown()
        log.info("="*80)
        log.info(_run_closing_line(dev_label, benchmark_results))
        log.info("="*80)
    else:
        # In verbose mode, show throttle summary only for THERMAL throttling
        # Power cap throttling is expected/normal when power limits are enforced
        thermal_throttled = False
        if hasattr(tel, 'hw_slowdown_count') and (tel.hw_slowdown_count > 0 or tel.sw_slowdown_count > 0):
            thermal_throttled = True  # NVIDIA thermal
        if hasattr(tel, 'thermal_throttle_count') and tel.thermal_throttle_count > 0:
            thermal_throttled = True  # AMD thermal
        
        if thermal_throttled:
            log.info("="*80)
            if hasattr(tel, 'hw_slowdown_count'):  # NVIDIA
                log.info(f"[WARN] THERMAL THROTTLING DETECTED on {dev_label}:")
                if tel.hw_slowdown_count > 0:
                    log.info(f"   Hardware Thermal Slowdown: {tel.hw_slowdown_count} samples")
                if tel.sw_slowdown_count > 0:
                    log.info(f"   Software Thermal Slowdown: {tel.sw_slowdown_count} samples")
            elif hasattr(tel, 'thermal_throttle_count'):  # AMD
                log.info(f"[WARN] THERMAL THROTTLING DETECTED on {dev_label}:")
                log.info(f"   Thermal Throttle: {tel.thermal_throttle_count} samples")
            log.info("="*80)
        tel.shutdown()

    if _owns_csv_output:
        log.info(f"Compact CSV rows appended to: {_csv_output_path}")

    # Emit RUN_END to syslog/dmesg and tear down
    if _syslog_reporter:
        elapsed = time.perf_counter() - _sl_run_start_time
        end_msg = _syslog_reporter.run_end(_sl_counts["passed"], _sl_counts["failed"], elapsed,
                                           skipped=_sl_counts["skipped"])
        if _dmesg_writer:
            _dmesg_writer.write(end_msg)
            _dmesg_writer.close()
        _syslog_reporter.close()

    # Return results for multi-GPU summary
    return {
        'gpu_index': gpu_index,
        'device': str(dev),
        'model': tel_data.get('model', 'Unknown'),
        'serial': tel_data.get('serial', 'N/A'),
        'hostname': tel_data.get('hostname', 'N/A'),
        'final_telemetry': tel_data,
        'telemetry_stats': tel_stats,
        'benchmarks': benchmark_results,
        'skipped': skipped_results,
        'syslog_passed': _sl_counts["passed"],
        'syslog_failed': _sl_counts["failed"],
        'syslog_skipped': _sl_counts["skipped"],
    }


# Worker function for multiprocessing - must be at module level for pickling
def _run_gpu_worker(args, gpu_idx, result_file):
    """Worker function that runs benchmark and writes result to temp file."""
    import pickle
    import sys
    
    # DON'T set up logging here - let run_single_gpu() call init_logging() 
    # so it respects --verbose-file-only and other flags properly
    
    try:
        # Pass log=None so run_single_gpu will initialize logging correctly
        result = run_single_gpu(args, gpu_idx, log=None)
        
        if result:
            # Always write the result dict so the parent can aggregate
            # syslog counters and telemetry, even when all benchmarks failed.
            with open(result_file, 'wb') as f:
                pickle.dump(result, f)
            
            if not result.get('benchmarks') and not result.get('skipped'):
                sys.stderr.write(f"GPU {gpu_idx}: All benchmarks failed\n")
                sys.exit(1)
        else:
            sys.stderr.write(f"GPU {gpu_idx}: run_single_gpu returned no result\n")
            sys.exit(1)
    except Exception as e:
        import traceback
        sys.stderr.write(f"GPU {gpu_idx}: Failed in worker: {e}\n")
        sys.stderr.write(traceback.format_exc())
        sys.exit(1)  # Exit with error code


def main():
    _parser = build_parser()
    args = _parser.parse_args()

    # Validate flag dependencies
    if getattr(args, 'syslog_dmesg', False) and not getattr(args, 'syslog', False):
        _parser.error("--syslog-dmesg requires --syslog")
    
    # Banner handling: --forge (easter egg) > --banner > nothing
    if args.forge:
        print_forge_banner()
    elif args.banner:
        print_banner()
    
    # Load and apply configuration file if specified
    config = None
    if args.config:
        config = load_config(args.config)
        args = apply_config_to_args(args, config)
    
    # Load external hardware baselines if provided
    if args.baseline_file:
        custom_baselines = load_hardware_baselines(args.baseline_file)
        if custom_baselines:
            args._hardware_baselines = {**HARDWARE_BASELINES, **custom_baselines}
            print(f"Loaded hardware baselines from: {args.baseline_file}")
        else:
            args._hardware_baselines = HARDWARE_BASELINES
    elif args.no_validation:
        args._hardware_baselines = {}  # Empty dict = skip validation
    else:
        args._hardware_baselines = HARDWARE_BASELINES  # Use built-in defaults
        
    # Handle --list-profiles
    if args.list_profiles:
        if not args.config:
            print("No configuration file specified. Use --config <path>")
            sys.exit(1)
        print(f"Configuration: {args.config}")
        print(f"Profile: {config.get('profile', 'Unnamed')}")
        print(f"Platform: {config.get('platform', 'Not specified')}")
        print(f"\\nEnabled Benchmarks:")
        for bench in config.get('benchmarks', []):
            if bench.get('enabled', True):
                print(f"  - {bench.get('name')} ({bench.get('precision', 'default')})")
        sys.exit(0)
    
    _validate_gemm_args(_parser, args)
    log = init_logging(args)
    _validate_melt_args(_parser, args, log)   # after the config is applied and logging is up

    if args.csv_output and args.csv_output == args.summary_csv:
        log.warning("--csv-output and --summary-csv point at the same path; "
                    "the two files differ only by timestamp and may collide")
    
    # Determine which GPUs to run on
    gpu_indices = []
    if args.all_gpus and torch.cuda.is_available():
        gpu_indices = list(range(torch.cuda.device_count()))
        log.info(f"Running on all {len(gpu_indices)} GPUs")
    elif args.gpu_list:
        gpu_indices = [int(x.strip()) for x in args.gpu_list.split(',')]
        log.info(f"Running on GPUs: {gpu_indices}")
    else:
        gpu_indices = [args.device_index]
        # Device-aware logging
        if torch.cuda.is_available():
            log.info(f"Running on single GPU: {args.device_index}")
        elif torch.backends.mps.is_available():
            log.info("Running on MPS (Apple Metal)")
        else:
            log.info("Running on CPU")
    
    # Compute intelligent CPU distribution for multi-GPU to avoid overloading
    if args.cpu_affinity and len(gpu_indices) > 1:
        cpu_distribution = distribute_cpus_for_gpus(gpu_indices)
        args._cpu_distribution = cpu_distribution
        # Compact summary of CPU distribution
        dist_summary = ", ".join(f"GPU{g}→{format_cpu_list(c)}" for g, c in sorted(cpu_distribution.items()))
        log.info(f"CPU distribution: {dist_summary}")
        benchmark_cpus = {c[0] for c in cpu_distribution.values() if c}
        if _STARTUP_CPU_AFFINITY and len(benchmark_cpus) < len(gpu_indices):
            log.warning(f"Only {len(_STARTUP_CPU_AFFINITY)} CPUs allowed ({format_cpu_list(sorted(_STARTUP_CPU_AFFINITY))}), "
                        f"so {len(gpu_indices)} GPUs share CPU(s) {format_cpu_list(sorted(benchmark_cpus))}. "
                        f"Request more CPUs (e.g. Slurm: srun -c {2 * len(gpu_indices)} or --exclusive)")
    
    # Run on each GPU
    results = []
    if len(gpu_indices) == 1:
        # Single GPU - direct execution
        result = run_single_gpu(args, gpu_indices[0], log)
        if result:
            results.append(result)
    else:
        # Multi-GPU - parallel execution via multiprocessing with 'spawn' method
        # CUDA requires 'spawn' start method, not 'fork'
        multiprocessing.set_start_method('spawn', force=True)
        
        # Pin parent process to minimize interference with GPU workers
        # Parent is mostly idle (spawning workers, collecting results)
        # Default: pin to last core of first NUMA (least likely to conflict with GPU worker allocation)
        if args.cpu_affinity and args.parent_cpu != -1:  # -1 explicitly disables pinning
            try:
                if args.parent_cpu is not None:
                    # User specified explicit core
                    parent_core = args.parent_cpu
                else:
                    # Default: use last core of first NUMA node (safest choice)
                    numa_nodes = sorted(set(get_gpu_numa_node(g) for g in gpu_indices))
                    if numa_nodes:
                        first_numa_cpus = get_numa_cpus(numa_nodes[0])
                        if _STARTUP_CPU_AFFINITY:
                            first_numa_cpus = ([c for c in first_numa_cpus if c in _STARTUP_CPU_AFFINITY]
                                               or sorted(_STARTUP_CPU_AFFINITY))
                        if first_numa_cpus:
                            parent_core = first_numa_cpus[-1]  # Last core
                        else:
                            parent_core = None
                    else:
                        parent_core = None
                
                if parent_core is not None and set_cpu_affinity([parent_core], quiet=True):
                    log.info(f"Parent process pinned to CPU {parent_core}")
            except Exception as e:
                log.warning(f"Could not pin parent process: {e}")
        
        log.info(f"Launching {len(gpu_indices)} parallel processes...")
        
        # In compact mode, emit the CSV header once from the parent process
        # before workers start printing rows
        if getattr(args, 'compact', False):
            cols = _compact_csv_columns(args.verbose)
            print(",".join(cols), flush=True)
        
        # Likewise for --csv-output: the parent creates the file and writes
        # the header; workers inherit the path via args and append rows.
        if getattr(args, 'csv_output', None):
            args._csv_output_path = _start_csv_output(args.csv_output, args.verbose)
            log.info(f"Compact CSV output: {args._csv_output_path}")
        
        # In syslog mode, emit a parent-level RUN_START framing all GPUs
        # (each worker also emits its own per-GPU RUN_START/RUN_END)
        _mg_syslog_reporter = None
        _mg_dmesg_writer = None
        _mg_start_time = None
        if getattr(args, 'syslog', False):
            import uuid as _mg_uuid
            _mg_run_id = _mg_uuid.uuid4().hex[:8]
            # Stash on args so workers inherit the same run_id
            args._syslog_run_id = _mg_run_id
            _mg_syslog_reporter = SyslogReporter(
                tag='torch-hammer-mgpu',
                temp_warn=getattr(args, 'temp_warn_C', 90.0),
                temp_critical=getattr(args, 'temp_critical_C', 95.0),
                efficiency_warn=getattr(args, 'efficiency_warn_pct', 70.0),
                run_id=_mg_run_id,
            )
            if getattr(args, 'syslog_dmesg', False):
                _mg_dmesg_writer = DmesgWriter(log=log)
            import socket as _mg_sock
            _mg_hostname = _mg_sock.gethostname().split('.', 1)[0]
            start_msg = _mg_syslog_reporter.run_start(_mg_hostname, len(gpu_indices))
            if _mg_dmesg_writer:
                _mg_dmesg_writer.write(start_msg)
            _mg_start_time = time.perf_counter()
        
        # Use temp files for result collection to avoid IPC overhead on NUMA 0
        # Temp directory configurable via --temp-dir, TORCH_HAMMER_TEMP_DIR env var, or system default
        import tempfile
        import pickle
        
        temp_dir = getattr(args, 'temp_dir', None) or os.environ.get('TORCH_HAMMER_TEMP_DIR') or tempfile.gettempdir()
        os.makedirs(temp_dir, exist_ok=True)
        log.info(f"Using temp directory: {temp_dir}")
        
        processes = []
        result_files = []
        
        for gpu_idx in gpu_indices:
            # Create temp file for this GPU's results
            result_file = os.path.join(temp_dir, f'torch_hammer_gpu{gpu_idx}_{os.getpid()}.pkl')
            result_files.append((gpu_idx, result_file))
            log.info(f"GPU {gpu_idx} will write results to: {result_file}")
            
            p = multiprocessing.Process(target=_run_gpu_worker, args=(args, gpu_idx, result_file))
            p.start()
            processes.append((gpu_idx, p))
            log.info(f"Started process for GPU {gpu_idx} (PID: {p.pid})")
        
        # Wait for all processes to complete
        for gpu_idx, p in processes:
            p.join()
            if p.exitcode == 0:
                log.info(f"GPU {gpu_idx} completed successfully")
            else:
                log.error(f"GPU {gpu_idx} failed with exit code {p.exitcode}")
        
        # Explicitly close processes to avoid zombies
        for gpu_idx, p in processes:
            p.close()
        
        # Collect results from temp files
        results = []
        for gpu_idx, result_file in result_files:
            try:
                if os.path.exists(result_file):
                    with open(result_file, 'rb') as f:
                        result = pickle.load(f)
                    results.append(result)
                    os.unlink(result_file)  # Clean up temp file
                else:
                    log.warning(f"Result file not found for GPU {gpu_idx}")
            except Exception as e:
                log.error(f"Failed to read results for GPU {gpu_idx}: {e}")
        
        # Sort by GPU index
        results = sorted(results, key=lambda x: x['gpu_index'])
        # GPUs of the same model given the same inputs must produce identical low-precision GEMM
        # results; flag any GPU that differs.
        annotate_cross_gpu_checksums(results)
        
        # Emit parent-level RUN_END for multi-GPU syslog framing
        if _mg_syslog_reporter:
            cross_gpu_failed = cross_gpu_only_failures(results)   # the per-GPU workers counted these as passed
            mg_passed = sum(r.get('syslog_passed', 0) for r in results) - cross_gpu_failed
            mg_failed = sum(r.get('syslog_failed', 0) for r in results) + cross_gpu_failed
            mg_skipped = sum(r.get('syslog_skipped', 0) for r in results)
            mg_elapsed = time.perf_counter() - _mg_start_time
            end_msg = _mg_syslog_reporter.run_end(mg_passed, mg_failed, mg_elapsed, skipped=mg_skipped)
            if _mg_dmesg_writer:
                _mg_dmesg_writer.write(end_msg)
                _mg_dmesg_writer.close()
            _mg_syslog_reporter.close()
    
    # A GPU much hotter than equal-power siblings has a thermal-path problem even if it settled.
    # Annotated before the table/JSON are built; printed after the table, where the operator looks.
    sibling_temp_warnings = _melt_sibling_temp_warnings(results, _melt_sibling_warn_threshold(results, args))
    _annotate_sibling_temp_deltas(results, sibling_temp_warnings)

    # Display unified multi-GPU summary (skip in compact mode — CSV rows already emitted)
    if len(results) > 1 and not getattr(args, 'compact', False):
        log.info("")
        log.info("="*80)
        log.info("MULTI-GPU SUMMARY")
        log.info("="*80)
        
        # Display benchmark performance comparison first
        all_benchmarks = []  # Use list to preserve order and handle duplicates
        for result in results:
            for bench in result.get('benchmarks', []):
                if bench:
                    # Create unique identifier based on name and key parameters
                    bench_name = bench['name']
                    params = bench.get('params', {})
                    
                    # Find if this exact benchmark config already exists
                    found = False
                    for entry in all_benchmarks:
                        if entry['name'] == bench_name and _comparable_params(entry['params']) == _comparable_params(params):
                            # Same benchmark, add this GPU's results
                            entry['gpus'][result['gpu_index']] = bench
                            found = True
                            break
                    
                    if not found:
                        # New benchmark configuration
                        all_benchmarks.append({
                            'name': bench_name,
                            'unit': bench['unit'],
                            'params': params,
                            'gpus': {result['gpu_index']: bench}
                        })
        
        if all_benchmarks:
            log.info("")
            log.info("BENCHMARK RESULTS - ALL TESTS")
            log.info("=" * 80)
            for bench_data in all_benchmarks:
                log.info("")
                log.info(f"{'─'*80}")
                log.info(f"Test: {bench_data['name']}")
                log.info(f"{'─'*80}")
                
                # Display test parameters (from first GPU, should be same for all)
                first_gpu = min(bench_data['gpus'].keys())
                params = bench_data['gpus'][first_gpu].get('params', {})
                if params:
                    param_parts = []
                    if 'dtype' in params:
                        param_parts.append(f"dtype={params['dtype']}")
                    if 'tf32' in params and params['tf32']:
                        param_parts.append("TF32=enabled")
                    if 'batch' in params:
                        param_parts.append(f"batch={params['batch']}")
                    if 'm' in params and 'n' in params and 'k' in params:
                        param_parts.append(f"M×N×K={params['m']}×{params['n']}×{params['k']}")
                    if 'in_channels' in params:
                        param_parts.append(f"in_ch={params['in_channels']}")
                    if 'out_channels' in params:
                        param_parts.append(f"out_ch={params['out_channels']}")
                    if 'height' in params and 'width' in params:
                        param_parts.append(f"H×W={params['height']}×{params['width']}")
                    if 'kernel' in params:
                        param_parts.append(f"kernel={params['kernel']}")
                    if 'nx' in params and 'ny' in params and 'nz' in params:
                        param_parts.append(f"grid={params['nx']}×{params['ny']}×{params['nz']}")
                    if 'heads' in params:
                        param_parts.append(f"heads={params['heads']}")
                    if 'seq_len' in params:
                        param_parts.append(f"seq_len={params['seq_len']}")
                    if 'head_dim' in params:
                        param_parts.append(f"head_dim={params['head_dim']}")
                    if 'size' in params:
                        param_parts.append(f"size={params['size']}")
                    if 'iterations' in params:
                        param_parts.append(f"iterations={params['iterations']}")
                    
                    if param_parts:
                        log.info(f"Parameters: {', '.join(param_parts)}")
                
                # Display performance for each GPU with outlier detection
                log.info(f"Performance ({bench_data['unit']}): min / mean / max")
                
                # Calculate statistics for outlier detection
                gpu_means = [bench_data['gpus'][idx]['mean'] for idx in bench_data['gpus'].keys()]
                if len(gpu_means) > 1:
                    overall_mean = statistics.mean(gpu_means)
                    overall_stdev = statistics.stdev(gpu_means) if len(gpu_means) > 1 else 0
                    coef_var = (overall_stdev / overall_mean * 100) if overall_mean > 0 else 0
                    
                    fastest_gpu = max(bench_data['gpus'].keys(), key=lambda idx: bench_data['gpus'][idx]['mean'])
                    slowest_gpu = min(bench_data['gpus'].keys(), key=lambda idx: bench_data['gpus'][idx]['mean'])
                    
                    # Get outlier threshold from args (default 15%)
                    outlier_threshold = args.outlier_threshold_pct
                    
                    for gpu_idx in sorted(bench_data['gpus'].keys()):
                        bench = bench_data['gpus'][gpu_idx]
                        deviation_pct = abs(bench['mean'] - overall_mean) / overall_mean * 100 if overall_mean > 0 else 0
                        
                        # Build status indicators
                        status = []
                        if deviation_pct > outlier_threshold:
                            status.append("[OUTLIER]")
                        if gpu_idx == fastest_gpu:
                            status.append("FASTEST")
                        if gpu_idx == slowest_gpu and len(gpu_means) > 2:  # Only show if 3+ GPUs
                            status.append("SLOWEST")
                        
                        status_str = f" [{', '.join(status)}]" if status else ""
                        log.info(f"  GPU {gpu_idx}: {bench['min']:>10.2f} / {bench['mean']:>10.2f} / {bench['max']:>10.2f}{status_str}")
                        
                        # Show deviation percentage for outliers
                        if deviation_pct > outlier_threshold:
                            log.info(f"          ({deviation_pct:+.1f}% deviation from mean)")
                    
                    # Show overall variability
                    if coef_var > 5:
                        log.info(f"  Coefficient of Variation: {coef_var:.1f}% (spread across GPUs)")
                else:
                    # Single GPU, no outlier detection
                    for gpu_idx in sorted(bench_data['gpus'].keys()):
                        bench = bench_data['gpus'][gpu_idx]
                        log.info(f"  GPU {gpu_idx}: {bench['min']:>10.2f} / {bench['mean']:>10.2f} / {bench['max']:>10.2f}")
                
                # Display telemetry statistics for each GPU
                log.info("")
                log.info("Telemetry Statistics:")
                for gpu_idx in sorted(bench_data['gpus'].keys()):
                    bench = bench_data['gpus'][gpu_idx]
                    tel_stats = bench.get('telemetry', {})
                    
                    if not tel_stats:
                        log.info(f"  GPU {gpu_idx}: No telemetry data")
                        continue
                    
                    log.info(f"  GPU {gpu_idx}:")
                    
                    # SM Utilization
                    if 'sm_util_mean' in tel_stats:
                        log.info(f"    SM Util:     {tel_stats.get('sm_util_min', 'N/A')}% / {tel_stats['sm_util_mean']:.0f}% / {tel_stats.get('sm_util_max', 'N/A')}%")
                    
                    # Memory BW Utilization
                    if 'mem_bw_util_mean' in tel_stats:
                        log.info(f"    Mem BW Util: {tel_stats.get('mem_bw_util_min', 'N/A')}% / {tel_stats['mem_bw_util_mean']:.0f}% / {tel_stats.get('mem_bw_util_max', 'N/A')}%")
                    
                    # Temperature
                    if 'temp_gpu_C_mean' in tel_stats:
                        log.info(f"    Temperature: {tel_stats.get('temp_gpu_C_min', 'N/A')}°C / {tel_stats['temp_gpu_C_mean']:.1f}°C / {tel_stats.get('temp_gpu_C_max', 'N/A')}°C")
                    
                    # Power
                    if 'power_W_mean' in tel_stats:
                        power_min = tel_stats.get('power_W_min', 0)
                        power_max = tel_stats.get('power_W_max', 0)
                        log.info(f"    Power:       {power_min:.0f}W / {tel_stats['power_W_mean']:.0f}W / {power_max:.0f}W")
                    
                    # Memory Usage
                    if 'mem_used_MB_mean' in tel_stats:
                        min_gb = tel_stats.get('mem_used_MB_min', 0) / 1024
                        mean_gb = tel_stats['mem_used_MB_mean'] / 1024
                        max_gb = tel_stats.get('mem_used_MB_max', 0) / 1024
                        log.info(f"    Memory Used: {min_gb:.1f}GB / {mean_gb:.1f}GB / {max_gb:.1f}GB")
                    
                    # VBST Sync (NVIDIA)
                    if 'vbst_sync_mean' in tel_stats:
                        log.info(f"    VBST Sync:   {tel_stats.get('vbst_sync_min', 'N/A')} / {tel_stats['vbst_sync_mean']:.1f} / {tel_stats.get('vbst_sync_max', 'N/A')}")
        
        # Display tabular benchmark summary
        log.info("")
        log.info("="*80)
        log.info("BENCHMARK SUMMARY")
        log.info("="*80)
        
        if results:
            benchmark_groups = _group_summary_benchmarks(results, args.efficiency_warn_pct)
            for test_key in sorted(benchmark_groups.keys()):
                group = benchmark_groups[test_key]
                results_list = group['results']

                log.info("")
                log.info(f"Test: {group['display_label']}")
                log.info(f"{'GPU':<4} | {'Serial':<12} | {'Performance':<13} | {'Power(avg)':<10} | {'Temp(max)':<9} | {'Status':<6} | Notes")
                log.info(f"{'-'*4}+{'-'*14}+{'-'*15}+{'-'*12}+{'-'*11}+{'-'*8}+{'-'*20}")

                for r in results_list:
                    log.info(_format_summary_table_row(r, group['unit']))

                # Aggregate stats if multi-GPU
                unique_gpus = len(set(r['gpu'] for r in results_list))
                values = [r['performance'] for r in results_list if r['performance'] is not None]
                if unique_gpus > 1 and values:
                    aggregate = sum(values)
                    cv = (statistics.stdev(values) / statistics.mean(values) * 100.0) if len(values) > 1 else 0.0
                    log.info("")
                    log.info(f"Aggregate: {aggregate:.1f} {group['unit']} across {unique_gpus} GPUs | Variation: CV={cv:.1f}%")
        
        for warning in sibling_temp_warnings:
            log.warning(warning.message)

        log.info("")
        log.info("="*80)
        for closing in (_multi_gpu_melt_closing_line(results), _multi_gpu_correctness_closing_line(results)):
            if closing:
                log.info(closing)
                log.info("="*80)
    
    # Export the summary CSV on single- and multi-GPU runs alike
    if args.summary_csv and results:
        summary_rows = _build_summary_rows(results, args.efficiency_warn_pct)
        if summary_rows:
            _write_summary_csv(summary_rows, args.summary_csv, log)

    # Export JSON if requested
    if args.json_output and results:
        export_json_results(results, args, log)

    if all_benchmarks_skipped(results):
        log.warning("Every selected benchmark was SKIPPED on every device; nothing was measured")
    exit_code = run_exit_code(results)
    if exit_code:
        log.error(f"Correctness check failed on {_gpus_with_wrong_results(results)}; exiting with code {exit_code}")
        sys.exit(exit_code)


def _skip_json(skip: dict) -> dict:
    return {"name": skip['name'], "dtype": skip['params']['dtype'], "unit": skip['unit'], "reason": skip['reason']}


def export_json_results(results, args, log):
    """Export benchmark results to JSON file."""
    import json
    import socket
    from datetime import datetime
    
    hostname = socket.gethostname().split('.', 1)[0]
    output_path = _unique_output_path(args.json_output)
    
    try:
        # Build comprehensive JSON structure
        export_data = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "hostname": hostname,
                "torch_version": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "config_file": args.config if args.config else None,
            },
            "runtime_args": {
                "duration": args.duration,
                "min_iterations": args.min_iterations,
                "max_iterations": args.max_iterations,
                "warmup": args.warmup,
                "verbose": args.verbose,
            },
            "gpus": []
        }
        
        # Add CUDA version if available
        if torch.cuda.is_available():
            export_data["metadata"]["cuda_version"] = torch.version.cuda
        
        # Add per-GPU results
        for result in results:
            gpu_data = {
                "gpu_index": result['gpu_index'],
                "model": result['model'],
                "serial": result['serial'],
                "benchmarks": [],
                "skipped": [_skip_json(skip) for skip in result.get('skipped', [])],
                "final_telemetry": result['final_telemetry'],
                "telemetry_stats": result['telemetry_stats']
            }
            
            # Add benchmark results
            for bench in result.get('benchmarks', []):
                if bench:
                    bench_data = {
                        "name": bench['name'],
                        "unit": bench['unit'],
                        "min": bench['min'],
                        "mean": bench['mean'],
                        "max": bench['max'],
                        "params": bench.get('params', {}),
                        "telemetry": bench.get('telemetry', {}),
                        "iteration_telemetry": bench.get('iteration_telemetry', []),
                        "validation": bench.get('validation', {}),
                    }
                    bench_data.update({k: bench[k] for k in MELT_RESULT_FIELDS if k in bench})
                    gpu_data["benchmarks"].append(bench_data)
            
            export_data["gpus"].append(gpu_data)
        
        # Write JSON file
        with open(output_path, 'w') as f:
            json.dump(export_data, f, indent=2, default=str)
        
        log.info(f"JSON results exported to: {output_path}")
        
    except Exception as e:
        log.error(f"Failed to export JSON: {e}")


if __name__ == "__main__":
    main()
