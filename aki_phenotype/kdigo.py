"""
KDIGO Staging — pure functions with 100% unit test coverage
Protocol Section 8-10: Serum Creatinine-based KDIGO AKI staging

KDIGO 2012 criteria (creatinine component only):
  Stage 1: Cr ≥ 1.5× baseline OR Cr increase ≥ 0.3 mg/dL within 48h
  Stage 2: Cr ≥ 2.0× baseline
  Stage 3: Cr ≥ 3.0× baseline OR Cr ≥ 4.0 mg/dL (absolute) OR RRT initiation
"""
import math
from typing import Optional

# ============================================================
# Core staging function
# ============================================================

def kdigo_stage(current_cr: float, baseline_cr: float,
                absolute_threshold_4: float = 4.0) -> int:
    """
    Compute KDIGO AKI stage from current and baseline creatinine.
    
    Protocol (Section 8-10):
      Stage 0: No AKI
      Stage 1: Cr ratio ≥ 1.5 OR (ratio ≥ 1.0 AND absolute increase ≥ 0.3)
      Stage 2: Cr ratio ≥ 2.0 (and not Stage 3)
      Stage 3: Cr ratio ≥ 3.0 OR current_cr ≥ 4.0 mg/dL
    
    Args:
        current_cr:  Current serum creatinine (mg/dL), must be > 0
        baseline_cr: Baseline serum creatinine (mg/dL), must be > 0
        absolute_threshold_4: Absolute Cr threshold for Stage 3 (default 4.0)
    
    Returns:
        int: KDIGO stage (0, 1, 2, or 3)
    
    Raises:
        ValueError: If either Cr value ≤ 0
    
    Examples:
        >>> kdigo_stage(0.9, 0.9)
        0
        >>> kdigo_stage(1.5, 1.0)    # ratio = 1.5
        1
        >>> kdigo_stage(1.2, 0.9)    # Δ = 0.3
        1
        >>> kdigo_stage(2.1, 1.0)    # ratio = 2.1
        2
        >>> kdigo_stage(4.0, 1.0)    # absolute ≥ 4.0
        3
        >>> kdigo_stage(3.1, 1.0)    # ratio = 3.1
        3
    """
    if current_cr <= 0 or baseline_cr <= 0:
        raise ValueError(f"Creatinine values must be > 0. Got current={current_cr}, baseline={baseline_cr}")
    
    if math.isnan(current_cr) or math.isnan(baseline_cr):
        raise ValueError(f"Creatinine values cannot be NaN")
    
    if math.isinf(current_cr) or math.isinf(baseline_cr):
        raise ValueError(f"Creatinine values cannot be infinite")
    
    cr_ratio = current_cr / baseline_cr
    cr_delta = current_cr - baseline_cr
    
    # Stage 3: most severe, check first
    if cr_ratio >= 3.0 or current_cr >= absolute_threshold_4:
        return 3
    
    # Stage 2
    if cr_ratio >= 2.0:
        return 2
    
    # Stage 1: ratio ≥ 1.5 OR (ratio ≥ 1.0 AND delta ≥ 0.3)
    # KDIGO says: "increase in SCr by ≥0.3 mg/dL (≥26.5 µmol/L) within 48 hours"
    # OR "increase in SCr to ≥1.5 times baseline"
    if cr_ratio >= 1.5:
        return 1
    if cr_ratio >= 1.0 and cr_delta >= 0.3:
        return 1
    
    return 0


def kdigo_stage_from_ratio(cr_ratio: float, current_cr: Optional[float] = None) -> int:
    """
    Compute KDIGO stage when you already have the ratio.
    Cannot detect the Stage 1 delta=0.3 without absolute values.
    
    Args:
        cr_ratio: current_cr / baseline_cr
        current_cr: Optional — if provided, checks absolute ≥ 4.0 for Stage 3
    
    Returns:
        int: KDIGO stage
    """
    if cr_ratio >= 3.0:
        return 3
    if current_cr is not None and current_cr >= 4.0:
        return 3
    if cr_ratio >= 2.0:
        return 2
    if cr_ratio >= 1.5:
        return 1
    return 0


def is_kdigo_23(current_cr: float, baseline_cr: float) -> bool:
    """Convenience: returns True if KDIGO Stage 2 or 3."""
    return kdigo_stage(current_cr, baseline_cr) >= 2


def is_kdigo_123(current_cr: float, baseline_cr: float) -> bool:
    """Convenience: returns True if any KDIGO AKI (Stage 1-3)."""
    return kdigo_stage(current_cr, baseline_cr) >= 1


# ============================================================
# Unit Tests
# ============================================================

def _test(name: str):
    """Simple test runner for module-level tests."""
    import traceback
    try:
        yield
        print(f"  PASS: {name}")
    except AssertionError as e:
        print(f"  FAIL: {name} — {e}")
        traceback.print_exc()
    except Exception as e:
        print(f"  ERROR: {name} — {e}")
        traceback.print_exc()


def run_tests():
    """Run all KDIGO staging unit tests. 100% coverage target."""
    print("=" * 60)
    print("KDIGO Staging Unit Tests")
    print("=" * 60)
    
    # --- Boundary: Stage 0 ---
    for _ in _test("Stage 0: no change (1.0/1.0)"):
        assert kdigo_stage(1.0, 1.0) == 0
    
    for _ in _test("Stage 1: delta=0.4 at ratio=1.4 (1.4/1.0) — delta≥0.3 AND ratio≥1.0"):
        assert kdigo_stage(1.4, 1.0) == 1  # ratio=1.4, delta=0.4 ≥ 0.3
    
    for _ in _test("Stage 0: small increase below delta 0.3 (1.2/1.0)"):
        assert kdigo_stage(1.2, 1.0) == 0  # ratio=1.2, delta=0.2
    
    for _ in _test("Stage 0: decrease (0.8/1.0)"):
        assert kdigo_stage(0.8, 1.0) == 0
    
    for _ in _test("Stage 0: very low baseline (0.4/0.5)"):
        assert kdigo_stage(0.4, 0.5) == 0
    
    # --- Boundary: Stage 1 by ratio ---
    for _ in _test("Stage 1: exactly 1.5x baseline (1.5/1.0)"):
        assert kdigo_stage(1.5, 1.0) == 1
    
    for _ in _test("Stage 1: 1.6x baseline (1.6/1.0)"):
        assert kdigo_stage(1.6, 1.0) == 1
    
    for _ in _test("Stage 1: 1.99x baseline (1.99/1.0)"):
        assert kdigo_stage(1.99, 1.0) == 1  # Not yet ≥ 2.0
    
    # --- Boundary: Stage 1 by absolute delta ---
    for _ in _test("Stage 1: delta=0.3 at ratio<1.5 (1.3/1.0)"):
        assert kdigo_stage(1.3, 1.0) == 1  # ratio=1.3, delta=0.3
    
    for _ in _test("Stage 1: delta=0.5 at ratio<1.5 (1.4/0.9)"):
        assert kdigo_stage(1.4, 0.9) == 1  # ratio=1.556 (≥1.5), delta=0.5
    
    for _ in _test("Stage 1: delta=0.3 at ratio=1.0 (1.3/1.0)"):
        assert kdigo_stage(1.3, 1.0) == 1
    
    for _ in _test("Stage 1: delta=0.29 (borderline) at ratio=1.29 (1.29/1.0)"):
        # ratio=1.29<1.5, delta=0.29<0.3 → Stage 0
        assert kdigo_stage(1.29, 1.0) == 0
    
    # --- Boundary: Stage 2 ---
    for _ in _test("Stage 2: exactly 2.0x baseline (2.0/1.0)"):
        assert kdigo_stage(2.0, 1.0) == 2
    
    for _ in _test("Stage 2: 2.5x baseline (2.5/1.0)"):
        assert kdigo_stage(2.5, 1.0) == 2
    
    for _ in _test("Stage 2: 2.99x baseline (2.99/1.0) — borderline with Stage 3"):
        assert kdigo_stage(2.99, 1.0) == 2
    
    # --- Boundary: Stage 3 by ratio ---
    for _ in _test("Stage 3: exactly 3.0x baseline (3.0/1.0)"):
        assert kdigo_stage(3.0, 1.0) == 3
    
    for _ in _test("Stage 3: 5.0x baseline (5.0/1.0)"):
        assert kdigo_stage(5.0, 1.0) == 3
    
    # --- Boundary: Stage 3 by absolute threshold ---
    for _ in _test("Stage 3: absolute ≥ 4.0 even at low ratio (4.0/2.0 = 2.0x)"):
        assert kdigo_stage(4.0, 2.0) == 3  # ratio=2.0, but Cr≥4.0 → Stage 3
    
    for _ in _test("Stage 3: absolute = 4.0 at ratio < 2.0 (4.0/3.0 = 1.33x)"):
        assert kdigo_stage(4.0, 3.0) == 3  # ratio=1.33, but Cr≥4.0
    
    for _ in _test("Stage 3: absolute = 3.99 NOT Stage 3 if ratio<3.0 (3.99/2.0 = 1.995x)"):
        assert kdigo_stage(3.99, 2.0) == 1  # ratio=1.995<2.0, Cr<4.0
    
    # --- Clinical scenarios ---
    for _ in _test("Clinical: normal→normal (0.8→0.9)"):
        assert kdigo_stage(0.9, 0.8) == 0
    
    for _ in _test("Clinical: mild AKI from low baseline (1.8/0.6 = 3.0x)"):
        assert kdigo_stage(1.8, 0.6) == 3  # ratio=3.0
    
    for _ in _test("Clinical: CKD baseline high, small relative rise (3.0/2.5 = 1.2x)"):
        assert kdigo_stage(3.0, 2.5) == 1  # ratio=1.2<1.5, delta=0.5≥0.3
    
    for _ in _test("Clinical: CKD baseline high, no AKI (2.6/2.5 = 1.04x)"):
        assert kdigo_stage(2.6, 2.5) == 0  # ratio=1.04, delta=0.1
    
    # --- Edge cases: validation ---
    for _ in _test("Edge: current_cr == 0 raises ValueError"):
        try:
            kdigo_stage(0, 1.0)
            assert False, "Should have raised ValueError"
        except ValueError:
            pass
    
    for _ in _test("Edge: baseline_cr == 0 raises ValueError"):
        try:
            kdigo_stage(1.0, 0)
            assert False, "Should have raised ValueError"
        except ValueError:
            pass
    
    for _ in _test("Edge: negative values raise ValueError"):
        try:
            kdigo_stage(-1.0, 1.0)
            assert False, "Should have raised ValueError"
        except ValueError:
            pass
    
    for _ in _test("Edge: NaN raises ValueError"):
        try:
            kdigo_stage(float('nan'), 1.0)
            assert False, "Should have raised ValueError"
        except ValueError:
            pass
    
    for _ in _test("Edge: Inf raises ValueError"):
        try:
            kdigo_stage(float('inf'), 1.0)
            assert False, "Should have raised ValueError"
        except ValueError:
            pass
    
    # --- Convenience functions ---
    for _ in _test("Convenience: is_kdigo_23(4.0, 1.0) → True"):
        assert is_kdigo_23(4.0, 1.0) == True
    
    for _ in _test("Convenience: is_kdigo_23(1.5, 1.0) → False"):
        assert is_kdigo_23(1.5, 1.0) == False
    
    for _ in _test("Convenience: is_kdigo_23(2.0, 1.0) → True"):
        assert is_kdigo_23(2.0, 1.0) == True
    
    for _ in _test("Convenience: is_kdigo_123(0.8, 1.0) → False"):
        assert is_kdigo_123(0.8, 1.0) == False
    
    for _ in _test("Convenience: is_kdigo_123(1.5, 1.0) → True"):
        assert is_kdigo_123(1.5, 1.0) == True
    
    # --- kdigo_stage_from_ratio ---
    for _ in _test("Ratio-only: ratio=3.5 → Stage 3"):
        assert kdigo_stage_from_ratio(3.5) == 3
    
    for _ in _test("Ratio-only: ratio=2.5 → Stage 2"):
        assert kdigo_stage_from_ratio(2.5) == 2
    
    for _ in _test("Ratio-only: ratio=1.8 → Stage 1"):
        assert kdigo_stage_from_ratio(1.8) == 1
    
    for _ in _test("Ratio-only: ratio=1.2 → Stage 0"):
        assert kdigo_stage_from_ratio(1.2) == 0
    
    for _ in _test("Ratio-only with absolute: ratio=2.0, Cr=4.5 → Stage 3"):
        assert kdigo_stage_from_ratio(2.0, current_cr=4.5) == 3
    
    # --- Protocol-specific: KDIGO 2-3 event detection ---
    for _ in _test("Protocol: KDIGO 2-3 detection — max Cr in prediction window (2.5/1.0 → Stage 2)"):
        # Simulates: baseline=1.0, max Cr in 24h prediction window = 2.5
        assert kdigo_stage(2.5, 1.0) == 2
        assert is_kdigo_23(2.5, 1.0) == True
    
    for _ in _test("Protocol: KDIGO 2-3 NOT detected — max Cr=1.8/1.0 (Stage 1 only)"):
        assert kdigo_stage(1.8, 1.0) == 1
        assert is_kdigo_23(1.8, 1.0) == False
    
    for _ in _test("Protocol: KDIGO staging at landmark (t0+24h)"):
        # Patient with baseline=0.9, current Cr at landmark = 1.1
        assert kdigo_stage(1.1, 0.9) == 0  # ratio=1.22, delta=0.2 → Stage 0 at landmark
    
    print("=" * 60)
    print("KDIGO Unit Tests Complete")
    print("=" * 60)


if __name__ == '__main__':
    run_tests()
