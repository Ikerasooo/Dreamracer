#!/usr/bin/env python3
"""
Offline sanity checks for the reward functions in utils.py.
Run: python src/deepracer_simulation/deepracer_simulation/test_reward.py
No Gazebo needed.
"""
import sys, os, math, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from utils import (
    calculate_reward, compute_speed_along_track,
    compute_track_direction, RewardConfig, generate_waypoint_spawns
)

PASS = 0
FAIL = 0

def check(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  ✅ {name}")
    else:
        FAIL += 1
        print(f"  ❌ {name}  {detail}")


def make_circle_track(radius=5.0, n_points=400):
    """Make a circle track centered at origin. Waypoints go counter-clockwise."""
    angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    return np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])


def test_speed_along_track_body_frame():
    """Test that speed projection works correctly with body-frame velocity."""
    print("\n=== Test: Speed along track (body frame) ===")

    # Car driving NORTH at 4 m/s
    yaw = math.pi / 2  # facing north
    body_vel = np.array([4.0, 0.0, 0.0])  # forward in body frame
    track_dir = np.array([0.0, 1.0])  # track goes north

    try:
        speed = compute_speed_along_track(body_vel, track_dir, yaw)
        check("North: speed ≈ 4.0", abs(speed - 4.0) < 0.01,
              f"got {speed:.3f}")
    except TypeError:
        # Signature without yaw: regression of the body-frame speed projection
        speed_old = compute_speed_along_track(body_vel, track_dir)
        check("North: speed ≈ 4.0 (OLD BUG — missing yaw param)",
              False, f"got {speed_old:.3f} (should be 4.0)")

    # Car driving WEST at 3 m/s
    yaw = math.pi
    body_vel = np.array([3.0, 0.0, 0.0])
    track_dir = np.array([-1.0, 0.0])  # track goes west

    try:
        speed = compute_speed_along_track(body_vel, track_dir, yaw)
        check("West: speed ≈ 3.0", abs(speed - 3.0) < 0.01,
              f"got {speed:.3f}")
    except TypeError:
        speed_old = compute_speed_along_track(body_vel, track_dir)
        check("West: speed ≈ 3.0 (OLD BUG)", False,
              f"got {speed_old:.3f}")

    # Car driving SOUTH at 2 m/s
    yaw = -math.pi / 2
    body_vel = np.array([2.0, 0.0, 0.0])
    track_dir = np.array([0.0, -1.0])  # track goes south

    try:
        speed = compute_speed_along_track(body_vel, track_dir, yaw)
        check("South: speed ≈ 2.0", abs(speed - 2.0) < 0.01,
              f"got {speed:.3f}")
    except TypeError:
        speed_old = compute_speed_along_track(body_vel, track_dir)
        check("South: speed ≈ 2.0 (OLD BUG)", False,
              f"got {speed_old:.3f}")


def test_reward_consistency_around_track():
    """Test that reward is consistent regardless of track direction angle."""
    print("\n=== Test: Reward consistency around circular track ===")
    
    waypoints = make_circle_track(radius=5.0, n_points=400)
    spacing = 2 * math.pi * 5.0 / 400  # ≈ 0.0785m
    config = RewardConfig()
    
    rewards = []
    for i in range(0, 400, 20):  # Test 20 points around track
        # Car is on-center, driving forward at 3 m/s along track direction
        pos = np.array([waypoints[i, 0], waypoints[i, 1], 0.05])
        prev_idx = i
        cur_idx = (i + 3) % 400  # Advanced 3 waypoints
        
        # Track direction at this point
        track_dir = compute_track_direction(waypoints, i, spacing)
        yaw = math.atan2(track_dir[1], track_dir[0])
        
        # Body-frame velocity: 3 m/s forward
        body_vel = np.array([3.0, 0.0, 0.0])
        
        reward, components, crash = calculate_reward(
            position=pos, velocity=body_vel, yaw=yaw,
            waypoints=waypoints, track_width=1.2,
            closest_idx=cur_idx, prev_closest_idx=prev_idx,
            prev_steering=0.0, current_steering=0.0,
            config=config, waypoint_spacing=spacing,
        )
        rewards.append(reward)
    
    mean_r = np.mean(rewards)
    std_r = np.std(rewards)
    min_r = np.min(rewards)
    max_r = np.max(rewards)
    
    print(f"  Rewards across 20 track positions: mean={mean_r:.3f}, "
          f"std={std_r:.3f}, min={min_r:.3f}, max={max_r:.3f}")
    
    check("Mean reward > 0.5", mean_r > 0.5,
          f"mean={mean_r:.3f} — too low, velocity bug likely present")
    check("Std/Mean < 0.2 (consistent)", std_r / max(mean_r, 0.01) < 0.2,
          f"std/mean={std_r/max(mean_r,0.01):.3f} — too variable across angles")
    check("Min reward > 0", min_r > 0,
          f"min={min_r:.3f} — negative reward for forward driving = BUG")
    check("No false backward penalty", all(r > 0 for r in rewards),
          f"Some rewards negative: {[f'{r:.2f}' for r in rewards if r < 0]}")


def test_backward_detection():
    """Test backward penalty only triggers when actually going backward."""
    print("\n=== Test: Backward detection ===")
    
    waypoints = make_circle_track(radius=5.0, n_points=400)
    spacing = 2 * math.pi * 5.0 / 400
    config = RewardConfig()
    
    # Test at a point where track goes north-east (45°)
    idx = 50  # ~45° on the circle
    track_dir = compute_track_direction(waypoints, idx, spacing)
    yaw_forward = math.atan2(track_dir[1], track_dir[0])
    yaw_backward = yaw_forward + math.pi  # driving backward
    
    pos = np.array([waypoints[idx, 0], waypoints[idx, 1], 0.05])
    
    # Forward: body vel = [3, 0, 0], yaw aligned with track
    r_fwd, c_fwd, _ = calculate_reward(
        position=pos, velocity=np.array([3.0, 0, 0]), yaw=yaw_forward,
        waypoints=waypoints, track_width=1.2,
        closest_idx=idx, prev_closest_idx=idx,
        prev_steering=0.0, current_steering=0.0,
        config=config, waypoint_spacing=spacing,
    )
    
    # Backward: body vel = [3, 0, 0] but yaw is reversed
    r_bwd, c_bwd, _ = calculate_reward(
        position=pos, velocity=np.array([3.0, 0, 0]), yaw=yaw_backward,
        waypoints=waypoints, track_width=1.2,
        closest_idx=idx, prev_closest_idx=idx,
        prev_steering=0.0, current_steering=0.0,
        config=config, waypoint_spacing=spacing,
    )
    
    check("Forward driving: positive speed component", c_fwd.get('speed', 0) > 0,
          f"speed={c_fwd.get('speed', 0):.3f}")
    check("Forward driving: no backward penalty", c_fwd.get('backward', 0) == 0,
          f"backward={c_fwd.get('backward', 0):.3f}")
    check("Backward driving: backward penalty applied", c_bwd.get('backward', 0) < 0,
          f"backward={c_bwd.get('backward', 0):.3f}")
    check("Forward > Backward reward", r_fwd > r_bwd,
          f"fwd={r_fwd:.3f}, bwd={r_bwd:.3f}")


def test_spawn_points():
    """Test spawn point generation and bidirectional indexing."""
    print("\n=== Test: Spawn points ===")
    
    waypoints = make_circle_track(radius=5.0, n_points=400)
    spawns = generate_waypoint_spawns(waypoints, num_spawns=30, bidirectional=True)
    
    check("60 total spawns (30 × 2)", len(spawns) == 60,
          f"got {len(spawns)}")
    
    # Check interleaving: even=forward, odd=reverse
    fwd_count = sum(1 for s in spawns if not (len(s) > 4 and s[4]))
    rev_count = sum(1 for s in spawns if len(s) > 4 and s[4])
    check("30 forward + 30 reverse", fwd_count == 30 and rev_count == 30,
          f"fwd={fwd_count}, rev={rev_count}")
    
    # Check that forward/reverse pairs share same XY
    for i in range(0, len(spawns), 2):
        if i + 1 < len(spawns):
            fwd = spawns[i]
            rev = spawns[i + 1]
            dist = math.sqrt((fwd[0] - rev[0])**2 + (fwd[1] - rev[1])**2)
            if dist > 0.01:
                check(f"Pair {i}/{i+1} same position", False,
                      f"dist={dist:.4f}")
                break
    else:
        check("All fwd/rev pairs share same XY", True)


def test_progress_reward_magnitude():
    """Test that progress reward has reasonable magnitude."""
    print("\n=== Test: Progress reward magnitude ===")
    
    waypoints = make_circle_track(radius=5.0, n_points=400)
    spacing = 2 * math.pi * 5.0 / 400  # ≈ 0.0785m
    config = RewardConfig()
    
    # Simulate: car advances 3 waypoints in one step (≈ 0.24m at 3m/s)
    idx = 100
    pos = np.array([waypoints[idx + 3, 0], waypoints[idx + 3, 1], 0.05])
    track_dir = compute_track_direction(waypoints, idx + 3, spacing)
    yaw = math.atan2(track_dir[1], track_dir[0])
    
    reward, comp, crash = calculate_reward(
        position=pos, velocity=np.array([3.0, 0, 0]), yaw=yaw,
        waypoints=waypoints, track_width=1.2,
        closest_idx=idx + 3, prev_closest_idx=idx,
        prev_steering=0.0, current_steering=0.0,
        config=config, waypoint_spacing=spacing,
    )
    
    print(f"  Components: {', '.join(f'{k}={v:.4f}' for k, v in comp.items())}")
    
    progress_r = comp.get('progress', 0)
    speed_r = comp.get('speed', 0)
    heading_r = comp.get('heading', 0)
    
    check("Progress > 0.5",    progress_r > 0.5, f"progress={progress_r:.4f}")
    check("Speed > 0",         speed_r > 0,      f"speed={speed_r:.4f}")
    check("Heading > 0",       heading_r > 0,    f"heading={heading_r:.4f}")
    check("Total reward > 0.8", reward > 0.8,    f"total={reward:.4f}")
    check("No crash", not crash)


if __name__ == '__main__':
    print("=" * 60)
    print("🔍 REWARD SYSTEM DIAGNOSTIC")
    print("=" * 60)
    
    test_speed_along_track_body_frame()
    test_reward_consistency_around_track()
    test_backward_detection()
    test_spawn_points()
    test_progress_reward_magnitude()
    
    print(f"\n{'=' * 60}")
    print(f"Results: {PASS} passed, {FAIL} failed")
    if FAIL > 0:
        print("⚠️  FAILURES — apply fixes from analysis")
        sys.exit(1)
    else:
        print("✅ All tests passed")
    print(f"{'=' * 60}")