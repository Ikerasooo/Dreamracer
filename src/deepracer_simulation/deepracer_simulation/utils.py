"""
Shared utilities for training and evaluation:
- Waypoint extraction from track meshes
- Reward calculation
- Domain randomization
- Lap and progress tracking
"""

import os
import math
import numpy as np
import xml.etree.ElementTree as ET
from scipy.spatial import KDTree
from scipy.ndimage import uniform_filter, maximum_filter, minimum_filter
from dataclasses import dataclass
from typing import Tuple, Dict, Optional

# cv2 is deliberately not imported: it conflicts with the conda environment's
# numpy/libgeos/libspatialite stack. Image processing uses numpy and
# scipy.ndimage instead.


def extract_waypoints(dae_file: str, step: int = 1) -> Tuple[np.ndarray, float, float]:
    """
    Extract track centerline from Collada DAE file.
    
    Args:
        dae_file: Path to the .dae track file
        step: Sample every Nth waypoint (1 = all waypoints)
    
    Returns:
        waypoints: Nx2 array of (x, y) coordinates
        thickness: Track width in meters
        length: Track length in meters (computed from actual distances)
    """
    if not os.path.exists(dae_file):
        print(f"Error: Track file not found at {dae_file}")
        return np.array([]), 1.0, 0.0

    try:
        tree = ET.parse(dae_file)
    except Exception as e:
        print(f"XML Error: {e}")
        return np.array([]), 1.0, 0.0

    root = tree.getroot()
    array_id = 'cl-verts-array'
    waypoints = []
    
    found = False
    for float_array in root.iter():
        if float_array.attrib.get('id') == array_id:
            data = list(map(float, float_array.text.strip().split()))
            for i in range(0, len(data), 12 * step):
                if i + 11 < len(data):
                    points = [data[i:i+3], data[i+3:i+6], data[i+6:i+9], data[i+9:i+12]]
                    center = [sum([p[0] for p in points])/4, sum([p[1] for p in points])/4]
                    waypoints.append(center)
            found = True
            break
            
    if not found:
        print(f"Warning: No waypoints found in {os.path.basename(dae_file)}")

    thickness = 1.20  # Standard DeepRacer track width
    
    # Compute actual track length from waypoint distances
    wp = np.array(waypoints)
    if len(wp) > 1:
        diffs = np.diff(wp, axis=0)
        seg_lengths = np.linalg.norm(diffs, axis=1)
        # Add closing segment (last → first)
        close_dist = np.linalg.norm(wp[0] - wp[-1])
        length = float(np.sum(seg_lengths) + close_dist)
    else:
        length = 0.0
    
    return wp, thickness, length


@dataclass
class DomainRandomizerConfig:
    """
    Configuration for domain randomization.

    Presets: light (small variations, suitable for fine-tuning), medium (the
    dataclass defaults) and aggressive (strong variations that force the agent
    to rely on track structure).
    """
    enabled: bool = True
    
    # Brightness variation (simulates lighting changes)
    brightness_range: Tuple[float, float] = (-0.15, 0.15)
    
    # Gaussian noise (simulates camera sensor noise)
    noise_std: float = 0.04
    
    # Motion blur probability (simulates high-speed motion)
    blur_prob: float = 0.08
    blur_kernel_sizes: Tuple[int, ...] = (3, 5, 7)
    
    # Contrast variation
    contrast_range: Tuple[float, float] = (0.8, 1.2)
    
    # Saturation variation
    saturation_range: Tuple[float, float] = (0.7, 1.3)
    
    # Hue shift (makes the agent color-invariant)
    hue_shift_range: Tuple[float, float] = (-10, 10)  # Degrees
    
    # Random cutout (forces learning of partial views)
    cutout_prob: float = 0.1
    cutout_size_range: Tuple[float, float] = (0.05, 0.15)  # Fraction of image
    
    # Color channel shuffle probability
    channel_shuffle_prob: float = 0.02
    
    # Grayscale conversion probability (track lines are visible in any color)
    grayscale_prob: float = 0.05
    
    # Random erosion/dilation of edges (simulates different line thicknesses)
    edge_morph_prob: float = 0.08
    edge_morph_kernel: int = 3
    
    # Random zoom crop (simulates different camera FOVs / perspectives)
    random_crop_prob: float = 0.1
    random_crop_range: Tuple[float, float] = (0.85, 1.0)  # fraction of original
    
    @classmethod
    def light(cls) -> 'DomainRandomizerConfig':
        """Light randomization - minimal changes."""
        return cls(
            enabled=True,
            brightness_range=(-0.05, 0.05),
            noise_std=0.02,
            blur_prob=0.02,
            contrast_range=(0.95, 1.05),
            saturation_range=(0.95, 1.05),
            hue_shift_range=(0, 0),
            cutout_prob=0.0,
            channel_shuffle_prob=0.0,
            grayscale_prob=0.0,
            edge_morph_prob=0.0,
            random_crop_prob=0.0,
        )
    
    @classmethod
    def medium(cls) -> 'DomainRandomizerConfig':
        """Medium randomization (the dataclass defaults)."""
        return cls()  # Uses defaults
    
    @classmethod
    def aggressive(cls) -> 'DomainRandomizerConfig':
        """Aggressive randomization - forces structure learning."""
        return cls(
            enabled=True,
            brightness_range=(-0.25, 0.25),
            noise_std=0.06,
            blur_prob=0.15,
            blur_kernel_sizes=(3, 5, 7, 9),
            contrast_range=(0.6, 1.4),
            saturation_range=(0.5, 1.5),
            hue_shift_range=(-20, 20),
            cutout_prob=0.15,
            cutout_size_range=(0.08, 0.20),
            channel_shuffle_prob=0.05,
            grayscale_prob=0.10,
            edge_morph_prob=0.15,
            edge_morph_kernel=3,
            random_crop_prob=0.15,
            random_crop_range=(0.80, 1.0),
        )


class DomainRandomizer:
    """
    Applies visual perturbations to camera images for generalization.

    The perturbations (hue shift, grayscale, brightness/contrast, cutout,
    noise, blur, line-thickness changes, zoom) prevent the agent from
    memorizing exact pixel values and force it to rely on the visible track
    boundaries. All operations use numpy/scipy only (no cv2).
    """
    
    def __init__(self, config: Optional[DomainRandomizerConfig] = None):
        self.config = config or DomainRandomizerConfig()
        self.apply_count = 0
    
    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Apply randomization to a single image."""
        # Guard clause: Handle None or invalid images gracefully
        if image is None:
            print("[DomainRandomizer] Warning: Received None image, returning blank frame")
            return np.zeros((64, 64, 3), dtype=np.uint8)
        
        if not isinstance(image, np.ndarray) or image.size == 0:
            print(f"[DomainRandomizer] Warning: Invalid image (type={type(image)}), returning blank frame")
            return np.zeros((64, 64, 3), dtype=np.uint8)
        
        # Ensure image has correct shape (H, W, 3)
        if len(image.shape) != 3 or image.shape[2] != 3:
            print(f"[DomainRandomizer] Warning: Invalid image shape {image.shape}, returning blank frame")
            return np.zeros((64, 64, 3), dtype=np.uint8)
        
        if not self.config.enabled:
            return image
        
        self.apply_count += 1
        
        try:
            # Convert to float [0, 1] for processing
            img = image.astype(np.float32) / 255.0
            
            # 1. Hue shift (color invariance)
            if self.config.hue_shift_range != (0, 0):
                img = self._apply_hue_shift(img)
            
            # 2. Grayscale conversion
            if np.random.random() < self.config.grayscale_prob:
                img = self._apply_grayscale(img)
            
            # 3. Channel shuffle
            if np.random.random() < self.config.channel_shuffle_prob:
                img = self._apply_channel_shuffle(img)
            
            # 4. Brightness variation
            if self.config.brightness_range[1] > 0:
                brightness = np.random.uniform(*self.config.brightness_range)
                img = img + brightness
            
            # 5. Contrast variation
            if self.config.contrast_range != (1.0, 1.0):
                contrast = np.random.uniform(*self.config.contrast_range)
                img = (img - 0.5) * contrast + 0.5
            
            # 6. Saturation variation
            if self.config.saturation_range != (1.0, 1.0):
                img = self._apply_saturation(img)
            
            # 7. Gaussian noise
            if self.config.noise_std > 0:
                noise = np.random.normal(0, self.config.noise_std, img.shape)
                img = img + noise
            
            # 8. Motion blur (pure numpy box blur)
            if np.random.random() < self.config.blur_prob:
                kernel_size = int(np.random.choice(self.config.blur_kernel_sizes))
                img = self._apply_blur(img, kernel_size)
            
            # 9. Random cutout (occlusion)
            if np.random.random() < self.config.cutout_prob:
                img = self._apply_cutout(img)
            
            # 10. Edge morphology (line thickness variation)
            if np.random.random() < self.config.edge_morph_prob:
                img = self._apply_edge_morph(img)
            
            # 11. Random zoom crop
            if np.random.random() < self.config.random_crop_prob:
                img = self._apply_random_crop(img)
            
            # Clip and convert back to uint8
            img = np.clip(img, 0, 1) * 255
            return img.astype(np.uint8)
            
        except Exception as e:
            print(f"[DomainRandomizer] Error during processing: {e}, returning original image")
            if isinstance(image, np.ndarray) and image.dtype == np.uint8:
                return image
            elif isinstance(image, np.ndarray):
                return np.clip(image, 0, 255).astype(np.uint8)
            return np.zeros((64, 64, 3), dtype=np.uint8)
    
    # Pure-numpy blur (replaces cv2.GaussianBlur)
    
    def _apply_blur(self, img: np.ndarray, kernel_size: int) -> np.ndarray:
        """
        Apply blur using scipy.ndimage.uniform_filter.
        Approximates Gaussian blur without cv2.
        """
        # uniform_filter works on each channel independently
        return uniform_filter(img, size=(kernel_size, kernel_size, 1))
    
    # Pure-numpy edge morphology (replaces cv2.dilate / cv2.erode)
    
    def _apply_edge_morph(self, img: np.ndarray) -> np.ndarray:
        """
        Randomly dilate or erode via scipy.ndimage max/min filter.
        Simulates different line thicknesses without cv2.
        """
        k = self.config.edge_morph_kernel
        # Convert to uint8 range for morphology
        img_u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        
        if np.random.random() < 0.5:
            # Dilate = max filter (thicker bright lines on dark road)
            for c in range(3):
                img_u8[:, :, c] = maximum_filter(img_u8[:, :, c], size=k)
        else:
            # Erode = min filter (thinner bright lines)
            for c in range(3):
                img_u8[:, :, c] = minimum_filter(img_u8[:, :, c], size=k)
        
        return img_u8.astype(np.float32) / 255.0

    # Pure-numpy random crop
    
    def _apply_random_crop(self, img: np.ndarray) -> np.ndarray:
        """
        Random zoom-in crop, resized back via numpy nearest-neighbor.
        """
        h, w = img.shape[:2]
        scale = np.random.uniform(*self.config.random_crop_range)
        
        crop_h = int(h * scale)
        crop_w = int(w * scale)
        if crop_h < 2 or crop_w < 2:
            return img
        
        y0 = np.random.randint(0, h - crop_h + 1)
        x0 = np.random.randint(0, w - crop_w + 1)
        
        cropped = img[y0:y0+crop_h, x0:x0+crop_w]
        
        # Nearest-neighbor resize back to original
        row_idx = (np.arange(h) * crop_h / h).astype(int)
        col_idx = (np.arange(w) * crop_w / w).astype(int)
        return cropped[row_idx][:, col_idx]
    
    # Pure-numpy HSV helpers (replace cv2.cvtColor)
    
    @staticmethod
    def _rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
        """
        Convert float32 RGB [0,1] → HSV where H=[0,360), S=[0,1], V=[0,1].
        Pure numpy, no cv2.
        """
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        maxc = np.maximum(np.maximum(r, g), b)
        minc = np.minimum(np.minimum(r, g), b)
        diff = maxc - minc
        
        # Value
        v = maxc
        
        # Saturation
        s = np.where(maxc > 0, diff / (maxc + 1e-10), 0.0)
        
        # Hue
        h = np.zeros_like(maxc)
        mask = diff > 1e-10
        
        # When max is R
        rm = mask & (maxc == r)
        h[rm] = (60.0 * ((g[rm] - b[rm]) / (diff[rm] + 1e-10))) % 360
        
        # When max is G
        gm = mask & (maxc == g)
        h[gm] = (60.0 * ((b[gm] - r[gm]) / (diff[gm] + 1e-10)) + 120.0) % 360
        
        # When max is B
        bm = mask & (maxc == b)
        h[bm] = (60.0 * ((r[bm] - g[bm]) / (diff[bm] + 1e-10)) + 240.0) % 360
        
        return np.stack([h, s, v], axis=2).astype(np.float32)
    
    @staticmethod
    def _hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
        """
        Convert HSV (H=[0,360), S=[0,1], V=[0,1]) → float32 RGB [0,1].
        Pure numpy, no cv2.
        """
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        
        h60 = h / 60.0
        hi = np.floor(h60).astype(int) % 6
        f = h60 - np.floor(h60)
        
        p = v * (1.0 - s)
        q = v * (1.0 - f * s)
        t = v * (1.0 - (1.0 - f) * s)
        
        rgb = np.zeros_like(hsv)
        
        for idx, (r, g, b) in enumerate([
            (v, t, p),  # hi == 0
            (q, v, p),  # hi == 1
            (p, v, t),  # hi == 2
            (p, q, v),  # hi == 3
            (t, p, v),  # hi == 4
            (v, p, q),  # hi == 5
        ]):
            mask = hi == idx
            rgb[:, :, 0] = np.where(mask, r, rgb[:, :, 0])
            rgb[:, :, 1] = np.where(mask, g, rgb[:, :, 1])
            rgb[:, :, 2] = np.where(mask, b, rgb[:, :, 2])
        
        return np.clip(rgb, 0, 1).astype(np.float32)
    
    def _apply_hue_shift(self, img: np.ndarray) -> np.ndarray:
        """Shift hue using pure numpy HSV conversion."""
        img_clipped = np.clip(img, 0, 1)
        hsv = self._rgb_to_hsv(img_clipped)
        
        shift = np.random.uniform(*self.config.hue_shift_range)
        hsv[:, :, 0] = (hsv[:, :, 0] + shift) % 360
        
        return self._hsv_to_rgb(hsv)
    
    def _apply_saturation(self, img: np.ndarray) -> np.ndarray:
        """Vary saturation using pure numpy HSV conversion."""
        img_clipped = np.clip(img, 0, 1)
        hsv = self._rgb_to_hsv(img_clipped)
        
        factor = np.random.uniform(*self.config.saturation_range)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * factor, 0, 1)
        
        return self._hsv_to_rgb(hsv)
    
    def _apply_grayscale(self, img: np.ndarray) -> np.ndarray:
        """Convert to grayscale (track lines are still visible)."""
        gray = np.mean(img, axis=2, keepdims=True)
        return np.repeat(gray, 3, axis=2)
    
    def _apply_channel_shuffle(self, img: np.ndarray) -> np.ndarray:
        """Shuffle RGB channels randomly."""
        channels = [0, 1, 2]
        np.random.shuffle(channels)
        return img[:, :, channels]
    
    def _apply_cutout(self, img: np.ndarray) -> np.ndarray:
        """Apply random rectangular cutout."""
        h, w = img.shape[:2]
        size_frac = np.random.uniform(*self.config.cutout_size_range)
        
        cut_h = int(h * size_frac)
        cut_w = int(w * size_frac)
        
        y = np.random.randint(0, h - cut_h + 1)
        x = np.random.randint(0, w - cut_w + 1)
        
        mean_color = img.mean()
        img[y:y+cut_h, x:x+cut_w] = mean_color
        
        return img
    
    def get_stats(self) -> Dict[str, any]:
        """Return config for logging."""
        return {
            'domain_rand_enabled': self.config.enabled,
            'brightness_range': self.config.brightness_range,
            'noise_std': self.config.noise_std,
            'blur_prob': self.config.blur_prob,
            'hue_shift': self.config.hue_shift_range,
            'cutout_prob': self.config.cutout_prob,
            'grayscale_prob': self.config.grayscale_prob,
        }


@dataclass
class LapTrackerConfig:
    """Configuration for lap-based episode termination."""
    enabled: bool = True
    max_laps: int = 3                    # End episode after this many laps
    lap_completion_bonus: float = 100.0  # Reward for completing a lap
    min_waypoints_for_lap: float = 0.5   # Fraction of waypoints that must be visited
    progress_bonus_scale: float = 0.0    # 0 = disabled (a per-step bonus encouraged slow driving)


class LapTracker:
    """
    Tracks lap completion for episode termination.

    A lap is counted when the car returns to the start waypoint after visiting
    enough waypoints (min_waypoints_for_lap) and making real progress around
    the track, which prevents "shortcut" laps. The episode ends after max_laps
    laps or on a crash. Lap-based termination lets faster agents finish
    episodes sooner and ensures that successful agents see the whole track.
    """
    
    def __init__(self, 
                 waypoints: np.ndarray, 
                 kd_tree: KDTree,
                 config: Optional[LapTrackerConfig] = None):
        self.waypoints = waypoints
        self.kd_tree = kd_tree
        self.config = config or LapTrackerConfig()
        self.num_waypoints = len(waypoints)

        # Compute waypoint spacing for distance-based thresholds
        if len(waypoints) > 1:
            diffs = np.diff(waypoints, axis=0)
            self.wp_spacing = float(np.mean(np.linalg.norm(diffs, axis=1)))
        else:
            self.wp_spacing = 0.05
        
        # State variables (reset each episode)
        self.laps_completed = 0
        self.start_waypoint_index = 0
        self.last_waypoint_index = 0
        self.waypoints_visited = set()
        self.total_progress = 0
        self.highest_waypoint_reached = 0  # Track furthest point reached
        
    def reset(self, spawn_position: np.ndarray) -> None:
        """Reset lap tracking for new episode."""
        _, self.start_waypoint_index = self.kd_tree.query(spawn_position)
        self.last_waypoint_index = self.start_waypoint_index
        self.laps_completed = 0
        self.waypoints_visited = {self.start_waypoint_index}
        self.total_progress = 0
        self.highest_waypoint_reached = 0
    
    def update(self, current_position: np.ndarray) -> Tuple[float, bool, Dict]:
        """
        Update lap tracking with current position.
        
        Returns:
            bonus_reward: Lap completion bonus (0.0 if no lap completed)
            episode_done: True if max_laps reached
            info: Dictionary with lap tracking information
        """
        if not self.config.enabled:
            return 0.0, False, {'laps_completed': 0, 'lap_progress': 0.0}
        
        _, current_wp_idx = self.kd_tree.query(current_position)
        
        bonus_reward = 0.0
        episode_done = False
        
        # Track waypoint visits - also mark nearby waypoints as visited
        # This handles cases where the car moves fast and skips waypoints
        self._mark_waypoints_visited(current_wp_idx)
        
        # Calculate forward progress
        progress = self._calculate_progress(current_wp_idx)
        
        # Track highest waypoint reached (relative to start)
        relative_progress = self._get_relative_progress(current_wp_idx)
        self.highest_waypoint_reached = max(self.highest_waypoint_reached, relative_progress)
        
        # Check for lap completion
        if self._check_lap_completion(current_wp_idx):
            self.laps_completed += 1
            bonus_reward = self.config.lap_completion_bonus
            self.waypoints_visited = {current_wp_idx}  # Reset for next lap
            self.total_progress = 0
            self.highest_waypoint_reached = 0
            print(f"🏁 LAP {self.laps_completed} COMPLETED! Bonus: +{bonus_reward:.1f}")
            
            if self.laps_completed >= self.config.max_laps:
                episode_done = True
                print(f"🏆 ALL {self.config.max_laps} LAPS COMPLETED!")
        
        # Progress bonus (disabled by default to prevent slowdown)
        if progress > 0 and self.config.progress_bonus_scale > 0:
            bonus_reward += progress * self.config.progress_bonus_scale
        
        self.last_waypoint_index = current_wp_idx
        
        # Calculate lap progress percentage
        lap_progress = len(self.waypoints_visited) / self.num_waypoints
        
        info = {
            'laps_completed': self.laps_completed,
            'lap_progress': lap_progress,
            'waypoints_visited': len(self.waypoints_visited),
            'total_waypoints': self.num_waypoints,
            'current_waypoint': current_wp_idx,
            'highest_progress': self.highest_waypoint_reached,
        }
        
        return bonus_reward, episode_done, info
    
    def _mark_waypoints_visited(self, current_idx: int):
        """Mark current and nearby waypoints as visited to handle skipping."""
        # Mark current
        self.waypoints_visited.add(current_idx)
        
        # Also mark waypoints between last and current (in case we skipped some)
        if self.last_waypoint_index != current_idx:
            diff = current_idx - self.last_waypoint_index
            
            # Handle wrap-around
            if abs(diff) > self.num_waypoints // 2:
                if diff > 0:
                    diff -= self.num_waypoints
                else:
                    diff += self.num_waypoints
            
            # Cap to ~1m physical distance, regardless of spacing
            max_jump = max(1, int(1.0 / self.wp_spacing)) if hasattr(self, 'wp_spacing') else 20
            if 0 < diff <= max_jump:
                for i in range(1, diff + 1):
                    wp = (self.last_waypoint_index + i) % self.num_waypoints
                    self.waypoints_visited.add(wp)
    
    def _get_relative_progress(self, current_idx: int) -> int:
        """Get progress relative to start position (0 to num_waypoints)."""
        diff = current_idx - self.start_waypoint_index
        if diff < 0:
            diff += self.num_waypoints
        return diff
    
    def _calculate_progress(self, current_idx: int) -> int:
        """
        Calculate forward progress in waypoints.
        
        Returns positive value for forward progress, 0 for no progress,
        negative for backward movement (though we don't penalize this).
        """
        # Handle wrap-around at track end
        diff = current_idx - self.last_waypoint_index
        
        # If the difference is large, we probably wrapped around
        if diff > self.num_waypoints // 2:
            diff -= self.num_waypoints
        elif diff < -self.num_waypoints // 2:
            diff += self.num_waypoints
        
        if diff > 0:
            self.total_progress += diff
            return diff
        return 0
    
    def _check_lap_completion(self, current_idx: int) -> bool:
        """
        Check if a lap was completed.
        
        Conditions:
        1. Current waypoint is near the start waypoint
        2. We've made significant progress around the track
        3. We haven't just started the episode
        """
        # Check whether we are near the start waypoint
        distance_to_start = abs(current_idx - self.start_waypoint_index)
        # Handle wrap-around
        distance_to_start = min(distance_to_start, 
                                self.num_waypoints - distance_to_start)
        
        # Use ~0.50m physical distance for start zone
        start_zone = max(1, int(0.50 / self.wp_spacing)) if hasattr(self, 'wp_spacing') else 5
        at_start = distance_to_start <= start_zone
        
        # Check if we've visited enough waypoints
        coverage = len(self.waypoints_visited) / self.num_waypoints
        enough_coverage = coverage >= self.config.min_waypoints_for_lap
        
        # Check we've made actual progress - must have reached far side of track
        # This prevents detecting a lap when just starting or going backwards
        made_progress = self.highest_waypoint_reached > self.num_waypoints * 0.6
        
        # Additional check: total_progress should be significant
        sufficient_travel = self.total_progress > self.num_waypoints * 0.5
        
        if at_start and enough_coverage and made_progress and sufficient_travel:
            return True
        
        return False
    
    def get_state(self) -> Dict:
        """Get current tracking state for debugging."""
        return {
            'laps_completed': self.laps_completed,
            'start_waypoint': self.start_waypoint_index,
            'last_waypoint': self.last_waypoint_index,
            'waypoints_visited': len(self.waypoints_visited),
            'total_progress': self.total_progress,
            'highest_progress': self.highest_waypoint_reached,
        }


@dataclass
class ProgressTrackerConfig:
    """Configuration for progress-based episode termination (random spawn)."""
    enabled: bool = True
    target_progress: float = 75.0   # Meters to travel before episode ends (~1.5 laps on a 50m track)
    progress_bonus: float = 1.0     # Bonus per meter of forward progress
    completion_bonus: float = 50.0  # Bonus for reaching target


class ProgressTracker:
    """
    Tracks forward progress for random-spawn training.
    
    Instead of counting laps (which doesn't make sense with random spawns),
    counts how many meters the car travels in the forward direction.
    Episode ends when target_progress meters are reached.
    """
    
    def __init__(self,
                 waypoints: np.ndarray,
                 kd_tree: KDTree,
                 config: Optional[ProgressTrackerConfig] = None):
        self.waypoints = waypoints
        self.kd_tree = kd_tree
        self.config = config or ProgressTrackerConfig()
        self.num_waypoints = len(waypoints)
        
        # Compute waypoint spacing for distance normalization
        if len(waypoints) > 1:
            diffs = np.diff(waypoints, axis=0)
            self.wp_spacing = float(np.mean(np.linalg.norm(diffs, axis=1)))
        else:
            self.wp_spacing = 0.05
        
        # State (progress in meters)
        self.total_progress_m = 0.0
        self.last_waypoint_index = 0
    
    def reset(self, spawn_position: np.ndarray) -> None:
        """Reset tracking for new episode."""
        _, self.last_waypoint_index = self.kd_tree.query(spawn_position[:2])
        self.total_progress_m = 0.0
    
    def update(self, current_position: np.ndarray) -> Tuple[float, bool, Dict]:
        """
        Update progress with current position.
        
        Returns:
            bonus_reward: Progress bonus (0.0 if no progress)
            episode_done: True if target_progress meters reached
            info: Dictionary with progress tracking information
        """
        if not self.config.enabled:
            return 0.0, False, {'progress_m': 0.0, 'target': self.config.target_progress}
        
        _, current_wp_idx = self.kd_tree.query(current_position[:2])
        
        bonus = 0.0
        episode_done = False
        
        # Calculate forward progress (with wraparound)
        delta = current_wp_idx - self.last_waypoint_index
        if delta < -self.num_waypoints // 2:
            delta += self.num_waypoints
        elif delta > self.num_waypoints // 2:
            delta -= self.num_waypoints
        
        # Cap to ~1m to avoid teleport artifacts (spacing-independent)
        max_delta = max(1, int(1.0 / self.wp_spacing))
        if delta > 0 and delta <= max_delta:
            progress_m = delta * self.wp_spacing
            self.total_progress_m += progress_m
            bonus = self.config.progress_bonus * progress_m
        
        self.last_waypoint_index = current_wp_idx
        
        # Check completion (target_progress in meters)
        if self.total_progress_m >= self.config.target_progress:
            bonus += self.config.completion_bonus
            episode_done = True
            print(f"🏁 PROGRESS TARGET REACHED! ({self.total_progress_m:.1f}m / {self.config.target_progress}m)")
        
        info = {
            'progress_m': self.total_progress_m,
            'target': self.config.target_progress,
            'progress_pct': self.total_progress_m / max(self.config.target_progress, 1),
        }
        
        return bonus, episode_done, info
    
    def update_waypoints(self, waypoints: np.ndarray, kd_tree: KDTree):
        """Update waypoints (e.g., when track direction reverses)."""
        self.waypoints = waypoints
        self.kd_tree = kd_tree
        self.num_waypoints = len(waypoints)
        if len(waypoints) > 1:
            diffs = np.diff(waypoints, axis=0)
            self.wp_spacing = float(np.mean(np.linalg.norm(diffs, axis=1)))


def generate_waypoint_spawns(
    waypoints: np.ndarray,
    num_spawns: int = 30,
    bidirectional: bool = False,
) -> list:
    """
    Generate spawn points distributed along the track from waypoints.
    
    Args:
        waypoints: Nx2 array of centerline waypoints
        num_spawns: Number of spawn points to generate
        bidirectional: If True, include reverse-direction spawns
    
    Returns:
        List of [x, y, z, yaw, is_reversed] spawn points.
    """
    n = len(waypoints)
    if n < 2:
        return [[0.0, 0.0, 0.05, 0.0, False]]
    
    spawns = []
    indices = np.linspace(0, n - 1, num_spawns, dtype=int)
    
    for idx in indices:
        p = waypoints[idx]
        # Compute heading from track direction
        next_idx = (idx + 1) % n
        direction = waypoints[next_idx] - waypoints[idx]
        yaw = float(math.atan2(direction[1], direction[0]))
        
        spawns.append([float(p[0]), float(p[1]), 0.05, yaw, False])
        
        if bidirectional:
            # Reverse direction spawn
            rev_yaw = yaw + math.pi
            if rev_yaw > math.pi:
                rev_yaw -= 2 * math.pi
            spawns.append([float(p[0]), float(p[1]), 0.05, rev_yaw, True])
    
    return spawns


@dataclass
class RewardConfig:
    """
    Reward configuration for DeepRacer.

    Design principles:
    - Progress (track following) is the primary signal
    - Speed is secondary and capped so it cannot dominate
    - The crash penalty is large enough to survive DreamerV3's symlog
      compression
    - Per-step rewards stay within ~[-2, 2] before clipping, so the
      symexp_twohot reward head's 255 bins are well utilized
    """
    # Survival bonus — small constant for staying alive
    base_reward: float = 0.02

    # Progress: primary signal
    progress_scale: float = 6.0   # Per meter of forward progress

    # Speed: secondary — projected velocity along track direction
    speed_scale: float = 0.15
    speed_max_reward: float = 0.3  # Cap speed reward contribution

    # Heading alignment with track direction
    heading_scale: float = 0.20

    # Centering: Gaussian decay from centerline
    centering_sharpness: float = 4.0  # Higher = tighter centering preference

    # Edge penalty: continuous penalty as car approaches track edge
    edge_penalty_scale: float = -0.6
    edge_penalty_start: float = 0.6  # Start penalizing at 60% of half-width

    # Backward motion penalty
    backward_penalty: float = -0.30

    # Steering smoothness penalty
    steering_change_threshold: float = 0.3
    steering_penalty_scale: float = -0.10

    # Terminal crash penalty — must be large enough after symlog
    # symlog(-5.0) ≈ -1.79, vs typical positive reward symlog(0.5) ≈ 0.41
    crash_penalty: float = -5.0

    # Reward clipping
    reward_min: float = -5.0
    reward_max: float = 2.0

    # Cap on per-step progress to prevent spikes from waypoint jumps
    max_progress_m: float = 1.0

    # Standalone centering bonus (always added, not gated by progress)
    center_reward_scale: float = 0.08

    # Off-track threshold (fraction of half track width)
    off_track_threshold: float = 1.0


    # Preset factories

    @classmethod
    def complete(cls) -> 'RewardConfig':
        """
        Default rich reward — all components active.

        - Progress is the primary signal (6.0/m, gated by centering)
        - Speed is secondary and capped (max 0.3/step)
        - Heading alignment, edge penalty, steering smoothness all contribute
        - Centering bonus provides a consistent position-keeping incentive
        - Crash penalty -5.0 survives symlog compression

        This is identical to RewardConfig() with no arguments.
        """
        return cls()

    @classmethod
    def center_progress(cls) -> 'RewardConfig':
        """
        Stable-driving reward — centering and progress dominant, speed minor.

        Design intent:
        - The agent should follow the centerline and advance consistently
        - Speed is still rewarded but capped very low so it cannot dominate
        - Centering sharpness and the centering bonus are increased
        - The edge penalty starts earlier and is stronger
        - The steering smoothness penalty is 1.5x that of complete
        - Comparison question: does careful driving outperform aggressive driving?

        Key diffs vs complete:
          speed_scale:          0.15 -> 0.05
          speed_max_reward:     0.30 -> 0.10
          centering_sharpness:  4.0  -> 5.0
          center_reward_scale:  0.08 -> 0.12
          edge_penalty_scale:  -0.60 -> -0.80
          edge_penalty_start:   0.60 -> 0.50
          steering_penalty_scale: -0.10 -> -0.15
        """
        return cls(
            # Progress: stays primary
            progress_scale=6.0,
            max_progress_m=1.0,

            # Speed: heavily de-emphasized
            speed_scale=0.05,
            speed_max_reward=0.10,

            # Centering: boosted
            centering_sharpness=5.0,
            center_reward_scale=0.12,

            # Heading: same
            heading_scale=0.20,

            # Edge: stricter
            edge_penalty_scale=-0.8,
            edge_penalty_start=0.5,

            # Steering: calmer
            steering_penalty_scale=-0.15,

            # Safety: unchanged
            crash_penalty=-5.0,
            backward_penalty=-0.30,
            off_track_threshold=1.0,
            reward_min=-5.0,
            reward_max=2.0,

            # Survival: same
            base_reward=0.02,
        )

    @classmethod
    def speed(cls) -> 'RewardConfig':
        """
        Aggressive speed-seeking reward — ablation for fast-driving behavior.

        Design intent:
        - Speed is the dominant per-step signal
        - Progress still matters (fast cars also advance waypoints)
        - Centering / edge shaping is relaxed so the agent is free to cut corners
        - Crash penalty and off-track threshold remain — this is an aggressive
          driver, not an unkillable one
        - reward_max raised to 3.0 to avoid clipping the higher speed rewards

        Expected behavior:
        - Higher top speed, more crashes, shorter episodes early on
        - Eventually the agent learns fast lines with occasional wipeouts
        - Episode scores will be on a different scale than other presets —
          cross-preset score comparison is NOT meaningful

        Key diffs vs complete:
          speed_scale:          0.15 → 0.50
          speed_max_reward:     0.30 → 1.50
          centering_sharpness:  4.0  → 2.0
          center_reward_scale:  0.08 → 0.02
          edge_penalty_scale:  -0.60 → -0.20
          edge_penalty_start:   0.60 → 0.80
          heading_scale:        0.20 → 0.10
          steering_penalty_scale: -0.10 → -0.05
          backward_penalty:    -0.30 → -0.50
          reward_max:           2.0  → 3.0
        """
        return cls(
            # Progress: moderate
            progress_scale=6.0,
            max_progress_m=1.0,

            # Speed: DOMINANT
            speed_scale=0.50,
            speed_max_reward=1.50,

            # Centering: relaxed
            centering_sharpness=2.0,
            center_reward_scale=0.02,

            # Heading: reduced
            heading_scale=0.10,

            # Edge: lenient
            edge_penalty_scale=-0.20,
            edge_penalty_start=0.80,

            # Steering: lenient
            steering_penalty_scale=-0.05,

            # Backward: harsher (going backwards at speed is extra bad)
            backward_penalty=-0.50,

            # Safety: preserved
            crash_penalty=-5.0,
            off_track_threshold=1.0,
            reward_min=-5.0,

            # Clipping: raised to accommodate higher speed rewards
            reward_max=3.0,

            # Survival: same
            base_reward=0.02,
        )


def compute_distance_from_center(position: np.ndarray, waypoints: np.ndarray, closest_idx: int) -> float:
    """
    Compute signed perpendicular distance from position to the track centerline
    at the closest waypoint.
    
    Returns the signed distance in meters (positive = left of the track direction).
    """
    n = len(waypoints)
    # Get the track segment around the closest waypoint
    p0 = waypoints[closest_idx]
    p1 = waypoints[(closest_idx + 1) % n]
    
    # Vector along the track segment
    seg = p1 - p0
    seg_len = np.linalg.norm(seg)
    if seg_len < 1e-8:
        return np.linalg.norm(position[:2] - p0)
    
    # Project position onto segment to get perpendicular distance
    to_pos = position[:2] - p0
    # Cross product gives signed distance (positive = left of track)
    cross = seg[0] * to_pos[1] - seg[1] * to_pos[0]
    return cross / seg_len


def compute_track_direction(waypoints: np.ndarray, closest_idx: int,
                            waypoint_spacing: float = 0.05) -> np.ndarray:
    """
    Compute unit direction vector of the track at the given waypoint index.
    Uses a physical-distance-based window (~0.50m) for consistent smoothing
    regardless of waypoint spacing.
    
    Args:
        waypoints: Nx2 array
        closest_idx: index of closest waypoint
        waypoint_spacing: average distance between consecutive waypoints (meters)
    
    Returns: np.ndarray of shape (2,), unit vector.
    """
    n = len(waypoints)
    # Target ~0.50m lookahead window for consistent smoothing across spacings
    target_distance = 0.50  # meters
    lookahead = max(1, min(int(target_distance / max(waypoint_spacing, 0.01)), n // 4))
    
    p_behind = waypoints[(closest_idx - lookahead) % n]
    p_ahead = waypoints[(closest_idx + lookahead) % n]
    
    direction = p_ahead - p_behind
    norm = np.linalg.norm(direction)
    if norm < 1e-8:
        return np.array([1.0, 0.0])
    return direction / norm


def compute_heading_error(yaw: float, track_dir: np.ndarray) -> float:
    """
    Compute angle difference between car heading (yaw) and track direction.
    
    Args:
        yaw: Car heading in radians
        track_dir: Unit vector of track direction (2D)
    
    Returns: Signed angle error in radians, in [-pi, pi].
    """
    # Car heading as unit vector
    car_dir = np.array([math.cos(yaw), math.sin(yaw)])
    
    # Angle between car direction and track direction
    dot = np.clip(np.dot(car_dir, track_dir), -1.0, 1.0)
    cross = car_dir[0] * track_dir[1] - car_dir[1] * track_dir[0]
    
    return math.atan2(cross, dot)


def compute_speed_along_track(velocity: np.ndarray, track_dir: np.ndarray,
                              yaw: float = 0.0) -> float:
    """
    Project velocity onto track direction to get forward speed.
    
    Args:
        velocity: [vx, vy, vz] car velocity in the body frame (from /odom twist)
        track_dir: Unit vector of track direction (2D, world frame)
        yaw: Car heading in radians (world frame, from /ground_truth_poses)
    
    Returns: Scalar speed along track (positive = forward, negative = backward).
    """
    # Convert body-frame velocity to world frame
    cos_yaw = math.cos(yaw)
    sin_yaw = math.sin(yaw)
    vx_world = velocity[0] * cos_yaw - velocity[1] * sin_yaw
    vy_world = velocity[0] * sin_yaw + velocity[1] * cos_yaw
    return float(vx_world * track_dir[0] + vy_world * track_dir[1])

def calculate_reward(
    position: np.ndarray,
    velocity: np.ndarray,
    yaw: float,
    waypoints: np.ndarray,
    track_width: float,
    closest_idx: int,
    prev_closest_idx: int,
    prev_steering: float,
    current_steering: float,
    config: RewardConfig = None,
    waypoint_spacing: float = 0.05,  # average meters between waypoints
) -> Tuple[float, Dict[str, float], bool]:
    """
    Calculate the step reward for DeepRacer.

    Args:
        position: Car position [x, y, z] (world frame, m).
        velocity: Car velocity [vx, vy, vz] (body frame, m/s).
        yaw: Car heading (world frame, rad).
        waypoints: Nx2 array of centerline waypoints.
        track_width: Track width (m).
        closest_idx: Index of the waypoint closest to the car.
        prev_closest_idx: Closest waypoint index at the previous step.
        prev_steering: Steering action at the previous step.
        current_steering: Steering action at this step.
        config: Reward configuration (defaults to RewardConfig()).
        waypoint_spacing: Average distance (meters) between consecutive
            waypoints; normalizes the progress reward to physical distance.

    Returns:
        (total_reward, reward_components_dict, is_off_track)
    """
    if config is None:
        config = RewardConfig()

    components = {}
    half_width = track_width / 2.0
    n_waypoints = len(waypoints)

    # 1. Distance from centerline
    dist_from_center = abs(compute_distance_from_center(position, waypoints, closest_idx))
    normalized_dist = dist_from_center / half_width if half_width > 0 else 0.0

    # Off-track check
    is_off_track = normalized_dist > config.off_track_threshold

    if is_off_track:
        components['crash'] = config.crash_penalty
        total = config.crash_penalty
        return np.clip(total, config.reward_min, config.reward_max), components, True

    # 2. Centering reward (Gaussian)
    centering = math.exp(-config.centering_sharpness * normalized_dist ** 2)
    components['centering'] = centering

    # 3. Track direction and heading
    track_dir = compute_track_direction(waypoints, closest_idx, waypoint_spacing)
    heading_error = compute_heading_error(yaw, track_dir)
    heading_alignment = math.cos(heading_error)
    components['heading'] = config.heading_scale * max(0, heading_alignment)

    # 4. Speed along track
    speed_along = compute_speed_along_track(velocity, track_dir, yaw)

    if speed_along < 0:
        components['backward'] = config.backward_penalty
        components['speed'] = 0.0
    else:
        components['backward'] = 0.0
        raw_speed_reward = config.speed_scale * speed_along
        components['speed'] = min(raw_speed_reward, config.speed_max_reward)

    # 5. Progress reward (normalized to meters)
    delta = closest_idx - prev_closest_idx
    if delta < -n_waypoints // 2:
        delta += n_waypoints
    elif delta > n_waypoints // 2:
        delta -= n_waypoints

    progress_meters = max(0, delta) * waypoint_spacing
    progress_meters = min(progress_meters, config.max_progress_m)  # cap spikes from waypoint jumps
    components['progress'] = config.progress_scale * progress_meters

    # 6. Edge penalty (continuous)
    if normalized_dist > config.edge_penalty_start:
        edge_factor = (normalized_dist - config.edge_penalty_start) / (1.0 - config.edge_penalty_start)
        edge_factor = min(edge_factor, 1.0)
        components['edge'] = config.edge_penalty_scale * edge_factor ** 2
    else:
        components['edge'] = 0.0

    # 7. Steering smoothness
    steering_change = abs(current_steering - prev_steering)
    if steering_change > config.steering_change_threshold:
        components['steering'] = config.steering_penalty_scale * (
            steering_change - config.steering_change_threshold
        )
    else:
        components['steering'] = 0.0

    # 8. Base survival reward
    components['base'] = config.base_reward

    # 9. Standalone centering bonus (not gated by progress)
    components['center_bonus'] = config.center_reward_scale * centering

    # Combine
    total = (
        components['base']
        + (components['speed'] + components['progress']) * centering
        + components['heading']
        + components['edge']
        + components['steering']
        + components['backward']
        + components['center_bonus']
    )

    total = np.clip(total, config.reward_min, config.reward_max)
    components['total'] = total

    return float(total), components, False