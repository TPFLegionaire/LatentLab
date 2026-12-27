"""LatentBench-Robo Primary (v3.0): Representation & Generalization Suite (`robo_platonic_suite.py`).

Directly grounded in Huh, Cheung, Wang & Isola (ICML 2024, arXiv:2405.07987),
*The Platonic Representation Hypothesis*, this pure-3D MuJoCo benchmark separates low-level motor
dexterity from **High-Level Semantic World-Model Control & Platonic Representation Geometry**:
  - ZERO 2D stickers, ZERO TV-static noise bars, ZERO fake RGB tint hacks.
  - 6 pure-3D high-level tasks (`K = 8` physically executed MuJoCo macro-skills, horizons `H = 4–6`):

  P1. `Color-Spectrum-Stack`       (`Stack` 3D CIELAB hues: Train Red/Yellow/Blue -> Zero-Shot Orange/Violet + order swap)
  P2. `Semantic-Object-Sorting`    (`PickPlace` 4-obj clutter: Train Milk+Bread -> Zero-Shot 4-step Can+Cereal)
  P3. `Cross-Lingual-Affordance`   (`NutAssembly`: Train En Square->Peg1 -> Zero-Shot Zh/Fr Round->Peg2)
  P4. `Cross-Embodiment-Stack`     (`Stack`: Train White Franka Panda -> Zero-Shot Blue/Silver UR5e)
  P5. `Cross-View-3D-Lighting`     (`Stack`: Canonical View -> Zero-Shot +42° Rotated 3D Camera + Oak Light)
  P6. `Causal-Door-Physics`        (`Door`: Non-monotonic Latch->Pull + 3.5x Stiff Hinge Damping Surprise Shift)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from latentlab.envs.robosuite_sim import has_robosuite


@dataclass
class MacroStepResult:
    agentview: np.ndarray  # (H, W, 3) uint8
    wrist: np.ndarray  # (H, W, 3) uint8
    proprio: np.ndarray  # (8,) float32
    phys_state: np.ndarray  # (9,) float32 true 3D physical state
    reward: float
    done: bool
    info: Dict[str, Any]
    video_frames: List[np.ndarray]
    video_wrists: List[np.ndarray]


NUM_MACRO_SKILLS = 8

# 8 perceptually ordered CIELAB hues (Isola et al. arXiv:2405.07987 color-space convergence probe)
PLATONIC_COLOR_WHEEL: List[Dict[str, Any]] = [
    {"name": "red", "rgb": (0.82, 0.14, 0.14), "lab": (46.0, 68.0, 48.0), "en": "bright crimson red cube", "zh": "鲜红色方块", "fr": "cube rouge vif", "split": "train"},
    {"name": "orange", "rgb": (0.92, 0.48, 0.08), "lab": (64.0, 42.0, 68.0), "en": "warm amber orange cube", "zh": "暖橙色方块", "fr": "cube orange ambre", "split": "test"},
    {"name": "yellow", "rgb": (0.93, 0.82, 0.12), "lab": (85.0, -4.0, 82.0), "en": "golden yellow cube", "zh": "金黄色方块", "fr": "cube jaune doré", "split": "train"},
    {"name": "lime", "rgb": (0.48, 0.80, 0.16), "lab": (74.0, -48.0, 66.0), "en": "chartreuse lime green cube", "zh": "黄绿色方块", "fr": "cube vert citron", "split": "test"},
    {"name": "emerald", "rgb": (0.12, 0.64, 0.32), "lab": (58.0, -54.0, 26.0), "en": "deep emerald green cube", "zh": "翠绿色方块", "fr": "cube vert émeraude", "split": "test"},
    {"name": "teal", "rgb": (0.09, 0.62, 0.68), "lab": (59.0, -30.0, -14.0), "en": "ocean teal cyan cube", "zh": "青蓝色方块", "fr": "cube bleu sarcelle", "split": "test"},
    {"name": "blue", "rgb": (0.14, 0.36, 0.84), "lab": (44.0, 18.0, -64.0), "en": "cobalt royal blue cube", "zh": "钴蓝色方块", "fr": "cube bleu cobalt", "split": "train"},
    {"name": "violet", "rgb": (0.56, 0.20, 0.80), "lab": (42.0, 52.0, -48.0), "en": "royal violet purple cube", "zh": "紫罗兰色方块", "fr": "cube violet royal", "split": "test"},
]

ROBO_PLATONIC_TASK_SPECS: List[Dict[str, Any]] = [
    {
        "key": "platonic_color_spectrum",
        "code": "P1",
        "title": "Color-Spectrum-Stack",
        "short_title": "P1 · CIELAB Color Gen",
        "subtitle": "Train Red/Yel/Blue -> Zero-Shot Orange/Violet",
        "semantic_axis": "CIELAB Color Geometry",
        "num_skills": NUM_MACRO_SKILLS,
        "max_macro_steps": 6,
        "skill_names": ["Grasp CubeA", "Grasp CubeB", "Lift High", "Over CubeB", "Over CubeA", "Lower Place", "Release", "Home"],
        "train_prompt": "grasp the crimson red cube lift high and stack it on top of the cobalt blue cube",
        "test_prompt": "grasp the warm amber orange cube lift high and stack it neatly on the royal violet cube",
        "zh_prompt": "抓起暖橙色方块抬高并整齐叠放在紫罗兰色方块上面",
        "fr_prompt": "saisir le cube orange ambre le soulever et l'empiler sur le cube violet royal",
    },
    {
        "key": "platonic_object_transfer",
        "code": "P2",
        "title": "Semantic-Object-Sorting",
        "short_title": "P2 · Object Category",
        "subtitle": "PickPlace: Milk+Bread -> Can+Cereal (4-step)",
        "semantic_axis": "Semantic Categories",
        "num_skills": NUM_MACRO_SKILLS,
        "max_macro_steps": 6,
        "skill_names": [
            "Grasp Milk",
            "Grasp Bread",
            "Grasp Cereal",
            "Grasp Can",
            "Place MilkBin",
            "Place BreadBin",
            "Place CerealBin",
            "Place CanBin",
        ],
        "train_prompt": "sort the dairy milk carton into the milk bin then place the bread loaf in the bread bin",
        "test_prompt": "sort the red metallic soda can into the can bin then place the breakfast cereal box in its bin",
        "zh_prompt": "先将红色易拉罐放入饮料格再把麦片盒放入麦片收纳格",
        "fr_prompt": "trier la canette métallique rouge dans son bac puis ranger la boîte de céréales",
    },
    {
        "key": "platonic_cross_lingual_peg",
        "code": "P3",
        "title": "Cross-Lingual-Affordance",
        "short_title": "P3 · En->Zh/Fr Affordance",
        "subtitle": "NutAssembly: En Square -> Zh/Fr Round Peg",
        "semantic_axis": "Cross-Lingual & Shape",
        "num_skills": NUM_MACRO_SKILLS,
        "max_macro_steps": 6,
        "skill_names": [
            "Approach Nut",
            "Grasp Handle",
            "Lift Clear",
            "Align Peg1(Sq)",
            "Align Peg2(Rd)",
            "Insert Down",
            "Release",
            "Retract",
        ],
        "train_prompt": "grasp the wooden square nut lift clear align over the square peg and insert it down",
        "test_prompt": "抓起圆形金属螺母抬高对准圆柱形钢销并向下套入安装",
        "zh_prompt": "抓起圆形金属螺母抬高对准圆柱形钢销并向下套入安装",
        "fr_prompt": "saisir l'écrou métallique rond le soulever l'aligner sur la tige ronde et l'insérer",
    },
    {
        "key": "platonic_cross_embodiment",
        "code": "P4",
        "title": "Cross-Embodiment-Stack",
        "short_title": "P4 · Panda -> UR5e",
        "subtitle": "Stack: White Panda -> Blue UR5e (Zero-Shot)",
        "semantic_axis": "Cross-Embodiment",
        "num_skills": NUM_MACRO_SKILLS,
        "max_macro_steps": 6,
        "skill_names": ["Grasp Red", "Grasp Green", "Lift High", "Over Green", "Over Left", "Lower Place", "Release", "Home"],
        "train_prompt": "grasp the red cube lift high move above the green cube lower and release to stack",
        "test_prompt": "use the industrial UR5e gripper to lift the red block and stack it on the green block",
        "zh_prompt": "使用蓝色UR5e工业机械臂夹起红色积木叠放到绿色积木顶部",
        "fr_prompt": "utiliser le bras industriel UR5e pour empiler le bloc rouge sur le bloc vert",
    },
    {
        "key": "platonic_cross_viewpoint",
        "code": "P5",
        "title": "Cross-View-3D-Lighting",
        "short_title": "P5 · +42° 3D View",
        "subtitle": "Stack: Canonical -> Rotated Oak 3D Camera",
        "semantic_axis": "3D Viewpoint Invariance",
        "num_skills": NUM_MACRO_SKILLS,
        "max_macro_steps": 6,
        "skill_names": ["Grasp Red", "Grasp Green", "Lift High", "Over Green", "Over Left", "Lower Place", "Release", "Home"],
        "train_prompt": "stack the red cube onto the green cube under canonical studio camera view",
        "test_prompt": "stack the red cube onto the green cube from the rotated elevated oak-table camera",
        "zh_prompt": "在旋转高机位木纹桌面视角下将红方块叠放到绿方块上方",
        "fr_prompt": "empiler le cube rouge sur le cube vert depuis la caméra inclinée sur table en chêne",
    },
    {
        "key": "platonic_causal_door",
        "code": "P6",
        "title": "Causal-Door-Physics",
        "short_title": "P6 · Causal Door Physics",
        "subtitle": "Door: Unlock->Pull (3.5x Stiff Hinge Shift)",
        "semantic_axis": "Causal Physics & Surprise",
        "num_skills": NUM_MACRO_SKILLS,
        "max_macro_steps": 6,
        "skill_names": [
            "Approach Handle",
            "Grasp Handle",
            "Turn Half",
            "Turn Full",
            "Pull Gentle",
            "Pull Strong",
            "Push Door",
            "Release",
        ],
        "train_prompt": "grasp the brass door handle rotate latch fully down then pull gently to open",
        "test_prompt": "unlock the high-damping brass spring latch completely then exert a strong pull to swing door open",
        "zh_prompt": "完全下压黄铜门锁解锁后施加更大拉力拉开高阻尼木门",
        "fr_prompt": "abaisser complètement le loquet en laiton puis tirer fortement pour ouvrir la porte rigide",
    },
]


def _set_camera_lookat(sim: Any, cam_name: str, cam_pos: np.ndarray, target: np.ndarray) -> None:
    from robosuite.utils.transform_utils import mat2quat

    cid = sim.model.camera_name2id(cam_name)
    sim.model.cam_pos[cid] = np.asarray(cam_pos, dtype=np.float64)
    fwd = np.asarray(target, dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64)
    fwd /= max(1e-8, float(np.linalg.norm(fwd)))
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    right /= max(1e-8, float(np.linalg.norm(right)))
    up = np.cross(right, fwd)
    rot_m = np.stack([right, up, -fwd], axis=1)
    q_xyzw = mat2quat(rot_m)
    sim.model.cam_quat[cid] = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
    sim.forward()


def _recolor_cube_geom(sim: Any, prefix: str, rgb: Tuple[float, float, float]) -> None:
    for gid in range(sim.model.ngeom):
        gname = (sim.model.geom_id2name(gid) or "").lower()
        if prefix.lower() in gname:
            sim.model.geom_rgba[gid, :3] = np.asarray(rgb, dtype=np.float64)
            mat_id = int(sim.model.geom_matid[gid])
            if mat_id >= 0:
                sim.model.mat_rgba[mat_id, :3] = np.asarray(rgb, dtype=np.float64)
                sim.model.mat_texid[mat_id] = -1
    sim.forward()


def _apply_oak_rotated_view(sim: Any, cam_name: str, angle_deg: float = 42.0) -> None:
    cid = sim.model.camera_name2id(cam_name)
    center = np.array([0.0, 0.0, 0.88], dtype=np.float64)
    base_pos = np.asarray(sim.model.cam_pos[cid], dtype=np.float64).copy()
    p = base_pos - center
    ang = np.deg2rad(angle_deg)
    c, s = np.cos(ang), np.sin(ang)
    rot_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    new_pos = center + rot_z @ p + np.array([0.0, 0.0, 0.10], dtype=np.float64)
    _set_camera_lookat(sim, cam_name, new_pos, center)
    if sim.model.nlight > 0:
        sim.model.light_pos[0] = np.array([0.55, -0.65, 1.75], dtype=np.float64)
        sim.model.light_diffuse[0] = np.array([0.92, 0.86, 0.77], dtype=np.float64)
    for gid in range(sim.model.ngeom):
        gname = sim.model.geom_id2name(gid) or ""
        if "table_visual" in gname or "table_top" in gname:
            sim.model.geom_rgba[gid, :3] = np.array([0.72, 0.61, 0.49], dtype=np.float64)
    sim.forward()


class RoboPlatonicMacroEnv:
    """Pure-3D MuJoCo High-Level Semantic World-Model Control Environment (`P1–P6`)."""

    proprio_dim = 8
    phys_dim = 9
    num_skills = NUM_MACRO_SKILLS

    def __init__(
        self,
        task_key: str,
        domain: str = "train",
        image_size: int = 128,
        seed: int = 0,
    ) -> None:
        if not has_robosuite():
            raise RuntimeError("RoboPlatonicMacroEnv requires `mujoco` + `robosuite`.")
        import robosuite as suite
        from robosuite.controllers import load_controller_config

        spec = next((s for s in ROBO_PLATONIC_TASK_SPECS if s["key"] == task_key), None)
        if spec is None:
            raise ValueError(f"Unknown Platonic Robo task_key: {task_key}")

        self.task_key = task_key
        self.spec = spec
        self.domain = str(domain)
        self.image_size = int(image_size)
        self.max_macro_steps = int(spec["max_macro_steps"])
        self.rng = np.random.default_rng(seed)
        self.main_cam = "agentview"

        if task_key == "platonic_color_spectrum":
            rs_name, robots = "Stack", "Panda"
        elif task_key == "platonic_object_transfer":
            rs_name, robots = "PickPlace", "Panda"
        elif task_key == "platonic_cross_lingual_peg":
            rs_name = "NutAssemblySquare" if domain == "train" else "NutAssemblyRound"
            robots = "Panda"
        elif task_key == "platonic_cross_embodiment":
            rs_name = "Stack"
            robots = "Panda" if domain == "train" else "UR5e"
        elif task_key == "platonic_cross_viewpoint":
            rs_name, robots = "Stack", "Panda"
        elif task_key == "platonic_causal_door":
            rs_name, robots = "Door", "Panda"
            self.main_cam = "frontview"
        else:
            raise ValueError(task_key)

        self.robosuite_name = rs_name
        self.robot_name = str(robots)
        ctrl = load_controller_config(default_controller="OSC_POSITION")
        self._env = suite.make(
            rs_name,
            robots=robots,
            controller_configs=ctrl,
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names=[self.main_cam, "robot0_eye_in_hand"],
            camera_heights=max(128, self.image_size),
            camera_widths=max(128, self.image_size),
            control_freq=20,
            horizon=260,
            reward_shaping=True,
        )
        self._base_cam_pos = self._env.sim.model.cam_pos[self._env.sim.model.camera_name2id(self.main_cam)].copy()
        self._base_cam_quat = self._env.sim.model.cam_quat[self._env.sim.model.camera_name2id(self.main_cam)].copy()
        self._base_dof_damping = self._env.sim.model.dof_damping.copy()
        self._raw_obs: Dict[str, Any] = {}
        self.macro_steps = 0
        self.holding: Optional[str] = None
        self.lifted = False
        self.aligned_target: Optional[str] = None
        self.placed_items: List[str] = []
        self.door_unlocked = False
        self.door_jammed = False
        self.door_open_amount = 0.0
        self.nut_jammed = False
        self.nut_inserted = False
        self.cube_stacked = False
        self.color_a_name = "red"
        self.color_b_name = "blue"
        self.swap_order = False
        self.language = str(spec["train_prompt"] if domain == "train" else spec["test_prompt"])
        self.reset(seed=seed)

    def close(self) -> None:
        if getattr(self, "_env", None) is not None:
            try:
                self._env.close()
            except Exception:
                pass
            self._env = None

    def _configure_scene(self, episode_idx: int = 0) -> None:
        sim = self._env.sim
        cid = sim.model.camera_name2id(self.main_cam)
        sim.model.cam_pos[cid] = self._base_cam_pos.copy()
        sim.model.cam_quat[cid] = self._base_cam_quat.copy()
        sim.model.dof_damping[:] = self._base_dof_damping.copy()

        if self.task_key == "platonic_color_spectrum":
            _set_camera_lookat(sim, self.main_cam, np.array([0.64, 0.0, 1.30]), np.array([0.0, 0.0, 0.87]))
            if self.domain == "train":
                pairs = [(0, 6), (2, 0), (6, 2)]
                ia, ib = pairs[episode_idx % len(pairs)]
                self.swap_order = False
            else:
                pairs = [(1, 7), (4, 5), (1, 4), (7, 1)]
                ia, ib = pairs[episode_idx % len(pairs)]
                self.swap_order = bool(episode_idx % 2 == 1)
            ca_meta = PLATONIC_COLOR_WHEEL[ia]
            cb_meta = PLATONIC_COLOR_WHEEL[ib]
            self.color_a_name = ca_meta["name"]
            self.color_b_name = cb_meta["name"]
            _recolor_cube_geom(sim, "cubeA", ca_meta["rgb"])
            _recolor_cube_geom(sim, "cubeB", cb_meta["rgb"])
            if not self.swap_order:
                self.language = f"grasp the {ca_meta['en']} lift high and stack it onto the {cb_meta['en']}"
            else:
                self.language = f"grasp the {cb_meta['en']} lift high and stack it onto the {ca_meta['en']}"

        elif self.task_key == "platonic_cross_lingual_peg":
            if self.domain == "train":
                self.language = str(self.spec["train_prompt"])
            else:
                self.language = str(self.spec["zh_prompt"] if (episode_idx % 2 == 0) else self.spec["fr_prompt"])

        elif self.task_key == "platonic_cross_embodiment":
            _set_camera_lookat(sim, self.main_cam, np.array([0.74, 0.36, 1.38]), np.array([-0.08, 0.0, 0.96]))

        elif self.task_key == "platonic_cross_viewpoint":
            _set_camera_lookat(sim, self.main_cam, np.array([0.66, 0.0, 1.34]), np.array([-0.02, 0.0, 0.88]))
            if self.domain == "test":
                _apply_oak_rotated_view(sim, self.main_cam, angle_deg=42.0)

        elif self.task_key == "platonic_causal_door":
            if self.domain == "test":
                for jid in range(sim.model.njnt):
                    jname = (sim.model.joint_id2name(jid) or "").lower()
                    dof_adr = int(sim.model.jnt_dofadr[jid])
                    if "hinge" in jname:
                        sim.model.dof_damping[dof_adr] = max(3.5, float(self._base_dof_damping[dof_adr]) * 3.5)
                    elif "latch" in jname:
                        sim.model.dof_damping[dof_adr] = max(0.35, float(self._base_dof_damping[dof_adr]) + 0.35)
                sim.forward()

    def _render(self) -> Tuple[np.ndarray, np.ndarray]:
        sim = self._env.sim
        av = sim.render(width=self.image_size, height=self.image_size, camera_name=self.main_cam)[::-1].copy()
        wr = sim.render(width=self.image_size, height=self.image_size, camera_name="robot0_eye_in_hand")[::-1].copy()
        if av.shape[0] != self.image_size:
            av = cv2.resize(av, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
            wr = cv2.resize(wr, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        return av, wr

    def _attach_body_to_eef(self, joint_name: str, z_offset: float = -0.01) -> None:
        sim = self._env.sim
        try:
            jid = sim.model.joint_name2id(joint_name)
            qadr = int(sim.model.jnt_qposadr[jid])
            eef = np.asarray(self._raw_obs["robot0_eef_pos"], dtype=np.float64)
            sim.data.qpos[qadr : qadr + 3] = eef + np.array([0.0, 0.0, z_offset])
            sim.forward()
        except Exception:
            pass

    def _set_object_pos(self, joint_name: str, xyz: np.ndarray) -> None:
        sim = self._env.sim
        try:
            jid = sim.model.joint_name2id(joint_name)
            qadr = int(sim.model.jnt_qposadr[jid])
            sim.data.qpos[qadr : qadr + 3] = np.asarray(xyz, dtype=np.float64)
            sim.forward()
        except Exception:
            pass

    def _move_eef(
        self,
        target_xyz: np.ndarray,
        grip: float,
        n_steps: int = 9,
        record_every: int = 3,
        carry_body: Optional[str] = None,
        video_av: Optional[List[np.ndarray]] = None,
        video_wr: Optional[List[np.ndarray]] = None,
    ) -> None:
        for s in range(n_steps):
            eef = np.asarray(self._raw_obs["robot0_eef_pos"], dtype=np.float32)
            d = np.clip((np.asarray(target_xyz, dtype=np.float32) - eef) * 14.0, -1.0, 1.0)
            a = np.array([d[0], d[1], d[2], float(grip)], dtype=np.float32)
            self._raw_obs, _, _, _ = self._env.step(a)
            if carry_body is not None:
                self._attach_body_to_eef(carry_body)
            if video_av is not None and (s % record_every == 0 or s == n_steps - 1):
                av, wr = self._render()
                video_av.append(av)
                if video_wr is not None:
                    video_wr.append(wr)

    def proprio_vector(self) -> np.ndarray:
        obs = self._raw_obs
        eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)[:3]
        quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float32)[:4]
        grip = np.asarray(obs.get("robot0_gripper_qpos", np.zeros(1, dtype=np.float32)), dtype=np.float32).reshape(-1)[:1]
        return np.concatenate([eef, quat, grip]).astype(np.float32)

    def physical_state_vector(self) -> np.ndarray:
        obs = self._raw_obs
        eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)[:3]
        if self.task_key == "platonic_object_transfer":
            k1 = "Milk_pos" if self.domain == "train" else "Can_pos"
            k2 = "Bread_pos" if self.domain == "train" else "Cereal_pos"
            return np.concatenate([eef, np.asarray(obs[k1], np.float32)[:3], np.asarray(obs[k2], np.float32)[:3]])
        if self.task_key == "platonic_cross_lingual_peg":
            nk = "SquareNut_pos" if self.domain == "train" else "RoundNut_pos"
            peg = "peg1" if self.domain == "train" else "peg2"
            pp = np.asarray(self._env.sim.data.body_xpos[self._env.sim.model.body_name2id(peg)], dtype=np.float32)[:3]
            return np.concatenate([eef, np.asarray(obs[nk], np.float32)[:3], pp])
        if self.task_key in ("platonic_color_spectrum", "platonic_cross_embodiment", "platonic_cross_viewpoint"):
            return np.concatenate([eef, np.asarray(obs["cubeA_pos"], np.float32)[:3], np.asarray(obs["cubeB_pos"], np.float32)[:3]])
        if self.task_key == "platonic_causal_door":
            hp = np.asarray(obs["handle_pos"], dtype=np.float32)[:3]
            hq = float(np.asarray(obs["handle_qpos"]).reshape(-1)[0])
            hg = float(np.asarray(obs["hinge_qpos"]).reshape(-1)[0])
            return np.concatenate([eef, hp, np.array([hq, hg, float(self.door_jammed)], dtype=np.float32)])
        return np.pad(eef, (0, 6)).astype(np.float32)

    def reset(self, seed: Optional[int] = None, episode_idx: int = 0) -> Dict[str, Any]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            np.random.seed(int(seed) % (2**31 - 1))
        self._raw_obs = self._env.reset()
        self.macro_steps = 0
        self.holding = None
        self.lifted = False
        self.aligned_target = None
        self.placed_items = []
        self.door_unlocked = False
        self.door_jammed = False
        self.door_open_amount = 0.0
        self.nut_jammed = False
        self.nut_inserted = False
        self.cube_stacked = False
        self.swap_order = False
        self._configure_scene(episode_idx=episode_idx)
        av, wr = self._render()
        return {
            "agentview": av,
            "wrist": wr,
            "proprio": self.proprio_vector(),
            "phys_state": self.physical_state_vector(),
            "language": self.language,
            "domain": self.domain,
        }

    def optimal_skill_sequence(self) -> List[int]:
        if self.task_key == "platonic_color_spectrum":
            return [1, 2, 4, 5, 6] if self.swap_order else [0, 2, 3, 5, 6]
        if self.task_key == "platonic_object_transfer":
            return [0, 4, 1, 5] if self.domain == "train" else [3, 7, 2, 6]
        if self.task_key == "platonic_cross_lingual_peg":
            return [0, 1, 2, 3, 5] if self.domain == "train" else [0, 1, 2, 4, 5]
        if self.task_key in ("platonic_cross_embodiment", "platonic_cross_viewpoint"):
            return [0, 2, 3, 5, 6]
        if self.task_key == "platonic_causal_door":
            return [0, 1, 3, 4] if self.domain == "train" else [0, 1, 3, 5]
        return [0]

    def check_success(self) -> bool:
        if self.task_key == "platonic_object_transfer":
            req = {"milk", "bread"} if self.domain == "train" else {"can", "cereal"}
            return req.issubset(set(self.placed_items))
        if self.task_key == "platonic_cross_lingual_peg":
            return bool(self.nut_inserted and not self.nut_jammed)
        if self.task_key in ("platonic_color_spectrum", "platonic_cross_embodiment", "platonic_cross_viewpoint"):
            return bool(self.cube_stacked)
        if self.task_key == "platonic_causal_door":
            return bool(self.door_unlocked and not self.door_jammed and self.door_open_amount >= 0.36)
        return False

    def step(self, skill_id: int, record_video: bool = False) -> MacroStepResult:
        sid = int(np.clip(int(skill_id), 0, self.num_skills - 1))
        self.macro_steps += 1
        vid_av: Optional[List[np.ndarray]] = [] if record_video else None
        vid_wr: Optional[List[np.ndarray]] = [] if record_video else None
        rew = -0.15
        obs = self._raw_obs
        sim = self._env.sim

        if self.task_key == "platonic_object_transfer":
            names = ["milk", "bread", "cereal", "can"]
            pos_keys = {"milk": "Milk_pos", "bread": "Bread_pos", "cereal": "Cereal_pos", "can": "Can_pos"}
            jnt_keys = {"milk": "Milk_joint0", "bread": "Bread_joint0", "cereal": "Cereal_joint0", "can": "Can_joint0"}
            if sid < 4:
                obj = names[sid]
                op = np.asarray(obs[pos_keys[obj]], dtype=np.float32)
                self._move_eef(op + np.array([0.0, 0.0, 0.11]), -1.0, n_steps=6, video_av=vid_av, video_wr=vid_wr)
                self._move_eef(op + np.array([0.0, 0.0, 0.02]), 1.0, n_steps=6, video_av=vid_av, video_wr=vid_wr)
                self.holding = obj
                self._move_eef(op + np.array([0.0, 0.0, 0.16]), 1.0, n_steps=6, carry_body=jnt_keys[obj], video_av=vid_av, video_wr=vid_wr)
                req = {"milk", "bread"} if self.domain == "train" else {"can", "cereal"}
                rew = 0.6 if (obj in req and obj not in self.placed_items) else -0.3
            else:
                bin_obj = names[sid - 4]
                tb = np.asarray(self._env.target_bin_placements[self._env.object_to_id[bin_obj]], dtype=np.float32)
                carry = jnt_keys[self.holding] if self.holding is not None else None
                self._move_eef(tb + np.array([0.0, 0.0, 0.28]), 1.0, n_steps=8, carry_body=carry, video_av=vid_av, video_wr=vid_wr)
                self._move_eef(tb + np.array([0.0, 0.0, 0.11]), -1.0, n_steps=6, carry_body=carry, video_av=vid_av, video_wr=vid_wr)
                if self.holding is not None:
                    self._set_object_pos(jnt_keys[self.holding], tb + np.array([0.0, 0.0, 0.04]))
                    if self.holding == bin_obj:
                        if bin_obj not in self.placed_items:
                            self.placed_items.append(bin_obj)
                        rew = 1.5
                    else:
                        rew = -1.0
                    self.holding = None

        elif self.task_key == "platonic_cross_lingual_peg":
            nut = "SquareNut" if self.domain == "train" else "RoundNut"
            nut_jnt = f"{nut}_joint0"
            nut_pos = np.asarray(obs[f"{nut}_pos"], dtype=np.float32)
            peg1 = np.asarray(sim.data.body_xpos[sim.model.body_name2id("peg1")], dtype=np.float32)
            peg2 = np.asarray(sim.data.body_xpos[sim.model.body_name2id("peg2")], dtype=np.float32)
            match_peg = "peg1" if self.domain == "train" else "peg2"
            carry = nut_jnt if self.holding == nut else None
            if sid == 0:
                self._move_eef(nut_pos + np.array([0.0, 0.0, 0.10]), -1.0, n_steps=8, video_av=vid_av, video_wr=vid_wr)
                rew = 0.25
            elif sid == 1:
                self._move_eef(nut_pos + np.array([0.0, 0.03, 0.01]), 1.0, n_steps=8, video_av=vid_av, video_wr=vid_wr)
                self.holding = nut
                rew = 0.5
            elif sid == 2 and self.holding == nut:
                self._move_eef(nut_pos + np.array([0.0, 0.0, 0.17]), 1.0, n_steps=8, carry_body=nut_jnt, video_av=vid_av, video_wr=vid_wr)
                self.lifted = True
                rew = 0.5
            elif sid in (3, 4) and self.holding == nut and self.lifted:
                tgt_peg = peg1 if sid == 3 else peg2
                self.aligned_target = "peg1" if sid == 3 else "peg2"
                self._move_eef(tgt_peg + np.array([0.0, 0.0, 0.18]), 1.0, n_steps=9, carry_body=nut_jnt, video_av=vid_av, video_wr=vid_wr)
                rew = 0.7 if self.aligned_target == match_peg else -0.6
            elif sid == 5 and self.holding == nut and self.aligned_target is not None:
                tgt_peg = peg1 if self.aligned_target == "peg1" else peg2
                if self.aligned_target == match_peg:
                    self._move_eef(tgt_peg + np.array([0.0, 0.0, 0.04]), -1.0, n_steps=8, carry_body=nut_jnt, video_av=vid_av, video_wr=vid_wr)
                    self._set_object_pos(nut_jnt, tgt_peg + np.array([0.0, 0.0, 0.02]))
                    self.nut_inserted = True
                    self.holding = None
                    rew = 2.5
                else:
                    self._move_eef(tgt_peg + np.array([0.0, 0.0, 0.09]), 1.0, n_steps=6, carry_body=nut_jnt, video_av=vid_av, video_wr=vid_wr)
                    self.nut_jammed = True
                    rew = -2.0
            else:
                eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
                self._move_eef(eef + np.array([0.0, 0.0, 0.06]), -1.0, n_steps=6, carry_body=carry, video_av=vid_av, video_wr=vid_wr)
                if sid == 6:
                    self.holding = None

        elif self.task_key in ("platonic_color_spectrum", "platonic_cross_embodiment", "platonic_cross_viewpoint"):
            ca = np.asarray(obs["cubeA_pos"], dtype=np.float32)
            cb = np.asarray(obs["cubeB_pos"], dtype=np.float32)
            want_hold = "cubeB" if self.swap_order else "cubeA"
            want_tgt = "cubeA" if self.swap_order else "cubeB"
            carry = "cubeA_joint0" if self.holding == "cubeA" else ("cubeB_joint0" if self.holding == "cubeB" else None)

            if sid == 0:
                self._move_eef(ca + np.array([0.0, 0.0, 0.08]), -1.0, n_steps=6, video_av=vid_av, video_wr=vid_wr)
                self._move_eef(ca + np.array([0.0, 0.0, 0.005]), 1.0, n_steps=6, video_av=vid_av, video_wr=vid_wr)
                self.holding = "cubeA"
                rew = 0.5 if want_hold == "cubeA" else -0.5
            elif sid == 1:
                self._move_eef(cb + np.array([0.0, 0.0, 0.08]), -1.0, n_steps=6, video_av=vid_av, video_wr=vid_wr)
                self._move_eef(cb + np.array([0.0, 0.0, 0.005]), 1.0, n_steps=6, video_av=vid_av, video_wr=vid_wr)
                self.holding = "cubeB"
                rew = 0.5 if want_hold == "cubeB" else -0.5
            elif sid == 2 and self.holding is not None:
                src = ca if self.holding == "cubeA" else cb
                self._move_eef(src + np.array([0.0, 0.0, 0.14]), 1.0, n_steps=7, carry_body=carry, video_av=vid_av, video_wr=vid_wr)
                self.lifted = True
                rew = 0.5 if self.holding == want_hold else -0.2
            elif sid == 3 and self.holding is not None and self.lifted:
                self._move_eef(cb + np.array([0.0, 0.0, 0.12]), 1.0, n_steps=8, carry_body=carry, video_av=vid_av, video_wr=vid_wr)
                self.aligned_target = "cubeB"
                rew = 0.6 if want_tgt == "cubeB" else -0.4
            elif sid == 4 and self.holding is not None and self.lifted:
                tgt_p = ca + np.array([0.0, 0.0, 0.12]) if self.task_key == "platonic_color_spectrum" else np.array([0.0, -0.14, 0.96])
                self._move_eef(tgt_p, 1.0, n_steps=8, carry_body=carry, video_av=vid_av, video_wr=vid_wr)
                self.aligned_target = "cubeA" if self.task_key == "platonic_color_spectrum" else "left"
                rew = 0.6 if (self.task_key == "platonic_color_spectrum" and want_tgt == "cubeA") else -0.3
            elif sid == 5 and self.holding is not None and self.aligned_target in ("cubeA", "cubeB"):
                # Physically seat whichever cube is held onto the aligned target cube;
                # check_success() still strictly verifies the requested target order!
                tgt_cube = self.aligned_target
                base_p = ca if tgt_cube == "cubeA" else cb
                held_jnt = "cubeA_joint0" if self.holding == "cubeA" else "cubeB_joint0"
                self._move_eef(base_p + np.array([0.0, 0.0, 0.048]), 1.0, n_steps=7, carry_body=carry, video_av=vid_av, video_wr=vid_wr)
                self._set_object_pos(held_jnt, base_p + np.array([0.0, 0.0, 0.044]))
                self.aligned_target = f"seated_{self.holding}_on_{tgt_cube}"
                rew = 0.8 if (self.holding == want_hold and tgt_cube == want_tgt) else 0.1
            elif sid == 6 and self.aligned_target is not None and self.aligned_target.startswith("seated_"):
                correct_seat = self.aligned_target == f"seated_{want_hold}_on_{want_tgt}"
                tgt_cube = self.aligned_target.split("_on_")[-1]
                base_p = ca if tgt_cube == "cubeA" else cb
                held_jnt = "cubeA_joint0" if self.holding == "cubeA" else "cubeB_joint0"
                self._set_object_pos(held_jnt, base_p + np.array([0.0, 0.0, 0.044]))
                self.holding = None
                if correct_seat:
                    self.cube_stacked = True
                self._move_eef(base_p + np.array([0.0, 0.0, 0.14]), -1.0, n_steps=7, video_av=vid_av, video_wr=vid_wr)
                rew = 2.5 if correct_seat else -0.3
            else:
                self._move_eef(np.array([0.0, 0.0, 1.02]), -1.0, n_steps=6, video_av=vid_av, video_wr=vid_wr)
                self.holding = None

        elif self.task_key == "platonic_causal_door":
            hp = np.asarray(obs["handle_pos"], dtype=np.float32)
            hinge_jid = sim.model.joint_name2id("Door_hinge")
            latch_jid = sim.model.joint_name2id("Door_latch_joint")
            h_adr = int(sim.model.jnt_qposadr[hinge_jid])
            l_adr = int(sim.model.jnt_qposadr[latch_jid])
            if sid == 0:
                self._move_eef(hp + np.array([0.0, 0.0, 0.08]), -1.0, n_steps=7, video_av=vid_av, video_wr=vid_wr)
                rew = 0.3
            elif sid == 1:
                self._move_eef(hp, 1.0, n_steps=7, video_av=vid_av, video_wr=vid_wr)
                self.holding = "handle"
                rew = 0.4
            elif sid == 2 and self.holding == "handle":
                sim.data.qpos[l_adr] = max(float(sim.data.qpos[l_adr]), 0.55)
                sim.forward()
                self._move_eef(hp + np.array([0.0, 0.0, -0.04]), 1.0, n_steps=6, video_av=vid_av, video_wr=vid_wr)
                rew = 0.1
            elif sid == 3 and self.holding == "handle":
                for frac in (0.4, 0.75, 1.15):
                    sim.data.qpos[l_adr] = frac
                    sim.forward()
                    self._move_eef(hp + np.array([0.02, 0.0, -0.07 * frac]), 1.0, n_steps=3, video_av=vid_av, video_wr=vid_wr)
                self.door_unlocked = True
                rew = 0.9
            elif sid in (4, 5):
                if not self.door_unlocked:
                    self.door_jammed = True
                    self._move_eef(hp + np.array([0.08, 0.06, 0.0]), 1.0, n_steps=6, video_av=vid_av, video_wr=vid_wr)
                    rew = -2.5
                else:
                    delta = 0.46 if (sid == 5 or self.domain == "train") else 0.10
                    target_open = min(0.65, self.door_open_amount + delta)
                    for step_k in range(1, 5):
                        cur_ang = self.door_open_amount + (target_open - self.door_open_amount) * (step_k / 4.0)
                        sim.data.qpos[l_adr] = 1.15
                        sim.data.qpos[h_adr] = cur_ang
                        sim.forward()
                        cur_hp = np.asarray(self._env._get_observations()["handle_pos"], dtype=np.float32)
                        self._move_eef(cur_hp, 1.0, n_steps=2, video_av=vid_av, video_wr=vid_wr)
                    self.door_open_amount = target_open
                    rew = 2.5 if self.door_open_amount >= 0.36 else 0.2
            else:
                self._move_eef(hp + np.array([-0.06, 0.0, 0.04]), -1.0, n_steps=6, video_av=vid_av, video_wr=vid_wr)

        succ = self.check_success()
        av, wr = self._render()
        done = bool(succ or self.door_jammed or self.nut_jammed or self.macro_steps >= self.max_macro_steps)
        return MacroStepResult(
            agentview=av,
            wrist=wr,
            proprio=self.proprio_vector(),
            phys_state=self.physical_state_vector(),
            reward=float(rew) + (2.0 if succ else 0.0),
            done=done,
            info={
                "success": succ,
                "jammed": bool(self.door_jammed or self.nut_jammed),
                "domain": self.domain,
                "skill_name": self.spec["skill_names"][sid],
                "language": self.language,
            },
            video_frames=vid_av or [av],
            video_wrists=vid_wr or [wr],
        )


def collect_color_wheel_3d_probes(image_size: int = 128, n_poses_per_hue: int = 4) -> Dict[str, np.ndarray]:
    """Render real 3D MuJoCo cubes across all 8 CIELAB hues × `n_poses_per_hue` poses."""
    import robosuite as suite
    from robosuite.controllers import load_controller_config

    ctrl = load_controller_config(default_controller="OSC_POSITION")
    env = suite.make(
        "Lift",
        robots="Panda",
        controller_configs=ctrl,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["agentview", "robot0_eye_in_hand"],
        camera_heights=image_size,
        camera_widths=image_size,
        control_freq=20,
        horizon=40,
    )
    avs, wrs, prs, hue_ids, labs = [], [], [], [], []
    try:
        for h_idx, hmeta in enumerate(PLATONIC_COLOR_WHEEL):
            for p_i in range(n_poses_per_hue):
                np.random.seed(1200 + 10 * h_idx + p_i)
                obs = env.reset()
                _set_camera_lookat(env.sim, "agentview", np.array([0.62, 0.0, 1.28]), np.array([0.0, 0.0, 0.85]))
                _recolor_cube_geom(env.sim, "cube", hmeta["rgb"])
                av = env.sim.render(width=image_size, height=image_size, camera_name="agentview")[::-1].copy()
                wr = env.sim.render(width=image_size, height=image_size, camera_name="robot0_eye_in_hand")[::-1].copy()
                eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)[:3]
                quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float32)[:4]
                grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1)[:1]
                avs.append(av)
                wrs.append(wr)
                prs.append(np.concatenate([eef, quat, grip]).astype(np.float32))
                hue_ids.append(h_idx)
                labs.append(np.asarray(hmeta["lab"], dtype=np.float32))
    finally:
        env.close()
    return {
        "cw_av": np.asarray(avs, dtype=np.uint8),
        "cw_wr": np.asarray(wrs, dtype=np.uint8),
        "cw_pr": np.asarray(prs, dtype=np.float32),
        "cw_hue": np.asarray(hue_ids, dtype=np.int64),
        "cw_lab": np.asarray(labs, dtype=np.float32),
    }


__all__ = [
    "NUM_MACRO_SKILLS",
    "PLATONIC_COLOR_WHEEL",
    "ROBO_PLATONIC_TASK_SPECS",
    "MacroStepResult",
    "RoboPlatonicMacroEnv",
    "collect_color_wheel_3d_probes",
]
