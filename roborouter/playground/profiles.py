"""Hardware catalogue. Recommendations refer to provider API contracts only."""

HARDWARE = {
    profile: {"name": name, "scene": True, "simplified": profile not in ("ur5e", "so101", "yam", "fr3"), "recommended": recommendations}
    for profile, name, recommendations in (
        ("ur5e", "UR5e · Robotiq 2F-85", []),
        ("so101", "SO-101", []),
        ("yam", "I²RT YAM · dual arm", []),
        ("fr3", "Franka Research 3 · Franka Hand", ["wall-oss-1.0"]),
        ("mirror", "Dexmal Mirror DOS-W1", ["dm05"]),
        ("openyam", "Anvil Robotics OpenYAM", []),
        ("maker-arm", "MakerMods Maker Arm", []),
        ("metal-arm", "MakerMods Metal Arm", []),
        ("rebot-b601-dm", "Seeed Studio reBot B601-DM", []),
        ("openarm-2", "Enactic OpenArm 2.0", []),
    )
}
