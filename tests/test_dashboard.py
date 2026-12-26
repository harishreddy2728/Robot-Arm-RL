"""Tests for the 3D Ultra-HD Dashboard backend APIs, Duel mode, Custom Goal, and Job Manager."""
import json
import threading
import urllib.request
from pathlib import Path

from robot_arm_rl.dashboard_server import (
    collect_dashboard_data,
    create_server,
    extract_scene_assets,
    simulate_duel,
    simulate_rollout,
)


def test_extract_scene_assets_contains_cad_meshes():
    scene = extract_scene_assets("FetchPickAndPlace-v4")
    assert scene["has_object"] is True
    mesh_geoms = [g for g in scene["geoms"] if g["kind"] == "mesh"]
    assert len(mesh_geoms) >= 12
    assert any(g["name"] == "object0" for g in scene["geoms"])


def test_simulate_rollout_custom_goal_and_telemetry():
    goal = [1.32, 0.72, 0.58]
    rollout = simulate_rollout("FetchReach-v4", controller="ik", seed=0, custom_goal=goal)
    assert rollout["summary"]["steps"] == 50
    assert rollout["summary"]["final_success"] is True
    assert len(rollout["frames"]) == 51
    f0 = rollout["frames"][0]
    assert f0["desired_goal"] == goal
    assert "ee_speed_mps" in f0 and "joints" in f0 and "geoms" in f0


def test_simulate_duel_returns_primary_and_ghost():
    duel = simulate_duel(
        env_id="FetchReach-v4",
        controller_a="ik",
        model_path_a=None,
        algo_a=None,
        controller_b="ik",
        model_path_b=None,
        algo_b=None,
        seed=2,
    )
    assert duel["primary"]["summary"]["final_success"] is True
    assert duel["ghost"]["summary"]["final_success"] is True
    assert len(duel["primary"]["frames"]) == len(duel["ghost"]["frames"])


def test_dashboard_http_server_endpoints(tmp_path: Path):
    (tmp_path / "runs").mkdir()
    (tmp_path / "results").mkdir()
    (tmp_path / "configs").mkdir()

    server = create_server(host="127.0.0.1", port=0, project_root=tmp_path)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
        assert "ACES PBR + UnrealBloom" in html

        overview = json.loads(urllib.request.urlopen(f"{base}/api/overview").read().decode("utf-8"))
        assert "kpis" in overview and "environments" in overview

        scene = json.loads(urllib.request.urlopen(f"{base}/api/scene?env_id=FetchReach-v4").read().decode("utf-8"))
        assert len(scene["geoms"]) >= 12

        duel = json.loads(
            urllib.request.urlopen(
                f"{base}/api/duel?env_id=FetchReach-v4&controller_a=ik&controller_b=ik&seed=0&goal_x=1.35&goal_y=0.75&goal_z=0.56"
            )
            .read()
            .decode("utf-8")
        )
        assert duel["primary"]["summary"]["final_success"] is True

        job_status = json.loads(urllib.request.urlopen(f"{base}/api/jobs/status").read().decode("utf-8"))
        assert job_status["status"] == "idle"

        data = collect_dashboard_data(tmp_path)
        assert data["kpis"]["total_seed_runs"] == 0
    finally:
        server.shutdown()
        server.server_close()
