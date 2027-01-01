import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).parents[1]


def test_leaderboard_snapshot_preserves_legacy_and_adds_motiondecode() -> None:
    with (ROOT / "assets/mimic_lite_cross_codebase_tracking_eval.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        source = {row["policy"]: row for row in csv.DictReader(handle)}
    with (ROOT / "assets/motiondecode_public_dataset_metrics.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        motiondecode = {
            (row["policy"], row["dataset"]): row for row in csv.DictReader(handle)
        }
    page = json.loads((ROOT / "docs/src/data/leaderboard.json").read_text())

    assert len(source) == 30
    assert len(page) == 30
    assert {
        "mimic_lite_v1_1",
        "mimic_lite_ppo",
        "mimic_lite_roa",
        "heft_harness",
        "anchor_1",
        "grit_v0_0_1",
        "partymimic_mlp",
        "supermimic_repro",
        "nablamimic_repro",
        "blinkmimic_repro",
        "xmimic_repro",
        "cartan_mimic_pro",
        "cartan_mimic",
        "cartan_mimic_guard",
        "cartan_mimic_lite",
        "cartan_mimic_laptop",
        "exact",
        "heuristic_1",
        "hl22",
    } <= {row["key"] for row in page}
    assert [row["key"] for row in page][:3] == ["partymimic_mlp", "supermimic_repro", "mimic_lite_v1_1"]
    assert {row["key"] for row in page} <= {
        policy for policy, _dataset in motiondecode
    }
    assert {"mimic_lite_huge", "mimic_lite_base", "mimic_lite_small", "g1_roa_huge_student_20260814"}.isdisjoint(
        row["key"] for row in page
    )

    dataset_keys = {"locomotion", "manipulation", "ground", "dance", "lafan", "phuma", "root90"}
    for row in page:
        for metric in ("bodyPos", "bodyOri", "globalRoot", "wristPos", "wristOri", "trackingReturn", "progress"):
            values = row["metrics"][metric]["datasets"]
            assert set(values) == dataset_keys
            assert all(
                value is None or math.isfinite(value) for value in values.values()
            )
        assert all(
            row["metrics"]["globalRoot"]["datasets"][dataset] is None
            for dataset in ("manipulation", "ground", "dance")
        )
        assert all(
            row["metrics"][metric]["datasets"][dataset] is None
            for metric in ("wristPos", "wristOri")
            for dataset in ("ground", "dance")
        )
        assert math.isclose(
            row["metrics"]["bodyPos"]["datasets"]["locomotion"],
            float(motiondecode[row["key"], "locomotion"]["body_pos_m"]) * 1000.0,
        )
        legacy_lafan = source[row["key"]]["lafan40_local_mm"]
        if legacy_lafan:
            assert math.isclose(
                row["metrics"]["bodyPos"]["datasets"]["lafan"],
                float(legacy_lafan),
            )
        else:
            assert row["metrics"]["bodyPos"]["datasets"]["lafan"] is None

    roa = next(row for row in page if row["key"] == "mimic_lite_roa")
    assert all(
        roa["metrics"]["wristPos"]["datasets"][split] > 0
        for split in dataset_keys - {"ground", "dance"}
    )
    assert all(roa["metrics"]["bodyOri"]["datasets"][split] is not None for split in dataset_keys)
    assert all(
        roa["metrics"]["wristOri"]["datasets"][split] is not None
        for split in dataset_keys - {"ground", "dance"}
    )
    assert roa["metrics"]["gpuHours"]["mean"] is not None
    assert roa["metrics"]["gpuHours"]["sourceUrl"].startswith("https://")

    v1_1 = next(row for row in page if row["key"] == "mimic_lite_v1_1")
    assert v1_1["name"] == "Mimic Lite v1.1"
    assert math.isclose(v1_1["metrics"]["progress"]["datasets"]["locomotion"], 99.32033527696792)
    assert math.isclose(v1_1["metrics"]["progress"]["datasets"]["ground"], 65.5418433385652)
    assert math.isclose(v1_1["metrics"]["progress"]["datasets"]["dance"], 55.83687444369809)
    assert math.isclose(v1_1["metrics"]["wristOri"]["datasets"]["manipulation"], 0.09997126250527799)
    assert math.isclose(v1_1["metrics"]["gpuHours"]["mean"], 50.10579994295982)
    assert all(v1_1["metrics"]["bodyPos"]["datasets"][split] is None for split in ("lafan", "phuma", "root90"))

    sonic = next(row for row in page if row["key"] == "sonic_g1")
    assert sonic["metrics"]["gpuHours"]["mean"] == 21000.0
    assert sonic["metrics"]["gpuHours"]["sourceUrl"].startswith("https://")
    # Global Root uses root_final_error_norm (initial_xy_yaw_aligned_endpoint_xyz_v1)
    # for every row, rescored from the saved MotionDecode trajectories.
    assert math.isclose(sonic["metrics"]["globalRoot"]["datasets"]["locomotion"], 0.5071716477913818)

    heft = next(row for row in page if row["key"] == "heft")
    assert heft["metrics"]["gpuHours"]["mean"] == 116.01
    assert heft["metrics"]["gpuHours"]["sourceUrl"] == "https://heft.axell.top/"

    heft_harness = next(row for row in page if row["key"] == "heft_harness")
    assert heft_harness["name"] == "HEFT-Harness"
    assert math.isclose(heft_harness["metrics"]["bodyPos"]["datasets"]["locomotion"], 22.99900318030268)
    assert math.isclose(heft_harness["metrics"]["bodyPos"]["datasets"]["manipulation"], 28.821479878388345)
    assert math.isclose(heft_harness["metrics"]["bodyPos"]["datasets"]["ground"], 57.0285621099174)
    assert math.isclose(heft_harness["metrics"]["bodyPos"]["datasets"]["dance"], 32.36643299460411)
    assert math.isclose(heft_harness["metrics"]["globalRoot"]["datasets"]["locomotion"], 0.24302661965146183)
    assert heft_harness["metrics"]["gpuHours"]["mean"] is None
    assert all(heft_harness["metrics"]["bodyPos"]["datasets"][split] is None for split in ("lafan", "phuma", "root90"))

    anchor_1 = next(row for row in page if row["key"] == "anchor_1")
    assert anchor_1["name"] == "Anchor 1"
    assert math.isclose(anchor_1["metrics"]["bodyPos"]["datasets"]["locomotion"], 28.015669248998166)
    assert math.isclose(anchor_1["metrics"]["bodyPos"]["datasets"]["manipulation"], 30.19843529909849)
    assert math.isclose(anchor_1["metrics"]["bodyPos"]["datasets"]["ground"], 103.77312138055762)
    assert math.isclose(anchor_1["metrics"]["bodyPos"]["datasets"]["dance"], 43.89904760755599)
    assert math.isclose(anchor_1["metrics"]["globalRoot"]["datasets"]["locomotion"], 0.42971702731207884)
    assert anchor_1["metrics"]["gpuHours"]["mean"] is None
    assert all(anchor_1["metrics"]["bodyPos"]["datasets"][split] is None for split in ("lafan", "phuma", "root90"))

    cartan_expected = {
        "cartan_mimic_pro": (
            "CartanMimic-Pro",
            25.65747987246141,
            21.126462282457698,
            54.6327295092245,
            30.866482900455594,
            0.5646206939588515,
            7.256,
        ),
        "cartan_mimic": (
            "CartanMimic",
            24.927329795900732,
            20.652736614768703,
            60.67245484640201,
            31.824444932863113,
            0.46124486834523315,
            4.672,
        ),
        "cartan_mimic_guard": (
            "CartanMimic-Guard",
            25.55520765017718,
            20.654384725882363,
            60.710447592039905,
            32.35520073212683,
            0.5748352395485998,
            2.958,
        ),
        "cartan_mimic_lite": (
            "CartanMimic-Lite",
            24.984813458286226,
            20.67713198872904,
            61.25348638743162,
            32.47400778345764,
            0.4746222199184059,
            2.759,
        ),
        "cartan_mimic_laptop": (
            "CartanMimic-Laptop",
            27.080159389879555,
            22.478732687886804,
            73.16909031942487,
            36.41155115328729,
            0.9024274787097515,
            4.741,
        ),
    }
    for key, (name, loc_mm, man_mm, grd_mm, dan_mm, root_m, gpu_h) in cartan_expected.items():
        entry = next(row for row in page if row["key"] == key)
        assert entry["name"] == name
        assert math.isclose(entry["metrics"]["bodyPos"]["datasets"]["locomotion"], loc_mm)
        assert math.isclose(entry["metrics"]["bodyPos"]["datasets"]["manipulation"], man_mm)
        assert math.isclose(entry["metrics"]["bodyPos"]["datasets"]["ground"], grd_mm)
        assert math.isclose(entry["metrics"]["bodyPos"]["datasets"]["dance"], dan_mm)
        assert math.isclose(entry["metrics"]["globalRoot"]["datasets"]["locomotion"], root_m)
        assert math.isclose(entry["metrics"]["gpuHours"]["mean"], gpu_h)
        assert entry["metrics"]["gpuHours"]["sourceUrl"] == "https://github.com/EGalahad/sim2real/pull/19"
        assert all(entry["metrics"]["bodyPos"]["datasets"][split] is None for split in ("lafan", "phuma", "root90"))

    exact = next(row for row in page if row["key"] == "exact")
    assert exact["name"] == "EXACT"
    assert exact["url"] == "https://github.com/qinghuan0/EXACT"
    assert math.isclose(exact["metrics"]["progress"]["datasets"]["locomotion"], 100.0)
    assert math.isclose(exact["metrics"]["progress"]["datasets"]["manipulation"], 100.0)
    assert math.isclose(
        exact["metrics"]["globalRoot"]["datasets"]["locomotion"],
        float(motiondecode["exact", "locomotion"]["global_root_m"]),
    )
    assert exact["metrics"]["gpuHours"]["mean"] is None
    assert all(exact["metrics"]["bodyPos"]["datasets"][split] is None for split in ("lafan", "phuma", "root90"))

    heuristic_1 = next(row for row in page if row["key"] == "heuristic_1")
    assert heuristic_1["name"] == "heuristic 1"
    assert heuristic_1["url"] == "https://x.com/Cr8Br0ze_MZC/status/2138501569880752306"
    assert math.isclose(
        heuristic_1["metrics"]["bodyPos"]["datasets"]["locomotion"],
        float(motiondecode["heuristic_1", "locomotion"]["body_pos_m"]) * 1000.0,
    )
    assert math.isclose(
        heuristic_1["metrics"]["bodyPos"]["datasets"]["manipulation"],
        float(motiondecode["heuristic_1", "manipulation"]["body_pos_m"]) * 1000.0,
    )
    assert math.isclose(
        heuristic_1["metrics"]["globalRoot"]["datasets"]["locomotion"],
        float(motiondecode["heuristic_1", "locomotion"]["global_root_m"]),
    )
    assert heuristic_1["metrics"]["gpuHours"]["mean"] is None
    assert all(heuristic_1["metrics"]["bodyPos"]["datasets"][split] is None for split in ("lafan", "phuma", "root90"))

    hl22 = next(row for row in page if row["key"] == "hl22")
    assert hl22["name"] == "Heuristic Learning By Codex and Gemini"
    assert hl22["url"].startswith("https://github.com/Benson722/sim2real/tree/")
    assert hl22["metrics"]["gpuHours"]["mean"] == 0.0
    assert hl22["metrics"]["gpuHours"]["sourceUrl"] == source["hl22"]["gpu_hours_url"]
    for dataset, count in (("locomotion", 80), ("manipulation", 48), ("ground", 60), ("dance", 40)):
        measurement = motiondecode["hl22", dataset]
        assert int(measurement["count"]) == count
        assert hl22["metrics"]["progress"]["datasets"][dataset] == 100.0
        assert math.isclose(
            hl22["metrics"]["bodyPos"]["datasets"][dataset],
            float(measurement["body_pos_m"]) * 1000.0,
        )
    assert math.isclose(hl22["metrics"]["globalRoot"]["datasets"]["locomotion"], 0.053692332251521466)
    assert all(hl22["metrics"]["bodyPos"]["datasets"][split] is None for split in ("lafan", "phuma", "root90"))
