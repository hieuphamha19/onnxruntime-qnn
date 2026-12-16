# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

import io
import json
import re
import subprocess
import sys
import tarfile
import textwrap
import xml.etree.ElementTree as ET
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from report_qnn_ep_sizes import (
    PLATFORMS,
    build_history,
    collect_sizes,
    compare_sizes,
    format_history,
    format_html,
    format_summary,
    select_baseline,
    snapshot_type,
    trend_svg,
)


@pytest.mark.parametrize(
    "paths",
    [
        [],
        ["repo/qa/current/qnn-ep-sizes.json"],
        ["repo/qa/current/qnn-ep-sizes.json", "repo/qa/previous/qnn-ep-sizes.json", "repo/qa/older/qnn-ep-sizes.json"],
    ],
)
def test_workflow_download_spec_without_jq(tmp_path, paths):
    workflow = Path(__file__).resolve().parents[4] / ".github/workflows/qualcomm-internal-release.yml"
    step = workflow.read_text(encoding="utf-8").split("- name: Report QNN EP binary sizes", 1)[1].split("- name:", 1)[0]
    code = re.search(r"python3 -c '(.*?)'", step, re.DOTALL).group(1)
    current = "repo/qa/current/qnn-ep-sizes.json"
    target = str(tmp_path / "snapshots with spaces") + "/"
    Path(target).mkdir()
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code), current, target],
        input=json.dumps([{"path": path} for path in paths]),
        text=True,
        capture_output=True,
        check=True,
    )
    expected = [{"pattern": path, "target": target, "flat": "false"} for path in paths if path != current]
    assert int(result.stdout) == len(expected)
    assert json.loads(Path(target, "download-spec.json").read_text(encoding="utf-8")) == {"files": expected}


@pytest.fixture
def packages(tmp_path):
    for platform, suffix in PLATFORMS.items():
        # ARM64X uses the Windows multi-config Release/Release/dist layout.
        dist = tmp_path / platform / "Release" / ("Release/dist" if platform == "windows-arm64x" else "dist")
        dist.mkdir(parents=True)
        archive = dist / f"onnxruntime-qnn-{suffix.replace('*', '2.9.0')}"
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as package:
                package.writestr("onnxruntime_providers_qnn.dll", b"a" * 1000)
                package.writestr("QnnHtpPrepare.dll", b"a" * 2000)
        else:
            with tarfile.open(archive, "w:gz") as package:
                entry = tarfile.TarInfo("libonnxruntime_providers_qnn.so")
                entry.size = 1000
                package.addfile(entry, io.BytesIO(b"a" * 1000))
    return tmp_path


def test_uncompressed_sizes_exclude_pdb_debug_and_dependencies(packages):
    arm64 = packages / "windows-arm64"
    (arm64 / "Release/dist/onnxruntime-qnn-2.9.0-win-arm64-pdb.zip").write_bytes(b"ignored")
    (arm64 / "Debug/dist").mkdir(parents=True)
    (arm64 / "Debug/dist/onnxruntime-qnn-2.9.0-Debug-win-arm64.zip").write_bytes(b"ignored")
    (arm64 / "RelWithDebInfo/dist").mkdir(parents=True)
    (arm64 / "RelWithDebInfo/dist/onnxruntime-qnn-2.9.0-RelWithDebInfo-win-arm64.zip").write_bytes(b"ignored")
    rows = collect_sizes(packages)
    assert [row["platform"] for row in rows] == list(PLATFORMS)
    assert all(row["size_bytes"] == 1000 for row in rows)


@pytest.mark.parametrize(
    "problem", ["missing_archive", "duplicate_archive", "missing_library", "duplicate_library", "empty_library"]
)
def test_invalid_package_fails(packages, problem):
    archive = next((packages / "windows-arm64/Release").rglob("*.zip"))
    if problem == "missing_archive":
        archive.unlink()
    elif problem == "duplicate_archive":
        archive.with_name(archive.name.replace("2.9.0", "2.8.0")).write_bytes(archive.read_bytes())
    else:
        with zipfile.ZipFile(archive, "w") as package:
            if problem != "missing_library":
                package.writestr("onnxruntime_providers_qnn.dll", b"" if problem == "empty_library" else b"a")
            if problem == "duplicate_library":
                package.writestr("nested/onnxruntime_providers_qnn.dll", b"b")
    with pytest.raises(ValueError, match="expected one"):
        collect_sizes(packages)


def test_summary_growth_shrink_unchanged_and_missing_baseline():
    report = {
        "qa_tag": "nightly-current",
        "commit_sha": "abc",
        "sizes": [
            {"platform": platform, "size_bytes": size}
            for platform, size in [("growth", 1100), ("shrink", 900), ("unchanged", 1000), ("new", 1000)]
        ],
    }
    baseline = {
        "qa_tag": "nightly-previous",
        "sizes": [{"platform": platform, "size_bytes": 1000} for platform in ["growth", "shrink", "unchanged"]],
    }
    summary, alerts = format_summary(report, baseline)
    assert not alerts
    assert "+100 | +10.00%" in summary
    assert "-100 | -10.00%" in summary
    assert "+0 | +0.00%" in summary
    assert "| new | 1,000 | 0.001 | N/A | N/A | N/A |" in summary
    assert "unavailable" in format_summary(report, None)[0]
    baseline["sizes"][0]["size_bytes"] = 0
    with pytest.raises(ValueError, match="Invalid snapshot size"):
        format_summary(report, baseline)


@pytest.mark.parametrize("same_ref", [True, False, None])
def test_cli_writes_snapshots_and_job_summary(packages, monkeypatch, same_ref):
    monkeypatch.setenv("GITHUB_SHA", "abc123")
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    summary_path = packages / "job-summary.md"
    summary_path.write_text("Existing summary\n")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_path))
    baseline_path = packages / "previous.json"
    baseline_path.write_text(
        json.dumps(
            {
                "qa_tag": "nightly-2026-11-17-previous",
                "ref": "refs/heads/main" if same_ref else "refs/heads/other",
                "sizes": [{"platform": platform, "size_bytes": 800} for platform in PLATFORMS],
            }
        )
    )
    script = Path(__file__).resolve().parents[1] / "report_qnn_ep_sizes.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--build-dir",
            str(packages),
            "--qa-tag",
            "nightly-2026-11-18-current",
            *(["--baseline", str(baseline_path)] if same_ref is not None else []),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads((packages / "qnn-ep-sizes.json").read_text())
    assert report["commit_sha"] == "abc123"
    assert report["baseline_qa_tag"] == ("nightly-2026-11-17-previous" if same_ref else None)
    assert len(report["sizes"]) == 6
    assert len(report["history"]) == (2 if same_ref else 1)
    assert report["history"][-1]["date"] == report["date"]
    assert "QNN EP size history" in (packages / "qnn-ep-sizes.md").read_text()
    summary = (packages / "qnn-ep-sizes.md").read_text()
    assert ("+200 | +25.00%" in summary) == bool(same_ref)
    assert summary_path.read_text() == "Existing summary\n" + summary
    status = "available" if same_ref else "unavailable"
    assert report["comparison_status"] == status
    html = (packages / "qnn-ep-sizes.html").read_text(encoding="utf-8")
    assert ("No platforms above the growth warning threshold" if same_ref else "Comparison unavailable") in html
    assert ('class="status healthy"' in html) == bool(same_ref)
    assert html.count("<svg ") == 2


@pytest.mark.parametrize(
    "limit,delta,exceeded",
    [(0.5, 500000, False), (0.5, 500001, True), (0.5, -600000, False), (0, 0, False), (0, 1, True)],
)
def test_growth_limit_boundary(limit, delta, exceeded):
    report = {"qa_tag": "current", "commit_sha": "abc", "sizes": [{"platform": "arm64", "size_bytes": 1000000 + delta}]}
    baseline = {"qa_tag": "previous", "sizes": [{"platform": "arm64", "size_bytes": 1000000}]}
    summary, alerts = format_summary(report, baseline, limit)
    assert bool(alerts) == exceeded
    assert ("### Size growth alerts" in summary) == exceeded
    if exceeded:
        assert "arm64" in alerts[0]
        assert f"{delta:,} bytes" in alerts[0]


def test_cli_alerts_save_reports_without_failing(packages, monkeypatch):
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    baseline = packages / "previous.json"
    baseline.write_text(
        json.dumps(
            {
                "qa_tag": "nightly-2026-11-17-previous",
                "ref": "refs/heads/main",
                "sizes": [{"platform": platform, "size_bytes": 800} for platform in PLATFORMS],
            }
        )
    )
    script = Path(__file__).resolve().parents[1] / "report_qnn_ep_sizes.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--build-dir",
            str(packages),
            "--qa-tag",
            "nightly-2026-11-18-current",
            "--baseline",
            str(baseline),
            "--growth-limit-mb",
            "0.000199",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads((packages / "qnn-ep-sizes.json").read_text())
    assert report["growth_limit_mb"] == 0.000199
    assert len(report["alerts"]) == 6
    assert result.stdout.count("::warning::") == 6
    assert "### Size growth alerts" in (packages / "qnn-ep-sizes.md").read_text()
    assert "::error::" not in result.stdout
    assert "Size growth produces warnings only." in (packages / "qnn-ep-sizes.md").read_text()
    html = (packages / "qnn-ep-sizes.html").read_text(encoding="utf-8")
    assert "6 platforms above" in html
    assert html.count('class="card alert-card"') == 6
    assert "No previous measurement" not in html


@pytest.mark.parametrize("limit", ["-1", "nan", "inf"])
def test_invalid_limit_rejected_before_writing_reports(packages, limit):
    script = Path(__file__).resolve().parents[1] / "report_qnn_ep_sizes.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--build-dir",
            str(packages),
            "--qa-tag",
            "nightly-current",
            f"--growth-limit-mb={limit}",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "finite, nonnegative" in result.stderr
    assert not (packages / "qnn-ep-sizes.json").exists()


def history_snapshot(run_date, size=1000000, ref="refs/heads/main"):
    return {
        "date": run_date,
        "qa_tag": f"nightly-{run_date}-abc",
        "commit_sha": "abc",
        "ref": ref,
        "ep_version": "2.9.0",
        "sizes": [{"platform": platform, "size_bytes": size} for platform in PLATFORMS],
    }


def test_history_window_dates_reruns_refs_and_compact_snapshots():
    today = date(2026, 11, 18)
    baseline = history_snapshot("2026-11-17")
    baseline["history"] = [history_snapshot((today - timedelta(days=days)).isoformat()) for days in range(65, 0, -1)]
    baseline["history"].extend(
        [
            history_snapshot("2026-11-18", size=2000000),
            history_snapshot("2026-11-19"),
            history_snapshot("2026-11-16", ref="refs/heads/other"),
        ]
    )
    current = history_snapshot("2026-11-18", size=1500000)
    history = build_history(current, [baseline])
    assert len(history) == 60
    assert history[0]["date"] == "2026-09-20"
    assert history[-1]["sizes"][0]["size_bytes"] == 1500000
    assert all(snapshot["ref"] == current["ref"] for snapshot in history)
    assert all("history" not in snapshot for snapshot in history)
    assert [snapshot["date"] for snapshot in history] == sorted({snapshot["date"] for snapshot in history})


def test_legacy_snapshot_seeds_history_from_qa_tag():
    baseline = history_snapshot("2026-11-16")
    del baseline["date"]
    history = build_history(history_snapshot("2026-11-18"), [baseline])
    assert [snapshot["date"] for snapshot in history] == ["2026-11-16", "2026-11-18"]
    baseline["sizes"][0]["size_bytes"] = 0
    with pytest.raises(ValueError, match="Invalid snapshot size"):
        build_history(history_snapshot("2026-11-18"), [baseline])


def test_history_table_daily_and_window_growth_and_new_platform():
    first = history_snapshot("2026-11-16", size=1000000)
    first["sizes"] = first["sizes"][:1]
    second = history_snapshot("2026-11-18", size=1100000)
    third = history_snapshot("2026-11-19", size=1050000)
    summary = format_history([first, second, third])
    assert "| 2026-11-16 | 1.000 (N/A) | N/A" in summary
    assert "1.100 (+0.100, +10.00%) | 1.100 (N/A)" in summary
    assert "1.050 (-0.050, -4.55%)" in summary
    assert "| **Window growth** | +0.050 MB (+5.00%) | -0.050 MB (-4.55%)" in summary


@pytest.mark.parametrize("same_day", [False, True])
def test_cli_carries_history_and_uses_previous_date_for_alerts(packages, monkeypatch, same_day):
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    baseline = history_snapshot("2026-11-18" if same_day else "2026-11-17", size=999)
    baseline["history"] = [history_snapshot("2026-11-16", size=800)]
    baseline_path = packages / "previous.json"
    baseline_path.write_text(json.dumps(baseline))
    script = Path(__file__).resolve().parents[1] / "report_qnn_ep_sizes.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--build-dir",
            str(packages),
            "--qa-tag",
            "nightly-2026-11-18-current",
            "--baseline",
            str(baseline_path),
            "--growth-limit-mb",
            "0.0001",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads((packages / "qnn-ep-sizes.json").read_text())
    assert report["date"] == "2026-11-18"
    assert len(report["history"]) == (2 if same_day else 3)
    assert report["baseline_qa_tag"] == f"nightly-2026-11-{'16' if same_day else '17'}-abc"
    assert bool(report["alerts"]) == same_day


@pytest.mark.parametrize("growth", [False, True])
def test_svg_growth_and_size_modes_with_missing_platforms_and_single_date(growth):
    first = history_snapshot("2026-11-16", size=1000000)
    second = history_snapshot("2026-11-17", size=1100000)
    second["sizes"] = second["sizes"][:1]
    third = history_snapshot("2026-11-18", size=900000)
    svg = ET.fromstring(trend_svg([first, second, third], growth))
    titles = [node.text for node in svg.iter("title")]
    assert any("900,000 bytes" in title and ("-10.000%" if growth else "0.900 MB") in title for title in titles)
    assert len(list(svg.iter("circle"))) == 13
    paths = [node for node in svg.iter("path") if node.get("stroke-width")]
    assert paths[1].get("d").count("M") == 2
    assert "nan" not in ET.tostring(svg, encoding="unicode").lower()
    single = ET.fromstring(trend_svg([first], growth))
    assert len(list(single.iter("circle"))) == 6


def test_html_escapes_metadata_and_shares_history_table_values():
    first = history_snapshot("2026-11-16")
    last = history_snapshot("2026-11-18", size=1600000)
    report = {**last, "history": [first, last], "growth_limit_mb": 0.5, "alerts": ['<script>alert("x")</script>']}
    report["comparisons"] = compare_sizes(report, first, 0.5)
    report["comparison_status"] = "available"
    report["baseline_qa_tag"] = first["qa_tag"]
    report["qa_tag"] = '<img src=x onerror="alert(1)">'
    document = format_html(report)
    assert "<script>" not in document
    assert "<img src=x" not in document
    assert "&lt;script&gt;" in document
    assert "&lt;img src=x" in document
    assert "+0.600 MB (+60.00%)" in document
    assert 'class="card alert-card"' in document
    assert "http://" not in document and "https://" not in document
    assert "$growth_chart" not in document


def test_select_baseline_uses_latest_eligible_comparison_date():
    current = history_snapshot("2026-11-18")
    older = history_snapshot("2026-11-16")
    latest = history_snapshot("2026-11-17")
    future = history_snapshot("2026-11-19")
    other_ref = history_snapshot("2026-11-17", ref="refs/heads/other")
    undated = {**latest, "qa_tag": "nightly-previous"}
    del undated["date"]
    assert select_baseline(current, [future, other_ref, undated, older, latest]) is latest
    same_day = history_snapshot("2026-11-18")
    assert select_baseline(current, [same_day, latest]) is latest
    same_day["history"] = [latest]
    assert select_baseline(current, [older, same_day]) is latest
    assert select_baseline(current, [future, other_ref, undated]) is None


@pytest.mark.parametrize("partial", [False, True])
def test_cli_retained_snapshots_fall_back_and_share_comparison_results(packages, monkeypatch, partial):
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    retained = packages / "retained"
    latest = history_snapshot("2026-11-17", size=800)
    if partial:
        latest["sizes"] = latest["sizes"][:1]
    candidates = [
        latest,
        history_snapshot("2026-11-16", size=999),
        history_snapshot("2026-11-19", size=999),
        history_snapshot("2026-11-17", ref="refs/heads/other"),
        {"date": "2026-11-17", "ref": "refs/heads/main", "qa_tag": "broken", "sizes": []},
    ]
    candidates[-1]["sizes"] = [{"platform": "windows-arm64", "size_bytes": 0}]
    for index, candidate in enumerate(candidates):
        folder = retained / str(index)
        folder.mkdir(parents=True)
        (folder / "qnn-ep-sizes.json").write_text(json.dumps(candidate))
    invalid = retained / "invalid"
    invalid.mkdir()
    (invalid / "qnn-ep-sizes.json").write_text("not json")
    script = Path(__file__).resolve().parents[1] / "report_qnn_ep_sizes.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--build-dir",
            str(packages),
            "--qa-tag",
            "nightly-2026-11-18-current",
            "--baseline-dir",
            str(retained),
            "--growth-limit-mb",
            "0.000199",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads((packages / "qnn-ep-sizes.json").read_text())
    assert report["baseline_qa_tag"] == latest["qa_tag"]
    assert report["comparison_status"] == ("partial" if partial else "available")
    expected_alerts = 1 if partial else 6
    assert len(report["alerts"]) == expected_alerts
    html = (packages / "qnn-ep-sizes.html").read_text(encoding="utf-8")
    assert html.count('class="card alert-card"') == expected_alerts
    assert ("Comparison incomplete" in html) == partial
    assert "Ignoring invalid size snapshot" in result.stdout


def test_cli_undated_baseline_is_consistently_unavailable(packages, monkeypatch):
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    baseline = packages / "previous.json"
    snapshot = history_snapshot("2026-11-17", size=1)
    del snapshot["date"]
    snapshot["qa_tag"] = "nightly-previous"
    baseline.write_text(json.dumps(snapshot))
    script = Path(__file__).resolve().parents[1] / "report_qnn_ep_sizes.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--build-dir",
            str(packages),
            "--qa-tag",
            "nightly-2026-11-18-current",
            "--baseline",
            str(baseline),
            "--growth-limit-mb",
            "0",
        ],
        check=True,
        capture_output=True,
    )
    report = json.loads((packages / "qnn-ep-sizes.json").read_text())
    assert report["comparison_status"] == "unavailable"
    assert report["baseline_qa_tag"] is None
    assert not report["alerts"]
    html = (packages / "qnn-ep-sizes.html").read_text(encoding="utf-8")
    assert "Comparison unavailable" in html
    assert html.count("No previous measurement") == 6
    assert "unavailable" in (packages / "qnn-ep-sizes.md").read_text()


def release_snapshot(run_date, timestamp=None, size=1000000, ref="refs/heads/rel-2.9.0"):
    snapshot = history_snapshot(run_date, size, ref)
    snapshot["qa_tag"] = f"qairt-ci-release-2.9.0-{run_date}"
    if timestamp:
        snapshot["generated_at"] = timestamp
    return snapshot


def test_release_baseline_separates_series_and_supports_same_day_releases():
    current = release_snapshot("2026-12-15", "2026-12-15T12:00:00+00:00")
    previous = release_snapshot("2026-12-15", "2026-12-15T09:00:00+00:00")
    older = release_snapshot("2026-12-14")
    future = release_snapshot("2026-12-15", "2026-12-15T13:00:00+00:00")
    other = release_snapshot("2026-12-15", "2026-12-15T10:00:00+00:00", ref="refs/heads/rel-2.10.0")
    undated_time = release_snapshot("2026-12-15")
    nightly = history_snapshot("2026-12-14", ref=current["ref"])
    assert snapshot_type(current) == "release"
    assert select_baseline(current, [nightly, older, future, other, undated_time, previous]) is previous
    assert select_baseline(current, [future, nightly, older]) is older
    assert select_baseline(current, [future, nightly, undated_time]) is None
    assert select_baseline(history_snapshot("2026-12-16", ref=current["ref"]), [previous]) is None
    previous["history"] = [nightly]
    assert len(build_history(current, [previous])) == 1


def test_release_baseline_can_precede_the_chart_window():
    current = release_snapshot("2026-12-15", "2026-12-15T12:00:00+00:00", size=1600000)
    previous = release_snapshot("2026-09-01")
    assert select_baseline(current, [previous]) is previous
    assert len(build_history(current, [previous])) == 1
    summary, alerts = format_summary({**current, "commit_sha": "abc"}, previous)
    assert len(alerts) == 6
    assert "+600,000 | +60.00%" in summary


def test_nightly_baseline_can_precede_the_chart_window():
    current = history_snapshot("2026-12-16", size=1600000)
    previous = history_snapshot("2026-09-01")
    assert select_baseline(current, [previous]) is previous
    assert len(build_history(current, [previous])) == 1
    summary, alerts = format_summary(current, previous)
    assert len(alerts) == 6
    assert "+600,000 | +60.00%" in summary


@pytest.mark.parametrize("same_day", [False, True])
def test_cli_nightly_compares_before_window_even_on_rerun(packages, monkeypatch, same_day):
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    previous = history_snapshot("2026-09-01", size=400)
    retained = packages / "retained"
    candidates = [previous]
    if same_day:
        rerun = history_snapshot("2026-12-16", size=999)
        rerun["history"] = [previous]
        candidates = [rerun]
    for index, candidate in enumerate(candidates):
        folder = retained / str(index)
        folder.mkdir(parents=True)
        (folder / "qnn-ep-sizes.json").write_text(json.dumps(candidate))
    script = Path(__file__).resolve().parents[1] / "report_qnn_ep_sizes.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--build-dir",
            str(packages),
            "--qa-tag",
            "nightly-2026-12-16-current",
            "--baseline-dir",
            str(retained),
            "--growth-limit-mb",
            "0.0005",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads((packages / "qnn-ep-sizes.json").read_text())
    assert report["baseline_qa_tag"] == previous["qa_tag"]
    assert len(report["history"]) == 1
    assert report["comparison_status"] == "available"
    assert len(report["alerts"]) == 6
    assert all(row["change_bytes"] == 600 for row in report["comparisons"])
    assert "::warning::windows-arm64: increased by 600 bytes" in result.stdout
    assert (packages / "qnn-ep-sizes.html").read_text().count('class="card alert-card"') == 6


@pytest.mark.parametrize(
    "problem",
    ["missing_ref", "invalid_size", "invalid_timestamp", "invalid_date", "invalid_tag", "not_list", "not_object"],
)
def test_cli_release_rejects_malformed_nested_history_and_uses_older_report(packages, monkeypatch, problem):
    monkeypatch.setenv("GITHUB_REF", "refs/heads/rel-2.9.0")
    today = datetime.now(timezone.utc).date()
    older = release_snapshot((today - timedelta(days=2)).isoformat(), size=800)
    broken = release_snapshot((today - timedelta(days=1)).isoformat(), size=900)
    nested = release_snapshot((today - timedelta(days=3)).isoformat())
    broken["history"] = [nested]
    if problem == "missing_ref":
        del nested["ref"]
    elif problem == "invalid_size":
        nested["sizes"][0]["size_bytes"] = 0
    elif problem == "invalid_timestamp":
        nested["generated_at"] = "not-a-timestamp"
    elif problem == "invalid_date":
        nested["date"] = "not-a-date"
    elif problem == "invalid_tag":
        nested["qa_tag"] = 123
    elif problem == "not_object":
        broken["history"] = [None]
    else:
        broken["history"] = {}
    retained = packages / "retained"
    for index, candidate in enumerate([older, broken]):
        folder = retained / str(index)
        folder.mkdir(parents=True)
        (folder / "qnn-ep-sizes.json").write_text(json.dumps(candidate))
    script = Path(__file__).resolve().parents[1] / "report_qnn_ep_sizes.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--build-dir",
            str(packages),
            "--qa-tag",
            "qairt-ci-release-current",
            "--baseline-dir",
            str(retained),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads((packages / "qnn-ep-sizes.json").read_text())
    assert report["baseline_qa_tag"] == older["qa_tag"]
    assert [row["date"] for row in report["history"]] == [older["date"], report["date"]]
    assert "::warning::Ignoring invalid size snapshot" in result.stdout
    assert (packages / "qnn-ep-sizes.md").is_file()
    assert (packages / "qnn-ep-sizes.html").is_file()


@pytest.mark.parametrize("kind", ["nightly", "release"])
def test_cli_recovers_history_after_interrupted_snapshot_chain(packages, monkeypatch, kind):
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    today = datetime.now(timezone.utc).date()
    snapshots = [history_snapshot((today - timedelta(days=days)).isoformat(), size=800 + days) for days in [2, 1]]
    for snapshot in snapshots:
        snapshot["report_type"] = kind
        snapshot["qa_tag"] = f"{kind}-{snapshot['date']}-previous"
    retained = packages / "retained"
    for index, snapshot in enumerate(reversed(snapshots)):
        folder = retained / str(index)
        folder.mkdir(parents=True)
        (folder / "qnn-ep-sizes.json").write_text(json.dumps(snapshot))
    script = Path(__file__).resolve().parents[1] / "report_qnn_ep_sizes.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--build-dir",
            str(packages),
            "--qa-tag",
            f"{kind}-{today.isoformat()}-current",
            "--baseline-dir",
            str(retained),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads((packages / "qnn-ep-sizes.json").read_text())
    assert report["baseline_qa_tag"] == snapshots[-1]["qa_tag"]
    assert [row["date"] for row in report["history"]] == [row["date"] for row in snapshots] + [today.isoformat()]
    assert all(row["date"] in (packages / "qnn-ep-sizes.html").read_text() for row in snapshots)


def test_daily_history_and_nightly_baseline_choose_latest_timestamp():
    current = history_snapshot("2026-12-16")
    stale = history_snapshot("2026-12-15", size=900)
    stale["generated_at"] = "2026-12-15T09:00:00+00:00"
    latest = {**stale, "generated_at": "2026-12-15T12:00:00+00:00", "sizes": current["sizes"]}
    rerun = history_snapshot("2026-12-16")
    rerun["history"] = [stale]
    for candidates in [[latest, rerun], [rerun, latest]]:
        assert select_baseline(current, candidates) is latest
        history = build_history(current, candidates)
        assert len(history) == 2
        assert history[0]["generated_at"] == latest["generated_at"]
        assert history[0]["sizes"] == latest["sizes"]


@pytest.mark.parametrize("timestamp", ["not-a-timestamp", "2026-12-15T09:00:00"])
def test_release_baseline_rejects_invalid_timestamps(timestamp):
    current = release_snapshot("2026-12-15", "2026-12-15T12:00:00+00:00")
    with pytest.raises(ValueError):
        select_baseline(current, [release_snapshot("2026-12-15", timestamp)])


def test_cli_release_uses_same_day_baseline_and_keeps_daily_history(packages, monkeypatch):
    monkeypatch.setenv("GITHUB_REF", "refs/heads/rel-2.9.0")
    today = datetime.now(timezone.utc).date().isoformat()
    previous = release_snapshot(today, f"{today}T00:00:00+00:00", size=800)
    previous["qa_tag"] = "qairt-ci-release-2.9.0-before"
    retained = packages / "retained"
    retained.mkdir()
    (retained / "qnn-ep-sizes.json").write_text(json.dumps(previous))
    script = Path(__file__).resolve().parents[1] / "report_qnn_ep_sizes.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--build-dir",
            str(packages),
            "--qa-tag",
            "qairt-ci-release-2.9.0-current",
            "--baseline-dir",
            str(retained),
            "--growth-limit-mb",
            "0.000199",
        ],
        check=True,
        capture_output=True,
    )
    report = json.loads((packages / "qnn-ep-sizes.json").read_text())
    assert report["report_type"] == "release"
    assert report["baseline_qa_tag"] == previous["qa_tag"]
    assert report["comparison_status"] == "available"
    assert len(report["history"]) == 1
    assert len(report["alerts"]) == 6
    html = (packages / "qnn-ep-sizes.html").read_text(encoding="utf-8")
    assert "QNN EXECUTION PROVIDER / RELEASE" in html
    assert html.count('class="card alert-card"') == 6
    assert "vs previous report" in html
