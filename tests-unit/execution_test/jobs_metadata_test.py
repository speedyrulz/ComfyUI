import pytest

from comfy_execution.jobs import _extract_job_metadata, normalize_queue_item


@pytest.mark.parametrize("extra_pnginfo", [None, "x", [], 5, {"workflow": None}, {"workflow": "x"}, {"workflow": []}, {"workflow": {}}])
def test_malformed_workflow_info_gives_no_workflow_id(extra_pnginfo):
    assert _extract_job_metadata({"create_time": 7, "extra_pnginfo": extra_pnginfo}) == (7, None)


def test_missing_extra_pnginfo_gives_no_workflow_id():
    assert _extract_job_metadata({"create_time": 7}) == (7, None)


def test_workflow_id_is_returned():
    extra_data = {"create_time": 7, "extra_pnginfo": {"workflow": {"id": "abc"}}}
    assert _extract_job_metadata(extra_data) == (7, "abc")


def test_a_queued_prompt_with_malformed_workflow_info_is_listed():
    item = (1, "prompt-id", {"1": {"class_type": "KSampler"}}, {"create_time": 7, "extra_pnginfo": None}, ["1"])
    job = normalize_queue_item(item, "pending")

    assert job["id"] == "prompt-id"
    assert job["create_time"] == 7
    assert "workflow_id" not in job
