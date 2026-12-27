import asyncio
import os
import threading
from types import SimpleNamespace

import pytest
import pytest_asyncio
from aiohttp import FormData, web
from sqlalchemy import event, select
from sqlalchemy.orm import Session

import folder_paths
from app.assets import mode, scanner, scanner_changes, seeder as seeder_module
from app.assets.api import routes
from app.assets.database.models import Asset, AssetContent, AssetTag, Tag
from app.assets.database.queries.records import RecordPageSpec, create_content, create_record, list_records_page
from app.assets.database.queries.tags import list_tag_counts_for_filtered_assets, list_tags_with_usage
from app.assets.lifecycle import wipe_temp_db_rows
from app.assets.scanner_admission import _two_stat_admit
from app.assets.seeder import ScanPhase, State, _AssetSeeder
from app.assets.services import hash_mode_state
from app.assets.services.ingest import register_executed_output, upload_from_temp_path
from app.assets.services.snapshot_hash import snapshot_hash
from app.database.db import create_session


@pytest.fixture
def db_engine(db_engine_fk):
    """Foreign keys on, as in production: the queries and the bulk deletes rely on them."""
    return db_engine_fk


@pytest.fixture
def hash_queues():
    hash_mode_state.clear_transition_queue()
    scanner_changes.clear_pending_verifications()
    yield
    hash_mode_state.clear_transition_queue()
    scanner_changes.clear_pending_verifications()


@pytest.fixture
def statements(db_engine):
    """Every SQL statement sent to the database."""
    sent = []

    def record(conn, cursor, statement, parameters, context, executemany):
        sent.append(statement)

    event.listen(db_engine, "before_cursor_execute", record)
    yield sent
    event.remove(db_engine, "before_cursor_execute", record)


def add_record(session, path, tags=(), records=1, missing=False):
    content = create_content(session, str(path), size_bytes=1, mtime_ns=1)
    content.is_missing = missing
    return [create_record(session, content.id, os.path.basename(content.path), tags=tags).id for _ in range(records)]


def test_tag_and_total_counts_skip_the_content_table(session, statements):
    add_record(session, "/out/a.png", ["output"], records=2)
    add_record(session, "/out/b.png", ["output", "missing"], missing=True)
    add_record(session, "/in/a.txt", ["input"])
    add_record(session, "/in/untagged.txt")
    session.add(Tag(name="unused"))
    session.commit()
    statements.clear()

    assert list_tags_with_usage(session) == ([("output", 3), ("input", 1), ("missing", 1), ("unused", 0)], 4)
    assert list_tags_with_usage(session, include_zero=False, order="name_asc") == ([("input", 1), ("missing", 1), ("output", 3)], 3)
    assert list_tag_counts_for_filtered_assets(session) == {"output": 3, "input": 1, "missing": 1}
    assert list_tag_counts_for_filtered_assets(session, ["output"], ["missing"], "a") == {"output": 2}
    assert not [statement for statement in statements if "asset_contents" in statement]

    records, tag_map, total = list_records_page(session, RecordPageSpec(any_tags=("output", "input"), sort="name", order="asc", limit=3))
    assert [record.name for record in records] == ["a.png", "a.png", "a.txt"]
    assert sorted(tag_map.values()) == [["input"], ["output"], ["output"]]
    assert total == 4
    assert len([statement for statement in statements if "asset_contents" in statement]) == 1  # the page itself


def test_temp_wipe_deletes_in_bulk(session, statements, roots, monkeypatch):
    monkeypatch.setattr(folder_paths, "get_temp_directory", lambda: str(roots / "temp"))
    (preview_file := roots / "previews" / "p.webp").write_bytes(b"p")
    preview, = add_record(session, preview_file, ["preview"])
    kept, linked = (add_record(session, roots / "output" / name, ["output"])[0] for name in ("kept.png", "linked.png"))

    def wipe(count):
        temp = [add_record(session, roots / "temp" / f"{i}.png", ["temp"], records=2)[0] for i in range(count)]
        for record_id in temp:
            session.get(Asset, record_id).preview_id = preview
        session.get(Asset, linked).preview_id = temp[0]
        session.commit()
        statements.clear()
        result = wipe_temp_db_rows(session)
        session.commit()
        session.expire_all()
        return result, len(statements)

    session.get(Asset, kept).preview_id = preview
    (first, few), (second, many) = wipe(1), wipe(20)

    assert (first, second) == ((2, 1), (40, 20))
    assert many == few
    assert set(session.scalars(select(Asset.id))) == {preview, kept, linked}
    assert session.get(Asset, linked).preview_id is None
    assert len(session.scalars(select(AssetContent)).all()) == 3
    assert set(session.scalars(select(AssetTag.tag_name))) == {"output", "preview"}
    assert preview_file.exists()

    session.get(Asset, kept).preview_id = None
    wipe(1)
    assert session.get(Asset, preview) is None
    assert not preview_file.exists()


@pytest.mark.parametrize("error", [NotADirectoryError, PermissionError])
def test_file_unreadable_at_the_second_stat_only_skips_itself(tmp_path, monkeypatch, error):
    good, bad = tmp_path / "good.txt", tmp_path / "bad.txt"
    for path in (good, bad):
        path.write_text("x")
    candidates = [(str(path), os.stat(path)) for path in (bad, good)]
    real_stat = os.stat

    def stat(path, *args, **kwargs):
        if path == str(bad):
            raise error(path)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", stat)

    assert _two_stat_admit(candidates) == ([str(good)], [])


def test_shutdown_leaves_the_queued_scan_alone(monkeypatch):
    seeder = _AssetSeeder()

    def scan_until_cancelled(roots):
        seeder._cancel_event.wait(5)
        return 0, 0, 0

    monkeypatch.setattr(seeder, "_run_fast_phase", scan_until_cancelled)
    assert seeder.start(roots=("input",), phase=ScanPhase.FAST)
    assert not seeder.enqueue_scan(roots=("output",), phase=ScanPhase.FAST)

    assert seeder.shutdown()

    assert seeder.get_status().state is State.IDLE


@pytest.mark.parametrize("queue", ["verification", "transition"])
def test_hash_queues_stop_at_a_cancel_and_finish_later(session, db_engine, hash_queues, tmp_path, monkeypatch, queue):
    contents = []
    for name in ("a", "b", "c"):
        (tmp_path / name).write_text(name)
        contents.append(create_content(session, str(tmp_path / name), size_bytes=1, mtime_ns=1))
    hash_mode_state.write_stored_mode(session, "off")
    if queue == "transition":
        hash_mode_state.enqueue_transition_work(session, "off_to_on")
    else:
        for content in contents:
            scanner_changes.queue_pending_verification(content.id)
    session.commit()
    seeder = _AssetSeeder()
    hashed = []

    def hash_and_cancel(path):
        hashed.append(path)
        if len(hashed) == 1:
            seeder._cancel_event.set()
        return snapshot_hash(path)

    monkeypatch.setattr(hash_mode_state, "snapshot_hash", hash_and_cancel)
    monkeypatch.setattr(scanner_changes, "snapshot_hash", hash_and_cancel)
    monkeypatch.setattr(seeder_module, "create_session", lambda: Session(db_engine))
    monkeypatch.setattr(seeder_module, "get_unenriched_assets_for_roots", lambda *args, **kwargs: [])

    assert seeder._run_enrich_phase(("input",)) == (True, 0)
    session.expire_all()
    assert len(hashed) == 1
    assert sum(content.hash is not None for content in contents) == 1
    assert hash_mode_state.read_stored_mode(session) == "off"

    seeder._cancel_event.clear()
    assert seeder._run_enrich_phase(("input",)) == (False, 0)
    session.expire_all()
    assert len(hashed) == 3
    assert all(content.hash for content in contents)
    assert hash_mode_state.read_stored_mode(session) == ("on" if queue == "transition" else "off")


def test_scan_hashes_each_new_file_once(file_db, roots, monkeypatch):
    mode.init(SimpleNamespace(enable_asset_hashing=True))
    hashed = []

    def count_hash(path):
        hashed.append(os.path.basename(path))
        return snapshot_hash(path)

    monkeypatch.setattr(scanner, "snapshot_hash", count_hash)

    def scan():
        hashed.clear()
        seeder = _AssetSeeder()
        assert seeder.start(roots=("input",), compute_hashes=True)
        assert seeder.wait(30)
        assert seeder.get_status().errors == []
        with create_session() as session:
            rows = session.execute(select(Asset.id, AssetContent.is_missing, AssetContent.hash).join(AssetContent).order_by(Asset.name)).all()
        return [tuple(row) for row in rows]

    paths = [roots / "input" / name for name in ("a.txt", "b.txt")]
    for path in paths:
        path.write_text(path.name)
    first = scan()
    assert sorted(hashed) == ["a.txt", "b.txt"]
    assert [(missing, bool(digest)) for _, missing, digest in first] == [(False, True), (False, True)]

    # A returning file is still recognised by its hash.
    paths[0].unlink()
    assert [missing for _, missing, _ in scan()] == [True, False]
    paths[0].write_text(paths[0].name)
    os.utime(paths[0], (1, 1))
    assert scan() == first
    assert hashed == ["a.txt"]


def test_output_listed_by_a_scan_before_its_registration_keeps_one_record(file_db, roots):
    path = roots / "output" / "img.png"
    path.write_bytes(b"first")
    seeder = _AssetSeeder()
    assert seeder.start(roots=("output",), phase=ScanPhase.FAST)
    assert seeder.wait(30)

    registered = register_executed_output(str(path), "job-1")

    with create_session() as session:
        record = session.scalars(select(Asset)).one()
        assert (record.id, record.job_id, record.mime_type) == (registered.id, "job-1", "image/png")
        assert record.system_metadata["filename"] == "img.png"
        assert record.content.is_missing is False
        assert "missing" not in [tag.name for tag in record.tags]

    # Another run's output, and an overwritten file, are still new records.
    again = register_executed_output(str(path), "job-2")
    path.write_bytes(b"overwritten")
    last = register_executed_output(str(path), "job-3")
    with create_session() as session:
        records = {record.job_id: record for record in session.scalars(select(Asset))}
        assert [records[job].id for job in ("job-1", "job-2", "job-3")] == [registered.id, again.id, last.id]
        assert [records[job].content.is_missing for job in ("job-1", "job-2", "job-3")] == [True, True, False]


@pytest_asyncio.fixture
async def assets_client(aiohttp_client, file_db, roots, monkeypatch):
    monkeypatch.setattr(routes, "_ASSETS_ENABLED", True)
    monkeypatch.setattr(routes, "USER_MANAGER", SimpleNamespace(get_request_user_id=lambda request: "default"))
    monkeypatch.setattr(folder_paths, "get_temp_directory", lambda: str(roots / "temp"))
    app = web.Application()
    app.add_routes(routes.ROUTES)
    return await aiohttp_client(app)


@pytest.mark.asyncio
async def test_names_too_long_for_a_cursor_are_refused(assets_client, monkeypatch):
    monkeypatch.setattr(mode, "hashing_enabled", lambda: True)
    with create_session() as session:
        first, *_ = [add_record(session, f"/in/{name}.txt")[0] for name in "abc"]
        session.commit()

    too_long = await assets_client.put(f"/api/assets/{first}", json={"name": "n" * 513})
    longest = await assets_client.put(f"/api/assets/{first}", json={"name": "n" * 512})
    from_hash = await assets_client.post("/api/assets/from-hash", json={"hash": "blake3:" + "0" * 64, "name": "n" * 513})

    assert [too_long.status, longest.status, from_hash.status] == [400, 200, 400]
    assert (await from_hash.json())["error"]["code"] == "INVALID_BODY"
    listed = await assets_client.get("/api/assets?sort=name&order=desc&limit=1")
    assert listed.status == 200
    assert (await listed.json())["next_cursor"]


@pytest.mark.asyncio
async def test_other_requests_are_answered_while_an_upload_is_stored(assets_client, roots, monkeypatch):
    storing, answered = threading.Event(), threading.Event()
    waited = []

    def upload(**kwargs):
        storing.set()
        waited.append(answered.wait(5))
        return upload_from_temp_path(**kwargs)

    monkeypatch.setattr(routes, "upload_from_temp_path", upload)
    form = FormData({"tags": "input"})
    form.add_field("file", b"content", filename="a.txt")

    async def list_while_storing():
        await asyncio.to_thread(storing.wait, 5)
        assert (await assets_client.get("/api/assets")).status == 200
        answered.set()

    uploaded, _ = await asyncio.gather(assets_client.post("/api/assets", data=form), list_while_storing())

    assert uploaded.status == 201
    assert waited == [True]
    assert [path.read_bytes() for path in (roots / "input").iterdir()] == [b"content"]
