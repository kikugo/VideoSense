"""The public demo is one process with many visitors. Each test runs the real app.py."""

import base64
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import src.config
import src.store_factory
from src.index_store import InMemoryIndexStore
from src.models import FrameRecord, TranscriptChunk

APP = Path(__file__).resolve().parents[1] / 'app.py'
SECRET = 'the other visitor said something private'
THUMB = base64.b64encode(cv2.imencode('.png', np.zeros((4, 4, 3), np.uint8))[1]).decode()


class FakeEmbedder:
    def __init__(self, *args, **kwargs):
        pass

    async def embed_text(self, text):
        return [1.0, 0.0]

    async def embed_image_base64(self, image):
        return [1.0, 0.0]


@pytest.fixture
def shared_backend(tmp_path, monkeypatch):
    """A container another visitor has used: their upload is in the catalog and the index."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(src.config, 'load_dotenv', lambda: None)
    for name in ('VIDEOSENSE_SHARED_LIBRARY', 'VIDEOSENSE_DEMO_MODE'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('GEMINI_API_KEY', 'test')
    monkeypatch.setattr('src.embeddings.GeminiEmbedder', FakeEmbedder)
    backend = InMemoryIndexStore()
    monkeypatch.setattr(src.store_factory, 'build_persistent_store', lambda config: backend)

    video = tmp_path / '.videosense' / 'videos' / 'other.mp4'
    video.parent.mkdir(parents=True)
    video.write_bytes(b'other visitor video')
    entry = dict(
        video_id='other', name='private-meeting.mp4', path=str(video), duration_sec=0.0, fps=0.0,
        frame_count=0, indexed_at='', visual_frame_count=1, transcript_chunk_count=1,
    )
    (tmp_path / '.videosense' / 'library.json').write_text(json.dumps({'other': entry}))
    backend.save('other', [FrameRecord('other', 'f1', 0.0, THUMB, [1.0, 0.0])])
    backend.save_transcripts('other', [TranscriptChunk('other', 'c1', 0.0, 5.0, SECRET, [1.0, 0.0])])
    return backend


@pytest.fixture
def sample(tmp_path, shared_backend, monkeypatch):
    """The bundled clip, already indexed by an earlier visitor."""
    from src.video_processing import compute_video_id_from_bytes

    folder = tmp_path / 'examples' / 'sample'
    folder.mkdir(parents=True)
    (folder / 'clip.mp4').write_bytes(b'sample clip')
    manifest = dict(file='clip.mp4', display_name='Sample clip', credit='NASA', source='nasa.gov', try_asking=['launch'])
    (folder / 'manifest.json').write_text(json.dumps(manifest))
    video_id = compute_video_id_from_bytes(b'sample clip')
    shared_backend.save(video_id, [FrameRecord(video_id, 's1', 3.0, THUMB, [1.0, 0.0])])
    shared_backend.save_transcripts(video_id, [TranscriptChunk(video_id, 't1', 3.0, 6.0, 'we have liftoff', [1.0, 0.0])])
    return SimpleNamespace(video_id=video_id)


def open_app():
    at = AppTest.from_file(str(APP), default_timeout=20).run()
    assert not at.exception, at.exception
    return at


def click(at, label):
    next(button for button in at.button if label in button.label).click().run()
    assert not at.exception, at.exception
    return at


def found_text(at):
    return ' '.join(r.transcript.text for r in at.session_state['search_results'] if r.transcript)


def test_a_new_visitor_does_not_receive_another_visitors_videos(shared_backend):
    at = open_app()
    assert at.session_state['video_name_by_id'] == {}
    assert at.session_state['video_path_by_id'] == {}
    assert '0 indexed video(s)' in [c.value for c in at.sidebar.caption]


def test_searching_after_loading_the_sample_only_finds_the_sample(sample):
    at = click(open_app(), 'Load sample video')
    at.text_input[0].input('anything').run()
    click(at, 'Search')
    assert {r.video_id for r in at.session_state['search_results']} == {sample.video_id}
    assert 'we have liftoff' in found_text(at)  # the cached sample keeps its transcript
    assert SECRET not in found_text(at)


@pytest.fixture
def make_video(tmp_path):
    def make(name, shade):
        path = tmp_path / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (64, 48))
        for _ in range(10):
            writer.write(np.full((48, 64, 3), shade, np.uint8))
        writer.release()
        return name, path.read_bytes(), 'video/mp4'

    return make


def upload(at, *videos, monkeypatch, said):
    monkeypatch.setattr(
        'src.audio.transcribe_video',
        lambda video_path, video_id, library_root: [TranscriptChunk(video_id, 'c1', 0.0, 1.0, said)],
    )
    at.file_uploader[0].set_value(list(videos)).run()
    return click(at, 'Index videos')


def test_an_upload_is_searchable_by_its_owner_only(shared_backend, make_video, monkeypatch):
    owner = upload(open_app(), make_video('mine.mp4', 90), monkeypatch=monkeypatch, said='my own words')
    owner.text_input[0].input('anything').run()
    click(owner, 'Search')
    assert 'my own words' in found_text(owner)
    assert SECRET not in found_text(owner)

    # Nothing of it reaches what other visitors, or a later container, can read.
    assert {f.video_id for f in shared_backend.load_all()} == {'other'}
    assert {c.video_id for c in shared_backend.load_all_transcripts()} == {'other'}
    assert set(json.loads(Path('.videosense/library.json').read_text())) == {'other'}
    assert open_app().session_state['video_name_by_id'] == {}


def test_the_demo_cap_counts_this_visitors_videos_only(shared_backend, make_video, monkeypatch):
    monkeypatch.setenv('VIDEOSENSE_DEMO_MODE', 'true')
    monkeypatch.setenv('VIDEOSENSE_MAX_VIDEOS_PER_SESSION', '1')
    at = upload(
        open_app(), make_video('one.mp4', 90), make_video('two.mp4', 180), monkeypatch=monkeypatch, said='hello'
    )
    assert list(at.session_state['video_name_by_id'].values()) == ['one.mp4']
    assert [w.value for w in at.warning if 'Demo limit' in w.value]


def test_a_private_install_can_keep_one_library_across_sessions(shared_backend, monkeypatch):
    monkeypatch.setenv('VIDEOSENSE_SHARED_LIBRARY', 'true')
    at = open_app()
    assert at.session_state['video_name_by_id'] == {'other': 'private-meeting.mp4'}


def test_demo_mode_never_shares_the_library(shared_backend, monkeypatch):
    monkeypatch.setenv('VIDEOSENSE_SHARED_LIBRARY', 'true')
    monkeypatch.setenv('VIDEOSENSE_DEMO_MODE', 'true')
    assert open_app().session_state['video_name_by_id'] == {}
